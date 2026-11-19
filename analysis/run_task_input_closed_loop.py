"""Paired long-horizon closed-loop evaluation of the task-input ablation."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stderr, redirect_stdout
import csv
from datetime import datetime
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('MPLCONFIGDIR', '/tmp/lda-task-input-closed-loop-mpl')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')

import numpy as np
import torch
from scipy.stats import t as student_t

from analysis.run_task_input_oracle import (
    INPUT_VARIANTS, configuration, make_workloads, source_files,
)
from core.agents.lda_agent import LDAAgent
from main import run_simulation

DEFAULT_MODELS = ROOT / 'results/task_input_oracle/formal_v2_20260923'
DEFAULT_SEEDS = (1013, 2027, 3137, 6269, 9001)
DEFAULT_POLICY_SEEDS = (42, 123, 456, 789)
METRICS = ('cost', 'queue_mbit', 'energy_j', 'max_energy_queue_slope',
           'queue_slope_mbit')


def mask_tensor(states, variant, i_count, j_count):
    if variant not in INPUT_VARIANTS:
        raise ValueError(f'unknown input variant: {variant}')
    expected = 6 * i_count * j_count + 2 * i_count
    if states.shape[-1] != expected:
        raise ValueError(f'state width {states.shape[-1]} != {expected}')
    result = states.clone()
    if variant != 'full_l':
        result[..., :i_count * j_count] = 0
    if variant == 'no_l_info':
        result[..., 5 * i_count * j_count + 2 * i_count:] = 0
    return result


class FrozenTaskInputAgent(LDAAgent):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.channel_hash = hashlib.sha256()
        model_path = (cfg.task_input_model_dir /
                      f'model_{cfg.task_input_variant}_policy{cfg.task_input_policy_seed}.pt')
        checkpoint = torch.load(model_path, map_location='cpu', weights_only=True)
        if (checkpoint['variant'] != cfg.task_input_variant or
                checkpoint['policy_seed'] != cfg.task_input_policy_seed or
                len(checkpoint['state_dicts']) != cfg.I):
            raise ValueError(f'model metadata mismatch: {model_path}')
        for actor, state_dict in zip(self.actors, checkpoint['state_dicts']):
            actor.load_state_dict(state_dict)
            actor.register_forward_pre_hook(self._mask_actor_input)

    def _mask_actor_input(self, _module, inputs):
        return (mask_tensor(inputs[0], self.cfg.task_input_variant,
                            self.cfg.I, self.cfg.J),)

    def select_action(self, env, workload, r_bs, r_sat, t_prop, t=0):
        for array in (r_bs, r_sat, t_prop):
            self.channel_hash.update(np.ascontiguousarray(array).view(np.uint8))
        return super().select_action(env, workload, r_bs, r_sat, t_prop, t=t)


def tail_slope(values, scale=1.0):
    values = np.asarray(values, dtype=float) / scale
    if len(values) < 2:
        raise ValueError('at least two tail frames are required')
    time_axis = np.arange(len(values), dtype=float)
    centered = time_axis - np.mean(time_axis)
    return float(np.dot(centered, values - np.mean(values)) /
                 np.dot(centered, centered))


def summarize(history, frames):
    start = frames // 2
    cost = np.asarray(history['Cost'], dtype=float)
    queue = np.asarray(history['Q_total'], dtype=float) / 1e6
    energy = np.asarray(history['energy_actual_by_bs'], dtype=float)
    energy_queue = np.asarray(history['energy_queue_by_bs'], dtype=float)
    if any(len(array) != frames for array in (cost, queue, energy, energy_queue)):
        raise ValueError('incomplete history')
    if not all(np.all(np.isfinite(array)) for array in
               (cost, queue, energy, energy_queue)):
        raise ValueError('non-finite history')
    result = {
        'cost': float(np.mean(cost[start:])),
        'queue_mbit': float(np.mean(queue[start:])),
        'energy_j': float(np.mean(energy[start:])),
        'max_energy_queue_slope': max(
            tail_slope(energy_queue[start:, node])
            for node in range(energy_queue.shape[1])),
        'queue_slope_mbit': tail_slope(queue[start:]),
        'max_bs_energy_j': float(np.max(np.mean(energy[start:], axis=0))),
        'terminal_queue_mbit': float(queue[-1]),
        'terminal_max_energy_queue_j': float(np.max(energy_queue[-1])),
        'baseline_selected_fraction': float(np.mean(
            history['candidate_baseline_selected'][start:])),
    }
    for index, block in enumerate(np.array_split(np.arange(start, frames), 4)):
        result[f'cost_block_{index + 1}'] = float(np.mean(cost[block]))
        result[f'queue_block_{index + 1}_mbit'] = float(np.mean(queue[block]))
    return result


def worker(task):
    variant, policy_seed, environment_seed, frames, model_dir, output_dir = task
    torch.set_num_threads(1)
    cfg = configuration(device='cpu')
    cfg.sim_frames = frames
    cfg.online_training_enabled = False
    cfg.delta_init = cfg.delta_min = cfg.delta_max = 0.5
    cfg.progress_log_interval = cfg.agent_log_interval = frames + 1
    cfg.objective_log_interval = cfg.anomaly_snapshot_interval = frames + 1
    cfg.task_input_model_dir = Path(model_dir)
    cfg.task_input_variant = variant
    cfg.task_input_policy_seed = policy_seed
    workloads = make_workloads(cfg, frames, environment_seed)
    workload_hash = hashlib.sha256(
        np.ascontiguousarray(workloads).view(np.uint8)).hexdigest()
    stem = f'env{environment_seed}_policy{policy_seed}_{variant}'
    started = time.monotonic()
    with (Path(output_dir) / f'{stem}.log').open('w') as log, \
            redirect_stdout(log), redirect_stderr(log):
        env, agent = run_simulation(
            cfg, FrozenTaskInputAgent, stem, preset_L=workloads,
            seed=environment_seed, policy_seed=policy_seed)
    row = {
        'variant': variant,
        'policy_seed': policy_seed,
        'environment_seed': environment_seed,
        'frames': frames,
        'workload_hash': workload_hash,
        'channel_hash': agent.channel_hash.hexdigest(),
        'seconds': time.monotonic() - started,
        **summarize(env.history, frames),
    }
    destination = Path(output_dir) / f'{stem}.json'
    temporary = destination.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(row, indent=2))
    temporary.replace(destination)
    return row


def paired_summary(rows):
    by_key = {(row['environment_seed'], row['policy_seed'], row['variant']): row
              for row in rows}
    environments = sorted({row['environment_seed'] for row in rows})
    policies = sorted({row['policy_seed'] for row in rows})
    output = []
    for variant in INPUT_VARIANTS[1:]:
        for metric in METRICS:
            differences = np.asarray([
                np.mean([
                    by_key[environment, policy, variant][metric] -
                    by_key[environment, policy, 'full_l'][metric]
                    for policy in policies])
                for environment in environments], dtype=float)
            mean = float(np.mean(differences))
            margin = (float(student_t.ppf(0.975, len(differences) - 1) *
                            np.std(differences, ddof=1) /
                            np.sqrt(len(differences)))
                      if len(differences) > 1 else float('nan'))
            output.append({
                'comparison': f'{variant} - full_l', 'metric': metric,
                'environment_count': len(environments),
                'mean_difference': mean, 'ci95_low': mean - margin,
                'ci95_high': mean + margin,
            })
    return output


def write_csv(path, rows):
    with path.open('w', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(args):
    if args.frames < 8 or args.workers < 1:
        raise ValueError('frames must be >= 8 and workers positive')
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.policy_seeds)) != len(args.policy_seeds):
        raise ValueError('seeds must be unique')
    model_dir = args.models.resolve()
    original = json.loads((model_dir / 'manifest.json').read_text())
    if original['input_variants'] != list(INPUT_VARIANTS):
        raise ValueError('input variants differ from model manifest')
    if original['arguments']['i_count'] != 3 or original['arguments']['j_count'] != 4:
        raise ValueError('models are not for I=3, J=4')
    for variant in INPUT_VARIANTS:
        for policy in args.policy_seeds:
            if not (model_dir / f'model_{variant}_policy{policy}.pt').is_file():
                raise FileNotFoundError(f'missing model: {variant}, {policy}')
    output_dir = args.results_dir.resolve() if args.results_dir else (
        ROOT / 'results/task_input_closed_loop' /
        datetime.now().strftime('%Y%m%d_%H%M%S'))
    arguments = {'frames': args.frames, 'seeds': args.seeds,
                 'policy_seeds': args.policy_seeds, 'workers': args.workers,
                 'models': str(model_dir)}
    sources = sorted(set(source_files() + [Path(__file__).resolve()]))
    hashes = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
              for path in sources}
    if any(hashes.get(name) != digest
           for name, digest in original['source_hashes'].items()):
        raise ValueError('current simulation sources differ from model training snapshot')
    model_hashes = {
        f'model_{variant}_policy{policy}.pt': hashlib.sha256((model_dir /
            f'model_{variant}_policy{policy}.pt').read_bytes()).hexdigest()
        for variant in INPUT_VARIANTS for policy in args.policy_seeds
    }
    manifest_path = output_dir / 'manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if (manifest['arguments'] != arguments or
                manifest['source_hashes'] != hashes or
                manifest['model_hashes'] != model_hashes):
            raise ValueError('resume arguments, sources, or models differ')
    else:
        output_dir.mkdir(parents=True, exist_ok=False)
        manifest = {'arguments': arguments, 'source_hashes': hashes,
                    'model_hashes': model_hashes,
                    'model_source_hashes': original['source_hashes'],
                    'model_git_commit': original['git_commit'],
                    'model_run': str(model_dir), 'status': 'running'}
        manifest_path.write_text(json.dumps(manifest, indent=2))
        with zipfile.ZipFile(output_dir / 'source.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
            for path in sources:
                archive.write(path, str(path.relative_to(ROOT)))
    print(f'RUN_DIR={output_dir}', flush=True)
    tasks, rows = [], []
    for environment in args.seeds:
        for policy in args.policy_seeds:
            for variant in INPUT_VARIANTS:
                task = (variant, policy, environment, args.frames,
                        str(model_dir), str(output_dir))
                path = output_dir / f'env{environment}_policy{policy}_{variant}.json'
                if path.exists():
                    rows.append(json.loads(path.read_text()))
                else:
                    tasks.append(task)
    print(f'completed={len(rows)} pending={len(tasks)}', flush=True)
    if tasks:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks)),
                                 mp_context=multiprocessing.get_context('spawn')) as pool:
            futures = {pool.submit(worker, task): task for task in tasks}
            for future in as_completed(futures):
                task = futures[future]
                row = future.result()
                rows.append(row)
                print(f'finished env={task[2]} policy={task[1]} variant={task[0]}',
                      flush=True)
    expected = len(args.seeds) * len(args.policy_seeds) * len(INPUT_VARIANTS)
    if len(rows) != expected:
        raise RuntimeError(f'incomplete results: {len(rows)}/{expected}')
    for environment in args.seeds:
        for policy in args.policy_seeds:
            matched = [row for row in rows if row['environment_seed'] == environment
                       and row['policy_seed'] == policy]
            if (len(matched) != len(INPUT_VARIANTS) or
                    len({row['workload_hash'] for row in matched}) != 1 or
                    len({row['channel_hash'] for row in matched}) != 1):
                raise RuntimeError(f'exogenous mismatch: env={environment}, policy={policy}')
    rows.sort(key=lambda row: (row['environment_seed'], row['policy_seed'],
                               INPUT_VARIANTS.index(row['variant'])))
    write_csv(output_dir / 'per_run.csv', rows)
    write_csv(output_dir / 'paired_summary.csv', paired_summary(rows))
    manifest['status'] = 'complete'
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return output_dir


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frames', type=int, default=2048)
    parser.add_argument('--seeds', nargs='+', type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument('--policy-seeds', nargs='+', type=int,
                        default=list(DEFAULT_POLICY_SEEDS))
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--models', type=Path, default=DEFAULT_MODELS)
    parser.add_argument('--results-dir', type=Path)
    args = parser.parse_args(argv)
    run(args)


if __name__ == '__main__':
    main()
