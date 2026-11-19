"""Train and evaluate an input mask for locally executable current tasks."""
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
os.environ.setdefault('MPLCONFIGDIR', '/tmp/lda-local-task-input-mpl')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')

import numpy as np
import torch
from scipy.stats import t as student_t

from analysis.run_task_input_closed_loop import summarize
from analysis.run_task_input_oracle import (
    audit_state, collect_seed, concatenate_banks, configuration,
    load_seed_bank, make_workloads, matched_initial_states, save_seed_bank,
    source_files,
)
from core.agents.lda_agent import LDAAgent
from core.models.dnn_model import FocalLoss, OffloadingActor
from core.models.tcopq import check_local_feasibility
from main import run_simulation

VARIANTS = ('full_l', 'mask_local_current')
TRAIN_SEEDS = (42, 123, 456, 789)
EVAL_SEEDS = (1000, 2003, 3141, 6283)
POLICY_SEEDS = (42, 123, 456, 789)
CLOSED_SEEDS = (1031, 2053, 3167, 6301, 9011)
METRICS = ('cost', 'queue_mbit', 'energy_j', 'max_energy_queue_slope',
           'queue_slope_mbit')


def mask_local_current(states, local):
    states = np.asarray(states, dtype=np.float32)
    local = np.asarray(local, dtype=bool)
    if states.shape[:-1] != local.shape[:-2]:
        raise ValueError('state and local batch dimensions differ')
    i_count, j_count = local.shape[-2:]
    task_count = i_count * j_count
    if states.shape[-1] != 6 * task_count + 2 * i_count:
        raise ValueError('state width does not match local mask')
    result = states.copy()
    flattened = local.reshape(-1, task_count)
    result.reshape(-1, result.shape[-1])[:, :task_count][flattened] = 0
    result.reshape(-1, result.shape[-1])[:,
                   5 * task_count + 2 * i_count:][flattened] = 0
    return result


def mask_local_tensor(states, local):
    task_count = local.numel()
    i_count = local.shape[0]
    if states.shape[-1] != 6 * task_count + 2 * i_count:
        raise ValueError('state width does not match local mask')
    result = states.clone()
    flattened = local.reshape(-1).to(device=states.device, dtype=torch.bool)
    result[..., :task_count][..., flattened] = 0
    result[..., 5 * task_count + 2 * i_count:][..., flattened] = 0
    return result


def make_config(load_mbit=6.0, frames=512):
    cfg = configuration(device='cpu')
    cfg.L_mean = float(load_mbit) * 1e6
    cfg.L_std = 3e6
    cfg.sim_frames = int(frames)
    return cfg


def collect_worker(task):
    seed, frames, sample_every, load_mbit = task
    torch.set_num_threads(1)
    cfg = make_config(load_mbit, frames)
    return seed, collect_seed(cfg, seed, frames, sample_every, 12)


def train_actors(cfg, bank, variant, initial_states, policy_seed, epochs):
    states = (bank['states'] if variant == 'full_l' else
              mask_local_current(bank['states'], bank['local']))
    labels = np.asarray(bank['labels'], dtype=np.float32)
    masks = (bank['local'] == 0).astype(np.float32)
    criterion = FocalLoss(alpha=cfg.focal_alpha, gamma=cfg.focal_gamma)
    actors = []
    for node in range(cfg.I):
        actor = OffloadingActor(cfg.J, num_bs=cfg.I,
                               hidden_dim=cfg.hidden_dim)
        actor.load_state_dict(initial_states[node])
        optimizer = torch.optim.Adam(actor.parameters(), lr=cfg.lr)
        for epoch in range(epochs):
            order = np.random.RandomState(
                policy_seed + 100003 * node + 7919 * epoch).permutation(len(states))
            for start in range(0, len(order), 64):
                selected = order[start:start + 64]
                inputs = torch.from_numpy(states[selected])
                targets = torch.from_numpy(labels[selected, node])
                mask = torch.from_numpy(masks[selected, node])
                if mask.sum().item() == 0:
                    continue
                actor.train()
                optimizer.zero_grad()
                loss = criterion(actor(inputs), targets, mask=mask)
                loss.backward()
                optimizer.step()
        actors.append(actor)
    return actors


def probabilities(actors, states):
    output = np.empty((len(states), len(actors), actors[0].output_dim))
    inputs = torch.from_numpy(np.asarray(states, dtype=np.float32))
    with torch.no_grad():
        for node, actor in enumerate(actors):
            actor.eval()
            output[:, node] = torch.sigmoid(actor(inputs)).numpy()
    return output


class LocalTaskAgent(LDAAgent):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.channel_hash = hashlib.sha256()
        checkpoint = torch.load(
            cfg.local_model_dir /
            f'model_{cfg.local_variant}_policy{cfg.local_policy_seed}.pt',
            map_location='cpu', weights_only=True)
        if (checkpoint['variant'] != cfg.local_variant or
                checkpoint['policy_seed'] != cfg.local_policy_seed or
                len(checkpoint['state_dicts']) != cfg.I):
            raise ValueError('checkpoint metadata mismatch')
        for actor, state_dict in zip(self.actors, checkpoint['state_dicts']):
            actor.load_state_dict(state_dict)
            if cfg.local_variant == 'mask_local_current':
                actor.register_forward_pre_hook(self._mask_input)

    def _mask_input(self, _module, inputs):
        return (mask_local_tensor(inputs[0], self.current_local),)

    def select_action(self, env, workload, r_bs, r_sat, t_prop, t=0):
        self.current_local = torch.from_numpy(check_local_feasibility(
            workload, np.full_like(workload, self.cfg.f_max_UE), self.cfg))
        for array in (r_bs, r_sat, t_prop):
            self.channel_hash.update(np.ascontiguousarray(array).view(np.uint8))
        return super().select_action(env, workload, r_bs, r_sat, t_prop, t=t)


def closed_worker(task):
    variant, policy_seed, environment_seed, frames, load_mbit, directory = task
    torch.set_num_threads(1)
    cfg = make_config(load_mbit, frames)
    cfg.online_training_enabled = False
    cfg.delta_init = cfg.delta_min = cfg.delta_max = 0.5
    cfg.progress_log_interval = cfg.agent_log_interval = frames + 1
    cfg.objective_log_interval = cfg.anomaly_snapshot_interval = frames + 1
    cfg.local_model_dir = Path(directory)
    cfg.local_variant = variant
    cfg.local_policy_seed = policy_seed
    workloads = make_workloads(cfg, frames, environment_seed)
    workload_hash = hashlib.sha256(
        np.ascontiguousarray(workloads).view(np.uint8)).hexdigest()
    stem = f'closed_env{environment_seed}_policy{policy_seed}_{variant}'
    started = time.monotonic()
    with (Path(directory) / f'{stem}.log').open('w') as log, \
            redirect_stdout(log), redirect_stderr(log):
        env, agent = run_simulation(
            cfg, LocalTaskAgent, stem, preset_L=workloads,
            seed=environment_seed, policy_seed=policy_seed)
    counts = np.asarray(env.history['decision_counts_by_bs'])
    result = {
        'variant': variant, 'policy_seed': policy_seed,
        'environment_seed': environment_seed, 'frames': frames,
        'local_fraction': float(np.sum(counts[..., 0]) / (frames * cfg.I * cfg.J)),
        'workload_hash': workload_hash,
        'channel_hash': agent.channel_hash.hexdigest(),
        'seconds': time.monotonic() - started,
        **summarize(env.history, frames),
    }
    path = Path(directory) / f'{stem}.json'
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(result, indent=2))
    temporary.replace(path)
    return result


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def paired_metrics(rows, seeds, policies, metrics, key='environment_seed'):
    lookup = {(row[key], row['policy_seed'], row['variant']): row for row in rows}
    output = []
    for metric in metrics:
        differences = np.array([
            np.mean([lookup[seed, policy, 'mask_local_current'][metric] -
                     lookup[seed, policy, 'full_l'][metric]
                     for policy in policies]) for seed in seeds])
        mean = float(np.mean(differences))
        margin = (float(student_t.ppf(0.975, len(seeds) - 1) *
                        np.std(differences, ddof=1) / np.sqrt(len(seeds)))
                  if len(seeds) > 1 else float('nan'))
        output.append({'metric': metric, 'environment_count': len(seeds),
                       'mean_difference': mean, 'ci95_low': mean - margin,
                       'ci95_high': mean + margin})
    return output


def offline_summary(rows, seeds, policies):
    summaries = []
    metrics = ('top16_hit', 'support_gap_abs', 'production_gap_abs')
    for scope in ('all', 'has_local'):
        grouped = []
        for seed in seeds:
            for policy in policies:
                for variant in VARIANTS:
                    selected = [row for row in rows
                                if row['environment_seed'] == seed
                                and row['policy_seed'] == policy
                                and row['variant'] == variant
                                and (scope == 'all' or row['has_local'])]
                    if selected:
                        grouped.append({
                            'environment_seed': seed, 'policy_seed': policy,
                            'variant': variant, 'n_states': len(selected),
                            **{metric: float(np.mean([row[metric]
                                                      for row in selected]))
                               for metric in metrics},
                        })
        if len(grouped) == len(seeds) * len(policies) * len(VARIANTS):
            summaries.extend({'scope': scope, **summary} for summary in
                             paired_metrics(grouped, seeds, policies, metrics))
    return summaries


def snapshot(directory):
    sources = sorted(set(source_files() + [Path(__file__).resolve(),
                                          ROOT / 'analysis/run_task_input_closed_loop.py']))
    hashes = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
              for path in sources}
    with zipfile.ZipFile(directory / 'source.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in sources:
            archive.write(path, str(path.relative_to(ROOT)))
    return hashes


def run(args):
    if args.frames < 8 or args.closed_frames < 8 or args.sample_every < 1:
        raise ValueError('frame counts must be >= 8 and sample-every positive')
    if args.workers < 1 or args.epochs < 1 or args.load_mbit <= 0:
        raise ValueError('workers, epochs, and load must be positive')
    all_seeds = args.train_seeds + args.eval_seeds + args.closed_seeds
    if len(all_seeds) != len(set(all_seeds)) or len(set(args.policy_seeds)) != len(args.policy_seeds):
        raise ValueError('environment and policy seed lists must be unique')
    torch.set_num_threads(1)
    directory = (args.results_dir.resolve() if args.results_dir else
                 ROOT / 'results/local_task_input' /
                 datetime.now().strftime('%Y%m%d_%H%M%S'))
    arguments = {key: value for key, value in vars(args).items()
                 if key != 'results_dir'}
    arguments['device'] = 'cpu'
    manifest_path = directory / 'manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        sources = sorted(set(source_files() + [Path(__file__).resolve(),
                        ROOT / 'analysis/run_task_input_closed_loop.py']))
        hashes = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                  for path in sources}
        if manifest['arguments'] != arguments or manifest['source_hashes'] != hashes:
            raise ValueError('resume arguments or source hashes differ')
    else:
        directory.mkdir(parents=True, exist_ok=False)
        hashes = snapshot(directory)
        manifest = {'arguments': arguments, 'source_hashes': hashes,
                    'variants': list(VARIANTS), 'status': 'collecting'}
        manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f'RUN_DIR={directory}', flush=True)
    cfg = make_config(args.load_mbit, args.frames)
    banks = {}
    pending = []
    for seed in args.train_seeds + args.eval_seeds:
        path = directory / f'bank_env{seed}.npz'
        if path.exists():
            banks[seed] = load_seed_bank(path)
        else:
            pending.append((seed, args.frames, args.sample_every, args.load_mbit))
    print(f'banks={len(banks)} pending={len(pending)}', flush=True)
    if pending:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(pending)),
                                 mp_context=multiprocessing.get_context('spawn')) as pool:
            futures = {pool.submit(collect_worker, task): task[0] for task in pending}
            for future in as_completed(futures):
                seed, bank = future.result()
                save_seed_bank(directory / f'bank_env{seed}.npz', bank)
                banks[seed] = bank
                print(f'bank env={seed} states={len(bank["states"])} '
                      f'local={int(np.sum(bank["local"]))}', flush=True)
    train_bank = concatenate_banks([banks[seed] for seed in args.train_seeds])
    eval_bank = concatenate_banks([banks[seed] for seed in args.eval_seeds])
    manifest['status'] = 'training'
    manifest_path.write_text(json.dumps(manifest, indent=2))
    offline_rows = []
    for policy in args.policy_seeds:
        initial = matched_initial_states(cfg, policy)
        for variant in VARIANTS:
            model_path = directory / f'model_{variant}_policy{policy}.pt'
            if model_path.exists():
                checkpoint = torch.load(model_path, map_location='cpu', weights_only=True)
                if (checkpoint['variant'] != variant or
                        checkpoint['policy_seed'] != policy or
                        len(checkpoint['state_dicts']) != cfg.I):
                    raise ValueError(f'checkpoint metadata mismatch: {model_path}')
                actors = [OffloadingActor(cfg.J, num_bs=cfg.I,
                                           hidden_dim=cfg.hidden_dim)
                          for _ in range(cfg.I)]
                for actor, weights in zip(actors, checkpoint['state_dicts']):
                    actor.load_state_dict(weights)
            else:
                actors = train_actors(cfg, train_bank, variant, initial,
                                      policy, args.epochs)
                temporary = model_path.with_suffix('.pt.tmp')
                torch.save({'variant': variant, 'policy_seed': policy,
                            'state_dicts': [actor.state_dict() for actor in actors]},
                           temporary)
                temporary.replace(model_path)
                print(f'trained policy={policy} variant={variant}', flush=True)
            inputs = (eval_bank['states'] if variant == 'full_l' else
                      mask_local_current(eval_bank['states'], eval_bank['local']))
            predicted = probabilities(actors, inputs)
            for index in range(len(predicted)):
                audit = audit_state(
                    predicted[index], eval_bank['local'][index],
                    eval_bank['score_grid'][index],
                    int(eval_bank['cob_codes'][index]),
                    int(eval_bank['mtd_codes'][index]),
                    [16], 0.5, 3, 0.01)
                offline_rows.append({
                    'variant': variant, 'policy_seed': policy,
                    'environment_seed': int(eval_bank['environment_seeds'][index]),
                    'frame': int(eval_bank['frames'][index]),
                    'has_local': int(np.any(eval_bank['local'][index])),
                    'local_count': int(np.sum(eval_bank['local'][index])),
                    'top16_hit': audit['top16_hit'],
                    'production_gap_abs': audit['production_gap_abs'],
                    'support_gap_abs': audit['support_gap_abs'],
                })
        print(f'audited policy={policy}', flush=True)
    write_csv(directory / 'offline_per_state.csv', offline_rows)
    write_csv(directory / 'offline_paired_summary.csv', offline_summary(
        offline_rows, args.eval_seeds, args.policy_seeds))
    model_hashes = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(directory.glob('model_*.pt'))}
    if manifest.get('model_hashes') not in (None, model_hashes):
        raise ValueError('model files differ from recorded hashes')
    manifest['model_hashes'] = model_hashes
    manifest['status'] = 'closed_loop'
    manifest_path.write_text(json.dumps(manifest, indent=2))
    tasks, rows = [], []
    for seed in args.closed_seeds:
        for policy in args.policy_seeds:
            for variant in VARIANTS:
                task = (variant, policy, seed, args.closed_frames,
                        args.load_mbit, str(directory))
                path = directory / f'closed_env{seed}_policy{policy}_{variant}.json'
                if path.exists():
                    rows.append(json.loads(path.read_text()))
                else:
                    tasks.append(task)
    print(f'closed_done={len(rows)} pending={len(tasks)}', flush=True)
    if tasks:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks)),
                                 mp_context=multiprocessing.get_context('spawn')) as pool:
            futures = {pool.submit(closed_worker, task): task for task in tasks}
            for future in as_completed(futures):
                task = futures[future]
                rows.append(future.result())
                print(f'closed env={task[2]} policy={task[1]} variant={task[0]}',
                      flush=True)
    if len(rows) != len(args.closed_seeds) * len(args.policy_seeds) * 2:
        raise RuntimeError('incomplete closed-loop run')
    for seed in args.closed_seeds:
        for policy in args.policy_seeds:
            matched = [row for row in rows if row['environment_seed'] == seed
                       and row['policy_seed'] == policy]
            if (len(matched) != 2 or
                    len({row['workload_hash'] for row in matched}) != 1 or
                    len({row['channel_hash'] for row in matched}) != 1):
                raise RuntimeError(f'exogenous mismatch: env={seed} policy={policy}')
    rows.sort(key=lambda row: (row['environment_seed'], row['policy_seed'],
                               VARIANTS.index(row['variant'])))
    write_csv(directory / 'closed_per_run.csv', rows)
    write_csv(directory / 'closed_paired_summary.csv', paired_metrics(
        rows, args.closed_seeds, args.policy_seeds, METRICS))
    manifest['status'] = 'complete'
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return directory


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--load-mbit', type=float, default=6.0)
    parser.add_argument('--frames', type=int, default=512)
    parser.add_argument('--sample-every', type=int, default=8)
    parser.add_argument('--closed-frames', type=int, default=2048)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--train-seeds', nargs='+', type=int,
                        default=list(TRAIN_SEEDS))
    parser.add_argument('--eval-seeds', nargs='+', type=int,
                        default=list(EVAL_SEEDS))
    parser.add_argument('--closed-seeds', nargs='+', type=int,
                        default=list(CLOSED_SEEDS))
    parser.add_argument('--policy-seeds', nargs='+', type=int,
                        default=list(POLICY_SEEDS))
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--results-dir', type=Path)
    run(parser.parse_args(argv))


if __name__ == '__main__':
    main()
