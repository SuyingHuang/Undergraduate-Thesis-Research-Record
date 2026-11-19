"""Paired default-point comparison for training cadence and baselines.

All variants share the same preset workload tensor, channel seed, policy seed,
frame count, physical parameters, solver, and fixed-half reporting window.
Only the algorithm and (for LDA1) training interval differ.
"""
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('MPLCONFIGDIR', '/tmp/lda-train-interval-mpl')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('NUMEXPR_NUM_THREADS', '1')

import numpy as np

from config import SystemConfig


VARIANTS = {
    'lda_i5': ('LDA', 5),
    'lda_i10': ('LDA', 10),
    'lda2_i5': ('LDA2', 5),
    'cob': ('COB', None),
    'mtd': ('MTD', None),
}

TRACE_KEYS = (
    'Cost', 'Q_total', 'Q_bs', 'Q_sat', 'E_virt_bs', 'E_queue_bs_max',
    'Reward', 'delta_t', 'decision_counts_by_bs', 'bs_residual_by_bs',
    'energy_queue_by_bs', 'energy_actual_by_bs',
    'candidate_baseline_improvement', 'candidate_baseline_selected',
)


def make_config(frames, interval):
    cfg = SystemConfig()
    cfg.sim_frames = frames
    cfg.dnn_device = 'cpu'
    if interval is not None:
        cfg.train_interval = interval
    cfg.resource_solver = 'coupled'
    cfg.old_bs_policy = 'legacy'
    cfg.include_baseline_candidates = True
    cfg.audit_baseline_candidates = True
    cfg.progress_log_interval = 500
    cfg.agent_log_interval = 500
    cfg.objective_log_interval = 1000
    cfg.anomaly_snapshot_interval = 1000
    return cfg


def make_workloads(cfg, frames, scenario_seed):
    rng = np.random.RandomState(scenario_seed)
    return np.maximum(
        0.0,
        cfg.L_mean + rng.normal(
            0.0, cfg.L_std, (frames, cfg.I, cfg.J)),
    )


def array_hash(array):
    array = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(array.shape).encode('ascii'))
    digest.update(str(array.dtype).encode('ascii'))
    digest.update(array.view(np.uint8).tobytes())
    return digest.hexdigest()


def tail_mean(values, start):
    values = np.asarray(values, dtype=float)
    return float(np.mean(values[start:]))


def slope(values, start):
    values = np.asarray(values, dtype=float)[start:]
    if len(values) < 2:
        return 0.0
    return float(np.polyfit(np.arange(len(values)), values, 1)[0])


def convergence_metrics(agent):
    history = np.asarray(getattr(agent, 'loss_history', []), dtype=float)
    if history.size == 0:
        return {
            'training_updates': 0,
            'first_training_frame': None,
            'final_loss_mean_20': None,
            'first_loss_below_0p10': None,
            'first_loss_below_0p05': None,
        }
    frames, losses = history[:, 0], history[:, 1]

    def first_below(threshold):
        indices = np.flatnonzero(losses <= threshold)
        return int(frames[indices[0]]) if len(indices) else None

    return {
        'training_updates': int(len(history)),
        'first_training_frame': int(frames[0]),
        'final_loss_mean_20': float(np.mean(losses[-20:])),
        'min_loss': float(np.min(losses)),
        'first_loss_below_0p10': first_below(0.10),
        'first_loss_below_0p05': first_below(0.05),
    }


def summarize(history, agent, frames):
    start = frames // 2
    queue = np.asarray(history['Q_total'], dtype=float) / 1e6
    energy_queue = np.asarray(history['energy_queue_by_bs'], dtype=float)
    actual_energy = np.asarray(history['energy_actual_by_bs'], dtype=float)
    counts = np.asarray(history['decision_counts_by_bs'], dtype=float)
    metrics = {
        'delay_penalty_s': tail_mean(history['Cost'], start),
        'queue_mbit_per_user': float(np.mean(queue[start:])),
        'queue_slope_mbit_per_user_per_frame': slope(queue, start),
        'bs_energy_j_per_node': tail_mean(history['E_virt_bs'], start),
        'max_energy_queue_j': float(np.max(energy_queue)),
        'final_max_energy_queue_j': float(np.max(energy_queue[-1])),
        'max_energy_queue_slope_j_per_frame': slope(
            np.max(energy_queue, axis=1), start),
        'mean_actual_energy_j_by_bs': np.mean(
            actual_energy[start:], axis=0).tolist(),
        'mean_decision_counts_per_bs': np.mean(
            counts[start:], axis=0).tolist(),
    }
    metrics.update(convergence_metrics(agent))
    return metrics


def worker(task):
    variant, frames, scenario_seed, policy_seed, directory = task
    import torch
    from core.agents.baselines import ACAgent, COBAgent, MTDAgent
    from core.agents.lda_agent import LDAAgent
    from main import run_simulation

    torch.set_num_threads(1)
    algorithm, interval = VARIANTS[variant]
    cfg = make_config(frames, interval)
    classes = {
        'LDA': LDAAgent,
        'LDA2': ACAgent,
        'COB': COBAgent,
        'MTD': MTDAgent,
    }
    agent_class = classes[algorithm]
    workloads = make_workloads(cfg, frames, scenario_seed)
    stem = Path(directory) / variant
    started = time.monotonic()
    with stem.with_suffix('.log').open('w', buffering=1) as output, \
            redirect_stdout(output), redirect_stderr(output):
        env, agent = run_simulation(
            cfg,
            agent_class,
            algorithm_name=variant,
            preset_L=workloads,
            seed=scenario_seed,
            policy_seed=policy_seed,
        )

    arrays = {
        key: np.asarray(env.history[key])
        for key in TRACE_KEYS
        if key in env.history and len(env.history[key]) > 0
    }
    for index, losses in enumerate(env.history.get('Loss_per_BS', [])):
        arrays[f'Loss_BS_{index}'] = np.asarray(losses)
    np.savez_compressed(stem.with_suffix('.npz'), **arrays)
    payload = {
        'variant': variant,
        'algorithm': algorithm,
        'train_interval': interval,
        'frames': frames,
        'scenario_seed': scenario_seed,
        'policy_seed': policy_seed,
        'scenario_hash': array_hash(workloads),
        'seconds': time.monotonic() - started,
        'metrics': summarize(env.history, agent, frames),
        'config': vars(cfg),
    }
    stem.with_suffix('.json').write_text(json.dumps(payload, indent=2))
    return payload


def percent_change(value, reference):
    if reference == 0:
        return None
    return 100.0 * (value - reference) / abs(reference)


def comparisons(rows):
    by_name = {row['variant']: row for row in rows}
    metric_names = (
        'delay_penalty_s', 'queue_mbit_per_user', 'bs_energy_j_per_node',
        'final_max_energy_queue_j',
    )
    output = {}
    for left, right in (
        ('lda_i5', 'lda_i10'),
        ('lda_i5', 'lda2_i5'),
        ('lda_i5', 'cob'),
        ('lda_i5', 'mtd'),
    ):
        output[f'{left}_vs_{right}'] = {
            name: {
                'left': by_name[left]['metrics'][name],
                'right': by_name[right]['metrics'][name],
                'left_minus_right': (
                    by_name[left]['metrics'][name]
                    - by_name[right]['metrics'][name]),
                'left_relative_to_right_percent': percent_change(
                    by_name[left]['metrics'][name],
                    by_name[right]['metrics'][name]),
            }
            for name in metric_names
        }
    return output


def write_summary(directory, rows):
    rows = sorted(rows, key=lambda row: list(VARIANTS).index(row['variant']))
    scenario_hashes = {row['scenario_hash'] for row in rows}
    if len(scenario_hashes) != 1:
        raise RuntimeError('paired variants did not use the same workload')
    payload = {
        'runs': rows,
        'comparisons': comparisons(rows),
        'interpretation_limit': (
            'Single paired scenario seed; use multiple independent environment '
            'seeds before making statistical claims.'),
    }
    (directory / 'summary.json').write_text(json.dumps(payload, indent=2))
    fields = [
        'variant', 'algorithm', 'train_interval', 'seconds',
        'training_updates', 'final_loss_mean_20',
        'first_loss_below_0p10', 'first_loss_below_0p05',
        'delay_penalty_s', 'queue_mbit_per_user', 'bs_energy_j_per_node',
        'final_max_energy_queue_j', 'max_energy_queue_slope_j_per_frame',
    ]
    with (directory / 'summary.csv').open('w', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            flat = {
                key: row.get(key, row['metrics'].get(key))
                for key in fields
            }
            writer.writerow(flat)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frames', type=int, default=4096)
    parser.add_argument('--scenario-seed', type=int, default=42)
    parser.add_argument('--policy-seed', type=int, default=42)
    parser.add_argument('--workers', type=int, default=5)
    args = parser.parse_args()
    if args.frames < 4 or args.workers < 1:
        parser.error('frames must be >= 4 and workers must be >= 1')

    directory = (
        ROOT / 'results' / 'train_interval_baselines'
        / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    )
    directory.mkdir(parents=True)
    tasks = [
        (variant, args.frames, args.scenario_seed, args.policy_seed, directory)
        for variant in VARIANTS
    ]
    rows, failures = [], []
    context = multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(
            max_workers=min(args.workers, len(tasks)),
            mp_context=context) as executor:
        futures = {executor.submit(worker, task): task[0] for task in tasks}
        for future in as_completed(futures):
            variant = futures[future]
            try:
                row = future.result()
                rows.append(row)
                print(
                    f"[{variant}] complete in {row['seconds']:.1f}s: "
                    f"delay={row['metrics']['delay_penalty_s']:.4f}, "
                    f"Q={row['metrics']['queue_mbit_per_user']:.4f} Mbit",
                    flush=True,
                )
            except Exception as exc:
                failures.append({'variant': variant, 'error': repr(exc)})
                print(f'[{variant}] FAILED: {exc!r}', flush=True)

    if failures:
        (directory / 'failures.json').write_text(json.dumps(failures, indent=2))
        raise SystemExit(f'{len(failures)} variant(s) failed; see {directory}')
    write_summary(directory, rows)
    print(directory.resolve(), flush=True)


if __name__ == '__main__':
    main()
