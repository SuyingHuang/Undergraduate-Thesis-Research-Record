"""Run paired host profiles and frozen-input closed-loop validation for resource solvers."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path('results/solver_objective_diagnostics_20261202/bs_optimizer_speedup')
POOLED = ROOT.with_name('scale_3x10_equivariant_pooled_topk')
COLD = ROOT.with_name('scale_3x10_true_dpp')
SOURCES = ('coupled', 'bs_optimizer', 'leo_optimizer')
TOPK = {'A_equiv_pooled_topk_b1': 'A_equiv_topk_b1',
        'A_equiv_pooled_topk_b8': 'A_equiv_topk_b8',
        'A_equiv_pooled_topk_b16': 'A_equiv_topk_b16'}
OTHER = ('C_trueDPP_b16', 'LDA_trueDPP')
METHODS = (*TOPK, *OTHER)
SEED = 42
FRAMES = 32
TIMERS = ('dnn_forward_ms', 'bs_opt_ms', 'leo_opt_ms', 'other_ms')


def configure_variant(variant):
    if variant != 'original':
        return
    import core.optimizers as parent

    for name in SOURCES:
        source = ROOT / 'provenance' / 'original' / f'{name}.py'
        module_name = f'core.optimizers.{name}'
        spec = importlib.util.spec_from_file_location(module_name, source)
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        setattr(parent, name, module)


def solver_receipts(variant):
    from analysis.run_solver_objective_audit import digest

    paths = (ROOT / 'provenance' / 'original' if variant == 'original'
             else Path('core/optimizers'))
    return {name: {'path': str((paths / f'{name}.py').resolve()),
                   'sha256': digest(paths / f'{name}.py')} for name in SOURCES}


def checkpoint():
    from analysis.run_scale_3x10_true_dpp import read_json
    from analysis.run_solver_objective_audit import digest

    receipt = read_json(POOLED / 'offline_summary.json')['checkpoints_by_seed'][str(SEED)]
    path = Path(receipt['path'])
    if digest(path) != receipt['sha256']:
        raise ValueError('historical pooled actor checkpoint changed')
    return path, receipt


def archived_probe(root, methods, *, prefix=None):
    from analysis.run_scale_3x10_true_dpp import read_json
    from analysis.run_solver_objective_audit import digest
    from analysis.scale_3x10_trajectory import hash_inputs

    manifest = read_json(root / 'manifest.json')
    if manifest['status'] != 'complete':
        raise ValueError(f'archive is incomplete at {root}')
    frames = root / 'frames.jsonl'
    expected = (manifest['checksums']['aggregates']['frames.jsonl'] if root == COLD else
                manifest['stages']['evaluate']['artifacts']['frames.jsonl']['sha256'])
    if digest(frames) != expected:
        raise ValueError(f'frames digest changed in {root}')
    groups = {}
    with frames.open() as stream:
        for line in stream:
            row = json.loads(line)
            key = row['arm'], row['method']
            if row['seed'] != SEED or key[1] not in methods or (prefix is not None and row['frame'] >= prefix):
                continue
            group = groups.setdefault(key, [])
            if row['frame'] != len(group) or hash_inputs(row) != row['exogenous_hash']:
                raise ValueError(f'damaged reference {key} frame={row["frame"]}')
            group.append(row)
    return groups, expected


@contextmanager
def native_profile():
    """Bracket the original native feature/forward block at existing call sites."""
    import core.agents.lda_agent as native
    from analysis import scale_3x10_trajectory as replay
    from analysis.scale_3x10_pretrained_trajectory import timed_optimizers

    times = []
    timer = {}
    previous_cls = replay._AGENT_CLASSES['LDA_trueDPP']
    previous_features = native.get_input_vector
    previous_candidates = native.generate_candidates

    def features(*args, **kwargs):
        timer['dnn_start'] = time.perf_counter()
        return previous_features(*args, **kwargs)

    def candidates(*args, **kwargs):
        if 'dnn_forward_ms' not in timer:
            timer['dnn_forward_ms'] = (time.perf_counter() - timer['dnn_start']) * 1000
        return previous_candidates(*args, **kwargs)

    class ProfiledNative(previous_cls):
        def select_action(self, *args, **kwargs):
            timer.clear()
            with timed_optimizers(self) as solvers:
                action = super().select_action(*args, **kwargs)
            times.append({**solvers, 'dnn_forward_ms': timer['dnn_forward_ms']})
            return action

    replay._AGENT_CLASSES['LDA_trueDPP'] = ProfiledNative
    native.get_input_vector = features
    native.generate_candidates = candidates
    try:
        yield times
    finally:
        replay._AGENT_CLASSES['LDA_trueDPP'] = previous_cls
        native.get_input_vector = previous_features
        native.generate_candidates = previous_candidates


def check_frames(rows, ref, *, original=False, method=None):
    if len(rows) != len(ref):
        raise ValueError(f'paired trajectory frame count mismatch {method}')
    changed = 0
    physical = 0
    for row, past in zip(rows, ref, strict=True):
        if row['exogenous_hash'] != past['exogenous_hash'] or row['frame'] != past['frame']:
            raise ValueError(f'exogenous mismatch {method}@{row["frame"]}')
        if row['true_dpp_abs_error'] > 1e-12:
            raise ValueError(f'true_dpp mismatch {method}@{row["frame"]}')
        physical += sum(row['physical_violations'].values())
        changed += (row['action']['b'] != past['action']['b'] or row['action']['l'] != past['action']['l'])
        if original and any(row[field] != past[field] for field in ('action', 'after_state_hash')):
            raise ValueError(f'frozen original differs from archive {method}@{row["frame"]}')
    return {'frames': len(rows), 'exogenous_mismatches': 0, 'physical_violations': physical,
            'distinct_discrete_actions': changed,
            'max_true_dpp_abs_error': max(row['true_dpp_abs_error'] for row in rows)}


def profile(variant, hardware, gate):
    from analysis.run_scale_3x10_pretrained_dnn import paper_legacy_config, verify_serial_gpu
    from analysis.run_scale_3x10_true_dpp import legacy_workloads
    from analysis.run_search_ablation import build_exogenous_tape
    from analysis.run_solver_objective_audit import atomic_json, atomic_jsonl
    from analysis.scale_3x10_pretrained_trajectory import run_trajectory as c_trajectory
    from analysis.scale_3x10_topk_trajectory import run_trajectory as topk_trajectory
    from analysis.scale_3x10_trajectory import execute_trajectory

    affinity = os.sched_getaffinity(0)
    if len(affinity) != 1:
        raise RuntimeError('profile requires a single host core affinity')
    before = verify_serial_gpu()
    cfg = paper_legacy_config(FRAMES)
    loads = legacy_workloads(cfg, FRAMES, SEED)
    tape = build_exogenous_tape(cfg, FRAMES, SEED)
    weights, weight_receipt = checkpoint()
    references, pooled_sha = archived_probe(POOLED, tuple(TOPK), prefix=FRAMES)
    cold, cold_sha = archived_probe(COLD, OTHER, prefix=FRAMES)
    references.update(cold)
    target = ROOT / 'profiles' / variant
    target.mkdir(parents=True, exist_ok=True)
    wall_started = time.perf_counter()
    methods = {}
    for method in METHODS:
        verify_serial_gpu()
        start = time.perf_counter()
        ref = references['legacy', method]
        hashes = [row['exogenous_hash'] for row in ref]
        kwargs = {'legacy_tape': tape, 'profile': True, 'expected_hashes': hashes}
        if method in TOPK:
            rows = topk_trajectory('legacy', SEED, TOPK[method], cfg, loads,
                                   checkpoint=weights, k_fixed=5, **kwargs)
        elif method == 'C_trueDPP_b16':
            rows = c_trajectory('legacy', SEED, method, cfg, loads, **kwargs)
        else:
            with native_profile() as measurements:
                rows = execute_trajectory('legacy', SEED, method, cfg, loads, legacy_tape=tape)
            for row, parts in zip(rows, measurements, strict=True):
                parts['other_ms'] = row['decision_ms'] - sum(parts.values())
                row.update(parts)
        for row in rows:
            row['method'] = method
            if (min(row[key] for key in TIMERS) < 0
                    or abs(sum(row[key] for key in TIMERS) - row['decision_ms']) > 1e-6):
                raise ValueError(f'failed timing additivity {method}@{row["frame"]}')
        check = check_frames(rows, ref, original=variant == 'original', method=method)
        methods[method] = {**phase_metrics(rows), **check, 'elapsed_seconds': time.perf_counter() - start}
        atomic_jsonl(target / f'{method}.jsonl', rows)
        print(f'{variant} {method}: {methods[method]["decision_mean_ms"]:.2f} ms, '
              f'{methods[method]["decision_le_150_ms_rate"]:.2%} ≤ 150 ms', flush=True)
    result = {'variant': variant, 'gpu_gate': gate, 'gpu': hardware, 'affinity': sorted(affinity),
              'before_cuda_processes': before, 'after_cuda_processes': verify_serial_gpu(),
              'solver_sources': solver_receipts(variant), 'weight': weight_receipt,
              'archive_frames_sha256': {'pooled': pooled_sha, 'native': cold_sha},
              'elapsed_seconds': time.perf_counter() - wall_started, 'methods': methods}
    atomic_json(target / 'summary.json', result)


def phase_metrics(rows):
    import numpy as np

    decision = np.asarray([row['decision_ms'] for row in rows])
    leo = np.asarray([row['leo_users_by_bs'] for row in rows])
    counts = leo.sum(axis=0)
    bs_energy = np.asarray([row['bs_node_energy_j'] for row in rows])
    result = {
        'decision_mean_ms': float(decision.mean()),
        'decision_p95_ms': float(np.percentile(decision, 95)),
        'decision_le_150_ms_rate': float((decision <= 150).mean()),
        'delay_penalty_s': float(np.mean([row['cost_mean_seconds'] for row in rows])),
        'mean_backlog_mbit': float(np.mean([row['backlog_total_mbit'] for row in rows])),
        'final_backlog_mbit': rows[-1]['backlog_total_mbit'],
        'bs_energy_j_per_bs_frame': float(bs_energy.mean()),
        'leo_jain': float(counts.sum() ** 2 / (len(counts) * np.dot(counts, counts))) if np.any(counts) else None,
        'leo_by_bs': leo.mean(axis=0).tolist(),
    }
    if TIMERS[0] in rows[0]:
        result.update({key: float(np.mean([row[key] for row in rows])) for key in TIMERS})
    return result


def regression_job(key, spec, weight):
    from analysis.scale_3x10_topk_trajectory import run_trajectory

    arm, method = key
    cfg, workloads, mask, tape, hashes = spec
    start = time.perf_counter()
    rows = run_trajectory(arm, SEED, TOPK[method], cfg, workloads, mask, legacy_tape=tape,
                          checkpoint=weight, profile=arm == 'legacy', k_fixed=5, expected_hashes=hashes)
    for row in rows:
        row['method'] = method
    return rows, time.perf_counter() - start


def regression(hardware, gate, workers):
    from collections import Counter
    from analysis.run_scale_3x10_pretrained_dnn import phase_inputs, run_tasks
    from analysis.run_scale_3x10_true_dpp import HORIZONS, physical_cores, read_json, window_bounds
    from analysis.run_solver_objective_audit import atomic_json, atomic_jsonl

    base = read_json(POOLED / 'manifest.json')['identity']
    base = dict(base, evaluation_seeds=[SEED])
    inputs, _, _ = phase_inputs(base, with_archive_summary=False)
    methods = tuple(TOPK)[1:]
    ref, exogenous_sha = archived_probe(POOLED, methods)
    w, weight_receipt = checkpoint()
    target = ROOT / 'closed_loop'
    target.mkdir(exist_ok=True)
    schedule = {(arm, method): ((arm, method), inputs[arm, SEED], w)
                for arm in HORIZONS for method in methods}
    result = {}

    def persist(key, output):
        rows, elapsed = output
        check = check_frames(rows, ref[key], method=key)
        if check['physical_violations'] or any(row['fallback_selected'] for row in rows):
            raise ValueError(f'physical/fallback regression {key}')
        before, after = phase_metrics(ref[key]), phase_metrics(rows)
        late = sorted(set(before) & set(after) - set(TIMERS) - {'leo_by_bs'})
        delta = {k: after[k] - before[k] for k in late if isinstance(before[k], (int, float))
                 and not k.startswith('decision_')}
        corrections = Counter()
        for row in rows:
            corrections.update(row['solver_rounding_corrections'])
        raw_excess = {name: max(row['solver_rounding_max_raw_excess'][name] for row in rows)
                      for name in corrections}
        label = '/'.join(key)
        windows = {
            window: {'baseline': phase_metrics(ref[key][start:stop]), 'fast': phase_metrics(rows[start:stop])}
            for window, (start, stop) in window_bounds(key[0], len(rows)).items()
        }
        result[label] = {**check, 'baseline': before, 'fast': after, 'performance_delta': delta,
                         'solver_rounding_corrections': dict(corrections), 'raw_max_excess': raw_excess,
                         'windows': windows,
                         'elapsed_seconds': elapsed}
        atomic_jsonl(target / ('-'.join(key) + '.jsonl'), rows)
        print(f'closed loop {label}: {len(rows)} verified frames', flush=True)

    started = time.perf_counter()
    run_tasks(schedule, regression_job, workers, physical_cores(), persist)
    atomic_json(target / 'summary.json', {'gpu': hardware, 'gpu_gate': gate,
                                        'weights': weight_receipt, 'archive_frames_sha256': exogenous_sha,
                                        'solver_sources': solver_receipts('fast'), 'arms': result,
                                        'wall_seconds': time.perf_counter() - started})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('profile', 'regression'), required=True)
    parser.add_argument('--variant', choices=('original', 'fast'), default='fast')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--gate-log', type=Path, default=os.environ.get('LDA_GPU_GATE_LOG'))
    args = parser.parse_args()
    if args.gate_log is None or (args.stage == 'regression' and args.variant != 'fast'):
        parser.error('a host gate is required; regression supports the fast solver')
    configure_variant(args.variant)
    from analysis.run_scale_3x10_true_dpp import require_gpu
    from analysis.run_solver_objective_audit import OutputLock

    hardware, receipt = require_gpu(args.gate_log)
    with OutputLock(ROOT):
        if args.stage == 'profile':
            profile(args.variant, hardware, receipt)
        else:
            regression(hardware, receipt, args.workers)


if __name__ == '__main__':
    main()
