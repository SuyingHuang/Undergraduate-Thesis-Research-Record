"""Resumable upper-objective and coordinate-search ablation on the frozen tape."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from analysis.run_search_ablation import (
    build_config, build_exogenous_tape, exogenous_hash,
)
from analysis.run_solver_objective_audit import (
    OutputLock, WINDOWS, _interval, _json_bytes, _window_bounds, _window_metrics,
    atomic_json, atomic_jsonl, digest, execute_trajectory, frame_input_hash,
    git_identity, gpu_identity, prepare_weights, private_env_factory,
    software_identity, source_hashes, trajectory_workloads, write_csv,
)
from core.agents.lda_agent import resolve_dnn_device

PROTOCOL = 'upper-objective-search-ablation-v1'
RESULT_ROOT = Path('results/solver_objective_diagnostics_20261202')
DEFAULT_BASELINE = RESULT_ROOT / 'closed_loop_formal'
DEFAULT_OUTPUT = RESULT_ROOT / 'true_dpp_ablation_formal'
LOADS = ('default', 'high', 'step')
SEED_PAIRS = ((101, 7101), (202, 7202), (303, 7303), (404, 7404), (505, 7505))
BASELINES = ('A', 'C', 'Oracle_G1', 'Oracle_trueDPP')
TREATMENTS = {
    'A_trueDPP_b8': ('A', 'true_dpp', 'sequential', 8),
    'C_trueDPP_b8': ('C', 'true_dpp', 'sequential', 8),
    'A_G1_interleave_b16': ('A', 'linear', 'interleaved', 16),
    'A_trueDPP_interleave_b8': ('A', 'true_dpp', 'interleaved', 8),
    'A_trueDPP_interleave_b16': ('A', 'true_dpp', 'interleaved', 16),
}
METRICS = (
    'cost_mean_seconds', 'backlog_total_mbit_mean', 'backlog_total_mbit_last',
    'bs_energy_sum_j', 'bs_virtual_queue_max_j_end', 'bs_over_180_j_ratio',
    'decision_ms_mean', 'decision_ms_p95', 'decision_ms_max', 'decision_le_150_ms_ratio',
)
ARCHIVED_METHODS = (*BASELINES, 'A0', 'B')
SOURCE = 'analysis/run_true_dpp_ablation.py'
EQUIVALENCE_TEST = 'tests/test_true_dpp_ablation.py'


def checksum(value):
    return hashlib.sha256(_json_bytes(value)).hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def observed_input_hash(row):
    rates = row['channels']
    return exogenous_hash(row['workload_bits'], rates['R_bs_bps'],
                          rates['R_sat_bps'], rates['T_prop_s'])


def load_baseline(root):
    """Verify the immutable archive and lift its per-frame pairing keys."""
    manifest_path = root / 'manifest.json'
    manifest = read_json(manifest_path)
    complete = read_json(root / 'complete.json')
    protocol = manifest['protocol']
    if (manifest.get('status') != 'complete' or complete.get('status') != 'complete'
            or manifest['checksums'] != complete['checksums']
            or manifest['coverage'] != complete['coverage']
            or checksum(manifest['identity']) != manifest['identity_sha256']
            or manifest['identity_sha256'] != complete['identity_sha256']
            or manifest['coverage']['complete_chunks'] != 90
            or manifest['prefix_verification']['verified_chunks'] != 90
            or protocol['frames'] != 64 or protocol['budget'] != 8
            or protocol['channel_backend'] != 'legacy'
            or protocol['step_from_frame'] != 8 or protocol['step_multiplier'] != 1.5
            or tuple(map(tuple, protocol['seed_pairs'])) != SEED_PAIRS
            or tuple(protocol['loads']) != LOADS
            or set(protocol['methods']) != set(ARCHIVED_METHODS)):
        raise ValueError('closed-loop baseline protocol or completion receipt mismatch')
    raw_path = root / 'frames.jsonl'
    raw_digest = digest(raw_path)
    if raw_digest != manifest['checksums']['aggregates']['frames.jsonl']:
        raise ValueError('closed-loop baseline frames.jsonl checksum mismatch')
    hashes, records, seen = {}, [], set()
    train_seeds = dict(SEED_PAIRS)
    with raw_path.open() as stream:
        for line in stream:
            row = json.loads(line)
            seed, load, method, frame = (row[key] for key in ('seed', 'load', 'method', 'frame'))
            key = seed, load, frame
            if (seed not in train_seeds or row['train_seed'] != train_seeds[seed]
                    or load not in LOADS or method not in ARCHIVED_METHODS
                    or not 0 <= frame < 64 or (key, method) in seen):
                raise ValueError(f'invalid archived frame key {key}/{method}')
            seen.add((key, method))
            hashed = observed_input_hash(row)
            if row['exogenous_hash'] != hashed or hashes.setdefault(key, hashed) != hashed:
                raise ValueError(f'archived exogenous hash mismatch {key}/{method}')
            if method in BASELINES:
                records.append(row)
    if len(seen) != 5760 or len(hashes) != 960 or len(records) != 3840:
        raise ValueError('closed-loop baseline has incomplete frame coverage')
    provenance = {
        'path': str(root), 'manifest_sha256': digest(manifest_path),
        'complete_sha256': digest(root / 'complete.json'), 'frames_sha256': raw_digest,
        'identity_sha256': manifest['identity_sha256'], 'methods': list(BASELINES),
        'all_archive_rows_verified': len(seen), 'unique_archive_inputs': len(hashes),
    }
    return manifest, hashes, records, provenance


def validate_chunk(chunk, path, identity_hash, job, expected_hashes):
    seed, train_seed, load, name = job
    if (chunk.get('identity_sha256') != identity_hash or chunk.get('key') != list(job)
            or chunk.get('status') != 'complete'):
        raise ValueError(f'checkpoint metadata mismatch at {path}')
    method, objective, order, budget = TREATMENTS[name]
    rows = chunk['records']
    if len(rows) != len(expected_hashes):
        raise ValueError(f'checkpoint frame count mismatch at {path}')
    max_error = 0.0
    for frame, (row, expected_hash) in enumerate(zip(rows, expected_hashes)):
        if (row['seed'], row['train_seed'], row['load'], row['method'], row['frame']) != (
                seed, train_seed, load, name, frame):
            raise ValueError(f'checkpoint frame identity mismatch at {path}/{frame}')
        if (row['exogenous_hash'] != expected_hash or row['tape_hash'] != expected_hash
                or row['baseline_exogenous_hash'] != expected_hash
                or observed_input_hash(row) != expected_hash):
            raise ValueError(f'archived exogenous hash mismatch at {path}/{frame}')
        search = row['search_record']
        used = search['used']
        if (row['upper_objective_mode'] != objective or row['coordinate_proposal_order'] != order
                or row['budget'] != budget or row['search_cap'] != budget
                or search['budget'] != budget or row['candidate_count'] != used
                or not 1 <= used <= budget or search['search_limit'] != budget - 2
                or search['reserved_fallback'] != 2
                or search['search_used'] > search['search_limit']
                or (method == 'A' and search['climb_used'] != 0)
                or (method == 'C' and search['climb_used'] != used)):
            raise ValueError(f'checkpoint score mode or budget ledger mismatch at {path}/{frame}')
        charged = 0
        for event in search['events']:
            charged += event['new']
            if charged != event['used_after']:
                raise ValueError(f'checkpoint candidate charges mismatch at {path}/{frame}')
        if charged != used or sum(search[f'{phase}_used'] for phase in
                                  ('search', 'climb', 'fallback')) != used:
            raise ValueError(f'checkpoint candidate charges mismatch at {path}/{frame}')
        if frame and (row['before'] != rows[frame - 1]['after']
                      or row['state_hash'] != rows[frame - 1]['after_state_hash']):
            raise ValueError(f'noncontiguous checkpoint state at {path}/{frame}')
        active = row['true_dpp_analytic'] if objective == 'true_dpp' else row['G1']
        if row['active_score'] != active:
            raise ValueError(f'checkpoint active objective mismatch at {path}/{frame}')
        if objective == 'true_dpp':
            max_error = max(max_error, abs(active - row['true_dpp']))
            if max_error > 1e-12:
                raise ValueError(f'analytic DPP replay difference exceeds 1e-12 at {path}/{frame}')
    if chunk['selected_action_dpp_max_abs_error'] != max_error:
        raise ValueError(f'checkpoint DPP error receipt mismatch at {path}')


def read_chunk(path, identity_hash, job, expected_hashes):
    chunk = read_json(path)
    declared_checksum = chunk.pop('checksum', None)
    if declared_checksum != checksum(chunk):
        raise ValueError(f'checkpoint checksum mismatch at {path}')
    validate_chunk(chunk, path, identity_hash, job, expected_hashes)
    return chunk


def execute_treatment(cfg, seed, train_seed, load, name, weight, warmup, workloads,
                      tape, hashes, device, env_factory):
    method, objective, order, budget = TREATMENTS[name]
    cfg.upper_objective_mode = objective
    cfg.coordinate_proposal_order = order
    began = time.perf_counter()
    rows = execute_trajectory(cfg, seed, train_seed, load, method, len(workloads),
                              weight, warmup, workloads=workloads, tape=tape,
                              device=device, env_factory=env_factory)
    max_error = 0.0
    for row, archived_hash in zip(rows, hashes):
        row.update(
            method=name, agent=method, budget=budget, search_cap=budget,
            upper_objective_mode=objective, coordinate_proposal_order=order,
            baseline_exogenous_hash=archived_hash, trajectory_source='treatment',
        )
        if objective == 'true_dpp':
            max_error = max(max_error, abs(row['true_dpp_analytic'] - row['true_dpp']))
        else:
            row['active_score'] = row['G1']
    return rows, time.perf_counter() - began, max_error


def prepare_summary(rows, frames):
    windows = {name: list(_window_bounds(name, frames)) for name in WINDOWS}
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['seed'], row['load'], row['method']].append(row)
    summary = []
    for (seed, load, method), group in sorted(grouped.items()):
        group.sort(key=lambda row: row['frame'])
        if [row['frame'] for row in group] != list(range(frames)):
            raise ValueError(f'incomplete summary input {seed}/{load}/{method}')
        for window, (start, end) in windows.items():
            selected = group[start:end]
            values = _window_metrics(selected)
            energies = np.asarray([row['bs_node_energy_j'] for row in selected])
            timings = np.asarray([row['decision_ms'] for row in selected])
            above_limit = energies > 180.0
            summary.append({
                'seed': seed, 'load': load, 'train_seed': group[0]['train_seed'],
                'method': method, 'window': window, 'frame_start': start, 'frame_end': end,
                'frames': end - start,
                'trajectory_source': 'archived' if method in BASELINES else 'treatment',
                'bs_over_180_j_ratio': float(above_limit.mean()),
                'bs_over_180_j_by_station': above_limit.mean(axis=0).tolist(),
                'bs_over_180_j_count': int(above_limit.sum()),
                'bs_station_frames': int(above_limit.size),
                'decision_ms_p95': float(np.percentile(timings, 95)),
                'decision_ms_max': float(timings.max()),
                'decision_le_150_ms_ratio': float((timings <= 150.0).mean()),
                **values,
            })
    return summary, windows


def seed_statistics(summary, seeds):
    groups = defaultdict(dict)
    for row in summary:
        groups[row['load'], row['window'], row['method']][row['seed']] = row
    methods = (*BASELINES, *TREATMENTS)
    intervals, paired, interaction = [], [], []
    for load, window in sorted({key[:2] for key in groups}):
        records = {method: groups[load, window, method] for method in methods}
        if any(set(group) != set(seeds) for group in records.values()):
            raise ValueError(f'incomplete paired seed sets at {load}/{window}')
        for metric in METRICS:
            values = {method: np.asarray([records[method][seed][metric] for seed in seeds])
                      for method in methods}
            base = {'load': load, 'window': window, 'metric': metric}
            for method in methods:
                intervals.append(dict(base, method=method, **describe(seeds, values[method])))
            for second, first in combinations(methods, 2):
                diff = values[first] - values[second]
                statistics = describe(seeds, diff)
                statistics['mean_difference'] = statistics.pop('mean')
                statistics['std_difference'] = statistics.pop('std')
                paired.append(dict(
                    base, first=first, second=second, difference=f'{first}-{second}',
                    mean_first=float(values[first].mean()), mean_second=float(values[second].mean()),
                    **statistics,
                ))
            effect = ((values['A_trueDPP_interleave_b16'] - values['A_G1_interleave_b16'])
                      - (values['A_trueDPP_b8'] - values['A']))
            interaction.append(dict(base, **describe(seeds, effect)))
    return intervals, paired, interaction


def describe(seeds, values):
    return dict(_interval(values.tolist()),
                values_by_seed={str(seed): float(value) for seed, value in zip(seeds, values)})


def result_identity(args, baseline, provenance, static, frozen_path, pairs, loads,
                    weights, device, cfg):
    sources = source_hashes()
    for path in (SOURCE, EQUIVALENCE_TEST):
        if Path(path).is_file():
            sources[path] = digest(path)
    previous_sources = baseline['identity']['source_sha256']
    for path in sources:
        if path == 'core/env.py' or path.startswith('core/optimizers/'):
            if sources[path] != previous_sources.get(path):
                raise ValueError(f'frozen physical environment or optimizer changed: {path}')
    hardware = gpu_identity(device)
    gate = {
        'log': os.environ.get('LDA_GPU_GATE_LOG'),
        'sha256': os.environ.get('LDA_GPU_GATE_SHA256'),
    }
    if args.device == 'cuda' and (
            hardware['name'] != 'NVIDIA GeForce RTX 4090'
            or not hardware['uuid'] or not hardware['expected_uuid']
            or hardware['uuid'].removeprefix('GPU-') != hardware['expected_uuid'].removeprefix('GPU-')
            or hardware['visible_devices'] != hardware['expected_uuid']
            or not gate['log'] or len(gate['sha256'] or '') != 64):
        raise RuntimeError('CUDA run did not resolve to the host gate GPU')
    return {
        'protocol': PROTOCOL, 'device': str(device), 'gpu': hardware,
        'software': software_identity() | {'protocol': PROTOCOL}, 'git': git_identity(),
        'seed_pairs': [list(pair) for pair in pairs], 'loads': list(loads),
        'frames': args.frames, 'treatments': {
            name: dict(zip(('agent', 'upper_objective_mode', 'coordinate_proposal_order', 'budget'), spec))
            for name, spec in TREATMENTS.items()},
        'baseline': provenance,
        'frozen_parameters': {
            'path': str(frozen_path), 'sha256': digest(frozen_path),
            'arguments': static['source_arguments'], 'calibration_id': cfg.calibration_id,
            'channel_backend': 'legacy', 'resource_solver': cfg.resource_solver,
            'old_bs_policy': cfg.old_bs_policy, 'step_from_frame': 8,
            'mean_multiplier_from_step_frame': 1.5, 'bs_energy_limit_j': cfg.E_max_BS,
            'minimum_offload_workload_bits': baseline['protocol']['min_offload_workload_bits'],
        },
        'source_sha256': sources, 'weights': weights,
        'leo_patch_sha256': sources['core/optimizers/leo_optimizer.py'],
        'cuda_workspace_config': os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
        'gpu_gate': gate,
    }


def publish(output, identity, identity_hash, chunks, paths, prior, adjustments, args,
            started, start_unix, previous_start, started_perf):
    rows = [row for chunk in chunks for row in chunk['records']]
    summary, windows = prepare_summary(rows + prior, args.frames)
    seeds = [pair[0] for pair in identity['seed_pairs']]
    intervals, paired, interaction = seed_statistics(summary, seeds)
    atomic_jsonl(output / 'frames.jsonl', rows)
    definitions = {
        'interval': 'descriptive seed-paired 95% Student t',
        'bs_over_180_j_ratio': 'count of BS-frame cells strictly above 180 J / all BS-frame cells',
        'decision_le_150_ms_ratio': 'fraction of individual frames at or below 150 ms',
        'decision_ms_mean': ('wall time for select_action including its CUDA completion sync, '
                             'excluding online training and separate transition verification'),
    }
    atomic_json(output / 'summary.json', {
        'windows_zero_based_end_exclusive': windows, 'definitions': definitions,
        'rows': summary, 'method_intervals': intervals,
    })
    write_csv(output / 'summary.csv', summary)
    atomic_json(output / 'pair_differences.json', {
        'definitions': definitions, 'rows': paired,
        'interaction_definition': '(true_dpp_interleaved_b16 - G1_interleaved_b16) '
                                  '- (true_dpp_sequential_b8 - G1_sequential_b8)',
        'factorial_interaction': interaction,
    })
    write_csv(output / 'pair_differences.csv', paired)
    aggregates = ('frames.jsonl', 'summary.json', 'summary.csv',
                  'pair_differences.json', 'pair_differences.csv')
    chunk_index = {
        path.name: {'sha256': digest(path), 'rows': len(chunk['records']),
                    'elapsed_seconds': chunk['elapsed_seconds'],
                    'key': chunk['key'], 'exogenous_mismatches': 0,
                    'selected_action_dpp_max_abs_error': chunk['selected_action_dpp_max_abs_error']}
        for path, chunk in zip(paths, chunks)
    }
    checksums = {'aggregates': {name: digest(output / name) for name in aggregates},
                 'chunks': {name: entry['sha256'] for name, entry in chunk_index.items()}}
    manifest = {
        'status': 'complete', 'identity': identity, 'identity_sha256': identity_hash,
        'protocol': PROTOCOL, 'gpu': identity['gpu'], 'software': identity['software'],
        'checksums': checksums, 'chunks': chunk_index, 'complete_chunks': len(chunks),
        'evidence_counts': {'frames': len(rows), 'archived_comparison_frames': len(prior),
                            'summary_rows': len(summary), 'pair_statistics': len(paired)},
        'exogenous_verification': {
            'archived_frame_sha256': identity['baseline']['frames_sha256'],
            'all_archive_rows_recomputed': identity['baseline']['all_archive_rows_verified'],
            'unique_matched_inputs': len(seeds) * len(identity['loads']) * args.frames,
            'matched_treatment_rows': len(rows), 'mismatches': 0,
            'rechecked_on_resume': True, 'frame_input_fields': [
                'workload_bits', 'R_bs_bps', 'R_sat_bps', 'T_prop_s']},
        'workload_adjustments': {'count': len(adjustments), 'tasks': adjustments},
        'window_bounds': windows, 'metrics': definitions,
        'selected_action_dpp_max_abs_error': max(
            chunk['selected_action_dpp_max_abs_error'] for chunk in chunks),
        'started_unix': previous_start, 'last_started_unix': start_unix,
        'finished_unix': time.time(), 'wall_seconds': time.perf_counter() - started_perf,
        'chunk_seconds_total': sum(chunk['elapsed_seconds'] for chunk in chunks),
        'processed_before_resume': started, 'gpu_gate': identity['gpu_gate'],
    }
    atomic_json(output / 'manifest.json', manifest)
    atomic_json(output / 'complete.json', {
        'status': 'complete', 'identity_sha256': identity_hash,
        'checksums': checksums, 'complete_chunks': len(chunks),
    })


def run(args):
    started_perf = time.perf_counter()
    start_unix = time.time()
    output, baseline_path = args.output.resolve(), args.baseline.resolve()
    protected = (baseline_path, DEFAULT_BASELINE.resolve(),
                 *((RESULT_ROOT / name).resolve() for name in
                   ('static', 'static-audit', 'static-gpu-smoke', 'provenance')))
    if any(output == path or output in path.parents or path in output.parents
           for path in protected):
        raise ValueError('choose an independent output directory')
    if output == DEFAULT_OUTPUT.resolve() and (
            args.device != 'cuda' or args.frames != 64 or args.seed is not None or args.load is not None):
        raise ValueError('the formal destination requires CUDA and the full protocol')
    if args.device == 'cuda':
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    device = resolve_dnn_device(args.device)
    baseline, archive_hashes, prior, provenance = load_baseline(baseline_path)
    frozen_path = Path(baseline['identity']['manifest']['path'])
    static = read_json(frozen_path)
    if digest(frozen_path) != baseline['identity']['manifest']['sha256']:
        raise ValueError('frozen parameters checksum does not match the baseline')
    pairs = [pair for pair in SEED_PAIRS if args.seed in (None, pair[0])]
    loads = LOADS if args.load is None else (args.load,)
    weights, paths = prepare_weights(static, pairs)
    for key, weight in weights.items():
        if weight['sha256'] != baseline['identity']['weights'][key]['sha256']:
            raise ValueError(f'archived baseline weight changed for train seed {key}')
    settings = argparse.Namespace(**static['source_arguments'])
    settings.frames, settings.device = args.frames, str(device)
    cfg = build_config(settings, 8)
    cfg.channel_backend = 'legacy'
    cfg.policy_seed = settings.policy_seed
    identity = result_identity(args, baseline, provenance, static, frozen_path, pairs,
                               loads, weights, device, cfg)
    identity_hash = checksum(identity)
    jobs = [(seed, train_seed, load, name) for seed, train_seed in pairs
            for load in loads for name in TREATMENTS]
    output.mkdir(parents=True, exist_ok=True)
    identity_path = output / 'identity.json'
    lock_name = '.solver-objective-audit.lock'
    if not identity_path.exists() and any(
            path.name != lock_name and not path.name.startswith('identity.json.tmp.')
            for path in output.iterdir()):
        raise FileExistsError('nonempty output has no ablation identity')
    with OutputLock(output):
        if identity_path.exists():
            if read_json(identity_path) != identity:
                raise ValueError('ablation output has a different experiment identity')
        else:
            atomic_json(identity_path, identity)
        (output / 'complete.json').unlink(missing_ok=True)
        chunk_dir = output / 'chunks'
        chunk_dir.mkdir(exist_ok=True)
        expected_files = {f'{seed}-{load}-{name}.json'
                          for seed, _, load, name in jobs}
        if any(path.name not in expected_files for path in chunk_dir.glob('*.json')):
            raise ValueError('output contains checkpoints outside the treatment matrix')
        manifest_path = output / 'manifest.json'
        old_manifest = read_json(manifest_path) if manifest_path.exists() else {}
        previous_start = old_manifest.get('started_unix', start_unix)
        running = {'status': 'running', 'identity': identity, 'identity_sha256': identity_hash,
                   'started_unix': previous_start, 'last_started_unix': start_unix,
                   'expected_chunks': len(jobs), 'complete_chunks': 0}
        atomic_json(manifest_path, running)
        chunks, chunk_paths, adjustments = [], [], []
        tapes, workload_cache = {}, {}
        existing = 0
        clone_environment = private_env_factory()

        def env_factory(treatment_cfg, seed):
            env = clone_environment(treatment_cfg, seed)
            env.cfg.upper_objective_mode = treatment_cfg.upper_objective_mode
            env.cfg.coordinate_proposal_order = treatment_cfg.coordinate_proposal_order
            env.cfg.eval_budget = treatment_cfg.eval_budget
            return env

        try:
            for job in jobs:
                seed, train_seed, load, name = job
                if seed not in tapes:
                    tapes[seed] = build_exogenous_tape(cfg, args.frames, seed)
                tape = tapes[seed]
                key = seed, load
                if key not in workload_cache:
                    fixes = []
                    workloads = trajectory_workloads(cfg, args.frames, seed + 7777, load,
                                                     adjustments=fixes)
                    expected_hashes = [archive_hashes[seed, load, t] for t in range(args.frames)]
                    for t, (workload, entry) in enumerate(zip(workloads, tape)):
                        if frame_input_hash(workload, entry) != expected_hashes[t]:
                            raise ValueError(f'frozen input mismatch at {seed}/{load}/{t}')
                    expected_fixes = [record for record in baseline['workload_adjustments']['tasks']
                                      if (record['seed'], record['load']) == key
                                      and record['frame'] < args.frames]
                    fixes = [dict(record, seed=seed, load=load) for record in fixes]
                    if fixes != expected_fixes:
                        raise ValueError(f'workload adjustments disagree with baseline at {seed}/{load}')
                    adjustments.extend(fixes)
                    workload_cache[key] = workloads, expected_hashes
                workloads, expected_hashes = workload_cache[key]
                path = chunk_dir / f'{seed}-{load}-{name}.json'
                if path.exists():
                    existing += 1
                else:
                    treatment_cfg = build_config(settings, TREATMENTS[name][3])
                    treatment_cfg.policy_seed = settings.policy_seed
                    rows, seconds, error = execute_treatment(
                        treatment_cfg, seed, train_seed, load, name, paths[train_seed],
                        settings.warmup, workloads, tape, expected_hashes, device, env_factory,
                    )
                    chunk = {'identity_sha256': identity_hash, 'status': 'complete',
                             'key': list(job), 'records': rows,
                             'elapsed_seconds': seconds, 'selected_action_dpp_max_abs_error': error}
                    validate_chunk(chunk, path, identity_hash, job, expected_hashes)
                    chunk['checksum'] = checksum(chunk)
                    atomic_json(path, chunk)
                chunk = read_chunk(path, identity_hash, job, expected_hashes)
                chunks.append(chunk)
                chunk_paths.append(path)
                running.update(complete_chunks=len(chunks), last_key=chunk['key'])
                atomic_json(manifest_path, running)
                print(f'{len(chunks)}/{len(jobs)} verified {seed}/{load}/{name}', flush=True)
            selected_seeds = {seed for seed, _ in pairs}
            prior = [row for row in prior if row['seed'] in selected_seeds
                     and row['load'] in loads and row['frame'] < args.frames]
            publish(output, identity, identity_hash, chunks, chunk_paths, prior, adjustments,
                    args, existing, start_unix, previous_start, started_perf)
        except Exception as error:
            running.update(status='failed', error=str(error), failed_unix=time.time())
            atomic_json(manifest_path, running)
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--baseline', type=Path, default=DEFAULT_BASELINE)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--frames', type=int, default=64)
    seeds = parser.add_mutually_exclusive_group()
    seeds.add_argument('--seed', type=int, choices=[seed for seed, _ in SEED_PAIRS])
    seeds.add_argument('--all-seeds', action='store_true', help='include every frozen seed (default)')
    loads = parser.add_mutually_exclusive_group()
    loads.add_argument('--load', choices=LOADS)
    loads.add_argument('--all-loads', action='store_true', help='include every frozen load (default)')
    args = parser.parse_args(argv)
    if not 1 <= args.frames <= 64:
        parser.error('frames must be between 1 and 64')
    run(args)


if __name__ == '__main__':
    main()
