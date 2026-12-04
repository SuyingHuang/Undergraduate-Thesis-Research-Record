"""Paired 3×10 closed-loop audit. Launch from the host after formal_gpu_gate."""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
from itertools import combinations
import json
import multiprocessing
import os
from pathlib import Path
import time

import numpy as np
import torch

from analysis.run_search_ablation import build_exogenous_tape
from analysis.run_solver_objective_audit import (
    OutputLock, _interval, _json_bytes, atomic_json, atomic_jsonl, digest,
    git_identity, gpu_identity, software_identity, source_hashes, write_csv,
)
from config import SystemConfig
from run_sweeps import platform_config, platform_pass_mask, platform_workloads


RESULT_ROOT = Path('results/solver_objective_diagnostics_20261202/scale_3x10_true_dpp')
PROTOCOL_PATH = Path('tmp/lda-rf-continuous-c033dc292190/protocol.json')
CALIBRATION_SOURCE = Path('results/v1-research-evidence-20261203/rf-prefix/'
                          'rf-paired-continuous-baseline-rework-2/review/prefix/manifest.json')
CALIBRATION_SOURCE_SHA = '049ce6a61cf2e6dfbd8ffab4ca7e5cbde4c00ee681051f8eb75f5c3a43780eda'
PREFIX_MASK_SHA = '447315a9ead56e7817b80dc2b5cc846818aaf643cc447ae6622e586ef3d55e79'
SCALES = {'Q_ref': 753822.7996027403, 'PAoI_ref': 14.261291125341119,
          'E_ref': 70223.63028913195}
GPU_UUID = 'GPU-9bd37703-4d1f-1565-6e12-6630229223e5'
SCHEMA = 'lda-3x10-true-dpp-v1'
SEEDS = (42, 123, 456)
METHODS = {
    'legacy': ('LDA_G1', 'LDA_trueDPP', 'A_G1_b16', 'A_trueDPP_interleave_b16',
               'C_trueDPP_b16', 'COB', 'MTD'),
    'rf': ('LDA_G1', 'LDA_trueDPP', 'A_trueDPP_interleave_b16',
           'C_trueDPP_b16', 'COB', 'MTD'),
}
HORIZONS = {'legacy': 512, 'rf': 128}
DNN_METHODS = {'LDA_G1', 'LDA_trueDPP', 'A_G1_b16', 'A_trueDPP_interleave_b16'}
TRUE_DPP_METHODS = {'LDA_trueDPP', 'A_trueDPP_interleave_b16', 'C_trueDPP_b16'}
EXACT_DPP_ATOL = 1e-12
METRIC_KEYS = (
    'delay_penalty_s', 'mean_backlog_mbit', 'final_backlog_mbit',
    'mean_backlog_mbit_per_ue', 'final_backlog_mbit_per_ue', 'backlog_positive_rate',
    'bs_energy_j_per_bs_frame', 'bs_over_180_j_rate', 'bs_virtual_mean_j',
    'bs_virtual_final_j', 'bs_virtual_max_final_j', 'mean_leo_users',
    'online_updates', 'online_update_frames', 'delta_t_first', 'delta_t_final',
    'fallback_selected', 'fallback_cob', 'fallback_mtd', 'mean_candidate_count',
    'decision_mean_ms', 'decision_p95_ms', 'decision_le_150_ms_rate',
)


def checksum(value):
    return hashlib.sha256(_json_bytes(value)).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def prepare_protocol():
    """Validate the full frozen RF inputs, then bind the requested prefix scales."""
    protocol, cfg, binding = platform_config(PROTOCOL_PATH)
    source_hash = digest(CALIBRATION_SOURCE)
    if source_hash != CALIBRATION_SOURCE_SHA:
        raise ValueError('archived requested RF calibration manifest checksum mismatch')
    archived = read_json(CALIBRATION_SOURCE)
    calibration = archived['calibration']
    calibration_bytes = json.dumps(calibration, indent=2, allow_nan=False).encode()
    calibration_hash = hashlib.sha256(calibration_bytes).hexdigest()
    if (calibration_hash != archived['calibration_sha256']
            or calibration['binding'] != archived['binding']
            or any(calibration['binding'][key] != binding[key] for key in (
                'protocol_sha256', 'scene_sha256', 'snapshot_manifest_sha256', 'backend'))
            or calibration['scales'] != SCALES
            or any(archived['config'][name] != value for name, value in SCALES.items())):
        raise ValueError('requested RF scales or frozen input binding mismatch')
    for name, value in SCALES.items():
        setattr(cfg, name, value)
    cfg.calibration_id = 'platform_' + archived['calibration_sha256']
    mask = platform_pass_mask(cfg, protocol)
    full_hash = hashlib.sha256(mask.tobytes()).hexdigest()
    prefix = mask[:128]
    prefix_hash = hashlib.sha256(prefix.tobytes()).hexdigest()
    if (full_hash != protocol['pass_window']['mask_sha256_uint8']
            or prefix_hash != PREFIX_MASK_SHA
            or np.flatnonzero(prefix).tolist() != list(range(34, 108))):
        raise ValueError('frozen full or first-128 pass mask discrepancy')
    rf = {
        'protocol_path': str(PROTOCOL_PATH.resolve()),
        'protocol_sha256': binding['protocol_sha256'],
        'scene_path': str(Path(cfg.spaceagent_scenario).resolve()),
        'scene_sha256': binding['scene_sha256'],
        'snapshot_root': str(Path(cfg.spaceagent_root).resolve()),
        'snapshot_manifest_sha256': binding['snapshot_manifest_sha256'],
        'calibration_archive_path': str(CALIBRATION_SOURCE.resolve()),
        'calibration_archive_sha256': source_hash,
        'calibration_file_sha256_reconstructed': calibration_hash,
        'embedded_calibration_canonical_sha256': checksum(calibration),
        'calibration_scales': SCALES,
        'calibration_archived_smoke': calibration['smoke'],
        'calibration_archived_frames': calibration['frames'],
        'calibration_archived_seeds': calibration['seeds'],
        'pass_mask_full_sha256_uint8': full_hash,
        'pass_mask_first_128_sha256_uint8': prefix_hash,
        'pass_mask_first_128': prefix.tolist(),
        'pass_mask_matches_first_128': True,
    }
    return protocol, cfg, rf, mask


def arm_config(cfg):
    """Bind the paper-scale defaults without touching SystemConfig on disk."""
    cfg.I, cfg.J = 3, 10
    cfg.L_mean, cfg.L_std = 12e6, 3e6
    cfg.hidden_dim, cfg.coordinate_search_rounds = 640, 3
    cfg.dnn_device = 'cuda:0'
    cfg._update_bandwidth_params()
    observed = cfg.batch_size, cfg.memory_capacity, cfg.train_interval, cfg.online_training_enabled
    if observed != (64, 1024, 5, True):
        raise ValueError(f'production training defaults drifted: {observed}')
    return cfg


def window_bounds(arm, frames):
    windows = ({'full512': (0, 512), 'first_half': (0, 256), 'second_half': (256, 512)}
               if arm == 'legacy' else
               {'continuous_all': (0, 128), 'pass_window': (34, 108), 'post_pass': (108, 128)})
    return {name: [start, min(stop, frames)] for name, (start, stop) in windows.items()
            if start < frames}


def legacy_workloads(cfg, frames, seed):
    values = np.random.RandomState(seed).normal(0, cfg.L_std, (frames, cfg.I, cfg.J))
    return np.maximum(0, cfg.L_mean + values)


def require_gpu(gate_log):
    if (os.environ.get('LDA_EXPECTED_GPU_UUID') != GPU_UUID
            or os.environ.get('CUDA_VISIBLE_DEVICES') != GPU_UUID):
        raise RuntimeError('set the environments from systemd/formal-gpu.env on the host')
    receipt = gate_log.read_text(encoding='utf-8')
    if f'Formal GPU gate: PASS - {GPU_UUID} is healthy and mapped exclusively as cuda:0' not in receipt:
        raise ValueError(f'gate PASS receipt for the pinned RTX 4090 missing in {gate_log}')
    os.environ['LDA_GPU_GATE_LOG'] = str(gate_log.resolve())
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    configure_torch()
    hardware = gpu_identity('cuda:0')
    if (not hardware['cuda_available'] or torch.cuda.device_count() != 1
            or hardware['name'] != 'NVIDIA GeForce RTX 4090'
            or (hardware['uuid'] or '').removeprefix('GPU-') != GPU_UUID.removeprefix('GPU-')):
        raise RuntimeError(f'pinned formal RTX 4090 not verified: {hardware}')
    return hardware, {'path': str(gate_log.resolve()), 'sha256': digest(gate_log), 'status': 'PASS'}


def configure_torch():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def physical_cores():
    """Choose one allowed logical CPU from each physical core."""
    cores = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        topology = Path(f'/sys/devices/system/cpu/cpu{cpu}/topology')
        try:
            key = tuple((topology / name).read_text().strip()
                        for name in ('physical_package_id', 'core_id'))
        except OSError:
            key = (cpu,)
        cores.setdefault(key, cpu)
    return list(cores.values())


def initialize_worker(cores, counter):
    with counter.get_lock():
        cpu = cores[counter.value]
        counter.value += 1
    os.sched_setaffinity(0, {cpu})
    configure_torch()


def run_chunk(job, config, workloads, mask, legacy_tape):
    from analysis.scale_3x10_trajectory import execute_trajectory

    arm, seed, method = job
    started = time.perf_counter()
    rows = execute_trajectory(arm, seed, method, config, workloads, mask,
                              legacy_tape=legacy_tape)
    return rows, time.perf_counter() - started


def validate_chunk(chunk, identity_hash, arm, seed, method, expected_hashes, pass_mask):
    from analysis.scale_3x10_trajectory import hash_inputs

    job = arm, seed, method
    rows = chunk['records']
    if (chunk.get('schema') != SCHEMA or chunk.get('identity_sha256') != identity_hash
            or chunk.get('key') != list(job) or len(rows) != len(expected_hashes)
            or not np.isfinite(chunk['elapsed_seconds']) or chunk['elapsed_seconds'] < 0):
        raise ValueError(f'checkpoint identity, frame count or time mismatch: {job}')
    max_error = 0.0
    for index, (row, expected) in enumerate(zip(rows, expected_hashes, strict=True)):
        where = (*job, index)
        if (row['arm'], row['seed'], row['method'], row['frame']) != where:
            raise ValueError(f'checkpoint frame key mismatch: {where}')
        if row['exogenous_hash'] != expected or hash_inputs(row) != expected:
            raise ValueError(f'checkpoint exogenous hash mismatch: {where}')
        if arm == 'rf' and (row['pass_available'] != bool(pass_mask[index])
                            or row['reference_relay_tx_power_w'] != 10.0):
            raise ValueError(f'checkpoint RF pass mismatch: {where}')
        if any(row['physical_violations'].values()):
            raise ValueError(f'checkpoint physical bound violated: {where} {row["physical_violations"]}')
        if not 1 <= row['candidate_count'] or ('b16' in method and row['candidate_count'] > 16):
            raise ValueError(f'checkpoint candidate budget violated: {where}')
        if (row['online_updates'] > 3 or row['online_updates'] < 0
                or bool(row['online_updates']) != row['online_update_frame']
                or (row['online_updates'] and (arm == 'rf' or method not in DNN_METHODS
                                             or index < 255 or index % 5))):
            raise ValueError(f'checkpoint online update schedule mismatch: {where}')
        if method in TRUE_DPP_METHODS:
            err = row['true_dpp_abs_error']
            if err is None or not np.isfinite(err) or err < 0 or err > EXACT_DPP_ATOL:
                raise ValueError(f'true DPP replay error above absolute 1e-12: {where} {err}')
            max_error = max(err, max_error)
        if (row['fallback_selected'] != (row['fallback_winner'] in ('COB', 'MTD'))
                or any(not np.isfinite(row[key]) for key in ('cost_mean_seconds', 'decision_ms',
                                                             'backlog_total_mbit'))):
            raise ValueError(f'checkpoint decision metrics malformed: {where}')
    return max_error


def summarize_window(rows):
    """One seed and one window as the unit of paired analysis."""
    backlog = np.array([row['backlog_total_mbit'] for row in rows])
    backlog_ue = np.array([row['backlog_per_user_mbit'] for row in rows])
    energy = np.array([row['bs_node_energy_j'] for row in rows])
    virtual = np.array([row['bs_virtual_queue_j'] for row in rows])
    decision = np.array([row['decision_ms'] for row in rows])
    leo = np.array([row['leo_users'] for row in rows])
    histogram = {'0': leo == 0, '1': leo == 1, '2': leo == 2,
                 '3..5': (leo >= 3) & (leo <= 5), '>=6': leo >= 6}
    winners = [row['fallback_winner'] for row in rows]
    return {
        'delay_penalty_s': float(np.mean([row['cost_mean_seconds'] for row in rows])),
        'mean_backlog_mbit': float(backlog.mean()), 'final_backlog_mbit': float(backlog[-1]),
        'mean_backlog_mbit_per_ue': float(backlog_ue.mean()),
        'final_backlog_mbit_per_ue': float(backlog_ue[-1]),
        'backlog_positive_rate': float((backlog > 0).mean()),
        'backlog_gt_1_bit_rate': float((backlog > 1e-6).mean()),
        'bs_energy_j_per_bs_frame': float(energy.mean()),
        'bs_over_180_j_rate': float((energy > 180).mean()),
        'bs_virtual_mean_j': float(virtual.mean()),
        'bs_virtual_final_j': float(virtual[-1].mean()),
        'bs_virtual_max_final_j': float(virtual[-1].max()),
        'bs_virtual_by_station_final_j': virtual[-1].tolist(),
        'mean_leo_users': float(leo.mean()),
        'leo_histogram': {name: int(mask.sum()) for name, mask in histogram.items()},
        'online_updates': sum(row['online_updates'] for row in rows),
        'online_update_frames': sum(row['online_update_frame'] for row in rows),
        'delta_t_first': rows[0]['delta_t_before'], 'delta_t_final': rows[-1]['delta_t_after'],
        'fallback_selected': sum(row['fallback_selected'] for row in rows),
        'fallback_cob': winners.count('COB'), 'fallback_mtd': winners.count('MTD'),
        'mean_candidate_count': float(np.mean([row['candidate_count'] for row in rows])),
        'decision_mean_ms': float(decision.mean()),
        'decision_p95_ms': float(np.percentile(decision, 95)),
        'decision_le_150_ms_rate': float((decision <= 150).mean()),
    }


def describe(values):
    return dict(_interval(list(values.values())), values_by_seed=values)


def summarize(chunks):
    summary = []
    groups = defaultdict(dict)
    for chunk in chunks:
        arm, seed, method = chunk['key']
        records = chunk['records']
        for window, (start, stop) in window_bounds(arm, len(records)).items():
            stats = summarize_window(records[start:stop])
            row = {'arm': arm, 'seed': seed, 'method': method, 'window': window,
                   'frame_start': start, 'frame_stop_exclusive': stop,
                   'frames': stop - start, **stats}
            summary.append(row)
            groups[arm, window].setdefault(method, {})[seed] = row
    intervals, pairs = [], []
    for (arm, window), methods in groups.items():
        for key in METRIC_KEYS:
            values = {method: {seed: stats[key] for seed, stats in by_seed.items()
                               if stats[key] is not None} for method, by_seed in methods.items()}
            for method, by_seed in values.items():
                if by_seed:
                    intervals.append(dict(arm=arm, window=window, method=method, metric=key,
                                          **describe(by_seed)))
            for left, right in combinations(values, 2):
                by_seed = {seed: value - values[right][seed]
                           for seed, value in values[left].items() if seed in values[right]}
                if by_seed:
                    pairs.append(dict(arm=arm, window=window, first=left, second=right,
                                      metric=key, **describe(by_seed)))
    return summary, intervals, pairs


def runtime_estimate(chunks, workers, wall_seconds):
    estimates = []
    for chunk in chunks:
        arm, seed, method = chunk['key']
        elapsed = chunk['elapsed_seconds']
        records = chunk['records']
        frames = np.array([row['frame_elapsed_ms'] / 1000 for row in records])
        startup = max(0, elapsed - float(frames.sum()))
        rates = {}
        if arm == 'rf' and len(records) > 34:
            rates = {'pass_mean_seconds': float(frames[34:108].mean()),
                     'non_pass_mean_seconds': float(np.r_[frames[:34], frames[108:]].mean())}
            frame_seconds = 74 * rates['pass_mean_seconds'] + 54 * rates['non_pass_mean_seconds']
        else:
            frame_seconds = HORIZONS[arm] * float(frames.mean())
        projected = frame_seconds + startup
        estimates.append({'arm': arm, 'seed': seed, 'method': method,
                          'observed_frames': len(records), 'observed_seconds': elapsed,
                          'startup_seconds': startup, 'mean_frame_seconds': float(frames.mean()),
                          'projected_seconds_per_seed': projected, **rates})
    jobs = sorted([row['projected_seconds_per_seed'] for row in estimates for _ in SEEDS],
                  reverse=True)
    lanes = [0.0] * workers
    for duration in jobs:
        index = min(range(workers), key=lanes.__getitem__)
        lanes[index] += duration
    return {'scope': ('short-prefix extrapolation; late legacy training and long-horizon '
                      'state changes are unsampled'),
            'smoke_workers': workers, 'smoke_wall_seconds': wall_seconds,
            'projected_work_seconds': sum(jobs), 'projected_serial_seconds': sum(jobs),
            'projected_makespan_seconds_at_smoke_workers': max(lanes), 'methods': estimates}


def protected_sources():
    sources = source_hashes()
    for name in ('main.py', 'run_sweeps.py', 'analysis/run_scale_3x10_true_dpp.py',
                 'analysis/scale_3x10_trajectory.py', 'tests/test_scale_3x10_true_dpp.py'):
        if Path(name).is_file():
            sources[name] = digest(name)
    return sources


def load_chunk(path, identity_hash, job, expected, mask):
    chunk = read_json(path)
    if chunk.pop('checksum', None) != checksum(chunk):
        raise ValueError(f'checkpoint checksum mismatch: {path}')
    validate_chunk(chunk, identity_hash, *job, expected, mask)
    return chunk


def publish(output, chunks, paths, identity_hash, manifest, smoke):
    summary, intervals, pairs = summarize(chunks)
    atomic_jsonl(output / 'frames.jsonl', (row for chunk in chunks for row in chunk['records']))
    atomic_json(output / 'summary.json', {'rows': summary, 'method_intervals': intervals,
                                         'paired_unit': 'environment seed'})
    write_csv(output / 'summary.csv', summary)
    atomic_json(output / 'pair_differences.json', {'rows': pairs, 'difference': 'first - second',
                                                 'paired_unit': 'environment seed'})
    write_csv(output / 'pair_differences.csv', pairs)
    names = ('frames.jsonl', 'summary.json', 'summary.csv', 'pair_differences.json',
             'pair_differences.csv')
    rows = [row for chunk in chunks for row in chunk['records']]
    if smoke:
        estimate = runtime_estimate(chunks, manifest['identity']['workers'], manifest['wall_seconds'])
        atomic_json(output / 'runtime_estimate.json', estimate)
        names += ('runtime_estimate.json',)
    manifest.update(
        status='complete', total_frames=len(rows),
        exogenous_pairing={'mismatches': 0, 'rows_compared_to_independent_tape': len(rows)},
        physical_violations={key: 0 for row in rows for key in row['physical_violations']},
        true_dpp_max_abs_error=max((row['true_dpp_abs_error'] for row in rows
                                    if row['true_dpp_abs_error'] is not None), default=None),
        true_dpp_atol=EXACT_DPP_ATOL,
        online_updates_by_chunk={'/'.join(map(str, chunk['key'])):
                                 sum(row['online_updates'] for row in chunk['records'])
                                 for chunk in chunks},
        checksums={'aggregates': {name: digest(output / name) for name in names},
                   'chunks': {path.name: digest(path) for path in paths}},
        chunk_elapsed_seconds={path.name: chunk['elapsed_seconds']
                               for path, chunk in zip(paths, chunks, strict=True)},
    )
    atomic_json(output / 'manifest.json', manifest)
    atomic_json(output / 'complete.json', {'identity_sha256': identity_hash,
                                          'status': 'complete', 'checksums': manifest['checksums']})


def run(args):
    from analysis.scale_3x10_trajectory import exogenous_reference

    begun = time.perf_counter()
    hardware, gate = require_gpu(args.gate_log)
    arms = tuple(args.arms)
    horizons = {'legacy': args.smoke_legacy_frames, 'rf': args.smoke_rf_frames} if args.smoke else HORIZONS
    seeds = SEEDS[:1] if args.smoke else SEEDS
    output = args.output or (RESULT_ROOT / 'smoke' if args.smoke else RESULT_ROOT)
    root = RESULT_ROOT.resolve()
    output = output.resolve()
    if not output.is_relative_to(root) or (args.smoke and output == root):
        raise ValueError('use an isolated path under the reserved 3×10 result directory')
    protocol, rf_cfg, binding, mask = prepare_protocol() if 'rf' in arms else (None, None, None, None)
    configs = {'legacy': arm_config(SystemConfig())}
    configs['legacy'].channel_backend = 'legacy'
    if rf_cfg is not None:
        configs['rf'] = arm_config(rf_cfg)
    for arm in arms:
        configs[arm].sim_frames = horizons[arm]
    cores = physical_cores()
    if not 1 <= args.workers <= len(cores):
        raise ValueError(f'workers must be within 1..{len(cores)} physical CPU cores')
    available = os.sched_getaffinity(0)
    if args.workers == 1:
        os.sched_setaffinity(0, {cores[0]})
    jobs = [(arm, seed, method) for arm in arms for seed in seeds for method in METHODS[arm]]
    identity = {
        'schema': SCHEMA, 'smoke': args.smoke, 'seeds': list(seeds),
        'arms': {arm: {'frames': horizons[arm], 'methods': list(METHODS[arm]),
                       'windows': window_bounds(arm, horizons[arm]),
                       'config': vars(configs[arm])} for arm in arms},
        'rf_binding': binding, 'policy_seed_equals_environment_seed': True,
        'weights': 'default seeded initialization; no pretrained weights',
        'sources_sha256': protected_sources(), 'git': git_identity(),
        'gpu': hardware, 'software': software_identity(), 'workers': args.workers,
        'cpu_affinity_per_worker': cores[:args.workers],
        'threads': {name: os.environ.get(name) for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS',
                    'OPENBLAS_NUM_THREADS', 'CUBLAS_WORKSPACE_CONFIG', 'PYTHONHASHSEED')},
    }
    identity = json.loads(_json_bytes(identity))
    identity_hash = checksum(identity)
    output.mkdir(parents=True, exist_ok=True)
    with OutputLock(output):
        identity_path = output / 'identity.json'
        if identity_path.is_file():
            if read_json(identity_path) != identity:
                raise ValueError('resume identity mismatch')
        else:
            allowed = {'.solver-objective-audit.lock', 'provenance'}
            if any(path.name not in allowed and not path.name.startswith('identity.json.tmp.')
                   and not (output == root and path.is_dir() and path.name.startswith('smoke'))
                   for path in output.iterdir()):
                raise FileExistsError('nonempty output without a matching run identity')
            atomic_json(identity_path, identity)
        (output / 'complete.json').unlink(missing_ok=True)
        disk = output / 'chunks'
        disk.mkdir(exist_ok=True)
        paths = {job: disk / f'{job[0]}-{job[1]}-{job[2]}.json' for job in jobs}
        if set(disk.glob('*.json')) - set(paths.values()):
            raise ValueError('unexpected checkpoint in chunk directory')
        manifest = {'status': 'running', 'identity_sha256': identity_hash, 'identity': identity,
                    'gpu_gate': gate, 'expected_chunks': len(jobs), 'complete_chunks': 0}
        manifest_path = output / 'manifest.json'
        atomic_json(manifest_path, manifest)
        recovered, errors = {}, {}
        references, tapes, workloads = {}, {}, {}
        try:
            for arm in arms:
                cfg, count = configs[arm], horizons[arm]
                for seed in seeds:
                    key = arm, seed
                    if arm == 'legacy':
                        workloads[key] = legacy_workloads(cfg, count, seed)
                        tapes[key] = build_exogenous_tape(cfg, count, seed)
                    else:
                        workloads[key] = platform_workloads(protocol, seed)[:count].copy()
                        tapes[key] = None
                    reference = exogenous_reference(cfg, workloads[key], seed, legacy_tape=tapes[key])
                    references[key] = [row['exogenous_hash'] for row in reference]
                    if len(references[key]) != count:
                        raise ValueError(f'incomplete independent exogenous tape: {key}')
                    if arm == 'rf' and [row['pass_available'] for row in reference] != mask[:count].tolist():
                        raise ValueError(f'independent RF tape pass discrepancy: {key}')

            def persist(job, result):
                rows, seconds = result
                chunk = {'schema': SCHEMA, 'identity_sha256': identity_hash, 'key': list(job),
                         'elapsed_seconds': seconds, 'records': rows}
                try:
                    validate_chunk(chunk, identity_hash, *job, references[job[:2]], mask)
                except Exception:
                    failed = output / 'failed'
                    failed.mkdir(exist_ok=True)
                    atomic_json(failed / paths[job].name, chunk)
                    raise
                atomic_json(paths[job], dict(chunk, checksum=checksum(chunk)))
                recovered[job] = chunk
                manifest.update(complete_chunks=len(recovered), last_key=list(job))
                atomic_json(manifest_path, manifest)
                print(f'{len(recovered)}/{len(jobs)} verified {job} ({seconds:.2f}s)', flush=True)

            for job, path in paths.items():
                if path.is_file():
                    recovered[job] = load_chunk(path, identity_hash, job, references[job[:2]], mask)
            manifest['complete_chunks'] = len(recovered)
            atomic_json(manifest_path, manifest)
            pending = [job for job in jobs if job not in recovered]
            if args.workers > 1:
                # Occupy workers with the long legacy chunks before short RF
                # cases, keeping the canonical presentation order in outputs.
                def schedule(job):
                    arm, _, method = job
                    family = 0 if method.startswith('LDA_') else 1 if 'b16' in method else 2
                    return arm != 'legacy', family

                pending.sort(key=schedule)

            def parameters(job):
                arm = job[0]
                values = workloads[job[:2]]
                pass_prefix = mask[:len(values)] if arm == 'rf' else None
                return configs[arm], values, pass_prefix, tapes[job[:2]]

            if args.workers == 1:
                for job in pending:
                    persist(job, run_chunk(job, *parameters(job)))
            elif pending:
                context = multiprocessing.get_context('spawn')
                counter = context.Value('i', 0)
                with ProcessPoolExecutor(max_workers=args.workers, mp_context=context,
                                         initializer=initialize_worker,
                                         initargs=(cores, counter)) as executor:
                    futures = {executor.submit(run_chunk, job, *parameters(job)): job for job in pending}
                    for future in as_completed(futures):
                        job = futures[future]
                        try:
                            persist(job, future.result())
                        except Exception as error:
                            errors['/'.join(map(str, job))] = repr(error)
                            print(f'FAILED {job}: {error}', flush=True)
                if errors:
                    raise RuntimeError(f'{len(errors)} chunk(s) failed; see manifest')
            manifest['wall_seconds'] = time.perf_counter() - begun
            publish(output, [recovered[job] for job in jobs], list(paths.values()),
                    identity_hash, manifest, args.smoke)
        except Exception as error:
            manifest.update(status='failed', error=repr(error), failed_chunks=errors,
                            wall_seconds=time.perf_counter() - begun)
            atomic_json(manifest_path, manifest)
            raise
        finally:
            os.sched_setaffinity(0, available)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gate-log', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--smoke', action='store_true', help='seed 42 only, for timing and input checks')
    parser.add_argument('--smoke-legacy-frames', type=int, default=6)
    parser.add_argument('--smoke-rf-frames', type=int, default=40)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--arms', nargs='+', choices=tuple(METHODS), default=list(METHODS))
    args = parser.parse_args(argv)
    if not 1 <= args.smoke_legacy_frames <= 512 or not 1 <= args.smoke_rf_frames <= 128:
        parser.error('invalid smoke horizon')
    if len(set(args.arms)) != len(args.arms) or (not args.smoke and tuple(args.arms) != tuple(METHODS)):
        parser.error('only smoke mode may select a subset of arms')
    run(args)


if __name__ == '__main__':
    main()
