"""Run the unified 3×10 study with frozen reference inputs and resumable chunks."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from functools import wraps
import json
import os
from pathlib import Path
import time

import numpy as np

from analysis.run_scale_3x10_pretrained_dnn import run_tasks, verify_serial_gpu
from analysis.run_scale_3x10_true_dpp import (
    GPU_UUID, HORIZONS, checksum, physical_cores, read_json, require_gpu, window_bounds,
)
from analysis.run_solver_objective_audit import (
    OutputLock, atomic_json, atomic_jsonl, digest, git_identity, software_identity, write_csv,
)
from analysis.scale_3x10_topk_trajectory import BUDGETS, HEURISTIC_B8, TOPK_B1, TOPK_B8, TOPK_B16
from analysis.scale_3x10_trajectory import hash_inputs

ROOT = Path('results/solver_objective_diagnostics_20261202/formal_3x10_unified_5seed')
ACCEPTED = ROOT.with_name('bs_optimizer_speedup') / 'manifest.json'
SCHEMA = 'formal-3x10-unified-5seed-v1'
TOPK = {HEURISTIC_B8: HEURISTIC_B8, 'A_equiv_pooled_topk_b1': TOPK_B1,
        'A_equiv_pooled_topk_b8': TOPK_B8, 'A_equiv_pooled_topk_b16': TOPK_B16}
METHODS = ('LDA_G1', 'COB', 'MTD', HEURISTIC_B8, 'C_trueDPP_b16',
           'A_equiv_pooled_topk_b1', 'A_equiv_pooled_topk_b8', 'A_equiv_pooled_topk_b16',
           'LDA_trueDPP')
NATIVE_DNN = ('LDA_G1', 'LDA_trueDPP')
DNN = frozenset((*NATIVE_DNN, *(name for name in TOPK if name != HEURISTIC_B8)))
TRUE_DPP = frozenset((*TOPK, 'C_trueDPP_b16', 'LDA_trueDPP'))
LIMITS = {'sat_energy': 80.0, 'sat_frequency': 2e9, 'bs_frequency': 4e9}
COMPONENTS = ('dnn_forward_ms', 'bs_opt_ms', 'leo_opt_ms', 'other_ms')
PROFILE_SEED = 42
PROFILE_FRAMES = 32


def source_snapshot():
    paths = (Path('config.py'), Path('run_sweeps.py'), Path('scripts/formal_gpu_gate'),
             Path('systemd/formal-gpu.env'),
             *sorted(Path('core').rglob('*.py')), *sorted(Path('utils').rglob('*.py')),
             *sorted(Path('analysis').glob('*.py')))
    sources = {str(path): digest(path) for path in paths}
    accepted = read_json(ACCEPTED)['fast_solvers']
    for name, receipt in accepted.items():
        path = f'core/optimizers/{name}.py'
        if sources[path] != receipt['sha256']:
            raise ValueError(f'current solver differs from the accepted KKT source: {path}')
    return sources


def reference_key(arm, seed):
    return f'{arm}/{seed}'


def path_for(output, job):
    arm, seed, method = job
    return output / 'chunks' / arm / f'seed{seed}' / f'{method}.json'


def receipt(path):
    return {'path': str(path.resolve()), 'bytes': path.stat().st_size, 'sha256': digest(path)}


def write_sealed(path, payload):
    atomic_json(path, dict(payload, checksum=checksum(payload)))


def read_sealed(path):
    payload = read_json(path)
    if payload.pop('checksum', None) != checksum(payload):
        raise ValueError(f'checksum mismatch: {path}')
    return payload


def strict_excess(row):
    quantities = {
        'sat_energy': row['sat_node_energy_j'],
        'sat_frequency': row['sat_node_frequency_hz'],
        'bs_frequency': [*row['bs_node_frequency_hz'], *row['bs_old_node_frequency_hz']],
    }
    result = {}
    for name, values in quantities.items():
        values = np.asarray(values, dtype=float)
        if not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError(f'nonfinite or negative resource quantities: {name}')
        result[name] = max(0.0, float(values.max(initial=0.0)) - LIMITS[name])
    return result


def validate_rows(job, rows, hashes, pass_mask):
    """Check each raw committed frame against its input-only reference and limits."""
    arm, seed, method = job
    if not rows or len(rows) != len(hashes):
        raise ValueError(f'incomplete trajectory: {job}, {len(rows)} vs {len(hashes)}')
    previous = None
    max_error = 0.0
    for frame, (row, expected) in enumerate(zip(rows, hashes, strict=True)):
        where = (*job, frame)
        if (row['arm'], row['seed'], row['method'], row['frame']) != where:
            raise ValueError(f'frame identifier mismatch: {where}')
        if row['exogenous_hash'] != expected or hash_inputs(row) != expected:
            raise ValueError(f'exogenous mismatch: {where}')
        if previous is not None and row['state_hash'] != previous:
            raise ValueError(f'state chain mismatch: {where}')
        previous = row['after_state_hash']
        if arm == 'rf' and (row['pass_available'] != bool(pass_mask[frame])
                            or row['reference_relay_tx_power_w'] != 10.0):
            raise ValueError(f'frozen RF pass mismatch: {where}')
        expected_device = 'cuda:0' if method in DNN else 'cpu'
        if row['compute_device'] != expected_device:
            raise ValueError(f'unexpected compute device: {where} {row["compute_device"]}')
        excess = strict_excess(row)
        if (any(excess.values()) or any(row['physical_raw_excess'].values())
                or any(row['physical_violations'].values())):
            raise ValueError(f'physical limit exceeded without tolerance: {where} {excess}')
        if any(row.get('solver_rounding_corrections', {}).values()):
            raise ValueError(f'rounding correction used: {where}')
        count = row['candidate_count']
        budget = BUDGETS[TOPK[method]] if method in TOPK else 16 if method == 'C_trueDPP_b16' else None
        if count < 1 or (budget is not None and count > budget):
            raise ValueError(f'candidate budget exceeded: {where}')
        if method in TOPK:
            search = row['search_record']
            if (row['fallback_selected'] or search['fallback_used'] or search['reserved_fallback']
                    or row['candidate_audit']['evaluated']):
                raise ValueError(f'Top-k evaluated a fallback: {where}')
            if budget == 1 and (count != 1 or search['rounds'] or search['direct_used'] != 1):
                raise ValueError(f'direct Top-k did not use exactly one candidate: {where}')
        updates = row['online_updates']
        if (not 0 <= updates <= 3 or bool(updates) != row['online_update_frame']
                or (updates and (method not in NATIVE_DNN or arm == 'rf' or frame < 255 or frame % 5))):
            raise ValueError(f'wrong online update schedule: {where}')
        if method in TRUE_DPP:
            error = row['true_dpp_abs_error']
            if error is None or not np.isfinite(error) or not 0 <= error <= 1e-12:
                raise ValueError(f'true_dpp posterior does not match: {where} {error}')
            max_error = max(max_error, error)
        if not all(np.isfinite(row[field]) and row[field] >= 0 for field in
                   ('decision_ms', 'cost_mean_seconds', 'backlog_total_mbit', 'frame_elapsed_ms')):
            raise ValueError(f'nonfinite latency, penalty or queue: {where}')
    if method in TOPK and method in DNN:
        initial = rows[0].get('initial_parameter_sha256')
        if not initial or initial != rows[-1].get('final_parameter_sha256'):
            raise ValueError(f'frozen actor changed: {job}')
    return max_error


def load_chunk(output, identity_sha, job, hashes, pass_mask):
    chunk = read_sealed(path_for(output, job))
    if not (chunk['schema'] == SCHEMA and chunk['identity_sha256'] == identity_sha
            and chunk['key'] == list(job) and np.isfinite(chunk['elapsed_seconds'])
            and chunk['elapsed_seconds'] >= 0):
        raise ValueError(f'chunk identity, key or elapsed seconds mismatch: {job}')
    max_error = validate_rows(job, chunk['records'], hashes, pass_mask)
    return chunk, max_error


@contextmanager
def profile_native(method):
    """Instrument existing call sites in-process; never patch production files."""
    import core.agents.lda_agent as native
    from analysis import scale_3x10_trajectory as replay

    previous_cls = replay._AGENT_CLASSES[method]
    features, proposals = native.get_input_vector, native.generate_candidates
    samples, timer = [], {}

    def record_features(*args, **kwargs):
        timer['forward_started'] = time.perf_counter()
        return features(*args, **kwargs)

    def record_proposals(*args, **kwargs):
        if 'forward_started' in timer:
            started = timer.pop('forward_started')
            timer['dnn_forward_ms'] += (time.perf_counter() - started) * 1e3
        return proposals(*args, **kwargs)

    def record_solver(solve, key):
        @wraps(solve)
        def timed(*args, **kwargs):
            started = time.perf_counter()
            try:
                return solve(*args, **kwargs)
            finally:
                timer[key] += (time.perf_counter() - started) * 1e3
        return timed

    class Profiled(previous_cls):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            # The baselines use the fixed-action route, not optimize_multi_candidate.
            calls = ('optimize_batched', 'optimize_vectorized') if method in ('COB', 'MTD') else (
                'optimize_multi_candidate', 'optimize_multi_candidate')
            for optimizer, call, key in zip((self.bs_opt, self.leo_opt), calls, COMPONENTS[1:3],
                                            strict=True):
                setattr(optimizer, call, record_solver(getattr(optimizer, call), key))

        def select_action(self, *args, **kwargs):
            timer.clear()
            timer.update(dict.fromkeys(COMPONENTS[:3], 0.0))
            action = super().select_action(*args, **kwargs)
            if method in NATIVE_DNN and ('forward_started' in timer or not timer['dnn_forward_ms']):
                raise ValueError(f'DNN feature/forward time was not captured: {method}')
            samples.append(timer.copy())
            return action

    replay._AGENT_CLASSES[method] = Profiled
    if method in NATIVE_DNN:
        native.get_input_vector, native.generate_candidates = record_features, record_proposals
    try:
        yield samples
    finally:
        replay._AGENT_CLASSES[method] = previous_cls
        native.get_input_vector, native.generate_candidates = features, proposals


def run_trajectory(job, spec, hashes, weights, *, profile=False):
    from analysis.scale_3x10_topk_trajectory import run_trajectory as run_topk
    from analysis.scale_3x10_trajectory import execute_trajectory

    arm, seed, method = job
    cfg, loads, mask, tape = (spec[k] for k in ('cfg', 'workloads', 'pass_mask', 'legacy_tape'))
    if cfg.resource_solver != 'coupled' or cfg.old_bs_policy != 'legacy':
        raise ValueError(f'incompatible resource solver configuration: {job}')
    if method in TOPK:
        rows = run_topk(arm, seed, TOPK[method], cfg, loads, mask, legacy_tape=tape,
                        checkpoint=weights if method in DNN else None, expected_hashes=hashes,
                        k_fixed=5, profile=profile)
        for row in rows:
            row['method'] = method
    elif profile:
        with profile_native(method) as samples:
            rows = execute_trajectory(arm, seed, method, cfg, loads, mask, legacy_tape=tape)
        for row, sample in zip(rows, samples, strict=True):
            row.update(sample, other_ms=row['decision_ms'] - sum(sample.values()))
    else:
        rows = execute_trajectory(arm, seed, method, cfg, loads, mask, legacy_tape=tape)
    return rows


def timed_job(job, spec, hashes, weights):
    started = time.perf_counter()
    return run_trajectory(job, spec, hashes, weights), time.perf_counter() - started


def validate_prefix(rows, reference):
    keys = ('exogenous_hash', 'action', 'state_hash', 'after_state_hash', 'after')
    if len(rows) != PROFILE_FRAMES or len(reference) != PROFILE_FRAMES:
        raise ValueError('incomplete single-core profile prefix')
    for row, prior in zip(rows, reference, strict=True):
        differs = [key for key in keys if row[key] != prior[key]]
        if differs:
            raise ValueError(f'profile prefix mismatch at {row["method"]} frame {row["frame"]}: {differs}')
        if (any(not np.isfinite(row[key]) or row[key] < 0 for key in COMPONENTS)
                or abs(sum(row[key] for key in COMPONENTS) - row['decision_ms']) > 1e-6):
            raise ValueError(f'profile components are invalid at {row["method"]} frame {row["frame"]}')


def jobs():
    from analysis.formal_3x10_unified_inputs import SEEDS

    return [(arm, seed, method) for arm in HORIZONS for seed in SEEDS for method in METHODS]


def read_reference(output, identity_sha):
    ref = read_sealed(output / 'exogenous_reference.json')
    if ref['identity_sha256'] != identity_sha:
        raise ValueError('exogenous reference was produced for a different run identity')
    return ref['hashes']


def ensure_identity(output, sources):
    manifest = read_json(output / 'manifest.json')
    identity = manifest['identity']
    if (identity['schema'] != SCHEMA or manifest['identity_sha256'] != checksum(identity)
            or identity['sources_sha256'] != sources):
        raise ValueError('manifest identity, current experiment source or current core changed')
    for item in manifest['read_receipts']:
        if receipt(Path(item['path'])) != item:
            raise ValueError(f'read-only experiment input changed: {item["path"]}')
    return manifest


def evaluate(output, hardware, gate, workers, limit):
    from analysis.formal_3x10_unified_inputs import (
        SEEDS, expected_hashes, prepare_inputs, prepare_weights, verify_teacher_isolation,
    )

    sources = source_snapshot()
    started = time.perf_counter()
    checkpoint_started = time.perf_counter()
    weights, offline = prepare_weights(output)
    prep_seconds = time.perf_counter() - checkpoint_started
    specs, rf = prepare_inputs()
    hashes = {reference_key(*key): list(values) for key, values in expected_hashes(specs).items()}
    frozen_inputs = [Path(rf[name]) for name in ('protocol_path', 'scene_path', 'calibration_archive_path')]
    frozen_inputs.extend(weights.values())
    frozen_inputs.extend(Path(item['path']) for item in offline['teacher_label_receipts'].values())
    frozen_inputs.extend(Path(item['path']) for item in offline['source_archive_receipts'])
    readonly = [receipt(path) for path in frozen_inputs]
    isolation = verify_teacher_isolation(hashes, offline)
    rf_mask = rf['pass_mask_first_128']
    identity = {
        'schema': SCHEMA, 'seeds': list(SEEDS), 'methods': list(METHODS),
        'horizons': HORIZONS, 'window_bounds': {arm: window_bounds(arm, horizon)
                                               for arm, horizon in HORIZONS.items()},
        'sources_sha256': sources, 'accepted_solver_manifest': receipt(ACCEPTED),
        'rf_binding': rf, 'weights': offline['checkpoints_by_seed'],
        'teacher_isolation': isolation, 'offline_training_spec': offline['training_spec'],
        'teacher_label_receipts': offline['teacher_label_receipts'],
        'legacy_workloads': {'I': 3, 'J': 10, 'L_mean': 12e6, 'L_std': 3e6},
        'protocol': {'solver': 'coupled', 'old_bs_policy': 'legacy', 'MTD_k_sat_per_BS': 2,
                     'native_training': True, 'rf_online_updates_expected': 0,
                     'paper_hidden_dim': 640, 'wide_coordinate_rounds': 3,
                     'topk_fallback': False, 'topk_k_fixed': 5},
        'exogenous_sha256': checksum(hashes), 'device_uuid': GPU_UUID,
        'cpu_math_threads': {name: os.environ.get(name)
                             for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')},
    }
    identity_sha = checksum(identity)
    manifest_path = output / 'manifest.json'
    if manifest_path.exists():
        manifest = ensure_identity(output, sources)
        if manifest['identity_sha256'] != identity_sha or read_reference(output, identity_sha) != hashes:
            raise ValueError('cannot resume with different reference inputs or training checkpoints')
    else:
        atomic_json(output / 'offline_summary.json', offline)
        write_sealed(output / 'exogenous_reference.json',
                     {'identity_sha256': identity_sha, 'hashes': hashes})
        manifest = {'identity': identity, 'identity_sha256': identity_sha, 'gpu': hardware,
                    'git': git_identity(), 'software': software_identity(), 'gpu_gates': {},
                    'read_receipts': readonly, 'stages': {'offline': {'wall_seconds': prep_seconds}}}
    manifest['gpu_gates']['evaluate'] = gate
    manifest['status'] = 'evaluating'
    manifest['stages'].pop('profile', None)
    manifest['stages'].pop('publish', None)
    stage = manifest['stages'].setdefault('evaluate', {'chunks': {}, 'attempts': []})
    committed = {}
    pending = {}
    cores = physical_cores()
    if not 1 <= workers <= len(cores):
        raise ValueError(f'workers must be between 1 and {len(cores)}')
    # Long jobs first, while keeping both physical arms and every seed independent.
    order = ('LDA_G1', 'LDA_trueDPP', 'C_trueDPP_b16', 'A_equiv_pooled_topk_b16',
             'A_equiv_pooled_topk_b8', HEURISTIC_B8, 'A_equiv_pooled_topk_b1', 'MTD', 'COB')
    all_jobs = sorted(jobs(), key=lambda job: (job[0] != 'legacy', order.index(job[2]), job[1]))
    for job in all_jobs:
        arm, seed, _ = job
        spec = specs[arm, seed]
        expected = hashes[reference_key(arm, seed)]
        path = path_for(output, job)
        if path.exists():
            chunk, err = load_chunk(output, identity_sha, job, expected, spec['pass_mask'])
            committed['/'.join(map(str, job))] = {**receipt(path), 'frames': len(chunk['records']),
                                                   'elapsed_seconds': chunk['elapsed_seconds'],
                                                   'max_true_dpp_abs_error': err}
        else:
            pending[job] = (job, spec, expected, weights[seed])
    stage.update(chunks=committed, committed=len(committed), expected=len(all_jobs))
    atomic_json(manifest_path, manifest)

    def persist(job, result):
        rows, elapsed = result
        arm, seed, _ = job
        err = validate_rows(job, rows, hashes[reference_key(arm, seed)], rf_mask if arm == 'rf' else None)
        path = path_for(output, job)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_sealed(path, {'schema': SCHEMA, 'key': list(job), 'identity_sha256': identity_sha,
                            'elapsed_seconds': elapsed, 'records': rows})
        committed['/'.join(map(str, job))] = {**receipt(path), 'frames': len(rows),
                                               'elapsed_seconds': elapsed, 'max_true_dpp_abs_error': err}
        stage['committed'] = len(committed)
        atomic_json(manifest_path, manifest)
        print(f'{len(committed)}/{len(all_jobs)} {job}, {len(rows)} frames, {elapsed:.1f} s', flush=True)

    if limit:
        pending = dict(list(pending.items())[:limit])
    work_started = time.perf_counter()
    print(f'Running {len(pending)} new chunks on {workers} physical cores, {len(committed)} verified', flush=True)
    try:
        run_tasks(pending, timed_job, workers, cores, persist)
    finally:
        stage['attempts'].append({'workers': workers, 'cpu_affinity': cores[:workers],
                                  'wall_seconds': time.perf_counter() - work_started,
                                  'wall_seconds_including_preflight': time.perf_counter() - started,
                                  'new_chunks_scheduled': len(pending), 'chunks_now': len(committed)})
        atomic_json(manifest_path, manifest)
    if source_snapshot() != sources:
        raise ValueError('evaluation source changed during execution')
    if len(committed) == len(all_jobs):
        manifest['status'] = 'evaluated'
        atomic_json(manifest_path, manifest)


def profile(output, hardware, gate):
    from analysis.formal_3x10_unified_inputs import prepare_legacy

    source = source_snapshot()
    manifest = ensure_identity(output, source)
    if manifest['status'] not in ('evaluated', 'profiled', 'complete'):
        raise ValueError('finish the 90 synchronized closed-loop chunks before profiling')
    if len(os.sched_getaffinity(0)) != 1:
        raise ValueError('profile requires one allowed logical CPU on the selected physical core')
    before = verify_serial_gpu()
    started = time.perf_counter()
    identity_sha = manifest['identity_sha256']
    expected = read_reference(output, identity_sha)[reference_key('legacy', PROFILE_SEED)]
    spec = prepare_legacy(PROFILE_SEED)
    spec = {**spec, 'workloads': spec['workloads'][:PROFILE_FRAMES],
            'legacy_tape': spec['legacy_tape'][:PROFILE_FRAMES]}
    weights = Path(manifest['identity']['weights'][str(PROFILE_SEED)]['path'])
    target = output / 'profile'
    target.mkdir(exist_ok=True)
    methods = {}
    for method in METHODS:
        verify_serial_gpu()
        observed_at = time.perf_counter()
        job = ('legacy', PROFILE_SEED, method)
        chunk, _ = load_chunk(output, identity_sha, job, expected, None)
        rows = run_trajectory(job, spec, expected[:PROFILE_FRAMES], weights, profile=True)
        # Top-k verifies the frozen actor hash on the shorter prefix, too.
        err = validate_rows(job, rows, expected[:PROFILE_FRAMES], None)
        validate_prefix(rows, chunk['records'][:PROFILE_FRAMES])
        decision = np.array([row['decision_ms'] for row in rows])
        record = {key: float(np.mean([row[key] for row in rows])) for key in COMPONENTS}
        record.update(method=method, frames=PROFILE_FRAMES, seed=PROFILE_SEED,
                      decision_mean_ms=float(decision.mean()), decision_p95_ms=float(np.percentile(decision, 95)),
                      decision_le_150_ms_rate=float(np.mean(decision <= 150)),
                      decision_le_150_ms_count=int(np.count_nonzero(decision <= 150)),
                      action_prefix_matches=PROFILE_FRAMES, exogenous_prefix_matches=PROFILE_FRAMES,
                      state_prefix_matches=PROFILE_FRAMES, max_true_dpp_abs_error=err,
                      elapsed_seconds=time.perf_counter() - observed_at)
        path = target / f'{method}.jsonl'
        atomic_jsonl(path, rows)
        methods[method] = {**record, 'trace': receipt(path)}
        print(f'profile {method}: {record["decision_mean_ms"]:.2f} ms, '
              f'{record["decision_le_150_ms_count"]}/{PROFILE_FRAMES} ≤150 ms', flush=True)
    if source_snapshot() != source:
        raise ValueError('profiling source changed during execution')
    profile_data = {'identity_sha256': identity_sha, 'gpu': hardware, 'gate': gate,
                    'affinity': sorted(os.sched_getaffinity(0)), 'before_cuda_compute': before,
                    'after_cuda_compute': verify_serial_gpu(),
                    'host_physical_core': read_json(Path(os.environ['LDA_PROFILE_CORE_RECEIPT']))
                    if os.environ.get('LDA_PROFILE_CORE_RECEIPT') else None,
                    'elapsed_seconds': time.perf_counter() - started, 'methods': methods}
    atomic_json(target / 'summary.json', profile_data)
    write_csv(output / 'profile.csv', [{key: value for key, value in m.items() if key != 'trace'}
                                       for m in methods.values()])
    manifest['status'] = 'profiled'
    manifest['stages']['profile'] = {'methods': len(methods), 'summary': receipt(target / 'summary.json'),
                                     'wall_seconds': profile_data['elapsed_seconds']}
    manifest['gpu_gates']['profile'] = gate
    atomic_json(output / 'manifest.json', manifest)


def publish(output):
    from analysis.formal_3x10_unified_report import REPORT_FILES, publish_statistics

    started = time.perf_counter()
    sources = source_snapshot()
    manifest = ensure_identity(output, sources)
    if manifest['status'] not in ('profiled', 'complete'):
        raise ValueError('both full trajectories and the matched profile are required before publishing')
    identity_sha = manifest['identity_sha256']
    expected = read_reference(output, identity_sha)
    pass_mask = manifest['identity']['rf_binding']['pass_mask_first_128']
    profile_recap = read_json(output / 'profile' / 'summary.json')
    if (profile_recap['identity_sha256'] != identity_sha or set(profile_recap['methods']) != set(METHODS)
            or receipt(output / 'profile' / 'summary.json') != manifest['stages']['profile']['summary']):
        raise ValueError('profile provenance differs from phase 1')
    chunks = {}
    error_by_method = dict.fromkeys(TRUE_DPP, 0.0)
    for job in jobs():
        arm, seed, method = job
        path = path_for(output, job)
        item = manifest['stages']['evaluate']['chunks']['/'.join(map(str, job))]
        if receipt(path)['sha256'] != item['sha256']:
            raise ValueError(f'chunk content differs from its committed receipt: {job}')
        chunk, maximum = load_chunk(output, identity_sha, job, expected[reference_key(arm, seed)],
                                    pass_mask if arm == 'rf' else None)
        chunks[job] = chunk['records']
        if method in TRUE_DPP:
            error_by_method[method] = max(error_by_method[method], maximum)
    for method, row in profile_recap['methods'].items():
        path = output / 'profile' / f'{method}.jsonl'
        if receipt(path) != row['trace']:
            raise ValueError(f'profile trace changed: {method}')
        measured = [json.loads(line) for line in path.read_text().splitlines()]
        validate_prefix(measured, chunks['legacy', PROFILE_SEED, method][:PROFILE_FRAMES])
    frames = sum(map(len, chunks.values()))
    manifest['validation'] = {
        'chunks': len(chunks), 'expected_chunks': len(jobs()), 'frames': frames,
        'exogenous_hash_mismatches': 0, 'strict_physical_violations': 0,
        'allocation_rounding_corrections': 0, 'topk_fallbacks': 0,
        'true_dpp_max_abs_error': max(error_by_method.values()),
        'true_dpp_max_abs_error_by_method': error_by_method, 'true_dpp_acceptance_atol': 1e-12,
        'rf_online_updates': sum(row['online_updates'] for key, rows in chunks.items() if key[0] == 'rf'
                                 for row in rows),
        'profile_prefix_matches': len(METHODS) * PROFILE_FRAMES,
        'teacher_evaluation_exogenous_hash_overlap': manifest['identity']['teacher_isolation']['shared_frames'],
        'rf_frozen_workloads_verified': len(manifest['identity']['rf_binding']['workload_hashes']),
        'rf_pass_mask_verified': bool(manifest['identity']['rf_binding']['pass_mask_matches_first_128']),
    }
    manifest['status'] = 'complete'
    offline = read_json(output / 'offline_summary.json')
    publish_statistics(output, chunks, offline, profile_recap, manifest)
    atomic_jsonl(output / 'frames.jsonl', (row for rows in chunks.values() for row in rows))
    names = ('frames.jsonl', 'offline_summary.json', 'exogenous_reference.json', 'profile.csv', *REPORT_FILES)
    manifest['stages']['publish'] = {'wall_seconds': time.perf_counter() - started,
                                      'files': {name: receipt(output / name) for name in names}}
    if source_snapshot() != sources:
        raise ValueError('source changed before publication')
    atomic_json(output / 'manifest.json', manifest)
    print(f'Published {len(chunks)} validated chunks and {frames} frames', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', required=True, choices=('evaluate', 'profile', 'publish'))
    parser.add_argument('--workers', type=int, default=10)
    parser.add_argument('--limit-new-chunks', type=int, default=0,
                        help='commit at most this many new full chunks and leave the run resumable')
    parser.add_argument('--gate-log', type=Path, default=os.environ.get('LDA_GPU_GATE_LOG'))
    args = parser.parse_args()
    if args.limit_new_chunks < 0:
        parser.error('--limit-new-chunks cannot be negative')
    if args.stage != 'publish' and args.gate_log is None:
        parser.error('evaluation/profile require a passing host formal_gpu_gate receipt')
    ROOT.mkdir(parents=True, exist_ok=True)
    with OutputLock(ROOT):
        if args.stage == 'publish':
            publish(ROOT)
        else:
            hardware, gate = require_gpu(args.gate_log)
            if args.stage == 'evaluate':
                evaluate(ROOT, hardware, gate, args.workers, args.limit_new_chunks)
            else:
                profile(ROOT, hardware, gate)


if __name__ == '__main__':
    main()
