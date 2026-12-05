"""Run the paired Exp4_K objective ablation against the accepted legacy archives."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from io import BytesIO
import os
from pathlib import Path
from statistics import fmean
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
from uuid import uuid4

# Set these before NumPy or PyTorch loads, including for spawned workers.
MATH_ENV = {'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
            'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}
if __name__ == '__main__':
    os.environ.update(MATH_ENV)
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    sys.dont_write_bytecode = True
    plot_cache = TemporaryDirectory(prefix='exp4-matplotlib-', dir='/tmp')
    os.environ['MPLCONFIGDIR'] = plot_cache.name

import numpy as np
import torch

from analysis import run_formal_3x10_unified_5seed as unified
from analysis import run_formal_parametric_sweeps as sweep
from analysis import scale_3x10_topk_trajectory as topk
from analysis import scale_3x10_trajectory as base
from analysis.formal_parametric_sweep_report import (
    METRICS as SWEEP_METRICS, WINDOWS, paired_interval, seed_interval, seed_metrics,
)
from analysis.run_search_ablation import build_exogenous_tape
from analysis.run_solver_objective_audit import (
    OutputLock, atomic_bytes, atomic_json, digest, software_identity, write_csv,
)
from utils.lyapunov import lyapunov_drift_from_states
from utils.objective import objective_coefficients

PROJECT = sweep.PROJECT
OUTPUT = sweep.RESULTS / 'exp4_kp_pareto_ablation_5seed'
SWEEP_ARCHIVE = sweep.OUTPUT.relative_to(PROJECT)
SCHEMA = 'exp4-kp-pareto-ablation-5seed-v1'
EXP = 'Exp4_K'
POINTS = (0.001, 0.01, 0.1, 1, 10, 100)
SEEDS = sweep.SEEDS
FRAMES = sweep.FRAMES
FORMAL_WORKERS = 12
REPRO_POINT = 0.1
SMOKE_FRAMES = 3
NATIVE = 'LDA_trueDPP'
NATIVE_LINEAR = 'LDA_G1'
FROZEN = 'A_equiv_pooled_topk_b16'
FROZEN_LINEAR = 'A_equiv_pooled_topk_b16_G1'
CLIMB = 'C_trueDPP_b16'
REFERENCES = (NATIVE_LINEAR, FROZEN, CLIMB, 'MTD', 'COB', topk.HEURISTIC_B8)
TREATMENTS = (NATIVE, FROZEN_LINEAR)
PAIRS = ((NATIVE, NATIVE_LINEAR), (FROZEN, FROZEN_LINEAR))
CURRENT_SWEEP_ID = 'b2165117b76605aa27ec5b7917cb6950e36d6bf47d272d8191061bf838336fb7'
SWEEP_CHUNK_FIELDS = {
    'schema', 'key', 'identity_sha256', 'exogenous_reference_sha256',
    'workers_configured', 'batch_id', 'elapsed_seconds', 'records',
}
WINDOW_BOUNDS = {'full512': (0, 512), 'second_half': (256, 512)}
VIRTUAL = 'bs_virtual_mean_j'
REPRO_ROUNDED = {'delay_penalty_s': '2.841', 'mean_backlog_mbit': '8.61',
                 'bs_energy_j_per_bs_frame': '73.17'}
METRICS = {key: SWEEP_METRICS[key] for key in (*REPRO_ROUNDED, 'leo_jain')}
METRICS[VIRTUAL] = 'Mean BS virtual energy queue (J)'
REPRO_FIELDS = (
    'action', 'state_hash', 'after_state_hash', 'after', 'cost_mean_seconds',
    'backlog_total_mbit', 'backlog_per_user_mbit', 'bs_virtual_queue_j',
    'bs_node_energy_j', 'sat_node_energy_j', 'bs_node_frequency_hz',
    'bs_old_node_frequency_hz', 'sat_node_frequency_hz',
    'leo_users', 'leo_users_by_bs', 'local_users',
    'online_updates', 'online_updates_by_bs', 'online_update_frame',
    'delta_t_before', 'delta_t_after', 'candidate_count', 'fallback_selected',
    'fallback_winner', 'fallback_score_tie', 'workload_bits', 'channels', 'exogenous_hash',
)
PLOT_LABELS = {
    NATIVE: 'Native LDA · true-DPP', NATIVE_LINEAR: 'Native LDA · linear',
    FROZEN: 'Frozen Top-k b16 · true-DPP', FROZEN_LINEAR: 'Frozen Top-k b16 · linear',
    CLIMB: 'C · true-DPP b16', 'MTD': 'MTD', 'COB': 'COB',
    topk.HEURISTIC_B8: 'Satellite-delay Top-k b8',
}
PAIRED_METHODS = (*PAIRS[0], *PAIRS[1])
PLOT_METHODS = (*PAIRED_METHODS, CLIMB, 'MTD')
FIGURES = ('pareto_delay_vs_energy', 'pareto_backlog_vs_energy', 'kp_ablation_curves')
ARTIFACTS = ('summary.csv', 'pair_differences.csv', 'report.md', *(
    f'{name}_{window}.{ext}' for window in WINDOWS for name in FIGURES for ext in ('png', 'pdf')
))


def archive_identity(value):
    if value not in POINTS:
        raise ValueError(f'unknown Exp4_K point: {value}')
    if value in (10, 100):
        return CURRENT_SWEEP_ID, 'mixed'
    return sweep.AUTHORIZED_PRIOR_IDENTITY_SHA256, 'legacy'


def path_under(root, path):
    """Require canonical paths below an authorized root, including missing outputs."""
    if path == root or not path.is_relative_to(root) or path.resolve() != path:
        raise ValueError(f'path escapes its root or uses a symlink: {path}')
    return path


def get_receipt(root, path):
    path_under(root, path)
    if not path.is_file():
        raise ValueError(f'expected a regular file: {path}')
    return {'path': str(path.relative_to(root)), 'bytes': path.stat().st_size,
            'sha256': digest(path)}


def check_receipt(root, receipt):
    path = root / receipt['path']
    if get_receipt(root, path) != receipt:
        raise ValueError(f'file changed since validation: {path}')
    return path


def write_target(root, path):
    path_under(root, path)
    temporary = path.with_name(f'{path.name}.tmp.{os.getpid()}')
    path_under(root, temporary)
    if temporary.exists() or (path.exists() and not path.is_file()):
        raise ValueError(f'unexpected existing output: {path}')
    return path


def candidate_jobs(smoke):
    if smoke:
        return tuple((EXP, REPRO_POINT, SEEDS[0], method) for method in TREATMENTS)
    reproduction = tuple((EXP, REPRO_POINT, seed, NATIVE) for seed in SEEDS)
    matrix = ((EXP, value, seed, method) for value in POINTS for seed in SEEDS
              for method in TREATMENTS)
    return reproduction + tuple(job for job in matrix if job not in reproduction)


def source_snapshot():
    protected = ('config.py', 'main.py', 'run_sweeps.py', *(
        str(p.relative_to(PROJECT)) for folder in ('core', 'utils')
        for p in sorted((PROJECT / folder).rglob('*.py'))
    ))
    paths = (*protected, 'scripts/formal_gpu_gate', 'systemd/formal-gpu.env',
             'tests/test_exp4_kp_pareto_ablation.py',
             *(str(p.relative_to(PROJECT)) for p in sorted((PROJECT / 'analysis').glob('*.py'))))
    return ({name: digest(path_under(PROJECT, PROJECT / name)) for name in paths}, protected)


def archived_parameters(root, receipts, seeds):
    """Hash the actual checkpoint tensors using the sweep's parameter convention."""
    actor = sweep.EquivariantOffloadingActor(3, 10, 64)
    parameters = {}
    for seed in seeds:
        item = receipts[str(seed)]
        receipt = {'path': item['relative_path'], 'bytes': item['bytes'], 'sha256': item['sha256']}
        path = check_receipt(root, receipt)
        state = torch.load(path, map_location='cpu', weights_only=True)
        actor.load_state_dict(state, strict=True)
        check_receipt(root, receipt)
        summary = sweep.parameter_summary(SimpleNamespace(actors=actor))
        if summary['parameter_count'] != 36353:
            raise ValueError(f'wrong frozen actor parameter count for seed {seed}')
        parameters[seed] = summary['hash']
    return parameters


def require_frozen(rows, parameter_sha, where):
    if (not parameter_sha or rows[0]['initial_parameter_sha256'] != parameter_sha
            or rows[-1]['final_parameter_sha256'] != parameter_sha):
        raise ValueError(f'frozen tensor hash mismatch: {where}')


def file_version(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def load_sweep_archive(root, job, cfg, hashes, parameter_sha=None):
    path = sweep.path_for(root / SWEEP_ARCHIVE, job)
    version = file_version(path_under(root, path))
    receipt = get_receipt(root, path)
    chunk = unified.read_sealed(path)
    if file_version(path) != version:
        raise ValueError(f'archived sweep file changed during seal validation: {job}')
    expected_identity, audit = archive_identity(job[1])
    if (set(chunk) != SWEEP_CHUNK_FIELDS or chunk['schema'] != sweep.SCHEMA
            or chunk['identity_sha256'] != expected_identity or chunk['key'] != list(job)
            or len(hashes) != FRAMES or len(chunk['records']) != FRAMES
            or chunk['exogenous_reference_sha256'] != sweep.checksum(hashes)
            or not np.isfinite(chunk['elapsed_seconds']) or chunk['elapsed_seconds'] < 0
            or type(chunk['workers_configured']) is not int or chunk['workers_configured'] < 1
            or not isinstance(chunk['batch_id'], str) or not chunk['batch_id']):
        raise ValueError(f'archived sweep schema, key, identity or reference mismatch: {job}')
    rows = chunk['records']
    # validate_frames also recomputes hash_inputs from each raw workload and link record.
    sweep.validate_frames(job, cfg, rows, hashes, parameter_sha, audit=audit)
    if job[-1] == FROZEN:
        require_frozen(rows, parameter_sha, job)
    return chunk, {**receipt, 'key': list(job), 'frames': FRAMES, 'schema': chunk['schema'],
                   'batch_id': chunk['batch_id'], 'identity_sha256': expected_identity,
                   'workers_configured': chunk['workers_configured'],
                   'exogenous_reference_sha256': chunk['exogenous_reference_sha256']}


def load_repro_archive(root, seed, hashes, evaluate_receipts):
    job = ('legacy', seed, NATIVE)
    key = '/'.join(map(str, job))
    path = unified.path_for(root / unified.ROOT, job)
    version = file_version(path_under(root, path))
    receipt = get_receipt(root, path)
    accepted = evaluate_receipts[key]
    if (receipt['sha256'] != accepted['sha256'] or receipt['bytes'] != accepted['bytes']
            or accepted['frames'] != FRAMES or len(hashes) != FRAMES
            or Path(accepted['path']).relative_to(sweep.ORIGINAL_PROJECT) != Path(receipt['path'])):
        raise ValueError(f'unified manifest chunk receipt mismatch: {key}')
    chunk, _ = unified.load_chunk(root / unified.ROOT, sweep.ACCEPTED_UNIFIED_IDENTITY,
                                  job, hashes, None)
    if file_version(path) != version:
        raise ValueError(f'unified reproduction file changed during seal validation: {key}')
    return chunk['records'], {**receipt, 'key': list(job), 'frames': FRAMES,
                              'schema': chunk['schema'], 'identity_sha256': chunk['identity_sha256']}


def measure(rows, workers):
    result = seed_metrics(rows, workers)
    for window, (start, stop) in WINDOW_BOUNDS.items():
        result[window][VIRTUAL] = fmean(e for row in rows[start:stop] for e in row['after']['E_BS_j'])
    return result


def prepare_archives(root, smoke):
    """Validate each permitted archive once and retain only statistics and repro rows."""
    manifest_file = root / unified.ROOT / 'manifest.json'
    manifest_receipt = get_receipt(root, manifest_file)
    for name in sweep.ACCEPTED_SOLVERS:
        path_under(root, root / f'core/optimizers/{name}.py')
    readonly = sweep.readonly_receipts(root)
    if manifest_receipt['sha256'] != readonly['unified_manifest_sha256']:
        raise ValueError('unified manifest changed during validation')
    manifest = sweep.read_json(manifest_file)
    check_receipt(root, manifest_receipt)
    reference_receipt = get_receipt(root, root / unified.ROOT / 'exogenous_reference.json')
    unified_inputs = unified.read_reference(root / unified.ROOT, sweep.ACCEPTED_UNIFIED_IDENTITY)
    if sweep.checksum(unified_inputs) != manifest['identity']['exogenous_sha256']:
        raise ValueError('unified archived input reference differs from its accepted identity')
    check_receipt(root, reference_receipt)
    seeds = SEEDS[:1] if smoke else SEEDS
    points = (REPRO_POINT,) if smoke else POINTS
    parameters = archived_parameters(root, readonly['weights'], seeds)
    references, observations, archive_chunks = {}, {}, {}
    for value in points:
        cfg = sweep.point_config(EXP, value)
        for seed in seeds:
            hashes = sweep.reference(cfg, FRAMES, seed)
            if hashes != unified_inputs[unified.reference_key('legacy', seed)]:
                raise ValueError(f'Exp4_K exogenous stream differs from the unified reference: {value:g}/{seed}')
            references[value, seed] = hashes
            methods = (NATIVE_LINEAR, FROZEN) if smoke else REFERENCES
            for method in methods:
                job = (EXP, value, seed, method)
                chunk, receipt = load_sweep_archive(root, job, cfg, hashes, parameters[seed])
                archive_chunks[sweep.job_id(job)] = receipt
                if not smoke:
                    observations[job] = measure(chunk['records'], chunk['workers_configured'])
    repro, repro_chunks = {}, {}
    for seed in seeds:
        repro[seed], repro_chunks[str(seed)] = load_repro_archive(
            root, seed, references[REPRO_POINT, seed], manifest['stages']['evaluate']['chunks'])
    bindings = {'archive_root': str(root), 'readonly': readonly, 'unified_manifest': manifest_receipt,
                'unified_exogenous_reference': reference_receipt, 'sweep_chunks': archive_chunks,
                'unified_repro_chunks': repro_chunks,
                'ordered_frame_hashes_by_seed': {str(seed): references[REPRO_POINT, seed] for seed in seeds},
                'parameter_sha256_by_seed': {str(seed): parameters[seed] for seed in seeds}}
    return bindings, references, observations, repro


def check_archives(root, bindings):
    """Recheck the same files by byte receipt without repeating any archive audit."""
    readonly = bindings['readonly']
    solver_item = readonly['accepted_solver_manifest']
    receipts = [
        bindings['unified_manifest'], bindings['unified_exogenous_reference'],
        {'path': str(unified.ACCEPTED), 'bytes': solver_item['bytes'], 'sha256': solver_item['sha256']},
        *({'path': item['relative_path'], 'bytes': item['bytes'], 'sha256': item['sha256']}
          for item in readonly['weights'].values()),
    ]
    for section in ('sweep_chunks', 'unified_repro_chunks'):
        receipts.extend({key: item[key] for key in ('path', 'bytes', 'sha256')}
                        for item in bindings[section].values())
    for receipt in receipts:
        check_receipt(root, receipt)
    for path, sha in readonly['accepted_kkt_sha256'].items():
        if digest(path_under(root, root / path)) != sha:
            raise ValueError(f'archived accepted solver changed: {path}')


def execute_job(job, hashes, archive_root, weight_receipt):
    _, value, seed, method = job
    started = time.perf_counter()
    cfg = sweep.point_config(EXP, value)
    cfg.dnn_device = 'cuda:0'
    setattr(cfg, base.TRAJECTORY_AUDIT_FIELD, base.TRAJECTORY_AUDIT_MIXED)
    frames = len(hashes)
    workloads = sweep.legacy_workloads(cfg, frames, seed)
    tape = build_exogenous_tape(cfg, frames, seed)
    if method == NATIVE:
        rows = base.execute_trajectory('legacy', seed, NATIVE, cfg, workloads, legacy_tape=tape,
                                       coordinate_proposal_order='sequential')
    elif method == FROZEN_LINEAR:
        receipt = {'path': weight_receipt['relative_path'], 'bytes': weight_receipt['bytes'],
                   'sha256': weight_receipt['sha256']}
        checkpoint = check_receipt(archive_root, receipt)
        with sweep.strict_topk():
            rows = topk.run_trajectory('legacy', seed, unified.TOPK[FROZEN], cfg, workloads,
                                       legacy_tape=tape, checkpoint=checkpoint, k_fixed=5,
                                       expected_hashes=hashes, upper_objective_mode='linear')
        check_receipt(archive_root, receipt)
        for row in rows:
            if row['method'] != unified.TOPK[FROZEN]:
                raise ValueError(f'Top-k trajectory returned the wrong internal method: {job}')
            row['method'] = method
    else:
        raise ValueError(f'unknown new trajectory method: {method}')
    return rows, time.perf_counter() - started


def nonnegative(values, shape, where, field):
    array = np.asarray(values, dtype=float)
    if array.shape != shape or not np.isfinite(array).all() or np.any(array < 0):
        raise ValueError(f'invalid {field}: {where}')
    return array


def validate_candidate(job, rows, hashes, parameter_sha):
    _, value, seed, method = job
    cfg = sweep.point_config(EXP, value)
    shape = (cfg.I, cfg.J)
    native = method == NATIVE
    # The shared row audit uses method names to select device and online-training
    # policy. The linear frozen treatment has its own explicit no-update gate below.
    if native:
        sweep._validate_rows(('legacy', seed, NATIVE), rows, hashes, None, 'mixed')
    elif method == FROZEN_LINEAR:
        sweep._validate_rows(('legacy', seed, NATIVE_LINEAR),
                             [dict(row, method=NATIVE_LINEAR) for row in rows], hashes, None, 'mixed')
        require_frozen(rows, parameter_sha, job)
    else:
        raise ValueError(f'unknown candidate method: {method}')

    before = (np.zeros(shape), np.zeros(shape), np.zeros(cfg.I))
    coefficients = objective_coefficients(cfg)
    max_error = 0.0
    for index, row in enumerate(rows):
        where = (*job, index)
        action = row['action']
        workload = nonnegative(row['workload_bits'], shape, where, 'workload')
        b = nonnegative(action['b'], shape, where, 'offload action')
        local = nonnegative(action['l'], shape, where, 'local action')
        leo = (local == 0) & (b == 0)
        if (np.any((b != 0) & (b != 1))
                or not np.array_equal(local, sweep.local_decisions(cfg, workload))
                or row['leo_users_by_bs'] != leo.sum(axis=1).tolist()
                or row['leo_users'] != int(leo.sum()) or row['local_users'] != int(local.sum())):
            raise ValueError(f'route or route counters mismatch: {where}')
        f_bs = nonnegative(action['f_bs'], shape, where, 'BS frequency')
        f_sat = nonnegative(action['f_sat'], shape, where, 'satellite frequency')
        if (not row['sat_node_frequency_hz'] or f_sat.sum() != row['sat_node_frequency_hz'][-1]
                or not np.array_equal(f_bs.sum(axis=1), row['bs_node_frequency_hz'])
                or np.any(f_bs[leo | (local == 1)]) or np.any(f_sat[~leo])
                or set(row['physical_raw_excess']) != set(unified.LIMITS)
                or set(row['physical_violations']) != set(unified.LIMITS)):
            raise ValueError(f'invalid physical allocation ledger: {where}')
        nonnegative(row['bs_node_energy_j'], (cfg.I,), where, 'BS energy')
        after = tuple(nonnegative(row['after'][key], dims, where, key) for key, dims in
                      (('Q_bs_bits', shape), ('Q_sat_bits', shape), ('E_BS_j', (cfg.I,))))
        if (float(np.sum(after[0] + after[1]) / 1e6) != row['backlog_total_mbit']
                or row['bs_virtual_queue_j'] != row['after']['E_BS_j']):
            raise ValueError(f'committed backlog or virtual energy queue mismatch: {where}')
        updates = row['online_updates_by_bs']
        count = row['candidate_count']
        if (row['policy_seed'] != seed or type(count) is not int or len(updates) != cfg.I
                or any(type(n) is not int or n not in (0, 1) for n in updates)
                or sum(updates) != row['online_updates']):
            raise ValueError(f'invalid native search or update counters: {where}')

        if native:
            cap = cfg.coordinate_search_rounds * (1 + 2 * int((local == 0).sum())) + 2
            drift = lyapunov_drift_from_states(
                *before, *after, queue_weight=coefficients['queue'], energy_weight=coefficients['energy'])
            penalty = coefficients['paoi'] * (row['cost_mean_seconds'] * (cfg.I * cfg.J))
            posterior = drift + penalty
            analytic = row['true_dpp_analytic']
            if (count > cap or row['upper_objective_mode'] != 'true_dpp'
                    or not np.isfinite(analytic) or row['active_score'] != analytic
                    or row['true_dpp_posterior'] != posterior
                    or row['true_dpp_signed_error'] != analytic - posterior
                    or row['true_dpp_abs_error'] != abs(analytic - posterior)):
                raise ValueError(f'native true-DPP trajectory score or search bound mismatch: {where}')
            error = sweep.validate_true_dpp_witness(
                row, analytic, posterior, where,
                expected_replayed_drift=drift, expected_replayed_penalty=penalty)
            max_error = max(max_error, error)
        else:
            validate_linear_topk(row, workload, local, leo, where)
        before = after
    return max_error


def validate_linear_topk(row, workload, local, leo, where):
    search = row['search_record']
    if (row['method'] != FROZEN_LINEAR or row['upper_objective_mode'] != 'linear'
            or not np.isfinite(row['G1']) or row['active_score'] != row['G1']):
        raise ValueError(f'linear Top-k method or score mismatch: {where}')
    if (row['online_updates'] or row['fallback_selected'] or row['fallback_score_tie']
            or row['candidate_audit']['evaluated'] or search['fallback_used']
            or search['reserved_fallback']):
        raise ValueError(f'linear Top-k training or fallback used: {where}')
    eligible = (local == 0) & (workload > 0)
    if (row['eligible_sat_mask'] != eligible.tolist() or np.any(row['forced_sat_mask'])
            or np.asarray(row['forced_sat_mask']).shape != eligible.shape or np.any(leo & ~eligible)
            or row['forced_sat_users_count'] != 0 or row['ranking_source'] != 'equivariant_dnn'
            or not row['selected_k'] == row['selected_optional_k'] == int(leo.sum())
            or row['first_batch_k'] != row['first_batch_optional_k']
            or not row['eligible_sat_users'] == row['eligible_optional_users'] == int(eligible.sum())):
        raise ValueError(f'linear Top-k routing or cardinality ledger invalid: {where}')
    sweep.validate_topk(dict(row, method=FROZEN), workload, local, where)


def compare_reproduction(rows, archived, frames):
    """The first unequal scientific field is evidence even if aggregates match."""
    if len(rows) != frames or len(archived) != FRAMES:
        raise ValueError('wrong candidate or unified reproduction length')
    for index, (new, old) in enumerate(zip(rows, archived[:frames], strict=True)):
        fields = (*REPRO_FIELDS, 'initial_parameter_sha256') if index == 0 else REPRO_FIELDS
        for field in fields:
            if new[field] != old[field]:
                return {'status': 'mismatch', 'frame': index, 'field': field,
                        'candidate': new[field], 'archive': old[field]}
    result = {'status': 'exact', 'frames_compared': frames, 'discrepancies': 0}
    if frames == FRAMES:
        new = measure(rows, FORMAL_WORKERS)['full512']
        old = measure(archived, FORMAL_WORKERS)['full512']
        result.update(candidate_metrics={key: new[key] for key in REPRO_ROUNDED},
                      archive_metrics={key: old[key] for key in REPRO_ROUNDED})
        if result['candidate_metrics'] != result['archive_metrics']:
            raise ValueError('exact reproduction rows yielded different per-seed metrics')
    return result


def reproduction_means(reproductions):
    if set(reproductions) != set(map(str, SEEDS)) or any(
            item['status'] != 'exact' or item['frames_compared'] != FRAMES or item['discrepancies']
            or item['candidate_metrics'] != item['archive_metrics'] for item in reproductions.values()):
        raise ValueError('all five exact 512-frame reproductions are required')
    means = {key: fmean(reproductions[str(seed)]['candidate_metrics'][key] for seed in SEEDS)
             for key in REPRO_ROUNDED}
    rounded = {key: f'{means[key]:.{len(value.split(".")[1])}f}' for key, value in REPRO_ROUNDED.items()}
    if rounded != REPRO_ROUNDED:
        raise ValueError(f'rounded five-seed reproduction metrics differ: {rounded}')
    return {'means': means, 'rounded': rounded, 'seeds_compared': len(reproductions),
            'frames_per_seed': FRAMES,
            'frames_compared': sum(item['frames_compared'] for item in reproductions.values()),
            'discrepancies': 0}


def reference_checks(chunks, archive_chunks):
    """Summarize the formal SHA-256 comparisons from the validated chunk receipts."""
    archive_methods = {NATIVE: NATIVE_LINEAR, FROZEN_LINEAR: FROZEN}
    jobs = candidate_jobs(False)
    if set(chunks) != {sweep.job_id(job) for job in jobs} or len(jobs) != 60:
        raise ValueError('external reference checks require all 60 candidate chunks')
    expected_archive = {sweep.job_id((EXP, value, seed, method)) for value in POINTS
                        for seed in SEEDS for method in REFERENCES}
    if set(archive_chunks) != expected_archive or len(expected_archive) != 180:
        raise ValueError('external reference checks require all 180 read-only sweep chunks')
    matches = 0
    for job in jobs:
        key = sweep.job_id(job)
        archive_key = sweep.job_id((*job[:-1], archive_methods[job[-1]]))
        candidate_sha = chunks[key]['exogenous_reference_sha256']
        archive_sha = archive_chunks[archive_key]['exogenous_reference_sha256']
        if candidate_sha != archive_sha:
            raise ValueError(f'external reference SHA-256 mismatch: {key} vs {archive_key}')
        matches += 1
    return {'external_reference_sha256': {'compared': len(chunks), 'matches': matches,
                                          'mismatches': len(chunks) - matches},
            'read_only_sweep_chunks_verified': len(archive_chunks)}


def statistics(observations):
    methods = (*REFERENCES, *TREATMENTS)
    expected = {(EXP, value, seed, method) for value in POINTS for seed in SEEDS for method in methods}
    if set(observations) != expected:
        raise ValueError('publication requires the full eight-method paired matrix')
    summary, differences = [], []
    for value in POINTS:
        for window in WINDOWS:
            for metric in METRICS:
                common = {'exp': EXP, 'param_val': value, 'window': window, 'metric': metric}
                by_method = {}
                for method in methods:
                    cells = {seed: observations[EXP, value, seed, method][window] for seed in SEEDS}
                    values = {seed: cell[metric] for seed, cell in cells.items()}
                    by_method[method] = values
                    stats = seed_interval(values, SEEDS)
                    summary.append({**common, 'method': method, **stats,
                                    'mean_plus_minus_sample_sd': None if stats['std'] is None else
                                    f'{stats["mean"]:.10g} ± {stats["std"]:.10g}',
                                    **{f'workers_seed_{seed}': cell['workers_configured']
                                       for seed, cell in cells.items()}})
                for true_dpp, linear in PAIRS:
                    interval = paired_interval(by_method[true_dpp], by_method[linear], SEEDS,
                                               higher_better=(metric == 'leo_jain'))
                    differences.append({**common, 'method_a': true_dpp, 'method_b': linear, **interval})
    return summary, differences


def save_figure(fig, output, name):
    for extension in ('png', 'pdf'):
        with BytesIO() as stream:
            fig.savefig(stream, format=extension, dpi=240, bbox_inches='tight')
            atomic_bytes(output / f'{name}.{extension}', stream.getvalue())


def pareto_frontier(xs, ys):
    """Keep ties and sort by energy after minimizing both coordinates within a curve."""
    points = list(zip(xs, ys, strict=True))
    return sorted((x, y) for x, y in points if not any(
        a <= x and b <= y and (a < x or b < y) for a, b in points))


def plot_window(output, summary, window):
    from matplotlib import rc_context
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    rows = {(r['method'], r['param_val'], r['metric']): r for r in summary if r['window'] == window}
    styles = dict(zip((*PLOT_METHODS, 'COB', topk.HEURISTIC_B8), (
        ('#075789', '-', 'o'), ('#075789', '--', 's'),
        ('#963265', '-', 'o'), ('#963265', '--', 's'),
        ('#38664d', '-.', '^'), ('#6b5227', ':', 'D'),
        ('#5e5e5e', ':', 'v'), ('#a25110', '-.', 'P'),
    ), strict=True))

    def means(method, metric):
        return [rows[method, value, metric]['mean'] for value in POINTS]

    def draw(ax, method, xs, ys):
        color, line, marker = styles[method]
        ax.plot(xs, ys, color=color, linestyle=line, marker=marker, markersize=4,
                linewidth=1.3, label=PLOT_LABELS[method])

    with rc_context({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42, 'axes.unicode_minus': True}):
        energy = 'bs_energy_j_per_bs_frame'
        for name, metric in zip(FIGURES[:2], ('delay_penalty_s', 'mean_backlog_mbit'), strict=True):
            fig = Figure(figsize=(11.0, 6.4), layout='constrained')
            FigureCanvasAgg(fig)
            ax = fig.subplots()
            ax.axvline(180, color='#666666', linestyle='--', linewidth=1.0, label='180 J budget')
            labeled_points = []
            for method in PLOT_METHODS:
                xs, ys = means(method, energy), means(method, metric)
                draw(ax, method, xs, ys)
                if method in PAIRED_METHODS:
                    color, style, _ = styles[method]
                    front_x, front_y = zip(*pareto_frontier(xs, ys))
                    ax.plot(front_x, front_y, color=color, linestyle=style, linewidth=2.5,
                            marker='o', markersize=8, markerfacecolor='none', zorder=3)
                    side = 1 if method in PAIRS[0] else -1
                    vertical = 1 if method in (NATIVE, FROZEN) else -1
                    labeled_points.extend((value, x, y, color, side, vertical)
                                          for value, x, y in zip(POINTS, xs, ys, strict=True))
            ax.margins(x=0.09, y=0.11)
            ax.set(xlabel=METRICS[energy], ylabel=METRICS[metric],
                   title=f'Exp4 · Kₚ trade-off · {window}')
            ax.grid(alpha=0.2)
            handles, _ = ax.get_legend_handles_labels()
            handles.append(Line2D([], [], color='#333333', linewidth=2.5, marker='o',
                                  markersize=8, markerfacecolor='none', label='Sampled frontier'))
            ax.legend(handles=handles, loc='upper left', bbox_to_anchor=(1.01, 1),
                      frameon=False, fontsize=9)
            fig.draw_without_rendering()
            renderer = fig.canvas.get_renderer()
            occupied = []
            for value, x, y, color, side, vertical in labeled_points:
                label = ax.annotate(f'{value:g}', (x, y), textcoords='offset points',
                                    xytext=(5 * side, 5 * vertical), fontsize=7, color=color,
                                    ha='left' if side > 0 else 'right',
                                    va='bottom' if vertical > 0 else 'top', zorder=5)
                for dx, dy in ((5, 5), (5, 15), (5, 25), (26, 5), (26, 15), (26, 25), (5, 35)):
                    label.set_position((dx * side, dy * vertical))
                    box = label.get_window_extent(renderer).expanded(1.12, 1.22)
                    if not any(box.overlaps(previous) for previous in occupied):
                        break
                occupied.append(box)
                if (dx, dy) != (5, 5):
                    ax.annotate('', (x, y), xytext=label.get_position(), textcoords='offset points',
                                arrowprops={'arrowstyle': '-', 'color': color, 'linewidth': 0.5,
                                            'alpha': 0.55, 'shrinkA': 1, 'shrinkB': 4}, zorder=4)
            save_figure(fig, output, f'{name}_{window}')
            fig.clear()

        fig = Figure(figsize=(13.0, 7.5), layout='constrained')
        FigureCanvasAgg(fig)
        axes = fig.subplots(2, 3)
        for ax, (metric, label) in zip(axes.flat, METRICS.items()):
            ax.set_xscale('log', base=10)
            ax.set_xticks(POINTS, [f'{value:g}' for value in POINTS])
            ax.set(xlabel='Delay weight Kₚ', ylabel=label)
            ax.grid(axis='y', alpha=0.2)
            if metric == energy:
                ax.axhline(180, color='#666666', linestyle='--', linewidth=1.0)
            for method in styles:
                draw(ax, method, POINTS, means(method, metric))
                interval = [(value, r['mean'], r['half_width']) for value in POINTS
                            if (r := rows[method, value, metric])['half_width'] is not None]
                if interval:
                    xs, ys, errors = zip(*interval)
                    ax.errorbar(xs, ys, yerr=errors, fmt='none', color=styles[method][0],
                                capsize=2, linewidth=0.8)
        axes.flat[-1].set_axis_off()
        handles, labels = axes.flat[0].get_legend_handles_labels()
        axes.flat[-1].legend(handles, labels, loc='center', frameon=False, fontsize=10)
        fig.suptitle(f'Exp4 · {window} · Pointwise 95% Student-t intervals across seeds')
        save_figure(fig, output, f'{FIGURES[-1]}_{window}')
        fig.clear()


def render_report(pairs, repro, checks):
    external = checks['external_reference_sha256']
    lines = [
        '# Exp4 Kₚ objective ablation', '',
        'Six delay weights (0.001, 0.01, 0.1, 1, 10, 100) use the same five ordered legacy seeds. '
        'The native pair uses sequential coordinate search and online training. The frozen pair uses '
        'the same seed-specific actor and interleaved Top-k b16 search with no fallback. '
        'C true-DPP b16, MTD, COB and the satellite-delay Top-k b8 policy provide context.', '',
        'The Pareto plots compare the six sampled Kₚ values within each of the four paired curves '
        'and within each window. A point is dominated if another sample on its curve uses no more '
        'energy and has no higher delay or backlog on the respective plot, with a strict improvement '
        'in at least one coordinate. Rings mark the nondominated samples and thicker lines connect '
        'them in ascending energy order. The reference curves provide context.', '',
        '`full512` covers frames 0–511 and `second_half` covers frames 256–511 of the same runs. '
        'The 180 J line marks the BS energy budget per station per frame. A point at or below '
        'that energy meets the budget on average across the observed frames, stations and seeds. '
        'The later window describes behavior within these runs. '
        'Steady-state performance, stability and convergence require separate evidence.', '',
        'Jain fairness uses cumulative satellite-routed user counts for the three BSs in each window. '
        'A seed with zero satellite routing has undefined Jain fairness. It is omitted from the Jain '
        'interval and from the corresponding paired comparison. The CSVs retain undefined counts. '
        'The mean BS virtual energy queue, in J, averages the post-decision queue values over all '
        'three stations and all frames in each seed’s window, then averages those seed means.', '',
        'The seed is the unit of replication. The CSVs report seed values, means, sample SDs and '
        'pointwise 95% Student-t intervals. Paired differences always compute true-DPP minus linear '
        'within seed. A win means a negative difference for delay, backlog, energy and virtual queue, '
        'or a positive difference for Jain fairness.', '',
        '## Archive and input verification', '',
        f'{external["matches"]}/{external["compared"]} external reference SHA-256 matches and '
        f'{external["mismatches"]} mismatches were verified with '
        f'{checks["read_only_sweep_chunks_verified"]} read-only sweep chunks. Each new trajectory '
        'matched the ordered exogenous frame hashes bound to its corresponding archived comparison '
        'method at the same Kₚ and seed. The manifest records both sets of per-chunk receipts.', '',
        f'The sealed sweep chunks are under `{SWEEP_ARCHIVE / "chunks"}` and the unified '
        f'archive and exogenous reference are under `{unified.ROOT}`. The '
        'manifest stores the sealed archive receipts under `identity.archives`, '
        'run source hashes under `identity.source_sha256`, and the archived checkpoint paths and '
        'hashes under `identity.archives.readonly.weights`. The accepted solver manifest at '
        f'`{unified.ACCEPTED}` and the three accepted KKT source hashes are bound in '
        '`identity.archives.readonly.accepted_solver_manifest` and '
        '`identity.archives.readonly.accepted_kkt_sha256`. The manifest also records host GPU gate '
        'receipts and the new sealed chunks. [Run manifest](manifest.json)', '',
        '## Unified archive reproduction at Kₚ = 0.1', '',
        f'All {repro["seeds_compared"]} native true-DPP seeds ({", ".join(map(str, SEEDS))}) '
        f'exactly reproduced the unified archive on every compared scientific field across '
        f'{repro["frames_per_seed"]} frames per seed ({repro["frames_compared"]:,} total), with '
        f'{repro["discrepancies"]} discrepancies. The full-window means across seeds were '
        f'{repro["rounded"]["delay_penalty_s"]} s/task, {repro["rounded"]["mean_backlog_mbit"]} Mbit, '
        f'and {repro["rounded"]["bs_energy_j_per_bs_frame"]} J/station/frame. The manifest’s '
        '`reproduction` section binds each seed’s result to its new and archived chunk hashes.', '',
        '## Paired mean differences', '',
        'For each pair and window, the interval counts describe how many of the six Kₚ settings '
        'favor either method with a pointwise 95% interval entirely on its side of zero. '
        'All Kₚ settings reuse the same seeds, and the two windows share frames.', '',
    ]
    for window in WINDOWS:
        lines.extend([f'### {window}', ''])
        for true_dpp, linear in PAIRS:
            selected = {(row['param_val'], row['metric']): row for row in pairs
                        if (row['window'], row['method_a'], row['method_b']) == (window, true_dpp, linear)}
            lines.extend([f'**`{true_dpp}` − `{linear}`**', '',
                          '| Metric | Favors true-DPP | Favors linear | Includes zero | Unavailable |',
                          '| ---: | ---: | ---: | ---: | ---: | ---: |'])
            for metric, label in METRICS.items():
                bounds = [(selected[value, metric]['ci95_low'], selected[value, metric]['ci95_high'])
                          for value in POINTS]
                available = [(low, high) for low, high in bounds if low is not None and high is not None]
                negative = sum(high < 0 for _, high in available)
                positive = sum(low > 0 for low, _ in available)
                dpp_count, linear_count = (positive, negative) if metric == 'leo_jain' else (negative, positive)
                includes_zero = len(available) - negative - positive
                unavailable = len(bounds) - len(available)
                lines.append(f'| {label} | {dpp_count} | {linear_count} | {includes_zero} | {unavailable} |')
            lines.extend(['', '| Kₚ | Delay (s/task) | Backlog (Mbit) | Energy (J/station/frame) | Jain | Virtual queue (J) |',
                          '| ---: | ---: | ---: | ---: | ---: | ---: |'])
            for value in POINTS:
                means = (selected[value, metric]['mean'] for metric in METRICS)
                cells = ['undefined' if mean is None else f'{mean:.4g}' for mean in means]
                lines.append('| ' + ' | '.join([f'{value:g}', *cells]) + ' |')
            lines.append('')
    lines.extend([
        'The summary contains all 480 estimates. [Summary CSV](summary.csv)', '',
        'The paired results contain 120 matched contrasts with intervals, wins, ties and losses. '
        '[Paired CSV](pair_differences.csv)', '',
    ])
    return '\n'.join(lines)


def publish(output, observations, repro, checks):
    summary, pairs = statistics(observations)
    if (len(summary), len(pairs)) != (480, 120):
        raise ValueError('unexpected publication row counts')
    with TemporaryDirectory(prefix='.publication-', dir=output) as staging_dir:
        staging = Path(staging_dir)
        write_csv(staging / 'summary.csv', summary)
        write_csv(staging / 'pair_differences.csv', pairs)
        for window in WINDOWS:
            plot_window(staging, summary, window)
        atomic_bytes(staging / 'report.md', render_report(pairs, repro, checks).encode('utf-8'))
        receipts = {name: digest(staging / name) for name in ARTIFACTS}
        # Linking fails on an existing target and preserves evidence from other output.
        for name in ARTIFACTS:
            os.link(staging / name, path_under(output, output / name))
    return {'summary_rows': len(summary), 'pair_rows': len(pairs), 'artifacts_sha256': receipts}


def path_for(output, job):
    # The smoke scope plus the stage field on a sealed chunk isolates short prefixes.
    return path_under(output, sweep.path_for(output, job))


def validate_output(output, matrix, smoke):
    allowed = {'manifest.json', 'chunks', 'batches', '.solver-objective-audit.lock'}
    if not smoke:
        allowed.add('smoke')
    existing = {path.name for path in output.iterdir()}
    if existing - allowed:
        raise ValueError(f'published or unrecognized files in output: {sorted(existing - allowed)}')
    for name in existing:
        path_under(output, output / name)
    expected = {path_for(output, job) for job in matrix}
    chunk_root = output / 'chunks'
    if chunk_root.exists() and not chunk_root.is_dir():
        raise ValueError(f'chunk location is not a directory: {chunk_root}')
    for path in chunk_root.rglob('*'):
        path_under(output, path)
        if (path.is_dir() and not any(p.is_relative_to(path) for p in expected)
                or not path.is_dir() and (not path.is_file() or path not in expected)):
            raise ValueError(f'unrecognized existing chunk output: {path}')
    manifest_path = write_target(output, output / 'manifest.json')
    if not manifest_path.exists() and any(path.exists() for path in expected):
        raise ValueError('existing chunks have no run manifest')
    return manifest_path


def load_run_manifest(path, identity, matrix):
    identity_sha = sweep.checksum(identity)
    if not path.exists():
        return {'identity': identity, 'identity_sha256': identity_sha, 'status': 'partial',
                'chunks': {}, 'batches': {}, 'reproduction': {}}
    manifest = sweep.read_json(path)
    if (manifest['identity_sha256'] != identity_sha or sweep.checksum(manifest['identity']) != identity_sha
            or manifest['status'] not in ('partial', 'failed')
            or set(manifest['chunks']) - {sweep.job_id(job) for job in matrix}):
        raise ValueError('existing manifest is complete or differs from the requested experiment')
    return manifest


def validate_new_chunk(job, chunk, hashes, parameter_sha, manifest):
    if (set(chunk) != SWEEP_CHUNK_FIELDS | {'stage'} or chunk['schema'] != SCHEMA
            or chunk['stage'] != manifest['identity']['stage']
            or chunk['identity_sha256'] != manifest['identity_sha256'] or chunk['key'] != list(job)
            or chunk['exogenous_reference_sha256'] != sweep.checksum(hashes)
            or type(chunk['workers_configured']) is not int
            or chunk['workers_configured'] != manifest['batches'][chunk['batch_id']]['workers']
            or not np.isfinite(chunk['elapsed_seconds']) or chunk['elapsed_seconds'] < 0):
        raise ValueError(f'new chunk identity, timing or reference mismatch: {job}')
    return validate_candidate(job, chunk['records'], hashes, parameter_sha)


def verify_gates(output, batches):
    for batch_id, batch in batches.items():
        gate = batch['gate']
        path = path_under(output, output / 'batches' / f'{batch_id}.gate.log')
        if (str(path.relative_to(output)) != gate['path']
                or gate['status'] != 'PASS' or digest(path) != gate['sha256']
                or f'Formal GPU gate: PASS - {sweep.GPU_UUID} is healthy and mapped exclusively as cuda:0'
                not in path.read_text(encoding='utf-8')):
            raise ValueError(f'new trajectory gate receipt mismatch: {batch_id}')


def run(stage, root, workers):
    smoke = stage == 'smoke'
    if root.resolve() != root or not root.is_dir():
        raise ValueError(f'archive root is not a canonical directory: {root}')
    matrix = candidate_jobs(smoke)
    experiment = path_under(root, root / OUTPUT)
    output = path_under(experiment, experiment / 'smoke') if smoke else experiment
    output.mkdir(parents=True, exist_ok=True)
    lock = path_under(output, output / '.solver-objective-audit.lock')
    if lock.exists() and (not lock.is_file() or lock.stat().st_nlink != 1):
        raise ValueError(f'unexpected existing output lock: {lock}')
    with OutputLock(output):
        run_locked(stage, root, output, workers, matrix)


def run_locked(stage, root, output, workers, matrix):
    smoke = stage == 'smoke'
    frames = SMOKE_FRAMES if smoke else FRAMES
    manifest_path = validate_output(output, matrix, smoke)
    if manifest_path.exists() and sweep.read_json(manifest_path)['status'] in ('complete', 'smoke_complete'):
        raise ValueError(f'experiment already completed: {manifest_path}')
    cores = sweep.physical_cores()
    if (any(os.environ.get(key) != value for key, value in MATH_ENV.items())
            or workers != (1 if smoke else FORMAL_WORKERS) or len(cores) < workers):
        raise ValueError('fixed math environment and physical worker affinity are required')

    with sweep.timed('bind read-only Exp4_K and unified archives'):
        sources, protected = source_snapshot()
        for name in protected:
            if digest(path_under(root, root / name)) != sources[name]:
                raise ValueError(f'protected source differs between runtime and archive root: {name}')
        archives, references, observations, repro_rows = prepare_archives(root, smoke)

    batch_id = uuid4().hex
    gate_path = write_target(output, output / 'batches' / f'{batch_id}.gate.log')
    if gate_path.exists():
        raise ValueError(f'gate log already exists: {gate_path}')
    with sweep.timed('host GPU gate'):
        hardware, gate = sweep.launch_gate(output, batch_id)
    os.environ['LDA_GPU_GATE_LOG'] = str(gate_path)
    software = software_identity()
    software['torch'] = str(software['torch'])
    software['matplotlib'] = sweep.matplotlib.__version__
    identity = {
        'schema': SCHEMA, 'stage': stage, 'frames_per_chunk': frames,
        'jobs': [list(job) for job in matrix], 'window_bounds': {} if smoke else {
            key: list(value) for key, value in WINDOW_BOUNDS.items()},
        'configurations': {f'{value:g}': {**vars(sweep.point_config(EXP, value)),
                                         'sim_frames': frames, 'dnn_device': 'cuda:0'}
                           for value in dict.fromkeys(job[1] for job in matrix)},
        'policy': {NATIVE: {'mode': 'true_dpp', 'order': 'sequential', 'online_training': True,
                            'audit': base.TRAJECTORY_AUDIT_MIXED},
                   FROZEN_LINEAR: {'mode': 'linear', 'order': 'interleaved', 'budget': 16,
                                   'method': unified.TOPK[FROZEN], 'k_fixed': 5,
                                   'online_training': False, 'fallback': False}},
        'archives': archives, 'source_sha256': sources, 'hardware': hardware,
        'software': software, 'math_env': MATH_ENV,
    }
    manifest = load_run_manifest(manifest_path, identity, matrix)
    manifest['batches'][batch_id] = batch = {
        'gate': gate, 'workers': workers, 'status': 'running',
        'cpu_affinity': cores[:workers] if workers > 1 else sorted(os.sched_getaffinity(0)),
        'started_at_utc': datetime.now(timezone.utc).isoformat(),
    }
    manifest['status'] = 'partial'
    manifest.pop('failure', None)
    atomic_json(manifest_path, manifest)

    def binding(job):
        _, value, seed, _ = job
        return references[value, seed][:frames], archives['parameter_sha256_by_seed'][str(seed)]

    def collect(job, chunk, *, fresh):
        key = sweep.job_id(job)
        hashes, parameter_sha = binding(job)
        path = path_for(output, job)
        error = validate_new_chunk(job, chunk, hashes, parameter_sha, manifest)
        if fresh:
            write_target(output, path)
            if path.exists():
                raise ValueError(f'new chunk would replace existing evidence: {path}')
            path.parent.mkdir(parents=True, exist_ok=True)
            unified.write_sealed(path, chunk)
        receipt = {**get_receipt(output, path), 'key': list(job), 'frames': frames,
                   'elapsed_seconds': chunk['elapsed_seconds'], 'batch_id': chunk['batch_id'],
                   'workers_configured': chunk['workers_configured'],
                   'exogenous_reference_sha256': chunk['exogenous_reference_sha256'],
                   'max_true_dpp_abs_error': error}
        if key in manifest['chunks'] and receipt != manifest['chunks'][key]:
            raise ValueError(f'chunk differs from its recorded receipt: {job}')
        manifest['chunks'][key] = receipt
        rows = chunk['records']
        if job[1] == REPRO_POINT and job[-1] == NATIVE:
            seed = str(job[2])
            result = compare_reproduction(rows, repro_rows[job[2]], frames)
            manifest['reproduction'][seed] = {
                **result, 'new_chunk_sha256': receipt['sha256'],
                'archive_chunk_sha256': archives['unified_repro_chunks'][seed]['sha256'],
            }
            if result['status'] != 'exact':
                atomic_json(manifest_path, manifest)
                raise ValueError(f'unified reproduction mismatch for seed {seed}, '
                                 f'frame {result["frame"]}, field {result["field"]}')
        if not smoke:
            observations[job] = measure(rows, chunk['workers_configured'])
        atomic_json(manifest_path, manifest)

    def persist(job, result):
        rows, seconds = result
        hashes, _ = binding(job)
        chunk = {'schema': SCHEMA, 'stage': stage, 'identity_sha256': manifest['identity_sha256'],
                 'key': list(job), 'records': rows, 'elapsed_seconds': seconds,
                 'batch_id': batch_id, 'workers_configured': workers,
                 'exogenous_reference_sha256': sweep.checksum(hashes)}
        collect(job, chunk, fresh=True)
        print(f'validated {len(manifest["chunks"])}/{len(matrix)} {sweep.job_id(job)}', flush=True)

    try:
        verify_gates(output, manifest['batches'])
        tasks = {}
        for job in matrix:
            path = path_for(output, job)
            if path.is_file():
                collect(job, unified.read_sealed(path), fresh=False)
            elif sweep.job_id(job) in manifest['chunks']:
                raise ValueError(f'missing committed chunk: {path}')
            else:
                hashes, _ = binding(job)
                tasks[job] = (job, hashes, root, archives['readonly']['weights'][str(job[2])])
        with sweep.timed(f'{stage} {len(tasks)} new trajectories'):
            sweep.run_tasks(tasks, execute_job, workers, cores, persist)

        if set(manifest['chunks']) != {sweep.job_id(job) for job in matrix}:
            raise ValueError('incomplete new chunk matrix')
        with sweep.timed('verify final input and chunk receipts'):
            if source_snapshot()[0] != sources:
                raise ValueError('runtime sources changed during trajectories')
            check_archives(root, archives)
            verify_gates(output, manifest['batches'])
            for receipt in manifest['chunks'].values():
                check_receipt(output, {key: receipt[key] for key in ('path', 'bytes', 'sha256')})
        if smoke:
            match = manifest['reproduction'][str(SEEDS[0])]
            if match['status'] != 'exact' or match['frames_compared'] != SMOKE_FRAMES:
                raise ValueError('smoke prefix failed to reproduce the unified archive')
            manifest['status'] = 'smoke_complete'
        else:
            repro = reproduction_means(manifest['reproduction'])
            checks = reference_checks(manifest['chunks'], archives['sweep_chunks'])
            manifest['reproduction_summary'] = repro
            manifest['reference_checks'] = checks
            manifest['publication'] = publish(output, observations, repro, checks)
            manifest['status'] = 'complete'
        batch['status'] = 'done'
    except BaseException as error:
        manifest['status'] = batch['status'] = 'failed'
        manifest['failure'] = repr(error)
        raise
    finally:
        batch['finished_at_utc'] = datetime.now(timezone.utc).isoformat()
        atomic_json(manifest_path, manifest)
    print(f'{manifest["status"]} · {len(matrix)} verified chunks · {output}', flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', required=True, choices=('smoke', 'run'))
    parser.add_argument('--archive-root', type=Path, default=PROJECT,
                        help='project root holding the accepted read-only archive inputs')
    parser.add_argument('--workers', type=int, help='1 for smoke, 12 for the formal batch')
    args = parser.parse_args(argv)
    expected = 1 if args.stage == 'smoke' else FORMAL_WORKERS
    if args.workers is not None and args.workers != expected:
        parser.error(f'--stage {args.stage} uses exactly {expected} worker(s)')
    run(args.stage, args.archive_root.absolute(), expected)


if __name__ == '__main__':
    main()
