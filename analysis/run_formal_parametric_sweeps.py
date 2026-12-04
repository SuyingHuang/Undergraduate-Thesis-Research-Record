"""Run or summarize the seven-group formal legacy sweep with sealed trajectory chunks."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
import os
import subprocess
import sys
import time
from types import SimpleNamespace
from uuid import UUID, uuid4

import matplotlib
import numpy as np
import torch

from analysis import run_formal_3x10_unified_5seed as unified
from analysis import scale_3x10_equivariant_trajectory as equivariant
from analysis.run_scale_3x10_pretrained_dnn import run_tasks
from analysis.run_scale_3x10_true_dpp import (
    GPU_UUID, checksum, legacy_workloads, physical_cores, read_json, require_gpu,
)
from analysis.run_search_ablation import build_exogenous_tape, exogenous_hash
from analysis.run_solver_objective_audit import (
    OutputLock, atomic_bytes, atomic_json, digest, git_identity, software_identity,
)
from analysis.scale_3x10_topk_decoder import TopKDecoder
from analysis.scale_3x10_trajectory import exogenous_reference
from analysis.search_ablation import local_decisions, parameter_summary
from config import SystemConfig
from core.agents.heuristic_actions import baseline_actions
from core.models.equivariant_actor import EquivariantOffloadingActor
from run_sweeps import EXPERIMENTS
from utils.lyapunov import lyapunov_drift_from_states
from utils.objective import objective_coefficients

PROJECT = Path(__file__).resolve().parents[1]
ORIGINAL_PROJECT = Path('/home/hp/projects/LDA/Undergraduate-Thesis-Research-Record')
RESULTS = unified.ROOT.parent
OUTPUT = PROJECT / RESULTS / 'formal_parametric_sweeps_5seed'
SCHEMA = 'formal-parametric-sweeps-5seed-v1'
ACCEPTED_UNIFIED_IDENTITY = '59f416074af5f9699d8255d39396f2830e9f28f4c51e49ebb9f7af78e759f562'
ACCEPTED_SOLVERS = ('bs_optimizer', 'coupled', 'leo_optimizer')
SEEDS = (42, 123, 456, 789, 1000)
FRAMES = 512
METHODS = ('LDA_G1', 'COB', 'MTD', 'Heuristic_satdelay_topk_b8', 'C_trueDPP_b16',
           'A_equiv_pooled_topk_b8', 'A_equiv_pooled_topk_b16')
TOPK = {name: unified.BUDGETS[unified.TOPK[name]] for name in METHODS if name in unified.TOPK}
FROZEN = frozenset(TOPK) & unified.DNN
TRUE_DPP = frozenset(TOPK) | {'C_trueDPP_b16'}
DERIVED = ('bw_per_user_bs', 'bw_per_user_sat', 'sigma1', 'sigma2', 'sigma_uavr')


def points():
    return tuple((exp, value) for exp, (_, values) in EXPERIMENTS.items() for value in values)


def jobs(selected=None, seeds=SEEDS):
    return tuple((exp, value, seed, method)
                 for exp, value in (points() if selected is None else selected)
                 for seed in seeds for method in METHODS)


def point_config(exp, value):
    parameter, values = EXPERIMENTS[exp]
    if value not in values:
        raise ValueError(f'{value!r} is not a protocol value for {exp}')
    cfg = SystemConfig()
    setattr(cfg, parameter, value)
    if parameter in ('J', 'B_c', 'B_sat'):
        cfg._update_bandwidth_params()
    if (cfg.I, cfg.channel_backend, cfg.old_bs_policy, cfg.resource_solver, cfg.L_std) != (
            3, 'legacy', 'legacy', 'coupled', 3e6):
        raise ValueError('SystemConfig no longer matches the formal legacy sweep')
    return cfg


def point_id(exp, value):
    return f'{exp}/{EXPERIMENTS[exp][0]}={value:g}'


def path_for(output, job):
    exp, value, seed, method = job
    return output / 'chunks' / point_id(exp, value) / f'seed{seed}' / f'{method}.json'


def readonly_receipts(root=PROJECT):
    unified_path = root / unified.ROOT / 'manifest.json'
    manifest = read_json(unified_path)
    identity = manifest['identity']
    if (manifest['status'] != 'complete'
            or manifest['independent_verification']['outcome']['status'] != 'PASS'
            or identity['schema'] != unified.SCHEMA
            or manifest['identity_sha256'] != ACCEPTED_UNIFIED_IDENTITY
            or checksum(identity) != ACCEPTED_UNIFIED_IDENTITY
            or identity['seeds'] != list(SEEDS)):
        raise ValueError('the accepted unified identity or independent PASS is missing')

    def resolve(item):
        relative = Path(item['path']).relative_to(ORIGINAL_PROJECT)
        path = root / relative
        if path.resolve() != root.resolve() / relative:
            raise ValueError(f'unexpected archive symlink: {relative}')
        if path.stat().st_size != item['bytes'] or digest(path) != item['sha256']:
            raise ValueError(f'archived input checksum or size mismatch: {relative}')
        return relative

    if resolve(identity['accepted_solver_manifest']) != unified.ACCEPTED:
        raise ValueError('unexpected accepted KKT manifest path')
    accepted = read_json(root / unified.ACCEPTED)['fast_solvers']
    solvers = {}
    for name in ACCEPTED_SOLVERS:
        path = Path(f'core/optimizers/{name}.py')
        sha = digest(root / path)
        if (Path(accepted[name]['path']).relative_to(ORIGINAL_PROJECT) != path
                or sha != accepted[name]['sha256']
                or sha != identity['sources_sha256'][str(path)]):
            raise ValueError(f'current solver differs from the accepted KKT source: {path}')
        solvers[str(path)] = sha

    weights = {}
    for seed in SEEDS:
        item = identity['weights'][str(seed)]
        archive = (unified.ROOT.with_name('scale_3x10_equivariant_pooled_topk')
                   if seed in SEEDS[:3] else unified.ROOT)
        path = resolve(item)
        if path != archive / 'checkpoints' / f'pooled_equivariant_seed{seed}.pt':
            raise ValueError(f'unexpected weight provenance for seed {seed}: {path}')
        weights[str(seed)] = {**item, 'relative_path': str(path)}
    return {'unified_manifest_sha256': digest(unified_path),
            'unified_identity_sha256': ACCEPTED_UNIFIED_IDENTITY,
            'accepted_solver_manifest': identity['accepted_solver_manifest'],
            'accepted_kkt_sha256': solvers, 'weights': weights}


def design_identity(frames, seeds, smoke):
    provenance = readonly_receipts()
    source_paths = ['config.py', 'main.py', 'run_sweeps.py', 'scripts/formal_gpu_gate',
                    'systemd/formal-gpu.env']
    for folder in ('analysis', 'core', 'utils'):
        source_paths.extend(str(p.relative_to(PROJECT))
                            for p in sorted((PROJECT / folder).rglob('*.py')))

    configurations = {}
    for exp, value in points():
        cfg = point_config(exp, value)
        configurations[point_id(exp, value)] = {**vars(cfg), 'sim_frames': frames, 'dnn_device': 'cuda:0'}
    return {
        'schema': SCHEMA, 'mode': 'smoke' if smoke else 'formal', 'frames_per_chunk': frames,
        'seeds': list(seeds), 'methods': list(METHODS),
        'groups': {exp: {'parameter': parameter, 'values': values}
                   for exp, (parameter, values) in EXPERIMENTS.items()},
        'group_order': list(EXPERIMENTS), 'configurations': configurations,
        'window_bounds': {} if smoke else {'full512': [0, FRAMES], 'second_half': [FRAMES // 2, FRAMES]},
        'policy': {'MTD_k_sat_per_BS': 2, 'LDA_G1': 'linear/sequential, native online training',
                   'true_dpp_methods': sorted(TRUE_DPP), 'true_dpp_atol': 1e-12,
                   'candidate_budgets': {**TOPK, 'C_trueDPP_b16': 16, 'COB': 1, 'MTD': 1},
                   'topk_fallback': False, 'frozen_actor': 'EquivariantOffloadingActor(I,J,64)',
                   'frozen_actor_parameter_count': 36353, 'policy_seed': 'same as environment seed',
                   'physical_limits': unified.LIMITS},
        'provenance': provenance, 'device_uuid': GPU_UUID,
        'source_sha256': {path: digest(PROJECT / path) for path in source_paths},
    }


def parameter_hashes(design):
    """Bind the actual tensor bytes as well as the serialized archive files."""
    actor = EquivariantOffloadingActor(3, 10, 64)
    hashes = {}
    for seed, item in design['provenance']['weights'].items():
        state = torch.load(PROJECT / item['relative_path'], map_location='cpu', weights_only=True)
        actor.load_state_dict(state, strict=True)
        summary = parameter_summary(SimpleNamespace(actors=actor))
        if summary['parameter_count'] != design['policy']['frozen_actor_parameter_count']:
            raise ValueError('accepted equivariant parameter count changed')
        hashes[seed] = summary['hash']
    return hashes


def reference(cfg, frames, seed):
    workloads = legacy_workloads(cfg, frames, seed)
    entries = exogenous_reference(cfg, workloads, seed)
    return [row['exogenous_hash'] for row in entries]


def reject_rounding(values, limit, name, corrections, excess):
    """Apply the existing Top-k pre-score check without permitting projection."""
    if not np.all(np.isfinite(values)) or np.any(values < 0) or np.any(values > limit):
        raise ValueError(f'raw Top-k {name} exceeds physical bounds: max={values.max():.17g}, limit={limit:g}')
    return np.ones_like(values)


@contextmanager
def strict_topk():
    # The reused trajectory runs one job at a time per process.
    original = equivariant._nominal_cap_scale
    equivariant._nominal_cap_scale = reject_rounding
    try:
        yield
    finally:
        equivariant._nominal_cap_scale = original


def validate_topk(row, workload, local, where):
    method = row['method']
    ledger = row['search_record']
    ranking = ledger['ranked_optional_flat_indices']
    optional_indices = np.flatnonzero((local == 0) & (workload > 0))
    if sorted(ranking) != optional_indices.tolist():
        raise ValueError(f'Top-k ranking includes incorrect or duplicate users: {where}')
    if method == 'Heuristic_satdelay_topk_b8':
        scores = -workload / (np.asarray(row['channels']['R_sat_bps']) + 1e-9)
    else:
        scores = np.zeros(workload.shape)
        scores.ravel()[ranking] = -np.arange(len(ranking))
    decoder = TopKDecoder(scores, local, workload)
    first = decoder.first_batch(TOPK[method])
    first_k = row['first_batch_optional_k']
    if not 0 <= first_k < len(first):
        raise ValueError(f'Top-k first winner is not a prefix: {where}')
    second = decoder.second_batch(first, first[first_k]) if TOPK[method] == 16 else []
    proposed = [*first, *second]
    count = row['candidate_count']
    batches = [len(first)] + ([len(second)] if second else [])
    if (tuple(ranking) != decoder.ranking or ledger['budget'] != TOPK[method]
            or ledger['used'] != count or ledger['search_used'] != count or len(proposed) != count
            or ledger['truncated'] or ledger['duplicate_inputs'] or ledger['cache_hits']
            or ledger['evaluated_batches'] != batches or ledger['rounds'] != len(batches)
            or row['fallback_winner'] is not None or row['candidate_audit']['baseline_selected']
            or ledger['candidate_optional_cardinalities'] != [decoder.optional_count(b) for b in proposed]
            or not any(np.array_equal(row['action']['b'], b) for b in proposed)):
        raise ValueError(f'Top-k budget or deduplicated prefix ledger invalid: {where}')
    if (set(row['solver_rounding_corrections']) != set(unified.LIMITS)
            or set(row['solver_rounding_max_raw_excess']) != set(unified.LIMITS)
            or any(row['solver_rounding_max_raw_excess'].values())):
        raise ValueError(f'unverified raw Top-k resource bounds: {where}')


def validate_frames(job, cfg, rows, hashes, parameter_hash):
    _, _, seed, method = job
    error_max = unified.validate_rows(('legacy', seed, method), rows, hashes, None)
    shape = (cfg.I, cfg.J)
    before = (np.zeros(shape), np.zeros(shape), np.zeros(cfg.I))
    weights = objective_coefficients(cfg)
    for index, row in enumerate(rows):
        where = (*job, index)

        def array(values, expected_shape):
            result = np.asarray(values, dtype=float)
            if (result.shape != expected_shape or not np.all(np.isfinite(result))
                    or np.any(result < 0)):
                raise ValueError(f'invalid scientific array: {where}')
            return result

        workload = array(row['workload_bits'], shape)
        for key in ('R_bs_bps', 'R_sat_bps', 'T_prop_s'):
            array(row['channels'][key], shape)
        action = row['action']
        b, local = (array(action[name], shape) for name in ('b', 'l'))
        if np.any((b != 0) & (b != 1)) or not np.array_equal(local, local_decisions(cfg, workload)):
            raise ValueError(f'invalid local/offload route: {where}')
        leo = (local == 0) & (b == 0)
        if (row['leo_users_by_bs'] != leo.sum(axis=1).tolist()
                or row['leo_users'] != int(leo.sum()) or row['local_users'] != int(local.sum())):
            raise ValueError(f'action route counters differ: {where}')
        if method == 'COB' and np.any(leo):
            raise ValueError(f'COB routed a task to the satellite: {where}')
        if method == 'MTD':
            _, expected_b = baseline_actions(local, workload, np.asarray(row['channels']['R_sat_bps']), 2)
            if not np.array_equal(b[local == 0], expected_b[local == 0]):
                raise ValueError(f'MTD k_sat=2 per BS or delay ranking violated: {where}')
        if row['policy_seed'] != seed:
            raise ValueError(f'policy seed mismatch: {where}')
        updates = row['online_updates_by_bs']
        if (len(updates) != cfg.I or any(type(n) is not int or n not in (0, 1) for n in updates)
                or sum(updates) != row['online_updates']):
            raise ValueError(f'invalid online training counters: {where}')

        f_bs, f_sat = (array(action[name], shape) for name in ('f_bs', 'f_sat'))
        sat_frequency = np.asarray(row['sat_node_frequency_hz'])
        if (not sat_frequency.size or np.sum(f_sat) != sat_frequency[-1]
                or not np.array_equal(f_bs.sum(axis=1), row['bs_node_frequency_hz'])
                or np.any(f_bs[local.astype(bool) | leo])
                or np.any(f_sat[~leo])):
            raise ValueError(f'physical allocation ledger differs from action: {where}')
        array(row['bs_old_node_frequency_hz'], (cfg.I,))
        array(row['bs_node_energy_j'], (cfg.I,))
        array(row['sat_node_energy_j'], sat_frequency.shape)
        for name in ('physical_raw_excess', 'physical_violations'):
            if set(row[name]) != set(unified.LIMITS):
                raise ValueError(f'incomplete physical ledger: {where} {name}')

        after = tuple(array(row['after'][name], dims) for name, dims in
                      (('Q_bs_bits', shape), ('Q_sat_bits', shape), ('E_BS_j', (cfg.I,))))
        if float(np.sum(after[0] + after[1]) / 1e6) != row['backlog_total_mbit']:
            raise ValueError(f'backlog differs from recorded queues: {where}')
        mode = 'true_dpp' if method in TRUE_DPP else 'linear'
        if row['upper_objective_mode'] != mode:
            raise ValueError(f'objective mode mismatch: {where}')
        if method in TRUE_DPP:
            posterior = lyapunov_drift_from_states(
                *before, *after, queue_weight=weights['queue'], energy_weight=weights['energy'])
            posterior += weights['paoi'] * (row['cost_mean_seconds'] * (cfg.I * cfg.J))
            analytic = row['true_dpp_analytic']
            error = abs(analytic - posterior)
            if (row['active_score'] != analytic or posterior != row['true_dpp_posterior']
                    or error != row['true_dpp_abs_error'] or error > 1e-12):
                raise ValueError(f'true_dpp score does not match the committed queues: {where}')
        elif not np.isfinite(row['G1']) or row['active_score'] != row['G1']:
            raise ValueError(f'linear score mismatch: {where}')
        before = after

        count = row['candidate_count']
        ledger = row['search_record']
        if type(count) is not int:
            raise ValueError(f'candidate count is not an integer: {where}')
        if method in ('COB', 'MTD') and count != 1:
            raise ValueError(f'fixed action scored more than once: {where}')
        if method == 'LDA_G1':
            native_cap = cfg.coordinate_search_rounds * (1 + 2 * int((local == 0).sum())) + 2
            if count > native_cap:
                raise ValueError(f'native coordinate candidate count exceeds its bound: {where}')
        if method == 'C_trueDPP_b16' and (ledger['used'] != count or ledger['budget'] != 16):
            raise ValueError(f'climb budget ledger invalid: {where}')
        if method in TOPK:
            validate_topk(row, workload, local, where)
    if method in FROZEN and (not parameter_hash or rows[0]['initial_parameter_sha256'] != parameter_hash):
        raise ValueError(f'frozen actor does not match the accepted seed tensors: {job}')
    return error_max


def load_chunk(path, identity_sha, job, cfg, hashes, parameter_hash):
    chunk = unified.read_sealed(path)
    if (chunk['schema'] != SCHEMA or chunk['identity_sha256'] != identity_sha
            or chunk['key'] != list(job) or chunk['exogenous_reference_sha256'] != checksum(hashes)
            or not np.isfinite(chunk['elapsed_seconds']) or chunk['elapsed_seconds'] < 0
            or type(chunk['workers_configured']) is not int or chunk['workers_configured'] < 1
            or not chunk['batch_id']):
        raise ValueError(f'chunk identity, reference or timing metadata mismatch: {job}')
    error = validate_frames(job, cfg, chunk['records'], hashes, parameter_hash)
    return chunk, error


@contextmanager
def timed(label):
    started = time.perf_counter()
    print(f'{datetime.now(timezone.utc).isoformat()} START {label}', flush=True)
    try:
        yield
    except BaseException as error:
        print(f'FAIL {label} after {time.perf_counter() - started:.3f}s {error!r}', flush=True)
        raise
    else:
        print(f'DONE {label} in {time.perf_counter() - started:.3f}s', flush=True)


def execute_job(job, frames, hashes, weight_receipt):
    exp, value, seed, method = job
    started = time.perf_counter()
    with timed(f'trajectory {job}'):
        cfg = point_config(exp, value)
        cfg.dnn_device = 'cuda:0'
        workloads = legacy_workloads(cfg, frames, seed)
        tape = build_exogenous_tape(cfg, frames, seed)
        for frame, (load, entry, expected) in enumerate(zip(workloads, tape, hashes, strict=True)):
            if exogenous_hash(load, *(entry[name] for name in ('R_bs', 'R_sat', 'T_prop'))) != expected:
                raise ValueError(f'independent legacy inputs differ at {job} frame {frame}')
        weight = None
        if method in FROZEN:
            weight = PROJECT / weight_receipt['relative_path']
            if digest(weight) != weight_receipt['sha256']:
                raise ValueError(f'frozen archive changed before run: {weight}')
        spec = {'cfg': cfg, 'workloads': workloads, 'legacy_tape': tape, 'pass_mask': None}
        with strict_topk():
            rows = unified.run_trajectory(('legacy', seed, method), spec, hashes, weight)
        if weight is not None and digest(weight) != weight_receipt['sha256']:
            raise ValueError(f'frozen archive changed during run: {weight}')
    return rows, time.perf_counter() - started


def launch_gate(output, batch_id):
    log = output / 'batches' / f'{batch_id}.gate.log'
    if log.resolve() != log:
        raise ValueError(f'gate log path is symlinked: {log}')
    log.parent.mkdir(exist_ok=True)
    env = {**os.environ, 'PYTHON_BIN': sys.executable}
    result = subprocess.run([PROJECT / 'scripts/formal_gpu_gate'], cwd=PROJECT, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
    atomic_bytes(log, result.stdout)
    print(result.stdout.decode(errors='replace'), end='', flush=True)
    if result.returncode:
        raise RuntimeError(f'host formal_gpu_gate failed (exit {result.returncode}), see {log}')
    hardware, gate = require_gpu(log)
    return hardware, {**gate, 'path': str(log.relative_to(output))}


def checked_manifest(output, design):
    path = output / 'manifest.json'
    if path.resolve() != path:
        raise ValueError(f'manifest path is symlinked: {path}')
    if not path.exists():
        return None
    manifest = read_json(path)
    identity = manifest['identity']
    if manifest['identity_sha256'] != checksum(identity) or identity['design'] != design:
        raise ValueError('manifest identity, protocol, sources or checkpoint receipts changed')
    gpu = identity['hardware']
    if (gpu['name'] != 'NVIDIA GeForce RTX 4090' or not gpu['cuda_available']
            or gpu['visible_devices'] != GPU_UUID or gpu['expected_uuid'] != GPU_UUID
            or gpu['uuid'].removeprefix('GPU-').lower() != GPU_UUID[4:]):
        raise ValueError('manifest hardware does not match the formal RTX 4090')
    return manifest


def job_id(job):
    exp, value, seed, method = job
    return f'{point_id(exp, value)}/seed{seed}/{method}'


def chunk_index(output, matrix, manifest):
    paths = {path_for(output, job): job_id(job) for job in matrix}
    present = set((output / 'chunks').rglob('*.json'))
    if present - paths.keys():
        raise ValueError(f'unexpected chunk paths: {sorted(present - paths.keys())[:3]}')
    present_ids = {paths[path] for path in present}
    missing = manifest['chunks'].keys() - present_ids
    if missing:
        raise ValueError(f'previously committed chunks missing: {sorted(missing)[:3]}')
    if any(path.resolve() != path for path in present):
        raise ValueError('symlinked chunk paths are not permitted')
    return present


def checked_gate(output, manifest, batch_id):
    if UUID(hex=batch_id).hex != batch_id:
        raise ValueError(f'invalid chunk batch ID: {batch_id}')
    batch = manifest['batches'][batch_id]
    gate = batch['gate']
    path = output / 'batches' / f'{batch_id}.gate.log'
    if (gate['status'] != 'PASS' or gate['path'] != str(path.relative_to(output)) or path.resolve() != path
            or digest(path) != gate['sha256']
            or f'Formal GPU gate: PASS - {GPU_UUID} is healthy and mapped exclusively as cuda:0'
            not in path.read_text()):
        raise ValueError(f'GPU gate receipt changed for batch {batch_id}')
    return batch


def chunk_receipt(path, chunk, error):
    return {'sha256': digest(path), 'frames': len(chunk['records']), 'batch_id': chunk['batch_id'],
            'elapsed_seconds': chunk['elapsed_seconds'], 'max_true_dpp_abs_error': error}


def read_committed(output, manifest, job, cfg, hashes, gate_cache):
    path = path_for(output, job)
    identity = manifest['identity']
    parameter_hash = identity['parameter_sha256_by_seed'][str(job[2])]
    chunk, error = load_chunk(path, manifest['identity_sha256'], job, cfg, hashes, parameter_hash)
    batch_id = chunk['batch_id']
    if batch_id not in gate_cache:
        gate_cache[batch_id] = checked_gate(output, manifest, batch_id)
    if chunk['workers_configured'] != gate_cache[batch_id]['workers']:
        raise ValueError(f'chunk concurrency differs from its gate batch: {job}')
    receipt = chunk_receipt(path, chunk, error)
    committed = manifest['chunks'].get(job_id(job))
    if committed is not None and receipt != committed:
        raise ValueError(f'chunk differs from its committed receipt: {job}')
    manifest['chunks'][job_id(job)] = receipt
    return chunk


def progress(manifest, matrix):
    planned = dict.fromkeys(EXPERIMENTS, 0)
    for exp, *_ in matrix:
        planned[exp] += 1
    frames = manifest['identity']['design']['frames_per_chunk']
    groups = {exp: {'expected_chunks': count, 'committed_chunks': 0, 'frames': 0,
                    'expected_frames': count * frames}
              for exp, count in planned.items()}
    for key, receipt in manifest['chunks'].items():
        group = groups[key.split('/')[0]]
        group['committed_chunks'] += 1
        group['frames'] += receipt['frames']
    manifest['groups'] = groups


def case_jobs(matrix, selection, seeds):
    allowed = set(matrix)
    for exp, value in selection:
        for seed in seeds:
            yield (exp, value, seed), tuple(job for job in jobs(((exp, value),), (seed,)) if job in allowed)


def evaluate(output, design, selected, workers, limit):
    started = time.perf_counter()
    started_at = datetime.now(timezone.utc).isoformat()
    batch_id = uuid4().hex
    with timed('host GPU gate'):
        hardware, gate = launch_gate(output, batch_id)

    seeds, frames = design['seeds'], design['frames_per_chunk']
    manifest = checked_manifest(output, design)
    matrix = jobs(points() if design['mode'] == 'formal' else selected, seeds)
    manifest_path = output / 'manifest.json'
    # Smoke has a separate manifest and uses one fixed selection per scratch tree.
    if design['mode'] == 'smoke' and manifest is not None and manifest['smoke_points'] != [
            list(point) for point in selected]:
        raise ValueError('reuse the same point set for this smoke output')
    with timed('execution identity'):
        software = software_identity()
        software.pop('protocol')
        software['matplotlib'] = matplotlib.__version__
        identity = {'design': design, 'hardware': hardware, 'software': software,
                    'parameter_sha256_by_seed': parameter_hashes(design),
                    'cpu_math_threads': {name: os.environ.get(name) for name in
                                         ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                                          'CUBLAS_WORKSPACE_CONFIG')}}
        if manifest is None:
            manifest = {'identity': identity, 'identity_sha256': checksum(identity),
                        'status': 'partial', 'git': git_identity(), 'chunks': {}, 'batches': {}}
            if design['mode'] == 'smoke':
                manifest['smoke_points'] = [list(point) for point in selected]
        elif identity != manifest['identity']:
            raise ValueError('hardware, software, math threads or verified weights changed since the first batch')

    cores = physical_cores()
    if not 1 <= workers <= len(cores):
        raise ValueError(f'workers must be between 1 and {len(cores)} available physical cores')
    previous_status = manifest['status']
    batch = {'gate': gate, 'workers': workers, 'cpu_affinity': cores[:workers] if workers > 1
             else sorted(os.sched_getaffinity(0)), 'selection': [list(point) for point in selected],
             'limit_new_chunks': limit, 'started_at_utc': started_at, 'status': 'running', 'new_chunks': 0}
    manifest['batches'][batch_id] = batch
    progress(manifest, matrix)
    atomic_json(manifest_path, manifest)
    gate_cache = {batch_id: batch}
    scheduled = {}
    kwargs_by_job = {}
    try:
        with timed('resume validation and independent exogenous references'):
            present = chunk_index(output, matrix, manifest)
            for (exp, value, seed), candidates in case_jobs(matrix, selected, seeds):
                checked = [job for job in candidates if path_for(output, job) in present]
                remaining = [job for job in candidates if path_for(output, job) not in present]
                if limit:
                    remaining = remaining[:max(0, limit - len(scheduled))]
                if not (checked or remaining):
                    continue
                cfg = point_config(exp, value)
                hashes = reference(cfg, frames, seed)
                for job in checked:
                    read_committed(output, manifest, job, cfg, hashes, gate_cache)
                weight = design['provenance']['weights'][str(seed)]
                for job in remaining:
                    scheduled[job] = (job, frames, hashes, weight)
                    kwargs_by_job[job] = (cfg, hashes, identity['parameter_sha256_by_seed'][str(seed)])
        batch['scheduled_chunks'] = len(scheduled)
        if scheduled:
            manifest['status'] = 'partial'
            manifest.pop('publication', None)
        progress(manifest, matrix)
        atomic_json(manifest_path, manifest)

        def persist(job, result):
            rows, elapsed = result
            with timed(f'validate and commit {job}'):
                cfg, hashes, actor_hash = kwargs_by_job[job]
                error = validate_frames(job, cfg, rows, hashes, actor_hash)
                path = path_for(output, job)
                if path.exists() or path.resolve() != path:
                    raise ValueError(f'cannot overwrite a chunk: {path}')
                path.parent.mkdir(parents=True, exist_ok=True)
                chunk = {'schema': SCHEMA, 'identity_sha256': manifest['identity_sha256'],
                         'key': list(job), 'exogenous_reference_sha256': checksum(hashes),
                         'batch_id': batch_id, 'workers_configured': workers,
                         'records': rows, 'elapsed_seconds': elapsed}
                unified.write_sealed(path, chunk)
                manifest['chunks'][job_id(job)] = chunk_receipt(path, chunk, error)
                batch['new_chunks'] += 1
                progress(manifest, matrix)
                atomic_json(manifest_path, manifest)

        with timed(f'evaluate {len(scheduled)} new chunks on up to {workers} worker(s)'):
            run_tasks(scheduled, execute_job, workers, cores, persist)
        if design_identity(frames, seeds, design['mode'] == 'smoke') != design:
            raise ValueError('source or read-only archive changed during evaluation')
        if len(manifest['chunks']) == len(matrix):
            manifest['status'] = ('smoke_complete' if design['mode'] == 'smoke' else
                                  'complete' if previous_status == 'complete' and not scheduled else 'evaluated')
        batch['status'] = 'done'
    except BaseException as error:
        manifest['status'] = batch['status'] = 'failed'
        manifest.pop('publication', None)
        batch['failure'] = repr(error)
        raise
    finally:
        batch['elapsed_seconds'] = time.perf_counter() - started
        progress(manifest, matrix)
        atomic_json(manifest_path, manifest)
    print(f'{manifest["status"]}: {len(manifest["chunks"])}/{len(matrix)} chunks', flush=True)


def summarize_case(output, manifest, case, group):
    from analysis.formal_parametric_sweep_report import seed_metrics

    exp, value, seed = case
    with timed(f'summary validation {case}'):
        cfg = point_config(exp, value)
        hashes = reference(cfg, FRAMES, seed)
        observations, gate_cache = {}, {}
        for job in group:
            chunk = read_committed(output, manifest, job, cfg, hashes, gate_cache)
            observations[job] = seed_metrics(chunk['records'], chunk['workers_configured'])
    return observations, manifest['chunks']


def summarize(output, design, workers):
    from analysis.formal_parametric_sweep_report import publish

    matrix = jobs()
    manifest = checked_manifest(output, design)
    if manifest is None:
        raise ValueError(f'no formal manifest in {output}')
    cores = physical_cores()
    if not 1 <= workers <= len(cores):
        raise ValueError(f'workers must be between 1 and {len(cores)} available physical cores')
    path = output / 'manifest.json'
    started = time.perf_counter()
    manifest.pop('publication', None)
    manifest['status'] = 'summarizing'
    atomic_json(path, manifest)
    try:
        with timed('validate formal matrix and regenerate paired input references'):
            present = chunk_index(output, matrix, manifest)
            if len(present) != len(matrix):
                manifest['status'] = 'partial'
                raise ValueError(f'incomplete formal matrix: {len(present)}/{len(matrix)} chunks')
            if parameter_hashes(design) != manifest['identity']['parameter_sha256_by_seed']:
                raise ValueError('manifest tensor hashes differ from the accepted actor checkpoints')
            observations = {}
            tasks = {}
            for case, group in case_jobs(matrix, points(), SEEDS):
                receipts = {key: manifest['chunks'][key] for key in map(job_id, group)
                            if key in manifest['chunks']}
                binding = {'identity': manifest['identity'], 'identity_sha256': manifest['identity_sha256'],
                           'batches': manifest['batches'], 'chunks': receipts}
                tasks[case] = (output, binding, case, group)

            def collect(_case, result):
                values, receipts = result
                observations.update(values)
                manifest['chunks'].update(receipts)

            run_tasks(tasks, summarize_case, workers, cores, collect)
            maxima = {
                method: max(manifest['chunks'][job_id(job)]['max_true_dpp_abs_error']
                            for job in matrix if job[3] == method)
                for method in sorted(TRUE_DPP)
            }
        with timed('publish seven formal summaries and figures'):
            progress(manifest, matrix)
            artifacts = publish(output, observations, manifest)
            if design_identity(FRAMES, list(SEEDS), False) != design:
                raise ValueError('source or read-only archive changed before publication')
            manifest['publication'] = {'artifacts_sha256': artifacts, 'summary_workers': workers,
                                       'elapsed_seconds': time.perf_counter() - started,
                                       'validated_chunks': len(observations),
                                       'validated_frames': len(observations) * FRAMES,
                                       'max_true_dpp_abs_error_by_method': maxima}
            manifest.pop('last_summary_failure', None)
            manifest['status'] = 'complete'
    except BaseException as error:
        if manifest['status'] != 'partial':
            manifest['status'] = 'failed'
        manifest['last_summary_failure'] = {'error': repr(error),
                                            'elapsed_seconds': time.perf_counter() - started}
        raise
    finally:
        progress(manifest, matrix)
        atomic_json(path, manifest)


def select_points(experiments, point_arguments):
    selected = set()
    for name, raw in point_arguments:
        parameter, values = EXPERIMENTS[name]
        try:
            target = Decimal(raw)
            value = next(value for value in values if target == Decimal(str(value)))
        except (InvalidOperation, StopIteration):
            raise ValueError(f'{name} {parameter} has no protocol value {raw!r}') from None
        selected.add((name, value))
    if experiments:
        selected.update((exp, value) for exp, value in points() if exp in experiments)
    if not experiments and not point_arguments:
        return points()
    return tuple(point for point in points() if point in selected)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', required=True, choices=('plan', 'evaluate', 'summarize'))
    parser.add_argument('--experiments', nargs='+', choices=tuple(EXPERIMENTS))
    parser.add_argument('--point', action='append', nargs=2, default=[], metavar=('GROUP', 'RAW_VALUE'),
                        help='repeat for exact points, unioned with any chosen complete groups')
    parser.add_argument('--workers', type=int, default=1,
                        help='parallel evaluate or CPU-only summary workers')
    parser.add_argument('--limit-new-chunks', type=int, default=0,
                        help='maximum new full chunks per evaluate call (0 schedules all selected)')
    parser.add_argument('--smoke-output', type=Path,
                        help='evaluate a short, one-seed smoke in isolated scratch or formal output/smoke/')
    parser.add_argument('--smoke-seed', type=int, choices=SEEDS)
    parser.add_argument('--smoke-frames', type=int)
    args = parser.parse_args(argv)
    if args.limit_new_chunks < 0 or args.workers < 1:
        parser.error('workers must be positive and the chunk limit nonnegative')
    if any(name not in EXPERIMENTS for name, _ in args.point):
        parser.error(f'point group must be one of {", ".join(EXPERIMENTS)}')
    try:
        selected = select_points(args.experiments, args.point)
    except ValueError as error:
        parser.error(str(error))
    smoke = args.smoke_output is not None
    if not smoke and (args.smoke_seed is not None or args.smoke_frames is not None):
        parser.error('smoke seed and frame options require --smoke-output')
    smoke_frames = 16 if args.smoke_frames is None else args.smoke_frames
    if smoke and not 1 <= smoke_frames < FRAMES:
        parser.error('smoke needs 1–511 frames')
    if args.stage == 'summarize' and (smoke or args.experiments or args.point or args.limit_new_chunks):
        parser.error('summarize requires the entire formal matrix')
    frames, seeds = (smoke_frames, [args.smoke_seed or 42]) if smoke else (FRAMES, list(SEEDS))
    if args.stage == 'plan':
        for exp, value in selected:
            print(point_id(exp, value))
        print(f'{len(selected)} points, {len(jobs(selected, seeds))} chunks, '
              f'{len(jobs(selected, seeds)) * frames} frames')
        return
    output = OUTPUT
    if smoke:
        output = args.smoke_output.resolve()
        if (output == PROJECT or PROJECT.is_relative_to(output)
                or (output.is_relative_to(PROJECT) and not output.is_relative_to(OUTPUT / 'smoke'))):
            parser.error('smoke output must be isolated scratch or under the formal output smoke subtree')
    if output != output.resolve():
        parser.error('the formal output path may not be a symlink')
    with timed(f'{args.stage} under {output}'):
        with timed('check read-only provenance'):
            design = design_identity(frames, seeds, smoke)
        if args.stage == 'summarize' and not output.is_dir():
            raise ValueError(f'no formal matrix in {output}')
        if smoke and output.exists() and not (output / 'manifest.json').exists():
            if set(path.name for path in output.iterdir()) - {'batches', '.solver-objective-audit.lock'}:
                raise ValueError(f'smoke output must be dedicated to this run: {output}')
        output.mkdir(parents=True, exist_ok=True)
        with OutputLock(output):
            if args.stage == 'summarize':
                summarize(output, design, args.workers)
            else:
                evaluate(output, design, selected, args.workers, args.limit_new_chunks)


if __name__ == '__main__':
    main()
