"""Run or summarize the seven-group formal legacy sweep with sealed trajectory chunks."""
from __future__ import annotations

import argparse
import copy
from contextlib import contextmanager
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
import os
import re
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
from analysis.scale_3x10_trajectory import (
    DPP_ABS_TOLERANCE, DPP_ROUNDOFF_UNITS, TRAJECTORY_AUDIT_FIELD,
    TRAJECTORY_AUDIT_MIXED, exogenous_reference,
    mixed_tolerance_bounds, roundoff_envelope,
)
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
AUDIT_TRANSITION_SCHEMA = 'formal-parametric-sweeps-audit-adoption-v1'
AUTHORIZED_PRIOR_IDENTITY_SHA256 = (
    'c11641ac49ee9a084853ee844a8fc2e2c4510582d92b2d433074e9a8886ebea7')
AUTHORIZED_PRIOR_MANIFEST_SHA256 = (
    'd88a618847f6463c2d89335b57c5b80e170e84410f76aa852c2b3c7337f9a9e5')
EXPECTED_MATRIX_CHUNKS = 1120
EXPECTED_PRESERVED_CHUNKS = 700
EXPECTED_PRESERVED_FRAMES = 358400
EXPECTED_CURRENT_CHUNKS = 420
REMAINING_EXP4_VALUES = (10, 100)
BATCH3_GROUPS = frozenset(('Exp5_UAV', 'Exp6_Bc', 'Exp7_Bsat'))
# These are the only reviewed source files whose design hashes may move in the
# audit transition.  The historical identity is compared path-by-path first.
AUDIT_SOURCE_PATHS = (
    'analysis/scale_3x10_trajectory.py',
    'analysis/scale_3x10_topk_trajectory.py',
    'analysis/scale_3x10_equivariant_trajectory.py',
    'analysis/scale_3x10_pretrained_trajectory.py',
    'analysis/run_formal_parametric_sweeps.py',
    'analysis/formal_parametric_sweep_report.py',
)
AUDIT_POLICY_FIELDS = (
    'true_dpp_acceptance',
    'true_dpp_absolute_diagnostic',
    'true_dpp_envelope_units',
    'true_dpp_mixed_floor',
    'true_dpp_mixed_relative',
    'true_dpp_state_limits',
    'true_dpp_legacy_chunks',
    'true_dpp_current_chunks',
)


def points():
    return tuple((exp, value) for exp, (_, values) in EXPERIMENTS.items() for value in values)


def jobs(selected=None, seeds=SEEDS):
    return tuple((exp, value, seed, method)
                 for exp, value in (points() if selected is None else selected)
                 for seed in seeds for method in METHODS)


def preserved_jobs():
    """The exact 700 sealed chunks covered by the audit-only migration."""
    return tuple(job for job in jobs()
                 if job[0] not in BATCH3_GROUPS
                 and not (job[0] == 'Exp4_K' and job[1] in REMAINING_EXP4_VALUES))


def preserved_cases():
    return tuple(dict.fromkeys((job[0], job[1], job[2]) for job in preserved_jobs()))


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
                   'physical_limits': unified.LIMITS,
                   # Narrow audit metadata: the serialized per-point configurations
                   # stay byte-identical to the historical design.
                   'true_dpp_acceptance': 'state+operation_envelope+mixed_scale',
                   'true_dpp_absolute_diagnostic': 1e-12,
                   'true_dpp_envelope_units': 8,
                   'true_dpp_mixed_floor': 1e-12,
                   'true_dpp_mixed_relative': 1e-12,
                   'true_dpp_state_limits': 'three predicted-state ULP checks unchanged',
                   'true_dpp_legacy_chunks': EXPECTED_PRESERVED_CHUNKS,
                   'true_dpp_current_chunks': EXPECTED_CURRENT_CHUNKS},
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


def _validate_rows(job, rows, hashes, pass_mask, audit):
    """Reuse the unified strict row audit, with the audit-mode DPP gate.

    The historical arm keeps the fixed 1e-12 absolute threshold.  New chunks do
    not: their complete operation witness is validated separately by
    ``validate_true_dpp_witness`` and the aggregate gate is applied there.
    """
    arm, seed, method = job
    if not rows or len(rows) != len(hashes):
        raise ValueError(f'incomplete trajectory: {job}, {len(rows)} vs {len(hashes)}')
    previous = None
    max_error = 0.0
    for frame, (row, expected) in enumerate(zip(rows, hashes, strict=True)):
        where = (*job, frame)
        if (row['arm'], row['seed'], row['method'], row['frame']) != where:
            raise ValueError(f'frame identifier mismatch: {where}')
        if row['exogenous_hash'] != expected or unified.hash_inputs(row) != expected:
            raise ValueError(f'exogenous mismatch: {where}')
        if previous is not None and row['state_hash'] != previous:
            raise ValueError(f'state chain mismatch: {where}')
        previous = row['after_state_hash']
        if arm == 'rf' and (row['pass_available'] != bool(pass_mask[frame])
                            or row['reference_relay_tx_power_w'] != 10.0):
            raise ValueError(f'frozen RF pass mismatch: {where}')
        expected_device = 'cuda:0' if method in unified.DNN else 'cpu'
        if row['compute_device'] != expected_device:
            raise ValueError(f'unexpected compute device: {where} {row["compute_device"]}')
        excess = unified.strict_excess(row)
        if (any(excess.values()) or any(row['physical_raw_excess'].values())
                or any(row['physical_violations'].values())):
            raise ValueError(f'physical limit exceeded without tolerance: {where} {excess}')
        if any(row.get('solver_rounding_corrections', {}).values()):
            raise ValueError(f'rounding correction used: {where}')
        count = row['candidate_count']
        budget = (unified.BUDGETS[unified.TOPK[method]] if method in unified.TOPK
                  else 16 if method == 'C_trueDPP_b16' else None)
        if count < 1 or (budget is not None and count > budget):
            raise ValueError(f'candidate budget exceeded: {where}')
        if method in unified.TOPK:
            search = row['search_record']
            if (row['fallback_selected'] or search['fallback_used'] or search['reserved_fallback']
                    or row['candidate_audit']['evaluated']):
                raise ValueError(f'Top-k evaluated a fallback: {where}')
            if budget == 1 and (count != 1 or search['rounds'] or search['direct_used'] != 1):
                raise ValueError(f'direct Top-k did not use exactly one candidate: {where}')
        updates = row['online_updates']
        if (not 0 <= updates <= 3 or bool(updates) != row['online_update_frame']
                or (updates and (method not in unified.NATIVE_DNN or arm == 'rf'
                                 or frame < 255 or frame % 5))):
            raise ValueError(f'wrong online update schedule: {where}')
        if method in unified.TRUE_DPP:
            error = row['true_dpp_abs_error']
            if error is None or not np.isfinite(error) or error < 0:
                raise ValueError(f'true_dpp posterior does not match: {where} {error}')
            if audit == 'legacy' and error > DPP_ABS_TOLERANCE:
                raise ValueError(f'true_dpp posterior does not match: {where} {error}')
            max_error = max(max_error, error)
        if not all(np.isfinite(row[field]) and row[field] >= 0 for field in
                   ('decision_ms', 'cost_mean_seconds', 'backlog_total_mbit', 'frame_elapsed_ms')):
            raise ValueError(f'nonfinite latency, penalty or queue: {where}')
    if method in unified.TOPK and method in unified.DNN:
        initial = rows[0].get('initial_parameter_sha256')
        if not initial or initial != rows[-1].get('final_parameter_sha256'):
            raise ValueError(f'frozen actor changed: {job}')
    return max_error


def _witness_number(witness, key, where):
    if key not in witness:
        raise ValueError(f'incomplete true_dpp operation witness: {where} missing {key}')
    try:
        value = float(witness[key])
    except (TypeError, ValueError):
        raise ValueError(f'invalid true_dpp operation witness: {where} {key}') from None
    if not np.isfinite(value):
        raise ValueError(f'nonfinite true_dpp operation witness: {where} {key}')
    return value


def validate_true_dpp_witness(row, analytic, posterior, where, *,
                              expected_replayed_drift=None,
                              expected_replayed_penalty=None):
    """Recompute the revised mixed audit from a committed row witness."""
    witness = row.get('true_dpp_operation_roundoff')
    if not isinstance(witness, dict):
        raise ValueError(f'missing true_dpp operation witness: {where}')
    required = ('units', 'epsilon', 'absolute_error', 'scale', 'mixed_tolerance',
                'analytic_drift', 'analytic_penalty', 'replayed_drift',
                'replayed_penalty', 'predicted_state_effect', 'magnitudes',
                'bound', 'state_consistent', 'state_drift', 'state_limits')
    missing = [name for name in required if name not in witness]
    if missing:
        raise ValueError(f'incomplete true_dpp operation witness: {where} {missing}')
    if witness['units'] != DPP_ROUNDOFF_UNITS:
        raise ValueError(f'true_dpp operation witness units changed: {where}')
    epsilon = _witness_number(witness, 'epsilon', where)
    if epsilon != np.finfo(float).eps:
        raise ValueError(f'true_dpp operation witness epsilon changed: {where}')
    absolute_error = abs(analytic - posterior)
    recorded_error = _witness_number(witness, 'absolute_error', where)
    if recorded_error != absolute_error:
        raise ValueError(f'true_dpp operation witness error differs: {where}')
    analytic_drift = _witness_number(witness, 'analytic_drift', where)
    analytic_penalty = _witness_number(witness, 'analytic_penalty', where)
    replayed_drift = _witness_number(witness, 'replayed_drift', where)
    replayed_penalty = _witness_number(witness, 'replayed_penalty', where)
    state_effect = _witness_number(witness, 'predicted_state_effect', where)
    if state_effect < 0:
        raise ValueError(f'negative true_dpp predicted state effect: {where}')
    if expected_replayed_drift is not None and replayed_drift != expected_replayed_drift:
        raise ValueError(f'true_dpp replayed drift does not match committed queues: {where}')
    if expected_replayed_penalty is not None and replayed_penalty != expected_replayed_penalty:
        raise ValueError(f'true_dpp replayed penalty does not match committed cost: {where}')
    if replayed_drift + replayed_penalty != posterior:
        raise ValueError(f'true_dpp replayed operands do not match posterior: {where}')
    envelope, magnitudes = roundoff_envelope(
        state_effect, analytic_drift, analytic_penalty,
        replayed_drift, replayed_penalty, units=DPP_ROUNDOFF_UNITS, epsilon=epsilon)
    if _witness_number(witness, 'magnitudes', where) != magnitudes:
        raise ValueError(f'true_dpp operation witness magnitudes changed: {where}')
    if _witness_number(witness, 'bound', where) != envelope:
        raise ValueError(f'true_dpp operation witness envelope changed: {where}')
    scale, mixed_tolerance = mixed_tolerance_bounds(
        analytic_drift, analytic_penalty, replayed_drift, replayed_penalty)
    if _witness_number(witness, 'scale', where) != scale:
        raise ValueError(f'true_dpp operation witness scale changed: {where}')
    if _witness_number(witness, 'mixed_tolerance', where) != mixed_tolerance:
        raise ValueError(f'true_dpp mixed tolerance differs: {where}')

    drift = witness['state_drift']
    limits = witness['state_limits']
    if (not isinstance(drift, list) or not isinstance(limits, list)
            or len(drift) != 3 or len(limits) != 3):
        raise ValueError(f'invalid true_dpp state witness: {where}')
    try:
        drift = [float(value) for value in drift]
        limits = [float(value) for value in limits]
    except (TypeError, ValueError):
        raise ValueError(f'invalid true_dpp state witness: {where}') from None
    if (not all(np.isfinite(drift)) or not all(np.isfinite(limits))
            or any(value < 0 for value in drift) or any(value <= 0 for value in limits)):
        raise ValueError(f'nonfinite true_dpp state witness: {where}')
    state_consistent = all(value <= limit for value, limit in zip(drift, limits))
    if bool(witness['state_consistent']) != state_consistent:
        raise ValueError(f'true_dpp state flag differs from witness: {where}')
    if row.get('true_dpp_state_consistent') is not state_consistent:
        raise ValueError(f'true_dpp state flag differs: {where}')

    if _witness_number(row, 'true_dpp_roundoff_bound', where) != envelope:
        raise ValueError(f'true_dpp envelope differs: {where}')
    inherited = state_effect + 16 * epsilon * max(1.0, abs(analytic), abs(posterior))
    if _witness_number(row, 'true_dpp_inherited_roundoff_bound', where) != inherited:
        raise ValueError(f'true_dpp inherited envelope differs: {where}')
    if _witness_number(row, 'true_dpp_mixed_tolerance', where) != mixed_tolerance:
        raise ValueError(f'true_dpp mixed tolerance differs: {where}')
    within_roundoff = bool(state_consistent and absolute_error <= envelope)
    if row.get('true_dpp_within_roundoff') is not within_roundoff:
        raise ValueError(f'true_dpp roundoff flag differs: {where}')
    if bool(row.get('true_dpp_mixed_tolerance_met')) != (absolute_error <= mixed_tolerance):
        raise ValueError(f'true_dpp mixed flag differs: {where}')
    if bool(row.get('true_dpp_absolute_tolerance_met')) != (
            absolute_error <= DPP_ABS_TOLERANCE):
        raise ValueError(f'true_dpp absolute diagnostic changed: {where}')
    accepted = bool(state_consistent and within_roundoff
                    and absolute_error <= mixed_tolerance)
    if row.get('true_dpp_accepted') is not accepted:
        raise ValueError(f'true_dpp aggregate flag differs: {where}')
    if not state_consistent:
        raise ValueError(f'true_dpp predicted state inconsistent: {where}')
    if absolute_error > envelope:
        raise ValueError(f'true_dpp error exceeds operation envelope: {where}')
    if absolute_error > mixed_tolerance:
        raise ValueError(f'true_dpp error exceeds mixed tolerance: {where}')
    return absolute_error


def validate_frames(job, cfg, rows, hashes, parameter_hash, *, audit='mixed'):
    _, _, seed, method = job
    error_max = _validate_rows(('legacy', seed, method), rows, hashes, None, audit)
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
            replayed_drift = lyapunov_drift_from_states(
                *before, *after, queue_weight=weights['queue'], energy_weight=weights['energy'])
            replayed_penalty = weights['paoi'] * (row['cost_mean_seconds'] * (cfg.I * cfg.J))
            posterior = replayed_drift + replayed_penalty
            analytic = row['true_dpp_analytic']
            error = abs(analytic - posterior)
            if error != row['true_dpp_abs_error']:
                raise ValueError(f'true_dpp posterior does not match the committed error: {where}')
            if (row['active_score'] != analytic or posterior != row['true_dpp_posterior']
                    or row['true_dpp_signed_error'] != analytic - posterior):
                raise ValueError(f'true_dpp score does not match the committed queues: {where}')
            if audit == 'legacy':
                if error > DPP_ABS_TOLERANCE:
                    raise ValueError(f'true_dpp posterior does not match: {where} {error}')
            else:
                validate_true_dpp_witness(
                    row, analytic, posterior, where,
                    expected_replayed_drift=replayed_drift,
                    expected_replayed_penalty=replayed_penalty)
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
    if method in FROZEN and (not parameter_hash or rows[0].get('initial_parameter_sha256') != parameter_hash):
        raise ValueError(f'frozen actor does not match the accepted seed tensors: {job}')
    return error_max


def chunk_identity(job, identity_sha, transition):
    """Return the only identity accepted for this key and its preserved seal."""
    if not transition:
        return identity_sha, None
    prior = transition.get('prior_chunk_receipts', {}).get(job_id(job))
    if prior is None:
        return identity_sha, None
    return transition['prior_identity_sha256'], prior


def load_chunk(path, identity_sha, job, cfg, hashes, parameter_hash, transition=None, *, audit=None):
    path = Path(path)
    if path.resolve() != path:
        raise ValueError(f'symlinked chunk path: {job}')
    chunk = unified.read_sealed(path)
    expected_identity, prior_receipt = chunk_identity(job, identity_sha, transition)
    if (chunk['schema'] != SCHEMA or chunk['identity_sha256'] != expected_identity
            or chunk['key'] != list(job) or chunk['exogenous_reference_sha256'] != checksum(hashes)
            or not np.isfinite(chunk['elapsed_seconds']) or chunk['elapsed_seconds'] < 0
            or type(chunk['workers_configured']) is not int or chunk['workers_configured'] < 1
            or not chunk['batch_id']):
        raise ValueError(f'chunk identity, reference or timing metadata mismatch: {job}')
    if prior_receipt is not None:
        if prior_receipt.get('sha256') != digest(path):
            raise ValueError(f'preserved chunk seal mismatch: {job}')
        if prior_receipt.get('frames') != len(chunk['records']):
            raise ValueError(f'preserved chunk frame count mismatch: {job}')
    if audit is not None and audit not in ('legacy', 'mixed'):
        raise ValueError(f'unsupported chunk audit mode: {audit}')
    audit_mode = ('legacy' if expected_identity != identity_sha else 'mixed') if audit is None else audit
    error = validate_frames(job, cfg, chunk['records'], hashes, parameter_hash, audit=audit_mode)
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
        cfg = copy.deepcopy(point_config(exp, value))
        cfg.dnn_device = 'cuda:0'
        # Explicit opt-in on this copied per-case trajectory config only.  The
        # bulk design configurations remain the historical serialized values.
        setattr(cfg, TRAJECTORY_AUDIT_FIELD, TRAJECTORY_AUDIT_MIXED)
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
    validate_transition(manifest, design, output)
    gpu = identity['hardware']
    if (gpu['name'] != 'NVIDIA GeForce RTX 4090' or not gpu['cuda_available']
            or gpu['visible_devices'] != GPU_UUID or gpu['expected_uuid'] != GPU_UUID
            or gpu['uuid'].removeprefix('GPU-').lower() != GPU_UUID[4:]):
        raise ValueError('manifest hardware does not match the formal RTX 4090')
    return manifest


def job_id(job):
    exp, value, seed, method = job
    return f'{point_id(exp, value)}/seed{seed}/{method}'


def _require_sha256(value, name):
    if not isinstance(value, str) or not re.fullmatch(r'[0-9a-f]{64}', value):
        raise ValueError(f'{name} must be a lowercase SHA-256 hex digest')


def _diff_paths(left, right, path=()):
    """Yield the exact structural paths at which two JSON values differ."""
    if type(left) is not type(right):
        yield path
        return
    if isinstance(left, dict):
        for key in sorted(set(left) - set(right)):
            yield path + (key,)
        for key in sorted(set(right) - set(left)):
            yield path + (key,)
        for key in sorted(set(left) & set(right)):
            yield from _diff_paths(left[key], right[key], path + (key,))
    elif isinstance(left, (list, tuple)):
        if len(left) != len(right):
            yield path + ('<length>',)
            return
        for index, (first, second) in enumerate(zip(left, right)):
            yield from _diff_paths(first, second, path + (index,))
    elif left != right:
        yield path


def _fsync_directory(path):
    try:
        descriptor = os.open(path, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    except OSError:
        pass


def audit_backup_path(output, prior_manifest_sha256):
    return (Path(output) / 'provenance' / 'audit-adoption'
            / f'manifest-prior-{prior_manifest_sha256}.json')


def _write_immutable(path, payload):
    """Create a content-addressed backup atomically and never overwrite it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.resolve() != path:
        raise ValueError(f'immutable audit backup path is symlinked: {path}')
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError(f'immutable audit backup differs from the prior manifest: {path}')
        return
    temporary = path.with_name(f'.{path.name}.tmp.{os.getpid()}')
    if temporary.exists():
        temporary.unlink()
    with temporary.open('xb') as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.link(temporary, path)
    except FileExistsError:
        if path.read_bytes() != payload:
            raise ValueError(f'immutable audit backup differs from the prior manifest: {path}')
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
    path.chmod(0o444)
    _fsync_directory(path.parent)


def preserved_inventory(receipts):
    if len(jobs()) != EXPECTED_MATRIX_CHUNKS:
        raise ValueError('formal matrix no longer has the authorized 1120 chunks')
    keys = [job_id(job) for job in preserved_jobs()]
    if len(keys) != EXPECTED_PRESERVED_CHUNKS:
        raise ValueError(f'preserved inventory has {len(keys)} keys, expected {EXPECTED_PRESERVED_CHUNKS}')
    if set(receipts) != set(keys):
        missing = sorted(set(keys) - set(receipts))[:3]
        extra = sorted(set(receipts) - set(keys))[:3]
        raise ValueError(f'preserved inventory differs: missing={missing}, extra={extra}')
    frames = 0
    for key in keys:
        receipt = receipts[key]
        if type(receipt.get('frames')) is not int or receipt['frames'] != FRAMES:
            raise ValueError(f'preserved chunk has unexpected frame count: {key}')
        frames += receipt['frames']
    if frames != EXPECTED_PRESERVED_FRAMES:
        raise ValueError(f'preserved inventory has {frames} frames, expected {EXPECTED_PRESERVED_FRAMES}')
    return {'chunks': len(keys), 'frames': frames, 'keys': keys,
            'keys_sha256': checksum(keys)}


def _input_fingerprint(records):
    return [checksum([row['workload_bits'], row['channels'], row['exogenous_hash']])
            for row in records]


def _preserved_parameter_hashes(manifest, selected_cases):
    identity = manifest.get('identity')
    if not isinstance(identity, dict):
        raise ValueError('preserved manifest identity is missing')
    by_seed = identity.get('parameter_sha256_by_seed')
    if not isinstance(by_seed, dict):
        raise ValueError('preserved identity is missing parameter_sha256_by_seed')
    expected = {}
    for _, _, seed in selected_cases:
        seed_key = str(seed)
        if seed_key not in by_seed:
            raise ValueError(f'preserved identity is missing frozen actor hash for seed {seed}')
        value = by_seed[seed_key]
        _require_sha256(value, f'preserved identity parameter_sha256_by_seed[{seed_key}]')
        expected[seed_key] = value
    return expected


def revalidate_preserved(output, manifest, prior_identity_sha256, *, cases=None):
    """Regenerate the sealed legacy frames from unchanged inputs before adoption.

    Every case reuses one independently generated workload/tape/reference.  All
    seven original chunks are reopened, seal-checked, validated frame by frame
    (passing the verified prior-identity actor hash for FROZEN methods),
    checked against their prior GPU gate receipt, runtime and concurrency, and
    compared on their raw per-frame input fingerprints so a cross-method
    mismatch cannot hide behind an identical exogenous summary hash.
    """
    output = Path(output)
    receipts = manifest.get('chunks')
    if not isinstance(receipts, dict):
        raise ValueError('live manifest has no committed chunk receipts')
    batches = manifest.get('batches')
    if not isinstance(batches, dict):
        raise ValueError('live manifest has no batch receipts')
    inventory = preserved_inventory(receipts)
    all_jobs = preserved_jobs()
    all_cases = preserved_cases()
    selected_cases = all_cases if cases is None else tuple(tuple(case) for case in cases)
    if (not selected_cases or len(set(selected_cases)) != len(selected_cases)
            or not set(selected_cases) <= set(all_cases)):
        raise ValueError('preserved revalidation cases are outside the 700-chunk inventory')
    identity = manifest.get('identity')
    if not isinstance(identity, dict):
        raise ValueError('preserved manifest identity is missing')
    design = identity.get('design')
    if not isinstance(design, dict) or design.get('frames_per_chunk') != FRAMES:
        raise ValueError('preserved revalidation requires the 512-frame formal matrix')
    expected_parameter_hashes = _preserved_parameter_hashes(manifest, selected_cases)
    if 'identity_sha256' in manifest and (
            manifest['identity_sha256'] != prior_identity_sha256
            or checksum(identity) != prior_identity_sha256):
        raise ValueError('preserved manifest identity does not match prior identity SHA-256')
    gate_cache = {}
    chunks_checked = 0
    frames_checked = 0
    for exp, value, seed in selected_cases:
        cfg = point_config(exp, value)
        workloads = legacy_workloads(cfg, FRAMES, seed)
        tape = build_exogenous_tape(cfg, FRAMES, seed)
        hashes = reference(cfg, FRAMES, seed)
        for frame, (load, entry, expected) in enumerate(
                zip(workloads, tape, hashes, strict=True)):
            if exogenous_hash(load, *(entry[name] for name in
                                     ('R_bs', 'R_sat', 'T_prop'))) != expected:
                raise ValueError(
                    f'independent legacy inputs differ at {(exp, value, seed)} frame {frame}')
        case_jobs = [job for job in all_jobs if job[:3] == (exp, value, seed)]
        if len(case_jobs) != len(METHODS):
            raise ValueError(f'preserved case is missing a method: {(exp, value, seed)}')
        seed_parameter_hash = expected_parameter_hashes[str(seed)]
        fingerprints = None
        for job in case_jobs:
            key = job_id(job)
            receipt = receipts[key]
            path = path_for(output, job)
            if path.resolve() != path or not path.is_file():
                raise ValueError(f'preserved chunk path is missing or symlinked: {key}')
            _require_sha256(receipt.get('sha256'), f'preserved chunk seal {key}')
            if digest(path) != receipt['sha256']:
                raise ValueError(f'preserved chunk seal mismatch: {key}')
            if receipt.get('batch_id') not in batches:
                raise ValueError(f'preserved chunk batch receipt is missing: {key}')
            parameter_hash = seed_parameter_hash if job[3] in FROZEN else None
            chunk, error = load_chunk(
                path, prior_identity_sha256, job, cfg, hashes, parameter_hash, audit='legacy')
            batch_id = chunk['batch_id']
            if batch_id != receipt['batch_id']:
                raise ValueError(f'preserved chunk batch receipt mismatch: {key}')
            if batch_id not in gate_cache:
                gate_cache[batch_id] = checked_gate(output, manifest, batch_id)
            if chunk['workers_configured'] != gate_cache[batch_id]['workers']:
                raise ValueError(f'chunk concurrency differs from its gate batch: {job}')
            if chunk_receipt(path, chunk, error) != receipt:
                raise ValueError(f'preserved chunk differs from its committed receipt: {key}')
            current = _input_fingerprint(chunk['records'])
            if fingerprints is None:
                fingerprints = current
            elif current != fingerprints:
                raise ValueError(f'preserved cross-method raw inputs differ: {key}')
            chunks_checked += 1
            frames_checked += receipt['frames']
    if selected_cases == all_cases:
        for batch_id in batches:
            if batch_id not in gate_cache:
                gate_cache[batch_id] = checked_gate(output, manifest, batch_id)
        if chunks_checked != EXPECTED_PRESERVED_CHUNKS:
            raise ValueError('preserved revalidation did not cover all 700 chunks')
        if frames_checked != EXPECTED_PRESERVED_FRAMES:
            raise ValueError('preserved revalidation did not cover all 358400 frames')
    return {'cases': len(selected_cases), 'chunks': chunks_checked,
            'frames': frames_checked, 'sha256_mismatches': 0,
            'cross_method_input_mismatches': 0,
            'keys_sha256': inventory['keys_sha256']}


def _audit_identity_diff(prior_identity, candidate_identity):
    changed = set(_diff_paths(prior_identity, candidate_identity))
    allowed = ({('design', 'source_sha256', path) for path in AUDIT_SOURCE_PATHS}
               | {('design', 'policy', field) for field in AUDIT_POLICY_FIELDS})
    unexpected = changed - allowed
    if unexpected:
        raise ValueError(
            f'audit revision changed unexpected identity paths: {sorted(map(str, unexpected))}')
    changed_sources = {path[-1] for path in changed
                       if path[:2] == ('design', 'source_sha256')}
    changed_policy = {path[-1] for path in changed
                      if path[:2] == ('design', 'policy')}
    return changed_sources, changed_policy


def validate_audit_identity(prior_identity, candidate_identity, reviewed_sources):
    """Compare the complete actual runtime identity before any live mutation."""
    if not isinstance(reviewed_sources, dict) or not reviewed_sources:
        raise ValueError('reviewed per-file audit source SHA list is required')
    if any(path not in AUDIT_SOURCE_PATHS for path in reviewed_sources):
        raise ValueError('reviewed source list contains a path outside the audit whitelist')
    for path, sha in reviewed_sources.items():
        _require_sha256(sha, f'reviewed source {path}')
        if digest(PROJECT / path) != sha:
            raise ValueError(f'current audit source does not match the reviewed SHA: {path}')
        if candidate_identity.get('design', {}).get('source_sha256', {}).get(path) != sha:
            raise ValueError(f'candidate identity does not bind the reviewed source: {path}')
    changed_sources, _ = _audit_identity_diff(prior_identity, candidate_identity)
    if changed_sources != set(reviewed_sources):
        raise ValueError(
            'reviewed source list does not exactly cover the changed audit sources: '
            f'{sorted(set(reviewed_sources) ^ changed_sources)}')
    return {'changed_source_paths': sorted(changed_sources)}


def validate_transition(manifest, design, output=None):
    """Validate old/new mixed provenance on every read, resume and summary."""
    transition = manifest.get('audit_transition')
    if transition is None:
        if manifest.get('identity', {}).get('design') != design:
            raise ValueError('manifest identity, protocol, sources or checkpoint receipts changed')
        return None
    if not isinstance(transition, dict) or transition.get('schema') != AUDIT_TRANSITION_SCHEMA:
        raise ValueError('audit transition schema is invalid')
    for name in ('prior_identity_sha256', 'prior_manifest_sha256', 'new_identity_sha256'):
        _require_sha256(transition.get(name), f'audit transition {name}')
    if transition['prior_identity_sha256'] != AUTHORIZED_PRIOR_IDENTITY_SHA256:
        raise ValueError('audit transition does not name the authorized prior identity')
    if transition['prior_manifest_sha256'] != AUTHORIZED_PRIOR_MANIFEST_SHA256:
        raise ValueError('audit transition does not name the authorized prior manifest')
    prior_identity = transition.get('prior_identity')
    if not isinstance(prior_identity, dict) or checksum(prior_identity) != transition['prior_identity_sha256']:
        raise ValueError('audit transition prior identity does not match its SHA-256')
    identity = manifest.get('identity')
    if not isinstance(identity, dict) or manifest.get('identity_sha256') != checksum(identity):
        raise ValueError('manifest identity does not match its SHA-256')
    if transition['new_identity_sha256'] != manifest['identity_sha256']:
        raise ValueError('audit transition new identity does not match the manifest')
    if identity.get('design') != design:
        raise ValueError('manifest identity, protocol, sources or checkpoint receipts changed')
    validate_audit_identity(prior_identity, identity, transition.get('reviewed_source_sha256'))

    receipts = transition.get('prior_chunk_receipts')
    inventory = transition.get('preserved_inventory')
    revalidation = transition.get('revalidation')
    preflight = transition.get('preflight')
    if not isinstance(receipts, dict) or not isinstance(inventory, dict):
        raise ValueError('audit transition preserved inventory is missing')
    if not isinstance(revalidation, dict) or not isinstance(preflight, dict):
        raise ValueError('audit transition preflight receipt is missing')
    expected_keys = [job_id(job) for job in preserved_jobs()]
    if (inventory.get('keys') != expected_keys
            or inventory.get('chunks') != EXPECTED_PRESERVED_CHUNKS
            or inventory.get('frames') != EXPECTED_PRESERVED_FRAMES
            or inventory.get('keys_sha256') != checksum(expected_keys)
            or set(receipts) != set(expected_keys)):
        raise ValueError('audit transition preserved inventory differs from the authorized 700 chunks')
    try:
        preserved_frames = sum(receipt.get('frames', 0) for receipt in receipts.values())
    except TypeError:
        raise ValueError('audit transition preserved frame counts are invalid') from None
    if preserved_frames != EXPECTED_PRESERVED_FRAMES:
        raise ValueError('audit transition preserved frame total differs')
    if (revalidation.get('cases') != len(preserved_cases())
            or revalidation.get('chunks') != EXPECTED_PRESERVED_CHUNKS
            or revalidation.get('frames') != EXPECTED_PRESERVED_FRAMES
            or revalidation.get('sha256_mismatches') != 0
            or revalidation.get('cross_method_input_mismatches') != 0
            or revalidation.get('keys_sha256') != inventory['keys_sha256']):
        raise ValueError('audit transition preserved revalidation receipt is inconsistent')
    if (preflight.get('prior_identity_sha256') != transition['prior_identity_sha256']
            or preflight.get('prior_manifest_sha256') != transition['prior_manifest_sha256']
            or preflight.get('reviewed_source_sha256') != transition['reviewed_source_sha256']
            or preflight.get('changed_source_paths') != sorted(transition['reviewed_source_sha256'])
            or preflight.get('preserved_chunks') != EXPECTED_PRESERVED_CHUNKS
            or preflight.get('preserved_frames') != EXPECTED_PRESERVED_FRAMES
            or preflight.get('current_chunks') != EXPECTED_CURRENT_CHUNKS
            or preflight.get('revalidated_cases') != len(preserved_cases())
            or preflight.get('revalidated_chunks') != EXPECTED_PRESERVED_CHUNKS
            or preflight.get('revalidated_frames') != EXPECTED_PRESERVED_FRAMES
            or preflight.get('sha256_mismatches') != 0
            or preflight.get('cross_method_input_mismatches') != 0
            or preflight.get('backup_path') != transition.get('backup', {}).get('path')
            or preflight.get('backup_sha256') != transition.get('backup', {}).get('sha256')
            or preflight.get('backup_bytes') != transition.get('backup', {}).get('bytes')):
        raise ValueError('audit transition preflight receipt is inconsistent')
    for key in expected_keys:
        if manifest.get('chunks', {}).get(key) != receipts[key]:
            raise ValueError(f'preserved chunk receipt changed after adoption: {key}')

    backup = transition.get('backup')
    if not isinstance(backup, dict) or backup.get('sha256') != transition['prior_manifest_sha256']:
        raise ValueError('audit transition backup receipt is invalid')
    if output is not None:
        path = Path(output) / backup.get('path', '')
        expected = audit_backup_path(output, transition['prior_manifest_sha256'])
        if path != expected or path.resolve() != path or not path.is_file():
            raise ValueError('immutable audit backup path is missing or invalid')
        if path.stat().st_size != backup.get('bytes') or digest(path) != transition['prior_manifest_sha256']:
            raise ValueError('immutable audit backup content does not match the prior manifest')
        backup_manifest = read_json(path)
        if (backup_manifest.get('identity_sha256') != transition['prior_identity_sha256']
                or backup_manifest.get('identity') != prior_identity
                or backup_manifest.get('chunks') != receipts):
            raise ValueError('immutable audit backup does not bind the old receipts and identity')
        for batch_id, batch in backup_manifest.get('batches', {}).items():
            if manifest.get('batches', {}).get(batch_id) != batch:
                raise ValueError(f'prior host batch evidence changed after adoption: {batch_id}')
    return transition


def adopt_audit_revision(output, design, candidate_identity, *, prior_identity_sha256,
                         prior_manifest_sha256, reviewed_sources, activation=None):
    """The one explicit authorization path for the audit-only manifest transition."""
    output = Path(output)
    if design.get('mode') != 'formal':
        raise ValueError('audit adoption is restricted to the formal matrix')
    _require_sha256(prior_identity_sha256, 'prior_identity_sha256')
    _require_sha256(prior_manifest_sha256, 'prior_manifest_sha256')
    if prior_identity_sha256 != AUTHORIZED_PRIOR_IDENTITY_SHA256:
        raise ValueError('the requested prior identity is not the authorized batch-2 identity')
    if prior_manifest_sha256 != AUTHORIZED_PRIOR_MANIFEST_SHA256:
        raise ValueError('the requested prior manifest is not the authorized live manifest')
    if not isinstance(candidate_identity, dict) or candidate_identity.get('design') != design:
        raise ValueError('candidate runtime identity does not bind the reviewed design')
    manifest_path = output / 'manifest.json'
    if manifest_path.resolve() != manifest_path or not manifest_path.is_file():
        raise ValueError('audit adoption requires an existing live manifest')
    manifest = read_json(manifest_path)
    if 'audit_transition' in manifest:
        transition = validate_transition(manifest, design, output)
        observed = (transition['prior_identity_sha256'], transition['prior_manifest_sha256'])
        if observed != (prior_identity_sha256, prior_manifest_sha256):
            raise ValueError('the already-adopted transition differs from the requested activation')
        if transition.get('reviewed_source_sha256') != reviewed_sources:
            raise ValueError('the already-adopted transition differs from the reviewed sources')
        if manifest.get('identity') != candidate_identity:
            raise ValueError('the actual runtime identity differs from the adopted identity')
        return manifest

    live_bytes = manifest_path.read_bytes()
    if digest(manifest_path) != prior_manifest_sha256:
        raise ValueError('the live manifest does not match the requested prior manifest SHA-256')
    if manifest.get('identity_sha256') != prior_identity_sha256:
        raise ValueError('the live manifest identity does not match the requested prior identity')
    prior_identity = manifest.get('identity')
    if not isinstance(prior_identity, dict) or checksum(prior_identity) != prior_identity_sha256:
        raise ValueError('the live manifest prior identity is not self-consistent')
    # This is the complete actual runtime identity, including GPU UUID, software,
    # math threads, checkpoint tensor hashes, input provenance and configurations.
    validate_audit_identity(prior_identity, candidate_identity, reviewed_sources)
    new_identity = copy.deepcopy(candidate_identity)
    changed_sources, _ = _audit_identity_diff(prior_identity, new_identity)

    revalidation = revalidate_preserved(output, manifest, prior_identity_sha256)
    inventory = preserved_inventory(manifest['chunks'])
    backup = audit_backup_path(output, prior_manifest_sha256)
    _write_immutable(backup, live_bytes)
    if digest(backup) != prior_manifest_sha256:
        raise ValueError('immutable audit backup was not written faithfully')

    activation = dict(activation or {})
    activated_at = datetime.now(timezone.utc).isoformat()
    activation.setdefault('stage', 'evaluate')
    activation.setdefault('argv', list(sys.argv))
    activation.setdefault('cwd', str(Path.cwd()))
    activation['activated_at_utc'] = activated_at
    backup_record = {'path': str(backup.relative_to(output)),
                     'sha256': prior_manifest_sha256, 'bytes': len(live_bytes)}
    reviewed_sha = copy.deepcopy(reviewed_sources)
    preflight = {
        'prior_identity_sha256': prior_identity_sha256,
        'prior_manifest_sha256': prior_manifest_sha256,
        'reviewed_source_sha256': reviewed_sha,
        'changed_source_paths': sorted(changed_sources),
        'preserved_chunks': inventory['chunks'],
        'preserved_frames': inventory['frames'],
        'current_chunks': len(jobs()) - inventory['chunks'],
        'revalidated_cases': revalidation['cases'],
        'revalidated_chunks': revalidation['chunks'],
        'revalidated_frames': revalidation['frames'],
        'sha256_mismatches': revalidation['sha256_mismatches'],
        'cross_method_input_mismatches': revalidation['cross_method_input_mismatches'],
        'backup_path': backup_record['path'],
        'backup_sha256': backup_record['sha256'],
        'backup_bytes': backup_record['bytes'],
    }
    transition = {
        'schema': AUDIT_TRANSITION_SCHEMA,
        'prior_identity': copy.deepcopy(prior_identity),
        'prior_identity_sha256': prior_identity_sha256,
        'prior_manifest_sha256': prior_manifest_sha256,
        'prior_chunk_receipts': copy.deepcopy(manifest['chunks']),
        'preserved_inventory': copy.deepcopy(inventory),
        'reviewed_source_sha256': reviewed_sha,
        'new_identity_sha256': checksum(new_identity),
        'backup': backup_record,
        'revalidation': copy.deepcopy(revalidation),
        'preflight': preflight,
        'activation': activation,
        'created_at_utc': activated_at,
    }
    manifest['identity'] = new_identity
    manifest['identity_sha256'] = checksum(new_identity)
    manifest['audit_transition'] = transition
    atomic_json(manifest_path, manifest)
    return manifest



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
    if not isinstance(batch_id, str) or UUID(hex=batch_id).hex != batch_id:
        raise ValueError(f'invalid chunk batch ID: {batch_id}')
    batch = manifest['batches'][batch_id]
    if not isinstance(batch, dict) or type(batch.get('workers')) is not int or batch['workers'] < 1:
        raise ValueError(f'invalid batch concurrency for batch {batch_id}')
    gate = batch.get('gate')
    path = output / 'batches' / f'{batch_id}.gate.log'
    if (not isinstance(gate, dict) or gate.get('status') != 'PASS'
            or gate.get('path') != str(path.relative_to(output))
            or path.resolve() != path or not path.is_file()
            or digest(path) != gate.get('sha256')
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
    chunk, error = load_chunk(path, manifest['identity_sha256'], job, cfg, hashes,
                              parameter_hash, manifest.get('audit_transition'))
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


def runtime_identity(design, hardware):
    """Build the complete actual execution identity before touching the manifest."""
    software = software_identity()
    software.pop('protocol')
    software['matplotlib'] = matplotlib.__version__
    # torch.__version__ is torch.torch_version.TorchVersion (a str subclass) on
    # the pinned host.  Keep the measured value, but normalize the identity
    # boundary to a built-in str so the strict structural comparison does not
    # report a type-only difference against the frozen JSON identity.
    software['torch'] = str(software['torch'])
    return {'design': design, 'hardware': hardware, 'software': software,
            'parameter_sha256_by_seed': parameter_hashes(design),
            'cpu_math_threads': {name: os.environ.get(name) for name in
                                 ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                                  'MKL_NUM_THREADS', 'CUBLAS_WORKSPACE_CONFIG')}}


def evaluate(output, design, selected, workers, limit, adopt=None):
    started = time.perf_counter()
    started_at = datetime.now(timezone.utc).isoformat()
    batch_id = uuid4().hex
    with timed('host GPU gate'):
        hardware, gate = launch_gate(output, batch_id)

    seeds, frames = design['seeds'], design['frames_per_chunk']
    matrix = jobs(points() if design['mode'] == 'formal' else selected, seeds)
    manifest_path = output / 'manifest.json'
    with timed('execution identity'):
        identity = runtime_identity(design, hardware)
    # Adoption happens only after the complete actual runtime identity has been
    # compared with the immutable historical identity.  No manifest, backup or
    # receipt is written before this match succeeds.
    if adopt is not None:
        with timed('adopt reviewed audit revision'):
            adopt_audit_revision(output, design, identity, **adopt)
    manifest = checked_manifest(output, design)
    # Smoke has a separate manifest and uses one fixed selection per scratch tree.
    if design['mode'] == 'smoke' and manifest is not None and manifest['smoke_points'] != [
            list(point) for point in selected]:
        raise ValueError('reuse the same point set for this smoke output')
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
                           'batches': manifest['batches'], 'chunks': receipts,
                           'audit_transition': manifest.get('audit_transition')}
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
    parser.add_argument('--adopt-audit-revision', action='store_true',
                        help='one-time authorization for the reviewed audit-only source revision')
    parser.add_argument('--prior-identity-sha256',
                        help='the exact frozen manifest identity SHA-256 before adoption')
    parser.add_argument('--prior-manifest-sha256',
                        help='the exact live manifest file SHA-256 before adoption')
    parser.add_argument('--reviewed-source-sha256', action='append', default=[],
                        metavar='PATH=SHA256',
                        help='repeat once per reviewed audit source file')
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
    adoption_values = (args.prior_identity_sha256, args.prior_manifest_sha256)
    reviewed_sources = None
    if args.adopt_audit_revision:
        if args.stage != 'evaluate' or smoke:
            parser.error('--adopt-audit-revision is only valid for a formal evaluate continuation')
        if any(value is None for value in adoption_values) or not args.reviewed_source_sha256:
            parser.error('--adopt-audit-revision requires both prior SHA-256 values '
                         'and at least one --reviewed-source-sha256 PATH=SHA256')
        for name, value in zip(('prior identity', 'prior manifest'), adoption_values):
            if not re.fullmatch(r'[0-9a-f]{64}', value):
                parser.error(f'{name} must be a lowercase SHA-256 hex digest')
        reviewed_sources = {}
        for item in args.reviewed_source_sha256:
            if '=' not in item:
                parser.error('reviewed source must be PATH=SHA256')
            path, sha = item.split('=', 1)
            if path not in AUDIT_SOURCE_PATHS:
                parser.error(f'reviewed source is outside the audit whitelist: {path}')
            if not re.fullmatch(r'[0-9a-f]{64}', sha):
                parser.error(f'reviewed source SHA-256 is invalid: {path}')
            if path in reviewed_sources:
                parser.error(f'duplicate reviewed source: {path}')
            reviewed_sources[path] = sha
    elif any(value is not None for value in adoption_values) or args.reviewed_source_sha256:
        parser.error('the prior/reviewed SHA-256 options require --adopt-audit-revision')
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
        adopt = None
        if args.adopt_audit_revision:
            command = list(sys.argv if argv is None else [sys.argv[0], *argv])
            adopt = {'prior_identity_sha256': args.prior_identity_sha256,
                     'prior_manifest_sha256': args.prior_manifest_sha256,
                     'reviewed_sources': reviewed_sources,
                     'activation': {'stage': args.stage, 'argv': command,
                                    'cwd': str(Path.cwd())}}
        with OutputLock(output):
            if args.stage == 'summarize':
                summarize(output, design, args.workers)
            else:
                evaluate(output, design, selected, args.workers, args.limit_new_chunks, adopt)


if __name__ == '__main__':
    main()
