"""Replay matched archived resource subproblems against the frozen SLSQP source."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import hashlib
import importlib.util
import json
import multiprocessing
from pathlib import Path
import time

import numpy as np

from analysis.run_scale_3x10_equivariant_pooled_topk import OUTPUT_ROOT as POOLED_ROOT
from analysis.run_scale_3x10_true_dpp import physical_cores, read_json
from analysis.run_solver_objective_audit import OutputLock, atomic_json, atomic_jsonl, digest
from analysis.run_true_dpp_ablation import DEFAULT_OUTPUT as HIGH_ROOT, observed_input_hash
from analysis.scale_3x10_trajectory import hash_inputs
from config import SystemConfig
from core.optimizers import coupled
from utils.old_bs import old_bs_service

OUTPUT_ROOT = POOLED_ROOT.with_name('bs_optimizer_speedup')
NODE_KINDS = ('BS', 'LEO')
SCORE_TOL = 1e-9
FREQUENCY_DIFF_HZ = 1e-5


@dataclass
class Frame:
    archive: str
    arm: str
    seed: int
    method: str
    frame: int
    exogenous_hash: str
    cfg: SystemConfig
    bs_load: np.ndarray
    sat_load: np.ndarray
    q_bs: np.ndarray
    q_sat: np.ndarray
    energy_queue: np.ndarray
    bs_transmission: np.ndarray
    sat_available: np.ndarray
    old_time: np.ndarray
    remaining_old: np.ndarray


def allocation_inputs(row, cfg, old_time):
    local, offload = (np.asarray(row['action'][key]) for key in ('l', 'b'))
    bs = (local == 0) & (offload == 1)
    sat = (local == 0) & (offload == 0)
    workload = np.asarray(row['workload_bits'], dtype=float)
    channels = row['channels']
    r_bs, r_sat, t_prop = (np.asarray(channels[key], dtype=float)
                           for key in ('R_bs_bps', 'R_sat_bps', 'T_prop_s'))
    L_bs, L_sat = np.where(bs, workload, 0.0), np.where(sat, workload, 0.0)
    t_bs = np.divide(L_bs, r_bs, out=np.zeros_like(L_bs), where=r_bs > 0)
    t_bs = np.where(bs, t_bs + np.asarray(channels.get('T_bs_prop_s', 0.0)), 0.0)
    t_sat = np.divide(L_sat, r_sat, out=np.zeros_like(L_sat), where=sat & (r_sat > 0))
    available_sat = np.maximum(0.0, cfg.tau - t_sat - t_prop)
    available_bs = np.maximum(0.0, cfg.tau - np.maximum(t_bs, old_time[:, None]))
    return L_bs, L_sat, t_bs, available_bs, available_sat


def reconstruct(root, pooled):
    manifest = read_json(root / 'manifest.json')
    if manifest['status'] != 'complete':
        raise ValueError(f'archived run is incomplete: {root}')
    receipt = (manifest['stages']['evaluate']['artifacts']['frames.jsonl'] if pooled
               else {'path': 'frames.jsonl',
                     'sha256': manifest['checksums']['aggregates']['frames.jsonl']})
    archive = root / receipt['path']
    file_hash = digest(archive)
    if file_hash != receipt['sha256']:
        raise ValueError(f'archived frame digest mismatch: {archive}')
    configs = {arm: SystemConfig() for arm in (('legacy', 'rf') if pooled else ('high',))}
    if pooled:
        binding = manifest['identity']['frozen_rf_binding']
        for name, value in binding['calibration_scales'].items():
            setattr(configs['rf'], name, value)
        protocol = Path(binding['protocol_path'])
        if digest(protocol) != binding['protocol_sha256']:
            raise ValueError('RF protocol changed after archive')
        frozen = read_json(protocol)
        if (frozen['I'], frozen['J'], frozen['frame_seconds'], frozen['old_bs_policy']) != (3, 10, 5.0, 'legacy'):
            raise ValueError('RF resource shape or old-work policy changed')
    else:
        params = manifest['identity']['frozen_parameters']
        cfg = configs['high']
        cfg.I, cfg.J = params['arguments']['i'], params['arguments']['j']
        cfg.old_bs_policy = params['old_bs_policy']
        if (cfg.I, cfg.J, cfg.old_bs_policy, cfg.calibration_id) != (2, 3, 'legacy', params['calibration_id']):
            raise ValueError('unexpected high-load resource configuration')
    history, frames = {}, []
    max_ledger_queue_delta = 0.0
    frame_hash = hash_inputs if pooled else observed_input_hash
    with archive.open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            arm = row['arm'] if pooled else row['load']
            if arm not in configs:
                continue
            if frame_hash(row) != row['exogenous_hash']:
                raise ValueError('frame does not match archived exogenous hash')
            cfg = configs[arm]
            key = arm, row['seed'], row['method']
            frame = row['frame']
            if frame:
                previous, before, old_work, old_time = history[key]
                if previous != frame - 1:
                    raise ValueError(f'noncontiguous frame history: {key}, {frame}')
                if 'before' in row and any(not np.array_equal(row['before'][name], before[name])
                                           for name in before):
                    raise ValueError(f'archived before/after chain mismatch: {key}, {frame}')
            else:
                old_work = np.zeros((cfg.I, cfg.J))
                old_time = np.zeros(cfg.I)
                before = row.get('before', {'Q_bs_bits': old_work, 'Q_sat_bits': old_work,
                                            'E_BS_j': np.zeros(cfg.I)})
            q_bs, q_sat, e = (np.asarray(before[name], dtype=float) for name in
                              ('Q_bs_bits', 'Q_sat_bits', 'E_BS_j'))
            L_bs, L_sat, t_bs, available_bs, available_sat = allocation_inputs(row, cfg, old_time)
            # Legacy BS recover_primal computes old residual from Q, while
            # env.step separately stores the old-work ledger and prior time.
            residual = []
            for queue, energy in zip(q_bs, e, strict=True):
                served = old_bs_service(cfg, queue[None, :], np.array([energy]))[0]
                residual.append(max(0.0, float(queue.sum()) - float(served.sum())))
            frames.append(Frame(root.name, arm, row['seed'], row['method'], frame,
                                row['exogenous_hash'], cfg, L_bs, L_sat, q_bs, q_sat, e,
                                t_bs, available_sat, old_time, np.array(residual)))
            served_old = old_bs_service(cfg, old_work, e)[0]
            served_new = np.minimum(L_bs, np.asarray(row['action']['f_bs']) * available_bs / cfg.phi)
            left = np.maximum(0.0, old_work - served_old) + (L_bs - served_new)
            next_time = np.where(left.sum(axis=1) > 1e-9, (cfg.phi * left.sum(axis=1)) / cfg.f_max_BS, 0.0)
            old_work = left if left.sum() > 1e-9 else np.zeros_like(left)
            max_ledger_queue_delta = max(max_ledger_queue_delta, float(np.max(np.abs(
                old_work - np.asarray(row['after']['Q_bs_bits'])))))
            if not np.allclose(old_work, row['after']['Q_bs_bits'], rtol=1e-9, atol=1e-5):
                raise ValueError(f'old BS ledger reproduction failed: {key}, {frame}')
            history[key] = (frame, row['after'], old_work, next_time)
    return frames, {'archive': str(root), 'frame_sha256': file_hash, 'records_replayed': len(frames),
                    'max_bs_ledger_minus_reported_queue_abs_bits': max_ledger_queue_delta}


def sample_nodes(frames, kind, count):
    """Deterministic round-robin over archive arm, seed and method strata."""
    strata = defaultdict(list)
    for index, fr in enumerate(frames):
        if kind == 'BS':
            t = fr.cfg.tau - np.maximum(fr.bs_transmission, fr.old_time[:, None])
            nodes = np.flatnonzero(np.any((fr.bs_load > 1e-6) & (t > 0), axis=1))
        else:
            nodes = (-1,) if np.any((fr.sat_load > 1e-6) & (fr.sat_available > 0)) else ()
        for node in nodes:
            strata[fr.arm, fr.seed, fr.method].append((index, int(node)))

    def salted_order(loc):
        index, node = loc
        fr = frames[index]
        key = (kind, fr.arm, fr.seed, fr.method, fr.frame, node)
        return hashlib.sha256(repr(key).encode()).digest()

    available = sum(len(group) for group in strata.values())
    if available < count:
        raise ValueError(f'{kind}: only {available} nonempty archived subproblems for {count} requested')
    queues = deque(deque(sorted(strata[key], key=salted_order)) for key in sorted(strata))
    selected = []
    while len(selected) < count:
        group = queues.popleft()
        selected.append(group.popleft())
        if group:
            queues.append(group)
    return selected


def load_frozen(name, reference_dir):
    spec = importlib.util.spec_from_file_location(f'_frozen_speedup_{name}', reference_dir / f'{name}.py')
    if spec is None or spec.loader is None:
        raise ImportError(f'cannot import frozen module {name}')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Instrumented:
    def __init__(self, module):
        self.module = module
        self.minimize = module.minimize

    def recover(self, *args, **kwargs):
        seen = []

        def observed(*inner, **options):
            if options.get('method') != 'SLSQP':
                raise RuntimeError(f'unexpected optimizer method {options.get("method")}')
            result = self.minimize(*inner, **options)
            seen.append((int(result.status), int(result.nit)))
            return result

        # Workers solve a single node at a time, so instrumentation is local
        # to this call and leaves the production matcher unchanged.
        self.module.minimize = observed
        try:
            start = time.perf_counter()
            frequency = self.module.recover_primal(*args, **kwargs)
            elapsed = time.perf_counter() - start
        finally:
            self.module.minimize = self.minimize
        return frequency, seen, elapsed


def init_worker(reference_dir, cores):
    cores = sorted(set(cores))
    identity = multiprocessing.current_process()._identity
    if identity and cores:
        import os
        os.sched_setaffinity(0, {cores[(identity[0] - 1) % len(cores)]})
    global OLD, NEW, OLD_BS, OLD_LEO
    OLD = Instrumented(load_frozen('coupled', reference_dir))
    NEW = Instrumented(coupled)
    OLD_BS = load_frozen('bs_optimizer', reference_dir).LegacyBS_Optimizer
    OLD_LEO = load_frozen('leo_optimizer', reference_dir).LegacyLEO_Optimizer


def physical_violations(frequency, energy, capacity, energy_limit, rtol):
    return (not np.all(np.isfinite(frequency)) or bool(np.any(frequency < 0))
            or float(np.sum(frequency)) > capacity * (1 + rtol)
            or (energy_limit is not None and float(energy.sum()) > energy_limit * (1 + rtol)))


def stationarity_witness(L, Q, available, cfg, options, frequency, left, energy):
    """Measure the feasible capacity-dual interval of the realized physical branch."""
    energy_limit = options['energy_limit']
    if energy_limit is not None and energy.sum() >= energy_limit * (1 - 1e-8):
        return {'energy_binding': True}
    active = (L > 1e-6) & (available > 0)
    use = np.flatnonzero(active)
    l, q, t, f = (value[use] for value in (L, Q, available, frequency))
    F, kappa = options['capacity'], options['kappa']
    p, e = options['paoi_weight'], options['energy_weight']
    complete = left[use] == 0
    incomplete = np.count_nonzero((L > 1e-6) & (left > 0))
    x = f / F
    g = -(options['queue_weight'] * q / cfg.phi
          + p * incomplete * cfg.w / options['future_frequency']) * F * t
    g += 3 * e * kappa * F ** 3 * t * x ** 2
    g[complete] = (-p * cfg.phi * l[complete] / (F * x[complete] ** 2)
                   + 2 * e * kappa * cfg.phi * l[complete] * F ** 2 * x[complete])
    spacing = 128 * np.spacing(l)
    lo = np.where(complete, np.maximum(0, l - 1e-6 + spacing) * cfg.phi / (F * t), 0)
    hi_b = np.maximum(0, l - (1e-6 + spacing) * bool(p)) * cfg.phi / (F * t)
    hi = np.where(complete, 1., np.minimum(1., hi_b))
    # The old boundary check itself uses a 1e-10 normalized-frequency band.
    lower, upper = x <= lo + 1e-10, x >= hi - 1e-10
    dual_low = float(max(0, np.max(-g[~upper], initial=0)))
    dual_high = float(np.min(-g[~lower], initial=np.inf))
    slack = float(1 - x.sum())
    if slack > 1e-10:
        dual_high = min(0., dual_high)
    return {'energy_binding': False, 'capacity_slack_fraction': slack,
            'realized_incomplete_count': int(incomplete),
            'completed_at_boundary': int(np.count_nonzero(complete & lower)),
            'capacity_dual_interval_gap': float(max(0., dual_low - dual_high))}


def diagnose_difference(L, Q, available, cfg, options, old, fast,
                        old_left, fast_left, old_energy, fast_energy, statuses, delta, witnesses):
    difference = np.abs(fast - old)
    if np.max(difference) <= FREQUENCY_DIFF_HZ:
        return None
    if delta > SCORE_TOL:
        return 'fast_objective_regression'
    if np.all(difference <= 64 * np.spacing(np.maximum(np.abs(old), np.abs(fast)))):
        return 'floating_point_ulp'
    complete_old, complete_fast = (L > 1e-6) & (old_left == 0), (L > 1e-6) & (fast_left == 0)
    if not np.array_equal(complete_old, complete_fast):
        return 'different_completion_boundary'
    active = (L > 1e-6) & (available > 0)
    if options['energy_weight'] == 0 and abs(delta) <= SCORE_TOL:
        changed = np.flatnonzero(difference > FREQUENCY_DIFF_HZ)
        if np.all(active[changed] & ~complete_old[changed]):
            incomplete = np.count_nonzero((L > 1e-6) & ~complete_old)
            slope = (
                options['queue_weight'] * Q + options['paoi_weight'] * incomplete * cfg.w
                * cfg.phi / options['future_frequency']) * available
            slopes = slope[changed]
            if np.allclose(slopes, slopes[0], atol=1e-24, rtol=1e-13):
                return 'equal_slope_linear_B'
            if options['energy_limit'] is not None and np.count_nonzero(slopes) == 0:
                return 'flat_energy_feasible_allocation'
    cap = options['energy_limit']
    if cap is not None and max(old_energy.sum(), fast_energy.sum()) >= cap * (1 - 1e-8):
        return 'energy_binding_same_completion'
    before, after = witnesses
    if (before['completed_at_boundary'] and before['capacity_dual_interval_gap'] > 1e-7
            and after['capacity_dual_interval_gap'] < 1e-9 and delta < -1e-9):
        return 'adjacent_completion_physical_stationarity_improved'
    if any(status != 0 for status, _ in statuses):
        return 'reference_SLSQP_nonzero_status_in_node'
    if before['capacity_dual_interval_gap'] > 1e-8 and after['capacity_dual_interval_gap'] < 1e-9:
        return 'original_not_stationary_on_realized_branch'
    if delta < -1e-12:
        return 'same_completion_reference_objective_higher'
    return 'same_completion_near_equal_objective'


def compare_node(fr, node, L, Q, available, warm, options):
    old, old_slsqp, old_time = OLD.recover(L, Q, available, warm, fr.cfg, **options)
    fast, fast_slsqp, fast_time = NEW.recover(L, Q, available, warm, fr.cfg, **options)

    def score_and_metrics(frequency):
        left, age, energy = OLD.module.node_metrics(
            L, frequency, available, fr.cfg, options['kappa'], options['future_frequency'],
            options.get('old_left', 0.0))
        score = (options['queue_weight'] * np.dot(Q, left) + options['paoi_weight'] * age.sum()
                 + options['energy_weight'] * energy.sum())
        return float(score), left, energy

    score_old, old_left, old_energy = score_and_metrics(old)
    score_fast, fast_left, fast_energy = score_and_metrics(fast)
    delta = score_fast - score_old
    diff = np.abs(fast - old)
    max_diff = float(diff.max(initial=0.0))
    witnesses = (() if max_diff <= FREQUENCY_DIFF_HZ else tuple(
        stationarity_witness(L, Q, available, fr.cfg, options, frequency, left, energy)
        for frequency, left, energy in ((old, old_left, old_energy), (fast, fast_left, fast_energy))))
    case = {
        'archive': fr.archive, 'arm': fr.arm, 'seed': fr.seed, 'method': fr.method, 'frame': fr.frame,
        'exogenous_hash': fr.exogenous_hash, 'kind': 'LEO' if node == -1 else 'BS',
        'node': node, 'active_tasks': int(np.count_nonzero((L > 1e-6) & (available > 0))),
        'energy_weight': options['energy_weight'], 'energy_limit_j': options['energy_limit'],
        'fast_score': score_fast, 'original_score': score_old, 'score_fast_minus_original': delta,
        'maximum_abs_frequency_delta_hz': max_diff, 'per_user_abs_frequency_delta_hz': diff.tolist(),
        'frequency_diff_diagnosis': diagnose_difference(
            L, Q, available, fr.cfg, options, old, fast, old_left, fast_left, old_energy, fast_energy,
            old_slsqp, delta, witnesses),
        'old_slsqp_calls': len(old_slsqp), 'fast_slsqp_calls': len(fast_slsqp),
        'old_slsqp_nonzero_status_calls': sum(status != 0 for status, _ in old_slsqp),
        'fast_slsqp_nonzero_status_calls': sum(status != 0 for status, _ in fast_slsqp),
        'original_seconds': old_time, 'fast_seconds': fast_time,
        'old_frequency_sum_hz': float(old.sum()), 'fast_frequency_sum_hz': float(fast.sum()),
        'old_energy_j': float(old_energy.sum()), 'fast_energy_j': float(fast_energy.sum()),
    }
    for name, frequency, energy in (('old', old, old_energy), ('fast', fast, fast_energy)):
        case[f'{name}_strict_violation'] = physical_violations(
            frequency, energy, options['capacity'], options['energy_limit'], 0.0)
        case[f'{name}_violation_gt_1e-12'] = physical_violations(
            frequency, energy, options['capacity'], options['energy_limit'], 1e-12)
    if max_diff > FREQUENCY_DIFF_HZ or delta > SCORE_TOL:
        case['replay'] = {
            'load_bits': L.tolist(), 'queue_bits': Q.tolist(), 'available_seconds': available.tolist(),
            'warm_seed_hz': warm.tolist(), 'old_frequency_hz': old.tolist(), 'fast_frequency_hz': fast.tolist(),
            'original_slsqp_status_counts': dict(Counter(status for status, _ in old_slsqp)),
            'old_completion_indices': np.flatnonzero((L > 1e-6) & (old_left == 0)).tolist(),
            'fast_completion_indices': np.flatnonzero((L > 1e-6) & (fast_left == 0)).tolist(),
            'original_stationarity': witnesses[0], 'fast_stationarity': witnesses[1],
        }
    return case


def solve_frame(job):
    fr, nodes = job
    cfg = fr.cfg
    output = []
    if any(node >= 0 for node in nodes):
        bs = OLD_BS(cfg)
        seeds = bs.optimize_multi_candidate(fr.bs_load.reshape(1, -1), fr.q_bs.ravel(),
                                           fr.energy_queue, fr.bs_transmission.reshape(1, -1),
                                           fr.old_time).reshape(cfg.I, cfg.J)
        for i in (node for node in nodes if node >= 0):
            options = {'capacity': cfg.f_max_BS, 'kappa': cfg.kappa1,
                       'queue_weight': bs.queue_weight, 'paoi_weight': bs.paoi_weight,
                       'energy_weight': max(0., fr.energy_queue[i] * bs.energy_weight),
                       'energy_limit': None, 'future_frequency': cfg.f_max_BS,
                       'old_left': fr.remaining_old[i]}
            output.append(compare_node(fr, i, fr.bs_load[i], fr.q_bs[i],
                                       cfg.tau - np.maximum(fr.bs_transmission[i], fr.old_time[i]),
                                       seeds[i], options))
    if -1 in nodes:
        leo = OLD_LEO(cfg)
        L, Q, t = fr.sat_load.ravel(), fr.q_sat.ravel(), fr.sat_available.ravel()
        seed = leo.optimize_multi_candidate(L[None, :], Q, t[None, :])[0]
        options = {'capacity': cfg.f_max_Sat, 'kappa': cfg.kappa2,
                   'queue_weight': leo.queue_weight, 'paoi_weight': leo.paoi_weight,
                   'energy_weight': 0., 'energy_limit': cfg.E_max_Sat,
                   'future_frequency': leo.paoi_future_frequency}
        output.append(compare_node(fr, -1, L, Q, t, seed, options))
    return output


def jobs_for(frames, count):
    grouped = defaultdict(list)
    for kind in NODE_KINDS:
        for index, node in sample_nodes(frames, kind, count):
            grouped[index].append(node)
    return [(frames[index], sorted(nodes)) for index, nodes in sorted(grouped.items())]


def summarize(rows):
    delta = np.array([row['score_fast_minus_original'] for row in rows])
    diff = np.array([x for row in rows for x in row['per_user_abs_frequency_delta_hz']])
    per_node_diff = [row['maximum_abs_frequency_delta_hz'] for row in rows]
    original = sum(row['old_slsqp_calls'] for row in rows)
    fast = sum(row['fast_slsqp_calls'] for row in rows)
    return {
        'nodes': len(rows), 'max_score_fast_minus_original': float(delta.max()),
        'min_score_fast_minus_original': float(delta.min()), 'max_absolute_score_difference': float(np.abs(delta).max()),
        'score_regressions_gt_1e-9': int(np.count_nonzero(delta > SCORE_TOL)),
        'p99_abs_frequency_delta_hz_per_user': float(np.percentile(diff, 99)),
        'p99_max_abs_frequency_delta_hz_per_node': float(np.percentile(per_node_diff, 99)),
        'max_abs_frequency_delta_hz': float(diff.max()),
        'original_slsqp_calls': original, 'fast_slsqp_calls': fast,
        'slsqp_call_reduction_ratio': None if not original else 1 - fast / original,
        'original_nominal_violations': sum(row['old_strict_violation'] for row in rows),
        'fast_nominal_violations': sum(row['fast_strict_violation'] for row in rows),
        'original_physical_violations_gt_1e-12': sum(row['old_violation_gt_1e-12'] for row in rows),
        'fast_physical_violations_gt_1e-12': sum(row['fast_violation_gt_1e-12'] for row in rows),
        'frequency_diff_diagnoses_gt_1e-5_hz': dict(Counter(
            row['frequency_diff_diagnosis'] for row in rows if row['frequency_diff_diagnosis'])),
        'strata': [
            {'arm': key[0], 'seed': key[1], 'method': key[2], 'nodes': count}
            for key, count in sorted(Counter((row['arm'], row['seed'], row['method']) for row in rows).items())
        ],
    }


def run(args):
    output = args.output.resolve()
    if not output.is_relative_to(OUTPUT_ROOT.resolve()):
        raise ValueError('audit artifacts must remain beneath the new speedup directory')
    output.mkdir(parents=True, exist_ok=True)
    refs = args.reference_dir.resolve()
    names = ('coupled', 'bs_optimizer', 'leo_optimizer')
    sources = {'reference': {name: digest(refs / f'{name}.py') for name in names},
               'candidate': {name: digest(Path('core/optimizers') / f'{name}.py') for name in names}}
    began = time.perf_counter()
    pooled, pooled_manifest = reconstruct(POOLED_ROOT, pooled=True)
    high, high_manifest = reconstruct(HIGH_ROOT, pooled=False)
    jobs = jobs_for(pooled, args.per_node) + jobs_for(high, args.high_per_node)
    cores = physical_cores()
    if not 1 <= args.workers <= len(cores):
        raise ValueError(f'workers must fit the {len(cores)} available physical cores')
    rows = []
    with OutputLock(output):
        if args.workers == 1:
            init_worker(refs, [])
            for job in jobs:
                rows.extend(solve_frame(job))
        else:
            with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context('spawn'),
                                     initializer=init_worker, initargs=(refs, cores[:args.workers])) as pool:
                for batch in pool.map(solve_frame, jobs, chunksize=8):
                    rows.extend(batch)
        if sources['candidate'] != {name: digest(Path('core/optimizers') / f'{name}.py') for name in names}:
            raise RuntimeError('candidate sources changed during audit')
        groups = {archive: {kind: summarize([row for row in rows if row['archive'] == archive and row['kind'] == kind])
                            for kind in NODE_KINDS}
                  for archive in (POOLED_ROOT.name, HIGH_ROOT.name)}
        all_groups = [stats for archive in groups.values() for stats in archive.values()]
        acceptance = {
            'status': 'PASS' if all(stats['score_regressions_gt_1e-9'] == 0
                                    and stats['fast_nominal_violations'] == 0
                                    for stats in all_groups)
            and all(archive['BS']['fast_slsqp_calls'] == 0 for archive in groups.values()) else 'FAIL',
            'at_least_2000_paper_scale_cases_per_node_kind': args.per_node >= 2000,
            'strict_physical_bounds': True,
        }
        raw = output / 'coupled_audit_cases.jsonl'
        atomic_jsonl(raw, rows)
        summary = {
            'archives': [pooled_manifest, high_manifest], 'sources_sha256': sources,
            'sampling': 'nonempty nodes, deterministic round robin by arm/seed/method over selected archived actions',
            'warm_seed': 'this same frozen legacy optimizer batch output seeds both primal solvers',
            'objective': 'frozen physical node_metrics with production weights and old residual',
            'max_allowed_score_regression': SCORE_TOL, 'frequency_audit_threshold_hz': FREQUENCY_DIFF_HZ,
            'groups': groups, 'wall_seconds': time.perf_counter() - began, 'workers': args.workers,
            'raw_cases_sha256': digest(raw), 'acceptance': acceptance,
        }
        atomic_json(output / 'coupled_audit_summary.json', summary)
    print(json.dumps({key: {kind: {field: value for field, value in stats.items() if field != 'strata'}
                           for kind, stats in group.items()} for key, group in groups.items()}, indent=2))
    if acceptance['status'] != 'PASS':
        raise RuntimeError(f'objective, physical constraints, or BS call gate failed; see {output}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=OUTPUT_ROOT)
    parser.add_argument('--per-node', type=int, default=2000, help='real 3x10 samples for each node type')
    parser.add_argument('--high-per-node', type=int, default=128, help='real 2x3 high-load samples per node type')
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    if args.per_node <= 0 or args.high_per_node <= 0:
        parser.error('sample counts must be positive')
    run(args)


if __name__ == '__main__':
    main()
