"""Path B policy adapter and fixed-allocation replay for Milestone 3.

The runner owns checkpoint and archive receipts, device gating for the run,
and publication. This module only returns trajectory rows. The three per-task
component matrices record the exact objective penalty, selected-link time
including modeled propagation, and actual service time for bits of the
current task. The component times exclude waiting and future-frame service.
Task-delay bounds refer to computation completion; feedback is unobserved.
"""
from __future__ import annotations

from collections import defaultdict, deque
from contextlib import nullcontext
from copy import deepcopy
from datetime import datetime, timedelta
import math
from types import SimpleNamespace
from time import perf_counter

import numpy as np
import torch

from analysis import run_v2_physical_step2_benchmark as step2
from analysis import scale_3x10_trajectory as base
from analysis.run_search_ablation import make_env, state_summary
from analysis.scale_3x10_topk_decoder import TopKDecoder
from analysis.search_ablation import SearchBudgetMixin, local_decisions, parameter_summary
from core.agents.lda_agent import LDAAgent
from utils.reproducibility import set_seed


BUDGET = 16
PASS_WINDOW = (34, 108)
NATIVE = (step2.LINEAR, step2.NATIVE)
FIXED = ('MTD',)
ANCHORS = (step2.LINEAR, *FIXED, step2.CLIMB, step2.NATIVE)
S1_S2_METHODS = (*ANCHORS, 'ResMLP_hybrid_b16', 'LocalEquiv_hybrid_b16',
                 'LocalEquiv_hybrid_b16_onlineSD', 'HierAttn_hybrid_b16',
                 'HierAttn_hybrid_b16_onlineSD')
S3_NEW_METHODS = ('ResMLP_hybrid_b16', 'ResMLP_hybrid_b16_fastSD',
                  'LocalEquiv_hybrid_b16', 'LocalEquiv_hybrid_b16_fastSD',
                  'HierAttn_hybrid_b16_fastSD')
S3_REPLAY_METHODS = (*ANCHORS, 'HierAttn_hybrid_b16')
_S3_REPLAY_SOURCES = {'HierAttn_hybrid_b16': 'Arch4_HierAttn_hybrid_b16'}
_ROUTING_METHODS = {
    'ResMLP_hybrid_b16': ('ResMLP', None),
    'ResMLP_hybrid_b16_fastSD': ('ResMLP', 'fastSD'),
    'LocalEquiv_hybrid_b16': ('LocalEquiv', None),
    'LocalEquiv_hybrid_b16_onlineSD': ('LocalEquiv', 'onlineSD'),
    'LocalEquiv_hybrid_b16_fastSD': ('LocalEquiv', 'fastSD'),
    'HierAttn_hybrid_b16': ('HierAttn', None),
    'HierAttn_hybrid_b16_onlineSD': ('HierAttn', 'onlineSD'),
    'HierAttn_hybrid_b16_fastSD': ('HierAttn', 'fastSD'),
}

FAST_WARMUP = 16
FAST_INTERVAL = 4
FAST_CAPACITY = 128
FAST_BATCH_SIZE = 32
FAST_LEARNING_RATE = .0003
FAST_CLIP = 1.
RAW_LIMITS = ('bs_frequency', 'sat_frequency', 'sat_energy')
AFTER_FIELDS = ('Q_bs_bits', 'Q_sat_bits', 'E_BS_j')


def architecture_for(method):
    """Return the Milestone 2 architecture binding key for a pretrained method."""
    return _ROUTING_METHODS[method][0]


def _require(condition, message, where):
    if not condition:
        raise ValueError(f'{message}: {where}')


def _matrix(value, shape, name, where):
    array = np.asarray(value, dtype=float)
    _require(array.shape == shape and np.isfinite(array).all() and np.all(array >= 0),
             f'expected a finite nonnegative {name} array of shape {shape}', where)
    return array


def _reject_raw(values, limit, name):
    if not np.isfinite(values).all() or np.any(values < 0) or np.any(values > limit):
        raise ValueError(f'raw {name} violates [0, {limit:g}] (max={values.max():.17g})')


def _check_bs(cfg, frequencies):
    _reject_raw(frequencies, cfg.f_max_BS, 'BS allocation')
    _reject_raw(frequencies.reshape(-1, cfg.I, cfg.J).sum(axis=-1), cfg.f_max_BS, 'BS frequency sum')


def _check_sat(cfg, frequencies, workload, available, energy_limit=None):
    _reject_raw(frequencies, cfg.f_max_Sat, 'LEO allocation')
    _reject_raw(frequencies.sum(axis=-1), cfg.f_max_Sat, 'LEO frequency sum')
    raw_served = np.minimum(workload, frequencies * available / cfg.phi)
    if getattr(cfg, 'completion_accounting_mode', 'legacy') == 'unified':
        tol = float(getattr(cfg, 'completion_tolerance_bits', 1e-6))
        raw_left = np.maximum(0.0, workload - raw_served)
        served = np.where(raw_left <= tol, workload, raw_served)
    else:
        served = raw_served
    energy = np.sum(cfg.kappa2 * cfg.phi * frequencies ** 2 * served, axis=-1)
    limit = cfg.E_max_Sat if energy_limit is None else float(energy_limit)
    _reject_raw(energy, limit, 'LEO energy')


class _StrictAnchor:
    """Check the entire raw batch before core scores any candidate in it."""

    def __init__(self, cfg, *, fixed=False):
        super().__init__(cfg)
        self.bs_opt_ms = self.leo_opt_ms = 0.
        bs_name = 'optimize_batched' if fixed else 'optimize_multi_candidate'
        sat_name = 'optimize_vectorized' if fixed else 'optimize_multi_candidate'
        solve_bs = getattr(self.bs_opt, bs_name)
        solve_sat = getattr(self.leo_opt, sat_name)

        def checked_bs(*args, **kwargs):
            started = perf_counter()
            frequencies = solve_bs(*args, **kwargs)
            self.bs_opt_ms += (perf_counter() - started) * 1000.
            _check_bs(cfg, frequencies)
            return frequencies

        def checked_sat(workload, queue, available, **kwargs):
            started = perf_counter()
            frequencies = solve_sat(workload, queue, available, **kwargs)
            self.leo_opt_ms += (perf_counter() - started) * 1000.
            _check_sat(cfg, frequencies, workload, available,
                       energy_limit=kwargs.get('energy_limit'))
            return frequencies

        setattr(self.bs_opt, bs_name, checked_bs)
        setattr(self.leo_opt, sat_name, checked_sat)


class _NoReservation:
    def _begin_frame(self, budget):
        super()._begin_frame(budget)
        self.reserved = 0
        self.search_limit = self.budget


def _no_fallback(action):
    return {'evaluated': [], 'baseline_selected': False, 'original_G1': float(action['G1']),
            'COB_G1': None, 'MTD_G1': None, 'baseline_improvement': None}


class BudgetedNativeAgent(_StrictAnchor, _NoReservation, SearchBudgetMixin, base.AuditedLDAAgent):
    """Keep native TCOPQ, coordinate ties, replay collection and training."""

    def _evaluate_joint_candidates(self, *args, solution_cache=None, **kwargs):
        if solution_cache is None:
            raise RuntimeError('native coordinate search must share its frame cache')
        count = len(solution_cache)
        incumbent = super()._evaluate_joint_candidates(*args, solution_cache=solution_cache, **kwargs)
        for item in list(solution_cache.values())[count:]:
            self.candidate_path.append({'b': item['b'].tolist(), 'active_score': float(item['G1'])})
        return incumbent

    def select_action(self, env, workload, *rates, t=0):
        if self.cfg.include_baseline_candidates or self.cfg.audit_baseline_candidates:
            raise ValueError('budgeted native LDA requires disabled baseline candidates and audit')
        self._begin_frame(BUDGET)
        self.candidate_path = []
        action = super().select_action(env, workload, *rates, t=t)
        audit = _no_fallback(action)
        action['candidate_audit'] = audit
        action['search_record'] = {
            'budget': self.budget, 'search_limit': self.search_limit, 'used': self.used,
            'search_used': self.phase_used['search'], 'reserved_fallback': self.reserved,
            'fallback_used': 0, 'coordinate_proposal_order': self.cfg.coordinate_proposal_order,
            'rounds': len(self.events), 'events': self.events, 'truncated': self.truncated,
            'cache_hits': self.cache_hits, 'duplicate_inputs': self.duplicate_inputs,
            'candidate_path': self.candidate_path, 'fallback': audit,
            'stop_reason': ('budget_exhausted' if self.used == self.budget else
                            'no_strict_improvement' if len(self.events) < self.cfg.coordinate_search_rounds
                            else 'last_coordinate_round'),
        }
        return action


class _ClimbAgent(_StrictAnchor, _NoReservation, base.AuditedCAgent):
    def select_action(self, env, workload, *rates, t=0):
        action = super().select_action(env, workload, *rates, t=t)
        action['candidate_audit'] = action['search_record']['fallback'] = _no_fallback(action)
        return action


class _FixedMTD(_StrictAnchor, base.AuditedMTD):
    def __init__(self, cfg):
        super().__init__(cfg, fixed=True)

    def select_action(self, env, workload, *rates, t=0):
        action = super().select_action(env, workload, *rates, t=t)
        audit = action['candidate_audit'] = _no_fallback(action)
        action['search_record'] = {
            'budget': 1, 'used': 1, 'search_limit': 1, 'direct_used': 1, 'search_used': 0,
            'reserved_fallback': 0, 'fallback_used': 0, 'stop_reason': 'fixed_mtd', 'fallback': audit,
        }
        return action


def expected_leo_count(logits, decoder):
    """Count mandatory LEO routes and sigmoid mass on two-route tasks only."""
    logits = np.asarray(logits, dtype=float)
    if logits.shape != decoder.optional.shape or not np.isfinite(logits).all():
        raise ValueError('LEO logits and route masks must be finite and have the same shape')
    optional = logits[decoder.optional]
    probabilities = np.exp(-np.logaddexp(0., -optional))
    return int(decoder.forced_leo.sum()) + float(probabilities.sum())


def _legacy_route_masks(env, workload, rates):
    bs, sat, prop = rates
    return ((bs > 0) & (env.platform_bs_transmission_time(workload, bs) <= env.cfg.tau),
            (sat > 0) & (np.divide(workload, sat, out=np.zeros_like(workload), where=sat > 0)
                         + prop <= env.cfg.tau))


def _shared_agent(cfg, method, model, outputs, device, profile):
    from analysis import v2_hybrid_search as accepted

    architecture = architecture_for(method)
    has_count_head = architecture == 'HierAttn'

    class SharedAgent(accepted.Milestone2Agent):
        def _dnn_probabilities(self, env, workload, bs, sat, prop):
            state, probability_bs = super()._dnn_probabilities(env, workload, bs, sat, prop)
            _require((self.forecast is not None) == has_count_head, 'actor count head differs', method)
            if not has_count_head:
                local = local_decisions(cfg, workload)
                bs_ok, sat_ok = (env.platform_route_feasibility(workload, bs, sat, prop)
                                 if cfg.channel_backend == 'spaceagent'
                                 else _legacy_route_masks(env, workload, (bs, sat, prop)))
                decoder = TopKDecoder(self.leo_logits, local, workload, bs_ok=bs_ok, sat_ok=sat_ok)
                self.forecast = expected_leo_count(self.leo_logits, decoder)
            return state, probability_bs

        def select_action(self, env, workload, *rates, t=0):
            if cfg.channel_backend == 'legacy':
                # The inherited legacy decoder assumes all nonlocal routes fit.
                nonlocal_tasks = (local_decisions(cfg, workload) == 0) & (workload > 0)
                bs_ok, sat_ok = _legacy_route_masks(env, workload, rates)
                _require(not np.any(nonlocal_tasks & ~(bs_ok & sat_ok)),
                         'legacy hybrid assumptions require two timely routes', (method, t))
            action = super().select_action(env, workload, *rates, t=t)
            action['topk_diagnostics']['ranking_source'] = architecture
            action['search_record']['forecast_source'] = (
                'actor_count_head' if has_count_head else 'eligible_expected_leo_count')
            return action

    return SharedAgent(cfg, accepted.HYBRID, model, outputs, device, profile=profile, cache_enabled=True)


def fast_replay_indices(rng, corrected_flags):
    """Prefer corrected labels in half the slots, then fill from the same history."""
    size = len(corrected_flags)
    if size < FAST_WARMUP:
        raise ValueError('fastSD has not reached the verified-label warmup')
    corrected = np.flatnonzero(corrected_flags)
    priority = rng.choice(corrected, min(len(corrected), FAST_BATCH_SIZE // 2), replace=False)
    remaining = np.setdiff1d(np.arange(size), priority)
    fill = rng.choice(remaining, min(len(remaining), FAST_BATCH_SIZE - len(priority)), replace=False)
    distinct = [*priority.tolist(), *fill.tolist()]
    shortfall = FAST_BATCH_SIZE - len(distinct)
    repeats = rng.choice(size, shortfall, replace=True).tolist()
    return distinct + repeats


class _FastSelfDistiller:
    def __init__(self, model, outputs, device, seed):
        self.model, self.outputs, self.device = model, outputs, device
        self.optimizer = torch.optim.Adam(model.parameters(), lr=FAST_LEARNING_RATE)
        self.replay = deque(maxlen=FAST_CAPACITY)
        self.rng = np.random.default_rng(seed)
        self.available_labels = 0

    def record_commit(self, frame, state, b, eligible, *, corrected, verified, in_pass):
        """Record a verified label and report whether an update is due."""
        if not (in_pass and PASS_WINDOW[0] <= frame < PASS_WINDOW[1] and verified and eligible.any()):
            return False
        if self.replay and self.replay[-1][0] >= frame:
            raise ValueError('fastSD labels must be emitted once in chronological commit order')
        self.replay.append((frame, state[0].clone(), torch.from_numpy(b.copy()),
                            torch.from_numpy(eligible.copy()), bool(corrected)))
        self.available_labels += 1
        return (self.available_labels >= FAST_WARMUP
                and (self.available_labels - FAST_WARMUP) % FAST_INTERVAL == 0)

    def update(self):
        from analysis.v2_hybrid_search import distillation_loss

        indices = fast_replay_indices(self.rng, [label[-1] for label in self.replay])
        frames, states, targets, masks, corrected = zip(*(self.replay[i] for i in indices), strict=True)
        state, target, mask = (torch.stack(items).to(self.device) for items in (states, targets, masks))
        self.model.train()
        try:
            self.optimizer.zero_grad(set_to_none=True)
            logits, k_hat = self.outputs(self.model, state)
            loss = distillation_loss(logits, target, mask, k_hat)
            if not torch.isfinite(loss).item():
                raise RuntimeError('fastSD loss is nonfinite')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), FAST_CLIP, error_if_nonfinite=True)
            self.optimizer.step()
        finally:
            self.model.eval()
        distinct = min(len(self.replay), FAST_BATCH_SIZE)
        return {'batch_frames': list(frames), 'batch_indices': indices, 'distinct_batch_count': distinct,
                'repeated_frames': list(frames[distinct:]), 'corrected_batch_count': sum(corrected),
                'available_labels': self.available_labels, 'loss': float(loss.detach().item())}


def _configured(case, method, *, archive=False):
    frames = len(case.workloads)
    scenario = case.scenario
    where = (scenario, case.seed, method)
    _require(scenario in ('S1', 'S2', 'S3') and case.seed in (42, 123, 456, 789, 1000),
             'invalid scenario or seed', where)
    rf = scenario == 'S3'
    _require(0 < frames <= (128 if rf else 512) and len(case.hashes) == frames
             and all(step2.is_sha(value) for value in case.hashes), 'invalid case prefix', where)
    _require((case.pass_mask is not None) == rf and (case.legacy_tape is None) == rf,
             'case requires its bound pass mask or legacy channel tape', where)
    if rf:
        expected = [PASS_WINDOW[0] <= frame < PASS_WINDOW[1] for frame in range(frames)]
        _require(np.array_equal(case.pass_mask, expected), 'RF pass mask changed', where)
    else:
        _require(len(case.legacy_tape) == frames, 'legacy tape does not cover prefix', where)

    cfg = deepcopy(case.cfg)
    _require((cfg.I, cfg.J, cfg.tau, cfg.K_p, cfg.objective_scaling_mode, cfg.Q_ref_phys,
              cfg.energy_weight_beta, cfg.resource_solver, cfg.old_bs_policy, cfg.paoi_ablation,
              cfg.channel_backend) == (3, 10, 5., step2.BASE_V, 'physical', 12e6, 1., 'coupled',
                                       'legacy', 'none', 'spaceagent' if rf else 'legacy'),
             'case differs from the accepted physical configuration', where)
    if archive:
        _require(rf and method in S3_REPLAY_METHODS,
                 'method is outside the S3 archived treatments', where)
    else:
        _require(method in (S3_NEW_METHODS if rf else S1_S2_METHODS),
                 'method must be evaluated in its assigned arm', where)
    learning = _ROUTING_METHODS.get(method, (None, None))[1]
    cfg.sim_frames = frames
    cfg.upper_objective_mode = 'linear' if method in (step2.LINEAR, *FIXED) else 'true_dpp'
    cfg.coordinate_proposal_order = 'sequential' if method == step2.LINEAR else 'interleaved'
    cfg.eval_budget = BUDGET
    cfg.candidate_mode = 'tcopq'
    cfg.include_baseline_candidates = cfg.audit_baseline_candidates = False
    cfg.search_pretrain_path = None
    cfg.online_training_enabled = not archive and (method in NATIVE or learning is not None)
    setattr(cfg, base.TRAJECTORY_AUDIT_FIELD, base.TRAJECTORY_AUDIT_MIXED)
    return cfg, learning


def _inputs(case, env, frame, where):
    workload = _matrix(case.workloads[frame], (env.cfg.I, env.cfg.J), 'workload', where)
    tape = None if case.legacy_tape is None else case.legacy_tape[frame]
    rates, inputs = base.prepare_inputs(env, workload, tape)
    for name, array in inputs['channels'].items():
        _matrix(array, workload.shape, name, where)
    _require(inputs['exogenous_hash'] == base.hash_inputs(inputs) == case.hashes[frame],
             'exogenous input hash mismatch', where)
    if case.pass_mask is not None:
        timestamp = datetime.fromisoformat(inputs['rf_timestamp'].replace('Z', '+00:00'))
        _require(inputs['pass_available'] == bool(case.pass_mask[frame])
                 and inputs['reference_relay_tx_power_w'] == 10.
                 and timestamp == env._space_start + timedelta(seconds=frame * env.cfg.tau),
                 'RF pass, reference power or clock differs', where)
    return workload, rates, inputs


def _routes(env, workload, rates, action, where):
    cfg = env.cfg
    b, local = (np.asarray(action[name]) for name in ('b', 'l'))
    _require(b.shape == workload.shape and np.isin(b, (0, 1)).all()
             and np.array_equal(local, local_decisions(cfg, workload)), 'illegal action bits', where)
    ground, leo = (local == 0) & (b == 1), (local == 0) & (b == 0)
    bs, sat, prop = rates
    bs_time = np.where(ground, env.platform_bs_transmission_time(np.where(ground, workload, 0.), bs), 0.)
    sat_upload = np.divide(workload, sat, out=np.zeros_like(workload), where=leo & (sat > 0))
    sat_time = np.where(leo, sat_upload + prop, 0.)
    transmission = bs_time + sat_time
    selected = (local == 0) & (workload > 0)
    if cfg.channel_backend == 'spaceagent':
        bs_ok, sat_ok = env.platform_route_feasibility(workload, *rates)
    else:
        bs_ok, sat_ok = _legacy_route_masks(env, workload, rates)
    _require(not np.any(selected & np.where(leo, ~sat_ok, ~bs_ok))
             and np.isfinite(transmission).all() and np.all((transmission >= 0) & (transmission <= cfg.tau)),
             'selected radio route is unavailable or misses the frame', where)
    for name, mask in (('f_bs', ground), ('f_sat', leo)):
        frequency = _matrix(action[name], workload.shape, name, where)
        _require(not frequency[~mask].any(), f'{name} assigned to an unselected route', where)
    sat_occupied = (
        float(getattr(env, 'T_Sat_left_prev', 0.0))
        if getattr(cfg, 'sat_resource_model', 'multi_sat_ledger') == 'single_sat_shared'
        else 0.0
    )
    sat_available = np.maximum(0., cfg.tau - np.maximum(sat_upload + prop, sat_occupied))
    return ground, leo, bs_time, sat_available, transmission, selected & sat_ok


class _TaskDelayObserver:
    """Track confirmed completions, exact cross-frame clear times, and zeroing events."""

    def __init__(self):
        self.bs_pending = defaultdict(list)
        self.leo_cohort_frames = []
        self.sat_shared_pending = defaultdict(list)

    def observe(self, env, frame, workload, action, routes, plan, where):
        cfg = env.cfg
        unified = getattr(cfg, 'completion_accounting_mode', 'legacy') == 'unified'
        sat_model = getattr(cfg, 'sat_resource_model', 'multi_sat_ledger')
        tol = float(getattr(cfg, 'completion_tolerance_bits', 1e-6))
        cleanup_tol = tol if unified else 1e-9

        ground, leo, bs_time, _, transmission, _ = routes
        details = action['details']
        local = action['l'] == 1
        local_served = np.minimum(workload, cfg.f_max_UE * cfg.tau / cfg.phi)
        processed = np.where(local, local_served, details['l_proc_bs'] + details['l_proc_sat'])
        raw_processed = np.where(
            local,
            local_served,
            details.get('raw_l_proc_bs', details['l_proc_bs'])
            + details.get('raw_l_proc_sat', details['l_proc_sat']),
        )
        raw_residual = np.maximum(0.0, workload - raw_processed)
        frequency = np.where(local, cfg.f_max_UE, action['f_bs'] + action['f_sat'])
        _require(np.all((processed >= 0) & (processed <= workload))
                 and not np.any((processed > 0) & (frequency == 0)), 'invalid current-task service', where)
        # Use unrounded processed bits for computation time so snapped <=1e-6 bit
        # residuals do not push same-frame completion past tau by roundoff.
        comp_bits = raw_processed if unified else processed
        computation = np.divide(cfg.phi * comp_bits, frequency, out=np.zeros_like(workload), where=frequency > 0)
        _matrix(computation, workload.shape, 'computation', where)
        penalty = _matrix(details['paoi'], workload.shape, 'delay penalty', where)

        sat_occupied = float(plan.get('occupied', 0.0)) if sat_model == 'single_sat_shared' else 0.0
        start = np.where(
            ground,
            np.maximum(bs_time, env.T_BS_left_prev[:, None]),
            np.where(leo, np.maximum(transmission, sat_occupied), transmission),
        )
        immediate = (processed == workload) if not unified else (raw_residual <= tol)
        completion = np.where(workload > 0, start + computation, 0.)
        _require(np.all(completion[immediate] <= cfg.tau + 8 * math.ulp(cfg.tau)),
                 'same-frame task completion exceeds frame boundary', where)
        lower = np.where(immediate, completion, cfg.tau)
        upper = [[float(lower[i, j]) if immediate[i, j] else None for j in range(cfg.J)]
                 for i in range(cfg.I)]
        exact = [[float(lower[i, j]) if immediate[i, j] else None for j in range(cfg.J)]
                 for i in range(cfg.I)]
        resolutions = []

        def clear(source, i, j, basis, exact_s=None):
            event = {
                'task_source_frame': source, 'station': i, 'user': j,
                'upper_s': float((frame + 1 - source) * cfg.tau), 'basis': basis,
            }
            if exact_s is not None:
                event['exact_s'] = float(exact_s)
            resolutions.append(event)

        old_bs = env.L_BS_left_prev_vec
        old_bs_remaining = details['l_left_old_bs']
        old_bs_occupied = np.asarray(
            details.get('old_bs_occupied', env.T_BS_left_prev), dtype=float)
        for i, j in list(self.bs_pending):
            if old_bs[i, j] > 0 and old_bs_remaining[i, j] == 0:
                for source in self.bs_pending.pop((i, j)):
                    exact_s = (
                        float((frame - source) * cfg.tau + old_bs_occupied[i])
                        if (unified or sat_model == 'single_sat_shared') else None
                    )
                    clear(source, i, j, 'bs_user_old_aggregate_drained', exact_s=exact_s)
            elif old_bs[i, j] == 0:
                # The core may drop a tiny positive ledger. It proves no completion.
                del self.bs_pending[i, j]
        for i, j in zip(*np.nonzero(ground & ~immediate), strict=True):
            self.bs_pending[int(i), int(j)].append(frame)

        if sat_model == 'single_sat_shared':
            same_sat_old = (
                plan['current_sat_old_service'] + plan['current_sat_old_remaining']
            )
            same_sat_rem = plan['current_sat_old_remaining']
            for i, j in list(self.sat_shared_pending):
                if same_sat_old[i, j] > 0 and same_sat_rem[i, j] == 0:
                    for source in self.sat_shared_pending.pop((i, j)):
                        exact_s = float((frame - source) * cfg.tau + sat_occupied)
                        clear(source, i, j, 'leo_single_sat_drained', exact_s=exact_s)
                elif same_sat_old[i, j] == 0:
                    del self.sat_shared_pending[i, j]
            for i, j in zip(*np.nonzero(leo & ~immediate), strict=True):
                self.sat_shared_pending[int(i), int(j)].append(frame)
        else:
            _require(len(self.leo_cohort_frames) == len(env.sat_ledger), 'LEO cohort count changed', where)
            effective = min(cfg.f_max_Sat, (cfg.E_max_Sat / (cfg.kappa2 * cfg.tau)) ** (1 / 3))
            service_limit = effective * cfg.tau / cfg.phi
            remaining_frames = []
            for source, old in zip(self.leo_cohort_frames, env.sat_ledger, strict=True):
                total = float(np.sum(old))
                if total <= cleanup_tol:
                    continue
                processed_old = min(total, service_limit)
                raw_left = np.maximum(0.0, old - old * (processed_old / total))
                left = np.where(raw_left <= cleanup_tol, 0.0, raw_left) if unified else raw_left
                if np.sum(left) > cleanup_tol:
                    index = len(remaining_frames)
                    _require(index < len(plan['remaining']) and np.array_equal(left, plan['remaining'][index]),
                             'old LEO cohort differs from its committed plan', where)
                    remaining_frames.append(source)
                for i, j in zip(*np.nonzero((old > 0) & (left == 0)), strict=True):
                    exact_s = (
                        float((frame + 1 - source) * cfg.tau)
                        if unified else None
                    )
                    clear(source, int(i), int(j), 'leo_generation_cohort_drained', exact_s=exact_s)
            _require(len(remaining_frames) == len(plan['remaining']), 'old LEO cohort plan differs', where)
            if float(np.sum(details['l_left_sat'])) > cleanup_tol:
                remaining_frames.append(frame)
            self.leo_cohort_frames = remaining_frames

        out = {
            'task_delay_penalty_s': penalty.tolist(),
            'task_transmission_s': transmission.tolist(),
            'task_computation_s': computation.tolist(),
            'task_delay_lower_s': lower.tolist(),
            'task_delay_upper_s': upper,
            'task_delay_resolutions': resolutions,
        }
        if unified or sat_model == 'single_sat_shared':
            zeroed_new = (
                np.asarray(details.get('zeroed_bs_new', False), dtype=bool)
                | np.asarray(details.get('zeroed_sat_new', False), dtype=bool)
            )
            zeroed_old_bs = np.asarray(details.get('zeroed_old_bs', False), dtype=bool)
            out['task_delay_exact_s'] = exact
            out['task_raw_residual_bits'] = raw_residual.tolist()
            out['task_immediate_complete'] = immediate.tolist()
            out['task_zeroed_events'] = {
                'new_task_count': int(np.count_nonzero(zeroed_new)),
                'old_bs_count': int(np.count_nonzero(zeroed_old_bs)),
                'old_sat_count': int(plan.get('zeroed_old_sat_count', 0)),
                'new_max_raw_residual_bits': float(
                    raw_residual[zeroed_new].max(initial=0.0)),
                'old_sat_max_raw_residual_bits': float(
                    plan.get('zeroed_old_sat_max_raw_bits', 0.0)),
            }
        return out


def resolve_task_delay_bounds(rows):
    """Return birth-frame indexed lower/upper arrays, with NaN for unknown upper bounds.

    Use the contiguous trajectory prefix before subsetting task generation
    frames for reporting. Resolution events use only service observed by the
    current frame and keep the original rows invariant when extending a prefix.
    """
    lower = np.asarray([row['task_delay_lower_s'] for row in rows], dtype=float)
    upper = np.asarray([row['task_delay_upper_s'] for row in rows], dtype=float)
    for frame, row in enumerate(rows):
        _require(row['frame'] == frame, 'task bounds require a prefix starting at frame zero', frame)
        for event in row['task_delay_resolutions']:
            source, station, user = (event[key] for key in ('task_source_frame', 'station', 'user'))
            key = source, station, user
            value = event['upper_s']
            _require(0 <= source < frame and 0 <= station < upper.shape[1] and 0 <= user < upper.shape[2]
                     and np.isnan(upper[key]) and math.isfinite(value) and value >= lower[key],
                     'invalid or repeated task drain', (frame, key))
            upper[key] = value
    return lower, upper


def resolve_task_delay_metrics(rows, *, tau=5.0, start_frame=0):
    """Resolve exact cross-frame completion times and independent task-level business metrics."""
    if not rows:
        raise ValueError('rows must be non-empty')
    lower, upper = resolve_task_delay_bounds(rows)
    has_exact = 'task_delay_exact_s' in rows[0]
    if has_exact:
        exact = np.asarray([row['task_delay_exact_s'] for row in rows], dtype=float)
        for frame, row in enumerate(rows):
            for event in row['task_delay_resolutions']:
                source, station, user = (event[key] for key in ('task_source_frame', 'station', 'user'))
                if 'exact_s' in event:
                    exact[source, station, user] = float(event['exact_s'])
    else:
        exact = upper.copy()

    horizon = len(rows)
    sl = slice(start_frame, horizon)
    exact_sub = exact[sl]
    lower_sub = lower[sl]
    total_tasks = int(exact_sub.size)
    completed_mask = np.isfinite(exact_sub)
    same_frame_mask = completed_mask & (exact_sub <= tau + 1e-9)

    # For censored (unfinished by horizon end) tasks, lower bound is time elapsed until horizon end.
    frame_indices = np.arange(start_frame, horizon, dtype=float)[:, None, None]
    censored_lower = (horizon - frame_indices) * tau
    censored_delay = np.where(completed_mask, exact_sub, np.maximum(lower_sub, censored_lower))

    completed_vals = exact_sub[completed_mask]
    censored_vals = censored_delay.ravel()

    def _q(arr, q):
        return float(np.quantile(arr, q)) if arr.size else float('nan')

    zeroed_new = sum(int(row.get('task_zeroed_events', {}).get('new_task_count', 0)) for row in rows[sl])
    zeroed_old_bs = sum(int(row.get('task_zeroed_events', {}).get('old_bs_count', 0)) for row in rows[sl])
    zeroed_old_sat = sum(int(row.get('task_zeroed_events', {}).get('old_sat_count', 0)) for row in rows[sl])
    zeroed_max = max(
        (max(
            float(row.get('task_zeroed_events', {}).get('new_max_raw_residual_bits', 0.0)),
            float(row.get('task_zeroed_events', {}).get('old_sat_max_raw_residual_bits', 0.0)),
        ) for row in rows[sl]),
        default=0.0,
    )

    return {
        'total_tasks': total_tasks,
        'completed_tasks': int(np.count_nonzero(completed_mask)),
        'same_frame_completed_tasks': int(np.count_nonzero(same_frame_mask)),
        'same_frame_completion_rate': float(np.count_nonzero(same_frame_mask) / total_tasks),
        'overall_completion_rate': float(np.count_nonzero(completed_mask) / total_tasks),
        'timeout_rate_1frame': float(np.count_nonzero(censored_vals > tau + 1e-9) / total_tasks),
        'timeout_rate_2frame': float(np.count_nonzero(censored_vals > 2.0 * tau + 1e-9) / total_tasks),
        'timeout_rate_3frame': float(np.count_nonzero(censored_vals > 3.0 * tau + 1e-9) / total_tasks),
        'delay_completed_mean_s': float(np.mean(completed_vals)) if completed_vals.size else float('nan'),
        'delay_completed_p50_s': _q(completed_vals, 0.50),
        'delay_completed_p90_s': _q(completed_vals, 0.90),
        'delay_completed_p95_s': _q(completed_vals, 0.95),
        'delay_completed_p99_s': _q(completed_vals, 0.99),
        'delay_completed_max_s': float(np.max(completed_vals)) if completed_vals.size else float('nan'),
        'delay_censored_mean_s': float(np.mean(censored_vals)),
        'delay_censored_p50_s': _q(censored_vals, 0.50),
        'delay_censored_p90_s': _q(censored_vals, 0.90),
        'delay_censored_p95_s': _q(censored_vals, 0.95),
        'delay_censored_p99_s': _q(censored_vals, 0.99),
        'zeroed_new_task_count': zeroed_new,
        'zeroed_old_bs_count': zeroed_old_bs,
        'zeroed_old_sat_count': zeroed_old_sat,
        'zeroed_max_raw_residual_bits': zeroed_max,
    }


def _commit(env, frame, workload, action, routes, before, observer, where):
    cfg = env.cfg
    ledger = env.sat_ledger
    plan = env.prepare_frame()
    resource = base.physical_metrics(cfg, action, plan, ledger)
    _require(not any(resource['physical_violations'].values()) and not any(resource['physical_raw_excess'].values()),
             'raw committed resource limit exceeded', where)
    tasks = observer.observe(env, frame, workload, action, routes, plan, where)
    env.step(action, workload)
    after = env.Q_bs, env.Q_sat, env.E_BS
    cost = float(env.history['Cost'][-1])
    energy = np.asarray(resource['bs_node_energy_j'])
    _require(env.frame_count == frame + 1 and all(np.isfinite(q).all() and np.all(q >= 0) for q in after)
             and np.array_equal(after[2], np.maximum(0., before[2] + energy - cfg.E_max_BS))
             and cost == float(np.mean(tasks['task_delay_penalty_s'])),
             'committed state, cost or energy ledger differs', where)
    score = base.score_replay(env, before, action)
    _require(score['active_score'] == action['G1'] and (cfg.upper_objective_mode == 'linear'
             or base.score_replay_accepted(score)), 'active score or true DPP witness failed', where)
    step2.validate_score(cfg, dict(score, cost_mean_seconds=cost), before, after, cfg.upper_objective_mode, where)
    total = after[0] + after[1]
    leo_by_bs = routes[1].sum(axis=1)
    return {**resource, **score, **tasks, 'after_state_hash': state_summary(env)['hash'],
            'cost_mean_seconds': cost, 'backlog_total_mbit': float(total.sum() / 1e6),
            'backlog_per_user_mbit': float(total.mean() / 1e6),
            'bs_backlog_mbit': float(after[0].sum() / 1e6), 'sat_backlog_mbit': float(after[1].sum() / 1e6),
            'bs_virtual_queue_j': after[2].tolist(), 'leo_users': int(leo_by_bs.sum()),
            'leo_users_by_bs': leo_by_bs.tolist(), 'local_users': int(np.sum(action['l'])),
            'after': dict(zip(AFTER_FIELDS, (part.tolist() for part in after), strict=True))}


def _state(env):
    return tuple(queue.copy() for queue in (env.Q_bs, env.Q_sat, env.E_BS)), state_summary(env)['hash']


def _check_search(agent, action, workload, where):
    search, audit = action['search_record'], action['candidate_audit']
    limit = 1 if isinstance(agent, _FixedMTD) else BUDGET
    count = agent.scored_candidates
    _require(1 <= count == search['used'] <= limit == search['budget'] == search['search_limit']
             and search['reserved_fallback'] == search['fallback_used'] == 0
             and not audit['evaluated'] and not audit['baseline_selected'], 'invalid candidate budget or fallback', where)
    if hasattr(agent, 'committed_leo_by_bs'):
        from analysis.v2_hybrid_search import _check_selection

        _check_selection(agent, action, workload, where)
    elif isinstance(agent, BudgetedNativeAgent):
        path = search['candidate_path']
        _require(len(path) == len({tuple(map(tuple, item['b'])) for item in path}) == count
                 and all(math.isfinite(item['active_score']) for item in path)
                 and any(item == {'b': action['b'].tolist(), 'active_score': float(action['G1'])} for item in path),
                 'native incumbent missing from charged candidate path', where)


def _sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def _parameter_hash(agent):
    return parameter_summary(agent)['hash']


def verify_initial_weight(rows, binding, job):
    """Verify the runner's matched-seed Milestone 2 tensor binding for an adaptive run."""
    expected = binding['tensor_sha256']
    _require(bool(rows) and step2.is_sha(expected) and binding['seed'] == job[1]
             and binding['architecture'] == architecture_for(job[2])
             and rows[0]['initial_parameter_sha256'] == expected, 'initial checkpoint binding differs', job)


def _model_device(cfg, pretrained, native, model, where):
    _require((model is not None) == pretrained, 'pretrained routing requires a bound CPU model', where)
    if not pretrained and not native:
        return torch.device('cpu')
    if pretrained:
        tensors = list(model.state_dict().values())
        _require(bool(tensors) and all(tensor.device.type == 'cpu' and torch.isfinite(tensor).all().item()
                                      for tensor in tensors), 'pretrained model has invalid CPU tensors', where)
    if cfg.dnn_device == 'cpu':
        return torch.device('cpu')
    base.assert_pinned_cuda(cfg)
    return torch.device('cuda:0')


def run_trajectory(case, method, *, model=None, profile=False):
    """Run a case prefix. The runner supplies the receipt-verified CPU actor for this seed.

    CPU inference requires explicit ``case.cfg.dnn_device='cpu'`` and is for
    targeted fixtures. Formal neural execution passes the accepted host gate.
    Frozen runs can use Step 2 ``verify_weight_use`` on return, and adaptive
    runs use ``verify_initial_weight`` with the same external binding.
    """
    return _run_trajectory(case, method, model=model, profile=profile, env_factory=make_env)


def _check_actor_architecture(model, method, where):
    from core.models.v2_actors import (HierarchicalEquivariantActor, LocalEquivariantActor,
                                     ResMLPOffloadingActor)

    actor_class = {'HierAttn': HierarchicalEquivariantActor,
                   'LocalEquiv': LocalEquivariantActor, 'ResMLP': ResMLPOffloadingActor}
    _require(isinstance(model, actor_class[architecture_for(method)]), 'checkpoint architecture differs', where)


def _run_trajectory(case, method, *, model, profile, env_factory, outputs=None):
    cfg, learning = _configured(case, method)
    where = (case.scenario, case.seed, method)
    pretrained, native = method in _ROUTING_METHODS, method in NATIVE
    device = _model_device(cfg, pretrained, native, model, where)
    set_seed(case.seed, use_cuda=device.type == 'cuda')
    previous_deterministic = torch.are_deterministic_algorithms_enabled()
    previous_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        if pretrained or native:
            torch.use_deterministic_algorithms(True)
        env = env_factory(cfg, case.seed)
        learner = None
        initial = None
        components = nullcontext()
        if pretrained:
            from analysis.v2_hybrid_search import OnlineSelfDistiller
            from analysis.scale_3x10_pretrained_trajectory import timed_optimizers
            from core.models.v2_actors import actor_outputs

            if outputs is None:
                _check_actor_architecture(model, method, where)
                outputs = actor_outputs
            working_model = deepcopy(model).to(device).eval().requires_grad_(learning is not None)
            agent = _shared_agent(cfg, method, working_model, outputs, device, profile)
            if learning == 'onlineSD':
                learner = OnlineSelfDistiller(working_model, outputs, device, case.seed)
            elif learning == 'fastSD':
                learner = _FastSelfDistiller(working_model, outputs, device, case.seed)
            initial = _parameter_hash(agent)
            input_model_sha = _parameter_hash(SimpleNamespace(actors=model))
            _require(initial == input_model_sha, 'working copy differs from initial checkpoint', where)
            if profile:
                components = timed_optimizers(agent)
        elif native:
            agent = BudgetedNativeAgent(cfg)
            initial = _parameter_hash(agent)
        else:
            agent = _ClimbAgent(cfg) if method == step2.CLIMB else _FixedMTD(cfg)
        with components as measured:
            rows = _play(case, method, cfg, env, agent, device, initial, learner, profile, measured)
        if pretrained:
            _require(_parameter_hash(SimpleNamespace(actors=model)) == input_model_sha,
                     'supplied frozen actor changed', where)
        return rows
    finally:
        if pretrained or native:
            torch.use_deterministic_algorithms(previous_deterministic, warn_only=previous_warn)


def _play(case, method, cfg, env, agent, device, initial, learner, profile, measured):
    observer = _TaskDelayObserver()
    rows = []
    current = initial
    native = method in NATIVE
    fast = isinstance(learner, _FastSelfDistiller)
    rf = case.pass_mask is not None
    for frame in range(len(case.workloads)):
        _sync(device)
        started = perf_counter()
        where = (case.scenario, case.seed, method, frame)
        workload, rates, inputs = _inputs(case, env, frame, where)
        before, before_hash = _state(env)
        _require(env.frame_count == frame and (not rows or rows[-1]['after_state_hash'] == before_hash),
                 'state chain changed before decision', where)
        delta_before = float(agent.delta_t) if native else None
        agent.scored_candidates, agent.scoring_seconds = 0, 0.
        if isinstance(agent, _StrictAnchor):
            agent.bs_opt_ms = agent.leo_opt_ms = 0.
        if measured is not None:
            measured.update(bs_opt_ms=0., leo_opt_ms=0.)
        decision_start = perf_counter()
        action = agent.select_action(env, workload, *rates, t=frame)
        _sync(device)
        decision_ms = (perf_counter() - decision_start) * 1000.
        _require(env.frame_count == frame and state_summary(env)['hash'] == before_hash,
                 'policy changed committed state during decision', where)
        _check_search(agent, action, workload, where)
        routes = _routes(env, workload, rates, action, where)
        committed = _commit(env, frame, workload, action, routes, before, observer, where)
        if hasattr(agent, 'committed_leo_by_bs'):
            agent.committed_leo_by_bs += committed['leo_users_by_bs']

        training_start = perf_counter() if native else None
        training_ms = 0.
        weight_before = current
        update = None
        shared_updates = 0
        per_bs_updates = [0] * cfg.I
        label_sha = None
        if native:
            lengths = [len(history) for history in agent.loss_history_per_bs]
            agent.train(frame)
            per_bs_updates = [len(history) - length for history, length in
                              zip(agent.loss_history_per_bs, lengths, strict=True)]
        elif learner is not None:
            corrected = action['search_record']['successful_moves'] > 0
            eligible = routes[-1]
            update_due = False
            if fast:
                previous = learner.available_labels
                update_due = learner.record_commit(frame, agent.state, action['b'], eligible,
                                                   corrected=corrected, verified=committed['true_dpp_accepted'],
                                                   in_pass=bool(case.pass_mask[frame]))
            elif committed['true_dpp_accepted'] and eligible.any():
                learner.record(frame, agent.state, action['b'], eligible, corrected=corrected)
                update_due = learner.ready(frame)
            if update_due:
                _sync(device)
                update_start = perf_counter()
                update = learner.update()
                _sync(device)
                training_ms = (perf_counter() - update_start) * 1000.
            if fast and learner.available_labels != previous:
                label_sha = step2.checksum({'frame': frame, 'state_hash': before_hash,
                                            'b': action['b'].tolist(), 'eligible': eligible.tolist(),
                                            'corrected': corrected, 'exogenous_hash': inputs['exogenous_hash']})
            shared_updates = int(update is not None)
        updates = shared_updates + sum(per_bs_updates)
        if updates:
            current = _parameter_hash(agent)
            _require(current != weight_before, 'training update did not change parameters', where)
        _sync(device)
        if native:
            training_ms = (perf_counter() - training_start) * 1000.
        row = {**inputs, **committed, **action.get('topk_diagnostics', {}),
               'scenario': case.scenario, 'arm': 'rf' if rf else 'legacy', 'method': method,
               'seed': case.seed, 'policy_seed': case.seed, 'frame': frame, 'state_hash': before_hash,
               'compute_device': str(device), 'candidate_count': agent.scored_candidates,
               'decision_ms': decision_ms, 'training_ms': training_ms,
               'scoring_ms': min(agent.scoring_seconds * 1000., decision_ms),
               'action': {key: action[key].tolist() for key in ('b', 'l', 'f_bs', 'f_sat')},
               'search_record': action['search_record'], 'candidate_audit': action['candidate_audit'],
               'fallback_selected': False, 'fallback_winner': None, 'fallback_score_tie': False,
               'solver_rounding_corrections': dict.fromkeys(RAW_LIMITS, 0),
               'solver_rounding_max_raw_excess': dict.fromkeys(RAW_LIMITS, 0.),
               'online_updates': updates, 'online_updates_shared': shared_updates,
               'online_updates_by_bs': per_bs_updates, 'online_update_frame': bool(updates),
               'online_adaptation_enabled': native or learner is not None,
               'replay_size': 0 if learner is None else len(learner.replay), 'online_update': update,
               'parameter_sha256_before': weight_before, 'parameter_sha256_after': current,
               'delta_t_before': delta_before, 'delta_t_after': float(agent.delta_t) if native else None}
        if fast:
            row.update(fastsd_label_sha256=label_sha, fastsd_available_labels=learner.available_labels)
        if measured is not None:
            other_ms = decision_ms - agent.forward_ms - sum(measured.values())
            _require(other_ms >= 0, 'profile components exceed decision time', where)
            row.update(measured, dnn_forward_ms=agent.forward_ms, other_ms=other_ms)
        elif profile:
            other_ms = decision_ms - agent.bs_opt_ms - agent.leo_opt_ms
            _require(other_ms >= 0, 'profile optimizer calls exceed decision time', where)
            row.update(bs_opt_ms=agent.bs_opt_ms, leo_opt_ms=agent.leo_opt_ms,
                       dnn_forward_ms=None if native else 0., other_ms=other_ms)
        if initial is not None:
            if frame == 0:
                row['initial_parameter_sha256'] = initial
            if frame + 1 == len(case.workloads):
                _require(current == _parameter_hash(agent), 'model changed outside a recorded update', where)
                row['final_parameter_sha256'] = current
        row['frame_elapsed_ms'] = (perf_counter() - started) * 1000.
        rows.append(row)
    return rows


def _verify_archive_freeze(rows, method, seed):
    where = ('S3 archive', seed, method)
    if method not in (step2.CLIMB, *FIXED):
        initial = rows[0].get('initial_parameter_sha256')
        final = rows[-1].get('final_parameter_sha256')
        _require(step2.is_sha(initial) and (final == initial or (len(rows) < 128 and final is None)),
                 'archived actor did not retain its frozen tensor hash', where)
        for row in rows:
            for field in ('parameter_sha256_before', 'parameter_sha256_after'):
                _require(row.get(field, initial) == initial, 'archived frame changed frozen tensors',
                         (*where, row['frame']))
    for row in rows:
        _require(row['online_updates'] == 0 and not row['online_update_frame']
                 and row['online_updates_by_bs'] == [0, 0, 0],
                 'archived RF trajectory contains training', (*where, row['frame']))


def replay_archive(case, method, rows):
    """Enrich a receipt-verified S3 prefix using only its recorded allocations.

    The caller checks the archive chunk and full checkpoint receipts before
    passing rows. Source action, scores, queues and timing remain verbatim.
    ``archive_method`` records the source's method string when it differs
    from the public treatment name. The input rows and archive are left intact.
    """
    return _replay_archive(case, method, rows, env_factory=make_env)


def _archive_comparison_value(value):
    """Match the scalar types of the JSON-decoded archive rows."""
    if isinstance(value, np.generic):
        return value.item()
    if type(value) is dict:
        return {key: _archive_comparison_value(item) for key, item in value.items()}
    if type(value) is list:
        return [_archive_comparison_value(item) for item in value]
    return value


def _replay_archive(case, method, rows, *, env_factory):
    cfg, _ = _configured(case, method, archive=True)
    job = (case.scenario, case.seed, method)
    _require(len(rows) == len(case.workloads), 'archive rows must cover the case prefix', job)
    _verify_archive_freeze(rows, method, case.seed)
    env = env_factory(cfg, case.seed)
    observer = _TaskDelayObserver()
    # Initialize the scorer's objective flags only. The native constructor
    # instantiates neural actors and resource solvers, which replay never uses.
    scorer = object.__new__(LDAAgent)
    scorer.cfg = cfg
    scorer._configure_paoi_ablation()
    enriched = []
    source_method = _S3_REPLAY_SOURCES.get(method, method)
    for frame, row in enumerate(rows):
        where = (*job, frame)
        _require((row['arm'], row['seed'], row['policy_seed'], row['method'], row['frame']) ==
                 ('rf', case.seed, case.seed, source_method, frame), 'archive job identity differs', where)
        workload, rates, inputs = _inputs(case, env, frame, where)
        before, before_hash = _state(env)
        action = {name: _matrix(row['action'][name], workload.shape, name, where)
                  for name in ('b', 'l', 'f_bs', 'f_sat')}
        routes = _routes(env, workload, rates, action, where)
        ground, leo, bs_time, sat_available, _, _ = routes
        _check_bs(cfg, action['f_bs'])
        _check_sat(cfg, action['f_sat'].reshape(1, -1), np.where(leo, workload, 0.).reshape(1, -1),
                   sat_available.reshape(1, -1))
        env.prepare_frame()
        action['G1'], action['details'] = scorer.calculate_objective(
            env, workload, action['l'], ground, leo, action['f_bs'], action['f_sat'],
            np.full(workload.shape, cfg.f_max_UE), bs_time, sat_available,
            old_bs_plan=env.current_old_bs_plan)
        committed = _commit(env, frame, workload, action, routes, before, observer, where)

        # Optional per-node backlog fields exist in M2, while Step 2 wrote
        # total/per-user backlog and the full separate queue matrices.
        tasks = {name: value for name, value in committed.items() if name.startswith('task_')}
        expected = {**inputs, 'state_hash': before_hash, **committed}
        for name in (*tasks, 'bs_backlog_mbit', 'sat_backlog_mbit'):
            if name not in row:
                expected.pop(name)
        for name, value in expected.items():
            observed = _archive_comparison_value(row.get(name, '<missing>'))
            difference = step2.first_difference(observed, _archive_comparison_value(value), name)
            if difference is not None:
                raise step2.ParityError(job, frame, difference)
        for name in ('decision_ms', 'training_ms', 'frame_elapsed_ms'):
            _require(math.isfinite(row[name]) and row[name] >= 0., f'invalid archived {name}', where)
        _require(type(row['candidate_count']) is int and row['candidate_count'] >= 1,
                 'invalid archived candidate count', where)
        original = deepcopy(row)
        original.update(tasks, scenario=case.scenario)
        if method != source_method:
            original.update(method=method, archive_method=source_method)
        enriched.append(original)
    return enriched
