"""Run one paired 3-by-10 trajectory with the production policies."""
from __future__ import annotations

import copy
from datetime import datetime, timedelta
import os
from pathlib import Path
import time

import numpy as np
import torch

from analysis.run_search_ablation import (
    hash_arrays, make_env, replay_channel, state_summary,
)
from analysis.search_ablation import AAgent, CAgent, local_decisions, parameter_summary
from core.agents.baselines import COBAgent, MTDAgent
from core.agents.lda_agent import LDAAgent
from utils.lyapunov import lyapunov_drift_from_states
from utils.objective import objective_coefficients
from utils.reproducibility import set_seed

GPU_UUID = 'GPU-9bd37703-4d1f-1565-6e12-6630229223e5'
DPP_ABS_TOLERANCE = 1e-12
PHYSICAL_REL_TOLERANCE = 1e-12
# Opt-in carried only by a copied per-case trajectory config.  The historical
# default remains the original absolute/roundoff acceptance.
TRAJECTORY_AUDIT_FIELD = 'dpp_roundoff_audit'
TRAJECTORY_AUDIT_MIXED = 'mixed_v1'
DPP_ROUNDOFF_UNITS = 8
DPP_MIXED_FLOOR = 1e-12
DPP_MIXED_RELATIVE = 1e-12


def route_projection(env, workload, rates, local=None):
    """Use the production RF feasibility rule before budget cache keying."""
    if local is None:
        local = local_decisions(env.cfg, workload)
    requires_offload = (local == 0) & (workload > 0)
    bs_ok, sat_ok = env.platform_route_feasibility(workload, *rates)
    if np.any(requires_offload & ~bs_ok & ~sat_ok):
        raise ValueError('nonlocal task has no available offload link within frame')
    return requires_offload & ~sat_ok, requires_offload & ~bs_ok


class _PlatformBudgetMixin:
    """Charge the actual feasible masks already used by the core evaluator."""

    def select_action(self, env, L_t, R_bs, R_sat, T_prop, t=0):
        self._forced_routes = None
        if self.cfg.channel_backend == 'spaceagent':
            R_bs, R_sat, T_prop = self._resolve_platform_rates(
                env, L_t, R_bs, R_sat, T_prop)
            self._forced_routes = route_projection(
                env, L_t, (R_bs, R_sat, T_prop))
        try:
            return super().select_action(env, L_t, R_bs, R_sat, T_prop, t=t)
        finally:
            self._forced_routes = None

    def _candidate_key(self, b, local):
        forced_routes = getattr(self, '_forced_routes', None)
        if forced_routes is not None:
            force_bs, force_sat = forced_routes
            b = np.where(force_bs, 1, np.where(force_sat, 0, b))
        return super()._candidate_key(b, local)


class _MeasureMixin:
    def calculate_objective(self, *args, **kwargs):
        result = super().calculate_objective(*args, **kwargs)
        self.scored_candidates = getattr(self, 'scored_candidates', 0) + 1
        return result

    def _evaluate_joint_candidates(self, *args, **kwargs):
        started = time.perf_counter()
        try:
            return super()._evaluate_joint_candidates(*args, **kwargs)
        finally:
            self.scoring_seconds += time.perf_counter() - started

    def _evaluate_fixed_action(self, *args, **kwargs):
        # The experimental config uses legacy old-BS service, whose fixed
        # scorer does not call the joint scorer.
        started = time.perf_counter()
        result = super()._evaluate_fixed_action(*args, **kwargs)
        self.scoring_seconds += time.perf_counter() - started
        return result

    scored_candidates = 0
    scoring_seconds = 0.0


class AuditedLDAAgent(_MeasureMixin, LDAAgent):
    pass


class AuditedAAgent(_PlatformBudgetMixin, _MeasureMixin, AAgent):
    pass


class AuditedCAgent(_PlatformBudgetMixin, _MeasureMixin, CAgent):
    pass


class AuditedCOB(_MeasureMixin, COBAgent):
    pass


class AuditedMTD(_MeasureMixin, MTDAgent):
    pass


METHODS = (
    'LDA_G1', 'LDA_trueDPP', 'A_G1_b16', 'A_trueDPP_interleave_b16',
    'C_trueDPP_b16', 'COB', 'MTD',
)
DNN_METHODS = frozenset(METHODS[:4])
TRUE_DPP_METHODS = frozenset(('LDA_trueDPP', 'A_trueDPP_interleave_b16', 'C_trueDPP_b16'))
BUDGET_METHODS = frozenset(('A_G1_b16', 'A_trueDPP_interleave_b16', 'C_trueDPP_b16'))
_AGENT_CLASSES = {
    'LDA_G1': AuditedLDAAgent,
    'LDA_trueDPP': AuditedLDAAgent,
    'A_G1_b16': AuditedAAgent,
    'A_trueDPP_interleave_b16': AuditedAAgent,
    'C_trueDPP_b16': AuditedCAgent,
    'COB': AuditedCOB,
    'MTD': AuditedMTD,
}


def assert_pinned_cuda(config):
    """Fail before constructing a neural policy without the host gate."""
    gate = os.environ.get('LDA_GPU_GATE_LOG')
    if (
        config.dnn_device not in ('cuda', 'cuda:0')
        or os.environ.get('CUDA_VISIBLE_DEVICES') != GPU_UUID
        or os.environ.get('LDA_EXPECTED_GPU_UUID') != GPU_UUID
        or not gate
        or not Path(gate).is_file()
        or f'Formal GPU gate: PASS - {GPU_UUID}' not in Path(gate).read_text()
    ):
        raise RuntimeError('DNN runs require an explicit cuda:0 and a passing pinned host GPU gate')
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('pinned RTX 4090 unavailable to PyTorch')
    properties = torch.cuda.get_device_properties(0)
    observed_uuid = str(properties.uuid).removeprefix('GPU-').lower()
    if properties.name != 'NVIDIA GeForce RTX 4090' or observed_uuid != GPU_UUID[4:]:
        raise RuntimeError(f'off-protocol GPU: {properties.name}, {observed_uuid}')


def hash_inputs(row):
    channels = row['channels']
    fields = [row['workload_bits'], channels['R_bs_bps'],
              channels['R_sat_bps'], channels['T_prop_s']]
    if 'T_bs_prop_s' in channels:
        fields.extend((channels['T_bs_prop_s'], [
            row['relay_tx_power_w'], row['reference_relay_tx_power_w'],
            int(row['pass_available']),
            datetime.fromisoformat(row['rf_timestamp'].replace('Z', '+00:00')).timestamp(),
        ]))
    return hash_arrays(*fields)


def prepare_inputs(env, workload, legacy_tape_entry=None):
    """Freeze the workload-finalized radio inputs before any policy runs."""
    if env.cfg.channel_backend == 'legacy' and legacy_tape_entry is not None:
        rates = replay_channel(env, legacy_tape_entry)
    else:
        rates = env.generate_channel_states()
    fields = {'workload_bits': workload.tolist()}
    if env.cfg.channel_backend == 'spaceagent':
        rates = env.finalize_platform_budget(workload)
        frame = env.current_platform_frame
        reference = frame['reference_relay_link']
        fields.update(
            pass_available=bool(reference['communication_available']),
            reference_relay_tx_power_w=float(reference['tx_power_w']),
            relay_tx_power_w=float(env.current_uavr_power),
            rf_timestamp=str(reference['timestamp']),
        )
    fields['channels'] = dict(zip(
        ('R_bs_bps', 'R_sat_bps', 'T_prop_s'), (array.tolist() for array in rates),
    ))
    if env.cfg.channel_backend == 'spaceagent':
        fields['channels']['T_bs_prop_s'] = env.current_platform_bs_delay.tolist()
    fields['exogenous_hash'] = hash_inputs(fields)
    return rates, fields


def exogenous_reference(cfg, workloads, seed, *, legacy_tape=None):
    """Generate an independent input-only episode without policy or queue updates."""
    env = make_env(copy.deepcopy(cfg), seed)
    saved_rng = np.random.get_state()
    np.random.seed(seed)
    try:
        reference = []
        for frame, workload in enumerate(workloads):
            _, inputs = prepare_inputs(
                env, workload, None if legacy_tape is None else legacy_tape[frame])
            reference.append(inputs)
            # Match the channel epoch and cache invalidation in env.step. RF
            # link geometry and workload-based power do not use queue state.
            env.frame_count += 1
            env.current_platform_frame = None
            env.current_platform_rates = None
            env._platform_budget_workload = None
        return reference
    finally:
        np.random.set_state(saved_rng)


def physical_metrics(cfg, action, sat_plan, previous_sat_ledger):
    """Validate per-node resource sums, retaining the unrounded values."""
    f_sat = np.asarray(action['f_sat'], dtype=float)
    f_bs = np.asarray(action['f_bs'], dtype=float)
    details = action['details']
    sat_model = sat_plan.get(
        'sat_resource_model', getattr(cfg, 'sat_resource_model', 'multi_sat_ledger'))

    # Legacy old BS processing uses the separate, full-rate old-work period.
    # The new-task solver's sum is checked independently for the remaining time.
    bs_old = np.where(np.any(details['l_proc_old_bs'] > 0, axis=1), cfg.f_max_BS, 0.0)
    bs_frequency = np.sum(f_bs, axis=1)
    bs_energy = np.asarray(details['e_bs_total'], dtype=float)

    if sat_model == 'single_sat_shared':
        current_sat_energy = (
            float(sat_plan.get('current_sat_old_energy', 0.0))
            + float(details['e_sat_new'])
        )
        current_sat_frequency = max(
            float(sat_plan.get('current_sat_old_frequency', 0.0)),
            float(np.sum(f_sat)),
        )
        current_sat_processed = (
            float(np.sum(sat_plan.get('current_sat_old_service', 0.0)))
            + float(np.sum(details['l_proc_sat']))
        )
        sat_energy = np.array(
            [*sat_plan.get('other_sat_energies', ()), current_sat_energy],
            dtype=float,
        )
        sat_frequency = np.array(
            [*sat_plan.get('other_sat_frequencies', ()), current_sat_frequency],
            dtype=float,
        )
        single_sat_capacity_bits = cfg.f_max_Sat * cfg.tau / cfg.phi
        quantities = {
            'sat_energy': (sat_energy, cfg.E_max_Sat),
            'sat_frequency': (sat_frequency, cfg.f_max_Sat),
            'sat_processed_bits': (
                np.array([current_sat_processed], dtype=float),
                single_sat_capacity_bits,
            ),
            'bs_frequency': (np.maximum(bs_frequency, bs_old), cfg.f_max_BS),
        }
    else:
        old_sat_frequency = []
        effective = min(cfg.f_max_Sat, (cfg.E_max_Sat / (cfg.kappa2 * cfg.tau)) ** (1 / 3))
        for remaining in previous_sat_ledger:
            total = float(np.sum(remaining))
            if total > 1e-9:
                served = min(total, effective * cfg.tau / cfg.phi)
                old_sat_frequency.append(cfg.phi * served / cfg.tau)
        sat_energy = np.array([*sat_plan['energies'], details['e_sat_new']], dtype=float)
        sat_frequency = np.array([*old_sat_frequency, np.sum(f_sat)], dtype=float)
        quantities = {
            'sat_energy': (sat_energy, cfg.E_max_Sat),
            'sat_frequency': (sat_frequency, cfg.f_max_Sat),
            'bs_frequency': (np.maximum(bs_frequency, bs_old), cfg.f_max_BS),
        }

    if any(not np.all(np.isfinite(values)) or np.any(values < 0) for values in
           (f_sat, f_bs, sat_energy, sat_frequency, bs_frequency, bs_energy)):
        raise RuntimeError('nonfinite or negative allocation, old service, or energy')
    result = {
        'bs_node_energy_j': bs_energy.tolist(),
        'bs_node_frequency_hz': bs_frequency.tolist(),
        'bs_old_node_frequency_hz': bs_old.tolist(),
        'sat_node_energy_j': sat_energy.tolist(),
        'sat_node_frequency_hz': sat_frequency.tolist(),
        'physical_violations': {
            name: int(np.count_nonzero(values > limit * (1.0 + PHYSICAL_REL_TOLERANCE)))
            for name, (values, limit) in quantities.items()
        },
        'physical_raw_excess': {
            name: max(0.0, float(values.max(initial=0.0)) - limit)
            for name, (values, limit) in quantities.items()
        },
    }
    if sat_model == 'single_sat_shared':
        result['sat_single_processed_mbit'] = float(current_sat_processed / 1e6)
        result['sat_single_old_energy_j'] = float(sat_plan.get('current_sat_old_energy', 0.0))
        result['sat_single_new_energy_j'] = float(details['e_sat_new'])
        result['sat_single_occupied_s'] = float(sat_plan.get('occupied', 0.0))
    return result


def _finite_terms(*terms):
    values = [float(term) for term in terms]
    if not all(np.isfinite(value) for value in values):
        raise RuntimeError('true_dpp audit produced a nonfinite score operand')
    return values


def mixed_tolerance_bounds(analytic_drift, analytic_penalty,
                           replayed_drift, replayed_penalty):
    """Return the stable operation scale and the revised mixed tolerance."""
    analytic_drift, analytic_penalty, replayed_drift, replayed_penalty = _finite_terms(
        analytic_drift, analytic_penalty, replayed_drift, replayed_penalty)
    scale = max(1.0, abs(analytic_drift) + abs(analytic_penalty),
                abs(replayed_drift) + abs(replayed_penalty))
    tolerance = max(DPP_MIXED_FLOOR, DPP_MIXED_RELATIVE * scale)
    if not np.isfinite(scale) or scale < 1.0 or not np.isfinite(tolerance):
        raise RuntimeError('true_dpp mixed tolerance is not finite and positive')
    return float(scale), float(tolerance)


def roundoff_envelope(predicted_state_effect, analytic_drift, analytic_penalty,
                      replayed_drift, replayed_penalty, *,
                      units=DPP_ROUNDOFF_UNITS, epsilon=np.finfo(float).eps):
    """Bound the replayed-minus-analytic difference on operation magnitudes.

    The analytic and replayed scores each add a large Lyapunov drift and a large
    weighted PAoI term that cancel.  The four summand magnitudes, not the small
    residual, therefore set the float64 operation error.  ``8`` independently
    rounded terms is the deliberately conservative prior bound.
    """
    predicted_state_effect, analytic_drift, analytic_penalty, replayed_drift, replayed_penalty = (
        _finite_terms(predicted_state_effect, analytic_drift, analytic_penalty,
                      replayed_drift, replayed_penalty))
    magnitudes = (abs(analytic_drift) + abs(analytic_penalty)
                  + abs(replayed_drift) + abs(replayed_penalty))
    envelope = abs(predicted_state_effect) + units * epsilon * magnitudes
    if (not np.isfinite(magnitudes) or magnitudes < 0.0
            or not np.isfinite(envelope) or envelope < 0.0):
        raise RuntimeError('true_dpp operation envelope is not finite and nonnegative')
    return float(envelope), float(magnitudes)


def score_replay_accepted(result):
    """Use the aggregate witness when present, otherwise the historical gate."""
    accepted = result.get('true_dpp_accepted')
    if accepted is None:
        return bool(result.get('true_dpp_absolute_tolerance_met') is True
                    and result.get('true_dpp_within_roundoff') is True)
    return bool(accepted)


def score_replay(env, before, action):
    """Recompute the score from queues actually committed by env.step."""
    after = (env.Q_bs, env.Q_sat, env.E_BS)
    details = action['details']
    weights = objective_coefficients(
        env.cfg, include_paoi=details.get('upper_paoi_enabled', True))
    weight_kwargs = {'queue_weight': weights['queue'], 'energy_weight': weights['energy']}
    drift = lyapunov_drift_from_states(*before, *after, **weight_kwargs)
    task_count = env.cfg.I * env.cfg.J
    cost_sum = float(env.history['Cost'][-1]) * task_count
    posterior = drift + weights['paoi'] * cost_sum
    active = float(action['G1'])
    analytic = float(details['true_dpp'])
    linear = float(details['G1_linear'])
    true_mode = details['upper_objective_mode'] == 'true_dpp'
    if (not np.all(np.isfinite((posterior, active, analytic, linear)))
            or active != (analytic if true_mode else linear)):
        raise RuntimeError('nonfinite score or executed action does not use the configured objective')

    result = {
        'G1': linear, 'active_score': active, 'upper_objective_mode': details['upper_objective_mode'],
        'true_dpp_analytic': analytic, 'true_dpp_posterior': posterior,
        'true_dpp_signed_error': (analytic - posterior) if true_mode else None,
        'true_dpp_abs_error': abs(analytic - posterior) if true_mode else None,
        'true_dpp_roundoff_bound': None, 'true_dpp_within_roundoff': None,
        'true_dpp_absolute_tolerance_met': None,
    }
    if true_mode:
        absolute_error = abs(analytic - posterior)
        result['true_dpp_absolute_tolerance_met'] = absolute_error <= DPP_ABS_TOLERANCE
        # This exposes, without changing the absolute check, the discrepancy
        # due solely to adding precomputed deltas rather than the environment's
        # operation order (including separate summation of old satellite debt).
        deltas = [details[key] for key in ('queue_delta_bs', 'queue_delta_sat', 'energy_delta_bs')]
        predicted = [np.maximum(0, q + delta) for q, delta in zip(before, deltas)]
        epsilon = np.finfo(float).eps
        queue_scales = [max(float(np.max(np.abs(q))), float(np.max(np.abs(d))),
                            float(np.max(np.abs(actual))), 1.0)
                        for q, d, actual in zip(before, deltas, after)]
        # Absolute roundoff at small post-queues depends on the large terms
        # used in update arithmetic, not on the residual itself.
        queue_scales[0] = max(queue_scales[0], float(np.max(details['l_proc_bs'])))
        queue_scales[1] = max(queue_scales[1], float(np.max(details['l_proc_sat'])))
        queue_scales[2] = max(queue_scales[2], env.cfg.E_max_BS)
        state_limits = [(16 + 4 * len(env.sat_ledger)) * epsilon * scale
                        for scale in queue_scales]
        state_drift = [float(np.max(np.abs(pred - actual)))
                       for pred, actual in zip(predicted, after)]
        state_consistent = all(
            drift <= limit for drift, limit in zip(state_drift, state_limits))
        state_effect = abs(lyapunov_drift_from_states(*predicted, *after, **weight_kwargs))
        inherited_bound = state_effect + 16 * epsilon * max(1., abs(active), abs(posterior))
        mixed_mode = getattr(env.cfg, TRAJECTORY_AUDIT_FIELD, None) == TRAJECTORY_AUDIT_MIXED
        if not mixed_mode:
            result['true_dpp_roundoff_bound'] = inherited_bound
            result['true_dpp_within_roundoff'] = bool(
                state_consistent and absolute_error <= inherited_bound)
            result['true_dpp_accepted'] = bool(
                result['true_dpp_absolute_tolerance_met']
                and result['true_dpp_within_roundoff'])
            return result

        analytic_drift = lyapunov_drift_from_states(*before, *predicted, **weight_kwargs)
        replayed_drift = lyapunov_drift_from_states(*before, *after, **weight_kwargs)
        analytic_penalty = float(details['objective_terms']['paoi_weighted'])
        replayed_penalty = weights['paoi'] * cost_sum
        envelope, magnitudes = roundoff_envelope(
            state_effect, analytic_drift, analytic_penalty,
            replayed_drift, replayed_penalty, units=DPP_ROUNDOFF_UNITS, epsilon=epsilon)
        scale, mixed_tolerance = mixed_tolerance_bounds(
            analytic_drift, analytic_penalty, replayed_drift, replayed_penalty)
        within_roundoff = bool(state_consistent and absolute_error <= envelope)
        mixed_met = bool(absolute_error <= mixed_tolerance)
        net_scale = max(1.0, abs(analytic), abs(posterior))
        result['true_dpp_inherited_roundoff_bound'] = inherited_bound
        result['true_dpp_roundoff_bound'] = envelope
        result['true_dpp_within_roundoff'] = within_roundoff
        result['true_dpp_state_consistent'] = bool(state_consistent)
        result['true_dpp_mixed_tolerance'] = mixed_tolerance
        result['true_dpp_mixed_tolerance_met'] = mixed_met
        result['true_dpp_accepted'] = bool(
            state_consistent and within_roundoff and mixed_met)
        result['true_dpp_operation_roundoff'] = {
            'units': DPP_ROUNDOFF_UNITS, 'epsilon': float(epsilon),
            'absolute_error': absolute_error, 'scale': scale,
            'mixed_tolerance': mixed_tolerance,
            'net_scale': float(net_scale),
            'absolute_error_over_scale': absolute_error / scale,
            'absolute_error_over_net_scale': absolute_error / net_scale,
            'analytic_drift': float(analytic_drift),
            'analytic_penalty': float(analytic_penalty),
            'replayed_drift': float(replayed_drift),
            'replayed_penalty': float(replayed_penalty),
            'predicted_state_effect': float(state_effect),
            'magnitudes': magnitudes, 'bound': envelope,
            'state_consistent': bool(state_consistent),
            'state_drift': state_drift, 'state_limits': state_limits,
        }
    return result


def _fallback_attribution(action):
    audit = action.get('candidate_audit') or {}
    if not audit.get('baseline_selected', False):
        return False, None, False
    cob, mtd = audit.get('COB_G1'), audit.get('MTD_G1')
    choices = [(score, name) for score, name in ((cob, 'COB'), (mtd, 'MTD'))
               if score is not None]
    if not choices:
        raise RuntimeError('fallback recorded with no evaluated baseline')
    score, name = min(choices, key=lambda pair: pair[0])
    if score != action['G1']:
        raise RuntimeError('chosen score disagrees with fallback audit')
    # Both production searches consider COB before MTD on an exact score tie.
    return True, name, cob is not None and cob == mtd


def execute_trajectory(arm, seed, method, config, workloads, pass_mask=None, *,
                       legacy_tape=None, coordinate_proposal_order=None):
    """Run a cold-start policy and return exactly one raw row per input frame."""
    cfg = copy.deepcopy(config)
    cls = _AGENT_CLASSES[method]
    cfg.sim_frames = len(workloads)
    uses_dnn = method in DNN_METHODS
    if uses_dnn:
        assert_pinned_cuda(cfg)
        torch.use_deterministic_algorithms(True)
    else:
        cfg.dnn_device = 'cpu'
    cfg.upper_objective_mode = 'true_dpp' if method in TRUE_DPP_METHODS else 'linear'
    if coordinate_proposal_order is None:
        coordinate_proposal_order = (
            'interleaved' if method in ('LDA_trueDPP', 'A_trueDPP_interleave_b16') else 'sequential')
    if coordinate_proposal_order not in ('sequential', 'interleaved'):
        raise ValueError(f'invalid coordinate proposal order: {coordinate_proposal_order!r}')
    cfg.coordinate_proposal_order = coordinate_proposal_order
    if method in BUDGET_METHODS:
        cfg.eval_budget = 16
    if pass_mask is not None and len(pass_mask) != len(workloads):
        raise ValueError('pass window mask and workload lengths differ')

    set_seed(seed, use_cuda=uses_dnn)
    env = make_env(cfg, seed)
    agent = cls(cfg)
    np.random.seed(seed)
    initial_parameter_hash = getattr(agent, 'parameter_summary', {})
    if uses_dnn and not initial_parameter_hash:
        initial_parameter_hash = parameter_summary(agent)
    legacy_rng = np.random.get_state()
    records = []
    for frame, workload in enumerate(workloads):
        frame_started = time.perf_counter()
        if cfg.channel_backend == 'legacy':
            np.random.set_state(legacy_rng)
        rates, input_fields = prepare_inputs(
            env, workload, None if legacy_tape is None else legacy_tape[frame])
        if cfg.channel_backend == 'legacy':
            legacy_rng = np.random.get_state()
        if pass_mask is not None:
            timestamp = datetime.fromisoformat(input_fields['rf_timestamp'].replace('Z', '+00:00'))
            if (input_fields['pass_available'] != bool(pass_mask[frame]) or
                    input_fields['reference_relay_tx_power_w'] != 10.0 or
                    timestamp != env._space_start + timedelta(seconds=frame * cfg.tau)):
                raise RuntimeError(f'RF reference clock, relay power, or pass mask differed at {frame}')

        before = tuple(queue.copy() for queue in (env.Q_bs, env.Q_sat, env.E_BS))
        before_hash = state_summary(env)['hash']
        delta_before = float(agent.delta_t) if uses_dnn else None
        agent.scored_candidates, agent.scoring_seconds = 0, 0.0
        if uses_dnn:
            torch.cuda.synchronize(0)
        started = time.perf_counter()
        action = agent.select_action(env, workload, *rates, t=frame)
        if uses_dnn:
            torch.cuda.synchronize(0)
        decision_seconds = time.perf_counter() - started
        scores = agent.scored_candidates
        search_record = action.get('search_record')
        if scores < 1 or (search_record is not None and scores != search_record['used']):
            raise RuntimeError('candidate count differs from budget accounting')
        fallback_selected, fallback_winner, fallback_tie = _fallback_attribution(action)

        previous_sat_ledger = env.sat_ledger
        sat_plan = env.prepare_frame()
        env.step(action, workload)
        resource = physical_metrics(cfg, action, sat_plan, previous_sat_ledger)
        score = score_replay(env, before, action)
        after_hash = state_summary(env)['hash']

        training_seconds = 0.0
        updates_by_bs = [0] * cfg.I
        if uses_dnn:
            history_lengths = [len(losses) for losses in agent.loss_history_per_bs]
            started = time.perf_counter()
            agent.train(frame)
            torch.cuda.synchronize(0)
            training_seconds = time.perf_counter() - started
            updates_by_bs = [len(losses) - previous for losses, previous in
                             zip(agent.loss_history_per_bs, history_lengths)]
        delta_after = float(agent.delta_t) if uses_dnn else None
        sec = min(agent.scoring_seconds, decision_seconds)
        b, local = np.asarray(action['b']), np.asarray(action['l'])
        leo_by_bs = np.sum((local == 0) & (b == 0), axis=1)
        q_total = env.Q_bs + env.Q_sat
        if not np.all(np.isfinite(q_total)) or not np.all(np.isfinite(env.E_BS)):
            raise RuntimeError('nonfinite queue after transition')
        row = {
            **input_fields, **resource, **score,
            'arm': arm, 'seed': seed, 'policy_seed': seed, 'method': method, 'frame': frame,
            'state_hash': before_hash, 'after_state_hash': after_hash,
            'compute_device': str(agent.device) if uses_dnn else 'cpu',
            'cost_mean_seconds': float(env.history['Cost'][-1]),
            'backlog_total_mbit': float(np.sum(q_total) / 1e6),
            'backlog_per_user_mbit': float(np.mean(q_total) / 1e6),
            'bs_virtual_queue_j': env.E_BS.tolist(),
            'leo_users': int(leo_by_bs.sum()), 'leo_users_by_bs': leo_by_bs.tolist(),
            'local_users': int((local == 1).sum()), 'candidate_count': scores,
            'decision_ms': decision_seconds * 1000.0, 'scoring_ms': sec * 1000.0,
            'training_ms': training_seconds * 1000.0,
            'online_updates': int(sum(updates_by_bs)), 'online_updates_by_bs': updates_by_bs,
            'online_update_frame': bool(any(updates_by_bs)),
            'delta_t_before': delta_before, 'delta_t_after': delta_after,
            'fallback_selected': fallback_selected, 'fallback_winner': fallback_winner,
            'fallback_score_tie': fallback_tie, 'candidate_audit': action.get('candidate_audit'),
            'search_record': search_record,
            'action': {key: np.asarray(action[key]).tolist() for key in
                       ('b', 'l', 'f_bs', 'f_sat')},
            'after': {
                'Q_bs_bits': env.Q_bs.tolist(), 'Q_sat_bits': env.Q_sat.tolist(),
                'E_BS_j': env.E_BS.tolist(),
            },
        }
        if frame == 0 and uses_dnn:
            row['initial_parameter_sha256'] = initial_parameter_hash['hash']
        row['frame_elapsed_ms'] = (time.perf_counter() - frame_started) * 1000.0
        records.append(row)
    return records
