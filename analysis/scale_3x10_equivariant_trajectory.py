"""Frozen shared-actor trajectories using the existing 3×10 solver and channel tapes."""
from __future__ import annotations

import copy
from contextlib import nullcontext
from datetime import datetime, timedelta
from pathlib import Path
import time

import numpy as np
import torch

from analysis.run_search_ablation import make_env, state_summary
from analysis.scale_3x10_pretrained_trajectory import dnn_base_diagnostics, timed_optimizers
from analysis.scale_3x10_trajectory import (
    AuditedAAgent, _fallback_attribution, assert_pinned_cuda, physical_metrics,
    prepare_inputs, route_projection, score_replay,
)
from analysis.search_ablation import canonical_b, local_decisions, parameter_summary
from core.models.dnn_model import get_input_vector
from core.optimizers.bs_optimizer import BS_Optimizer
from core.optimizers.leo_optimizer import LEO_Optimizer
from utils.reproducibility import set_seed


DNN_ONLY_B1 = 'A_equiv_dnn_only_b1'
FROZEN_B8 = 'A_equiv_frozen_b8'
FROZEN_B16 = 'A_equiv_frozen_b16'
FROZEN_B16_NOFB = 'A_equiv_frozen_b16_nofb'
BUDGETS = {DNN_ONLY_B1: 1, FROZEN_B8: 8, FROZEN_B16: 16, FROZEN_B16_NOFB: 16}
METHODS = tuple(BUDGETS)
WITHOUT_FALLBACK = (DNN_ONLY_B1, FROZEN_B16_NOFB)
PROFILE_METHODS = (DNN_ONLY_B1, FROZEN_B8, FROZEN_B16)
LIMIT_NAMES = ('bs_frequency', 'sat_frequency', 'sat_energy')
# The existing primal-recovery feasibility predicate permits this relative slack.
SOLVER_FEASIBILITY_RTOL = 1e-10


def _disabled_fallback_audit(best):
    return {
        'original_G1': float(best['G1']),
        'COB_G1': None, 'MTD_G1': None, 'baseline_improvement': None,
        'baseline_selected': False, 'evaluated': [],
    }


def _nominal_cap_scale(values, limit, name, corrections, excess):
    """Clip only the optimizer's numerical tolerance before candidate scoring."""
    if not np.all(np.isfinite(values)):
        raise RuntimeError(f'resource solver returned nonfinite {name}')
    over = values > limit
    if not np.any(over):
        return np.ones_like(values)
    rounding = 8 * np.finfo(float).eps
    if np.any(values > limit * (1 + SOLVER_FEASIBILITY_RTOL + rounding)):
        raise RuntimeError(f'{name} exceeds the original solver tolerance: {values.max():.17g}')
    corrections[name] += int(np.count_nonzero(over))
    excess[name] = max(excess[name], float(values.max() - limit))
    scale = np.ones_like(values)
    scale[over] = limit * (1 - rounding) / values[over]
    return scale


def cap_bs_frequencies(cfg, frequencies, corrections, excess):
    by_station = frequencies.reshape(len(frequencies), cfg.I, cfg.J)
    scale = _nominal_cap_scale(by_station.sum(axis=-1), cfg.f_max_BS,
                               'bs_frequency', corrections, excess)
    return (by_station * scale[..., None]).reshape(frequencies.shape)


def cap_sat_frequencies(cfg, frequencies, workload, available, corrections, excess):
    # Measure both pre-projection quantities against the same physical formula
    # used by calculate_objective. Reducing frequency cannot increase service.
    served = np.minimum(workload, frequencies * available / cfg.phi)
    energy = np.sum(cfg.kappa2 * cfg.phi * frequencies ** 2 * served, axis=-1)
    energy_scale = _nominal_cap_scale(energy, cfg.E_max_Sat, 'sat_energy', corrections, excess)
    frequency_scale = _nominal_cap_scale(frequencies.sum(axis=-1), cfg.f_max_Sat,
                                         'sat_frequency', corrections, excess)
    scale = np.minimum(np.sqrt(energy_scale), frequency_scale)
    return frequencies * scale[:, None]


class EquivariantAAgent(AuditedAAgent):
    """Use one shared actor with the audited A search and fixed inference weights."""

    def __init__(self, cfg):
        from core.models.equivariant_actor import EquivariantOffloadingActor

        assert_pinned_cuda(cfg)
        if cfg.online_training_enabled:
            raise ValueError('the equivariant trajectory requires a frozen actor')
        self.cfg = cfg
        self.device = torch.device('cuda:0')
        self.actors = EquivariantOffloadingActor(
            num_bs=cfg.I, num_users=cfg.J, hidden_dim=64,
        ).to(self.device)
        weights = torch.load(cfg.search_pretrain_path, map_location='cpu', weights_only=True)
        self.actors.load_state_dict(weights, strict=True)
        self.actors.eval()
        self.actors.requires_grad_(False)
        self.bs_opt = BS_Optimizer(cfg)
        self.leo_opt = LEO_Optimizer(cfg)
        self._configure_paoi_ablation()
        self.delta_t = cfg.delta_init
        self._solve_bs = self.bs_opt.optimize_multi_candidate
        self._solve_leo = self.leo_opt.optimize_multi_candidate
        self.bs_opt.optimize_multi_candidate = self._capped_bs
        self.leo_opt.optimize_multi_candidate = self._capped_leo

    def _capped_bs(self, *args, **kwargs):
        frequencies = self._solve_bs(*args, **kwargs)
        return cap_bs_frequencies(self.cfg, frequencies, self.limit_corrections, self.limit_excess)

    def _capped_leo(self, workload, queue, available):
        frequencies = self._solve_leo(workload, queue, available)
        return cap_sat_frequencies(self.cfg, frequencies, workload, available,
                                   self.limit_corrections, self.limit_excess)

    def _dnn_probabilities(self, env, L_t, R_bs, R_sat, T_prop):
        state = get_input_vector(
            L_t, env.Q_bs, env.Q_sat, env.E_BS, env.T_BS_left_prev,
            R_bs, R_sat, T_prop=T_prop, tau=self.cfg.tau,
        )
        # The legacy feature builder repeats the same global vector for all BSs.
        with torch.inference_mode():
            logits = self.actors(state[:1].to(self.device))
            probabilities = torch.sigmoid(logits)[0].cpu().numpy()
        self.base_probabilities = probabilities
        self.base_forced_routes = self._forced_routes
        return state, probabilities

    def _begin_frame(self, budget):
        super()._begin_frame(budget)
        if not self.cfg.include_baseline_candidates:
            self.reserved = 0
            self.search_limit = self.budget

    def _apply_fallback(self, env, L_t, R_bs, R_sat, T_prop, l_mat, cache, best):
        if self.cfg.include_baseline_candidates:
            return super()._apply_fallback(
                env, L_t, R_bs, R_sat, T_prop, l_mat, cache, best)
        return best, _disabled_fallback_audit(best)

    def select_action(self, env, L_t, R_bs, R_sat, T_prop, t=0):
        if self.cfg.eval_budget != 1:
            return super().select_action(env, L_t, R_bs, R_sat, T_prop, t=t)

        self._forced_routes = None
        if self.cfg.channel_backend == 'spaceagent':
            R_bs, R_sat, T_prop = self._resolve_platform_rates(env, L_t, R_bs, R_sat, T_prop)
            self._forced_routes = route_projection(env, L_t, (R_bs, R_sat, T_prop))
        try:
            return self._select_direct_action(env, L_t, R_bs, R_sat, T_prop)
        finally:
            self._forced_routes = None

    def _select_direct_action(self, env, workload, R_bs, R_sat, T_prop):
        self._begin_frame(1)
        started = time.perf_counter()
        self._decision_started = started
        env.prepare_frame()
        local = local_decisions(self.cfg, workload)
        after_state = time.perf_counter()
        _, probabilities = self._dnn_probabilities(env, workload, R_bs, R_sat, T_prop)
        after_network = time.perf_counter()
        base = canonical_b(probabilities >= 0.5, local)
        after_base = time.perf_counter()
        cache = {}
        # The audited scorer applies the same RF feasibility projection as search.
        best = self._evaluate_joint_candidates(
            env, workload, R_bs, R_sat, T_prop, local, [base], solution_cache=cache,
            phase='direct')
        after_scoring = time.perf_counter()
        audit = _disabled_fallback_audit(best)
        best['candidate_audit'] = audit
        timing = {
            'state': after_state - started,
            'network': after_network - after_state,
            'candidates': after_base - after_network,
            'scoring': after_scoring - after_base,
            'total': after_scoring - started,
        }
        extra = {
            'candidate_counts': [1] * self.cfg.I, 'candidate_caps': [1] * self.cfg.I,
            'valid_bits_per_bs': np.sum(local == 0, axis=1).tolist(),
            'raw_candidates': 1, 'initial_G1': float(best['G1']),
            'direct_used': self.phase_used['direct'],
            'rounds': 0, 'stop_reason': 'direct_prediction', 'fallback': audit,
        }
        return self._finish_action(best, workload, probabilities, timing, extra, cache)


def projected_base_diagnostics(probabilities, selected_b, local, forced_routes):
    """Distinguish the raw prediction from its physically legal RF projection."""
    raw = canonical_b(np.asarray(probabilities) >= 0.5, local)
    if forced_routes is not None:
        force_bs, force_sat = forced_routes
        raw = np.where(force_bs, 1, np.where(force_sat, 0, raw))
    base = canonical_b(raw, local)
    final_b = canonical_b(selected_b, local)
    agreement = base == final_b
    leo_by_bs = np.sum((np.asarray(local) == 0) & (base == 0), axis=1)
    return {
        'dnn_projected_base_b': base.tolist(),
        'dnn_projected_base_leo_users': int(leo_by_bs.sum()),
        'dnn_projected_base_leo_by_bs': leo_by_bs.tolist(),
        'dnn_projected_base_bit_agreement': float(np.mean(agreement)),
        'dnn_projected_base_action_selected': bool(np.all(agreement)),
    }


def _make_config(config, method, frames, checkpoint, profile):
    if method not in METHODS:
        raise ValueError(f'unknown equivariant method: {method}')
    if checkpoint is None or not Path(checkpoint).is_file():
        raise ValueError(f'{method} requires a saved equivariant checkpoint')
    cfg = copy.deepcopy(config)
    cfg.sim_frames = frames
    cfg.upper_objective_mode = 'true_dpp'
    cfg.coordinate_proposal_order = 'interleaved'
    cfg.online_training_enabled = False
    cfg.delta_init = 0.5
    cfg.eval_budget = BUDGETS[method]
    cfg.search_pretrain_path = str(Path(checkpoint).resolve())
    cfg.include_baseline_candidates = method not in WITHOUT_FALLBACK
    cfg.audit_baseline_candidates = cfg.include_baseline_candidates
    if (profile and (method not in PROFILE_METHODS or cfg.channel_backend != 'legacy'
                     or cfg.old_bs_policy != 'legacy')):
        raise ValueError('profiling requires a specified equivariant legacy trajectory')
    return cfg


def run_trajectory(arm, seed, method, cfg, workloads, pass_mask=None, *,
                   legacy_tape=None, checkpoint=None, profile=False, expected_hashes=None):
    """Replay one frozen policy and verify physics, budgets, and immutable inputs."""
    frames = len(workloads)
    if frames < 1:
        raise ValueError('a trajectory must contain at least one frame')
    if any(values is not None and len(values) != frames
           for values in (pass_mask, legacy_tape, expected_hashes)):
        raise ValueError('workload, pass mask, tape and expected hashes must align')
    cfg = _make_config(cfg, method, frames, checkpoint, profile)
    if (cfg.channel_backend == 'spaceagent') != (pass_mask is not None):
        raise ValueError('a frozen pass mask is required for the RF arm only')
    assert_pinned_cuda(cfg)
    torch.use_deterministic_algorithms(True)
    set_seed(seed, use_cuda=True)
    env = make_env(cfg, seed)
    agent = EquivariantAAgent(cfg)
    initial_parameters = parameter_summary(agent)['hash']
    np.random.seed(seed)
    legacy_rng = np.random.get_state()

    records = []
    with (timed_optimizers(agent) if profile else nullcontext()) as components:
        for frame, workload in enumerate(workloads):
            frame_started = time.perf_counter()
            where = arm, seed, method, frame
            if cfg.channel_backend == 'legacy':
                np.random.set_state(legacy_rng)
            rates, inputs = prepare_inputs(
                env, workload, None if legacy_tape is None else legacy_tape[frame])
            if cfg.channel_backend == 'legacy':
                legacy_rng = np.random.get_state()
            if expected_hashes is not None and inputs['exogenous_hash'] != expected_hashes[frame]:
                raise RuntimeError(f'exogenous hash mismatch against reference: {where}')
            if pass_mask is not None:
                timestamp = datetime.fromisoformat(inputs['rf_timestamp'].replace('Z', '+00:00'))
                if (inputs['pass_available'] != bool(pass_mask[frame]) or
                        inputs['reference_relay_tx_power_w'] != 10.0 or
                        timestamp != env._space_start + timedelta(seconds=frame * cfg.tau)):
                    raise RuntimeError(f'RF reference clock, relay power, or pass mask differed: {where}')

            before = tuple(queue.copy() for queue in (env.Q_bs, env.Q_sat, env.E_BS))
            before_hash = state_summary(env)['hash']
            delta_before = float(agent.delta_t)
            agent.scored_candidates, agent.scoring_seconds = 0, 0.0
            agent.limit_corrections = dict.fromkeys(LIMIT_NAMES, 0)
            agent.limit_excess = dict.fromkeys(LIMIT_NAMES, 0.0)
            if components is not None:
                components.update(bs_opt_ms=0.0, leo_opt_ms=0.0)
            torch.cuda.synchronize(0)
            started = time.perf_counter()
            action = agent.select_action(env, workload, *rates, t=frame)
            torch.cuda.synchronize(0)
            decision_ms = (time.perf_counter() - started) * 1000.0
            search_record = action['search_record']
            scores = agent.scored_candidates
            if scores != search_record['used'] or not 1 <= scores <= cfg.eval_budget:
                raise RuntimeError(f'candidate count differs from budget accounting: {where}')
            fallback_selected, fallback_winner, fallback_tie = _fallback_attribution(action)
            if not cfg.include_baseline_candidates and (
                    fallback_selected or search_record['reserved_fallback'] != 0
                    or search_record['fallback_used'] != 0
                    or search_record['search_limit'] != cfg.eval_budget
                    or action['candidate_audit']['evaluated']):
                raise RuntimeError(f'fallback affected its disabled treatment: {where}')

            b, local = np.asarray(action['b']), np.asarray(action['l'])
            if not np.all(np.isfinite(agent.base_probabilities)):
                raise RuntimeError(f'nonfinite base-action probabilities: {where}')
            raw_diagnostics = dnn_base_diagnostics(agent.base_probabilities, b, local)
            projected = projected_base_diagnostics(
                agent.base_probabilities, b, local, agent.base_forced_routes)
            if method == DNN_ONLY_B1 and (
                    scores != 1 or search_record['rounds'] != 0
                    or search_record['direct_used'] != 1 or search_record['search_used'] != 0
                    or not projected['dnn_projected_base_action_selected']):
                raise RuntimeError(f'b=1 did not execute exactly the projected base: {where}')

            previous_sat_ledger = env.sat_ledger
            sat_plan = env.prepare_frame()
            env.step(action, workload)
            resource = physical_metrics(cfg, action, sat_plan, previous_sat_ledger)
            score = score_replay(env, before, action)
            if any(resource['physical_violations'].values()):
                raise RuntimeError(f'physical allocation limit exceeded: {where}: {resource}')
            if not (score['true_dpp_absolute_tolerance_met'] and score['true_dpp_within_roundoff']):
                raise RuntimeError(f'true_dpp replay failed: {where}, error={score["true_dpp_abs_error"]}')
            delta_after = float(agent.delta_t)
            if (delta_before, delta_after) != (0.5, 0.5):
                raise RuntimeError(f'frozen exploration radius changed: {where}')
            leo_by_bs = np.sum((local == 0) & (b == 0), axis=1)
            q_total = env.Q_bs + env.Q_sat
            if not np.all(np.isfinite(q_total)) or not np.all(np.isfinite(env.E_BS)):
                raise RuntimeError(f'nonfinite queue after transition: {where}')
            row = {
                **inputs, **resource, **score, **raw_diagnostics, **projected,
                'solver_rounding_corrections': agent.limit_corrections,
                'solver_rounding_max_raw_excess': agent.limit_excess,
                'arm': arm, 'seed': seed, 'policy_seed': seed, 'method': method, 'frame': frame,
                'state_hash': before_hash, 'after_state_hash': state_summary(env)['hash'],
                'compute_device': str(agent.device),
                'cost_mean_seconds': float(env.history['Cost'][-1]),
                'backlog_total_mbit': float(np.sum(q_total) / 1e6),
                'backlog_per_user_mbit': float(np.mean(q_total) / 1e6),
                'bs_virtual_queue_j': env.E_BS.tolist(),
                'leo_users': int(leo_by_bs.sum()), 'leo_users_by_bs': leo_by_bs.tolist(),
                'local_users': int((local == 1).sum()), 'candidate_count': scores,
                'decision_ms': decision_ms,
                'scoring_ms': min(agent.scoring_seconds * 1000.0, decision_ms),
                'training_ms': 0.0, 'online_updates': 0, 'online_updates_by_bs': [0] * cfg.I,
                'online_update_frame': False, 'delta_t_before': delta_before,
                'delta_t_after': delta_after, 'fallback_selected': fallback_selected,
                'fallback_winner': fallback_winner, 'fallback_score_tie': fallback_tie,
                'candidate_audit': action['candidate_audit'], 'search_record': search_record,
                'action': {key: np.asarray(action[key]).tolist() for key in ('b', 'l', 'f_bs', 'f_sat')},
                'after': {'Q_bs_bits': env.Q_bs.tolist(), 'Q_sat_bits': env.Q_sat.tolist(),
                          'E_BS_j': env.E_BS.tolist()},
            }
            if components is not None:
                dnn_ms = search_record['timing_seconds']['network'] * 1000.0
                other_ms = decision_ms - dnn_ms - sum(components.values())
                if other_ms < 0:
                    raise RuntimeError(f'profile components exceed full decision time: {where}')
                row.update(components, dnn_forward_ms=dnn_ms, other_ms=other_ms)
            if frame == 0:
                row['initial_parameter_sha256'] = initial_parameters
            row['frame_elapsed_ms'] = (time.perf_counter() - frame_started) * 1000.0
            records.append(row)

    final_parameters = parameter_summary(agent)['hash']
    if final_parameters != initial_parameters:
        raise RuntimeError(f'frozen equivariant weights changed: {arm}, {seed}, {method}')
    records[-1]['final_parameter_sha256'] = final_parameters
    return records
