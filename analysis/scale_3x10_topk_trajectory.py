"""Score globally ranked Top-k prefixes with the frozen 3×10 audit physics."""
from __future__ import annotations

import copy
from contextlib import nullcontext
from datetime import datetime, timedelta
from pathlib import Path
import time

import numpy as np
import torch

from analysis.run_search_ablation import make_env, state_summary
from analysis.scale_3x10_equivariant_trajectory import (
    EquivariantAAgent, LIMIT_NAMES, _disabled_fallback_audit, projected_base_diagnostics,
)
from analysis.scale_3x10_pretrained_trajectory import dnn_base_diagnostics, timed_optimizers
from analysis.scale_3x10_topk_decoder import TopKDecoder
from analysis.scale_3x10_trajectory import (
    assert_pinned_cuda, physical_metrics, prepare_inputs, score_replay, score_replay_accepted,
)
from analysis.search_ablation import local_decisions, parameter_summary
from core.optimizers.bs_optimizer import BS_Optimizer
from core.optimizers.leo_optimizer import LEO_Optimizer
from utils.reproducibility import set_seed

TOPK_B1 = 'A_equiv_topk_b1'
TOPK_B8 = 'A_equiv_topk_b8'
TOPK_B16 = 'A_equiv_topk_b16'
HEURISTIC_B8 = 'Heuristic_satdelay_topk_b8'
BUDGETS = {TOPK_B1: 1, TOPK_B8: 8, TOPK_B16: 16, HEURISTIC_B8: 8}
METHODS = tuple(BUDGETS)
PROFILE_METHODS = METHODS
DNN_METHODS = (TOPK_B1, TOPK_B8, TOPK_B16)


def _best_candidate(cache):
    """Use the original score and break exact ties by row-major routing mask."""
    if not all(np.isfinite(solution['G1']) for solution in cache.values()):
        raise RuntimeError('nonfinite Top-k candidate score')
    return cache[min(cache, key=lambda mask: (float(cache[mask]['G1']), mask))]


class TopKAgent(EquivariantAAgent):
    """Feed deterministic rank-based masks into the same two resource solvers."""

    def __init__(self, cfg, method, k_fixed):
        self.uses_dnn = method in DNN_METHODS
        self.k_fixed = k_fixed
        if self.uses_dnn:
            super().__init__(cfg)
        else:
            self.cfg = cfg
            self.device = torch.device('cpu')
            self.bs_opt = BS_Optimizer(cfg)
            self.leo_opt = LEO_Optimizer(cfg)
            self._configure_paoi_ablation()
            self.delta_t = cfg.delta_init
            self._solve_bs = self.bs_opt.optimize_multi_candidate
            self._solve_leo = self.leo_opt.optimize_multi_candidate
            self.bs_opt.optimize_multi_candidate = self._capped_bs
            self.leo_opt.optimize_multi_candidate = self._capped_leo

    def _score_batch(self, env, workload, rates, local, decoder, proposals, cache, phase):
        if not all(decoder.is_legal(action) for action in proposals):
            raise RuntimeError('Top-k proposal violates a fixed routing bit')
        previous = len(cache)
        self._evaluate_joint_candidates(
            env, workload, *rates, local, proposals, solution_cache=cache, phase=phase)
        if len(cache) - previous != len(proposals):
            raise RuntimeError('Top-k proposal was duplicated, merged, or discarded at scoring')

    def select_action(self, env, workload, R_bs, R_sat, T_prop, t=0):
        self._begin_frame(self.cfg.eval_budget)
        started = self._decision_started
        env.prepare_frame()
        local = local_decisions(self.cfg, workload)
        rates = (R_bs, R_sat, T_prop)
        self._forced_routes = None
        sat_ok = bs_ok = None
        if self.cfg.channel_backend == 'spaceagent':
            rates = self._resolve_platform_rates(env, workload, *rates)
            bs_ok, sat_ok = env.platform_route_feasibility(workload, *rates)
            required = (local == 0) & (workload > 0)
            self._forced_routes = (required & ~sat_ok, required & ~bs_ok)
        after_state = time.perf_counter()
        dnn_seconds = 0.0
        try:
            if self.uses_dnn:
                _, probabilities = self._dnn_probabilities(env, workload, *rates)
                dnn_seconds = time.perf_counter() - after_state
                ranking_scores = 1.0 - probabilities
            else:
                ranking_scores = -workload / (rates[1] + 1e-9)

            decoder = TopKDecoder(ranking_scores, local, workload, sat_ok=sat_ok, bs_ok=bs_ok)
            mandatory = int(np.count_nonzero(decoder.forced_leo))
            k_optional_fixed = max(0, self.k_fixed - mandatory)
            first_batch = decoder.first_batch(self.budget, k_fixed=k_optional_fixed)
            first_phase = 'direct' if self.budget == 1 else 'search'
            cache = {}
            self._score_batch(env, workload, rates, local, decoder, first_batch, cache, first_phase)
            first_winner = _best_candidate(cache)
            first_optional_k = decoder.optional_count(first_winner['b'])
            second_batch = decoder.second_batch(first_batch, first_winner['b']) if self.budget == 16 else []
            if second_batch:
                self._score_batch(env, workload, rates, local, decoder, second_batch, cache, 'search')
            best = _best_candidate(cache)
            selected_optional_k = decoder.optional_count(best['b'])
            candidate_counts = [decoder.optional_count(b) for b in (*first_batch, *second_batch)]
            selected_kind = 'fixed_prefix' if self.budget == 1 else (
                'scored_prefix' if best is first_winner else 'boundary_neighbor')
            audit = _disabled_fallback_audit(best)
            best['candidate_audit'] = audit
            best['search_record'] = {
                'budget': self.budget,
                'used': self.used,
                'rounds': (1 + int(bool(second_batch))) if self.budget > 1 else 0,
                'direct_used': self.phase_used.get('direct', 0),
                'reserved_fallback': self.reserved,
                'fallback_used': self.phase_used.get('fallback', 0),
                'search_limit': self.search_limit,
                'search_used': self.phase_used.get('search', 0),
                'climb_used': 0,
                'cache_hits': self.cache_hits,
                'duplicate_inputs': self.duplicate_inputs,
                'truncated': self.truncated,
                'events': self.events,
                'stop_reason': 'direct_prediction' if self.budget == 1 else 'ranked_actions_scored',
                'timing_seconds': {'state': after_state - started, 'network': dnn_seconds,
                                   'scoring': self.scoring_seconds,
                                   'total': time.perf_counter() - started},
                'evaluated_batches': [len(first_batch)] + ([len(second_batch)] if second_batch else []),
                'candidate_cardinalities': [k + mandatory for k in candidate_counts],
                'candidate_optional_cardinalities': candidate_counts,
                'ranked_optional_flat_indices': list(decoder.ranking),
                'selected_kind': selected_kind,
                'initial_G1': float(first_winner['G1']),
                'fallback': audit,
            }
            best['topk_diagnostics'] = {
                'selected_k': selected_optional_k + mandatory,
                'selected_optional_k': selected_optional_k,
                'first_batch_k': first_optional_k + mandatory,
                'first_batch_optional_k': first_optional_k,
                'eligible_sat_users': int(np.count_nonzero(decoder.eligible)),
                'forced_sat_users_count': mandatory,
                'eligible_optional_users': len(decoder.ranking),
                'forced_sat_mask': decoder.forced_leo.tolist(),
                'eligible_sat_mask': decoder.eligible.tolist(),
                'ranking_source': 'equivariant_dnn' if self.uses_dnn else 'satdelay',
            }
            if self.uses_dnn:
                best['topk_diagnostics'].update(dnn_base_diagnostics(probabilities, best['b'], local))
                best['topk_diagnostics'].update(projected_base_diagnostics(
                    probabilities, best['b'], local, self._forced_routes))
            return best
        finally:
            self._forced_routes = None


def _configured(cfg, method, frames, checkpoint, profile, upper_objective_mode='true_dpp'):
    if method not in BUDGETS:
        raise ValueError(f'unknown Top-k policy: {method}')
    cfg = copy.deepcopy(cfg)
    if cfg.old_bs_policy != 'legacy':
        raise ValueError('the Top-k audit uses the archived legacy lower-layer BS resource solver')
    if profile and cfg.channel_backend != 'legacy':
        raise ValueError('the serial profile uses the archived legacy frame prefix')
    cfg.sim_frames = frames
    if upper_objective_mode not in ('true_dpp', 'linear'):
        raise ValueError(f'invalid Top-k objective: {upper_objective_mode!r}')
    cfg.upper_objective_mode = upper_objective_mode
    cfg.coordinate_proposal_order = 'interleaved'
    cfg.online_training_enabled = False
    cfg.delta_init = 0.5
    cfg.eval_budget = BUDGETS[method]
    cfg.include_baseline_candidates = False
    cfg.audit_baseline_candidates = False
    cfg.search_pretrain_path = None
    if method in DNN_METHODS:
        if checkpoint is None or not Path(checkpoint).is_file():
            raise ValueError(f'{method} requires a saved equivariant checkpoint')
        cfg.search_pretrain_path = str(Path(checkpoint).resolve())
    else:
        if checkpoint is not None:
            raise ValueError(f'{method} accepts no DNN checkpoint')
        cfg.dnn_device = 'cpu'
    return cfg


def run_trajectory(arm, seed, method, cfg, workloads, pass_mask=None, *,
                   legacy_tape=None, checkpoint=None, k_fixed=5, profile=False, expected_hashes=None,
                   upper_objective_mode='true_dpp'):
    """Replay the immutable frame tape with scored feasibility and budget checks."""
    frames = len(workloads)
    if frames < 1:
        raise ValueError('a trajectory must contain at least one frame')
    if any(v is not None and len(v) != frames for v in (pass_mask, legacy_tape, expected_hashes)):
        raise ValueError('workload, pass mask, tape and expected hashes must align')
    if not isinstance(k_fixed, (int, np.integer)) or k_fixed < 0:
        raise ValueError('fixed cardinality must be a nonnegative integer')
    cfg = _configured(cfg, method, frames, checkpoint, profile, upper_objective_mode)
    if (cfg.channel_backend == 'spaceagent') != (pass_mask is not None):
        raise ValueError('a frozen pass mask is required for the RF arm only')
    uses_dnn = method in DNN_METHODS
    if uses_dnn:
        assert_pinned_cuda(cfg)
        torch.use_deterministic_algorithms(True)
    set_seed(seed, use_cuda=uses_dnn)
    env = make_env(cfg, seed)
    agent = TopKAgent(cfg, method, int(k_fixed))
    initial_sha = parameter_summary(agent)['hash'] if uses_dnn else None
    np.random.seed(seed)
    legacy_rng = np.random.get_state()

    records = []
    with (timed_optimizers(agent) if profile else nullcontext()) as components:
        for frame, workload in enumerate(workloads):
            frame_started = time.perf_counter()
            where = arm, seed, method, frame
            if cfg.channel_backend == 'legacy':
                np.random.set_state(legacy_rng)
            rates, inputs = prepare_inputs(env, workload, None if legacy_tape is None else legacy_tape[frame])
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
            agent.scored_candidates, agent.scoring_seconds = 0, 0.0
            agent.limit_corrections = dict.fromkeys(LIMIT_NAMES, 0)
            agent.limit_excess = dict.fromkeys(LIMIT_NAMES, 0.0)
            if components is not None:
                components.update(bs_opt_ms=0.0, leo_opt_ms=0.0)
            if uses_dnn:
                torch.cuda.synchronize(0)
            started = time.perf_counter()
            action = agent.select_action(env, workload, *rates, t=frame)
            if uses_dnn:
                torch.cuda.synchronize(0)
            decision_ms = (time.perf_counter() - started) * 1000.0

            search = action['search_record']
            diagnostics = action['topk_diagnostics']
            scores = agent.scored_candidates
            if (scores != search['used'] or scores != sum(search['evaluated_batches'])
                    or not 1 <= scores <= cfg.eval_budget or search['truncated']):
                raise RuntimeError(f'invalid candidate budget ledger: {where}')
            if (search['reserved_fallback'] or search['fallback_used']
                    or action['candidate_audit']['evaluated']):
                raise RuntimeError(f'fallback touched a Top-k treatment: {where}')
            if method == TOPK_B1 and (scores != 1 or search['rounds'] or search['direct_used'] != 1):
                raise RuntimeError(f'b=1 did not execute exactly one candidate without search: {where}')
            b, local = np.asarray(action['b']), np.asarray(action['l'])
            leo = (local == 0) & (b == 0)
            eligible = np.asarray(diagnostics['eligible_sat_mask'])
            forced = np.asarray(diagnostics['forced_sat_mask'])
            if np.any(leo & ~eligible) or np.any(forced & ~leo):
                raise RuntimeError(f'selected Top-k action is not physically routable: {where}')
            if int(leo.sum()) != diagnostics['selected_k']:
                raise RuntimeError(f'selected Top-k cardinality did not match executed action: {where}')

            previous_sat_ledger = env.sat_ledger
            sat_plan = env.prepare_frame()
            env.step(action, workload)
            resource = physical_metrics(cfg, action, sat_plan, previous_sat_ledger)
            score = score_replay(env, before, action)
            if any(resource['physical_violations'].values()):
                raise RuntimeError(f'physical allocation limit exceeded: {where}: {resource}')
            if score['upper_objective_mode'] != cfg.upper_objective_mode:
                raise RuntimeError(f'Top-k objective mode differs from configuration: {where}')
            if cfg.upper_objective_mode == 'linear':
                if not np.isfinite(score['G1']) or score['active_score'] != score['G1']:
                    raise RuntimeError(f'linear Top-k score mismatch: {where}')
            elif not score_replay_accepted(score):
                raise RuntimeError(f'true_dpp replay failed: {where}, error={score["true_dpp_abs_error"]}')
            q_total = env.Q_bs + env.Q_sat
            if not np.all(np.isfinite(q_total)) or not np.all(np.isfinite(env.E_BS)):
                raise RuntimeError(f'nonfinite queue after transition: {where}')

            row = {
                **inputs, **resource, **score, **diagnostics,
                'solver_rounding_corrections': agent.limit_corrections,
                'solver_rounding_max_raw_excess': agent.limit_excess,
                'arm': arm, 'seed': seed, 'policy_seed': seed, 'method': method, 'frame': frame,
                'state_hash': before_hash, 'after_state_hash': state_summary(env)['hash'],
                'compute_device': str(agent.device),
                'cost_mean_seconds': float(env.history['Cost'][-1]),
                'backlog_total_mbit': float(np.sum(q_total) / 1e6),
                'backlog_per_user_mbit': float(np.mean(q_total) / 1e6),
                'bs_backlog_mbit': float(np.sum(env.Q_bs) / 1e6),
                'sat_backlog_mbit': float(np.sum(env.Q_sat) / 1e6),
                'bs_virtual_queue_j': env.E_BS.tolist(),
                'leo_users': int(leo.sum()), 'leo_users_by_bs': np.sum(leo, axis=1).tolist(),
                'local_users': int(np.count_nonzero(local)), 'candidate_count': scores,
                'decision_ms': decision_ms, 'scoring_ms': min(agent.scoring_seconds * 1000.0, decision_ms),
                'training_ms': 0.0, 'online_updates': 0, 'online_updates_by_bs': [0] * cfg.I,
                'online_update_frame': False, 'delta_t_before': None, 'delta_t_after': None,
                'fallback_selected': False, 'fallback_winner': None, 'fallback_score_tie': False,
                'candidate_audit': action['candidate_audit'], 'search_record': search,
                'action': {name: np.asarray(action[name]).tolist() for name in ('b', 'l', 'f_bs', 'f_sat')},
                'after': {'Q_bs_bits': env.Q_bs.tolist(), 'Q_sat_bits': env.Q_sat.tolist(),
                          'E_BS_j': env.E_BS.tolist()},
            }
            if components is not None:
                dnn_ms = search['timing_seconds']['network'] * 1000.0
                other_ms = decision_ms - dnn_ms - sum(components.values())
                if other_ms < 0:
                    raise RuntimeError(f'profile components exceed full decision time: {where}')
                row.update(components, dnn_forward_ms=dnn_ms, other_ms=other_ms)
            if frame == 0:
                row['initial_parameter_sha256'] = initial_sha
            row['frame_elapsed_ms'] = (time.perf_counter() - frame_started) * 1000.0
            records.append(row)

    final_sha = parameter_summary(agent)['hash'] if uses_dnn else None
    if final_sha != initial_sha:
        raise RuntimeError(f'frozen equivariant weights changed: {arm}, {seed}, {method}')
    records[-1]['final_parameter_sha256'] = final_sha
    return records
