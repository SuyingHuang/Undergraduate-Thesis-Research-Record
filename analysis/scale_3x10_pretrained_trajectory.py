"""Run pretrained-policy trajectories with the preceding scale audit's physics."""
from __future__ import annotations

import copy
from contextlib import contextmanager, nullcontext
from datetime import datetime, timedelta
from pathlib import Path
import time

import numpy as np
import torch

from analysis.run_search_ablation import make_env, state_summary
from analysis.scale_3x10_trajectory import (
    AuditedAAgent, AuditedCAgent, _fallback_attribution, assert_pinned_cuda,
    physical_metrics, prepare_inputs, score_replay,
)
from analysis.search_ablation import canonical_b, parameter_summary
from utils.reproducibility import set_seed


FROZEN_B8 = 'A_trueDPP_pre_frozen_b8'
FROZEN_B16 = 'A_trueDPP_pre_frozen_b16'
ONLINE_B16 = 'A_trueDPP_pre_online_b16'
C_B16 = 'C_trueDPP_b16'
TEACHER_METHOD = 'LDA_trueDPP_teacher'
PRETRAINED_METHODS = (FROZEN_B8, FROZEN_B16, ONLINE_B16)
PROFILE_METHODS = (FROZEN_B8, FROZEN_B16, C_B16)


class ObservedAAgent(AuditedAAgent):
    """Keep the probabilities consumed by TCOPQ from the original forward pass."""

    def _dnn_probabilities(self, env, L_t, R_bs, R_sat, T_prop):
        state, probabilities = super()._dnn_probabilities(env, L_t, R_bs, R_sat, T_prop)
        self.base_probabilities = probabilities
        return state, probabilities


def dnn_base_diagnostics(probabilities, selected_b, local):
    """Compare TCOPQ's raw base with the executed action, including RF effects."""
    eligible = np.asarray(local) == 0
    base_b = canonical_b(np.asarray(probabilities) >= 0.5, local)
    final_b = canonical_b(selected_b, local)
    agreement = base_b == final_b
    leo_by_bs = np.sum(eligible & (base_b == 0), axis=1)
    return {
        'dnn_base_b': base_b.tolist(),
        'dnn_base_leo_users': int(leo_by_bs.sum()),
        'dnn_base_leo_by_bs': leo_by_bs.tolist(),
        'dnn_base_bit_agreement': float(np.mean(agreement)),
        'dnn_base_eligible_bit_agreement': (
            float(np.mean(agreement[eligible])) if np.any(eligible) else None),
        'dnn_base_action_selected': bool(np.all(agreement)),
    }


@contextmanager
def timed_optimizers(agent):
    """Measure actual NumPy solve calls, without per-call CUDA synchronization."""
    components = {'bs_opt_ms': 0.0, 'leo_opt_ms': 0.0}
    originals = []
    method = 'optimize_multi_candidate'

    def timed(solve, key):
        def measure(*args, **kwargs):
            start = time.perf_counter()
            result = solve(*args, **kwargs)
            components[key] += (time.perf_counter() - start) * 1000.0
            return result
        return measure

    try:
        for optimizer, key in ((agent.bs_opt, 'bs_opt_ms'), (agent.leo_opt, 'leo_opt_ms')):
            original = getattr(optimizer, method)
            originals.append((optimizer, method in vars(optimizer), original))
            setattr(optimizer, method, timed(original, key))
        yield components
    finally:
        for optimizer, was_overridden, original in originals:
            if was_overridden:
                setattr(optimizer, method, original)
            else:
                delattr(optimizer, method)


def _make_policy_config(config, method, frames, checkpoint, profile, agent_factory):
    if method not in (*PRETRAINED_METHODS, C_B16, TEACHER_METHOD):
        raise ValueError(f'unknown method: {method}')
    if (method == TEACHER_METHOD) != (agent_factory is not None):
        raise ValueError('only the teacher requires an explicit agent factory')
    cfg = copy.deepcopy(config)
    cfg.sim_frames = frames
    cfg.upper_objective_mode = 'true_dpp'
    cfg.coordinate_proposal_order = 'sequential' if method == C_B16 else 'interleaved'
    cfg.online_training_enabled = method in (ONLINE_B16, TEACHER_METHOD)
    cfg.delta_init = 0.5
    if method != TEACHER_METHOD:
        cfg.eval_budget = 8 if method == FROZEN_B8 else 16
    cfg.search_pretrain_path = None
    if method in PRETRAINED_METHODS:
        if checkpoint is None or not Path(checkpoint).is_file():
            raise ValueError(f'{method} requires a saved pretrained checkpoint')
        cfg.search_pretrain_path = str(Path(checkpoint).resolve())
    elif checkpoint is not None:
        raise ValueError(f'{method} does not use a pretrained checkpoint')
    if method == ONLINE_B16 and cfg.channel_backend != 'legacy':
        raise ValueError('online training is restricted to the legacy evaluation arm')
    if profile and (method not in PROFILE_METHODS or cfg.channel_backend != 'legacy'
                    or cfg.old_bs_policy != 'legacy'):
        raise ValueError('profiling requires a specified frozen or C legacy trajectory')
    if method == C_B16:
        cfg.dnn_device = 'cpu'
    return cfg


def run_trajectory(arm, seed, method, cfg, workloads, pass_mask=None, *,
                   legacy_tape=None, checkpoint=None, profile=False, agent_factory=None,
                   expected_hashes=None):
    """Replay one policy on immutable frame inputs, with independent score checks."""
    frames = len(workloads)
    if frames < 1:
        raise ValueError('a trajectory must contain at least one frame')
    if any(values is not None and len(values) != frames
           for values in (pass_mask, legacy_tape, expected_hashes)):
        raise ValueError('workload, pass mask, tape and expected hashes must align')
    cfg = _make_policy_config(cfg, method, frames, checkpoint, profile, agent_factory)
    uses_dnn = method != C_B16
    if uses_dnn:
        assert_pinned_cuda(cfg)
        torch.use_deterministic_algorithms(True)
    if (cfg.channel_backend == 'spaceagent') != (pass_mask is not None):
        raise ValueError('a frozen pass mask is required for the RF arm only')
    set_seed(seed, use_cuda=uses_dnn)
    env = make_env(cfg, seed)
    factory = agent_factory or (ObservedAAgent if uses_dnn else AuditedCAgent)
    agent = factory(cfg)
    if uses_dnn and agent.device.type != 'cuda':
        raise RuntimeError(f'{method} did not construct its actor on the pinned GPU')
    initial_parameters = parameter_summary(agent)['hash'] if uses_dnn else None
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
            delta_before = float(agent.delta_t) if uses_dnn else None
            agent.scored_candidates, agent.scoring_seconds = 0, 0.0
            if components is not None:
                components.update(bs_opt_ms=0.0, leo_opt_ms=0.0)
            if uses_dnn:
                torch.cuda.synchronize(0)
            started = time.perf_counter()
            action = agent.select_action(env, workload, *rates, t=frame)
            if uses_dnn:
                torch.cuda.synchronize(0)
            decision_seconds = time.perf_counter() - started
            scores = agent.scored_candidates
            search_record = action.get('search_record')
            if scores < 1 or (search_record is not None and (
                    scores != search_record['used'] or scores > cfg.eval_budget)):
                raise RuntimeError(f'candidate count differs from budget accounting: {where}')
            fallback_selected, fallback_winner, fallback_tie = _fallback_attribution(action)

            previous_sat_ledger = env.sat_ledger
            sat_plan = env.prepare_frame()
            env.step(action, workload)
            resource = physical_metrics(cfg, action, sat_plan, previous_sat_ledger)
            score = score_replay(env, before, action)
            if any(resource['physical_violations'].values()):
                raise RuntimeError(f'physical allocation limit exceeded: {where}')
            if not (score['true_dpp_absolute_tolerance_met'] and score['true_dpp_within_roundoff']):
                raise RuntimeError(f'true_dpp replay failed: {where}, error={score["true_dpp_abs_error"]}')
            after_hash = state_summary(env)['hash']

            training_seconds = 0.0
            updates_by_bs = [0] * cfg.I
            if method == ONLINE_B16:
                history_lengths = [len(losses) for losses in agent.loss_history_per_bs]
                started = time.perf_counter()
                agent.train(frame)
                torch.cuda.synchronize(0)
                training_seconds = time.perf_counter() - started
                updates_by_bs = [len(losses) - previous for losses, previous in zip(
                    agent.loss_history_per_bs, history_lengths, strict=True)]
            delta_after = float(agent.delta_t) if uses_dnn else None
            if uses_dnn and method != ONLINE_B16 and (delta_before, delta_after) != (0.5, 0.5):
                raise RuntimeError(f'frozen teacher or student exploration window changed: {where}')

            b, local = np.asarray(action['b']), np.asarray(action['l'])
            leo_by_bs = np.sum((local == 0) & (b == 0), axis=1)
            q_total = env.Q_bs + env.Q_sat
            if not np.all(np.isfinite(q_total)) or not np.all(np.isfinite(env.E_BS)):
                raise RuntimeError(f'nonfinite queue after transition: {where}')
            decision_ms = decision_seconds * 1000.0
            row = {
                **inputs, **resource, **score,
                'arm': arm, 'seed': seed, 'policy_seed': seed, 'method': method, 'frame': frame,
                'state_hash': before_hash, 'after_state_hash': after_hash,
                'compute_device': str(agent.device) if uses_dnn else 'cpu',
                'cost_mean_seconds': float(env.history['Cost'][-1]),
                'backlog_total_mbit': float(np.sum(q_total) / 1e6),
                'backlog_per_user_mbit': float(np.mean(q_total) / 1e6),
                'bs_virtual_queue_j': env.E_BS.tolist(),
                'leo_users': int(leo_by_bs.sum()), 'leo_users_by_bs': leo_by_bs.tolist(),
                'local_users': int((local == 1).sum()), 'candidate_count': scores,
                'decision_ms': decision_ms,
                'scoring_ms': min(agent.scoring_seconds, decision_seconds) * 1000.0,
                'training_ms': training_seconds * 1000.0,
                'online_updates': sum(updates_by_bs), 'online_updates_by_bs': updates_by_bs,
                'online_update_frame': bool(any(updates_by_bs)),
                'delta_t_before': delta_before, 'delta_t_after': delta_after,
                'fallback_selected': fallback_selected, 'fallback_winner': fallback_winner,
                'fallback_score_tie': fallback_tie, 'candidate_audit': action.get('candidate_audit'),
                'search_record': search_record,
                'action': {key: np.asarray(action[key]).tolist() for key in
                           ('b', 'l', 'f_bs', 'f_sat')},
                'after': {'Q_bs_bits': env.Q_bs.tolist(), 'Q_sat_bits': env.Q_sat.tolist(),
                          'E_BS_j': env.E_BS.tolist()},
            }
            if method in PRETRAINED_METHODS:
                row.update(dnn_base_diagnostics(agent.base_probabilities, b, local))
            if components is not None:
                dnn_ms = search_record['timing_seconds']['network'] * 1000.0
                other_ms = decision_ms - dnn_ms - sum(components.values())
                if other_ms < 0:
                    raise RuntimeError(f'profile components exceed full decision time: {where}')
                row.update(components, dnn_forward_ms=dnn_ms, other_ms=other_ms)
            if frame == 0 and uses_dnn:
                row['initial_parameter_sha256'] = initial_parameters
            row['frame_elapsed_ms'] = (time.perf_counter() - frame_started) * 1000.0
            records.append(row)

    if uses_dnn:
        final_parameters = parameter_summary(agent)['hash']
        if method != ONLINE_B16 and final_parameters != initial_parameters:
            raise RuntimeError(f'frozen teacher or student weights changed: {arm}, {seed}, {method}')
        records[-1]['final_parameter_sha256'] = final_parameters
    return records
