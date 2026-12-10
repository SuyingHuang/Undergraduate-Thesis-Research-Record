"""Fixed-decision-state checks on the read-only Path B seed-42 archives."""
from functools import partial

import numpy as np
import torch

from analysis import v2_hybrid_search as hybrid
from analysis.run_v2_advisor_followup import actor_state, archived, case_for, model_for
from analysis.v2_advisor_replay import replay_states
from core.models.v2_actors import actor_outputs
from core.optimizers.coupled import node_metrics
from cpp_ext.backend import (engine_for, expand_trace, native_module, nonlinear_recovery,
                             old_service, select_frame)
from utils.objective import objective_coefficients


SCENARIOS = ('legacy', 'S1')
FREQUENCY_LIMIT = 1e-10
LOWER_SCORE_LIMIT = 1e-12
FRAME_SCORE_LIMIT = 1e-11
ROUTING_RATE = .99


class Reference(hybrid.Milestone2Agent):
    """Hold actual actor outputs fixed and capture ordinary Python candidates."""

    def _dnn_probabilities(self, *_):
        # This probability is used only for post-selection diagnostics.
        logits = self.leo_logits.astype(np.float64)
        return None, np.exp(-np.logaddexp(0., logits))

    def _score_batch(self, env, workload, rates, local, decoder, proposals, cache, phase, **kw):
        result = super()._score_batch(env, workload, rates, local, decoder,
                                      proposals, cache, phase, **kw)
        self.solutions = cache
        return result


def solver_inputs(env, work, rates, b, local):
    owners = (local == 0) & (b == 1)
    satellite = (local == 0) & (b == 0)
    bs = np.where(owners, work, 0.)
    sat = np.where(satellite, work, 0.)
    transfer = np.where(owners, env.platform_bs_transmission_time(work, rates[0]), 0.)
    upload = np.divide(work, rates[1], out=np.zeros_like(sat), where=satellite & (rates[1] > 0))
    time = np.maximum(0., env.cfg.tau - upload - rates[2])
    return bs, sat, transfer, time


def verify_nodes(cfg, load, queue, time, native, reference, *, station, debt=None, old_left=None):
    """Measure the requested separate Hz and completion-branch exceptions."""
    n = load.shape[-1]
    factors = objective_coefficients(cfg)
    kappa = cfg.kappa1 if station else cfg.kappa2
    capacity = cfg.f_max_BS if station else cfg.f_max_Sat
    future = capacity if station else min(capacity, (cfg.E_max_Sat / (kappa * cfg.tau)) ** (1 / 3))
    delta = np.abs(native-reference)
    native_left, native_cost, native_energy = [], [], []
    ref_left, ref_cost, ref_energy = [], [], []
    for load_row, t, f, original, old in zip(
            load, time, native, reference, old_left if station else np.zeros(len(load)), strict=True):
        for left, cost, energy, allocation in ((native_left, native_cost, native_energy, f),
                                               (ref_left, ref_cost, ref_energy, original)):
            metrics = node_metrics(load_row, allocation, t, cfg, kappa, future, old)
            left.append(metrics[0])
            cost.append(metrics[1].sum())
            energy.append(metrics[2].sum())
    native_left, ref_left = np.asarray(native_left), np.asarray(ref_left)
    factor = factors['energy'] * debt if station else 0.
    def score(left, cost, energy):
        return (factors['queue'] * np.sum(left * queue, axis=1)
                + factors['paoi'] * np.asarray(cost) + factor * np.asarray(energy))
    score_delta = np.abs(score(native_left, native_cost, native_energy) -
                         score(ref_left, ref_cost, ref_energy))
    switched = ((native_left > 0) != (ref_left > 0)).any(axis=1)
    too_far = delta.max(axis=1) > FREQUENCY_LIMIT
    exceptions = too_far & switched & (score_delta <= LOWER_SCORE_LIMIT)
    if np.any(too_far & ~exceptions):
        index = int(np.flatnonzero(too_far & ~exceptions)[0])
        witness = {
            'node_index': index, 'station': station, 'load': load[index].tolist(),
            'queue': np.broadcast_to(queue, load.shape)[index].tolist(), 'available': time[index].tolist(),
            'actual': native[index].tolist(), 'reference': reference[index].tolist(),
            'debt': float(debt[index]) if station else None,
            'old_left': float(old_left[index]) if station else None,
            'max_abs_hz': float(delta[index].max()), 'score_gap': float(score_delta[index]),
            'switch': bool(switched[index]),
        }
    else:
        witness = None
    violations = (int(np.count_nonzero(native.sum(axis=1) > capacity))
                  + int(np.count_nonzero((~np.isfinite(native) | (native < 0.)).any(axis=1))))
    if not station:
        served = np.minimum(load, native * time / cfg.phi)
        raw_energy = np.sum(kappa * cfg.phi * native**2 * served, axis=1)
        violations += int(np.count_nonzero(raw_energy > cfg.E_max_Sat))
    return {'nodes': len(load), 'max_abs_hz': float(delta.max()), 'max_abs_score': float(score_delta.max()),
            'completion_exceptions': int(np.count_nonzero(exceptions)),
            'mismatched_nodes': int(np.count_nonzero(too_far & ~exceptions)),
            'physical_violations': violations, 'witness': witness}


def parity_frame(env, work, rates, frame, logits, forecast, commitments, reference, engine):
    cfg = env.cfg
    reference.leo_logits = logits
    reference.forecast = forecast
    reference.committed_leo_by_bs = commitments.copy()
    action = reference.select_action(env, work, *rates, t=frame)
    py_search = action['search_record']
    local = action['l']
    native = select_frame(engine, env, work, rates, logits, forecast, local, commitments, frame,
                          trace_allocations=True)
    cases = py_search['candidate_path']
    trace = expand_trace(native, work.shape)
    equivalent = [(row['b'], row['move'], row['parent_b'], row.get('incumbent_b'), row['accepted_move'])
                  for row in trace] == [(row['b'], row['move'], row['parent_b'], row.get('incumbent_b'),
                                         row['accepted_move']) for row in cases]
    cache_equal = all(native['cache_' + key] == py_search['bs_cache'][key]
                      for key in ('hits', 'misses', 'requested', 'coalesced'))
    gap = abs(float(action['G1'])-native['score'])
    row = {'frame': frame, 'candidates': len(cases), 'cpp_candidates': len(trace),
           'winner_equal': bool(np.array_equal(action['b'], native['b'])),
           'winner_score_error': gap, 'path_equal': equivalent, 'cache_equal': cache_equal,
           'bs_cache_hits': native['cache_hits'], 'bs_cache_misses': native['cache_misses'],
           'bs_batch_coalesced': native['cache_coalesced'],
           'solver_fallbacks': native['solver_fallbacks']}
    masks = np.asarray([item['b'] for item in cases])
    bs, sat, transfer, available = solver_inputs(env, work, rates, masks, local)
    nc, n = len(cases), cfg.I * cfg.J
    _, _, _, _, old = old_service(env)
    bs_result = native_module().solve_bs_coupled_batch(
        engine, bs.reshape(-1, cfg.J), np.tile(env.Q_bs, (nc, 1)), np.tile(env.E_BS, nc),
        transfer.reshape(-1, cfg.J), np.tile(env.T_BS_left_prev, nc), np.tile(old, nc),
        partial(nonlinear_recovery, cfg))
    sat_result = native_module().solve_leo_coupled_batch(
        engine, sat.reshape(nc, n), env.Q_sat, available.reshape(nc, n), partial(nonlinear_recovery, cfg))
    if bs_result['status'] or sat_result['status']:
        raise RuntimeError(f'standalone solver reported nonzero status at frame {frame}')
    original_bs = np.array([solution['f_bs'] for solution in reference.solutions.values()]).reshape(-1, cfg.J)
    original_sat = np.array([solution['f_sat'] for solution in reference.solutions.values()]).reshape(nc, n)
    # The Python cache is inserted in trace order. Also verify the C++ frame's
    # actual allocations, so the standalone kernels cannot mask packing errors.
    if not all(np.array_equal(a, val['b']) for a, val in zip(masks, reference.solutions.values(), strict=True)):
        raise RuntimeError('Python solution cache and trace differ')
    bs_time = cfg.tau - np.maximum(transfer, env.T_BS_left_prev[:, None])
    for name, assessment in (
        ('bs', verify_nodes(cfg, bs.reshape(-1, cfg.J), np.tile(env.Q_bs, (nc, 1)),
                            bs_time.reshape(-1, cfg.J), bs_result['frequencies'], original_bs,
                            station=True, debt=np.tile(env.E_BS, nc), old_left=np.tile(old, nc))),
        ('leo', verify_nodes(cfg, sat.reshape(nc, n), env.Q_sat.reshape(1, n), available.reshape(nc, n),
                             sat_result['frequencies'], original_sat, station=False)),
    ):
        row.update({f'{name}_{key}': value for key, value in assessment.items()})
    if equivalent:
        row['max_candidate_score_error'] = float(np.max(np.abs(
            native['scores'] - [item['active_score'] for item in cases])))
        row['max_frame_bs_vs_standalone_hz'] = float(np.max(np.abs(
            native['trace_bs_frequency'].reshape(-1, cfg.J)-bs_result['frequencies'])))
        row['max_frame_leo_vs_standalone_hz'] = float(np.max(np.abs(
            native['trace_sat_frequency']-sat_result['frequencies'])))
    else:
        row['max_candidate_score_error'] = None
        row['max_frame_bs_vs_standalone_hz'] = row['max_frame_leo_vs_standalone_hz'] = None
    return row


def archive_parity(per_scenario=128, scenarios=SCENARIOS):
    """Sample uniform decision times across both complete preserved archives."""
    results = []
    seed = 42
    model, _ = model_for('HierAttn', seed)
    model.eval()
    selected = set(np.linspace(0, 511, per_scenario, dtype=int))
    for scenario in scenarios:
        records, source = archived(scenario, seed)
        case = case_for(scenario, seed, records)
        case.cfg.upper_objective_mode = 'true_dpp'
        reference = Reference(case.cfg, hybrid.HYBRID, None, None, None, profile=False, cache_enabled=True)
        engine = engine_for(case.cfg)
        commitments = np.zeros(case.cfg.I, dtype=np.int64)
        for env, work, rates, row in replay_states(case, records):
            t = row['frame']
            if t in selected:
                with torch.inference_mode():
                    logits, forecast = actor_outputs(model, actor_state(env, work, rates))
                outcomes = parity_frame(env, work, rates, t, logits[0].numpy(),
                                        float(forecast.item()), commitments, reference, engine)
                results.append({'scenario': scenario, 'state_hash': row['state_hash'],
                                'exogenous_hash': row['exogenous_hash'], 'source': source['path'], **outcomes})
            commitments += np.asarray(row['leo_users_by_bs'], dtype=np.int64)
    return results


def check_parity(rows):
    assert len(rows) >= 200
    assert sum(row['winner_equal'] for row in rows)/len(rows) >= ROUTING_RATE
    assert all(row['winner_score_error'] <= FRAME_SCORE_LIMIT for row in rows)
    assert all(row['cache_equal'] and row['candidates'] == row['cpp_candidates'] for row in rows)
    failures = [row for row in rows if row['bs_mismatched_nodes'] or row['leo_mismatched_nodes']]
    assert not failures, failures[:3]
    assert all(not (row['bs_physical_violations'] or row['leo_physical_violations']) for row in rows)
    paired = [row for row in rows if row['path_equal']]
    assert all(row['max_candidate_score_error'] <= FRAME_SCORE_LIMIT for row in paired)
    assert all(max(row['max_frame_bs_vs_standalone_hz'], row['max_frame_leo_vs_standalone_hz'])
               <= FREQUENCY_LIMIT for row in paired)
