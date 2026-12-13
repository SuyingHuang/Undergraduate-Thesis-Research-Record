"""Replay teacher and quota decisions at prepared Phase 3D mother frames."""

from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from analysis import p0_experiment as p0, phase1_candidate_search as phase1
from analysis import phase3d_inputs as inputs, phase3d_policy, phase3d_teacher
from analysis import run_v2_milestone3_realistic as m3, v2_milestone3_policy as legacy
from analysis.phase3a_replay import ACTION_FIELDS, BUDGET, _require
from analysis.phase3b_replay import PRIORITY_FIELDS
from analysis.phase3c_states import _prepared_context
from analysis.run_search_ablation import state_summary


_STATION_K0, _STATION_K4 = inputs.HEAD
_BRANCHES = {_STATION_K0: inputs.N[2:6], _STATION_K4: inputs.N[6:]}


def _frame(row, state, method, mother):
    env, frame = state['env'], row['frame']
    where = (row.get('load_scenario'), row.get('replicate_id'), frame, row['method'], method)
    _require(env.frame_count == frame == state['frame']
             and state_summary(env)['hash'] == row['state_hash'], 'wrong replay frame or state', where)
    _require(not mother or method == row['method'], 'wrong mother treatment', where)
    return where, _prepared_context(env)


def _science(search):
    return m3.canonical(legacy._archive_comparison_value(legacy.step2.scientific_projection(search)))


def _result(row, state, agent, action, context, where, mother):
    env, work = state['env'], state['work']
    legacy._check_search(agent, action, work, where)
    _require(env.frame_count == row['frame'] and state_summary(env)['hash'] == row['state_hash']
             and _prepared_context(env) == context, 'replay changed the prepared mother state', where)

    score = float(action['details']['true_dpp'])
    _require(action['details']['upper_objective_mode'] == 'true_dpp' and action['G1'] == score,
             'replay did not score active true-DPP', where)
    selected = {key: action[key].tolist() for key in ACTION_FIELDS}
    search = _science(action['search_record'])
    path, used, events = (search[key] for key in ('candidate_path', 'used', 'events'))
    _require(np.array_equal(action['l'], state['action']['l'])
             and used == len(path) == len({tuple(map(tuple, entry['b'])) for entry in path})
             == sum(event['new'] for event in events)
             and any(entry['b'] == selected['b'] and entry['active_score'] == score for entry in path),
             'replay candidate ledger or selected action differs', where)

    if mother:
        difference = legacy.step2.first_difference(search, _science(row['search_record']))
        _require(difference is None, f'mother search ledger differs at {difference[0] if difference else None}', where)
        _require(used == row['candidate_count'] and score == row['active_score']
                 and selected == {key: row['action'][key] for key in ACTION_FIELDS},
                 'mother evaluation count, action or active score differs', where)

    return dict(score=score, action=selected, path=path, search=search, used=used,
                solve_count=sum(event['new'] > 0 for event in events))


def teacher(row, state, method, permutation=None, *, mother=False):
    """Score a teacher order on the prepared frame with its own climb cache."""
    started = perf_counter()
    where, context = _frame(row, state, method, mother)
    _require(method in inputs.C, 'unknown replay teacher', where)
    env, work, rates = (state[key] for key in ('env', 'work', 'rates'))
    agent = phase3d_teacher.TeacherAgent(env.cfg, method, permutation=permutation)
    action = agent.select_action(env, work, *rates, t=row['frame'])
    action['search_record']['candidate_path'] = [
        {'b': item['b'].tolist(), 'active_score': float(item['G1'])}
        for item in agent.scored_actions.values()
    ]
    result = _result(row, state, agent, action, context, where, mother)
    result['seconds'] = perf_counter() - started
    return result


def neural(row, state, method, *, mother=False, override_mask=None):
    """Reuse the mother's ranking and committed LEO history for one quota search."""
    started = perf_counter()
    where, context = _frame(row, state, method, mother)
    mother_method = row['method']
    _require(method in _BRANCHES.get(mother_method, ()), 'wrong neural replay branch', where)
    _require(override_mask is None or (method == _STATION_K4 and not mother),
             'mask override requires a Station_K4 counterfactual', where)

    env, work, rates = (state[key] for key in ('env', 'work', 'rates'))
    saved, quota = row['search_record'], row['quota']
    _require(quota['head_sha256'] is not None and quota['head_sha256'] == row['head_before'],
             'mother decision head differs', where)
    logits = np.asarray(quota['logits'], dtype=float)
    mu = np.asarray(quota['mu'], dtype=float) if method in inputs.HEAD else None
    forecast = saved['forecast_total_leo']
    probability_bs = torch.sigmoid(-torch.as_tensor(logits, dtype=torch.float32, device='cpu')).numpy()
    override_k = quota['k'] if method == inputs.N[2] else None
    mask = None if override_mask is None else np.array(override_mask, copy=True)
    decoder = None

    def make_decoder(base_method, topk, forecast, *, budget, env, workload, local):
        nonlocal decoder
        n = topk.optional.sum(axis=1)
        _require(base_method == 'MultiScale' and budget == BUDGET
                 and np.array_equal(local, state['action']['l'])
                 and np.array_equal(topk.optional, state['optional'])
                 and np.array_equal(n, state['n']) and n.tolist() == quota['n'],
                 'reconstructed routing constraints or budget differ', where)
        decoder = phase3d_policy.QuotaDecoder(
            method, topk, forecast, budget=budget, env=env, workload=workload, local=local,
            logits=logits, n=n, mu=mu, override_k=override_k, override_mask=mask,
        )
        return decoder

    agent = legacy._shared_agent(env.cfg, p0.ONLINE, None, None, torch.device('cpu'), False)
    agent.leo_logits, agent.forecast = logits, forecast
    agent.committed_leo_by_bs[:] = state['committed_leo']
    with (phase1.treatment('MultiScale'),
          patch.object(phase1, 'Phase1HybridSearchDecoder', make_decoder),
          patch.object(agent, '_dnn_probabilities', return_value=(None, probability_bs))):
        action = agent.select_action(env, work, *rates, t=row['frame'])

    result = _result(row, state, agent, action, context, where, mother)
    search, path = result['search'], result['path']
    first_total = search['evaluated_batches'][0]
    _require(all(search[key] == saved[key] for key in PRIORITY_FIELDS)
             and search['phase1']['first_total'] == first_total,
             'reconstructed search priorities or first-round count differ', where)
    decoded = m3.canonical(legacy._archive_comparison_value({
        key: value.tolist() if isinstance(value, np.ndarray) else value
        for key, value in decoder.decoded.items()
    }))
    live_mu = None if decoder.mu is None else np.asarray(decoder.mu).tolist()
    target = decoded['target_mask']
    first_masks = [entry['b'] for entry in path[:first_total]]
    _require(decoded['k'] == quota['k'] and sum(decoded['q']) == decoded['k']
             and target in first_masks, 'wrong optional total, quota or first-round target', where)
    if mask is not None:
        _require(target == mask.tolist() and decoded['q'] == quota['q'],
                 'mask override did not preserve the mother quotas', where)
    if mother:
        _require(all(quota[key] == value for key, value in decoded.items()) and live_mu == quota['mu'],
                 'mother quota decode differs', where)

    result.update(k=decoded['k'], mu=live_mu, q=decoded['q'], target_mask=target,
                  target_score=path[first_masks.index(target)]['active_score'], first_masks=first_masks,
                  first_score=search['initial_G1'], target_selected=int(result['action']['b'] == target),
                  seconds=perf_counter() - started)
    return result
