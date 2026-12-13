"""Score four quota counterfactuals at a prepared Phase 3C mother frame."""
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from analysis import p0_experiment as p0, phase1_candidate_search as phase1
from analysis import phase3b_model, phase3c_policy, v2_milestone3_policy as legacy
from analysis.phase3a_replay import ACTION_FIELDS, BUDGET, _require
from analysis.phase3b_replay import PRIORITY_FIELDS, _verify_mother
from analysis.run_search_ablation import state_summary


_MOTHERS = {'CF1': 'Station_K0_SD', 'CF2': 'Station_QSum'}


def _search(row, state, method, logits, mu, where, *, override_k=None, mother=False):
    started = perf_counter()
    env, work, rates = (state[key] for key in ('env', 'work', 'rates'))
    saved = row['search_record']
    forecast = saved['forecast_total_leo']
    probability_bs = torch.sigmoid(-torch.as_tensor(logits, dtype=torch.float32, device='cpu')).numpy()
    decoder = None

    def make_decoder(base_method, topk, forecast, *, budget, env, workload, local):
        nonlocal decoder
        n = topk.optional.sum(axis=1)
        _require(base_method == 'MultiScale' and budget == BUDGET
                 and np.array_equal(local, state['action']['l'])
                 and np.array_equal(topk.optional, state['optional'])
                 and np.array_equal(n, state['n']) and n.tolist() == row['quota']['n'],
                 'reconstructed routing constraints or budget differ', where)
        decoder = phase3c_policy.QuotaDecoder(
            method, topk, forecast, budget=budget, env=env, workload=workload, local=local,
            logits=logits, n=n, mu=mu, override_k=override_k,
        )
        return decoder

    agent = legacy._shared_agent(env.cfg, p0.ONLINE, None, None, torch.device('cpu'), False)
    agent.leo_logits, agent.forecast = logits, forecast
    agent.committed_leo_by_bs[:] = state['committed_leo']
    with (phase1.treatment('MultiScale'),
          patch.object(phase1, 'Phase1HybridSearchDecoder', make_decoder),
          patch.object(agent, '_dnn_probabilities', return_value=(None, probability_bs))):
        action = agent.select_action(env, work, *rates, t=row['frame'])
    legacy._check_search(agent, action, work, where)
    _require(env.frame_count == row['frame'] and state_summary(env)['hash'] == row['state_hash'],
             'sampled branch changed the mother state', where)

    search = action['search_record']
    first_total = search['evaluated_batches'][0]
    _require(all(search[key] == saved[key] for key in PRIORITY_FIELDS)
             and search['phase1']['first_total'] == first_total,
             'reconstructed search priorities or first-round count differ', where)
    score = float(action['details']['true_dpp'])
    _require(action['details']['upper_objective_mode'] == 'true_dpp' and action['G1'] == score,
             'search did not score active true-DPP', where)

    selected = {key: action[key].tolist() for key in ACTION_FIELDS}
    path = search['candidate_path']
    first_masks = [entry['b'] for entry in path[:first_total]]
    decoded = {key: value.tolist() if isinstance(value, np.ndarray) else value
               for key, value in decoder.decoded.items()}
    target = decoded['target_mask']
    _require(target in first_masks, 'quota target absent from first round', where)
    if mother:
        expected_k = decoded['k0' if method == 'Station_K0_SD' else 'kq']
        _require(decoded['k'] == expected_k
                 and all(row['quota'][key] == value for key, value in decoded.items()),
                 'mother quota decode differs', where)
        _verify_mother(dict(action=selected, score=score, search=search), row, where)

    return dict(k=decoded['k'], mu=decoder.mu.tolist(), q=decoded['q'], first_masks=first_masks,
                first_score=search['initial_G1'], score=score, action=selected, path=path,
                used=search['used'], target_selected=int(selected['b'] == target),
                solve_count=sum(event['new'] > 0 for event in search['events']),
                seconds=perf_counter() - started)


def sample(group, row, frame_state, alternatives):
    """Replay A exactly, then score B, C and D with separate 16-mask budgets."""
    started = perf_counter()
    where = (group, row.get('load_scenario'), row.get('replicate_id'), row['frame'])
    _require(group in _MOTHERS and row['method'] == _MOTHERS[group]
             and frame_state['frame'] == row['frame'], 'wrong replay mother or frame', where)
    quota = row['quota']
    _require(quota['head_sha256'] is not None and quota['head_sha256'] == row['head_before'],
             'mother decision head differs', where)
    method = row['method']
    logits = np.asarray(quota['logits'], dtype=float)
    live = np.asarray(quota['mu'], dtype=float)
    branches = {'A': _search(row, frame_state, method, logits, live, (*where, 'A'),
                             override_k=quota['k'], mother=True)}

    anchor = np.asarray(alternatives['anchor_initial_mu'], dtype=float)
    if group == 'CF1':
        initial = np.asarray(alternatives['live_initial_mu'], dtype=float)
        variants = ((method, initial, None), (method, anchor, None), ('Uniform_K0', None, None))
    else:
        search = row['search_record']
        _, anchor_k = phase3b_model.optional_totals(
            search['forecast_total_leo'], search['phase1']['mandatory'], quota['n'], anchor,
        )
        variants = ((method, anchor, quota['k']), (method, live, anchor_k), (method, anchor, anchor_k))

    for label, (branch_method, mu, k) in zip('BCD', variants, strict=True):
        branches[label] = _search(row, frame_state, branch_method, logits, mu, (*where, label), override_k=k)

    totals = [branch['k'] for branch in branches.values()]
    return dict(**branches, mother_exact=1, threshold_crossed=min(totals) < 7 <= max(totals),
                analysis_evaluations=sum(branch['used'] for branch in branches.values()),
                analysis_seconds=perf_counter() - started)
