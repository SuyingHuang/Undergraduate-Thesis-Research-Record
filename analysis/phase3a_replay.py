"""Replay Phase 3A's sealed Gated_DropDuplicate trajectories on CPU.

CSV frame numbers are zero-based. Demand changes are relative to the previous
frame. Channel statistics cover all users at the station. Action equality
includes both routing and frequencies. The analysis time and evaluation count
cover the two sampled branches. Fixed-action scoring advances and verifies the
archived trajectory on every frame.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import partial
import json
from multiprocessing import get_context
import os
from pathlib import Path
import tempfile
from time import perf_counter


MOTHER = 'Gated_DropDuplicate'
FRAMES = 512
STRIDE = 8
BUDGET = 16
TOL = 1e-12
ACTION_FIELDS = ('b', 'l', 'f_bs', 'f_sat')
CSV_NAME = 'counterfactual_states.csv'


def _require(condition, message, where):
    if not condition:
        raise ValueError(f'{message}: {where}')


def _search(env, work, rates, local, decoder, priorities):
    """Advisor replay loop with the production neighborhood and full action."""
    import numpy as np

    from analysis import v2_hybrid_search as hybrid
    from analysis.phase1_candidate_search import _mark_load_path

    env.prepare_frame()
    agent = hybrid.Milestone2Agent(env.cfg, hybrid.HYBRID, None, None, None,
                                   profile=False, cache_enabled=True)
    agent._begin_frame(decoder.budget)
    agent.reserved, agent.search_limit = 0, decoder.budget
    agent.scored_candidates, agent.scoring_seconds = 0, 0.
    agent.path = []
    prefixes = decoder.first_batch()
    cache = {}
    batches = [len(prefixes)]
    with hybrid._frame_station_cache(agent.bs_opt, True):
        agent._score_batch(env, work, rates, local, decoder.topk, prefixes, cache, 'search')
        first = best = hybrid._best_candidate(cache)
        swaps_first = False
        while agent.used < decoder.budget:
            batch = decoder.neighbor_batch(best['b'], *priorities, scored=cache,
                                           swaps_first=swaps_first)
            if not batch:
                break
            masks, moves = zip(*batch, strict=True)
            best, last = agent._score_batch(
                env, work, rates, local, decoder.topk, masks, cache, 'search',
                moves=moves, incumbent=best)
            batches.append(len(masks))
            if last is not None:
                swaps_first = last == 'flip'
    _mark_load_path(agent.path, decoder)
    keys = {np.asarray(item['b'], dtype=np.int8).tobytes() for item in agent.path}
    _require(1 <= agent.used == agent.scored_candidates == len(keys) == len(cache)
             == len(agent.path) == sum(batches) <= decoder.budget <= BUDGET
             and not any((agent.reserved, agent.cache_hits, agent.duplicate_inputs,
                          agent.truncated)), 'invalid unique evaluation ledger', env.frame_count)
    return {
        'action': {name: best[name].tolist() for name in ACTION_FIELDS},
        'score': float(best['G1']),
        'first_score': float(first['G1']),
        'first_masks': [mask.tolist() for mask in prefixes],
        'batches': batches,
        'path': agent.path,
        'used': agent.used,
    }


def _verify_mother(result, decoder, row, where):
    search = row['search_record']
    phase = search['phase1']
    saved = search['candidate_path']
    first_total = phase['first_total']
    decoded = decoder.phase1_record()
    _require(all(phase[key] == decoded[key] for key in
                 ('first_counts', 'first_kinds', 'load_index', 'load_unique',
                  'forecast_optional_k', 'available_optional_users'))
             and len(result['first_masks']) == first_total
             and result['first_masks'] == [item['b'] for item in saved[:first_total]],
             'mother first batch differs', where)
    _require(result['used'] == row['candidate_count'] == search['used'] == len(saved)
             and result['batches'] == search['evaluated_batches'],
             'mother evaluation counts differ', where)
    for index, (actual, expected) in enumerate(zip(result['path'], saved, strict=True)):
        _require(actual == expected, 'mother candidate path entry differs', (*where, index))
    _require(result['action'] == {key: row['action'][key] for key in ACTION_FIELDS}
             and result['first_score'] == search['initial_G1'] == phase['first_batch_best_score']
             and result['score'] == row['active_score'] == phase['final_best_score'],
             'mother final action or score differs', where)


def _ratio(values):
    low = float(min(values))
    return None if low == 0 else float(max(values)) / low


def _predecision(env, work, rates, local, means, demand, rolling, history, search, decoder):
    import numpy as np

    from analysis.v2_hybrid_search import get_input_vector

    topk = decoder.topk
    k = decoder.forecast_optional_k
    prefix = topk.prefix(k)
    load_mask = decoder._load_mask(k)
    rank = list(topk.ranking)
    previous = history.demand[-1] if history.demand else [0.] * len(demand)
    errors = list(history.errors)
    sat_queue = env.Q_sat
    fields = {
        'rolling_ratio': _ratio(rolling),
        'current_ratio': _ratio(demand),
        'forecast_total_leo': search['forecast_total_leo'],
        'forecast_optional_k': k,
        'eligible_optional_users': decoder.available,
        'forced_sat_users': decoder.mandatory,
        'prediction_error_history_length': len(errors),
        'previous_prediction_errors': errors,
        'historical_median_bias': history.median_bias(),
        'ranked_optional_flat_indices': rank,
        'ranked_optional_stations': [user // env.cfg.J for user in rank],
        'topk_mask': prefix.tolist(),
        'load_mask': load_mask.tolist(),
        'topk_load_mask_hamming': int(np.count_nonzero(prefix != load_mask)),
        'load_priority_station': decoder.priority_station,
        'predecision_features': {
            'workload_bits': work.tolist(),
            'local_mask': local.tolist(),
            'eligible_sat_mask': topk.eligible.tolist(),
            'optional_sat_mask': topk.optional.tolist(),
            'forced_sat_mask': topk.forced_leo.tolist(),
            'Q_bs_bits': env.Q_bs.tolist(),
            'Q_sat_bits': sat_queue.tolist(),
            'E_bs_j': env.E_BS.tolist(),
            'T_bs_left_prev_s': env.T_BS_left_prev.tolist(),
            'L_bs_left_prev_bits': env.L_BS_left_prev_vec.tolist(),
            'old_bs_backlog_age': env.old_bs_backlog_age.tolist(),
            'old_bs_previous_shares': env.old_bs_previous_shares.tolist(),
            'sat_ledger_bits': [item.tolist() for item in env.sat_ledger],
            'R_bs_bps': rates[0].tolist(),
            'R_sat_bps': rates[1].tolist(),
            'T_prop_s': rates[2].tolist(),
            'actor_input': get_input_vector(work, env.Q_bs, sat_queue, env.E_BS,
                                            env.T_BS_left_prev, rates[0], rates[1],
                                            T_prop=rates[2], tau=env.cfg.tau)[0].tolist(),
            'station_order': search['station_order'],
            'priority_add_by_bs': search['priority_add_by_bs'],
            'priority_drop_by_bs': search['priority_drop_by_bs'],
            'committed_leo_users_by_bs': search['committed_leo_users_by_bs'],
            'optional_leo_pressure': search['optional_leo_pressure'],
            'past_station_demand_bits': history.demand[-(STRIDE - 1):],
        },
    }
    for station in range(env.cfg.I):
        prior = previous[station]
        station_fields = {
            'workload_bits': float(work[station].sum()),
            'nominal_user_workload_mbit': float(means[station]),
            'demand_bits': float(demand[station]),
            'rolling_demand_bits': float(rolling[station]),
            'demand_change_rate': None if prior == 0 else float(demand[station] - prior) / prior,
            'physical_bs_backlog_bits': float(env.Q_bs[station].sum()),
            'energy_virtual_queue_j': float(env.E_BS[station]),
            'sat_backlog_bits': float(sat_queue[station].sum()),
            'optional_users': int(topk.optional[station].sum()),
            'eligible_sat_users': int(topk.eligible[station].sum()),
            'forced_sat_users': int(topk.forced_leo[station].sum()),
            'ranked_optional_users': fields['ranked_optional_stations'].count(station),
            'topk_optional_users': int(np.count_nonzero(topk.optional[station] & (prefix[station] == 0))),
            'load_optional_users': int(np.count_nonzero(topk.optional[station] & (load_mask[station] == 0))),
            'load_pressure_bits': decoder.pressure_bits[station],
        }
        for name, matrix in zip(('bs_rate_bps', 'sat_rate_bps', 'prop_delay_s'), rates, strict=True):
            values = matrix[station]
            for stat in ('min', 'mean', 'max', 'std'):
                station_fields[f'{name}_{stat}'] = float(getattr(values, stat)())
        fields.update({f'bs{station}_{key}': value for key, value in station_fields.items()})
    return fields


def _sample(env, work, rates, action, row, means, demand, rolling, history, where):
    import numpy as np

    from analysis.phase11_replay import _topk
    from analysis.phase1_candidate_search import Phase1HybridSearchDecoder
    from analysis.run_search_ablation import state_summary

    started = perf_counter()
    search = row['search_record']
    phase = search['phase1']
    enabled = phase['gate_enabled']
    _require(type(enabled) is bool and search['budget'] == BUDGET, 'invalid archived gate or budget', where)
    topk = _topk(row, work, action)
    local = action['l']
    decoders = {
        label: Phase1HybridSearchDecoder(
            method, topk, search['forecast_total_leo'], budget=BUDGET,
            env=env, workload=work, local=local)
        for label, method in (('OFF', 'MultiScale'), ('ON', 'MultiScale_LoadAware'))
    }
    priorities = (search['station_order'], search['priority_add_by_bs'], search['priority_drop_by_bs'])
    fields = _predecision(env, work, rates, local, means, demand, rolling, history, search, decoders['ON'])
    mother, alternative = ('ON', 'OFF') if enabled else ('OFF', 'ON')
    results = {}
    for label in (mother, alternative):
        result = results[label] = _search(env, work, rates, local, decoders[label], priorities)
        _require(env.frame_count == row['frame'] and state_summary(env)['hash'] == row['state_hash'],
                 'counterfactual changed the mother state', (*where, label))
        if label == mother:
            _verify_mother(result, decoders[label], row, where)

    off, on = results['OFF'], results['ON']
    delta = off['score'] - on['score']
    winner = 'TIE' if abs(delta) <= TOL else ('ON' if delta > 0 else 'OFF')
    fields.update(
        gate_enabled=int(enabled), gate_reason=phase['gate_reason'], delta_j=delta,
        first_delta_j=off['first_score'] - on['first_score'], mother_exact=1,
        same_action=int(off['action'] == on['action']), winner=winner,
        gate_correct=None if winner == 'TIE' else int(winner == mother),
        regret=row['active_score'] - min(off['score'], on['score']),
        load_unique=int(decoders['ON'].load_unique),
        analysis_evaluations=off['used'] + on['used'],
    )
    for label, result in results.items():
        side = label.lower()
        mask = result['action']['b']
        leo = (np.asarray(mask) == 0) & (local == 0) & (work > 0)
        fields.update({f'{side}_bs{i}': int(count) for i, count in enumerate(leo.sum(axis=1))})
        fields.update({
            f'{side}_score': result['score'],
            f'{side}_first_score': result['first_score'],
            f'{side}_gain': result['first_score'] - result['score'],
            f'{side}_used': result['used'],
            f'{side}_mask': mask,
            f'{side}_first_masks': result['first_masks'],
            f'{side}_batch_sizes': result['batches'],
            f'{side}_path': [{key: entry[key] for key in ('b', 'active_score', 'move')}
                            for entry in result['path']],
        })
    fields['analysis_seconds'] = perf_counter() - started
    return fields


def replay_job(s, r, rows, case):
    """Verify and sample raw policy rows or annotated chunk rows from frame zero."""
    import numpy as np

    from analysis import p0_experiment as p0
    from analysis import phase3a_inputs as inputs
    from analysis import v2_milestone3_policy as policy
    from analysis.phase11_replay import _fixed_action
    from analysis.phase2_search import History, _record_committed, _station_demand_bits
    from analysis.run_search_ablation import make_env, state_summary
    from core.agents.lda_agent import LDAAgent

    binding = inputs.binding(r)
    identity = {'load_scenario': s, **binding}
    horizon = len(case.workloads)
    _require(case.scenario == 'S1' and case.seed == binding['policy_seed']
             and 0 < len(rows) == horizon == len(case.hashes) <= FRAMES,
             'invalid mother case or horizon', (s, r))
    _, cfg, _ = p0.configure(case, p0.ONLINE)
    cfg.dnn_device = 'cpu'
    policy.set_seed(binding['policy_seed'], use_cuda=False)
    env = make_env(cfg, binding['channel_seed'])
    scorer = object.__new__(LDAAgent)
    scorer.cfg = cfg
    scorer._configure_paoi_ablation()
    observer, history = p0.Observer(), History()
    nominal = inputs.means(s, r)
    samples = []
    for frame, row in enumerate(rows):
        where = (s, r, MOTHER, frame)
        _require(row['frame'] == frame and row['scenario'] == case.scenario
                 and row['seed'] == case.seed and row['method'] == MOTHER
                 and all(row.get(key, value) == value for key, value in identity.items()),
                 'archive row identity differs', where)
        work, rates, exogenous = policy._inputs(case, env, frame, where)
        before, state_hash = policy._state(env)
        _require(env.frame_count == frame and state_hash == row['state_hash']
                 and exogenous['exogenous_hash'] == row['exogenous_hash'],
                 'pre-decision state or exogenous hash differs', where)
        action = {key: np.asarray(row['action'][key]) for key in ACTION_FIELDS}
        _fixed_action(scorer, policy, env, work, rates, action, where)
        _require(action['G1'] == row['active_score'] and state_summary(env)['hash'] == state_hash,
                 'fixed archived action score or state differs', where)
        routes = policy._routes(env, work, rates, action, where)

        search = action['search_record'] = row['search_record']
        phase = search['phase1']
        demand = _station_demand_bits(work, action['l'])
        rolling = history.rolling_demand(demand)
        _require(demand.tolist() == phase['station_demand_bits']
                 and rolling.tolist() == phase['rolling_station_demand_bits']
                 and history.errors == phase['previous_prediction_errors'],
                 'archived demand or strictly past prediction history differs', where)
        if frame % STRIDE == STRIDE - 1:
            samples.append({
                'scenario': s, **binding, 'frame': frame, 'state_hash': state_hash,
                'protocol_scenario': case.scenario, 'method': MOTHER,
                'exogenous_hash': exogenous['exogenous_hash'],
                **_sample(env, work, rates, action, row, nominal[frame],
                          demand, rolling, history, where),
            })
        committed = policy._commit(env, frame, work, action, routes, before, observer, where)
        _require(committed['after_state_hash'] == row['after_state_hash']
                 and committed['active_score'] == row['active_score'],
                 'committed state or active score differs', where)
        _record_committed(history, env, work, action, committed)
    return samples


def _read_job(job, *, identity, gate, receipts, weights):
    from analysis import phase3a_inputs as inputs
    from analysis import phase3a_policy
    from analysis import run_v2_milestone3_realistic as m3

    s, r, method = job
    path = inputs.chunk(*job)
    m3.check_receipt(inputs.OUT, receipts[f'{s}/{r}/{method}'], path)
    doc = m3.read_sealed(path)
    binding = inputs.binding(r)
    weight = weights[binding['model_seed']]
    _require(doc['job'] == list(job) and doc['binding'] == binding
             and doc['identity'] == identity and doc['gate'] == gate and doc['weight'] == weight,
             'sealed mother chunk binding differs', job)
    rows = doc['records']
    _require(isinstance(rows, list) and len(rows) == FRAMES, 'incomplete mother chunk', job)
    row_identity = {'load_scenario': s, **binding}
    _require(all(all(row.get(key) == value for key, value in row_identity.items()) for row in rows),
             'sealed mother row binding differs', job)
    case = inputs.case_for(s, r, frames=FRAMES)
    phase3a_policy.verify(rows, case, method, weight, formal=True)
    samples = replay_job(s, r, rows, case)
    _require([row['frame'] for row in samples] == list(range(7, FRAMES, STRIDE)),
             'mother sample frames differ', job)
    return samples


def _csv_value(value):
    if isinstance(value, (dict, list)):
        return json.dumps(value, separators=(',', ':'), allow_nan=False)
    return value


def _write_csv(path, batches):
    required = (
        'scenario', 'replicate_id', 'model_seed', 'frame', 'state_hash', 'gate_enabled',
        'rolling_ratio', 'current_ratio', 'off_score', 'on_score', 'delta_j',
        'first_delta_j', 'off_gain', 'on_gain', 'off_used', 'on_used', 'mother_exact',
        'same_action', 'winner', 'gate_correct', 'regret', 'load_unique',
        'off_bs0', 'on_bs0', 'off_bs1', 'on_bs1', 'off_bs2', 'on_bs2', 'off_mask', 'on_mask',
    )
    temporary = None
    count = 0
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', newline='',
                                         dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            writer = None
            for rows in batches:
                for row in rows:
                    if writer is None:
                        fields = (*required, *sorted(row.keys() - set(required)))
                        writer = csv.DictWriter(stream, fieldnames=fields)
                        writer.writeheader()
                    _require(set(row) == set(writer.fieldnames), 'CSV row schema differs', count)
                    writer.writerow({key: _csv_value(value) for key, value in row.items()})
                    count += 1
        _require(count == 5120, 'formal sample count differs', count)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def run(workers=16):
    _require(workers > 0, 'worker count must be positive', workers)
    os.environ.update(CUDA_VISIBLE_DEVICES='', LDA_DEVICE='cpu')
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[name] = '1'

    from analysis import phase3a_inputs as inputs
    from analysis import phase3a_policy
    from analysis import run_v2_milestone3_realistic as m3

    science_path = m3.contained(inputs.OUT, inputs.OUT / 'science.json')
    science = m3.read_sealed(science_path)
    all_jobs = list(inputs.jobs())
    m3.product(all_jobs, ((s, r, method) for s in inputs.SCENARIOS
                          for r in range(10) for method in inputs.METHODS), 'Phase 3A jobs')
    jobs = [job for job in all_jobs if job[2] == MOTHER]
    receipts = science['chunks']
    _require(len(jobs) == len(set(jobs)) == 80
             and set(receipts) == {f'{s}/{r}/{method}' for s, r, method in all_jobs},
             'sealed science job product differs', science_path)
    gate = science['gate']
    if isinstance(gate, dict) and {'path', 'bytes', 'sha256'} == gate.keys():
        m3.check_receipt(inputs.OUT, gate, inputs.OUT / gate['path'])
    read = partial(_read_job, identity=science['identity'], gate=gate,
                   receipts={f'{s}/{r}/{method}': receipts[f'{s}/{r}/{method}']
                             for s, r, method in jobs},
                   weights=phase3a_policy.weights())
    path = m3.target(inputs.OUT, inputs.OUT / CSV_NAME)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn')) as pool:
        _write_csv(path, pool.map(read, jobs))
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=16)
    print(run(parser.parse_args(argv).workers))


if __name__ == '__main__':
    main()
