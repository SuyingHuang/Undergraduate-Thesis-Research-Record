"""Replay sealed Phase 3B S1 states with the original true-DPP search.

Frames are zero-based. Station is ON, Global is OFF, and positive deltas favor
Station. The rolling ratio uses the current frame and up to seven prior commits.
Analysis time and evaluation counts cover the two sampled branches.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import csv
from functools import partial
import json
from math import fsum
from multiprocessing import get_context
import os
from pathlib import Path
from statistics import median
import tempfile
from time import perf_counter
from unittest.mock import patch

from analysis.phase3a_replay import ACTION_FIELDS, BUDGET, FRAMES, TOL, _csv_value, _ratio, _require


MOTHER = 'Station_QSum'
CONTROL = 'Global_QSum'
STATES = 'counterfactual_states.csv'
SUMMARY = 'counterfactual_summary.csv'
PRIORITY_FIELDS = ('station_order', 'priority_add_by_bs', 'priority_drop_by_bs',
                   'committed_leo_users_by_bs', 'optional_leo_pressure',
                   'ranked_optional_flat_indices')


def _search(env, work, rates, row, method, logits, mu, committed_leo, where):
    """Feed the archived actor outputs into the original hybrid search."""
    import torch

    from analysis import p0_experiment as p0, phase1_candidate_search as phase1
    from analysis import v2_milestone3_policy as legacy
    from analysis.phase3b_policy import QuotaDecoder

    forecast = row['search_record']['forecast_total_leo']
    probability_bs = torch.sigmoid(-torch.as_tensor(logits, dtype=torch.float32)).numpy()

    def decoder_factory(base_method, topk, forecast, *, budget, env, workload, local):
        _require(base_method == 'MultiScale', 'wrong replay base treatment', where)
        return QuotaDecoder(method, topk, forecast, budget=budget, env=env, workload=workload,
                            local=local, logits=logits, n=topk.optional.sum(axis=1), mu=mu)

    agent = legacy._shared_agent(env.cfg, p0.ONLINE, None, None, torch.device('cpu'), False)
    agent.leo_logits, agent.forecast = logits, forecast
    agent.committed_leo_by_bs[:] = committed_leo
    with (phase1.treatment('MultiScale'),
          patch.object(phase1, 'Phase1HybridSearchDecoder', decoder_factory),
          patch.object(agent, '_dnn_probabilities', return_value=(None, probability_bs))):
        action = agent.select_action(env, work, *rates, t=row['frame'])
    legacy._check_search(agent, action, work, where)
    search = action['search_record']
    _require(all(search[key] == row['search_record'][key] for key in PRIORITY_FIELDS)
             and search['phase1']['first_total'] == search['evaluated_batches'][0],
             'reconstructed search priorities or first-round count differ', where)
    active = float(action['details']['true_dpp'])
    _require(action['details']['upper_objective_mode'] == 'true_dpp' and action['G1'] == active,
             'search did not score active true-DPP', where)
    return dict(action={key: action[key].tolist() for key in ACTION_FIELDS},
                score=active, search=search)


def _verify_mother(result, row, where):
    actual, saved = result['search'], row['search_record']
    path = actual['candidate_path']
    _require(actual['used'] == row['candidate_count'] == len(path) == len(saved['candidate_path']),
             'mother evaluation counts differ', where)
    for index, (entry, expected) in enumerate(zip(path, saved['candidate_path'], strict=True)):
        _require(entry == expected, 'mother candidate path entry differs', (*where, index))

    phase = saved['phase1']
    scores = dict(first_batch_best_score=actual['initial_G1'], final_best_score=result['score'])
    _require(actual['phase1'] == {key: value for key, value in phase.items() if key not in scores}
             and all(phase.get(key, value) == value for key, value in scores.items()),
             'mother first-round ledger differs', where)
    excluded = {'candidate_path', 'phase1', 'timing_seconds', 'events'}
    _require({key: value for key, value in actual.items() if key not in excluded}
             == {key: value for key, value in saved.items() if key not in excluded},
             'mother search ledger differs', where)
    _require(
        [{key: value for key, value in event.items() if key != 'seconds'} for event in actual['events']]
        == [{key: value for key, value in event.items() if key != 'seconds'} for event in saved['events']],
        'mother scoring events differ', where)
    _require(result['action'] == {key: row['action'][key] for key in ACTION_FIELDS}
             and result['score'] == row['active_score'], 'mother action or score differs', where)


def _sample(env, work, rates, action, row, rolling, committed_leo, where):
    import numpy as np

    from analysis.run_search_ablation import state_summary
    from analysis.scale_3x10_topk_decoder import TopKDecoder

    started = perf_counter()
    quota = row['quota']
    logits, mu = (np.asarray(quota[name], dtype=float) for name in ('logits', 'mu'))
    local = action['l']
    topk = TopKDecoder(logits, local, work)
    targets = {side: quota[key] for side, key in (('station', 'target_mask'), ('global', 'global_mask'))}
    _require(topk.eligible.tolist() == row['eligible_sat_mask']
             and topk.forced_leo.tolist() == row['forced_sat_mask'],
             'mother routing constraints differ', where)

    branches = {}
    for side, method in (('station', MOTHER), ('global', CONTROL)):
        result = branches[side] = _search(env, work, rates, row, method, logits, mu,
                                           committed_leo, (*where, side))
        search = result['search']
        first_masks = [item['b'] for item in search['candidate_path'][:search['evaluated_batches'][0]]]
        _require(targets[side] in first_masks, 'quota target absent from first round', (*where, side))
        _require(env.frame_count == row['frame'] and state_summary(env)['hash'] == row['state_hash'],
                 'sampled branch changed the mother state', (*where, side))
        if method == MOTHER:
            _verify_mother(result, row, where)
        result['first_masks'] = first_masks

    station, global_ = branches['station'], branches['global']
    delta = global_['score'] - station['score']
    first_delta = global_['search']['initial_G1'] - station['search']['initial_G1']
    fields = dict(
        kq=quota['kq'], rolling_ratio=_ratio(rolling), delta_j=delta, first_delta_j=first_delta,
        winner='TIE' if abs(delta) <= TOL else ('STATION' if delta > 0 else 'GLOBAL'),
        same_action=int(global_['action'] == station['action']),
        same_mask=int(global_['action']['b'] == station['action']['b']),
        station_unique=int(targets['station'] != targets['global']),
        station_corrected=int(station['score'] < station['search']['initial_G1']),
        station_target_selected=int(station['action']['b'] == targets['station']),
        mother_exact=1, quota=quota, rolling_station_demand_bits=rolling.tolist(),
        analysis_evaluations=sum(result['search']['used'] for result in branches.values()),
    )
    for side, result in branches.items():
        search = result['search']
        mask = result['action']['b']
        target = targets[side]
        leo = (np.asarray(mask) == 0) & (local == 0) & (work > 0)
        fields.update({f'{side}_{key}': value for key, value in dict(
            method=search['phase1']['method'], score=result['score'],
            first_score=search['initial_G1'], gain=search['initial_G1'] - result['score'],
            used=search['used'], mask=mask, action=result['action'], path=search['candidate_path'],
            first_masks=result['first_masks'], target_mask=target,
            batch_sizes=search['evaluated_batches'], neighbor_batches=search['neighbor_batches'],
            successful_moves=search['successful_moves'], bs_cache=search['bs_cache'],
            target_q=(topk.optional & (np.asarray(target) == 0)).sum(axis=1).tolist(),
            leo_by_bs=leo.sum(axis=1).tolist(),
            optional_leo_by_bs=(topk.optional & (np.asarray(mask) == 0)).sum(axis=1).tolist(),
        ).items()})
    fields['analysis_seconds'] = perf_counter() - started
    return fields


def _replay(s, r, rows, case, binding, frames):
    import numpy as np

    from analysis import p0_experiment as p0, v2_milestone3_policy as legacy
    from analysis.phase11_replay import _fixed_action
    from analysis.phase2_search import History, _station_demand_bits
    from analysis.run_search_ablation import make_env, state_summary
    from core.agents.lda_agent import LDAAgent

    _, cfg, _ = p0.configure(case, p0.ONLINE)
    cfg.dnn_device = 'cpu'
    legacy.set_seed(binding['policy_seed'], use_cuda=False)
    env = make_env(cfg, binding['channel_seed'])
    scorer = object.__new__(LDAAgent)
    scorer.cfg = cfg
    scorer._configure_paoi_ablation()
    observer, history = p0.Observer(), History()
    committed_leo = np.zeros(cfg.I, dtype=np.int64)
    samples = []
    for frame, row in enumerate(rows):
        where = (s, r, MOTHER, frame)
        _require((row['scenario'], row['seed'], row['method'], row['frame'], row['arm'])
                 == ('S1', case.seed, MOTHER, frame, 'legacy')
                 and type(row['frame']) is int and type(row['seed']) is int
                 and type(row.get('policy_seed')) is int and row['policy_seed'] == case.seed
                 and row.get('load_scenario', s) == s
                 and all(key not in row or (type(row[key]) is int and row[key] == value)
                         for key, value in binding.items()),
                 'mother row identity differs', where)
        work, rates, exogenous = legacy._inputs(case, env, frame, where)
        before, state_hash = legacy._state(env)
        _require(env.frame_count == frame and state_hash == row['state_hash']
                 and exogenous['exogenous_hash'] == row['exogenous_hash'] == legacy.base.hash_inputs(row),
                 'pre-decision state or inputs differ', where)
        action = {key: np.asarray(row['action'][key]) for key in ACTION_FIELDS}
        _fixed_action(scorer, legacy, env, work, rates, action, where)
        _require(action['details']['upper_objective_mode'] == 'true_dpp'
                 and action['G1'] == action['details']['true_dpp'] == row['active_score']
                 and state_summary(env)['hash'] == state_hash,
                 'fixed-action scoring differs from mother evidence', where)
        routes = legacy._routes(env, work, rates, action, where)
        demand = _station_demand_bits(work, action['l'])
        if frame in frames:
            samples.append(dict(scenario=s, **binding, frame=frame, state_hash=state_hash,
                                protocol_scenario='S1', method=MOTHER,
                                exogenous_hash=exogenous['exogenous_hash'],
                                **_sample(env, work, rates, action, row, history.rolling_demand(demand),
                                          committed_leo, where)))
        committed = legacy._commit(env, frame, work, action, routes, before, observer, where)
        _require(all(committed[key] == row[key] for key in
                     ('after_state_hash', 'active_score', 'leo_users_by_bs', 'true_dpp_accepted')),
                 'committed mother action or state differs', where)
        committed_leo += committed['leo_users_by_bs']
        history.commit(demand, None, None, None, committed['true_dpp_accepted'])
    return samples


def replay_job(s, r, rows, case):
    """Replay a development prefix with the exact historical Phase 3A inputs."""
    import numpy as np

    from analysis import phase3a_inputs as historical, phase3b_inputs as inputs
    from analysis.phase3b_policy import _verify_quota
    from analysis.run_v2_milestone3_realistic import SEEDS, is_sha

    where = (s, r, MOTHER)
    horizon = len(rows)
    _require(type(r) is int and r in range(10) and s in inputs.SCENARIOS
             and case.scenario == 'S1' and type(case.seed) is int
             and (case.cfg.channel_backend, case.cfg.sim_frames, case.cfg.I, case.cfg.J)
             == ('legacy', horizon, 3, 10) and case.pass_mask is None
             and case.legacy_tape is not None
             and 0 < horizon == len(case.workloads) == len(case.hashes) == len(case.legacy_tape) <= FRAMES,
             'invalid mother case or horizon', where)
    seed = SEEDS[r % len(SEEDS)]
    binding = historical.binding(r)
    _require(binding == dict(replicate_id=r, model_seed=seed, policy_seed=seed,
                             workload_seed=41000 + r, channel_seed=31000 + r)
             and all(type(value) is int for value in binding.values()) and case.seed == seed,
             'historical seed binding differs', where)
    reference = historical.case_for(s, r, frames=horizon)
    _require(np.array_equal(case.workloads, reference.workloads)
             and tuple(case.hashes) == tuple(reference.hashes)
             and all(all(np.array_equal(entry[key], expected[key]) for key in ('R_bs', 'R_sat', 'T_prop'))
                     and all(np.array_equal(a, b) for a, b in
                             zip(entry['rng_state'], expected['rng_state'], strict=True))
                     for entry, expected in zip(case.legacy_tape, reference.legacy_tape, strict=True)),
             'case does not match the historical workload and radio tape', where)
    head = rows[0].get('initial_head_sha256')
    _require(is_sha(head) and rows[-1].get('final_head_sha256') == head, 'mother head hash differs', where)
    for row in rows:
        _verify_quota(row, MOTHER, head)
    return _replay(s, r, rows, case, binding, set(inputs.sample_frames(s, r)))


def _sample_manifest(inputs, path, bindings):
    from analysis import run_v2_milestone3_realistic as m3

    expected = {}
    for index, s in enumerate(inputs.SCENARIOS):
        for r in bindings:
            frames = tuple(8 * block + (block + 3 * r + index) % 8 for block in range(64))
            _require(tuple(inputs.sample_frames(s, r)) == frames, 'input sample schedule differs', (s, r))
            expected[s, r] = frames
    actual = []
    with path.open(newline='', encoding='utf-8') as stream:
        reader = csv.DictReader(stream, strict=True)
        columns = reader.fieldnames or []
        _require(len(set(columns)) == len(columns) and {'replicate_id', 'frame'} <= set(columns)
                 and {'scenario', 'load_scenario'}.intersection(columns),
                 'invalid sample manifest header', path)
        for row in reader:
            where = (path, reader.line_num)
            _require(None not in row and None not in row.values(), 'invalid sample row width', where)
            s = row.get('load_scenario', row.get('scenario'))
            r, frame = int(row['replicate_id']), int(row['frame'])
            _require((s, r) in expected and row.get('scenario', s) in (s, 'S1')
                     and row.get('protocol_scenario', 'S1') == 'S1'
                     and all(key not in row or int(row[key]) == value for key, value in bindings[r].items()),
                     'invalid sample manifest binding', where)
            actual.append((s, r, frame))
    m3.product(actual, ((s, r, frame) for (s, r), frames in expected.items() for frame in frames),
               'Phase 3B sample manifest')
    return expected


def _read_job(job, *, identity, receipts, bindings, weights, heads, hashes, manifest):
    from analysis import phase3b_inputs as inputs, phase3b_policy as policy
    from analysis import run_v2_milestone3_realistic as m3
    from analysis.phase3a_run import _case
    from analysis.phase3b_run import _verify_rows

    s, r, method = job
    key = f'{s}/{r}/{method}'
    receipt = receipts[key]
    path = m3.check_receipt(inputs.OUT, receipt, inputs.chunk(*job))
    doc = m3.read_sealed(path)
    binding = bindings[r]
    seed = binding['model_seed']
    weight, head = weights[seed], heads[seed]
    metadata = dict(job=list(job), binding=binding, identity=identity, weight=weight, head=head)
    _require(all(name in doc and m3.checksum(doc[name]) == m3.checksum(value)
                 for name, value in metadata.items()), 'sealed mother binding differs', key)
    gate = doc['gate']
    m3.verify_gate(inputs.OUT, inputs.OUT, gate)
    rows = doc['records']
    case = _case(inputs, s, r, binding, hashes[f'{s}/{r}'])
    _verify_rows(policy, rows, case, job, binding, weight, head, None)
    frames = manifest[s, r]
    samples = _replay(s, r, rows, case, binding, set(frames))
    _require(tuple(row['frame'] for row in samples) == frames
             and all(row['global_used'] == row['station_used'] == BUDGET for row in samples),
             'formal sample frames or unique evaluation budgets differ', key)
    for row in samples:
        row.update(science_identity=identity, mother_receipt=receipt, mother_gate=gate)
    return samples, gate


def _summary(rows, windows):
    from analysis.phase3a_value import BINS, _bin, _rate

    def metrics(group):
        count = len(group)
        wins = sum(row['winner'] == 'STATION' for row in group)
        losses = sum(row['winner'] == 'GLOBAL' for row in group)
        result = dict(count=count, station_wins=wins, ties=count - wins - losses,
                      global_wins=losses, non_ties=wins + losses,
                      non_tie_rate=_rate(wins + losses, count))
        for name in ('delta_j', 'first_delta_j'):
            values = sorted(row[name] for row in group)
            position = (count - 1) * 0.95
            i = int(position)
            p95 = (values[i] + (position - i) * (values[min(i + 1, count - 1)] - values[i])
                   if count else None)
            result.update({f'mean_{name}': _rate(fsum(values), count),
                           f'median_{name}': median(values) if count else None,
                           f'p95_{name}': p95,
                           f'positive_sum_{name}': fsum(x for x in values if x > 0),
                           f'negative_sum_{name}': fsum(x for x in values if x < 0)})
        result['mean_final_minus_first_delta_j'] = _rate(
            fsum(row['delta_j'] - row['first_delta_j'] for row in group), count)
        for name in ('same_mask', 'same_action', 'station_corrected', 'station_unique',
                     'station_target_selected'):
            result[f'{name}_rate'] = _rate(sum(row[name] for row in group), count)
        result['analysis_seconds'] = fsum(row['analysis_seconds'] for row in group)
        result['analysis_evaluations'] = sum(row['analysis_evaluations'] for row in group)
        return result

    stages = ('cold64', 'transition64', 'warm')
    b0, b1, b2 = ('rise', 'fall'), ('migration', 'stable'), ('4', '8', '16', '32', 'outside_burst')
    groups = defaultdict(list)
    for row in rows:
        s, frame = row['scenario'], row['frame']
        groups['overall', 'all'].append(row)
        groups['scenario', s].append(row)
        ratio = row['rolling_ratio']
        groups['rolling_ratio', _bin('' if ratio is None else ratio)].append(row)
        active = [(name, start, stop) for name, start, stop in windows[s] if start <= frame < stop]
        stage, = (name for name, _, _ in active if name in stages)
        groups['time_stage', stage].append(row)
        if s == 'B0':
            segment, = (name.rsplit('_', 1)[1] for name, _, _ in active if name.endswith(b0))
            groups['B0', segment].append(row)
        elif s == 'B1':
            migrating = any(name.removeprefix('migration').isdigit() for name, _, _ in active)
            groups['B1', 'migration' if migrating else 'stable'].append(row)
        elif s == 'B2':
            duration = next((str(stop - start) for name, start, stop in active
                             if name.removeprefix('burst').isdigit()), 'outside_burst')
            groups['B2', duration].append(row)
    for scope, names in (('overall', ('all',)), ('scenario', tuple(windows)), ('rolling_ratio', BINS),
                         ('time_stage', stages), ('B0', b0), ('B1', b1), ('B2', b2)):
        for name in names:
            yield dict(scope=scope, group=name, **metrics(groups[scope, name]))


def _write_outputs(paths, batches, jobs, windows, verify_inputs):
    summary_fields = ('scenario', 'rolling_ratio', 'frame', 'winner', 'delta_j', 'first_delta_j',
                      'same_mask', 'same_action', 'station_corrected', 'station_unique',
                      'station_target_selected', 'analysis_seconds', 'analysis_evaluations')
    temporaries, groups, gates = [], [], {}
    try:
        with ExitStack() as stack:
            streams = []
            for path in paths:
                stream = stack.enter_context(tempfile.NamedTemporaryFile(
                    mode='w', newline='', encoding='utf-8', dir=path.parent, delete=False))
                streams.append(stream)
                temporaries.append(Path(stream.name))
            writer = None
            for job, (rows, gate) in zip(jobs, batches, strict=True):
                _require(gates.setdefault(gate['path'], gate) == gate,
                         'mother gate receipt differs for shared path', job)
                for row in rows:
                    if writer is None:
                        writer = csv.DictWriter(streams[0], fieldnames=list(row), lineterminator='\n')
                        writer.writeheader()
                    writer.writerow({key: _csv_value(value) for key, value in row.items()})
                    groups.append({key: row[key] for key in summary_fields})
            _require(len(groups) == 5120, 'wrong formal sample total', len(groups))
            summary = list(_summary(groups, windows))
            writer = csv.DictWriter(streams[1], fieldnames=list(summary[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(summary)
        verify_inputs(gates.values())
        for temporary, path in zip(temporaries, paths, strict=True):
            temporary.replace(path)
    finally:
        for temporary in temporaries:
            temporary.unlink(missing_ok=True)


def run(workers=16):
    _require(type(workers) is int and workers > 0, 'worker count must be positive', workers)
    os.environ.update(CUDA_VISIBLE_DEVICES='', LDA_DEVICE='cpu', OMP_NUM_THREADS='1',
                      OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    from analysis import phase3b_inputs as inputs, phase3b_policy as policy
    from analysis import phase3b_run as runner, run_v2_milestone3_realistic as m3
    from analysis.phase3a_inputs import SCENARIOS
    from analysis.phase3a_run import _read_protocol

    out = inputs.OUT
    payload, protocol_sha = _read_protocol(out)
    protocol = json.loads(payload)
    runner._verify_sources(inputs.ROOT, protocol['runtime_sources'])
    _require(tuple(inputs.SCENARIOS) == SCENARIOS and tuple(inputs.METHODS) == runner.METHODS
             and tuple(policy.NEW) == runner.NEW
             and m3.checksum(protocol.get('train')) == m3.checksum(runner.TRAIN),
             'frozen scenarios, methods or training configuration differ', out)
    bindings = runner._bindings(inputs)
    jobs = [(s, r, method) for s in SCENARIOS for r in bindings for method in runner.METHODS]
    _require(len(jobs) == runner.JOB_COUNT and jobs == list(inputs.jobs())
             and m3.checksum(protocol['jobs']) == m3.checksum([list(job) for job in jobs]),
             'frozen Phase 3B jobs differ', out)
    weights = policy.weights()
    _require(set(weights) == set(m3.SEEDS)
             and m3.checksum(protocol['weights']) == m3.checksum({str(k): v for k, v in weights.items()}),
             'frozen M2 weight bindings differ', out)
    train = m3.module('phase3b_train')
    heads, checkpoint_manifest = runner._checkpoints(out, train, protocol_sha, protocol['weights'])
    identity = m3.checksum(dict(protocol_sha256=protocol_sha, protocol=protocol,
                                checkpoint_manifest=checkpoint_manifest,
                                checkpoints={str(seed): head for seed, head in heads.items()}))

    science_path, manifest_path = out / 'science.json', out / 'sample_frames.csv'
    science_receipt = m3.receipt(out, science_path)
    manifest_receipt = m3.receipt(out, manifest_path)
    science = m3.read_sealed(science_path)
    _require(science['identity'] == identity and isinstance(science['chunks'], dict),
             'science protocol binding differs', science_path)
    m3.verify_gate(out, out, science['gate'])
    m3.product(science['chunks'], ('/'.join(map(str, job)) for job in jobs), 'Phase 3B chunks')
    mothers = [job for job in jobs if job[2] == MOTHER]
    receipts = {f'{s}/{r}/{method}': science['chunks'][f'{s}/{r}/{method}'] for s, r, method in mothers}
    manifest = _sample_manifest(inputs, manifest_path, bindings)
    hashes = protocol['input_hashes']
    m3.product(hashes, (f'{s}/{r}' for s, r in manifest), 'Phase 3B input hashes')
    _require(isinstance(hashes, dict) and all(m3.is_sha(value) for value in hashes.values()),
             'invalid protocol input hashes', out)

    def verify_inputs(mother_gates):
        _require(_read_protocol(out)[1] == protocol_sha, 'frozen protocol changed during replay', out)
        runner._verify_sources(inputs.ROOT, protocol['runtime_sources'])
        _require(m3.checksum(policy.weights()) == m3.checksum(weights),
                 'M2 weight bindings changed during replay', out)
        _require(runner._checkpoints(out, train, protocol_sha, protocol['weights']) == (heads, checkpoint_manifest),
                 'quota checkpoint bindings changed during replay', out)
        m3.check_receipt(out, science_receipt, science_path)
        m3.check_receipt(out, manifest_receipt, manifest_path)
        m3.verify_gate(out, out, science['gate'])
        for gate in mother_gates:
            m3.verify_gate(out, out, gate)
        for job in mothers:
            m3.check_receipt(out, receipts['/'.join(map(str, job))], inputs.chunk(*job))

    read = partial(_read_job, identity=identity, receipts=receipts, bindings=bindings, weights=weights,
                   heads=heads, hashes=hashes, manifest=manifest)
    paths = tuple(m3.target(out, out / name) for name in (STATES, SUMMARY))
    windows = {s: inputs.windows(s) for s in SCENARIOS}
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn')) as pool:
        _write_outputs(paths, pool.map(read, mothers), mothers, windows, verify_inputs)
    return paths


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=16)
    for path in run(parser.parse_args(argv).workers):
        print(path)


if __name__ == '__main__':
    main()
