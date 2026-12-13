"""Offline duplicate-counterfactual replay for Phase 1.1.

Entry point::

    python -B -u -m analysis.phase11_replay --workers 16

Only the sealed Phase-1 archive is read.  The replay advances the archived
actions through the real environment, reconstructs each frame's ranking and
TopK decoder, and compares the accepted first batch with the duplicate-
recovering first batch from :mod:`analysis.phase11_search`.  Frames whose first
batch is unchanged reuse the already verified archived result and are marked
``researched=0``.  Frames whose first batch changed are scored twice with the
accepted ``v2_advisor_replay._search`` loop, old and new; ``changed`` itself is
set only when the final accepted action differs.

Nothing is written outside ``OUT/duplicate_counterfactual.csv`` and
``OUT/provenance/replay.json``.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import statistics
import traceback

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / 'results/v2_physical_scaling_20261205'
OUT = BUNDLE / 'phase1_candidate_ablation_v2_5seed'
OLD = BUNDLE / 'phase1_candidate_ablation_5seed'
OLD_SHA = 'cd9298372eda0303facb156679cfb37c31df80446993d1d9f151aecb8ba82477'
SCHEMA = 'phase1-duplicate-counterfactual-v1'
SCENARIOS = ('legacy', 'S1', 'S2', 'S3')
SEEDS = (42, 123, 456, 789, 1000)
HORIZONS = {'legacy': 512, 'S1': 512, 'S2': 512, 'S3': 128}
OLD_METHODS = ('LoadAware', 'MultiScale_LoadAware')
# phase11_search keeps the four production names unchanged.  The suffix is
# only the label of the old replay/CSV schema, never a decoder argument.
METHODS = ('Baseline', 'MultiScale', 'LoadAware', 'MultiScale_LoadAware')
OLD_METHOD_SUFFIX = '_DropDuplicate'
NEW_METHODS = {method: method for method in OLD_METHODS}
ALL_METHODS = METHODS
TOL = 1e-12
CSV = OUT / 'duplicate_counterfactual.csv'
PROVENANCE = OUT / 'provenance' / 'replay.json'
FIELDS = (
    'scenario', 'seed', 'old_method', 'new_method', 'frame',
    'state_hash', 'exogenous_hash', 'load_duplicate', 'new_load_duplicate',
    'dropped_duplicates', 'new_original_candidate_restored',
    'old_first_counts', 'new_first_counts', 'old_first_count', 'new_first_count',
    'old_neighbor_budget', 'new_neighbor_budget', 'old_used', 'new_used',
    'old_optional', 'new_optional', 'old_total', 'new_total',
    'old_final_mask', 'new_final_mask', 'old_score', 'new_score', 'delta',
    'changed', 'researched', 'old_corrected', 'new_corrected',
    'corrected_changed', 'omitted', 'absent_full', 'outcome',
)


def _need(condition, message):
    if not condition:
        raise RuntimeError(message)


def _p0():
    from analysis import p0_experiment as module
    return module


def _m3():
    from analysis import run_v2_milestone3_realistic as module
    return module


def _advisor():
    from analysis import run_v2_advisor_followup as module
    return module


def _ablation():
    from analysis import run_phase1_candidate_ablation as module
    return module


def jobs():
    for scenario in SCENARIOS:
        for seed in SEEDS:
            for method in OLD_METHODS:
                yield scenario, seed, method


def _chunk_path(job):
    scenario, seed, method = job
    _need(scenario in HORIZONS and seed in SEEDS and method in OLD_METHODS,
          f'invalid replay job: {job!r}')
    return OLD / 'chunks' / scenario / f'seed{seed}' / f'{method}.json'


def _old_science():
    path = OLD / 'science.json'
    _need(path.is_file(), f'missing old science: {path}')
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    _need(digest == OLD_SHA, f'old science SHA-256 differs: {digest}')
    m3 = _m3()
    science = m3.read_sealed(path)
    _need(science.get('schema') == 'phase1-candidate-ablation-v1',
          'old science schema differs')
    _need(isinstance(science.get('chunks'), dict), 'old science has no chunks')
    for job in jobs():
        key = '{}/{}/{}'.format(*job)
        _need(key in science['chunks'], f'old chunk receipt is absent: {key}')
        m3.check_receipt(OLD, science['chunks'][key], _chunk_path(job))
    return science


def _configure(case, scenario, p0, ablation):
    method = p0.FAST if scenario == 'S3' else p0.ONLINE
    name, cfg, _ = p0.configure(ablation._run_case(case, scenario), method)
    _need(name == method, 'old configuration changed the source method name')
    _need(cfg.online_training_enabled is True, 'old configuration lost adaptation')
    return cfg


def _mask(value):
    return np.asarray(value, dtype=np.int8)


def _key(value):
    return np.asarray(value, dtype=np.int8).tobytes()


def _mask_json(value):
    return json.dumps([[int(bit) for bit in row] for row in np.asarray(value).tolist()],
                      separators=(',', ':'))


def _counts(topk, mask):
    optional = int(np.count_nonzero(topk.optional & (np.asarray(mask) == 0)))
    mandatory = int(np.count_nonzero(topk.forced_leo))
    return optional, optional + mandatory


def _fixed_action(scorer, policy, env, work, rates, action, where):
    # Match the exact order of core.agents.lda_agent.LDAAgent. The single
    # satellite needs the frame plan before _routes reads occupied time.
    env.prepare_frame()
    ground, leo, bs_time, sat_available, _, _ = policy._routes(
        env, work, rates, action, where)
    if env.cfg.sat_resource_model != 'single_sat_shared':
        # Do not regroup these operations or the archived state hash changes.
        upload = np.divide(work, rates[1], out=np.zeros_like(work),
                           where=leo & (rates[1] > 0))
        sat_available = np.maximum(0., env.cfg.tau - upload - rates[2])
    action['G1'], action['details'] = scorer.calculate_objective(
        env, work, action['l'], ground, leo, action['f_bs'], action['f_sat'],
        np.full(work.shape, env.cfg.f_max_UE), bs_time, sat_available,
        old_bs_plan=env.current_old_bs_plan)
    return ground, leo, sat_available


def _decoder(module, method, topk, forecast, budget, env, work, local):
    return module.Phase1HybridSearchDecoder(
        method, topk, forecast, budget=budget, env=env, workload=work, local=local)


def _topk(row, work, action):
    from analysis.scale_3x10_topk_decoder import TopKDecoder
    search = row['search_record']
    ranking = list(search['ranked_optional_flat_indices'])
    local = np.asarray(action['l'])
    scores = np.zeros(np.asarray(work).shape, dtype=float)
    scores.ravel()[ranking] = -np.arange(len(ranking), dtype=float)
    # The sealed rows publish topk_diagnostics as flattened columns; there is
    # no nested row['topk_diagnostics'] object.
    forced = np.asarray(row['forced_sat_mask'], dtype=bool)
    eligible = np.asarray(row['eligible_sat_mask'], dtype=bool)
    offload = (local == 0) & (np.asarray(work) > 0)
    sat_ok = eligible | ~offload
    bs_ok = ~forced
    topk = TopKDecoder(scores, local, work, sat_ok=sat_ok, bs_ok=bs_ok)
    _need(list(topk.ranking) == ranking, 'reconstructed optional ranking differs')
    _need(np.array_equal(topk.forced_leo, forced), 'reconstructed forced mask differs')
    _need(np.array_equal(topk.eligible, eligible), 'reconstructed eligible mask differs')
    _need(int(topk.optional_count(action['b'])) == int(row['selected_optional_k']),
          'selected optional count differs')
    _need(int(np.count_nonzero(topk.forced_leo)) == int(row['forced_sat_users_count']),
          'forced satellite count differs')
    _need(int(np.count_nonzero(topk.forced_leo)) + int(row['selected_optional_k'])
          == int(row['selected_k']), 'selected total count differs')
    return topk


def _old_duplicates(old_decoder):
    old = __import__('analysis.phase1_candidate_search', fromlist=['*'])
    seen, slots = set(), []
    load_duplicate = 0
    for slot, (kind, count) in enumerate(old.candidate_slot_specs(
            old_decoder.method, old_decoder.forecast_optional_k, old_decoder.available)):
        if len(seen) >= old_decoder.budget:
            break
        mask = (old_decoder.topk.prefix(count) if kind == 'prefix'
                else old_decoder._load_mask(count))
        key = _key(mask)
        if key in seen:
            slots.append(slot)
            if kind == 'load':
                load_duplicate = 1
        else:
            seen.add(key)
    return slots, load_duplicate


def _check_state(env, expected, where):
    from analysis.run_search_ablation import state_summary
    _need(state_summary(env)['hash'] == expected, f'counterfactual changed state: {where}')


def _check_routes(env, work, rates, local, mask, where):
    # _search constructs its own agent. RF route legality is enforced by the
    # reconstructed TopK masks and rechecked on both committed masks;
    # agent._forced_routes is only a diagnostics projection, never scoring state.
    if env.cfg.channel_backend != 'spaceagent':
        return
    bs_ok, sat_ok = env.platform_route_feasibility(work, *rates)
    required = (local == 0) & (work > 0)
    mask = np.asarray(mask)
    _need(not np.any(required & (mask == 0) & ~sat_ok)
          and not np.any(required & (mask == 1) & ~bs_ok),
          f'archived action uses an unavailable RF route: {where}')


def _replay_job(job, case, cfg, binding, identity):
    from analysis import phase11_search
    from analysis import scale_3x10_trajectory as trajectory
    from analysis import v2_advisor_replay as advisor_replay
    from analysis import v2_milestone3_policy as policy
    from analysis.phase1_candidate_search import Phase1HybridSearchDecoder
    from analysis.run_search_ablation import make_env, state_summary
    from analysis.search_ablation import local_decisions
    from core.agents.lda_agent import LDAAgent

    scenario, seed, method = job
    where = '{}'.format(job)
    m3 = _m3()
    path = _chunk_path(job)
    m3.check_receipt(OLD, binding, path)
    doc = m3.read_sealed(path)
    _need(doc.get('job') == list(job), f'chunk job differs: {where}')
    _need(doc.get('identity') == identity, f'chunk identity differs: {where}')
    rows = doc.get('records')
    _need(isinstance(rows, list) and len(rows) == HORIZONS[scenario],
          f'chunk length differs: {where}')

    policy.set_seed(case.seed, use_cuda=False)
    env = make_env(cfg, case.seed)
    np.random.seed(case.seed)
    scorer = object.__new__(LDAAgent)
    scorer.cfg = env.cfg
    scorer._configure_paoi_ablation()

    out = []
    for frame, row in enumerate(rows):
        where = (scenario, case.seed, method, frame)
        _need(row.get('frame') == frame and row.get('scenario') == scenario
              and row.get('seed') == case.seed and row.get('method') == method
              and row.get('state_hash'),
              f'archived row identity differs: {where}')
        if state_summary(env)['hash'] != row['state_hash']:
            raise RuntimeError(f'archived pre-decision state differs: {where}')
        work, rates, inputs = policy._inputs(case, env, frame, where)
        _need(inputs['exogenous_hash'] == row['exogenous_hash'] == case.hashes[frame],
              f'replayed exogenous input differs: {where}')
        _need(state_summary(env)['hash'] == row['state_hash'],
              f'input preparation changed state: {where}')
        before = tuple(queue.copy() for queue in (env.Q_bs, env.Q_sat, env.E_BS))

        action = {name: np.asarray(row['action'][name],
                                   dtype=float if name.startswith('f_') else int)
                  for name in ('b', 'l', 'f_bs', 'f_sat')}
        local = np.asarray(action['l'])
        ground, leo, sat_available = _fixed_action(scorer, policy, env, work, rates, action, where)
        old_score = float(row['active_score'])
        # row['G1'] is the archived linear term, while row['active_score'] and
        # action['G1'] are the configured (true-DPP) active objective.
        _need(abs(float(action['G1']) - old_score) <= TOL,
              f'archived action active score differs: {where}')
        _need(state_summary(env)['hash'] == row['state_hash'],
              f'fixed action changed prepared state: {where}')
        prepared_hash = state_summary(env)['hash']
        ledger = env.sat_ledger
        resource = trajectory.physical_metrics(cfg, action, env.prepare_frame(), ledger)
        _need(not any(resource['physical_violations'].values())
              and not any(resource['physical_raw_excess'].values()),
              f'archived action violates physical limits: {where}')

        the_search = row['search_record']
        _need(isinstance(the_search, dict), f'missing search record: {where}')
        _need(np.array_equal(local, local_decisions(cfg, work)),
              f'archived local decisions differ: {where}')
        topk = _topk(row, work, action)
        forecast = float(the_search['forecast_total_leo'])
        old_decoder = Phase1HybridSearchDecoder(
            method, topk, forecast, budget=the_search['budget'],
            env=env, workload=work, local=local)
        _need(old_decoder.forecast_optional_k == int(the_search['forecast_optional_k']),
              f'old forecast cardinality differs: {where}')
        old_masks = old_decoder.first_batch()
        old_path = the_search['candidate_path']
        _need(len(old_path) >= len(old_masks)
              and all(np.array_equal(_mask(old_path[i]['b']), old_masks[i])
                      for i in range(len(old_masks))),
              f'old first batch does not match the archived path: {where}')
        old_record = old_decoder.phase1_record()
        stored_phase1 = the_search.get('phase1')
        if stored_phase1:
            _need(stored_phase1.get('first_counts') == old_record['first_counts'],
                  f'old first counts differ: {where}')
            _need(stored_phase1.get('first_kinds') == old_record['first_kinds'],
                  f'old first kinds differ: {where}')
            _need(stored_phase1.get('load_index') == old_record['load_index'],
                  f'old load index differs: {where}')
        old_final = np.asarray(action['b'])
        _check_routes(env, work, rates, local, old_final, where)
        old_optional, old_total = _counts(topk, old_final)

        duplicate_slots, load_duplicate = _old_duplicates(old_decoder)
        old_first_counts = list(old_record['first_counts'])
        old_used = int(the_search['used'])
        _need(old_used == int(row['candidate_count']), f'candidate count differs: {where}')
        old_corrected = int(bool(the_search['successful_moves']))
        _need(old_corrected == int(any(item['accepted_move'] for item in old_path)),
              f'old corrected flag differs: {where}')

        # phase11_search keeps the four production method names.  Its decoder
        # must receive the unchanged name; '_DropDuplicate' is only the CSV
        # label of the old replay schema.
        new_method = NEW_METHODS[method]
        new_decoder = _decoder(phase11_search, method, topk, forecast,
                               the_search['budget'], env, work, local)
        new_masks = new_decoder.first_batch()
        researched = int(len(new_masks) != len(old_masks)
                         or any(not np.array_equal(a, b)
                                for a, b in zip(new_masks, old_masks)))
        new_record = new_decoder.phase1_record()
        new_first_counts = list(new_record['first_counts'])

        if researched:
            priorities = (the_search['station_order'],
                          the_search['priority_add_by_bs'],
                          the_search['priority_drop_by_bs'])
            old_eval = advisor_replay._search(
                env, work, rates, local, topk, old_masks, priorities,
                'hybrid_flip_swap')
            _check_state(env, prepared_hash, where)
            _need(old_eval['used'] == old_used, f'old replay budget differs: {where}')
            _need(abs(old_eval['score'] - old_score) <= TOL
                  and old_eval['best_b'] == old_final.tolist(),
                  f'old replay optimum differs: {where}')
            _need(len(old_eval['path']) == len(old_path), f'old path length differs: {where}')
            for left, right in zip(old_eval['path'], old_path):
                _need(np.asarray(left['b']).tolist() == right['b']
                      and abs(left['active_score'] - float(right['active_score'])) <= TOL,
                      f'old candidate path differs: {where}')

            new_eval = advisor_replay._search(
                env, work, rates, local, topk, new_masks, priorities,
                'hybrid_flip_swap')
            _check_state(env, prepared_hash, where)
            new_final = np.asarray(new_eval['best_b'], dtype=np.int8)
            _check_routes(env, work, rates, local, new_final, where)
            new_score = float(new_eval['score'])
            new_used = int(new_eval['used'])
            new_optional, new_total = _counts(topk, new_final)
            # omitted is exactly the nonempty set difference of new minus old
            # first-batch masks; it must not depend on any candidate score.
            old_first_keys = {_key(mask) for mask in old_masks}
            new_first_keys = {_key(mask) for mask in new_masks}
            added_first = new_first_keys - old_first_keys
            old_path_keys = {_key(item['b']) for item in old_path}
            omitted = int(bool(added_first))
            # absent_full asks whether the added first-batch mask is absent
            # from the whole archived old path; the final winner is irrelevant.
            absent_full = int(any(key not in old_path_keys for key in added_first))
            changed = int(not np.array_equal(new_final, old_final))
            new_corrected = int(any(item['accepted_move'] for item in new_eval['path']))
        else:
            new_final = old_final
            new_score = old_score
            new_used = old_used
            new_optional, new_total = old_optional, old_total
            omitted = absent_full = changed = 0
            new_corrected = int(bool(the_search['successful_moves']))

        delta = float(new_score - old_score)
        outcome = ('improve' if delta < -TOL else
                   'degrade' if delta > TOL else 'tie')
        out.append({
            'scenario': scenario, 'seed': case.seed,
            'old_method': method + OLD_METHOD_SUFFIX, 'new_method': new_method,
            'frame': frame,
            'state_hash': row['state_hash'], 'exogenous_hash': row['exogenous_hash'],
            'load_duplicate': int(load_duplicate),
            'new_load_duplicate': int(bool(new_record['load_duplicate'])),
            'dropped_duplicates': len(duplicate_slots),
            'new_original_candidate_restored':
                int(bool(new_record['original_candidate_restored'])),
            'old_first_counts': '|'.join(str(x) for x in old_first_counts),
            'new_first_counts': '|'.join(str(x) for x in new_first_counts),
            'old_first_count': len(old_masks), 'new_first_count': len(new_masks),
            'old_neighbor_budget': int(the_search['budget']) - len(old_masks),
            'new_neighbor_budget': int(the_search['budget']) - len(new_masks),
            'old_used': old_used, 'new_used': new_used,
            'old_optional': int(old_optional), 'new_optional': int(new_optional),
            'old_total': int(old_total), 'new_total': int(new_total),
            'old_final_mask': _mask_json(old_final),
            'new_final_mask': _mask_json(new_final),
            'old_score': float(old_score), 'new_score': float(new_score),
            'delta': delta, 'changed': int(changed), 'researched': researched,
            'old_corrected': old_corrected, 'new_corrected': int(new_corrected),
            'corrected_changed': int(old_corrected != int(new_corrected)),
            'omitted': int(omitted), 'absent_full': int(absent_full),
            'outcome': outcome,
        })

        env.step(action, work)
        _need(env.frame_count == frame + 1, f'frame count differs: {where}')
        _need(state_summary(env)['hash'] == row['after_state_hash'],
              f'archived post-decision state differs: {where}')
        witness = trajectory.score_replay(env, before, action)
        _need(trajectory.score_replay_accepted(witness)
              and abs(float(witness['active_score']) - float(action['G1'])) <= TOL
              and abs(float(witness['active_score']) - old_score) <= TOL
              and abs(float(witness['G1']) - float(row['G1'])) <= TOL,
              f'exact score replay differs: {where}')
    return out


def _csv_value(value):
    if isinstance(value, float):
        _need(np.isfinite(value), 'non-finite CSV value')
        return format(value, '.17g')
    return value


def _write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.partial')
    with temporary.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, extrasaction='raise')
        writer.writeheader()
        for row in rows:
            _need(set(row) == set(FIELDS), 'CSV row schema differs')
            writer.writerow({name: _csv_value(row[name]) for name in FIELDS})
    temporary.replace(path)


def _stats(rows):
    if not rows:
        return {'frames': 0}
    delta = [float(row['delta']) for row in rows]
    changed = [row for row in rows if row['changed']]
    changed_delta = [float(row['delta']) for row in changed]
    return {
        'frames': len(rows),
        'changed': len(changed),
        'researched': sum(row['researched'] for row in rows),
        'improved': sum(row['delta'] < -TOL for row in rows),
        'degraded': sum(row['delta'] > TOL for row in rows),
        'tie': sum(abs(row['delta']) <= TOL for row in rows),
        'mean_delta': float(statistics.fmean(delta)),
        'median_delta': float(statistics.median(delta)),
        'changed_mean_delta': float(statistics.fmean(changed_delta)) if changed else None,
        'changed_median_delta': float(statistics.median(changed_delta)) if changed else None,
        'recovered_slots': int(sum(row['new_first_count'] - row['old_first_count']
                                   for row in rows)),
        'load_duplicate_frames': sum(row['load_duplicate'] for row in rows),
        'omitted_frames': sum(row['omitted'] for row in rows),
        'absent_full_frames': sum(row['absent_full'] for row in rows),
        'old_corrected': sum(row['old_corrected'] for row in rows),
        'new_corrected': sum(row['new_corrected'] for row in rows),
        'corrected_changed': sum(row['corrected_changed'] for row in rows),
        'old_used_mean': float(statistics.fmean([row['old_used'] for row in rows])),
        'new_used_mean': float(statistics.fmean([row['new_used'] for row in rows])),
    }


def _summary(rows):
    return {
        'overall': _stats(rows),
        'by_method': {method: _stats([row for row in rows if row['new_method'] == method])
                      for method in OLD_METHODS},
        'by_scenario': {scenario: _stats([row for row in rows if row['scenario'] == scenario])
                        for scenario in SCENARIOS},
        'by_seed': {str(seed): _stats([row for row in rows if row['seed'] == seed])
                    for seed in SEEDS},
    }


def _write_provenance(science, rows, summary):
    m3 = _m3()
    provenance = {
        'schema': SCHEMA,
        'old': {
            'path': OLD.relative_to(ROOT).as_posix(),
            'science_sha256': OLD_SHA,
            'science_receipt': m3.receipt(OLD, OLD / 'science.json'),
            'identity_sha256': m3.checksum(science['identity']),
            'chunks': [
                {'job': list(job),
                 'receipt': m3.receipt(OLD, _chunk_path(job))}
                for job in jobs()
            ],
        },
        'methods': {'old': list(OLD_METHODS),
                    'new': [NEW_METHODS[method] for method in OLD_METHODS],
                    'vocabulary': list(ALL_METHODS),
                    'csv_old_method_suffix': OLD_METHOD_SUFFIX},
        'horizons': dict(HORIZONS),
        'frames': {'expected': len(SEEDS) * len(OLD_METHODS) * sum(HORIZONS.values()),
                   'observed': len(rows)},
        'csv': m3.receipt(OUT, CSV),
        'summary': summary,
    }
    m3.seal(OUT, PROVENANCE, provenance)


def run(workers=16):
    _need(Path.cwd() == ROOT, f'run from the canonical project root: {ROOT}')
    _need(OUT != OLD and OLD not in OUT.parents and OUT not in OLD.parents,
          'new output and historical archive namespaces overlap')
    _need(1 <= workers <= 32, 'workers must be in [1, 32]')
    m3, p0, advisor, ablation = _m3(), _p0(), _advisor(), _ablation()
    _need(advisor is ablation._advisor(), 'advisor import differs from the candidate runner')
    science = _old_science()
    sources = m3.source_snapshot()
    cases, protocol, evidence, _ = ablation.build_cases(p0, advisor, sources)
    del protocol, evidence
    # Each seed has its own scenario configuration.  Reusing the seed-42 cfg
    # would carry the wrong forced-route/RF state into every other seed.
    cfgs = {(scenario, seed): _configure(cases[scenario, seed], scenario, p0, ablation)
            for scenario in SCENARIOS for seed in SEEDS}
    OUT.mkdir(parents=True, exist_ok=True)

    results, failures = {}, []
    with ProcessPoolExecutor(
            workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        futures = {}
        for job in jobs():
            scenario, seed, _ = job
            key = '{}/{}/{}'.format(*job)
            futures[pool.submit(_replay_job, job, cases[scenario, seed],
                                cfgs[(scenario, seed)], science['chunks'][key],
                                science['identity'])] = key
        for future in as_completed(futures):
            key = futures[future]
            try:
                results[key] = future.result()
                print('DONE', key, flush=True)
            except Exception as exc:
                traceback.print_exc()
                failures.append((key, str(exc)))
                print('FAILED', key, exc, flush=True)
    _need(not failures and len(results) == len(list(jobs())),
          f'incomplete replay: {failures}')

    rows = []
    for job in jobs():
        rows.extend(results['{}/{}/{}'.format(*job)])
    expected = len(SEEDS) * len(OLD_METHODS) * sum(HORIZONS.values())
    _need(len(rows) == expected, f'replay rows differ: {len(rows)} != {expected}')
    _write_csv(CSV, rows)
    summary = _summary(rows)
    _write_provenance(science, rows, summary)
    print('sealed', CSV.relative_to(ROOT), flush=True)
    print('sealed', PROVENANCE.relative_to(ROOT), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=16)
    args = parser.parse_args(argv)
    run(args.workers)


if __name__ == '__main__':
    main()
