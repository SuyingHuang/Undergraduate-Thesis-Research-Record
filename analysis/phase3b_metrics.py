"""Verify the sealed S1 legacy matrix and extract Phase 3B CSV observations.

First-round dedup counts the five decoder slots minus the unique first-round
masks after clipping and stable deduplication. Scorer dedup counts duplicate
inputs and cache hits in the scorer ledger. Scorer batches include cache-only
batches. A solve batch charges at least one new joint mask. BS station solves
use the station cache miss counter when recorded. C's climb includes its
initial all-BS action, which is reported as the first round and excluded from
neighborhood counts.

Average the nonempty target_first_win indicators to obtain the first-round
target win rate. First-round score ties use the row-major mask order. The
historical target is the forecast prefix or the proposed load mask when the
gate is open. Selected station counts describe the quota target. Submitted
counts describe the committed optional LEO routes, and mu_deviation is
submitted minus mu.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from itertools import product
from math import comb
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from analysis import phase3a_metrics as previous
from analysis import phase3b_inputs as inputs
from analysis import phase3b_policy as policy
from analysis import phase3b_run as run
from analysis import run_v2_milestone3_realistic as m3
from analysis.phase11_replay import _topk
from analysis.phase1_candidate_search import candidate_slot_specs

FRAMES = previous.FRAMES
CONTROL = previous.CONTROL
DIAGNOSTICS = 'candidate_diagnostics'
TABLES = (*previous.TABLES, DIAGNOSTICS)
STATIONS = range(3)


def _load_target(topk, k, station):
    ranked = sorted(topk.ranking, key=lambda user: user // topk.optional.shape[1] != station)
    target = topk.prefix(0)
    target.ravel()[ranked[:k]] = 0
    return target


def _first_round(row, method, quota, first, where):
    search = row['search_record']
    phase = previous._phase(row)
    action = row['action']
    topk = _topk(row, row['workload_bits'], action)
    b_key = previous.metrics.v1._b_key
    k = phase['forecast_optional_k']
    available = len(topk.ranking)
    m3.require(phase['first_total'] == len(first)
               and phase['available_optional_users'] == available,
               f'first-round count or optional capacity differs: {where}')

    if quota is None:
        load = phase['load_proposed']
        slots_method = 'MultiScale_LoadAware' if load else 'MultiScale'
        if method in ('Baseline', 'MultiScale'):
            slots_method = method
        slots = candidate_slot_specs(slots_method, k, available)
        target = _load_target(topk, k, phase['priority_station']) if load else topk.prefix(k)
        masks = (target if kind == 'load' else topk.prefix(size) for kind, size in slots)
        expected = list(dict.fromkeys(b_key(mask.tolist()) for mask in masks))
        m3.require(expected == [mask for _, mask in first], f'first-round masks differ: {where}')
    else:
        target = np.asarray(quota['target_mask'])
        slots = candidate_slot_specs('MultiScale', quota['k'], available)
        # The quota decoder replaces the one mask at the target cardinality.
        expected = list(dict.fromkeys(size for _, size in slots))
        m3.require(expected == phase['first_counts'] and len(expected) == len(first),
                   f'quota first-round cardinalities differ: {where}')

    m3.require(len(slots) <= search['budget'], f'first-round slots exceed budget: {where}')
    return target, topk.optional, len(slots) - len(first)


def _candidate_metrics(row, identity, method, count, corrected):
    search = row['search_record']
    neural = method != CONTROL
    quota = row['quota'] if method in policy.NEW else None
    action = row['action']
    path = search.get('candidate_path', row.get('candidate_path'))
    b_key = previous.metrics.v1._b_key
    where = (identity['scenario'], identity['replicate_id'], method, row['frame'])

    events = search['events']
    charges = [event['new'] for event in events]
    m3.require(charges and all(type(value) is int and value >= 0 for value in charges)
               and charges[0] > 0 and sum(charges) == count,
               f'candidate charges differ: {where}')
    if neural:
        m3.require(charges == search['evaluated_batches'] and all(charges),
                   f'neural scoring batches differ: {where}')
    else:
        m3.require(charges[0] == 1 and max(charges) == 1, f'C scoring batches differ: {where}')
    first_size = charges[0]
    first = [(item['active_score'], b_key(item['b'])) for item in path[:first_size]]
    first_score, first_mask = min(first)
    m3.require(first_score == search['initial_G1'], f'first score differs: {where}')
    neighborhood = count - first_size
    m3.require(search['climb_used'] == (neighborhood if neural else count),
               f'climb accounting differs: {where}')
    solve_count = sum(charge > 0 for charge in charges)

    if neural:
        target, optional, first_dedup = _first_round(row, method, quota, first, where)
    else:
        target = first_dedup = None
        local = np.asarray(action['l'])
        m3.require(first_mask == b_key((local == 0).tolist()), f'C all-BS start differs: {where}')
        optional = (np.asarray(row['workload_bits']) > 0) & (local == 0)
    final_mask = b_key(action['b'])
    target_key = b_key(target.tolist()) if target is not None else None
    target_score = next((score for score, mask in first if mask == target_key), None)
    submitted = np.count_nonzero(optional & (np.asarray(action['b']) == 0), axis=1)
    selected = np.count_nonzero(optional & (target == 0), axis=1) if quota is not None else None
    duplicate_inputs, cache_hits = search['duplicate_inputs'], search['cache_hits']
    update = row['online_update'] if neural else None
    result = dict(identity, method=method, frame=row['frame'], unique_evaluations=count,
                  first_round_evaluations=first_size, first_round_dedup_count=first_dedup,
                  dedup_count=duplicate_inputs + cache_hits,
                  scorer_duplicate_inputs=duplicate_inputs, scorer_cache_hits=cache_hits,
                  scorer_truncated=search['truncated'], scorer_batches=len(events),
                  neighborhood_evaluations=neighborhood, neighborhood_batches=solve_count - 1,
                  solve_count=solve_count, bs_station_solves=search.get('bs_cache', {}).get('misses'),
                  climb_used=search['climb_used'], climb_includes_initial=int(not neural),
                  accepted_neighborhood_moves=search['successful_moves' if neural else 'accepted_single_bit_moves'],
                  first_best_retained=int(final_mask == first_mask),
                  target_in_first_round=int(target_score is not None) if target_key is not None else None,
                  target_first_win=int(target_key == first_mask) if target_score is not None else None,
                  target_retained=int(target_key == final_mask) if target_key is not None else None,
                  target_score=target_score, online_corrected=corrected, first_score=first_score,
                  online_corrected_batch_count=update['corrected_batch_count'] if update else None,
                  online_batch_size=len(update['batch_frames']) if update else None,
                  final_score=row['active_score'],
                  target_matches_global=(int(np.array_equal(target, quota['global_mask']))
                                         if quota is not None else None))
    result.update({field: quota[field] if quota is not None else None for field in ('k0', 'kq', 'k')})
    for i in STATIONS:
        mu = quota['mu'][i] if quota is not None else None
        result.update({f'mu{i}': mu, f'q{i}': quota['q'][i] if quota is not None else None,
                       f'selected{i}': selected[i] if selected is not None else None,
                       f'submitted{i}': submitted[i],
                       f'mu_deviation{i}': submitted[i] - mu if mu is not None else None})
    return result


def _extract(job, receipt, science_identity, weight, head, input_digest, windows):
    scenario, replicate, method = job
    key = previous._job_key(job)
    path = m3.contained(inputs.OUT, inputs.chunk(*job))
    root = inputs.OUT if receipt['path'] == path.relative_to(inputs.OUT).as_posix() else inputs.ROOT
    chunk = m3.read_sealed(m3.check_receipt(root, receipt, path))
    binding = inputs.binding(replicate)
    expected = dict(job=list(job), binding=binding, identity=science_identity, weight=weight, head=head)
    m3.require(all(m3.checksum(chunk[name]) == m3.checksum(value) for name, value in expected.items()),
               f'chunk metadata differs: {key}')
    gate = chunk['gate']
    m3.verify_gate(inputs.OUT, inputs.OUT, gate)

    rows = chunk['records']
    case = run._case(inputs, scenario, replicate, binding, input_digest)
    head_sha = head['head_sha256'] if head is not None else None
    m3.require(policy.verify(rows, case, method, weight, formal=True, head_sha256=head_sha) is not False,
               f'policy verifier rejected {key}')
    if head_sha is not None:
        m3.require(rows[0]['initial_head_sha256'] == rows[-1]['final_head_sha256'] == head_sha
                   and all(row['quota']['head_sha256'] == head_sha
                           and m3.is_sha(row['quota']['site_sha256']) for row in rows),
                   f'quota head or site digest differs: {key}')
    else:
        m3.require(all(row.get('quota') is None for row in rows), f'unexpected quota evidence: {key}')

    identity = previous._identity(scenario, binding)
    validation, unique, corrected = previous._check_trajectory(rows, case, identity, binding, method, weight)
    validation.update(chunk_path=receipt['path'], chunk_sha256=receipt['sha256'],
                      science_identity=science_identity, gate_sha256=m3.checksum(gate),
                      science_seal_verified=1, chunk_receipt_verified=1, chunk_seal_verified=1,
                      gate_verified=1, physical_verified=1,
                      head_frozen_verified=1 if head_sha is not None else None,
                      expected_head_sha256=head_sha,
                      initial_head_sha256=rows[0].get('initial_head_sha256'),
                      final_head_sha256=rows[-1].get('final_head_sha256'))
    nominal = np.asarray(inputs.means(scenario, replicate), dtype=float)
    m3.require(nominal.shape == (FRAMES, 3) and np.isfinite(nominal).all() and (nominal >= 0).all(),
               f'invalid nominal means: {key}')
    frames = previous._frame_metrics(rows, nominal, identity, method)
    per_window, stations = previous._window_metrics(rows, frames, windows, identity, method, unique, corrected)
    learning = previous._learning_projection(rows, corrected) if method != CONTROL else None
    labels = corrected if learning is not None else [None] * FRAMES
    diagnostics = [_candidate_metrics(row, identity, method, count, label)
                   for row, count, label in zip(rows, unique, labels, strict=True)]
    return validation, frames, per_window, stations, learning, diagnostics


def _trajectories(jobs, workers, science, bindings, weights, heads, input_hashes, windows):
    jobs = iter(jobs)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending = deque()

        def submit():
            job = next(jobs, None)
            if job is not None:
                scenario, replicate, method = job
                seed = bindings[replicate]['model_seed']
                weight = None if method == CONTROL else weights[seed]
                head = heads[seed] if method in policy.NEW else None
                receipt = science['chunks'][previous._job_key(job)]
                future = pool.submit(_extract, job, receipt, science['identity'], weight, head,
                                     input_hashes[f'{scenario}/{replicate}'], windows[scenario])
                pending.append((job, future))

        for _ in range(workers):
            submit()
        while pending:
            job, future = pending.popleft()
            extracted = future.result()
            submit()
            yield job, extracted


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=14)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error('--workers must be positive')

    science_path = m3.contained(inputs.OUT, inputs.OUT / 'science.json')
    science_ref = m3.receipt(inputs.OUT, science_path)
    science = m3.read_sealed(science_path)
    m3.verify_gate(inputs.OUT, inputs.OUT, science['gate'])
    m3.require(tuple(inputs.SCENARIOS) == previous.inputs.SCENARIOS
               and tuple(inputs.METHODS) == run.METHODS and tuple(policy.NEW) == run.NEW,
               'frozen Phase 3B scenarios or methods differ')
    jobs = list(product(inputs.SCENARIOS, run.REPLICATES, inputs.METHODS))
    m3.require(len(jobs) == 560, 'wrong Phase 3B matrix size')
    m3.product(inputs.jobs(), jobs, 'Phase 3B input jobs')
    m3.product(science['chunks'], map(previous._job_key, jobs), 'Phase 3B science chunks')
    windows = {scenario: tuple(inputs.windows(scenario)) for scenario in inputs.SCENARIOS}
    m3.require(sum(map(len, windows.values())) == 96 and all(
        spans == tuple(previous.inputs.windows(scenario)) for scenario, spans in windows.items()),
        'Phase 3B window inventory differs from Phase 3A')

    payload, protocol_sha = run._read_protocol(inputs.OUT)
    protocol = json.loads(payload)
    weights = policy.weights()
    m3.require(protocol['jobs'] == [list(job) for job in jobs]
               and m3.checksum(protocol['weights']) ==
               m3.checksum({str(seed): weight for seed, weight in weights.items()}),
               'frozen Phase 3B jobs or M2 weights differ')
    heads, manifest = run._checkpoints(inputs.OUT, m3.module('phase3b_train'),
                                       protocol_sha, protocol['weights'])
    m3.require(science['identity'] == m3.checksum(dict(
        protocol_sha256=protocol_sha, protocol=protocol, checkpoint_manifest=manifest,
        checkpoints={str(seed): head for seed, head in heads.items()})),
        'formal Phase 3B science identity differs')
    input_hashes = protocol['input_hashes']
    m3.product(input_hashes, (f'{s}/{r}' for s in inputs.SCENARIOS for r in run.REPLICATES),
               'Phase 3B frozen input hashes')
    bindings = run._bindings(inputs)
    neural = tuple(method for method in inputs.METHODS if method != CONTROL)
    destinations = {name: m3.contained(inputs.OUT, inputs.OUT / f'{name}.csv') for name in TABLES}
    with TemporaryDirectory(prefix='.metrics-', dir=inputs.OUT) as directory:
        staging = Path(directory)
        counts = dict.fromkeys(TABLES, 0)
        with ExitStack() as stack:
            streams = {name: stack.enter_context((staging / path.name).open('w', newline='', encoding='utf-8'))
                       for name, path in destinations.items()}
            writers = {}

            def emit(name, rows):
                for row in rows:
                    if name not in writers:
                        writers[name] = csv.DictWriter(streams[name], fieldnames=list(row), lineterminator='\n')
                        writers[name].writeheader()
                    writers[name].writerow({key: previous._csv_value(value) for key, value in row.items()})
                    counts[name] += 1

            paired = {}
            trajectories = _trajectories(jobs, min(args.workers, len(jobs)), science,
                                         bindings, weights, heads, input_hashes, windows)
            for job, extracted in trajectories:
                scenario, replicate, method = job
                validation, frames, per_window, stations, learning, diagnostics = extracted
                observed = validation['inputs_sha256'], validation['initial_state_hash']
                if method == inputs.METHODS[0]:
                    reference = observed
                m3.require(observed == reference,
                           f'paired input or initial state differs: {previous._job_key(job)}')
                validation.update(inputs_match_across_methods=1, initial_state_matches_across_methods=1)
                emit('validation', (validation,))
                emit('frame_metrics', frames)
                emit('per_replicate', per_window)
                emit('stations', stations)
                emit(DIAGNOSTICS, diagnostics)
                if learning is not None:
                    paired[method] = learning
                if method == inputs.METHODS[-1]:
                    identity = previous._identity(scenario, bindings[replicate])
                    emit('learning_divergence', previous._divergences(identity, neural, paired))
                    paired.clear()

        expected = {'per_replicate': 6720, 'stations': 20160, 'validation': 560,
                    'learning_divergence': len(inputs.SCENARIOS) * len(run.REPLICATES) * comb(len(neural), 2),
                    'frame_metrics': 286720, DIAGNOSTICS: 286720}
        m3.require(counts == expected, f'Phase 3B output counts differ: {counts}')
        m3.check_receipt(inputs.OUT, science_ref, science_path)
        m3.check_receipt(inputs.OUT, manifest, inputs.OUT / 'checkpoint_manifest.json')
        m3.require(run._read_protocol(inputs.OUT)[1] == protocol_sha, 'frozen protocol changed during extraction')
        for path in destinations.values():
            os.replace(staging / path.name, path)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
