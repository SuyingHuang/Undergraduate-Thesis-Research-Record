"""Extract Phase 3D CSV metrics from verified S1 trajectories and snapshots.

Quota counts refer to optional LEO users. First-round wins and retention are
per-frame indicators. Teacher visit history retains the full attempt ledger.
"""
from __future__ import annotations

import argparse
import csv
import os
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from itertools import product
from math import comb
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from analysis import phase3a_metrics as phase3a
from analysis import phase3b_metrics as phase3b
from analysis import phase3c_metrics as phase3c
from analysis import phase3d_exposure as exposure
from analysis import phase3d_inputs as inputs
from analysis import phase3d_run as run


m3 = phase3a.m3
FRAMES = phase3a.FRAMES
STATIONS = phase3b.STATIONS
USERS = range(10)
QUOTA_METHODS = inputs.N[3:]
EXPOSURE_FIELDS = ('exposure_gap', 'visit_jain', 'accept_jain', 'acceptance_rate',
                   'coverage0', 'coverage1', 'coverage2')
TABLES = (*phase3c.TABLES, 'quota_comparison', 'teacher_visit_history',
          'teacher_exposure', 'teacher_fairness', 'teacher_users')


def _quota_comparison(rows, diagnostics, identity, method):
    b_key = phase3a.metrics.v1._b_key
    for row, diagnostic in zip(rows, diagnostics, strict=True):
        phase = phase3a._phase(row)
        k0 = phase['forecast_optional_k']
        k = diagnostic['k']
        if k is None:
            k = k0
            topk = phase3b._topk(row, row['workload_bits'], row['action'])
            target = (phase3b._load_target(topk, k, phase['priority_station'])
                      if phase['load_proposed'] else topk.prefix(k))
            q = np.count_nonzero(topk.optional & (target == 0), axis=1).tolist()
        else:
            q = [diagnostic[f'q{i}'] for i in STATIONS]

        first_size = diagnostic['first_round_evaluations']
        first = row['search_record']['candidate_path'][:first_size]
        winner = min(first, key=lambda item: (item['active_score'], b_key(item['b'])))
        optional = (np.asarray(row['eligible_sat_mask'], dtype=bool)
                    & ~np.asarray(row['forced_sat_mask'], dtype=bool))
        first_bs = np.count_nonzero(optional & (np.asarray(winner['b']) == 0), axis=1).tolist()
        final_bs = [diagnostic[f'submitted{i}'] for i in STATIONS]
        first_best_k, final_k = sum(first_bs), sum(final_bs)
        m3.require(sum(q) == k and first_best_k == row['first_batch_optional_k']
                   and final_k == row['selected_optional_k'],
                   f'quota cardinalities differ: {identity}/{method}/{row["frame"]}')
        record = dict(identity, method=method, frame=row['frame'], k0=k0, kq=diagnostic['kq'],
                      target_k=k, first_counts=phase['first_counts'],
                      first_round_evaluations=first_size, first_best_k=first_best_k, final_k=final_k,
                      neighborhood_corrected=diagnostic['online_corrected'],
                      neighborhood_delta_k=final_k - first_best_k)
        for field in ('target_in_first_round', 'target_first_win', 'target_retained',
                      'first_best_retained', 'neighborhood_evaluations', 'accepted_neighborhood_moves'):
            record[field] = diagnostic[field]
        for i in STATIONS:
            record.update({f'q{i}': q[i], f'mu{i}': diagnostic[f'mu{i}'],
                           f'first_best{i}': first_bs[i], f'submitted{i}': final_bs[i]})
        yield record


def _teacher_tables(rows, identity, method, windows, per_window):
    labels = dict(identity, method=method)
    history = list(exposure.visit_rows(rows))
    m3.require(len(history) == FRAMES and all(
        type(visit['frame']) is int and visit['frame'] == frame and labels.keys().isdisjoint(visit)
        for frame, visit in enumerate(history)), f'teacher frame product differs: {labels}')
    visits = [dict(labels, **visit) for visit in history]
    fairness, stations, users = [], [], []
    for (name, start, stop), record in zip(windows, per_window, strict=True):
        fields = dict(labels, window=name, window_start=start, window_stop=stop)
        overall, window_stations, window_users = exposure.summarize(rows, start, stop)
        m3.require(set(EXPOSURE_FIELDS) <= overall.keys() and record.keys().isdisjoint(overall),
                   f'teacher fairness fields differ: {fields}')
        m3.product((station['station'] for station in window_stations), STATIONS,
                   f'teacher stations: {fields}')
        m3.product(((user['station'], user['user']) for user in window_users), product(STATIONS, USERS),
                   f'teacher users: {fields}')
        record.update(overall)
        fairness.append(dict(fields, **overall))
        stations.extend(dict(fields, **station) for station in window_stations)
        users.extend(dict(fields, **user) for user in window_users)
    return dict(teacher_visit_history=visits, teacher_exposure=stations,
                teacher_fairness=fairness, teacher_users=users)


def _extract(job, science, windows):
    scenario, replicate, method = job
    key = phase3a._job_key(job)
    teacher = method in inputs.C
    doc, states = run.load_job(job, science, snapshots=True)
    rows, weight, snapshot, head = (doc[name] for name in ('records', 'weight', 'snapshot', 'head'))
    binding = inputs.binding(replicate)
    identity = phase3a._identity(scenario, binding)
    m3.require(doc['job'] == list(job) and doc['binding'] == binding
               and doc['identity'] == science['identity']
               and len(rows) == FRAMES and all(row['method'] == method for row in rows),
               f'trajectory identity differs: {key}')
    m3.require((weight is None) == (states is None) == (snapshot is None) == teacher
               and (head is not None) == (method in inputs.HEAD), f'model or snapshot product differs: {key}')
    del states

    case = inputs.case_for(scenario, replicate)
    nominal = np.asarray(inputs.means(scenario, replicate), dtype=float)
    m3.require(nominal.shape == (FRAMES, len(STATIONS))
               and np.isfinite(nominal).all() and (nominal >= 0).all(), f'invalid nominal means: {key}')
    # Each legacy observer uses its own CONTROL constant. Use the verified
    # teacher name for that branch throughout this worker's extraction.
    with ExitStack() as stack:
        if teacher:
            for module in (phase3a, phase3b, phase3c):
                stack.enter_context(patch.object(module, 'CONTROL', method))
        stack.enter_context(patch.object(phase3c, 'QUOTA_METHODS', QUOTA_METHODS))
        validation, unique, corrected = phase3a._check_trajectory(rows, case, identity, binding, method, weight)
        m3.require(validation['min_budget'] == validation['max_budget'] == 16, f'wrong evaluation budget: {key}')
        frames = phase3a._frame_metrics(rows, nominal, identity, method)
        per_window, stations = phase3a._window_metrics(rows, frames, windows, identity, method, unique, corrected)
        diagnostics = phase3c._candidate_metrics(rows, identity, method, unique, corrected)
        phase3c._extend_windows(per_window, windows, rows, diagnostics, method)

    chunk = science['chunks'][key]
    validation.update(chunk_path=chunk['path'], chunk_sha256=chunk['sha256'],
                      science_identity=science['identity'], gate_sha256=m3.checksum(doc['gate']),
                      science_seal_verified=1, chunk_receipt_verified=1, chunk_seal_verified=1,
                      gate_verified=1, physical_verified=1, head_frozen_verified=1 if head is not None else None,
                      expected_head_sha256=head['head_sha256'] if head is not None else None,
                      initial_head_sha256=rows[0].get('initial_head_sha256'),
                      final_head_sha256=rows[-1].get('final_head_sha256'),
                      snapshot_path=snapshot['path'] if snapshot is not None else None,
                      snapshot_sha256=snapshot['sha256'] if snapshot is not None else None,
                      snapshot_verified=1 if snapshot is not None else None)
    tables = dict(validation=[validation], frame_metrics=frames, per_replicate=per_window,
                  stations=stations, candidate_diagnostics=diagnostics,
                  burst_response=phase3c._burst_response(frames, identity, method, windows))
    if teacher:
        tables.update(_teacher_tables(rows, identity, method, windows, per_window))
        return tables, None
    for record in per_window:
        record.update(dict.fromkeys(EXPOSURE_FIELDS))
    tables['quota_comparison'] = list(_quota_comparison(rows, diagnostics, identity, method))
    return tables, phase3a._learning_projection(rows, corrected)


def _trajectories(jobs, workers, science, windows):
    jobs = iter(jobs)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn')) as pool:
        pending = deque()

        def submit():
            job = next(jobs, None)
            if job is not None:
                pending.append((job, pool.submit(_extract, job, science, windows[job[0]])))

        for _ in range(workers):
            submit()
        while pending:
            job, future = pending.popleft()
            extracted = future.result()
            submit()
            yield job, extracted


def _inventory(science):
    replicates = range(phase3a.REPLICATES)
    jobs = tuple(inputs.jobs())
    m3.require(inputs.SCENARIOS == phase3c.inputs.SCENARIOS and inputs.METHODS == inputs.C + inputs.N
               and len(inputs.C) == 5 and len(inputs.N) == 10 and inputs.C[0] == phase3a.CONTROL
               and len(set(inputs.METHODS)) == 15
               and jobs == tuple(product(inputs.SCENARIOS, replicates, inputs.METHODS)),
               'Phase 3D job inventory differs')
    m3.product(science['chunks'], map(phase3a._job_key, jobs), 'Phase 3D science chunks')
    for r in replicates:
        expected = dict(phase3c.inputs.binding(r), workload_seed=44000 + r, channel_seed=34000 + r)
        m3.require(inputs.binding(r) == expected, f'Phase 3D seed binding differs: {r}')
    windows = {s: tuple(inputs.windows(s)) for s in inputs.SCENARIOS}
    m3.require(sum(map(len, windows.values())) == 184 and all(
        spans == tuple(phase3c.inputs.windows(s)) and len({name for name, _, _ in spans}) == len(spans)
        and all(0 <= start < stop <= FRAMES for _, start, stop in spans)
        for s, spans in windows.items()), 'Phase 3D window inventory differs')
    return jobs, windows


def _expected_counts(jobs, windows):
    methods, teachers, neural = len(inputs.METHODS), len(inputs.C), len(inputs.N)
    episodes = len(jobs) // methods
    teacher_windows = phase3a.REPLICATES * teachers * sum(map(len, windows.values()))
    all_windows = phase3a.REPLICATES * methods * sum(map(len, windows.values()))
    return dict(per_replicate=all_windows, stations=all_windows * len(STATIONS),
                frame_metrics=len(jobs) * FRAMES, validation=len(jobs),
                learning_divergence=episodes * comb(neural, 2),
                burst_response=phase3a.REPLICATES * methods * len(phase3a.inputs._BURSTS),
                candidate_diagnostics=len(jobs) * FRAMES, quota_comparison=episodes * neural * FRAMES,
                teacher_visit_history=episodes * teachers * FRAMES,
                teacher_exposure=teacher_windows * len(STATIONS), teacher_fairness=teacher_windows,
                teacher_users=teacher_windows * len(STATIONS) * len(USERS))


def _write_tables(streams, jobs, workers, science, windows):
    counts = dict.fromkeys(TABLES, 0)
    writers = {}

    def emit(name, records):
        for record in records:
            if name not in writers:
                writers[name] = csv.DictWriter(streams[name], list(record), lineterminator='\n')
                writers[name].writeheader()
            writers[name].writerow({field: phase3a._csv_value(value) for field, value in record.items()})
            counts[name] += 1

    paired = {}
    reference = None
    for job, (tables, learning) in _trajectories(jobs, workers, science, windows):
        scenario, replicate, method = job
        validation, = tables['validation']
        observed = validation['inputs_sha256'], validation['initial_state_hash']
        if method == inputs.METHODS[0]:
            reference = observed
        m3.require(observed == reference, f'paired input or initial state differs: {phase3a._job_key(job)}')
        validation.update(inputs_match_across_methods=1, initial_state_matches_across_methods=1)
        for name, records in tables.items():
            emit(name, records)
        if learning is not None:
            paired[method] = learning
        if method == inputs.METHODS[-1]:
            identity = phase3a._identity(scenario, inputs.binding(replicate))
            emit('learning_divergence', phase3a._divergences(identity, inputs.N, paired))
            paired.clear()
    return counts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=12)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error('--workers must be positive')

    science_path = inputs.OUT / 'science.json'
    science_ref = m3.receipt(inputs.OUT, science_path)
    science = run.load_science()
    jobs, windows = _inventory(science)
    destinations = {name: m3.contained(inputs.OUT, inputs.OUT / f'{name}.csv') for name in TABLES}
    with TemporaryDirectory(prefix='.metrics-', dir=inputs.OUT) as directory:
        staging = {name: Path(directory) / path.name for name, path in destinations.items()}
        with ExitStack() as stack:
            streams = {name: stack.enter_context(path.open('w', newline='', encoding='utf-8'))
                       for name, path in staging.items()}
            counts = _write_tables(streams, jobs, min(args.workers, len(jobs)), science, windows)
        expected = _expected_counts(jobs, windows)
        m3.require(counts == expected, f'Phase 3D output counts differ: {counts}, expected {expected}')
        m3.check_receipt(inputs.OUT, science_ref, science_path)
        for name, path in destinations.items():
            os.replace(staging[name], path)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
