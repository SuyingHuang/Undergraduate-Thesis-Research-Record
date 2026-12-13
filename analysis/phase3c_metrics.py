"""Extract Phase 3C metrics from verified trajectories and CPU snapshots.

Window target errors are target K minus committed optional LEO users. K is
the decoded quota total or the legacy forecast target. C has no target K.
Candidate evaluations and retention indicators are per-frame means, and
quota updates are counts. A censored burst contributes all observed frames
from its first normal frame through the frame before the observation cutoff.
"""
from __future__ import annotations

import argparse
import csv
import os
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from math import comb, sqrt
from multiprocessing import get_context
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from analysis import phase3b_metrics as phase3b
from analysis import phase3c_inputs as inputs
from analysis import phase3c_run as run


previous = phase3b.previous
m3 = phase3b.m3
FRAMES = phase3b.FRAMES
CONTROL = phase3b.CONTROL
QUOTA_METHODS = (inputs.METHODS[2], *inputs.METHODS[5:])
BURST_TABLE = 'burst_response'
TABLES = (*phase3b.TABLES, BURST_TABLE)


def _candidate_metrics(rows, identity, method, unique, corrected):
    diagnostics = []
    labels = corrected if method != CONTROL else [None] * len(rows)
    with patch.object(phase3b, 'policy', SimpleNamespace(NEW=QUOTA_METHODS)):
        for row, count, label in zip(rows, unique, labels, strict=True):
            quota = row.get('quota')
            if quota is not None and quota['mu'] is None:
                # Phase 3B expects an indexable mean vector. Preserve blanks in the CSV.
                row = dict(row, quota=dict(quota, mu=(None,) * len(phase3b.STATIONS)))
            diagnostics.append(phase3b._candidate_metrics(row, identity, method, count, label))
    return diagnostics


def _mean(values):
    observed = [value for value in values if value is not None]
    return fmean(observed) if observed else None


def _extend_windows(records, windows, rows, diagnostics, method):
    errors = []
    for row, candidate in zip(rows, diagnostics, strict=True):
        k = candidate['k']
        if k is None and method != CONTROL:
            k = previous._phase(row)['forecast_optional_k']
        submitted = sum(int(candidate[f'submitted{i}']) for i in phase3b.STATIONS)
        errors.append(k - submitted if k is not None else None)

    for record, (_, start, stop) in zip(records, windows, strict=True):
        sample = [error for error in errors[start:stop] if error is not None]
        record.update(target_mae=fmean(map(abs, sample)) if sample else None,
                      target_bias=fmean(sample) if sample else None,
                      target_rmse=sqrt(fmean(error ** 2 for error in sample)) if sample else None,
                      quota_updates=sum(row['quota_update'] is not None for row in rows[start:stop]))
        candidates = diagnostics[start:stop]
        for field in ('first_round_evaluations', 'neighborhood_evaluations',
                      'target_retained', 'first_best_retained'):
            record[field] = _mean(candidate[field] for candidate in candidates)


def _burst_response(frames, identity, method, windows):
    if identity['scenario'] != 'B2':
        return []
    spans = {name: (start, stop) for name, start, stop in windows}
    bursts = [spans[f'burst{i}'] for i in range(len(previous.inputs._BURSTS))]
    backlog = [frame['backlog_mbit'] for frame in frames]
    limits = [start for start, _ in bursts[1:]] + [len(frames)]
    records = []
    for index, ((start, end), limit) in enumerate(zip(bursts, limits, strict=True)):
        reference = fmean(backlog[start - 8:start])
        recovered = next((t for t in range(end, limit) if backlog[t] <= reference), None)
        lag = recovered - end + 1 if recovered is not None else None
        records.append(dict(identity, method=method, burst_index=index, start=start, end=end,
                            duration=end - start, pre8_backlog_mbit=reference, observation_stop=limit,
                            recovery_frame=recovered, recovery_lag=lag, recovery_censored=int(lag is None),
                            observed_frames=limit - end if lag is None else lag))
    return records


def _extract(job, science, windows):
    scenario, replicate, method = job
    key = previous._job_key(job)
    doc, states = run.load_job(job, science, snapshots=True)
    m3.require((states is None) == (method == CONTROL), f'wrong snapshot product for {key}')
    del states

    rows, binding = doc['records'], inputs.binding(replicate)
    identity = previous._identity(scenario, binding)
    case = inputs.case_for(scenario, replicate)
    validation, unique, corrected = previous._check_trajectory(rows, case, identity, binding,
                                                               method, doc['weight'])
    receipt, snapshot, head = science['chunks'][key], doc['snapshot'], doc['head']
    validation.update(chunk_path=receipt['path'], chunk_sha256=receipt['sha256'],
                      science_identity=science['identity'], gate_sha256=m3.checksum(doc['gate']),
                      science_seal_verified=1, chunk_receipt_verified=1, chunk_seal_verified=1,
                      gate_verified=1, physical_verified=1,
                      head_frozen_verified=1 if method in inputs.HEAD and method not in inputs.SD else None,
                      expected_head_sha256=head['head_sha256'] if head is not None else None,
                      initial_head_sha256=rows[0].get('initial_head_sha256'),
                      final_head_sha256=rows[-1].get('final_head_sha256'),
                      snapshot_path=snapshot['path'] if snapshot is not None else None,
                      snapshot_sha256=snapshot['sha256'] if snapshot is not None else None,
                      snapshot_verified=1 if snapshot is not None else None)

    nominal = np.asarray(inputs.means(scenario, replicate), dtype=float)
    m3.require(nominal.shape == (FRAMES, 3) and np.isfinite(nominal).all() and (nominal >= 0).all(),
               f'invalid nominal means for {key}')
    frames = previous._frame_metrics(rows, nominal, identity, method)
    per_window, stations = previous._window_metrics(rows, frames, windows, identity, method, unique, corrected)
    diagnostics = _candidate_metrics(rows, identity, method, unique, corrected)
    _extend_windows(per_window, windows, rows, diagnostics, method)
    learning = previous._learning_projection(rows, corrected) if method != CONTROL else None
    bursts = _burst_response(frames, identity, method, windows)
    return validation, frames, per_window, stations, learning, diagnostics, bursts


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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=14)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error('--workers must be positive')

    science_path = inputs.OUT / 'science.json'
    science_ref = m3.receipt(inputs.OUT, science_path)
    science = run.load_science()
    jobs = list(inputs.jobs())
    m3.require(len(jobs) == 1280 and len(inputs.METHODS) == 16, 'wrong Phase 3C matrix size')
    m3.product(science['chunks'], map(previous._job_key, jobs), 'Phase 3C science chunks')
    windows = {scenario: tuple(inputs.windows(scenario)) for scenario in inputs.SCENARIOS}
    m3.require(sum(map(len, windows.values())) == 184 and all(
        len({name for name, _, _ in spans}) == len(spans)
        and all(0 <= start < stop <= FRAMES for _, start, stop in spans)
        and set(previous.inputs.windows(scenario)) <= set(spans)
        for scenario, spans in windows.items()), 'invalid Phase 3C window inventory')

    neural = tuple(method for method in inputs.METHODS if method != CONTROL)
    destinations = {name: m3.contained(inputs.OUT, inputs.OUT / f'{name}.csv') for name in TABLES}
    with TemporaryDirectory(prefix='.metrics-', dir=inputs.OUT) as directory:
        staging = Path(directory)
        counts = dict.fromkeys(TABLES, 0)
        with ExitStack() as stack:
            streams = {name: stack.enter_context((staging / path.name).open('w', newline='', encoding='utf-8'))
                       for name, path in destinations.items()}
            writers = {}

            def emit(name, records):
                for record in records:
                    if name not in writers:
                        writers[name] = csv.DictWriter(streams[name], fieldnames=list(record), lineterminator='\n')
                        writers[name].writeheader()
                    writers[name].writerow({key: previous._csv_value(value) for key, value in record.items()})
                    counts[name] += 1

            paired = {}
            trajectories = _trajectories(jobs, min(args.workers, len(jobs)), science, windows)
            for job, extracted in trajectories:
                scenario, replicate, method = job
                validation, frames, per_window, stations, learning, diagnostics, bursts = extracted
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
                emit(phase3b.DIAGNOSTICS, diagnostics)
                emit(BURST_TABLE, bursts)
                if learning is not None:
                    paired[method] = learning
                if method == inputs.METHODS[-1]:
                    identity = previous._identity(scenario, inputs.binding(replicate))
                    emit('learning_divergence', previous._divergences(identity, neural, paired))
                    paired.clear()

        expected = {'per_replicate': 29440, 'stations': 88320, 'validation': 1280,
                    'learning_divergence': 80 * comb(len(neural), 2), 'frame_metrics': len(jobs) * FRAMES,
                    phase3b.DIAGNOSTICS: len(jobs) * FRAMES, BURST_TABLE: 1280}
        m3.require(counts == expected, f'Phase 3C output counts differ: {counts}')
        m3.check_receipt(inputs.OUT, science_ref, science_path)
        for path in destinations.values():
            os.replace(staging / path.name, path)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
