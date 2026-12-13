"""Extract Phase 3A observations from sealed trajectories without running policies."""
from __future__ import annotations

import argparse
import csv
import json
import os
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from itertools import combinations, product
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from analysis import phase11_metrics as metrics
from analysis import phase3a_inputs as inputs
from analysis import phase3a_policy as policy
from analysis import run_v2_milestone3_realistic as m3
from analysis.phase2_search import GATE_THRESHOLD, GATE_WARMUP, History, _station_demand_bits
from analysis.run_phase1_candidate_ablation import candidate_view
from analysis.run_search_ablation import make_env, state_summary
from analysis.run_v2_milestone3_realistic import require
from analysis.scale_3x10_trajectory import hash_inputs

FRAMES = 512
REPLICATES = 10
CONTROL = 'C_trueDPP_b16'
GATED = ('Gated_DropDuplicate', 'Gated_AdaptiveBudget')
ALWAYS = 'Always_DropDuplicate'
TABLES = ('per_replicate', 'stations', 'validation', 'learning_divergence', 'frame_metrics')
PRIMARY = ('delay_s', 'backlog_mbit', 'bs_energy_j')
P0_FIELDS = tuple(dict.fromkeys((*metrics.P0_METRIC_KEYS,
    *(f'delay_{kind}_p{q}_s' for kind in ('completed', 'censored') for q in (50, 90, 99)),
    *(f'raw_rate_{tol}' for tol in ('1e_9', '1e_6', '1e_5', '1bit')),
    *(f'ledger_rate_{tol}' for tol in ('1e_9', '1e_6', '1e_5', '1bit')),
    *(f'timeout_eligible_n_{k}frame' for k in (1, 2, 3)),
    *(f'{kind}_max_raw_residual_bits' for kind in ('new', 'old_bs', 'old_sat')),
)))


def _job_key(job):
    return '/'.join(map(str, job))


def _identity(scenario, binding):
    return {'scenario': scenario, **binding, 'protocol_scenario': 'S1'}


def _receipt_root(receipt, path):
    # Standard M3 receipts occur relative to either the run or the project.
    if receipt['path'] == path.relative_to(inputs.OUT).as_posix():
        return inputs.OUT
    return inputs.ROOT


def _phase(row):
    # The common station observer only consumes priority_station from phase1.
    return row['search_record'].get('phase1') or {}


def _ratio(values):
    smallest = float(np.min(values))
    return float(np.max(values)) / smallest if smallest > 0 else None


def _frame_metrics(rows, nominal, identity, method):
    history = History()
    result = []
    for row, frame_means in zip(rows, nominal, strict=True):
        frame = row['frame']
        work = np.asarray(row['workload_bits'], dtype=float)
        demand = _station_demand_bits(work, row['action']['l'])
        rolling = history.rolling_demand(demand)
        if method in GATED or method == ALWAYS:
            phase = _phase(row)
            expected = method == ALWAYS or (
                len(history.demand_history) + 1 >= GATE_WARMUP and rolling.max() > 0
                and rolling.max() >= GATE_THRESHOLD * rolling.min())
            gate = phase.get('gate_enabled', row.get('gate_enabled'))
            if method == ALWAYS and gate is None:
                gate = True
            require(type(gate) in (bool, int) and gate == expected,
                    f'gate differs at {identity}/{method}/{frame}')
            for field, expected_vector in (('station_demand_bits', demand),
                                           ('rolling_station_demand_bits', rolling)):
                if field in phase:
                    require(np.array_equal(phase[field], expected_vector),
                            f'{field} differs at {identity}/{method}/{frame}')
            gate = int(gate)
        else:
            gate = None
        history.commit(demand, None, None, None, False)

        workload = work.sum(axis=1)
        after = row['after']
        backlog = (np.asarray(after['Q_bs_bits']) + np.asarray(after['Q_sat_bits'])).sum(axis=1)
        penalty = np.asarray(row['task_delay_penalty_s'])
        leo = row['leo_users_by_bs']
        total_leo = sum(leo)
        record = dict(identity, method=method, frame=frame,
                      delay_s=row['cost_mean_seconds'], backlog_mbit=row['backlog_total_mbit'],
                      bs_energy_j=fmean(row['bs_node_energy_j']), gate_enabled=gate,
                      nominal_ratio=_ratio(frame_means), workload_ratio=_ratio(workload),
                      current_ratio=_ratio(demand), rolling_ratio=_ratio(rolling))
        for station in range(3):
            positive = penalty[station, work[station] > 0]
            fields = dict(workload_mbit=workload[station] / 1e6, demand_mbit=demand[station] / 1e6,
                          rolling_mbit=rolling[station] / 1e6, backlog_mbit=backlog[station] / 1e6,
                          penalty_s=positive.mean() if positive.size else None, leo=leo[station],
                          share=metrics._rate(leo[station], total_leo))
            record.update((f'bs{station}_{field}', value) for field, value in fields.items())
        result.append(record)
    return result


def _p0_values(rows, frame_rows, valid, exact, raw, start, stop):
    # P0 expects at least one completed task when computing quantiles.
    selected = valid[start:stop]
    observed = exact[start:stop]
    if np.isfinite(observed[selected]).any():
        return metrics._p0_window_metrics(rows, exact, raw, start, stop)
    elapsed = np.broadcast_to(np.arange(stop - start, 0, -1)[:, None, None] * metrics.TAU,
                              selected.shape)[selected]
    total = int(elapsed.size)
    values = {key: fmean(row[key] for row in frame_rows[start:stop]) for key in PRIMARY}
    values.update(total_tasks=total, completed_tasks=0, censored_tasks=total,
                  same_frame_completed_tasks=0,
                  same_frame_completion_rate=0 if total else None,
                  overall_completion_rate=0 if total else None)
    if total:
        values.update(delay_censored_mean_s=elapsed.mean(), delay_censored_max_s=elapsed.max(),
                      **{f'delay_censored_p{q}_s': np.percentile(elapsed, q) for q in (50, 90, 95, 99)})
    return values


def _window_metrics(rows, frame_rows, windows, identity, method, unique, corrected):
    exact, raw, _ = metrics._p0().reconstruct(rows, fixed=True, rf=False)
    resolved = np.broadcast_to(np.arange(FRAMES)[:, None, None], exact.shape).copy()
    valid = np.asarray([row['workload_bits'] for row in rows]) > 0
    for row in rows:
        for event in row['task_delay_resolutions']:
            resolved[event['task_source_frame'], event['station'], event['user']] = row['frame']

    window_rows, station_rows = [], []
    # Phase 1's station reader normally requires Phase 1 search metadata.
    # Only its optional priority lookup is needed for these Phase 3A rows.
    with patch.object(metrics.v1, '_phase1', _phase):
        for name, start, stop in windows:
            keys = dict(identity, method=method, window=name, window_start=start, window_stop=stop)
            prefix = np.where(resolved[:stop] < stop, exact[:stop], np.nan)
            p0 = _p0_values(rows, frame_rows, valid, prefix, raw, start, stop)
            aggregate, stations = metrics._station_metrics(rows, prefix, start, stop, identity['scenario'])
            record = dict(keys, **{field: p0.get(field) for field in P0_FIELDS})
            record.update(aggregate, unique_actions_mean=fmean(unique[start:stop]),
                          max_unique_actions=max(unique[start:stop]))
            updates = metrics.v1._update_info(rows[start:stop]) if method != CONTROL else {}
            record.update(online_updates=updates.get('online_total_updates'),
                          online_updated_frames=updates.get('online_updated_frames'),
                          online_first_update_frame=updates.get('online_first_update_frame'),
                          corrected_label_rate=fmean(corrected[start:stop]) if method != CONTROL else None)
            for index, station in enumerate(stations):
                field = f'bs{index}_workload_mbit'
                station['workload_total_mbit'] = sum(row[field] for row in frame_rows[start:stop])
                station['workload_mbit'] = station['workload_total_mbit'] / (stop - start)
                tasks = station['total_tasks']
                station['overall_completion_rate'] = metrics._rate(station['completed_tasks'], tasks)
                station['same_frame_completion_rate'] = metrics._rate(station['same_frame_completed_tasks'], tasks)
                station_rows.append(dict(keys, **station))
                record.update((f'bs{index}_{key}', value) for key, value in station.items() if key != 'station')
            window_rows.append(record)
    return window_rows, station_rows


def _check_trajectory(rows, case, identity, binding, method, weight):
    job = (identity['protocol_scenario'], binding['policy_seed'], method)
    require((case.scenario, case.seed) == job[:2] and len(rows) == len(case.hashes) == FRAMES,
            f'invalid case or horizon for {identity}/{method}')
    initial = state_summary(make_env(case.cfg, binding['channel_seed']))['hash']
    require(rows[0]['state_hash'] == initial, f'initial state differs for {identity}/{method}')
    previous = initial
    hashes, unique, budgets, errors, corrected = [], [], [], [], []
    for frame, (row, digest) in enumerate(zip(rows, case.hashes, strict=True)):
        where = f'{identity}/{method}/{frame}'
        require((row['scenario'], row['seed'], row['method'], row['frame']) == (*job, frame)
                and row['load_scenario'] == identity['scenario']
                and all(type(row[key]) is int and row[key] == value for key, value in binding.items()),
                f'row identity differs at {where}')
        require(row['exogenous_hash'] == digest == hash_inputs(row) and m3.is_sha(digest),
                f'exogenous input differs at {where}')
        require(row['state_hash'] == previous and m3.is_sha(row['after_state_hash']),
                f'physical state chain differs at {where}')
        previous = row['after_state_hash']
        search = row['search_record']
        candidate_row = row
        if method == CONTROL and 'candidate_path' not in search and 'candidate_path' in row:
            candidate_row = dict(row, search_record=dict(search, candidate_path=row['candidate_path']))
        try:
            candidates = candidate_view(candidate_row)
        except ValueError as exc:
            raise ValueError(f'candidate evidence differs at {where}: {exc}') from exc
        require(row['upper_objective_mode'] == 'true_dpp' and row['true_dpp_accepted'] is True
                and m3.nonnegative(row['true_dpp_abs_error']), f'true-DPP witness differs at {where}')
        hashes.append(digest)
        unique.append(candidates['count'])
        budgets.append(search['budget'])
        errors.append(row['true_dpp_abs_error'])
        if method != CONTROL:
            corrected.append(int(search['successful_moves'] > 0))

    if method == CONTROL:
        network_fields = ('online_updates', 'online_update', 'online_adaptation_enabled',
                          'initial_parameter_sha256', 'final_parameter_sha256',
                          'parameter_sha256_before', 'parameter_sha256_after')
        require(weight is None and not any(row.get(field) for row in rows for field in network_fields),
                f'control has network evidence for {identity}')
        updates = None
    else:
        m3.validate_tensors(rows, weight, job, frozen=False)
        m3.validate_actor_replay(job, rows, None)
        for row in rows:
            batch = row['online_update']
            if batch is not None:
                require(batch['corrected_batch_count'] == sum(corrected[i] for i in batch['batch_frames']),
                        f'corrected replay labels differ for {identity}/{method}/{row["frame"]}')
        updates = sum(row['online_updates'] for row in rows)
    validation = dict(identity, method=method, frames=FRAMES, status='verified',
                      exogenous_verified=1, inputs_sha256=m3.checksum(hashes),
                      initial_state_verified=1, initial_state_hash=initial, final_state_hash=previous,
                      model_verified=1 if weight is not None else None,
                      expected_parameter_sha256=weight['tensor_sha256'] if weight is not None else None,
                      initial_parameter_sha256=rows[0].get('initial_parameter_sha256'),
                      final_parameter_sha256=rows[-1].get('final_parameter_sha256'),
                      compute_device=rows[0]['compute_device'], true_dpp_witnesses=len(errors),
                      true_dpp_verified=1, max_true_dpp_abs_error=max(errors),
                      action_minimum_verified=1, budget_verified=1,
                      min_unique_actions=min(unique), max_unique_actions=max(unique),
                      min_budget=min(budgets), max_budget=max(budgets),
                      update_verified=1 if updates is not None else None, online_updates=updates)
    return validation, unique, corrected


def _learning_projection(rows, corrected):
    return tuple((m3.checksum(row['action']), metrics.v1._b_key(row['action']['b']), row['state_hash'],
                  row['parameter_sha256_after'], label, tuple((row['online_update'] or {}).get('batch_frames', ())))
                 for row, label in zip(rows, corrected, strict=True))


def _divergences(identity, methods, projections):
    fields = ('action', 'b', 'state_hash', 'parameter_sha256_after', 'corrected', 'batch_frames')
    for lhs, rhs in combinations(methods, 2):
        record = dict(identity, lhs=lhs, rhs=rhs, frames=FRAMES)
        pairs = list(zip(projections[lhs], projections[rhs], strict=True))
        firsts = []
        for column, field in enumerate(fields):
            differing = [frame for frame, (left, right) in enumerate(pairs) if left[column] != right[column]]
            first = differing[0] if differing else None
            record[f'first_{field}_frame'] = first
            record[f'{field}_divergences'] = len(differing)
            if first is not None:
                firsts.append(first)
        record['first_divergence_frame'] = min(firsts, default=None)
        yield record


def _extract(job, receipt, science_identity, gate, weights, windows):
    scenario, replicate, method = job
    path = inputs.chunk(*job)
    m3.check_receipt(_receipt_root(receipt, path), receipt, path)
    chunk = m3.read_sealed(path)
    binding = inputs.binding(replicate)
    identity = _identity(scenario, binding)
    weight = None if method == CONTROL else weights[binding['model_seed']]
    require(chunk['job'] == list(job) and chunk['binding'] == binding
            and chunk['identity'] == science_identity and chunk['gate'] == gate and chunk['weight'] == weight,
            f'chunk metadata differs for {_job_key(job)}')
    rows = chunk['records']
    case = inputs.case_for(scenario, replicate)
    require(policy.verify(rows, case, method, weight, formal=True) is not False,
            f'policy verifier rejected {_job_key(job)}')
    validation, unique, corrected = _check_trajectory(rows, case, identity, binding, method, weight)
    validation.update(chunk_path=receipt['path'], chunk_sha256=receipt['sha256'],
                      science_identity=science_identity, gate_sha256=m3.checksum(gate),
                      science_seal_verified=1, chunk_receipt_verified=1, chunk_seal_verified=1)
    nominal = np.asarray(inputs.means(scenario, replicate), dtype=float)
    require(nominal.shape == (FRAMES, 3) and np.isfinite(nominal).all() and (nominal >= 0).all(),
            f'invalid nominal means for {_job_key(job)}')
    frame_rows = _frame_metrics(rows, nominal, identity, method)
    window_rows, station_rows = _window_metrics(rows, frame_rows, windows, identity, method, unique, corrected)
    learning = _learning_projection(rows, corrected) if method != CONTROL else None
    return validation, frame_rows, window_rows, station_rows, learning


def _trajectories(jobs, workers, science, weights, windows):
    jobs = iter(jobs)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending = deque()

        def submit():
            job = next(jobs, None)
            if job is not None:
                future = pool.submit(_extract, job, science['chunks'][_job_key(job)],
                                     science['identity'], science['gate'], weights, windows[job[0]])
                pending.append((job, future))

        for _ in range(workers):
            submit()
        while pending:
            job, future = pending.popleft()
            extracted = future.result()
            submit()
            yield job, extracted


def _csv_value(value):
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return metrics._csv_value(value)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=12)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error('--workers must be positive')

    science = m3.read_sealed(inputs.OUT / 'science.json')
    inventory = list(inputs.jobs())
    jobs = list(product(inputs.SCENARIOS, range(REPLICATES), inputs.METHODS))
    require(len(inventory) == len(jobs) == 480 and set(inventory) == set(jobs)
            and set(science['chunks']) == set(map(_job_key, jobs)),
            'science inventory differs from the 480 Phase 3A jobs')
    windows = {scenario: tuple(inputs.windows(scenario)) for scenario in inputs.SCENARIOS}
    require(sum(map(len, windows.values())) == 96
            and all(len({name for name, _, _ in spans}) == len(spans)
                    and all(0 <= start < stop <= FRAMES for _, start, stop in spans)
                    for spans in windows.values()), 'invalid Phase 3A window inventory')
    weights = policy.weights()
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
                    writers[name].writerow({key: _csv_value(value) for key, value in row.items()})
                    counts[name] += 1

            paired = {}
            for job, extracted in _trajectories(jobs, min(args.workers, len(jobs)), science, weights, windows):
                scenario, replicate, method = job
                validation, frames, per_window, stations, learning = extracted
                if method == inputs.METHODS[0]:
                    reference = validation['inputs_sha256'], validation['initial_state_hash']
                require((validation['inputs_sha256'], validation['initial_state_hash']) == reference,
                        f'paired exogenous inputs or initial state differ for {_job_key(job)}')
                validation.update(inputs_match_across_methods=1, initial_state_matches_across_methods=1)
                emit('validation', (validation,))
                emit('frame_metrics', frames)
                emit('per_replicate', per_window)
                emit('stations', stations)
                if method != CONTROL:
                    paired[method] = learning
                if method == inputs.METHODS[-1]:
                    emit('learning_divergence', _divergences(_identity(scenario, inputs.binding(replicate)),
                                                            neural, paired))
                    paired.clear()

        require(counts == dict(zip(TABLES, (5760, 17280, 480, 800, 245760), strict=True)),
                f'Phase 3A output counts differ: {counts}')
        for path in destinations.values():
            os.replace(staging / path.name, path)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
