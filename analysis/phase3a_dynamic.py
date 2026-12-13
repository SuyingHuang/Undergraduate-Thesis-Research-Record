"""Analyze Phase 3A frame metrics using half-open, zero-based frame intervals.

Frame zero and the trajectory horizon bound censored gate runs. Burst gate
closure and backlog recovery are observed through the end of the burst's block.
Summary means use observed values and report their denominators alongside the
total observation counts.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from hashlib import sha256
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

from analysis import phase3a_inputs as inputs


FRAMES = 512
GATED = ('Gated_DropDuplicate', 'Gated_AdaptiveBudget')
ALWAYS = 'Always_DropDuplicate'
GATE_METHODS = (*GATED, ALWAYS)
# Frozen Phase 2 gate. The 8-frame history includes the current frame.
GATE_WARMUP = 4
THRESHOLD = 1.5
IDENTITY = ('scenario', 'replicate_id', 'model_seed', 'policy_seed', 'workload_seed',
            'channel_seed', 'protocol_scenario', 'method')
PERFORMANCE = ('delay_s', 'backlog_mbit', 'bs_energy_j')
RATIOS = ('nominal_ratio', 'workload_ratio', 'current_ratio', 'rolling_ratio')
STATION = tuple(f'bs{i}_{key}' for i in range(3) for key in (
    'workload_mbit', 'demand_mbit', 'rolling_mbit', 'backlog_mbit', 'penalty_s', 'leo', 'share'))
NUMERIC = (*PERFORMANCE, *RATIOS, 'gate_enabled', *STATION)
OPTIONAL = {*RATIOS, 'gate_enabled', *(key for key in STATION if key.endswith(('_penalty_s', '_share')))}
PAIRED_INPUTS = (*RATIOS[:2], *(f'bs{i}_workload_mbit' for i in range(3)))
GATE_COUNTS = ('gate_open_events', 'gate_close_events', 'gate_switches', 'gate_enabled_frames')
RUN_FIELDS = ('complete_runs', 'duration_frames', 'mean_duration_frames',
              'left_censored_runs', 'right_censored_runs', 'censored_runs')
MIGRATION_FIELDS = tuple(f'{span}_bs{i}_{metric}'
                         for span in ('pre16', 'transition', 'post16', 'post32')
                         for i in range(3) for metric in ('share', 'backlog_mbit', 'penalty_s'))
BURST_FIELDS = tuple(f'{span}_{metric}' for span in ('pre8', 'burst', 'post_block')
                     for metric in PERFORMANCE)
BURST_GATE_FIELDS = ('detected', 'open_delay', 'close_delay', 'close_censored', 'missed',
                     'post_end_enabled_frames', 'post_end_enabled_censored')
TABLES = {
    'gating_analysis': (*IDENTITY, 'window', 'window_start', 'window_stop', *GATE_COUNTS, 'gate_enabled_rate',
                        *(f'{state}_{field}' for state in ('closed', 'open') for field in RUN_FIELDS)),
    'gate_events': (*IDENTITY, 'frame', 'direction', 'gate_enabled', *RATIOS, 'cycle', 'segment'),
    'B0_crossings': (*IDENTITY, 'crossing_frame', 'direction', 'cycle', 'segment',
                     'previous_current_ratio', 'current_ratio', 'nominal_ratio', 'rolling_ratio',
                     'target_gate_enabled', 'gate_enabled_at_crossing', 'response_frame', 'response_delay',
                     'censored', 'censor_frame', 'censor_reason'),
    'migration_response': (*IDENTITY, 'migration_index', 'center', 'start', 'stop', 'observation_stop',
                           'old_hot_station', 'new_hot_station', 'response_frame', 'response_delay',
                           'censored', *MIGRATION_FIELDS),
    'burst_response': (*IDENTITY, 'burst_index', 'start', 'stop', 'block_stop', 'duration',
                       *BURST_GATE_FIELDS, 'recovery_frame', 'recovery_time', 'recovery_censored',
                       'burst_peak_backlog_mbit', *BURST_FIELDS),
    'dynamic_summary': ('table', 'aggregation', *IDENTITY, 'group', 'metric',
                        'replicates', 'observations', 'defined', 'total', 'mean'),
}


def _records(stream):
    return csv.reader((line.decode('utf-8') for line in stream), strict=True)


def _index(path):
    """Index CSV byte offsets by trajectory and frame, keeping metric rows on disk."""
    index = {job: [None] * FRAMES for job in product(inputs.SCENARIOS, range(10), inputs.METHODS)}
    required = {'scenario', 'replicate_id', 'model_seed', 'method', 'frame', *NUMERIC}
    with path.open('rb') as stream:
        records = _records(stream)
        header = next(records, [])
        if header:
            header[0] = header[0].removeprefix('\ufeff')
        if missing := required.difference(header):
            raise ValueError(f'Missing frame_metrics.csv columns: {sorted(missing)}')
        if len(header) != len(set(header)):
            raise ValueError('Duplicate frame_metrics.csv columns')
        s, r, m, f = map(header.index, ('scenario', 'replicate_id', 'method', 'frame'))
        offset = stream.tell()
        for line, record in enumerate(records, start=2):
            if len(record) != len(header):
                raise ValueError(f'Invalid CSV row width at record {line}')
            job, frame = (record[s], int(record[r]), record[m]), int(record[f])
            if job not in index or not 0 <= frame < FRAMES or index[job][frame] is not None:
                raise ValueError(f'Unexpected or repeated frame at record {line}: {job}/{frame}')
            index[job][frame] = offset
            offset = stream.tell()
    for job, offsets in index.items():
        if None in offsets:
            raise ValueError(f'Missing frame: {job}/{offsets.index(None)}')
    return header, index


def _number(value, allow_blank):
    if allow_blank and not value.strip():
        return None
    result = float(value)
    if not isfinite(result) or result < 0:
        raise ValueError(f'invalid nonnegative metric {value!r}')
    return result


def _trajectory(path, header, job, offsets, binding):
    signature = sha256()
    rows = []
    with path.open('rb') as stream:
        records = _records(stream)
        for frame, offset in enumerate(offsets):
            if stream.tell() != offset:
                stream.seek(offset)
            raw = dict(zip(header, next(records), strict=True))
            try:
                if ((raw['scenario'], int(raw['replicate_id']), raw['method'], int(raw['frame']))
                    != (*job, frame) or raw.get('protocol_scenario', 'S1') != 'S1'
                    or any(key in raw and int(raw[key]) != value for key, value in binding.items())):
                    raise ValueError('frame identity differs from the Phase 3A binding')
                row = {key: _number(raw[key], key in OPTIONAL) for key in NUMERIC}
                gate = row['gate_enabled']
                if (gate is not None or job[2] in GATE_METHODS) and gate not in (0, 1):
                    raise ValueError('missing or non-binary gate_enabled')
            except ValueError as exc:
                raise ValueError(f'{job}/{frame}: {exc}') from exc
            rows.append(row)
            paired = tuple(row[key] for key in PAIRED_INPUTS)
            signature.update(repr((*paired, raw.get('exogenous_hash'))).encode('utf-8') + b'\n')
    return rows, signature.digest()


def _gate_states(identity, rows):
    states = []
    for frame, row in enumerate(rows):
        ratio = row['rolling_ratio']
        # With a zero minimum, any positive rolling demand meets the contrast rule.
        above = (any(row[f'bs{i}_rolling_mbit'] > 0 for i in range(3))
                 if ratio is None else ratio >= THRESHOLD)
        enabled = int(frame + 1 >= GATE_WARMUP and above)
        if enabled != row['gate_enabled']:
            raise ValueError(f'Reconstructed gate differs at {identity}/{frame}')
        states.append(enabled)
    return states


def _cycle(frame):
    cycle, phase = divmod(frame, 128)
    return {'cycle': cycle, 'segment': 'rise' if phase < 64 else 'fall'}


def _mean(values):
    observed = [value for value in values if value is not None]
    return fmean(observed) if observed else None


def _gating(identity, rows, gates, windows):
    events = []
    for frame in range(1, len(gates)):
        if gates[frame] != gates[frame - 1]:
            events.append(dict(identity, frame=frame, direction='open' if gates[frame] else 'close',
                               gate_enabled=gates[frame], **{key: rows[frame][key] for key in RATIOS},
                               **(_cycle(frame) if identity['scenario'] == 'B0' else {})))
    boundaries = [0, *(event['frame'] for event in events), len(gates)]
    runs = [(start, stop, gates[start]) for start, stop in zip(boundaries, boundaries[1:])]
    windows_out = []
    for name, start, stop in windows:
        switches = [event['gate_enabled'] for event in events if start <= event['frame'] < stop]
        opened = sum(switches)
        enabled_frames = sum(gates[start:stop])
        row = dict(identity, window=name, window_start=start, window_stop=stop,
                   gate_open_events=opened, gate_close_events=len(switches) - opened,
                   gate_switches=len(switches), gate_enabled_frames=enabled_frames,
                   gate_enabled_rate=enabled_frames / (stop - start))
        for state, label in enumerate(('closed', 'open')):
            complete = []
            left = right = censored = 0
            for first, end, enabled in runs:
                if enabled == state and first < stop and end > start:
                    clipped_left = first < start or first == 0
                    clipped_right = end > stop or end == len(gates)
                    left += clipped_left
                    right += clipped_right
                    censored += clipped_left or clipped_right
                    if not (clipped_left or clipped_right):
                        complete.append(end - first)
            row.update(zip((f'{label}_{field}' for field in RUN_FIELDS),
                           (len(complete), json.dumps(complete), _mean(complete), left, right, censored),
                           strict=True))
        windows_out.append(row)
    return windows_out, events


def _crossings(identity, rows, gates):
    """End a pending response interval at a recrossing before checking that frame's gate."""
    out, pending = [], None
    for frame in range(1, len(rows)):
        previous, current = rows[frame - 1]['current_ratio'], rows[frame]['current_ratio']
        target = None if current is None else int(current >= THRESHOLD)
        if pending is not None and target is not None and target != pending['target_gate_enabled']:
            pending.update(censored=1, censor_frame=frame, censor_reason='recrossing')
            pending = None
        if previous is not None and target is not None and (previous >= THRESHOLD) != target:
            crossing = dict(identity, crossing_frame=frame, direction='up' if target else 'down',
                            **_cycle(frame), previous_current_ratio=previous, current_ratio=current,
                            nominal_ratio=rows[frame]['nominal_ratio'], rolling_ratio=rows[frame]['rolling_ratio'],
                            target_gate_enabled=target, gate_enabled_at_crossing=gates[frame] if gates is not None else None)
            out.append(crossing)
            if gates is not None:
                pending = crossing
        if pending is not None and gates[frame] == pending['target_gate_enabled']:
            pending.update(response_frame=frame, response_delay=frame - pending['crossing_frame'], censored=0)
            pending = None
    if pending is not None:
        pending.update(censored=1, censor_frame=len(rows), censor_reason='trajectory_end')
    return out


def _migrations(identity, rows, windows):
    nominal = inputs.means('B1', identity['replicate_id'])
    records = []
    for index in range(3):
        start, stop = windows[f'migration{index}']
        old = int(nominal[start - 1].argmax())
        new = int(nominal[stop].argmax())
        limit = windows[f'migration{index}_post32'][1]
        response = next((frame for frame in range(start, limit)
                         if rows[frame][f'bs{new}_leo'] > rows[frame][f'bs{old}_leo']), None)
        record = dict(identity, migration_index=index, center=(start + stop) // 2, start=start, stop=stop,
                      observation_stop=limit, old_hot_station=old, new_hot_station=new, response_frame=response,
                      response_delay=None if response is None else response - start, censored=int(response is None))
        spans = {'transition': (start, stop), **{name: windows[f'migration{index}_{name}']
                                                for name in ('pre16', 'post16', 'post32')}}
        for key in MIGRATION_FIELDS:
            span, field = key.split('_', 1)
            first, end = spans[span]
            record[key] = _mean(row[field] for row in rows[first:end])
        records.append(record)
    return records


def _bursts(identity, rows, gates, windows):
    records = []
    for index in range(8):
        start, stop = windows[f'burst{index}']
        block_stop = 64 * (index + 1)
        pre = rows[start - 8:start]
        during = rows[start:stop]
        after = rows[stop:block_stop]
        reference = fmean(row['backlog_mbit'] for row in pre)
        recovered = next((frame for frame in range(stop, block_stop)
                          if rows[frame]['backlog_mbit'] <= reference), None)
        record = dict(identity, burst_index=index, start=start, stop=stop, block_stop=block_stop,
                      duration=stop - start, recovery_frame=recovered,
                      recovery_time=None if recovered is None else recovered - stop,
                      recovery_censored=int(recovered is None),
                      burst_peak_backlog_mbit=max(row['backlog_mbit'] for row in during))
        if gates is not None:
            opened = next((frame for frame in range(start, stop) if gates[frame]), None)
            record.update(detected=int(opened is not None), missed=int(opened is None),
                          post_end_enabled_frames=0, post_end_enabled_censored=0)
            if opened is not None:
                closed = next((frame for frame in range(stop, block_stop) if not gates[frame]), None)
                record.update(open_delay=opened - start, close_censored=int(closed is None),
                              close_delay=None if closed is None else closed - stop)
                if gates[stop - 1]:
                    observed_stop = block_stop if closed is None else closed
                    record.update(post_end_enabled_frames=observed_stop - stop,
                                  post_end_enabled_censored=int(closed is None))
        for span, observations in (('pre8', pre), ('burst', during), ('post_block', after)):
            for field in PERFORMANCE:
                record[f'{span}_{field}'] = _mean(row[field] for row in observations)
        records.append(record)
    return records


def _analyze(path, header, job, offsets):
    scenario, replicate, method = job
    binding = inputs.binding(replicate)
    identity = dict(scenario=scenario, **binding, protocol_scenario='S1', method=method)
    rows, signature = _trajectory(path, header, job, offsets, binding)
    intervals = inputs.windows(scenario)
    windows = {name: (start, stop) for name, start, stop in intervals}
    gates = _gate_states(identity, rows) if method in GATED else None
    result = {}
    if gates is not None:
        result['gating_analysis'], result['gate_events'] = _gating(identity, rows, gates, intervals)
    if scenario == 'B0':
        observed = [int(row['gate_enabled']) for row in rows] if method == ALWAYS else gates
        result['B0_crossings'] = _crossings(identity, rows, observed)
    elif scenario == 'B1':
        result['migration_response'] = _migrations(identity, rows, windows)
    elif scenario == 'B2':
        result['burst_response'] = _bursts(identity, rows, gates, windows)
    return signature, result


def _parallel(path, header, index, workers):
    jobs = iter(index.items())
    if workers == 1:
        for job, offsets in jobs:
            yield job, _analyze(path, header, job, offsets)
        return
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending = deque()

        def submit():
            item = next(jobs, None)
            if item is not None:
                job, offsets = item
                pending.append((job, pool.submit(_analyze, path, header, job, offsets)))

        for _ in range(workers):
            submit()
        while pending:
            job, future = pending.popleft()
            result = future.result()
            submit()
            yield job, result


SUMMARY = {
    'gating_analysis': ('window', (*GATE_COUNTS, 'gate_enabled_rate',
                                  *(f'{state}_{field}' for state in ('closed', 'open')
                                    for field in RUN_FIELDS if field != 'duration_frames'))),
    'B0_crossings': ('direction', ('response_delay', 'censored')),
    'migration_response': ('migration_index', ('response_delay', 'censored', *MIGRATION_FIELDS)),
    'burst_response': ('duration', (*BURST_GATE_FIELDS, 'recovery_time', 'recovery_censored',
                                    'burst_peak_backlog_mbit', *BURST_FIELDS)),
}


def _collect(summary, name, rows):
    if name not in SUMMARY:
        return
    group_by, metrics = SUMMARY[name]
    for row in rows:
        replicate, seed = row['replicate_id'], row['model_seed']
        for level, identity in (('scenario', None), ('environment', replicate), ('model', seed)):
            key = name, row['scenario'], row['method'], level, identity, row[group_by]
            if key not in summary:
                summary[key] = set(), 0, {metric: [0, 0] for metric in metrics}
            reps, observations, totals = summary[key]
            reps.add(replicate)
            for metric, counts in totals.items():
                if (value := row.get(metric)) is not None:
                    counts[0] += 1
                    counts[1] += value
            summary[key] = reps, observations + 1, totals


def _summary_rows(summary):
    for key, (reps, observations, totals) in summary.items():
        table, scenario, method, level, group_identity, group = key
        identity = dict(scenario=scenario, method=method, protocol_scenario='S1')
        if level == 'environment':
            identity.update(inputs.binding(group_identity))
        elif level == 'model':
            identity.update(model_seed=group_identity, policy_seed=group_identity)
        for metric, (defined, total) in totals.items():
            yield dict(identity, table=table, aggregation=level, group=group, metric=metric,
                       replicates=len(reps), observations=observations, defined=defined,
                       total=total if defined else None, mean=total / defined if defined else None)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error('--workers must be positive')
    path = inputs.OUT / 'frame_metrics.csv'
    header, index = _index(path)
    summary = {}
    references = {}
    with TemporaryDirectory(prefix='.dynamic-', dir=inputs.OUT) as directory:
        staged = {name: Path(directory) / f'{name}.csv' for name in TABLES}
        with ExitStack() as stack:
            writers = {}
            for name, fields in TABLES.items():
                stream = stack.enter_context(staged[name].open('w', encoding='utf-8', newline=''))
                writers[name] = csv.DictWriter(stream, fields, lineterminator='\n')
                writers[name].writeheader()
            for job, (signature, tables) in _parallel(path, header, index, min(args.workers, len(index))):
                if references.setdefault(job[:2], signature) != signature:
                    raise ValueError(f'Paired frame inputs differ across methods: {job}')
                for name, rows in tables.items():
                    writers[name].writerows(rows)
                    _collect(summary, name, rows)
            writers['dynamic_summary'].writerows(_summary_rows(summary))
        for staged_path in staged.values():
            staged_path.replace(inputs.OUT / staged_path.name)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
