"""Audit station allocation from sealed Phase 3A neural trajectories.

Run with ``python -B -m analysis.phase3a_allocation --workers 12``.
CSV masks are full [station, user] routing matrices. Station and user IDs
start at zero. Skipped ranks start at one and refer to the local prefix of
the action's own quota. Within-station changes count users missing from that
prefix. The load mask uses the forecast quota on every frame as a reference.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import csv
from itertools import product
import json
from math import fsum, isfinite
from operator import itemgetter
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from analysis import phase3a_inputs as inputs
from analysis import run_v2_milestone3_realistic as m3
from analysis.phase11_replay import _topk

import numpy as np

FRAMES = 512
REPLICATES = 10
STATIONS, USERS = SHAPE = (3, 10)
CONTROL = 'C_trueDPP_b16'
CATEGORIES = ('total_count', 'station_only', 'within_only', 'both', 'unchanged')
BINDING_FIELDS = ('replicate_id', 'model_seed', 'policy_seed', 'workload_seed', 'channel_seed')
STATION_FIELDS = (
    'optional', 'forced', 'load_pressure_bits', 'topk_leo', 'load_leo', 'first_leo',
    'final_leo', 'neighbor_delta', 'neighbor_users_changed', 'first_within_changes',
    'final_within_changes', 'first_skipped_ranks', 'final_skipped_ranks', 'ranking',
)
STATION_COLUMNS = tuple(tuple(f'{field}_bs{i}' for field in STATION_FIELDS)
                        for i in range(STATIONS))
FRAME_FIELDS = (
    'scenario', 'replicate_id', 'model_seed', 'method', 'frame', 'protocol_scenario',
    'policy_seed', 'workload_seed', 'channel_seed', 'forecast_total_leo', 'k',
    'load_priority_station', 'ranked_optional_flat_indices',
    *(column for columns in STATION_COLUMNS for column in columns),
    'local_mask', 'topk_mask', 'load_mask', 'first_mask', 'final_mask',
    'topk_final_hamming', 'topk_score', 'first_score', 'final_score', 'gain', 'category',
)
SUMMARY_FIELDS = ('category', 'count', 'rate', 'mean_gain', 'median_gain', 'cumulative_gain')
OUTPUT_NAMES = ('station_allocation_frames.csv', 'station_allocation_analysis.csv',
                'station_allocation_by_replicate.csv')


def _json(value):
    return json.dumps(value, separators=(',', ':'), allow_nan=False)


def _skipped(ranking, selected, quota):
    return [rank for rank, user in enumerate(ranking[:quota], 1) if not selected[user]]


def _category(topk_counts, final_counts, within_changes):
    if topk_counts.sum() != final_counts.sum():
        return 'total_count'
    if not np.array_equal(topk_counts, final_counts):
        return 'both' if within_changes else 'station_only'
    return 'within_only' if within_changes else 'unchanged'


def _frame(row, queue, binding):
    from analysis.phase1_candidate_search import pressure_bits, priority_station

    action, search = row['action'], row['search_record']
    work, local = np.asarray(row['workload_bits'], dtype=float), np.asarray(action['l'])
    m3.require(work.shape == local.shape == SHAPE, 'wrong station/user dimensions')
    topk = _topk(row, work, action)
    phase = search['phase1']
    forecast = float(search['forecast_total_leo'])
    m3.require(isfinite(forecast), 'nonfinite total LEO forecast')
    k = min(len(topk.ranking), max(0, round(forecast) - int(topk.forced_leo.sum())))
    m3.require(k == search['forecast_optional_k'] == phase['forecast_optional_k'],
               'forecast optional quota differs from the archive')
    raw_topk = topk.prefix(k)

    pressure = pressure_bits(SimpleNamespace(Q_bs=queue), work, local)
    priority = priority_station(pressure)
    m3.require(pressure == phase['pressure_bits'] and priority == phase['priority_station'],
               'load pressure or priority differs from the archived pre-frame state')
    # Stable partition by the priority station, preserving the global rank within each part.
    load_rank = sorted(topk.ranking, key=lambda user: user // USERS != priority)
    load = topk.prefix(0)
    load.ravel()[load_rank[:k]] = 0

    path = search['candidate_path']
    batches = search['evaluated_batches']
    first_size = batches[0]
    m3.require(type(first_size) is int and 1 <= first_size <= len(path)
               and first_size == phase['first_total']
               and len(path) == sum(batches) == row['candidate_count'],
               'invalid first-round boundary or candidate count')
    candidates = []
    for item in path:
        mask = np.asarray(item['b'])
        score = float(item['active_score'])
        m3.require(topk.is_legal(mask) and isfinite(score), 'illegal candidate mask or active score')
        candidates.append((score, mask.astype(np.uint8).tobytes()))
    scores = {mask: score for score, mask in candidates}
    m3.require(len(scores) == len(candidates), 'duplicate complete mask in the scored path')
    first_round = candidates[:first_size]
    topk_key = raw_topk.tobytes()
    m3.require(any(mask == topk_key for _, mask in first_round),
               f'forecast TopK prefix k={k} is missing from the scored first round')
    topk_score = scores[topk_key]
    load_index = phase['load_index']
    if load_index is not None:
        m3.require(0 <= load_index < first_size and first_round[load_index][1] == load.tobytes(),
                   'archived load candidate differs from the reconstructed mask')

    # The first round breaks exact ties by the full mask. Neighborhood moves
    # accept only strict improvements, so a later equal score keeps the incumbent.
    first_score, first_key = min(first_round)
    final_score, final_key = min([(first_score, first_key), *candidates[first_size:]],
                                 key=itemgetter(0))
    first = np.frombuffer(first_key, dtype=np.uint8).reshape(SHAPE)
    final = np.frombuffer(final_key, dtype=np.uint8).reshape(SHAPE)
    m3.require(first_score == search['initial_G1']
               and topk.optional_count(first) == row['first_batch_optional_k'],
               'first-round winner differs from the archive')
    m3.require(final_score == row['active_score'] and np.array_equal(final, action['b']),
               'final mask or active score differs from the scored path')

    topk_counts, load_counts, first_counts, final_counts = (
        np.count_nonzero(topk.eligible & (mask == 0), axis=1)
        for mask in (raw_topk, load, first, final)
    )
    ranks = [[] for _ in range(STATIONS)]
    for flat_user in topk.ranking:
        station, user = divmod(flat_user, USERS)
        ranks[station].append(user)
    optional = topk.optional.sum(axis=1)
    forced = topk.forced_leo.sum(axis=1)
    neighbor_changes = np.count_nonzero(first != final, axis=1)
    gain = topk_score - final_score
    result = {
        'scenario': row['load_scenario'], **binding, 'method': row['method'], 'frame': row['frame'],
        'protocol_scenario': row['scenario'], 'forecast_total_leo': forecast, 'k': k,
        'load_priority_station': priority, 'ranked_optional_flat_indices': _json(topk.ranking),
        'local_mask': _json(local.tolist()), 'topk_mask': _json(raw_topk.tolist()),
        'load_mask': _json(load.tolist()), 'first_mask': _json(first.tolist()),
        'final_mask': _json(final.tolist()), 'topk_final_hamming': int(np.count_nonzero(raw_topk != final)),
        'topk_score': topk_score, 'first_score': first_score, 'final_score': final_score, 'gain': gain,
    }
    within_changes = 0
    for i, columns in enumerate(STATION_COLUMNS):
        first_skipped = _skipped(ranks[i], first[i] == 0, first_counts[i] - forced[i])
        final_skipped = _skipped(ranks[i], final[i] == 0, final_counts[i] - forced[i])
        within_changes += len(final_skipped)
        result.update(zip(columns, (
            optional[i], forced[i], pressure[i], topk_counts[i], load_counts[i], first_counts[i],
            final_counts[i], final_counts[i] - first_counts[i], neighbor_changes[i],
            len(first_skipped), len(final_skipped), _json(first_skipped), _json(final_skipped),
            _json(ranks[i]),
        ), strict=True))
    result['category'] = _category(topk_counts, final_counts, within_changes)
    return result


def _chunk_key(job):
    return '{}/{}/{}'.format(*job)


def _scan(task):
    job, receipt, identity, gate = task
    scenario, replicate, method = job
    key = _chunk_key(job)
    path = m3.check_receipt(inputs.OUT, receipt, inputs.chunk(*job))
    document = m3.read_sealed(path)
    binding = inputs.binding(replicate)
    m3.require(document['job'] == list(job) and document['binding'] == binding
               and document['identity'] == identity and document['gate'] == gate,
               f'chunk job, binding, identity or gate differs: {key}')
    weight, records = document['weight'], document['records']
    m3.require(isinstance(records, list) and len(records) == FRAMES, f'wrong frame count: {key}')
    m3.require(weight['seed'] == binding['model_seed'] and weight['architecture'] == 'HierAttn'
               and weight['tensor_sha256'] == records[0]['initial_parameter_sha256'],
               f'wrong checkpoint binding: {key}')
    queue = np.zeros(SHAPE)
    previous = None
    frames = []
    for frame, row in enumerate(records):
        where = f'{key}/frame{frame}'
        try:
            m3.require(row['scenario'] == 'S1' and row['load_scenario'] == scenario
                       and row['method'] == method and row['frame'] == frame
                       and row['seed'] == binding['policy_seed']
                       and all(type(row[field]) is int and row[field] == binding[field]
                               for field in BINDING_FIELDS)
                       and (previous is None or row['state_hash'] == previous),
                       'frame identity or state chain differs')
            frames.append(_frame(row, queue, binding))
            queue = np.asarray(row['after']['Q_bs_bits'], dtype=float)
            m3.require(queue.shape == SHAPE and np.isfinite(queue).all() and (queue >= 0).all(),
                       'invalid committed BS queue')
            previous = row['after_state_hash']
        except (KeyError, IndexError, TypeError, ValueError, RuntimeError, OverflowError) as exc:
            raise ValueError(f'{where}: {exc}') from exc
    return frames


def _summarize(groups, denominator):
    for category in CATEGORIES:
        gains = groups.get(category, ())
        count = len(gains)
        total = fsum(gains)
        yield dict(category=category, count=count, rate=count / denominator,
                   mean_gain=total / count if count else None,
                   median_gain=median(gains) if count else None, cumulative_gain=total)


def _writer(stream, fields):
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    return writer


def run(workers=12):
    m3.require(workers >= 1, 'workers must be positive')
    science_path = m3.contained(inputs.OUT, inputs.OUT / 'science.json')
    science = m3.read_sealed(science_path)
    jobs = list(inputs.jobs())
    m3.product(jobs, product(inputs.SCENARIOS, range(REPLICATES), inputs.METHODS), 'Phase 3A jobs')
    m3.product(science['chunks'], map(_chunk_key, jobs), 'Phase 3A science receipts')
    neural = [job for job in jobs if job[2] != CONTROL]
    m3.require(len(neural) * FRAMES == 204800, 'wrong expected neural frame count')
    tasks = [(job, science['chunks'][_chunk_key(job)], science['identity'], science['gate'])
             for job in neural]
    gains = defaultdict(lambda: defaultdict(list))

    # Stage the reports until every neural chunk has passed verification.
    with TemporaryDirectory(dir=inputs.OUT, prefix='.station_allocation.') as stage:
        frame_path, analysis_path, replicate_path = (Path(stage) / name for name in OUTPUT_NAMES)
        written = 0
        with ExitStack() as stack:
            frames = stack.enter_context(frame_path.open('w', newline='', encoding='utf-8'))
            replicates = stack.enter_context(replicate_path.open('w', newline='', encoding='utf-8'))
            pool = stack.enter_context(ProcessPoolExecutor(max_workers=workers))
            frame_writer = _writer(frames, FRAME_FIELDS)
            replicate_writer = _writer(replicates, ('scenario', *BINDING_FIELDS, 'method', *SUMMARY_FIELDS))
            for (scenario, replicate, method), rows in zip(neural, pool.map(_scan, tasks), strict=True):
                frame_writer.writerows(rows)
                written += len(rows)
                by_category = defaultdict(list)
                for row in rows:
                    by_category[row['category']].append(row['gain'])
                for category, values in by_category.items():
                    gains[scenario, method][category].extend(values)
                binding = inputs.binding(replicate)
                for summary in _summarize(by_category, FRAMES):
                    replicate_writer.writerow(dict(scenario=scenario, method=method, **binding, **summary))

        m3.require(written == 204800, f'wrong output frame count: {written}')
        with analysis_path.open('w', newline='', encoding='utf-8') as summary_file:
            writer = _writer(summary_file, ('scenario', 'method', *SUMMARY_FIELDS))
            for (scenario, method), groups in gains.items():
                for summary in _summarize(groups, REPLICATES * FRAMES):
                    writer.writerow(dict(scenario=scenario, method=method, **summary))

        destinations = [m3.target(inputs.OUT, inputs.OUT / name) for name in OUTPUT_NAMES]
        for source, destination in zip((frame_path, analysis_path, replicate_path), destinations, strict=True):
            source.replace(destination)
    print(f'Wrote {written} Phase 3A neural allocation frames to {inputs.OUT}', flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=12)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error('--workers must be positive')
    run(args.workers)


if __name__ == '__main__':
    main()
