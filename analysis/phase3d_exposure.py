"""Measure Phase 3D teacher search exposure and committed station outcomes."""

from collections import Counter
from math import isfinite

import numpy as np

from analysis.p0_report import TAU
from analysis.search_ablation import TOL
from analysis.v2_milestone3_policy import BUDGET
from analysis.v2_milestone3_scenarios import TASK_SHAPE


STATIONS, USERS = map(range, TASK_SHAPE)


def _rate(numerator, denominator):
    return numerator / denominator if denominator else None


def jain(counts):
    """Return Jain's index of nonnegative counts, with no value for a zero vector."""
    counts = tuple(counts)
    return _rate(sum(counts) ** 2, len(counts) * sum(value ** 2 for value in counts))


def exposure_gap(v, n):
    """Return the range of station coverages when all denominators are positive."""
    coverage = [_rate(visits, eligible) for visits, eligible in zip(v, n, strict=True)]
    return max(coverage) - min(coverage) if coverage and None not in coverage else None


def _require(condition, frame, message):
    if not condition:
        raise ValueError(f'Phase 3D frame {frame}: {message}')


def _score(value):
    return type(value) in (int, float) and isfinite(value)


def _mask_key(mask):
    return tuple(map(tuple, mask))


def _check_attempts(row, search, plan, valid, attempts):
    frame = row['frame']
    initial = [[int(j in eligible) for j in USERS] for eligible in valid]
    initial_score = search.get('initial_G1', attempts[0]['incumbent_score'] if attempts else None)
    _require(search.get('budget', BUDGET) == search.get('search_limit', BUDGET) == BUDGET
             and search.get('initial_b', initial) == initial
             and (initial_score is None and not attempts or _score(initial_score)),
             frame, 'invalid budget or initial action')
    committed = row.get('action', {})
    if 'l' in committed:
        _require(committed['l'] == [[1 - bit for bit in bits] for bits in initial],
                 frame, 'eligible users differ from the committed local mask')

    cache = {_mask_key(initial): initial_score}
    incumbent, incumbent_score = initial, initial_score
    remaining, hits, cuts, accepted = BUDGET - 1, 0, 0, 0
    moves, charges = [], [(1, 0, 1)]
    for index, attempt in enumerate(attempts):
        i, j = attempt['i'], attempt['j']
        _require(type(i) is type(j) is int and plan
                 and (i, j) == plan[index % len(plan)] and not cuts,
                 frame, f'attempt {index + 1} is out of plan order')
        candidate = [bits.copy() for bits in incumbent]
        candidate[i][j] ^= 1
        key = _mask_key(candidate)
        cache_hit = key in cache
        scored = not cache_hit and remaining > 0
        available = cache_hit or scored
        score = attempt['score']
        _require(attempt['before'] == incumbent and attempt['b'] == candidate
                 and attempt['incumbent_score'] == incumbent_score
                 and attempt['cache_hit'] == cache_hit and attempt['scored'] == scored
                 and (_score(score) if available else score is None)
                 and (not cache_hit or score == cache[key]),
                 frame, f'invalid flip or score at attempt {index + 1}')
        strict = available and score < incumbent_score - TOL
        remaining -= scored
        _require(attempt['accepted'] == strict and attempt['remaining'] == remaining,
                 frame, f'invalid acceptance or remaining budget at attempt {index + 1}')
        if available:
            moves.append(dict(b=candidate, incumbent_b=incumbent, G1=score,
                              incumbent_G1=incumbent_score, accepted=strict))
            charges.append((scored, cache_hit, BUDGET - remaining))
        if scored:
            cache[key] = score
        if strict:
            incumbent, incumbent_score = candidate, score
        hits += cache_hit
        cuts += not available
        accepted += strict

    used = BUDGET - remaining
    fields = dict(used=used, climb_used=used, cache_hits=hits, truncated=cuts, duplicate_inputs=0,
                  accepted_single_bit_moves=accepted, moves=moves)
    _require(all(search.get(key, value) == value for key, value in fields.items())
             and row.get('candidate_count', used) == used
             and committed.get('b', incumbent) == incumbent
             and row.get('active_score', incumbent_score) == incumbent_score,
             frame, 'attempts disagree with the search totals or committed action')
    if 'candidate_path' in search:
        _require([(_mask_key(item['b']), item['active_score'])
                  for item in search['candidate_path']] == list(cache.items()),
                 frame, 'attempts disagree with the scored candidate path')
    if 'events' in search:
        _require([(event['new'], event['cache_hits'], event['used_after'])
                  for event in search['events']] == charges,
                 frame, 'attempts disagree with the evaluation events')


def visit_rows(rows):
    """Yield one validated visit record per teacher frame, in trajectory order."""
    previous = None
    for row in rows:
        frame = row.get('frame')
        try:
            _require(type(frame) is int and frame >= 0 and (previous is None or frame == previous + 1),
                     frame, 'expected contiguous frames')
            search = row['search_record']
            teacher = search['teacher']
            order, valid, offsets, plan, attempts = (
                teacher[key] for key in ('station_order', 'valid', 'offsets', 'plan', 'attempts'))
            ordered_plan = [tuple(position) for position in plan]
            _require(all(type(i) is int for i in order) and sorted(order) == list(STATIONS)
                     and len(valid) == len(offsets) == len(STATIONS)
                     and all(type(offset) is int and offset >= 0 for offset in offsets)
                     and all(isinstance(users, list) and users == sorted(set(users))
                             and all(type(j) is int and j in USERS for j in users) for users in valid)
                     and sorted(ordered_plan) == [(i, j) for i in STATIONS for j in valid[i]],
                     frame, 'invalid station order, offsets, or eligible-user plan')
            _check_attempts(row, search, ordered_plan, valid, attempts)
        except (IndexError, KeyError, TypeError) as error:
            raise ValueError(f'Phase 3D frame {frame}: malformed visit ledger ({error})') from error
        previous = frame
        yield dict(frame=frame, station_order=order, valid=valid, offsets=offsets,
                   plan=plan, attempts=attempts)


def _system_metrics(rows, start, stop):
    """Use the Phase 3C task observer's exact times and only in-window drain events."""
    work = np.asarray([row['workload_bits'] for row in rows], dtype=float).reshape(-1, *TASK_SHAPE)
    local = np.asarray([row['action']['l'] for row in rows]).reshape(work.shape)
    exact = np.asarray([row['task_delay_exact_s'] for row in rows], dtype=float).reshape(work.shape)
    sat_users = np.asarray([row['leo_users_by_bs'] for row in rows], dtype=int).reshape(-1, len(STATIONS))
    arrival = work > 0
    for frame, row in enumerate(rows, start):
        immediate = exact[frame - start]
        _require(np.all(np.isnan(immediate) | ((0 <= immediate) & (immediate <= TAU + 1e-9))),
                 frame, 'invalid same-frame completion duration')
        for event in row['task_delay_resolutions']:
            source = event['task_source_frame']
            if source < start:
                continue
            i, j = event['station'], event['user']
            duration = event['exact_s']
            _require(start <= source < frame and i in STATIONS and j in USERS
                     and arrival[source - start, i, j] and np.isnan(exact[source - start, i, j])
                     and _score(duration) and (frame - source) * TAU - 1e-9 <= duration
                     <= (frame + 1 - source) * TAU + 1e-9,
                     frame, 'invalid or repeated task resolution')
            exact[source - start, i, j] = duration

    done = np.isfinite(exact)
    censored = np.where(done, exact, np.arange(stop - start, 0, -1)[:, None, None] * TAU)
    workload = work.sum(axis=(0, 2)) / 1e6
    nonlocal_tasks = (arrival & (local == 0)).sum(axis=(0, 2))
    for i in STATIONS:
        total = int(arrival[:, i].sum())
        completed = exact[:, i][arrival[:, i] & done[:, i]]
        sat_total = int(sat_users[:, i].sum())
        record = dict(workload_total_mbit=float(workload[i]),
                      workload_mbit=_rate(float(workload[i]), stop - start),
                      workload_share=_rate(float(workload[i]), float(workload.sum())),
                      nonlocal_tasks=int(nonlocal_tasks[i]),
                      nonlocal_task_share=_rate(int(nonlocal_tasks[i]), int(nonlocal_tasks.sum())),
                      sat_users_total=sat_total, sat_users_mean=_rate(sat_total, stop - start),
                      total_tasks=total, completed_tasks=int(completed.size),
                      censored_tasks=total - int(completed.size))
        for name, sample in (('completed', completed), ('censored', censored[:, i][arrival[:, i]])):
            p95, p99 = map(float, np.percentile(sample, (95, 99))) if sample.size else (None, None)
            record.update({f'delay_{name}_p95_s': p95, f'delay_{name}_p99_s': p99})
        yield record


def summarize(rows, start, stop):
    """Summarize a half-open window of teacher trajectory rows.

    Attempt and miss rates are fractions of window frames. A miss requires an
    eligible user, an exhausted budget, and no new score at the station.
    Workload and nonlocal-task shares are fractions of the corresponding totals
    across all stations. Censored quantiles include both observed completions
    and elapsed times for tasks still unfinished at the end of the window.
    """
    if type(start) is not int or type(stop) is not int or not 0 <= start <= stop <= len(rows):
        raise ValueError(f'Invalid Phase 3D window [{start}, {stop})')
    subset = rows[start:stop]
    by_station = [Counter() for i in STATIONS]
    by_user = [[Counter() for j in USERS] for i in STATIONS]
    for frame, visit in enumerate(visit_rows(subset), start):
        _require(visit['frame'] == frame, frame, 'trajectory index differs from frame')
        first = {}
        covered, attempted = set(), set()
        used = 1
        for attempt in visit['attempts']:
            i, j = attempt['i'], attempt['j']
            station, user = by_station[i], by_user[i][j]
            attempted.add(i)
            station['attempts'] += 1
            user['attempts'] += 1
            if attempt['scored']:
                used += 1
                first.setdefault(i, used)
                station['scored'] += 1
                covered.add((i, j))
            elif attempt['cache_hit']:
                station['cache_hits'] += 1
            else:
                station['truncated'] += 1
            if attempt['accepted']:
                station['a'] += 1
                station['accepted_gain'] += attempt['incumbent_score'] - attempt['score']
                user['accepts'] += 1
        for i, j in covered:
            by_user[i][j]['visits'] += 1
            by_station[i]['v'] += 1
        for i, eligible in enumerate(visit['valid']):
            station = by_station[i]
            station['n'] += len(eligible)
            station['eligible_frames'] += bool(eligible)
            station['attempt_frames'] += i in attempted
            station['miss_frames'] += bool(eligible) and used == BUDGET and i not in first
            station['scored_frames'] += i in first
            station['sum_first_position'] += first.get(i, 0)
            for j in eligible:
                by_user[i][j]['eligible_frames'] += 1

    stations, users = [], []
    for i, system in enumerate(_system_metrics(subset, start, stop)):
        count = by_station[i]
        record = {key: count[key] for key in ('n', 'v', 'a', 'eligible_frames', 'attempt_frames',
                  'miss_frames', 'scored_frames', 'attempts', 'scored', 'cache_hits',
                  'truncated', 'accepted_gain')}
        stations.append(dict(station=i, **record, coverage=_rate(count['v'], count['n']),
                             mean_scored=_rate(count['scored'], stop - start),
                             attempt_rate=_rate(count['attempt_frames'], stop - start),
                             miss_rate=_rate(count['miss_frames'], stop - start),
                             mean_first_position=_rate(count['sum_first_position'], count['scored_frames']),
                             **system))
        for j, user in enumerate(by_user[i]):
            record = {key: user[key] for key in ('eligible_frames', 'attempts', 'visits', 'accepts')}
            users.append(dict(station=i, user=j, **record,
                              coverage=_rate(user['visits'], user['eligible_frames'])))

    n, v, a = ([station[key] for station in stations] for key in ('n', 'v', 'a'))
    overall = dict(exposure_gap=exposure_gap(v, n), visit_jain=jain(v), accept_jain=jain(a),
                   acceptance_rate=_rate(sum(a), sum(station['scored'] for station in stations)))
    overall.update((f'coverage{i}', station['coverage']) for i, station in enumerate(stations))
    return overall, stations, users
