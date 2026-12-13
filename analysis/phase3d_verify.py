"""Audit Phase 3D teacher visits, quota decisions and checkpoint boundaries."""

from math import isfinite
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from analysis import phase3a_policy as phase3a
from analysis import phase3b_model as quota_model
from analysis import phase3c_verify as previous
from analysis import phase3d_inputs as inputs
from analysis import v2_hybrid_search as hybrid
from analysis import v2_milestone3_policy as legacy
from analysis.phase1_candidate_search import pressure_bits, priority_station
from analysis.phase3b_policy import _verify_path
from analysis.run_v2_milestone3_realistic import is_sha, nonnegative, require
from analysis.search_ablation import TOL


QUOTA = inputs.N[3:]
PRESSURE = ('Pressure_K0', 'Pressure_K4')
SHAPE = (3, 10)
CLIMB_PASSES = 8  # P0's legacy default.


def _historical_rows(rows, method):
    require(method in inputs.METHODS and isinstance(rows, list) and rows
            and all(isinstance(row, dict) and row.get('method') == method for row in rows),
            f'invalid Phase 3D trajectory identity: {method}')
    if method in inputs.C:
        return [dict(row, method=inputs.C[0]) for row in rows], inputs.C[0]
    return rows, method


def _visit_plan(method, frame, valid):
    variant = inputs.C.index(method)
    start = frame % SHAPE[0] if variant in (1, 3, 4) else 0
    stations = [(start + i) % SHAPE[0] for i in range(SHAPE[0])]
    offsets = [(frame // SHAPE[0]) % len(users) if users and variant == 4 else 0
               for users in valid]
    shifted = [users[offset:] + users[:offset] for users, offset in zip(valid, offsets, strict=True)]
    if variant < 2:
        plan = [(i, j) for i in stations for j in shifted[i]]
    else:
        plan = [(i, shifted[i][rank]) for rank in range(max(map(len, shifted)))
                for i in stations if rank < len(shifted[i])]
    return stations, offsets, plan


def _climb_event(scored, used, best):
    return dict(phase='climb', requested=1, new=int(scored), cache_hits=int(not scored),
                duplicate_inputs=0, truncated=0, used_after=used, best_after=best, scored=scored)


def verify_teacher(row, method):
    """Replay the canonical legacy C climb from its visit and score ledgers."""
    frame = row['frame']
    where = (method, frame)
    require(method in inputs.C and row['method'] == method and type(frame) is int and frame >= 0,
            f'invalid teacher identity: {where}')
    local = legacy._matrix(row['action']['l'], SHAPE, 'local decisions', where)
    require(np.isin(local, (0, 1)).all(), f'invalid teacher local bits: {where}')
    work = legacy._matrix(row['workload_bits'], SHAPE, 'workload', where)
    bs, sat, prop = (legacy._matrix(row['channels'][key], SHAPE, key, where)
                     for key in ('R_bs_bps', 'R_sat_bps', 'T_prop_s'))
    bs_time = np.divide(work, bs, out=np.full_like(work, np.inf), where=bs > 0)
    sat_time = np.divide(work, sat, out=np.full_like(work, np.inf), where=sat > 0) + prop
    tau = 5.0  # Legacy S1 frame duration.
    decoder = hybrid.TopKDecoder(np.zeros_like(work), local, work,
                                 bs_ok=bs_time <= tau, sat_ok=sat_time <= tau)
    valid = [np.flatnonzero(station).tolist() for station in decoder.optional]
    stations, offsets, plan = _visit_plan(method, frame, valid)
    search = row['search_record']
    teacher = search.get('teacher')
    require(isinstance(teacher, dict)
            and teacher.keys() == {'station_order', 'valid', 'offsets', 'plan', 'attempts'}
            and teacher['station_order'] == stations and teacher['valid'] == valid
            and teacher['offsets'] == offsets and isinstance(teacher['plan'], list)
            and all(isinstance(pair, (tuple, list)) for pair in teacher['plan'])
            and [list(pair) for pair in teacher['plan']] == [list(pair) for pair in plan]
            and isinstance(teacher['attempts'], list), f'wrong teacher visit plan: {where}')

    budget = legacy.BUDGET
    path = search['candidate_path']
    incumbent = decoder.prefix(0).tolist()
    score = search['initial_G1']
    require(search['budget'] == search['search_limit'] == budget
            and search['reserved_fallback'] == search['fallback_used'] == 0
            and isinstance(path, list) and 1 <= len(path) <= budget
            and search['initial_b'] == incumbent and type(score) in (int, float) and isfinite(score)
            and path[0] == dict(b=incumbent, active_score=score), f'wrong teacher start: {where}')
    cache = {tuple(map(tuple, incumbent)): score}
    attempts = iter(teacher['attempts'])
    best = score
    events, moves = [_climb_event(True, 1, best)], []
    truncated = False
    accepted = hits = 0
    stop = 'max_passes'
    for passes in range(1, CLIMB_PASSES + 1):
        improved = False
        for i, j in plan:
            trial = [station.copy() for station in incumbent]
            trial[i][j] = 1 - trial[i][j]
            key = tuple(map(tuple, trial))
            hit = key in cache
            scored = not hit and len(cache) < budget
            if scored:
                index = len(cache)
                require(index < len(path) and path[index]['b'] == trial
                        and type(path[index]['active_score']) in (int, float)
                        and isfinite(path[index]['active_score']),
                        f'wrong teacher charged candidate: {where}/{index}')
                cache[key] = path[index]['active_score']
            trial_score = cache.get(key)
            strict = trial_score is not None and trial_score < score - TOL
            attempt = next(attempts, None)
            expected = dict(i=i, j=j, before=incumbent, b=trial, incumbent_score=score,
                            score=trial_score, accepted=strict, cache_hit=hit, scored=scored,
                            remaining=budget - len(cache))
            require(attempt == expected
                    and all(attempt[k] is expected[k] for k in ('accepted', 'cache_hit', 'scored'))
                    and all(type(attempt[k]) is int for k in ('i', 'j', 'remaining')),
                    f'wrong teacher attempt: {where}/{passes}/{i}/{j}')
            if trial_score is None:
                truncated, stop = True, 'budget'
                break
            hits += int(hit)
            best = min(best, trial_score)
            events.append(_climb_event(scored, len(cache), best))
            moves.append(dict(b=trial, incumbent_b=incumbent, G1=trial_score,
                              incumbent_G1=score, accepted=strict))
            if strict:
                incumbent, score = trial, trial_score
                improved = True
                accepted += 1
        if truncated:
            break
        if not improved:
            stop = 'local_optimum'
            break

    require(len(teacher['attempts']) == len(moves) + int(truncated)
            and row['candidate_count'] == search['used'] == search['climb_used'] == len(path) == len(cache)
            and search['search_used'] == search['duplicate_inputs'] == 0
            and search['truncated'] == int(truncated) and search['cache_hits'] == hits
            and search['passes'] == passes and search['stop_reason'] == stop
            and search['candidate_counts'] == [1 + len(teacher['attempts'])]
            and search['candidate_caps'] == [1 + np.count_nonzero(local == 0)]
            and search['accepted_single_bit_moves'] == accepted and search['moves'] == moves
            and all(type(move['accepted']) is bool for move in search['moves'])
            and row['action']['b'] == incumbent and row['active_score'] == score,
            f'wrong teacher ledger or committed incumbent: {where}')
    require(len(search['events']) == len(events), f'wrong teacher event count: {where}')
    seconds = 0.
    for actual, expected in zip(search['events'], events, strict=True):
        require({key: value for key, value in actual.items() if key != 'seconds'} == expected
                and actual['scored'] is expected['scored']
                and nonnegative(actual.get('seconds')) and actual['seconds'] >= seconds,
                f'wrong teacher scoring event: {where}/{expected["used_after"]}')
        seconds = actual['seconds']


def _verify_quota(row, method, tau, queue):
    where = (method, row['frame'])
    quota, search = row['quota'], row['search_record']
    logits = np.asarray(quota['logits'], dtype=float)
    require(logits.shape == SHAPE and np.isfinite(logits).all(), f'invalid LEO logits: {where}')
    local, work = row['action']['l'], np.asarray(row['workload_bits'], dtype=float)
    bs, sat, prop = (np.asarray(row['channels'][key], dtype=float)
                     for key in ('R_bs_bps', 'R_sat_bps', 'T_prop_s'))
    bs_time = np.divide(work, bs, out=np.full_like(work, np.inf), where=bs > 0)
    sat_time = np.divide(work, sat, out=np.full_like(work, np.inf), where=sat > 0) + prop
    topk = hybrid.TopKDecoder(logits, local, work, bs_ok=bs_time <= tau, sat_ok=sat_time <= tau)
    n = topk.optional.sum(axis=1)
    available, mandatory = int(n.sum()), int(topk.forced_leo.sum())
    require(quota['n'] == n.tolist() and all(type(v) is int for v in quota['n'])
            and row['eligible_sat_mask'] == topk.eligible.tolist()
            and row['forced_sat_mask'] == topk.forced_leo.tolist()
            and row['eligible_sat_users'] == int(topk.eligible.sum())
            and row['forced_sat_users_count'] == mandatory and row['eligible_optional_users'] == available,
            f'wrong optional or forced route ledger: {where}')

    forecast = search['forecast_total_leo']
    require(nonnegative(forecast) and forecast <= logits.size
            and search['forecast_source'] == 'actor_count_head', f'invalid actor count forecast: {where}')
    k0 = min(available, max(0, round(forecast) - mandatory))
    k = min(available, 4) if method.endswith('_K4') else k0
    pressure = pressure_bits(SimpleNamespace(Q_bs=queue), work, local)
    live, site = quota['live_site_sha256'], quota['site_sha256']
    require(is_sha(live), f'missing live quota features: {where}')
    kq = None
    if method in inputs.HEAD:
        require(site == live, f'wrong live quota feature source: {where}')
        mu = previous._verify_distribution(quota, n, where)
        kq = min(available, max(0, round(float(np.sum(mu, dtype=np.float64)))))
    else:
        require(quota['head_sha256'] is None and site is None and quota['probs'] is None,
                f'unexpected head inference evidence: {where}')
        mu = None
        if method == 'Global_K4':
            require(quota['mu'] is None, f'unexpected allocation means: {where}')
        else:
            mu = legacy._matrix(quota['mu'], (SHAPE[0],), 'quota means', where)
            total = sum(pressure)
            expected = (k * np.asarray(pressure) / total if method in PRESSURE and total > 0
                        else np.full(SHAPE[0], k / SHAPE[0]))
            require(np.allclose(mu, expected, atol=1e-12, rtol=0.), f'wrong quota means: {where}')
    for key, expected in (('k0', k0), ('kq', kq), ('k', k)):
        require(type(quota[key]) is type(expected) and quota[key] == expected,
                f'wrong quota total {key}: {where}')

    global_mask = topk.prefix(k)
    station_q = None if method == 'Global_K4' else quota_model.allocate(k, mu, topk, logits)
    target = global_mask if station_q is None else quota_model.station_mask(topk, station_q)
    q = (topk.optional & (target == 0)).sum(axis=1)
    require(quota['q'] == q.tolist() and all(type(v) is int for v in quota['q'])
            and np.all((0 <= q) & (q <= n)) and int(q.sum()) == k
            and np.array_equal(quota['global_mask'], global_mask)
            and np.array_equal(quota['target_mask'], target), f'wrong quota target: {where}')

    first = quota_model.candidate_batch(topk, k, station_q)[:search['budget']]
    phase = search['phase1']
    require(phase['method'] == method and phase['pressure_bits'] == pressure
            and phase['priority_station'] == priority_station(pressure)
            and phase['load_proposed'] is False and phase['load_unique'] is False
            and phase['load_index'] is None and phase['load_station'] is None
            and search['forecast_optional_k'] == phase['forecast_optional_k'] == k0
            and search['ranked_optional_flat_indices'] == list(topk.ranking)
            and phase['budget'] == search['budget'] and phase['mandatory'] == mandatory
            and phase['available_optional_users'] == available
            and phase['multiscale_triggered'] is (k >= 7)
            and phase['first_total'] == len(first)
            and phase['first_counts'] == [topk.optional_count(mask) for mask in first]
            and phase['first_kinds'] == ['prefix'] * len(first)
            and any(np.array_equal(mask, target) for mask in first),
            f'wrong quota ranking or first round: {where}')
    _verify_path(row, topk, first, where)


def verify(rows, case, method, weight, formal=True, head_sha256=None):
    """Verify the P0 physical commits and Phase 3D scientific evidence."""
    history, history_method = _historical_rows(rows, method)
    with (patch.object(phase3a, 'inputs', inputs), patch.object(previous, 'inputs', inputs),
          patch.object(previous, 'QUOTA', QUOTA)):
        phase3a.verify(history, case, history_method, weight, formal=formal)
        previous._verify_heads(history, history_method, head_sha256, formal)
        queue = np.zeros(SHAPE)
        for row in rows:
            where = (method, row['frame'])
            search = row['search_record']
            if method in inputs.C:
                verify_teacher(row, method)
            else:
                require('teacher' not in search, f'unexpected teacher evidence: {where}')
            if method in QUOTA:
                _verify_quota(row, method, case.cfg.tau, queue)
            else:
                require('quota' not in row, f'unexpected quota evidence: {where}')
            previous._verify_clocks(row, method)
            for key, used in (('pressure_ms', method in PRESSURE), ('order_ms', method in inputs.C)):
                require(key in row and (row[key] is None or (used and nonnegative(row[key])))
                        and key not in search and key not in row.get('quota', {}), f'invalid {key}: {where}')
            queue = row['after']['Q_bs_bits']


def verify_snapshots(snapshots, rows, method, weight, head_sha256=None):
    """Check the original Phase 3C snapshot boundaries under Phase 3D identities."""
    history, history_method = _historical_rows(rows, method)
    with patch.object(previous, 'inputs', inputs):
        previous.verify_snapshots(snapshots, history, history_method, weight, head_sha256=head_sha256)
