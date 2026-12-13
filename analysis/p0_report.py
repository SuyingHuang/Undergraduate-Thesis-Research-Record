"""Offline audit of sealed P0 and M3 allocations. No policy inference."""
from collections import defaultdict
from itertools import combinations
import json
import csv
import io
import math
from pathlib import Path

import numpy as np

from analysis import p0_experiment as exp
from analysis.p0_experiment import OUT, OLD, m3, sc, policy, require

SEEDS = sc.SEEDS
PRIMARY = {'delay_s': 'delay_penalty_s', 'backlog_mbit': 'mean_backlog_mbit',
           'bs_energy_j': 'bs_energy_j_per_bs_frame'}
ARCHIVE_TASK = ('task_delay_p95_lower_s', 'task_delay_p95_upper_s', 'task_delay_tasks',
                'task_delay_exact_tasks', 'task_delay_finite_upper_tasks', 'task_delay_open_upper_tasks')
RATES = ('same_frame_completion_rate', 'overall_completion_rate')
P95 = 'delay_completed_p95_s'
METRICS = (*PRIMARY, *RATES, P95, 'delay_censored_p95_s')
TAU, PHI, KAPPA, TOL = 5., 100., 1e-26, 1e-6
F_OLD = min(2e9, (80 / (KAPPA * TAU)) ** (1/3))
CAP = F_OLD * TAU / PHI
T4 = 2.7764451051977934
WINDOWS = {'S1': {'full512': (0, 512), 'second_half': (256, 512)}, 'S2': {'full512': (0, 512), 'second_half': (256, 512)},
           'S3': {'continuous_all': (0, 128), 'pass_window': (34, 108)}}


def effects(a, b, c, d):
    return ((c-a + d-b)/2, (b-a + d-c)/2, (d-c)-(b-a))


def interval(values):
    x = np.asarray(values, dtype=float)
    require(x.shape == (5,) and np.isfinite(x).all(), 'five finite paired observations required')
    mean, std = x.mean(), x.std(ddof=1)
    width = T4 * std / math.sqrt(5)
    return dict(n=5, mean=mean, std=std, ci95_low=mean-width, ci95_high=mean+width,
                **{f'seed_{s}': v for s, v in zip(SEEDS, x, strict=True)})


def count_bs(record):
    n = record['events'][0]['new']
    path = record['candidate_path']
    require(1 <= n <= len(path), 'inconsistent charged batch size')
    b = np.asarray([v['b'] for v in path[:n]])
    changed = (b[1:] != b[0]).any(axis=2)
    require(b.shape[1] == 3 and (changed.sum(axis=1) == 1).all(), 'not a single-BS change')
    return changed.sum(axis=0)


def business(exact, valid=None):
    """Finite completions and a lower-bound distribution with right censoring."""
    if valid is None:
        valid = np.ones_like(exact, dtype=bool)
    done = np.isfinite(exact)
    elapsed = np.arange(len(exact), 0, -1)[:, None, None] * TAU
    capped = np.where(done, exact, elapsed)
    require((capped >= 0).all() and (capped <= elapsed + 1e-9).all(), 'delay out of range')
    same = done & (exact <= TAU + 1e-9)
    result = dict(total_tasks=valid.sum(), completed_tasks=done[valid].sum(), censored_tasks=(~done[valid]).sum(),
                  same_frame_completed_tasks=same[valid].sum(), same_frame_completion_rate=same[valid].mean(),
                  overall_completion_rate=done[valid].mean())
    for k in (1, 2, 3):
        late = capped > k * TAU + 1e-9
        result[f'timeout_rate_{k}frame'] = late[valid].mean()
        # A task still unfinished exactly at its deadline also missed the deadline.
        eligible = len(exact) - k + 1
        if eligible > 0:
            result[f'timeout_eligible_rate_{k}frame'] = (late | ~done)[:eligible][valid[:eligible]].mean()
            result[f'timeout_eligible_n_{k}frame'] = valid[:eligible].sum()
    for tag, values in [('completed', exact[done & valid]), ('censored', capped[valid])]:
        require(values.size > 0, 'empty task distribution')
        result[f'delay_{tag}_mean_s'] = values.mean()
        result[f'delay_{tag}_max_s'] = values.max()
        for q, value in zip((50, 90, 95, 99), np.percentile(values, [50, 90, 95, 99])):
            result[f'delay_{tag}_p{q}_s'] = value
    return result


def old_sat(q, shared):
    service = min(float(q.sum()), CAP)
    freq = F_OLD if shared else PHI * service / TAU
    return service, KAPPA * PHI * freq**2 * service, PHI * service / freq if shared else 0.


def radio(work, channels, target):
    rate = np.asarray(channels[f'R_{target}_bps'])
    return np.divide(work, rate, out=np.zeros_like(work), where=rate > 0)


def reconstruct(rows, *, fixed, rf):
    """Replay both resource ledgers from bits, rates and committed frequencies only.

    For historical decisions keep the original ledger arithmetic. Apply 1e-6 bit
    tolerance to their completion labels as well, retaining the strict indicator.
    """
    shared = fixed and rf
    shape = (3, 10)
    exact = np.full((len(rows), *shape), np.nan)
    raw_residual = np.zeros_like(exact)
    pending = defaultdict(list)
    bs = np.zeros(shape)
    sat = []
    audit = []
    cleanup = TOL if fixed else 1e-9
    for t, row in enumerate(rows):
        work = np.asarray(row['workload_bits'], float)
        require((work >= 0).all(), 'negative task')
        a, ch = row['action'], row['channels']
        local, b = np.asarray(a['l'], bool), np.asarray(a['b'], bool)
        ground, leo = ~local & b, ~local & ~b
        fb, fs = np.asarray(a['f_bs']), np.asarray(a['f_sat'])
        arrival = work * leo
        bs_total = bs.sum(axis=1, keepdims=True)
        wait_bs = np.where(bs_total > 1e-9, PHI * bs_total / 4e9, 0.)
        bs_tx = radio(work, ch, 'bs') + ch.get('T_bs_prop_s', 0.)
        upload = radio(work, ch, 'sat')
        prop = np.asarray(ch['T_prop_s'])
        old_bits = old_energy = wait_sat = 0.
        next_sat = []
        for birth, q in sat:
            served, energy, busy = old_sat(q, shared)
            old_bits += served
            old_energy += energy
            wait_sat += busy
            rest = np.maximum(0., q - q * (served / q.sum()))
            if fixed:
                rest[rest <= TOL] = 0.
            if not shared:
                drain = (q > 0) & (rest <= TOL) & np.isnan(exact[birth])
                exact[birth][drain] = (t + 1 - birth) * TAU
            if rest.sum() > cleanup:
                next_sat.append((birth, rest))
        sat_tx = upload + prop
        sat_time = np.maximum(0., TAU - np.maximum(sat_tx, wait_sat) if shared else TAU - upload - prop)
        bs_start = np.maximum(bs_tx, wait_bs)
        sat_start = np.maximum(sat_tx, wait_sat)
        start = np.where(ground, bs_start, np.where(leo, sat_start, 0.))
        freq = np.where(ground, fb, np.where(leo, fs, 1e8))
        available = np.where(leo, sat_time, np.maximum(0., TAU - start))
        raw = np.minimum(work, freq * available / PHI)
        left = work - raw
        raw_residual[t] = left
        complete = left <= TOL
        delay = start + np.divide(PHI * raw, freq, out=np.zeros_like(work), where=freq > 0)
        exact[t][complete] = delay[complete]
        if fixed:
            require(np.allclose(left, row['task_raw_residual_bits'], rtol=0, atol=1e-7)
                    and np.array_equal(complete, row['task_immediate_complete'])
                    and ((left > 0) & complete).sum() == row['task_zeroed_events']['new_task_count'],
                    f'raw completion mismatch {t}')
            left[complete] = 0.
        elif 'task_delay_upper_s' in row:
            require(np.array_equal(raw_residual[t] == 0, np.isfinite(np.array(row['task_delay_upper_s'], float))),
                    f'M3 strict indicator mismatch {t}')
        old_f = 4e9 * np.divide(bs, bs_total, out=np.zeros_like(bs), where=bs_total > 0)
        rem_bs = np.maximum(0., bs - old_f * TAU / PHI)
        if fixed:
            rem_bs[rem_bs <= TOL] = 0.
        rem_sat = next_sat[0][1] if shared and next_sat else np.zeros(shape)
        for key in list(pending):
            is_bs, i, j = key
            if (rem_bs if is_bs else rem_sat)[i, j] <= TOL:
                occupied = min(TAU, PHI * bs_total[i, 0] / 4e9) if is_bs else wait_sat
                for origin in pending.pop(key):
                    exact[origin, i, j] = (t - origin) * TAU + occupied
        for i, j in zip(*np.nonzero(~complete & (ground | (shared & leo)))):
            pending[bool(ground[i, j]), i, j].append(t)
        bs = rem_bs + left * ground
        if bs.sum() <= cleanup:
            bs[:] = 0.
        new_sat = left * leo
        if shared:
            new_sat = new_sat + rem_sat
            next_sat = []
        if new_sat.sum() > cleanup:
            next_sat.append((t, new_sat))
        sat = next_sat
        after = row['after']
        require(np.allclose(bs, after['Q_bs_bits'], atol=1e-5, rtol=1e-12)
                and np.allclose(sum(q for _, q in sat), after['Q_sat_bits'], atol=1e-5, rtol=1e-12),
                f'queue reconstruction mismatch {t}')
        if rf:
            prev = np.sum(rows[t-1]['after']['Q_sat_bits']) if t else 0.
            balance = prev + arrival.sum() - np.sum(after['Q_sat_bits'])
            new_bits = (work - left) * leo if fixed else raw * leo
            new_energy = (KAPPA * PHI * fs**2 * new_bits).sum()
            total_energy = old_energy + new_energy
            service = old_bits + new_bits.sum()
            require(abs(service - balance) <= 1e-5
                    and abs(total_energy - sum(row['sat_node_energy_j'])) <= 1e-8,
                    f'independent RF reconciliation failed {t}')
            if fixed:
                require(abs(service / 1e6 - row['sat_single_processed_mbit']) < 1e-10
                        and abs(wait_sat - row['sat_occupied']) < 1e-10
                        and fs.sum() <= 2e9 and row['satellite_id'] == 'ISS_25544', f'RF ledger {t}')
            audit.append(dict(frame=t, in_pass=34 <= t < 108, old_mbit=old_bits/1e6,
                              new_mbit=new_bits.sum()/1e6, total_mbit=service/1e6,
                              queue_balance_mbit=balance/1e6, old_energy_j=old_energy,
                              new_energy_j=new_energy, total_energy_j=total_energy,
                              occupied_s=wait_sat, over_100=int(service > 1e8),
                              over_80=int(total_energy > 80 + 1e-9),
                              physical_violations=sum(row['physical_violations'].values())))
    if fixed:
        observed = np.array([r['task_delay_exact_s'] for r in rows], dtype=float)
        for r in rows:
            for e in r['task_delay_resolutions']:
                observed[e['task_source_frame'], e['station'], e['user']] = e['exact_s']
        require(np.allclose(exact, observed, equal_nan=True, atol=1e-9, rtol=0),
                'exact completion mismatch')
    return exact, raw_residual, audit


def measures(rows, exact, raw_residual, start, stop, fixed):
    # Slice by birth. A pass-window statistic cannot use post-pass service.
    subset = rows[start:stop]
    x = exact[start:stop].copy()
    elapsed = (stop - np.arange(start, stop))[:, None, None] * TAU
    x[x > elapsed + 1e-9] = np.nan
    valid = np.array([r["workload_bits"] for r in subset]) > 0
    result = business(x, valid)
    result.update(delay_s=np.mean([r['cost_mean_seconds'] for r in subset]),
                  backlog_mbit=np.mean([r['backlog_total_mbit'] for r in subset]),
                  bs_energy_j=np.mean([r['bs_node_energy_j'] for r in subset]),
                  raw_strict_same_rate=(raw_residual[start:stop][valid] == 0).mean())
    raw = raw_residual[start:stop][valid]
    require((raw <= TOL).mean() == result['same_frame_completion_rate'], 'birth time mismatch')
    for label, cutoff in [('1e_9', 1e-9), ('1e_6', TOL), ('1e_5', 1e-5), ('1bit', 1.)]:
        result['raw_rate_' + label] = (raw <= cutoff).mean()
        result['ledger_rate_' + label] = (raw <= (max(TOL, cutoff) if fixed else cutoff)).mean()
    if fixed:
        helper = policy.resolve_task_delay_metrics(rows[:stop], start_frame=start)
        all_slots = result if valid.all() else business(x)
        for k, value in helper.items():
            if k in all_slots:
                require(abs(all_slots[k] - value) < 1e-8, f'metric mismatch {k} {all_slots[k]} {value}')
        for key in ('new_task_count', 'old_bs_count', 'old_sat_count'):
            result['zeroed_' + key] = helper['zeroed_' + key]
        maxima = []
        for name in ('new', 'old_bs', 'old_sat'):
            key = name + '_max_raw_residual_bits'
            maxima.append(max(r['task_zeroed_events'][key] for r in subset))
            result[key] = maxima[-1]
        result['zeroed_max_raw_residual_bits'] = max(maxima)
        require(result['zeroed_new_task_count'] == np.count_nonzero((raw > 0) & (raw <= TOL)),
                'cleanup does not reconcile with strict indicator')
        require(max(maxima) <= TOL, 'above tolerance cleanup')
        result['ledger_same_rate'] = np.array([r['task_immediate_complete'] for r in subset])[valid].mean()
        require(result['ledger_same_rate'] == result['same_frame_completion_rate'], 'observer disagreement')
    return result


def official(old):
    values = {}
    for s, file in zip(('S1', 'S2', 'S3'), ('s1_asymmetric_summary.csv', 's2_tidal_summary.csv',
                                            's3_rf_fastsd_summary.csv')):
        path = sc.step2.check_receipt(OLD, old['artifacts'][file])
        with path.open() as f:
            for r in csv.DictReader(f):
                if r.get('kind', 'method_summary') != 'method_summary' or r['window'] not in WINDOWS[s]:
                    continue
                if r['metric'] in ARCHIVE_TASK:
                    for seed in SEEDS:
                        values[s, seed, r['method'], r['window'], r['metric']] = float(r[f'seed_{seed}'])
                for short, metric in PRIMARY.items():
                    if r['metric'] == metric:
                        for seed in SEEDS:
                            values[s, seed, r['method'], r['window'], short] = float(r[f'seed_{seed}'])
    return values


def analyze(job, rows, fixed, published):
    s, seed, method = job
    require(len(rows) == sc.HORIZONS[s], 'partial rows')
    exact, raw_residual, ledger = reconstruct(rows, fixed=fixed, rf=s == 'S3')
    record = {}
    for window, (start, stop) in WINDOWS[s].items():
        data = measures(rows, exact, raw_residual, start, stop, fixed)
        if not fixed:
            for key in PRIMARY:
                expected = published[s, seed, method, window, key]
                require(abs(data[key] - expected) < 1e-9, f'M3 mismatch {job} {window} {key}')
                data[key] = expected
            for key in ARCHIVE_TASK:
                data[key] = published[s, seed, method, window, key]
            require(abs(data['task_delay_exact_tasks'] -
                        data['raw_strict_same_rate'] * data['total_tasks']) < 1e-8,
                    f'archived strict count {job} {window}')
        else:
            from analysis.v2_milestone3_report import _task_delay_bounds
            bounds = _task_delay_bounds(rows[:stop], np.asarray(
                [r['workload_bits'] for r in rows[:stop]]), start)
            data.update({k: bounds[k] for k in ARCHIVE_TASK})
            require(data['task_delay_exact_tasks'] == data['same_frame_completed_tasks'],
                    f'committed mask differs {job} {window}')
        require(data['task_delay_tasks'] == data['total_tasks'], f'population {job} {window}')
        record[window] = data
    return record, ledger


def table(name, records):
    with io.StringIO() as stream:
        columns = dict.fromkeys(k for r in records for k in r)
        writer = csv.DictWriter(stream, fieldnames=list(columns), lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)
        m3.write_atomic(OUT, OUT / (name + '.csv'), stream.getvalue().encode())


def candidates(records):
    path = records[0]['search_record']['candidate_path']
    members = {np.array(c['b'], dtype=np.uint8).tobytes() for c in path}
    require(len(members) == len(path), 'duplicate first-frame candidate')
    counts = np.array([count_bs(row['search_record']) for row in records])
    return members, counts


def archived_inputs():
    old = exp.manifest()
    published = official(old)
    for job in exp.jobs():
        if job[2] in exp.CROSS:
            continue
        rows = exp.historical(old, job)
        require(m3.checksum([r['exogenous_hash'] for r in rows]) ==
                exp.previous(old, job)[1]['checks']['inputs_sha256'], f'old inputs {job}')
        result, ledger = analyze(job, rows, False, published)
        yield job, rows, result, ledger


def collect():
    science = m3.read_sealed(OUT / 'science.json')
    inputs = m3.read_sealed(sc.step2.check_receipt(OUT, science['inputs']))
    old = exp.manifest()
    published = official(old)
    require(m3.checksum(inputs) == science['identity'] and inputs['m3'] == exp.OLD_SHA
            and inputs['jobs'] == [list(j) for j in exp.jobs()]
            and len(science['chunks']) == 90, 'run identity or job matrix')
    live = m3.source_snapshot()
    require(all(live[k] == v for k, v in inputs['sources'].items()), 'experiment source changed')
    samples, rf, evidence, first, counts = {}, [], [], {}, []
    for job in exp.jobs():
        s, seed, method = job
        key = '/'.join(map(str, job))
        ref = science['chunks'][key]
        path = sc.step2.check_receipt(OUT, ref, exp.chunk(job))
        doc = m3.read_sealed(path)
        require(doc['job'] == list(job) and doc['identity'] == science['identity'], key)
        m3.verify_gate(OUT, OUT, doc['gate'])
        rows = doc['records']
        hashes = inputs['references'][f'{s}/{seed}']
        exp.verify(rows, job, hashes, doc['weight'])
        if method.startswith(exp.H):
            binding = old['identity']['weights'][f'HierAttn/seed{seed}']
            require(doc['weight'] == binding, f'M2 binding {job}')
            sc.step2.check_receipt(exp.M2, binding['file'])
            m3.validate_tensors(rows, binding, job, frozen=method == exp.H)
            if method == exp.FAST:
                require(all(not r['online_updates'] or 34 <= r['frame'] < 108 for r in rows),
                        'fastSD updated outside pass')
        prev = exp.historical(old, job)
        initial = rows[0].get('initial_parameter_sha256')
        require(initial == prev[0].get('initial_parameter_sha256')
                and hashes == [r['exogenous_hash'] for r in prev], f'unmatched baseline {job}')
        cfg = doc['config']
        require(cfg['completion_accounting_mode'] == 'unified' and cfg['completion_tolerance_bits'] == TOL
                and cfg['sat_resource_model'] == ('single_sat_shared' if s == 'S3' else 'multi_sat_ledger'),
                key)
        if s != 'S3' and method in exp.CELLS:
            cell = exp.CELLS[method]
            order = 'sequential' if cell.endswith('_seq') else 'interleaved'
            mode = 'true_dpp' if 'trueDPP' in cell else 'linear'
            require(cfg['coordinate_proposal_order'] == order and cfg['upper_objective_mode'] == mode
                    and all(r['upper_objective_mode'] == mode and r['search_record']['budget'] == 16
                            and r['search_record']['coordinate_proposal_order'] == order
                            and not r['fallback_selected'] for r in rows), key)
            first[job], batches = candidates(rows)
            for t, batch in enumerate(batches):
                counts.append(dict(scenario=s, seed=seed, cell=cell, frame=t, incumbent=1,
                                   BS0=batch[0], BS1=batch[1], BS2=batch[2],
                                   total_frame_charged=rows[t]['candidate_count']))
        if s == 'S3' and method in policy.NATIVE:
            require(cfg['include_baseline_candidates'] and not cfg['online_training_enabled']
                    and cfg['eval_budget'] is None, 'native RF protocol mismatch')
        info = dict(scenario=s, seed=seed, method=method)
        violations = sum(sum(r['physical_violations'].values()) for r in rows)
        evidence.append(dict(**info, **cfg, frames=len(rows), input_sha256=doc['reference'],
                             initial_sha256=initial, final_sha256=rows[-1].get('final_parameter_sha256'),
                             checkpoint_sha256=doc['weight']['file']['sha256'] if doc['weight'] else None,
                             device=rows[0]['compute_device'], updates=sum(r['online_updates'] for r in rows),
                             fallback_frames=sum(r['fallback_selected'] for r in rows),
                             max_candidates=max(r['candidate_count'] for r in rows),
                             physical_violations=violations, chunk_sha256=ref['sha256']))
        for arm, data in [('fixed', rows), ('m3', prev)]:
            if arm == 'm3' and method in exp.CROSS:
                continue
            measurements, ledger = analyze(job, data, arm == 'fixed', published)
            for window, values in measurements.items():
                samples[s, window, method, arm, seed] = values
            rf.extend(dict(**info, arm=arm, **r) for r in ledger)
        print('verified', key, flush=True)
    require(sum(e['physical_violations'] for e in evidence) == 0, 'hard violations')
    require(len(evidence) == 90 and sum(r['frames'] for r in evidence) == 34560, 'incomplete')
    table('trajectory_checks', evidence)
    table('per_seed', [dict(scenario=s, window=w, method=m, arm=a, seed=seed, **v)
                       for (s, w, m, a, seed), v in samples.items()])
    return samples, rf, first, counts


def vector(samples, s, w, m, a, k):
    return np.array([samples[s, w, m, a, seed][k] for seed in SEEDS], float)


def comparisons(samples):
    pairs = []
    for scenarios, methods, name in [(('S3',), exp.RF, 'p0_1_rf_single_sat_summary'),
                                     (('S1', 'S2'), exp.CORE, 'p0_2_task_metrics_summary')]:
        summary = []
        for s in scenarios:
            for w in WINDOWS[s]:
                for metric in samples[s, w, methods[0], 'fixed', 42]:
                    meta = dict(scenario=s, window=w, metric=metric)
                    for m in methods:
                        after = vector(samples, s, w, m, 'fixed', metric)
                        summary.append(dict(**meta, method=m, arm='fixed', **interval(after)))
                        if metric in samples[s, w, m, 'm3', 42]:
                            before = vector(samples, s, w, m, 'm3', metric)
                            summary.extend([dict(**meta, method=m, arm='m3', **interval(before)),
                                            dict(**meta, method=m, arm='fixed_minus_m3',
                                                 **interval(after-before))])
                    if metric in (*METRICS, 'raw_strict_same_rate', *ARCHIVE_TASK[:2]):
                        for arm in ('m3', 'fixed'):
                            x = {m: vector(samples, s, w, m, arm, metric) for m in methods}
                            sign = -1 if metric in (*RATES, 'raw_strict_same_rate') else 1
                            for item in summary:
                                if all(item[k] == v for k, v in meta.items()) and item['arm'] == arm:
                                    item['rank'] = 1 + sum(sign*y.mean() < sign*item['mean'] for y in x.values())
                            for a, b in combinations(methods, 2):
                                pairs.append(dict(**meta, arm=arm, method_a=a, method_b=b,
                                                  **interval(x[a]-x[b])))
        table(name, summary)
    table('method_pairs_a_minus_b', pairs)


def physical(ledger):
    table('p0_1_rf_frames', ledger)
    table('p0_1_seed42_frame50', [r for r in ledger if r['seed'] == 42 and r['frame'] == 50])
    data = []
    for arm in ('m3', 'fixed'):
        for m in exp.RF:
            for w, (start, stop) in WINDOWS['S3'].items():
                group = [r for r in ledger if r['arm'] == arm and r['method'] == m and start <= r['frame'] < stop]
                require(len(group) == 5 * (stop-start), 'RF frame count')
                data.append(dict(arm=arm, method=m, window=w, frames=len(group),
                                 max_mbit=max(r['total_mbit'] for r in group),
                                 max_energy_j=max(r['total_energy_j'] for r in group),
                                 over_100=sum(r['over_100'] for r in group),
                                 over_80=sum(r['over_80'] for r in group),
                                 model_violations=sum(r['physical_violations'] for r in group),
                                 max_balance_error_bits=max(abs(r['queue_balance_mbit']-r['total_mbit'])*1e6
                                                            for r in group)))
    table('p0_1_rf_physical', data)
    return data


def factorial(samples, first, counts):
    cells, contrasts, overlaps, totals = [], [], [], []
    table('p0_3_first_round_frames', counts)
    for s in ('S1', 'S2'):
        for metric in METRICS:
            vs = [vector(samples, s, 'full512', m, 'fixed', metric) for m in exp.CELLS]
            for label, x in zip(exp.CELLS.values(), vs):
                paired = interval(x - vs[0])
                cells.append(dict(scenario=s, cell=label, metric=metric, **interval(x),
                                  **{'vs_linear_seq_' + k: paired[k] for k in
                                     ('mean', 'std', 'ci95_low', 'ci95_high')}))
            a, b, c, d = vs
            main = effects(*vs)
            require(np.allclose(main[0]+main[1], d-a), 'diagonal decomposition')
            for label, values in zip(('score', 'order', 'interaction', 'diagonal', 'score_seq',
                                      'score_interleaved', 'order_linear', 'order_trueDPP', 'cross_c_minus_b'),
                                     (*main, d-a, c-a, d-b, b-a, d-c, c-b), strict=True):
                contrasts.append(dict(scenario=s, contrast=label, metric=metric, **interval(values)))
        for seed in SEEDS:
            for a, b in combinations(exp.CELLS, 2):
                left, right = first[s, seed, a], first[s, seed, b]
                overlaps.append(dict(scenario=s, seed=seed, cell_a=exp.CELLS[a], cell_b=exp.CELLS[b],
                                     n_a=len(left), n_b=len(right), intersection=len(left & right),
                                     union=len(left | right)))
        for cell in exp.CELLS.values():
            for seed in (*SEEDS, 'all'):
                group = [r for r in counts if r['scenario'] == s and r['cell'] == cell
                         and (seed == 'all' or seed == r['seed'])]
                require(len(group) == (2560 if seed == 'all' else 512), 'search coverage')
                by_bs = {b: sum(r[b] for r in group) for b in ('BS0', 'BS1', 'BS2')}
                total = sum(by_bs.values())
                totals.append(dict(scenario=s, cell=cell, seed=seed, frames=len(group), incumbent=len(group),
                                   **by_bs, **{k+'_share': v/total for k,v in by_bs.items()},
                                   total_changes=total))
    table('p0_3_factorial_2x2_summary', cells)
    table('p0_3_paired_effects', contrasts)
    table('p0_3_first_frame_overlap', overlaps)
    table('p0_3_first_round_counts', totals)
    return cells, contrasts, overlaps, totals


def completion_tables(samples):
    totals, sensitivity = [], []
    for s in ('S1', 'S2'):
        for m in exp.CORE:
            def series(metric, arm='fixed'):
                return vector(samples, s, 'full512', m, arm, metric)
            total = dict(scenario=s, method=m)
            for name in ('total_tasks', 'completed_tasks', 'censored_tasks', 'same_frame_completed_tasks',
                         'zeroed_new_task_count', 'zeroed_old_bs_count', 'zeroed_old_sat_count'):
                total[name] = int(series(name).sum())
            for group in ('new', 'old_bs', 'old_sat'):
                key = f'{group}_max_raw_residual_bits'
                total[key] = series(key).max()
            total['zeroed_max_raw_residual_bits'] = series('zeroed_max_raw_residual_bits').max()
            for cohort in ('completed', 'censored'):
                key = f'delay_{cohort}_max_s'
                total[key] = series(key).max()
            totals.append(total)
            for arm in ('m3', 'fixed'):
                for metric in ('raw_strict_same_rate', 'raw_rate_1e_9', 'raw_rate_1e_6',
                               'raw_rate_1e_5', 'raw_rate_1bit', 'ledger_rate_1e_9',
                               'ledger_rate_1e_6', 'ledger_rate_1e_5', 'ledger_rate_1bit'):
                    values = series(metric, arm)
                    rank = 1 + sum(vector(samples, s, 'full512', other, arm, metric).mean() > values.mean()
                                   for other in exp.CORE)
                    sensitivity.append(dict(scenario=s, method=m, arm=arm, metric=metric,
                                            rank=rank, **interval(values)))
    table('p0_2_event_totals', totals)
    table('p0_2_completion_sensitivity', sensitivity)
    return totals


SHORT = {exp.G1: 'G1', exp.DPP: 'DPP', 'MTD': 'MTD', exp.C: 'C',
         exp.H: 'H', exp.FAST: 'fastSD', exp.ONLINE: 'onlineSD'}


def ci(x, digits=3):
    stats = interval(x)
    return (f"{stats['mean']:+.{digits}f} "
            f"[{stats['ci95_low']:+.{digits}f}, {stats['ci95_high']:+.{digits}f}]")


def markdown(samples, ledger, physical_data, totals, contrasts, overlaps, searches):
    lines = []
    add = lines.append

    def vec(s, m, k, arm='fixed', w=None):
        return vector(samples, s, w or next(iter(WINDOWS[s])), m, arm, k)

    def order(s, k, arm='fixed', w=None):
        methods = exp.RF if s == 'S3' else exp.CORE
        sign = -1 if k in RATES or k == 'raw_strict_same_rate' or '_rate_' in k else 1
        return ' → '.join(SHORT[m] for m in sorted(methods, key=lambda m: sign*vec(s,m,k,arm,w).mean()))

    def pair(s, a, b, k, w=None):
        return ci(vec(s, a, k, w=w) - vec(s, b, k, w=w))

    def changed(s, m, k, digits):
        return ' → '.join(f'{vec(s,m,k,arm).mean():.{digits}f}' for arm in ('m3', 'fixed'))

    def factor(s, label, key):
        row = next(r for r in contrasts if (r['scenario'], r['contrast'], r['metric']) == (s, label, key))
        return np.array([row[f'seed_{seed}'] for seed in SEEDS])

    add('# P0 补实验审计报告')
    add('**结论**　单星超量归零，S3 的 LDA_trueDPP 仍居首位，中间名次变化。'
        '统一判据消除了同一轨迹在归零后因微小残量产生的完成率名次翻转。'
        '原生 LDA 的罚值和积压改善主要来自评分变化，搜索顺序影响评分收益的大小。')
    add('五个配对种子为 42、123、456、789、1000。90 条闭环轨迹共 34,560 帧。'
        '三个场景逐帧匹配 M3 外生输入，HierAttn 使用对应种子的 M2 权重。'
        '宿主机 RTX 4090 通过门禁，神经策略运行在 cuda:0。')
    add('G1 和 DPP 分别指 LDA_G1 和 LDA_trueDPP，C 指 C_trueDPP_b16。'
        'H、fastSD、onlineSD 分别指 HierAttn_hybrid_b16 及其两种在线版本。'
        '时延罚值 delay_s 是 M3 的平均任务 PAoI 罚值。积压是全网帧末总量，BS 能耗按每站每帧计算。'
        '任务时延计至计算完成，不含反馈。')
    add('## P0-1　单星资源约束与 S3 排名')
    add('S3 每种子连续 128 帧，过境区间 [34,108)。保留 Step 2 原生 LDA 搜索及基线候选，'
        '前五种方法冻结，仅 fastSD 在线更新。此次同时启用单星共享与统一完成判据，前后差值包含两项改动。')
    group = {(r['arm'], r['method']): r for r in physical_data if r['window'] == 'pass_window'}
    add('按 ISS_25544 汇总旧任务与新任务。用上帧队列加卫星到达量再减本帧队列，'
        '与根据频率、传输时间和旧任务占用重建的服务量交叉核对。能耗由旧任务有效频率和新任务逐用户频率分别复算。'
        f"修复后每种方法均覆盖 370 个过境帧，合计超 100 Mbit、超 80 J、硬违约分别为 "
        + '、'.join(str(sum(group['fixed',m][k] for m in exp.RF)) for k in
                    ('over_100','over_80','model_violations')) + '。')
    tab = ['| 方法 | 超量帧 / 370，前 → 后 | 修复后峰值 Mbit / J | 罚值 s，前 → 后 | 积压 Mbit，前 → 后 | BS 能耗 J，前 → 后 |',
           '|---|---:|---:|---:|---:|---:|']
    for m in exp.RF:
        old, cur = group['m3',m], group['fixed',m]
        tab.append(f"| {SHORT[m]} | {old['over_100']} → {cur['over_100']} | {cur['max_mbit']:.3f} / "
                   f"{cur['max_energy_j']:.3f} | " + ' | '.join(changed('S3', m, k, 3) for k in PRIMARY) + ' |')
    add('超量帧数和单星峰值按过境窗口统计，三项主指标取全程均值。')
    add('\n'.join(tab))
    check = {(r['arm'],r['method']):r for r in ledger if r['seed']==42 and r['frame']==50}
    add('seed 42 第 50 帧（从 0 计），' + '，'.join(
        f"{SHORT[m]} 的处理量和能耗由 {check['m3',m]['total_mbit']:.2f} Mbit / "
        f"{check['m3',m]['total_energy_j']:.2f} J 变为 {check['fixed',m]['total_mbit']:.2f} Mbit / "
        f"{check['fixed',m]['total_energy_j']:.2f} J" for m in (exp.H, exp.FAST)) + '。')
    add(f"按全程罚值从低到高，原排名为 {order('S3','delay_s','m3')}，现为 {order('S3','delay_s')}。"
        f"过境排名为 {order('S3','delay_s',w='pass_window')}。"
        f"修复后 fastSD 减 H 的配对罚值差为 {pair('S3',exp.FAST,exp.H,'delay_s')} s，"
        f"过境为 {pair('S3',exp.FAST,exp.H,'delay_s','pass_window')} s。")
    add('LDA_trueDPP 在全程和过境的三项主指标上均保持第一。fastSD 的平均罚值低于冻结 H，'
        '但两段配对区间都含零，五个种子尚不足以确认在线适应带来稳定收益。')
    add(f"统一口径重计历史任务后，S3 全程当帧完成率从高到低由 {order('S3',RATES[0],'m3')} "
        f"变为 {order('S3',RATES[0])}。DPP 的当帧完成率从 {vec('S3',exp.DPP,RATES[0],'m3').mean():.2%} "
        f"变为 {vec('S3',exp.DPP,RATES[0]).mean():.2%}，已完成任务 P95 为 "
        f"{changed('S3',exp.DPP,P95,3)} 秒。")
    add('## P0-2　完成率、数值归零与主指标')
    add('S1、S2 各 512 帧，保留多星账本。先按历史已选分配重算，再比较统一判据后的新闭环。'
        '下表完成率三列依次为历史严格相等、历史按 10⁻⁶ bit 重计、新闭环统一判据。')
    tab = ['| 场景 | 方法 | 历史严格 | 历史重计 | 新当帧 | 新总完成 | 已完成 P95 秒 | 新任务归零数 |',
           '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in totals:
        s,m = r['scenario'],r['method']
        rates = (vec(s,m,'raw_strict_same_rate','m3'),vec(s,m,RATES[0],'m3'),vec(s,m,RATES[0]),vec(s,m,RATES[1]))
        tab.append(f'| {s} | {SHORT[m]} | ' + ' | '.join(f'{v.mean():.3%}' for v in rates) +
                   f" | {vec(s,m,P95).mean():.3f} | {r['zeroed_new_task_count']:,} |")
    add('\n'.join(tab))
    event_counts = [sum(r[k] for r in totals) for k in
                    ('zeroed_new_task_count', 'zeroed_old_bs_count', 'zeroed_old_sat_count')]
    add('四方法、两场景合计，新任务、旧 BS、旧卫星归零数分别为 '
        + '、'.join(f'{v:,}' for v in event_counts)
        + f"。被归零的最大原始残量为 {max(r['zeroed_max_raw_residual_bits'] for r in totals):.9g} bit。"
        '逐任务核对了按原始残量判定、按归零后账本判定和按跨帧完成事件判定的当帧结果。')
    for s in ('S1','S2'):
        direction = order(s, RATES[0])
        stability = all(order(s,'ledger_rate_' + k) == direction for k in ('1e_9','1e_6','1e_5','1bit'))
        add(f"{s} 当帧完成率从高到低为 {direction}。归零后在 10⁻⁹、10⁻⁶、10⁻⁵、1 bit 下的名次"
            + ('一致。' if stability else '仍有变化，见敏感性表。')
            + f"若误用未归零原始残量严格判等，名次为 {order(s,'raw_strict_same_rate')}。")
    tab = ['| 场景 | 由低到高 | M3 | 本次 |','|---|---|---|---|']
    for s in ('S1', 'S2'):
        for label,k in zip(('罚值','积压','BS 能耗'), PRIMARY):
            tab.append(f"| {s} | {label} | {order(s,k,'m3')} | {order(s,k)} |")
    add('\n'.join(tab))
    add(f"两场景的 C 仍有最低罚值和积压。S1 的 onlineSD 与 G1 罚值次序互换，"
        f"修复后 onlineSD 减 G1 为 {pair('S1',exp.ONLINE,exp.G1,'delay_s')} 秒，区间含零。"
        f"S1 的 C 每站每帧能耗相对 M3 的变化为 "
        f"{ci(vec('S1',exp.C,'bs_energy_j') - vec('S1',exp.C,'bs_energy_j','m3'))} J。")
    add('已完成分布仅统计已知完成时刻。censored 分布将未完成任务按窗口结束时已等待的时长计入，给出下界。'
        '超时率 timeout_rate 按此下界严格超过 5、10、15 秒统计。timeout_eligible_rate 仅纳入已走满相应观察期的出生批次，'
        '到期仍未完成也记超时。S3 过境仅跟踪至第 108 帧开始前。任务统计排除 seed 456 第 95 帧的一个零负载位置。')
    add('## P0-3　原生 LDA 完全交叉')
    add('两场景均沿用原生在线训练、预算 16、无基线候选。复用 G1 和 DPP 对角格。'
        '评分效应为 true_dpp 减 linear，顺序效应为交错减顺序，均对另一因素取平均。'
        '交互为交错时评分差减顺序时评分差。前两个主效应的和等于 DPP 减 G1。')
    add('两场景的评分主效应均降低罚值和积压，顺序主效应在这两项上的区间都包含零。'
        '正交互说明交错搜索减弱了切换到 true_dpp 的收益。四格中 true_dpp 配顺序搜索的平均罚值和积压都最低。'
        '这是五个种子内的比较，不能据此断定顺序搜索在其他负载下也更优。')
    tab = ['| 场景 | 指标 | 评分效应 [95% CI] | 顺序效应 [95% CI] | 交互 [95% CI] |',
           '|---|---|---:|---:|---:|']
    for s in ('S1','S2'):
        for label,k in zip(('罚值 s','积压 Mbit','BS 能耗 J','当帧完成率，百分点','总完成率，百分点','已完成 P95 s'), METRICS):
            tab.append(f'| {s} | {label} | ' + ' | '.join(
                ci(factor(s, x, k) * (100 if k in RATES else 1)) for x in ('score','order','interaction')) + ' |')
    add('\n'.join(tab))
    intersections = {True: set(), False: set()}
    for row in overlaps:
        same_order = row['cell_a'].endswith('_seq') == row['cell_b'].endswith('_seq')
        intersections[same_order].add(f"{row['intersection']}/{row['n_a']}")
    add("两场景全部种子的首帧候选重合数，保持顺序仅换评分时为 "
        + '、'.join(sorted(intersections[True])) + "，改变搜索顺序时为 "
        + '、'.join(sorted(intersections[False])) + "。")
    for s in ('S1','S2'):
        by_order = []
        for suffix in ('_seq', '_interleaved'):
            group = [r for r in searches if r['scenario']==s and r['seed']=='all' and r['cell'].endswith(suffix)]
            counts = np.array([sum(r[f'BS{i}'] for r in group) for i in range(3)])
            by_order.append(' / '.join(f'{v:.1%}' for v in counts / counts.sum()))
        add(f"{s} 全程首轮已评价的单站变更中，BS0 / BS1 / BS2 的份额在顺序搜索为 {by_order[0]}，"
            f"交错搜索为 {by_order[1]}。两种评分合并计数，共同起点单列，缓存命中不计。")
    add('## 数据与复核')
    add('以种子为独立单位，逐种子先计算差值或分位数，再对五个值取均值和样本标准差。'
        '双侧 Student-t 区间自由度为 4，未校正多重比较。名次按均值排列。'
        '历史主指标逐种子核对 M3 CSV。历史精确任务指标由归档动作重建，统一按 10⁻⁶ bit 计完成。'
        'task_delay_p95_lower_s 和 upper_s 保留 M3 的区间口径，delay_completed_p95_s 为已完成任务的精确分位数。'
        'S1/S2 的 full512 是主分析，另列后 256 帧。fixed_minus_m3 为同种子修复后减历史值。'
        '归零次数合计和跨种子最大值见事件表。均值表中的 max 是各种子最大值的均值。')
    add('- [S3 前后及配对差](p0_1_rf_single_sat_summary.csv) · [物理审计](p0_1_rf_physical.csv) · [第 50 帧](p0_1_seed42_frame50.csv)\n'
        '- [S1/S2 主指标、超时及完整分位数](p0_2_task_metrics_summary.csv) · [归零事件](p0_2_event_totals.csv) · [容差敏感性](p0_2_completion_sensitivity.csv)\n'
        '- [四格统计](p0_3_factorial_2x2_summary.csv) · [效应与配对差](p0_3_paired_effects.csv) · [首帧重合](p0_3_first_frame_overlap.csv) · [首轮计数](p0_3_first_round_counts.csv)\n'
        '- [逐种子](per_seed.csv) · [方法间配对](method_pairs_a_minus_b.csv) · [输入、权重及更新](trajectory_checks.csv) · [运行凭据](science.json)')
    m3.write_atomic(OUT, OUT / 'report.md', ('\n\n'.join(lines) + '\n').encode())


def main():
    samples, ledger, first, counts = collect()
    comparisons(samples)
    audits = physical(ledger)
    totals = completion_tables(samples)
    _, contrasts, overlaps, by_bs = factorial(samples, first, counts)
    markdown(samples, ledger, audits, totals, contrasts, overlaps, by_bs)
    receipts = [m3.receipt(OUT, path) for path in sorted(OUT.glob('*.csv'))]
    receipts.extend(m3.receipt(OUT, OUT / file) for file in ('science.json', 'report.md'))
    sources = [m3.receipt(exp.ROOT, path) for path in (Path(__file__).resolve(),
               exp.ROOT / 'analysis/p0_experiment.py', exp.ROOT / 'tests/test_p0_experiment.py',
               exp.ROOT / 'tests/test_p0_report.py')]
    audit = dict(files=receipts, sources=sources, jobs=90, frames=34560, seeds=SEEDS,
                 gpu=m3.GPU_UUID, m3_manifest=exp.OLD_SHA)
    m3.write_atomic(OUT, OUT / 'manifest.json',
                    (json.dumps(audit, sort_keys=True, indent=2) + '\n').encode())


if __name__ == '__main__':
    main()
