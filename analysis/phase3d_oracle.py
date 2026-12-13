"""Score Phase 3D exchange neighborhoods and conditional oracles on mother states.

Run with ``python3 -B -m analysis.phase3d_oracle --workers 16``. The four CSVs
are written to Phase 3D OUT. Their sealed evidence is under OUT/oracle.
Masks in the evidence encode all 30 routing bits in station-major order.
Positive gain means a decrease in True DPP. Candidate-average gain clips
non-improving candidates to zero. Counts and user sets refer to optional
routes unless marked total. Solve counts count nonempty joint solver calls.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import fcntl
from functools import partial
from itertools import islice, product
import json
from math import comb, fsum, isfinite, prod
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numpy as np

from analysis import phase3d_inputs as inputs, phase3d_rank as rank
from analysis import phase3d_replay as replay, phase3d_run as runner, phase3d_states as states_api
from analysis import run_v2_milestone3_realistic as m3, v2_milestone3_policy as legacy
from analysis.phase3a_replay import ACTION_FIELDS, BUDGET, FRAMES, TOL


SHAPE = (3, 10)
BATCH = 128
MAX_EXACT = 4500
FILES = ('cf3_within_station.csv', 'cf3_cross_station.csv',
         'conditional_oracle.csv', 'conditional_oracle_search.csv')
ROW_COUNTS = (20480, 5120, 80, 80)
SOURCES = ('oracle', 'inputs', 'run', 'states', 'rank', 'replay', 'policy', 'verify')


def _json(value):
    return json.dumps(value, separators=(',', ':'), sort_keys=True, allow_nan=False)


def _read(path):
    m3.contained(inputs.OUT, path)
    if not path.exists():
        return None
    m3.require(path.is_file() and path.stat().st_nlink == 1, f'invalid oracle seal file: {path}')
    doc = m3.read_sealed(path)
    encoded = json.dumps(dict(doc, checksum=m3.checksum(doc)), sort_keys=True, allow_nan=False)
    m3.require(path.read_bytes() == encoded.encode() + b'\n', f'noncanonical oracle seal: {path}')
    return doc


def _check_directory(directory, expected):
    m3.contained(inputs.OUT, directory)
    if directory.exists():
        # An interruption during m3.write_atomic may leave an unpublished temporary file.
        temporary = tuple(f'.{path.name}.' for path in expected if path.suffix == '.json')
        m3.require(directory.is_dir() and all(path in expected or path.name.startswith(temporary)
                                              for path in directory.iterdir()),
                   f'unexpected oracle file: {directory}')


def _binding(science):
    out = inputs.OUT
    sources = [inputs.ROOT / 'analysis' / f'phase3d_{name}.py' for name in SOURCES]
    publication = [m3.receipt(out, out / name)
                   for name in ('protocol.json', 'protocol.sha256', 'science.json')]
    m3.require(m3.read_sealed(out / 'science.json') == science, 'oracle science publication differs')
    return dict(schema='phase3d-oracle-v1', science_identity=science['identity'],
                publication=publication, sources=[m3.receipt(inputs.ROOT, p) for p in sources],
                batch_size=BATCH, tie_tolerance=TOL)


def _code(mask):
    bits = np.asarray(mask)
    m3.require(bits.shape == SHAPE and np.isin(bits, (0, 1)).all(), 'invalid oracle mask')
    return (bits.astype(np.uint8) + ord('0')).tobytes().decode('ascii')


def _mask(code):
    return (np.frombuffer(code.encode('ascii'), dtype=np.uint8) - ord('0')).reshape(SHAPE)


def _users(selected):
    return np.argwhere(selected).tolist()


def _scores(path):
    values = {_code(entry['b']): float(entry['active_score']) for entry in path}
    m3.require(len(values) == len(path) and all(map(isfinite, values.values())),
               'duplicate or nonfinite path entry')
    return values


def _cost(batches=(), branches=()):
    return dict(analysis_evaluations=sum(len(batch['masks']) for batch in batches)
                + sum(branch['used'] for branch in branches),
                analysis_solve_count=len(batches) + sum(branch['solve_count'] for branch in branches),
                analysis_minutes=fsum(item['seconds'] for item in (*batches, *branches)) / 60.)


def _batches(items):
    items = iter(items)
    while batch := list(islice(items, BATCH)):
        yield batch


def _solve(state, masks):
    # The public scorer returns only scores. Keep its actual winning allocation
    # from the existing joint solve, without rerunning it or changing its ledger.
    evaluate = legacy._ClimbAgent._evaluate_joint_candidates
    winners = []

    def record(agent, *args, **kwargs):
        action = evaluate(agent, *args, **kwargs)
        winners.append(action)
        return action

    started = perf_counter()
    with patch.object(legacy._ClimbAgent, '_evaluate_joint_candidates', record):
        scores = list(map(float, rank.score(state, masks)))
    m3.require(len(winners) == 1 and len(scores) == len(masks) and all(map(isfinite, scores)),
               'oracle scoring batch or joint solve count differs')
    winner, = winners
    m3.require(winner['G1'] == min(scores), 'oracle score differs from its winning allocation')
    return scores, {key: winner[key].tolist() for key in ACTION_FIELDS}, perf_counter() - started


def _batch(state, masks, binding, offset, saved=None):
    codes = [_code(mask) for mask in masks]
    m3.require(1 <= len(codes) <= BATCH and len(set(codes)) == len(codes),
               f'duplicate or empty oracle batch at {offset}')
    if saved is None:
        scores, action, seconds = _solve(state, masks)
        payload = dict(binding=binding, offset=offset, masks=codes, scores=scores,
                       best_index=min(range(len(scores)), key=scores.__getitem__),
                       best_action=action, seconds=seconds)
        saved = dict(payload=payload, sha256=m3.checksum(payload))
    payload = saved['payload']
    scores, action = payload['scores'], payload['best_action']
    m3.require(saved['sha256'] == m3.checksum(payload)
               and payload['binding'] == binding and payload['offset'] == offset
               and payload['masks'] == codes and len(scores) == len(codes)
               and all(type(score) in (int, float) and isfinite(score) for score in scores)
               and m3.nonnegative(payload['seconds']), f'invalid oracle batch at {offset}')
    best = min(range(len(scores)), key=scores.__getitem__)
    m3.require(payload['best_index'] == best and _code(action['b']) == codes[best]
               and action['l'] == state['action']['l'].tolist()
               and all(np.asarray(action[key]).shape == SHAPE
                       and np.isfinite(action[key]).all() and (np.asarray(action[key]) >= 0).all()
                       for key in ('f_bs', 'f_sat')), f'invalid best allocation in batch at {offset}')
    return saved


def _ledger(batches, count, archived):
    scores = {code: score for batch in batches
              for code, score in zip(batch['masks'], batch['scores'], strict=True)}
    m3.require(len(scores) == sum(len(batch['masks']) for batch in batches) == count,
               'missing or repeated candidate in oracle order')
    m3.require(all(abs(scores[code] - archived[code]) <= TOL for code in scores.keys() & archived.keys()),
               'independent candidate score differs from the archived True DPP path')
    return scores


def _q(mask, optional):
    return np.count_nonzero(optional & (mask == 0), axis=1)


def _exchange(state, start, path_scores, binding, *, across=False, saved=None):
    optional = state['optional']
    q = _q(start, optional)
    ground = state['n'] - q
    station_counts = q * ground
    count = int(q.sum() * ground.sum() - station_counts.sum() if across else station_counts.sum())
    swaps = list((rank.cross if across else rank.within)(start, optional))
    m3.require(len(swaps) == count, 'incomplete legal exchange neighborhood')
    old = [None] * ((count + BATCH - 1) // BATCH) if saved is None else saved
    batches = [_batch(state, [mask for _, _, mask in group], binding, index * BATCH, existing)
               for index, (group, existing) in enumerate(zip(_batches(swaps), old, strict=True))]
    data = [batch['payload'] for batch in batches]
    scores = _ledger(data, count, path_scores)
    start_code = _code(start)
    start_score = path_scores[start_code]
    gains = np.array([start_score - score for score in scores.values()], dtype=float)
    visited = np.array([code in path_scores for code in scores], dtype=bool)
    improved = gains > TOL
    best_code = min(scores, key=scores.__getitem__) if scores else start_code
    best_score = scores.get(best_code, start_score)
    if best_score >= start_score:
        best_code, best_score = start_code, start_score
    stats = dict(count=count, start_score=start_score, best_score=best_score,
                 regret=start_score - best_score, has_swap=bool(count), improved=bool(improved.any()),
                 visited_count=int(visited.sum()), visited_better_count=int((visited & improved).sum()))
    if not across:
        stations = np.array([source[0] for source, _, _ in swaps], dtype=int)
        for station, expected in enumerate(station_counts):
            here = stations == station
            m3.require(here.sum() == expected, f'wrong exchange count at station {station}')
            stats.update({f'count_bs{station}': int(expected),
                          f'improved_count_bs{station}': int((improved & here).sum()),
                          f'best_gain_bs{station}': float(gains[here].max(initial=0.))})
    return stats | _cost(data), gains, dict(batches=batches, best_mask=best_code)


def _cross_row(within, cross, within_stats, cross_stats, seed):
    matched = rank.equal_budget(within, cross, seed)
    m3.require(matched.shape == ((100 if len(within) and len(cross) else 0), 2)
               and np.isfinite(matched).all(), 'invalid equal-budget draw product')
    row = dict(within_count=len(within), cross_count=len(cross),
               within_regret=within_stats['regret'], cross_regret=cross_stats['regret'],
               any_regret=max(within_stats['regret'], cross_stats['regret']),
               matched_within=float(matched[:, 0].mean()) if len(matched) else None,
               matched_cross=float(matched[:, 1].mean()) if len(matched) else None,
               matched_count=min(len(within), len(cross)), matched_samples=matched.tolist())
    for name, gains in (('within', within), ('cross', cross)):
        row[f'{name}_mean_positive_gain'] = float(np.maximum(gains, 0.).mean()) if len(gains) else None
        improvements = gains[gains > TOL]
        row[f'{name}_mean_among_improvements'] = float(improvements.mean()) if len(improvements) else None
    return row | {key: cross_stats[key] for key in ('analysis_evaluations', 'analysis_solve_count',
                                                    'analysis_minutes')}


def _exact_batches(state, start, archived, binding, directory, prior):
    optional = state['optional']
    q = _q(start, optional)
    count = prod(comb(int(n), int(k)) for n, k in zip(state['n'], q, strict=True))
    m3.require(1 <= count == rank.size(start, optional) <= MAX_EXACT, 'wrong conditional oracle size')
    paths = [directory / f'{offset:04d}.json' for offset in range(0, count, BATCH)]
    _check_directory(directory, set(paths))
    if prior is not None:
        m3.require(len(prior) == len(paths), f'incomplete published conditional batch list: {directory}')
        for path, receipt in zip(paths, prior, strict=True):
            m3.check_receipt(inputs.OUT, receipt, path)

    evidence, receipts = [], []
    for path, masks in zip(paths, _batches(rank.combinations_for(start, optional)), strict=True):
        offset = int(path.stem)
        m3.require(len(masks) == min(BATCH, count - offset)
                   and all(np.array_equal(_q(mask, optional), q)
                           and np.array_equal(mask[~optional], start[~optional]) for mask in masks),
                   f'wrong mask count or station quotas in {path}')
        saved = _read(path)
        batch = _batch(state, masks, binding, offset, saved)
        receipt = (m3.seal(inputs.OUT, path, batch) if saved is None
                   else m3.receipt(inputs.OUT, path))
        evidence.append(batch['payload'])
        receipts.append(receipt)
    scores = _ledger(evidence, count, archived)
    m3.require(_code(start) in scores and (prior is None or prior == receipts),
               f'missing rank mask or mismatched conditional receipts: {directory}')
    return scores, evidence, receipts


def _branch(branch, row, state, target, *, mother):
    path, search, action = branch['path'], branch['search'], branch['action']
    first_size = search['evaluated_batches'][0]
    scores = _scores(path)
    first = min(path[:first_size], key=lambda entry: (entry['active_score'], _code(entry['b'])))
    final = _code(action['b'])
    q, k = row['quota']['q'], row['quota']['k']
    m3.require(1 <= first_size <= branch['used'] == len(path) == search['used'] <= BUDGET
               and search['budget'] == BUDGET and path == search['candidate_path']
               and branch['first_masks'] == [entry['b'] for entry in path[:first_size]]
               and target.tolist() in branch['first_masks'] and branch['target_mask'] == target.tolist()
               and branch['k'] == k and branch['q'] == q and branch['mu'] == row['quota']['mu']
               and branch['target_score'] == scores[_code(target)]
               and branch['first_score'] == first['active_score'] == search['initial_G1']
               and branch['score'] == scores.get(final) == min(scores.values())
               and action['l'] == state['action']['l'].tolist()
               and branch['target_selected'] == int(final == _code(target))
               and branch['solve_count'] == sum(event['new'] > 0 for event in search['events'])
               and m3.nonnegative(branch['seconds']), 'invalid conditional neural branch')
    if mother:
        m3.require(action == {key: row['action'][key] for key in ACTION_FIELDS}
                   and search == replay._science(row['search_record'])
                   and branch['score'] == row['active_score'], 'conditional mother branch differs')
    return np.asarray(first['b']), np.asarray(action['b'])


def _search_row(row, state, start, best, scores, branches):
    original, ideal = (branches[name] for name in ('original', 'ideal'))
    original_first, original_final = _branch(original, row, state, start, mother=True)
    ideal_first, ideal_final = _branch(ideal, row, state, best, mother=False)
    m3.require(abs(ideal['target_score'] - scores[_code(best)]) <= TOL,
               'ideal replay target score differs from the conditional oracle')
    optional = state['optional']
    final_station_delta = _q(ideal_final, optional) - _q(original_final, optional)
    return dict(original_score=original['score'], ideal_score=ideal['score'],
                delta_j=original['score'] - ideal['score'],
                original_target_score=original['target_score'], ideal_target_score=ideal['target_score'],
                delta_target=original['target_score'] - ideal['target_score'],
                original_first_score=original['first_score'], ideal_first_score=ideal['first_score'],
                delta_first=original['first_score'] - ideal['first_score'],
                target_hamming=int(np.count_nonzero(start != best)),
                first_hamming=int(np.count_nonzero(original_first != ideal_first)),
                final_hamming=int(np.count_nonzero(original_final != ideal_final)),
                action_changed=original['action'] != ideal['action'],
                q_delta=[b - a for a, b in zip(original['q'], ideal['q'], strict=True)],
                final_station_delta=final_station_delta.tolist(),
                final_optional_k_delta=int(final_station_delta.sum()),
                original=original, ideal=ideal) | _cost(branches=(original, ideal))


def _exact(row, state, start, archived, within_stats, binding, directory, saved):
    scores, batches, receipts = _exact_batches(state, start, archived, binding, directory,
                                             None if saved is None else saved['receipts'])
    best_code = min(scores, key=scores.__getitem__)
    best = _mask(best_code)
    best_batch = min(batches, key=lambda batch: batch['scores'][batch['best_index']])
    optional, final = state['optional'], state['action']['b']
    submitted = float(row['active_score'])
    rank_score, exact_score = archived[_code(start)], scores[best_code]
    swap_best_score = within_stats['best_score']
    m3.require(swap_best_score >= exact_score - TOL, 'best within-station swap beats the conditional oracle')
    q, best_q, final_q = (_q(mask, optional) for mask in (start, best, final))
    rank_users, exact_users, final_users = (_users(optional & (mask == 0)) for mask in (start, best, final))
    stats = dict(count=len(scores), rank_score=rank_score, exact_score=exact_score,
                 regret=max(0., rank_score - exact_score),
                 percentile=100. * sum(rank_score - score > TOL for score in scores.values()) / len(scores),
                 swap_optimal=abs(swap_best_score - exact_score) <= TOL,
                 swap_best_score=swap_best_score, swap_regret_recovered=rank_score - swap_best_score,
                 rank_optimal=rank_score - exact_score <= TOL,
                 visited_optimal=any(scores[code] - exact_score <= TOL for code in scores.keys() & archived.keys()),
                 best_mask_visited=best_code in archived,
                 hamming=int(np.count_nonzero(start != best)), rank_users=rank_users, exact_users=exact_users,
                 submitted_users=final_users, q=q.tolist(), exact_q=best_q.tolist(),
                 submitted_q=final_q.tolist(), station_delta=(best_q - q).tolist(),
                 station_delta_vs_submitted=(best_q - final_q).tolist(), real_k=int(final_q.sum()),
                 real_total_k=int(final_q.sum() + np.count_nonzero(row['forced_sat_mask'])),
                 submitted_score=submitted, exact_minus_submitted=exact_score - submitted) | _cost(batches)
    if saved is None:
        branches = dict(original=replay.neural(row, state, row['method'], mother=True),
                        ideal=replay.neural(row, state, row['method'], override_mask=best))
    else:
        branches = saved['branches']
    search_stats = _search_row(row, state, start, best, scores, branches)
    evidence = dict(receipts=receipts, best_mask=best_code,
                    best_action=best_batch['best_action'], branches=branches)
    return stats, search_stats, evidence


def _sample(job, row, state, job_binding, path, *, exact):
    s, r, method = job
    t = row['frame']
    target, final = np.asarray(row['quota']['target_mask']), state['action']['b']
    search = row['search_record']
    path_scores = _scores(search['candidate_path'])
    final_action = {key: row['action'][key] for key in ACTION_FIELDS}
    m3.require(1 <= len(path_scores) == search['used'] <= BUDGET
               and _code(target) in tuple(path_scores)[:search['evaluated_batches'][0]]
               and path_scores.get(_code(final)) == row['active_score']
               and _q(target, state['optional']).tolist() == row['quota']['q']
               and int(_q(target, state['optional']).sum()) == row['quota']['k'],
               f'wrong mother start actions: {job}/{t}')
    where = dict(scenario=s, replicate_id=r, method=method, frame=t)
    info = dict(job=job_binding, **where, state_hash=row['state_hash'],
                exogenous_hash=row['exogenous_hash'], mother_row_sha256=m3.checksum(row),
                actor_input_sha256=m3.checksum(state['state'].tolist()),
                snapshot_boundary=states_api.boundary(t), parameter_sha256=row['parameter_sha256_before'],
                head_sha256=row['head_before'], target=_code(target), submitted_action=final_action,
                submitted_action_sha256=m3.checksum(final_action),
                optional_mask=_code(state['optional']), forced_mask=_code(row['forced_sat_mask']),
                quota=row['quota']['q'], candidate_path=list(path_scores.items()))
    info = m3.canonical(info)
    frame_sha = m3.checksum(info)
    saved = _read(path)
    m3.require(saved is None or saved['binding'] == info, f'wrong sealed oracle mother: {path}')
    evidence = dict(binding=info, within={})
    output = [[], [], [], []]
    for label, start in (('target', target), ('final', final)):
        old = None if saved is None else saved['within'][label]['batches']
        binding = m3.checksum([frame_sha, 'within', label])
        stats, gains, result = _exchange(state, start, path_scores, binding, saved=old)
        evidence['within'][label] = result
        output[0].append(dict(where, start=label) | stats)
        if label == 'target' and method == inputs.HEAD[1]:
            old = None if saved is None else saved['cross']['batches']
            binding = m3.checksum([frame_sha, 'cross', 'target'])
            cross_stats, cross_gains, cross = _exchange(state, target, path_scores, binding,
                                                       across=True, saved=old)
            seed = 880000 + 5120 * inputs.SCENARIOS.index(s) + 512 * r + t
            cross_row = _cross_row(gains, cross_gains, stats, cross_stats, seed)
            evidence['cross'] = dict(cross, seed=seed, draws=cross_row['matched_samples'])
            output[1].append(where | cross_row)
            if exact:
                binding = m3.checksum([frame_sha, 'exact', 'target'])
                oracle, comparison, exact_evidence = _exact(
                    row, state, target, path_scores, stats, binding, path.with_suffix('.exact'),
                    None if saved is None else saved['exact'])
                evidence['exact'] = exact_evidence
                output[2].append(where | oracle)
                output[3].append(where | comparison)
    if saved is None:
        receipt = m3.seal(inputs.OUT, path, evidence)
    else:
        m3.require(saved == evidence, f'sealed oracle state differs: {path}')
        receipt = m3.receipt(inputs.OUT, path)
    return output, receipt


def _job_dir(job):
    s, r, method = job
    return inputs.OUT / 'oracle' / s / f'rep{r}' / method


def _schedule(job):
    s, r, method = job
    frames = tuple(inputs.sample_frames(s, r))
    m3.require(len(frames) == FRAMES // 8
               and all(8 * i <= t < 8 * (i + 1) for i, t in enumerate(frames)),
               f'wrong oracle sampling schedule: {job}')
    exact = inputs.exact_frame(s, r) if method == inputs.HEAD[1] else None
    m3.require(exact is None or exact in frames, f'exact frame is off schedule: {job}')
    return frames, exact


def _job(job, *, science, binding_sha):
    s, r, _ = job
    key = '/'.join(map(str, job))
    doc, snapshots = runner.load_job(job, science, snapshots=True)
    rows, binding = doc['records'], inputs.binding(r)
    m3.require(len(rows) == FRAMES and snapshots is not None and doc['binding'] == binding,
               f'incomplete oracle mother: {job}')
    case = inputs.case_for(s, r)
    job_binding = dict(run_sha256=binding_sha, mother_receipt=science['chunks'][key],
                       snapshot_receipt=doc['snapshot'], weight=doc['weight'], head=doc['head'],
                       seeds=binding, case_sha256=m3.checksum(list(case.hashes)))
    frames, exact = _schedule(job)
    directory = _job_dir(job)
    paths = {t: directory / f'{t:03d}.json' for t in frames}
    allowed = set(paths.values())
    if exact is not None:
        allowed.add(paths[exact].with_suffix('.exact'))
    _check_directory(directory, allowed)
    output, receipts = [[], [], [], []], []
    timeline = states_api.iter_states(job, rows, case, binding['channel_seed'])
    for t, (row, state) in enumerate(zip(rows, timeline, strict=True)):
        m3.require(row['frame'] == state['frame'] == t, f'wrong replay frame: {job}/{t}')
        if t not in paths:
            continue
        try:
            states_api.snapshot_at(snapshots, rows, t)
            result, receipt = _sample(job, row, state, job_binding, paths[t], exact=t == exact)
        except Exception as error:
            raise RuntimeError(f'oracle state {job} frame {t}: {error}') from error
        for table, records in zip(output, result, strict=True):
            table.extend(records)
        receipts.append(receipt)
    m3.require(len(receipts) == len(frames), f'missing replayed oracle states: {job}')
    return output, receipts, doc['snapshot']


def _write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _json(value) if isinstance(value, (list, dict)) else value
                             for key, value in row.items()})


def _publish(workers, science, paths):
    out = inputs.OUT
    directory = out / 'oracle'
    binding = _binding(science)
    binding_receipt = m3.seal(out, directory / 'binding.json', binding)
    index_path = directory / 'index.json'
    previous = _read(index_path)
    jobs = tuple(product(inputs.SCENARIOS, range(10), inputs.HEAD))
    state_paths = [_job_dir(job) / f'{t:03d}.json' for job in jobs for t in _schedule(job)[0]]
    m3.require(len(jobs) == 160 and len(state_paths) == len(set(state_paths)) == 10240,
               'wrong oracle mother product')
    if previous is not None:
        m3.require(previous['binding'] == binding_receipt, 'oracle publication binding differs')
        for expected, receipts in ((paths, previous['csv']), (state_paths, previous['states'])):
            for path, receipt in zip(expected, receipts, strict=True):
                m3.check_receipt(out, receipt, path)

    tables, receipts, snapshots = [[], [], [], []], [], []
    work = partial(_job, science=science, binding_sha=m3.checksum(binding))
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn')) as pool:
        for result, seals, snapshot in pool.map(work, jobs):
            for table, records in zip(tables, result, strict=True):
                table.extend(records)
            receipts.extend(seals)
            snapshots.append(snapshot)
    m3.require(tuple(map(len, tables)) == ROW_COUNTS and _binding(science) == binding,
               'incomplete oracle output or analysis inputs changed during scoring')
    for path, receipt in zip(state_paths, receipts, strict=True):
        m3.check_receipt(out, receipt, path)
    for job, snapshot in zip(jobs, snapshots, strict=True):
        key = '/'.join(map(str, job))
        m3.check_receipt(out, science['chunks'][key], inputs.chunk(*job))
        m3.check_receipt(out, snapshot, inputs.snapshot_path(*job))
    m3.check_receipt(out, binding_receipt, directory / 'binding.json')

    with TemporaryDirectory(dir=directory, prefix='.csv-') as stage:
        staged = [Path(stage) / path.name for path in paths]
        for temporary, rows in zip(staged, tables, strict=True):
            _write_csv(temporary, rows)
        expected = [dict(m3.receipt(out, source), path=path.relative_to(out).as_posix())
                    for source, path in zip(staged, paths, strict=True)]
        index = dict(binding=binding_receipt, csv=expected, states=receipts)
        if previous is None:
            for temporary, path in zip(staged, paths, strict=True):
                m3.write_atomic(out, path, temporary.read_bytes())
        else:
            m3.require(previous == index, 'regenerated oracle publication differs')
        for path, receipt in zip(paths, expected, strict=True):
            m3.check_receipt(out, receipt, path)
        m3.seal(out, index_path, index)


def run(workers=16):
    m3.require(type(workers) is int and workers > 0, 'oracle workers must be positive')
    science = runner.load_science()
    paths = tuple(inputs.OUT / name for name in FILES)
    with m3.target(inputs.OUT, inputs.OUT / 'oracle' / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _publish(workers, science, paths)
    return paths


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=16)
    for path in run(parser.parse_args(argv).workers):
        print(path)


if __name__ == '__main__':
    main()
