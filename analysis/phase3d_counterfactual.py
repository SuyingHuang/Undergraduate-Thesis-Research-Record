"""Archive Phase 3D CF1 and CF2 replays on verified, prepared mother frames."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import fcntl
from functools import partial
import gzip
from itertools import combinations, permutations
import json
from math import isfinite
from multiprocessing import get_context
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from analysis import run_v2_milestone3_realistic as m3
from analysis.run_v2_milestone3_realistic import require


FRAMES, SAMPLES, EPISODES, BUDGET = 512, 64, 80, 16
PERMUTATIONS = tuple(permutations(range(3)))
TABLES = {
    'cf1': ('cf1_teacher_order.csv', 'teacher_order_sensitivity.csv'),
    'cf2': ('cf2_quota_allocation.csv', 'teacher_neural_comparison.csv'),
}
SOURCES = (
    'phase3a_replay', 'phase3a_run', 'phase3b_model', 'phase3c_states',
    'phase3d_counterfactual', 'phase3d_inputs', 'phase3d_rank', 'phase3d_replay',
    'phase3d_run', 'phase3d_states', 'run_v2_milestone3_realistic',
    'scale_3x10_topk_decoder', 'v2_milestone3_policy',
)
BRANCH_FIELDS = {'score', 'action', 'path', 'search', 'used', 'seconds', 'solve_count'}
NEURAL_FIELDS = {'k', 'mu', 'q', 'target_mask', 'target_score', 'first_masks',
                 'first_score', 'target_selected'}


def _context(inputs):
    from analysis.phase3a_run import _read_protocol

    payload, digest = _read_protocol(inputs.OUT)
    sources = dict(json.loads(payload)['runtime_sources'])
    for name in SOURCES:
        sources.setdefault(f'analysis/{name}.py', None)
    for path, expected in sources.items():
        sha = m3.receipt(inputs.ROOT, inputs.ROOT / path)['sha256']
        require(expected is None or expected == sha, f'Frozen source differs: {path}')
        sources[path] = sha
    return dict(protocol_sha256=digest, sources=sources,
                science=m3.receipt(inputs.OUT, inputs.OUT / 'science.json'))


def _order_key(mode, permutation):
    return mode + '_' + ''.join(map(str, permutation))


def _plan(inputs, stage, method, exact):
    if stage == 'cf1':
        plan = {f'C{i}': dict(method=name) for i, name in enumerate(inputs.C)}
        if exact:
            for mode, name in (('block', inputs.C[0]), ('interleave', inputs.C[2])):
                for permutation in PERMUTATIONS:
                    plan[_order_key(mode, permutation)] = dict(method=name, mode=mode,
                                                              permutation=list(permutation))
        return plan
    methods = inputs.N[2:6] if method == inputs.HEAD[0] else inputs.N[6:10]
    plan = {key: dict(method=name) for key, name in zip('ABCD', methods, strict=True)}
    if method == inputs.HEAD[1]:
        plan.update(C0=dict(method=inputs.C[0]), C3=dict(method=inputs.C[3]),
                    rank=dict(quota_from=['C0', 'C3'], ranking_from='D'))
    return plan


def _key(mask):
    return tuple(map(tuple, mask))


def _valid_branch(branch):
    path, search, used = (branch[key] for key in ('path', 'search', 'used'))
    action = branch['action']
    events = search['events']
    return (BRANCH_FIELDS <= branch.keys() and {'b', 'l', 'f_bs', 'f_sat'} <= action.keys()
            and search['budget'] == BUDGET and 1 <= used <= BUDGET
            and used == search['used'] == len(path) == len({_key(p['b']) for p in path})
            and path == search['candidate_path'] and used == sum(e['new'] for e in events)
            and branch['solve_count'] == sum(e['new'] > 0 for e in events)
            and isfinite(branch['score']) and isfinite(branch['seconds']) and branch['seconds'] >= 0
            and any(p['b'] == action['b'] and p['active_score'] == branch['score'] for p in path))


def _check_frame(document, path):
    identity, branches = (document[key] for key in ('identity', 'branches'))
    plan = identity['plan']
    require(document['identity_hash'] == m3.checksum(identity) and branches.keys() == plan.keys(),
            f'Frame identity or branch set differs: {path}')
    neural = identity['stage'] == 'cf2'
    for key, branch in branches.items():
        if key == 'rank':
            ranked = branch['teachers']
            require(set(ranked) == {'C0', 'C3'}
                    and all({'mask', 'score'} <= item.keys() and isfinite(item['score'])
                            for item in ranked.values())
                    and branch['used'] == len({_key(item['mask']) for item in ranked.values()})
                    and branch['solve_count'] == 1
                    and isfinite(branch['seconds']) and branch['seconds'] >= 0,
                    f'Incomplete rank scores: {path}')
        else:
            require(_valid_branch(branch) and (not neural or key not in 'ABCD'
                                              or NEURAL_FIELDS <= branch.keys()),
                    f'Incomplete branch {key}: {path}')
            if 'permutation' in plan[key]:
                require(branch['search']['teacher']['station_order'] == plan[key]['permutation'],
                        f'Teacher order differs for {key}: {path}')
    if neural:
        require(all(branches[key]['k'] == branches['D']['k']
                    and sum(branches[key]['q']) == branches[key]['k'] for key in 'ABCD'),
                f'Quota branches changed the optional target count: {path}')


def _read_frame(out, path, identity_hash):
    m3.contained(out, path)
    require(path.is_file() and path.stat().st_nlink == 1, f'Invalid frame archive: {path}')
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        document = json.load(stream)
    require(document.pop('checksum', None) == m3.checksum(document)
            and document['identity_hash'] == identity_hash, f'Frame seal or identity differs: {path}')
    _check_frame(document, path)
    return document


def _save_frame(out, path, document):
    _check_frame(document, path)
    sealed = dict(document, checksum=m3.checksum(document))
    data = json.dumps(sealed, separators=(',', ':'), allow_nan=False).encode()
    m3.write_atomic(out, path, gzip.compress(data, compresslevel=3, mtime=0))


def _quota(mask, optional):
    import numpy as np

    return (optional & (np.asarray(mask) == 0)).sum(axis=1)


def _rank_scores(row, state, branches):
    import numpy as np

    from analysis import phase3d_rank as rank, v2_milestone3_policy as legacy
    from analysis.phase3b_model import station_mask
    from analysis.scale_3x10_topk_decoder import TopKDecoder

    started = perf_counter()
    work, optional = state['work'], state['optional']
    bs_ok, sat_ok = legacy._legacy_route_masks(state['env'], work, state['rates'])
    decoder = TopKDecoder(row['quota']['logits'], state['action']['l'], work,
                          bs_ok=bs_ok, sat_ok=sat_ok)
    require(np.array_equal(decoder.optional, optional)
            and list(decoder.ranking) == row['search_record']['ranked_optional_flat_indices'],
            f'Mother ranking or optional routes differ at frame {row["frame"]}')
    names = ('C0', 'C3')
    quotas = [_quota(branches[key]['action']['b'], optional) for key in names]
    masks = [station_mask(decoder, q) for q in quotas]
    scores = rank.score(state, masks)
    teachers = {key: dict(mask=mask.tolist(), score=value)
                for key, mask, value in zip(names, masks, scores, strict=True)}
    return dict(teachers=teachers, used=len({mask.tobytes() for mask in masks}),
                solve_count=1, seconds=perf_counter() - started)


def _execute(row, state, stage, mother, plan):
    from analysis import phase3d_replay as replay

    if stage == 'cf1':
        own = next(key for key, spec in plan.items() if spec['method'] == mother)
        branches = {own: replay.teacher(row, state, mother, mother=True)}
        for key, spec in plan.items():
            if key != own:
                branches[key] = replay.teacher(row, state, spec['method'],
                                               permutation=spec.get('permutation'))
        return branches

    branches = {'D': replay.neural(row, state, mother, mother=True)}
    for key in 'ABC':
        branches[key] = replay.neural(row, state, plan[key]['method'])
    if 'rank' in plan:
        for key in ('C0', 'C3'):
            branches[key] = replay.teacher(row, state, plan[key]['method'])
        branches['rank'] = _rank_scores(row, state, branches)
    return branches


def _replay_job(job, *, stage, science, context):
    from analysis import phase3d_inputs as inputs

    s, r, method = job
    directory = inputs.OUT / 'counterfactual' / stage / s / f'rep{r}' / method
    # Keep a restarted invocation from duplicating work in a surviving worker.
    with m3.target(inputs.OUT, directory / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _replay_frames(job, stage, science, context, directory)


def _replay_frames(job, stage, science, context, directory):
    from analysis import phase3d_inputs as inputs, phase3d_run as runner
    from analysis import phase3d_states as states_api

    s, r, method = job
    key = '/'.join(map(str, job))
    doc, states = runner.load_job(job, science, snapshots=True)
    rows, binding = doc['records'], inputs.binding(r)
    require(len(rows) == FRAMES and (states is None) == (stage == 'cf1'),
            f'Incomplete mother trajectory or snapshots: {key}')
    frames = tuple(inputs.sample_frames(s, r))
    require(len(frames) == SAMPLES and all(t // 8 == i for i, t in enumerate(frames)),
            f'Invalid frame sample: {key}')
    exact = inputs.exact_frame(s, r) if stage == 'cf1' and method == inputs.C[0] else None
    require(exact is None or exact in frames, f'Exact frame outside the frozen sample: {key}')
    job_identity = dict(stage=stage, job=list(job), binding=binding, science_identity=science['identity'],
                        science=context['science'], protocol_sha256=context['protocol_sha256'],
                        source_sha256=m3.checksum(context['sources']), chunk=science['chunks'][key],
                        weight=doc['weight'], head=doc['head'], snapshot=doc['snapshot'])
    case = inputs.case_for(s, r)
    timeline = states_api.iter_states(job, rows, case, binding['channel_seed'])
    files = []
    for row, state in zip(rows, timeline, strict=True):
        t = state['frame']
        require(row['frame'] == t, f'Mother frame differs: {key}/{t}')
        if t not in frames:
            continue
        snapshot_boundary = None
        if states is not None:
            states_api.snapshot_at(states, rows, t)
            snapshot_boundary = states_api.boundary(t)
        prepared = {name: state[name].tolist() for name in
                    ('state', 'optional', 'n', 'y', 'committed_leo', 'rolling')}
        plan = _plan(inputs, stage, method, t == exact)
        identity = dict(**job_identity, frame=t, state_hash=row['state_hash'],
                        exogenous_hash=row['exogenous_hash'], prepared_state_sha256=m3.checksum(prepared),
                        optional=prepared['optional'],
                        parameter_sha256_before=row.get('parameter_sha256_before'),
                        head_before=row.get('head_before'), snapshot_boundary=snapshot_boundary,
                        plan=plan)
        identity_hash = m3.checksum(identity)
        path = directory / f'{t:03d}.json.gz'
        if m3.contained(inputs.OUT, path).exists():
            _read_frame(inputs.OUT, path, identity_hash)
        else:
            branches = _execute(row, state, stage, method, plan)
            _save_frame(inputs.OUT, path, dict(identity=identity, identity_hash=identity_hash,
                                               branches=branches))
        files.append((t, path, identity_hash))
    require(tuple(t for t, _, _ in files) == frames, f'Replayed frame sample differs: {key}')
    return job_identity, files


def _account(branches):
    branches = tuple(branches)
    return dict(analysis_evaluations=sum(b['used'] for b in branches),
                analysis_solve_count=sum(b['solve_count'] for b in branches),
                analysis_seconds=sum(b['seconds'] for b in branches))


def _identity_columns(document):
    identity = document['identity']
    scenario, _, method = identity['job']
    hashes = {f'{key}_sha256': (identity[key] or {}).get('sha256')
              for key in ('science', 'chunk', 'snapshot')}
    return dict(scenario=scenario, **identity['binding'], method=method, frame=identity['frame'],
                identity_hash=document['identity_hash'], **hashes,
                weight_sha256=(identity['weight'] or {}).get('tensor_sha256'),
                **{key: identity[key] for key in
                   ('science_identity', 'protocol_sha256', 'source_sha256', 'state_hash',
                    'prepared_state_sha256', 'exogenous_hash', 'parameter_sha256_before',
                    'head_before', 'snapshot_boundary')})


def _sensitivity(document, metadata):
    """Measure variation across the six orders within each mode on this frame."""
    import numpy as np

    branches, plan = document['branches'], document['identity']['plan']
    optional = np.asarray(document['identity']['optional'], dtype=bool)
    for mode in ('block', 'interleave'):
        series = [branches[_order_key(mode, p)] for p in PERMUTATIONS]
        scores = np.asarray([branch['score'] for branch in series])
        masks = np.asarray([branch['action']['b'] for branch in series])
        quotas = (optional & (masks == 0)).sum(axis=2)
        scored = np.zeros((3, 3), dtype=int)
        accepted = np.zeros_like(scored)
        for permutation, branch in zip(PERMUTATIONS, series, strict=True):
            order = plan[_order_key(mode, permutation)]['permutation']
            for attempt in branch['search']['teacher']['attempts']:
                i = attempt['i']
                position = order.index(i)
                scored[i, position] += attempt['scored']
                accepted[i, position] += attempt['accepted']
        for i, (permutation, branch) in enumerate(zip(PERMUTATIONS, series, strict=True)):
            positions = [permutation.index(station) for station in range(3)]
            attempts = branch['search']['teacher']['attempts']
            hamming = np.count_nonzero(masks != masks[i], axis=(1, 2))
            yield dict(**metadata, mode=mode, permutation=list(permutation), score=branch['score'],
                       branch=branch, score_range=float(np.ptp(scores)), score_std=float(scores.std()),
                       final_k=int(quotas[i].sum()), final_q=quotas[i].tolist(),
                       final_k_range=int(np.ptp(quotas.sum(axis=1))),
                       station_q_range=np.ptp(quotas, axis=0).tolist(),
                       station_q_std=quotas.std(axis=0).tolist(), hamming_to_identity=int(hamming[0]),
                       hamming_by_permutation=hamming.tolist(), station_position=positions,
                       scored_by_station=[sum(a['scored'] for a in attempts if a['i'] == j)
                                          for j in range(3)],
                       accepted_by_station=[sum(a['accepted'] for a in attempts if a['i'] == j)
                                            for j in range(3)],
                       scored_by_station_position=scored.tolist(),
                       accepted_by_station_position=accepted.tolist(), **_account((branch,)))


def _comparison(document, metadata):
    """Compare optional masks and ordered paths on the same Station_K4 frame."""
    import numpy as np

    branches = document['branches']
    selected = {key: branches[key] for key in ('C0', 'C3', 'D')}
    optional = np.asarray(document['identity']['optional'], dtype=bool)
    masks = {key: np.asarray(branch['action']['b']) for key, branch in selected.items()}
    quotas = {key: _quota(mask, optional) for key, mask in masks.items()}
    paths = {key: [_key(item['b']) for item in branch['path']] for key, branch in selected.items()}
    # The quota table already charges D, which is shared with this table.
    result = dict(**metadata, **selected, **_account((selected['C0'], selected['C3'], branches['rank'])),
                  rank_evaluations=branches['rank']['used'], rank_seconds=branches['rank']['seconds'])
    for key, q in quotas.items():
        result.update({f'{key}_final_k': int(q.sum()), f'{key}_final_q': q.tolist()})
    for key, ranked in branches['rank']['teachers'].items():
        mask = np.asarray(ranked['mask'])
        require(np.array_equal(_quota(mask, optional), quotas[key]), f'Rank changed teacher quota: {key}')
        hamming = (optional & (masks[key] != mask)).sum(axis=1)
        result.update({f'{key}_rank_score': ranked['score'], f'{key}_rank_mask': ranked['mask'],
                       f'{key}_rank_hamming_by_station': hamming.tolist()})
    pairs = {}
    for left, right in combinations(selected, 2):
        hamming = (optional & (masks[left] != masks[right])).sum(axis=1)
        allocation = quotas[right] - quotas[left]
        a, b = paths[left], paths[right]
        intersection = set(a) & set(b)
        pairs[f'{left}_{right}'] = dict(
            k_difference=int(allocation.sum()), q_difference=allocation.tolist(),
            allocation_l1=int(np.abs(allocation).sum()), hamming_by_station=hamming.tolist(),
            within_station_replacements=((hamming - np.abs(allocation)) // 2).tolist(),
            common_prefix=next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b))),
            same_path_positions=sum(x == y for x, y in zip(a, b)),
            candidate_intersection=len(intersection), candidate_union=len(set(a) | set(b)),
            shared_masks=[[list(bits) for bits in mask] for mask in a if mask in intersection],
        )
    result.update(path_comparison=pairs, all_candidate_intersection=len(set.intersection(
        *(set(path) for path in paths.values()))))
    return result


def _csv_rows(document, stage):
    metadata = _identity_columns(document)
    branches = document['branches']
    keys = (f'C{i}' for i in range(5)) if stage == 'cf1' else 'ABCD'
    selected = {key: branches[key] for key in keys}
    yield 0, dict(**metadata, **selected, **_account(selected.values()))
    if stage == 'cf1' and _order_key('block', PERMUTATIONS[0]) in branches:
        for row in _sensitivity(document, metadata):
            yield 1, row
    if stage == 'cf2' and 'rank' in branches:
        yield 1, _comparison(document, metadata)


def _publish(inputs, stage, batches, context):
    from analysis.phase3a_replay import _csv_value

    out = inputs.OUT
    paths = tuple(m3.target(out, out / name) for name in TABLES[stage])
    counts = [0, 0]
    with TemporaryDirectory(dir=out / 'counterfactual', prefix=f'.{stage}-') as directory:
        staged = [Path(directory) / path.name for path in paths]
        with staged[0].open('w', encoding='utf-8', newline='') as primary, \
                staged[1].open('w', encoding='utf-8', newline='') as extra:
            streams, writers = (primary, extra), [None, None]
            for _, files in batches:
                for _, path, identity_hash in files:
                    document = _read_frame(out, path, identity_hash)
                    for i, row in _csv_rows(document, stage):
                        if writers[i] is None:
                            writers[i] = csv.DictWriter(streams[i], fieldnames=list(row),
                                                        lineterminator='\n')
                            writers[i].writeheader()
                        writers[i].writerow({key: _csv_value(value) for key, value in row.items()})
                        counts[i] += 1
            for stream in streams:
                stream.flush()
                os.fsync(stream.fileno())

        extra_count = EPISODES * (2 * len(PERMUTATIONS) if stage == 'cf1' else SAMPLES)
        require(counts == [2 * EPISODES * SAMPLES, extra_count],
                f'Incomplete {stage} CSV product: {counts}')
        require(_context(inputs) == context, 'Counterfactual science, protocol or source changed')
        for identity, _ in batches:
            job = identity['job']
            m3.check_receipt(out, identity['chunk'], inputs.chunk(*job))
            if identity['snapshot'] is not None:
                m3.check_receipt(out, identity['snapshot'], inputs.snapshot_path(*job))
        for temporary, path in zip(staged, paths, strict=True):
            temporary.replace(path)
        directory_fd = os.open(out, os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    return paths


def run(stage, workers=16):
    require(stage in TABLES and type(workers) is int and workers > 0, 'Invalid stage or worker count')
    os.environ.update(CUDA_VISIBLE_DEVICES='', LDA_DEVICE='cpu', OMP_NUM_THREADS='1',
                      OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    from analysis import phase3d_inputs as inputs, phase3d_run as runner

    context = _context(inputs)
    science = runner.load_science()
    require(_context(inputs) == context, 'Counterfactual inputs changed during science verification')
    mothers = (inputs.C[0], inputs.C[3]) if stage == 'cf1' else inputs.HEAD
    jobs = [job for job in inputs.jobs() if job[-1] in mothers]
    require(len(jobs) == len(set(jobs)) == 2 * EPISODES, 'Invalid counterfactual job product')
    replay_job = partial(_replay_job, stage=stage, science=science, context=context)
    lock_path = m3.target(inputs.OUT, inputs.OUT / 'counterfactual' / '.lock')
    with lock_path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn')) as pool:
            try:
                batches = list(pool.map(replay_job, jobs))
            except BaseException:
                pool.shutdown(cancel_futures=True)
                raise
        return _publish(inputs, stage, batches, context)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=tuple(TABLES), required=True)
    parser.add_argument('--workers', type=int, default=16)
    args = parser.parse_args(argv)
    for path in run(args.stage, args.workers):
        print(path)


if __name__ == '__main__':
    main()
