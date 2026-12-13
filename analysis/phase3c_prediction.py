"""Evaluate frozen Phase 3C checkpoints on the common committed C replay.

Every checkpoint, including the terminal one, sees the same 512 pre-decision
states of its paired scenario and replicate. These are retrospective fits to
the teacher's committed actions. Only optional users can change route, and
mandatory LEO users are added back when reporting total counts.

The station table measures mask Hamming distance in users per frame. Mode
recall measures detection of any optional LEO users on stations where the
teacher selected at least one. Historical constants pool the training
scenarios, round half-integer medians to even, and use the smallest mode on ties.
"""
from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import csv
import fcntl
from io import StringIO
from itertools import islice, product
from multiprocessing import get_context
from pathlib import Path
from uuid import uuid4

from analysis import run_v2_milestone3_realistic as m3
from analysis.run_v2_milestone3_realistic import require


CONTROL = 'C_trueDPP_b16'
FRAMES = 512
POINTS = (0, 64, 128, 256, 384, 512)
SHAPE = (FRAMES, 3, 10)
BATCH = 128
AUDIT_FRAMES = (0, 63, 64, 255, 384, 511)
TABLES = ('prediction_metrics', 'prediction_by_station', 'constant_baselines')


def _history():
    import numpy as np

    from analysis import phase3b_inputs as inputs, phase3b_train as train

    protocol, digest = train._protocol(inputs.OUT)
    train._verify_sources(inputs.ROOT, protocol['runtime_sources'])
    receipts = train._teacher_receipts(inputs.OUT, digest)
    data, episodes = train._dataset(inputs, receipts['dataset'])
    splits, _ = train._split(inputs, episodes, m3.SEEDS[0])
    y = data['y'][splits['train']]
    require(len(y) == train.SPLIT_FRAMES['train'], 'historical training size differs')
    with np.load(inputs.OUT / receipts['dataset']['path'], allow_pickle=False) as archive:
        hashes = frozenset(archive['exogenous_hash'].astype(str))

    def mode(counts):
        return int(np.bincount(counts).argmax())

    total = y.sum(axis=1)
    references = dict(fixed4=4, historical_total_median=float(np.median(total)),
                      historical_total_mode=mode(total),
                      historical_station_median=np.median(y, axis=0).tolist(),
                      historical_station_mode=[mode(counts) for counts in y.T])
    return references, len(y), hashes, receipts


def _teacher(job, science):
    import numpy as np

    from analysis import phase3c_inputs as inputs, phase3c_run, phase3c_states
    from analysis import v2_milestone3_policy as policy
    from analysis.phase3b_prediction import _validate_data
    from analysis.scale_3x10_topk_decoder import TopKDecoder

    s, r, _ = job
    doc, states = phase3c_run.load_job(job, science)
    rows = doc['records']
    case = inputs.case_for(s, r)
    require(len(rows) == FRAMES and states is None and doc['snapshot'] is None
            and doc['binding'] == inputs.binding(r), f'invalid teacher job: {job}')
    fields = {key: [] for key in ('states', 'optional', 'forced', 'local', 'actions', 'n', 'y')}
    frames = phase3c_states.iter_states(job, rows, case, doc['binding']['channel_seed'])
    for t, (frame, row) in enumerate(zip(frames, rows, strict=True)):
        require(frame['frame'] == t and np.array_equal(frame['work'], case.workloads[t]),
                f'teacher frame differs: {job}/{t}')
        require(any(candidate['b'] == row['action']['b']
                    and candidate['active_score'] == row['active_score']
                    for candidate in row['search_record']['candidate_path']),
                f'committed action missing from C candidate path: {job}/{t}')
        work = frame['work']
        bs_ok, sat_ok = policy._legacy_route_masks(frame['env'], work, frame['rates'])
        topk = TopKDecoder(np.zeros_like(work), frame['action']['l'], work, bs_ok=bs_ok, sat_ok=sat_ok)
        require(np.array_equal(topk.optional, frame['optional']),
                f'teacher optional mask differs: {job}/{t}')
        forced = topk.forced_leo
        require(np.array_equal(frame['y'] + forced.sum(axis=1), row['leo_users_by_bs']),
                f'committed LEO label differs: {job}/{t}')
        values = dict(states=frame['state'][0].numpy(), optional=frame['optional'], forced=forced,
                      local=frame['action']['l'] == 1, actions=frame['action']['b'],
                      n=frame['n'], y=frame['y'])
        for key, value in values.items():
            fields[key].append(value)
    data = {key: np.stack(value) for key, value in fields.items()}
    data.update(frame=np.arange(FRAMES), scenario=np.full(FRAMES, s),
                replicate_id=np.full(FRAMES, r), state_hash=np.asarray([row['state_hash'] for row in rows]),
                exogenous_hash=np.asarray(case.hashes), work=case.workloads)
    _validate_data(data, s, r)
    return data


def _load_episode(episode, science, methods):
    from analysis import phase3c_inputs as inputs, phase3c_run, phase3c_states

    data = _teacher((*episode, CONTROL), science)
    models, receipts = {}, {}
    for method in methods:
        job = (*episode, method)
        doc, states = phase3c_run.load_job(job, science, snapshots=True)
        rows = doc['records']
        anchor_hash = rows[0]['anchor_sha256']
        require(len(rows) == FRAMES and (m3.is_sha(anchor_hash) if method in inputs.ANCHOR
                                        else anchor_hash is None)
                and all(row['anchor_sha256'] == anchor_hash for row in rows),
                f'invalid snapshot trajectory: {job}')
        checkpoints = []
        for t in POINTS:
            snapshot = phase3c_states.snapshot_at(states, rows, t)
            row, side = (rows[t], 'before') if t < FRAMES else (rows[-1], 'after')
            actor_hash, head_hash = row[f'parameter_sha256_{side}'], row[f'head_{side}']
            require(m3.is_sha(actor_hash) and (m3.is_sha(head_hash) if method in inputs.HEAD
                                               else head_hash is None)
                    and (snapshot['head'] is not None) == (method in inputs.HEAD),
                    f'invalid checkpoint signature: {job}/{t}')
            # NumPy pickling keeps transport independent of Torch shared-memory handles.
            arrays = {role: None if values is None else {key: tensor.numpy()
                      for key, tensor in values.items()} for role, values in snapshot.items()}
            checkpoints.append((t, actor_hash, head_hash, arrays))
        models[method] = anchor_hash, checkpoints
        receipts[method] = doc['snapshot']
        del doc, rows, states
    return data, models, receipts


def _episodes(episodes, science, methods, workers):
    from analysis.run_v2_physical_step2_benchmark import configure_threads

    todo = iter(episodes)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn'),
                             initializer=configure_threads) as pool:
        pending = {pool.submit(_load_episode, episode, science, methods): episode
                   for episode in islice(todo, workers)}
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            while done:
                future = done.pop()
                episode = pending.pop(future)
                yield episode, future.result()
                del future
                following = next(todo, None)
                if following is not None:
                    pending[pool.submit(_load_episode, following, science, methods)] = following


def _forward(actor, head, batches, capacities, anchor_sites):
    import numpy as np
    import torch

    from analysis.phase3b_model import backbone_outputs, expectations, masked_logits

    logits, forecast, mu, mode = [], [], [], []
    for i, (state, n) in enumerate(zip(batches, capacities, strict=True)):
        scores, count, sites = backbone_outputs(actor, state)
        logits.append(scores.cpu().numpy())
        forecast.append(count.cpu().numpy())
        if head is not None:
            raw = head(sites if anchor_sites is None else anchor_sites[i])
            require(raw.shape == (*n.shape, SHAPE[2] + 1) and torch.isfinite(raw).all().item(),
                    'invalid quota head logits')
            legal = masked_logits(raw, n)
            mu.append(expectations(legal.softmax(dim=-1)).cpu().numpy())
            mode.append(legal.argmax(dim=-1).cpu().numpy())
    logits, forecast = np.concatenate(logits), np.concatenate(forecast)
    require(logits.shape == SHAPE and forecast.shape == (FRAMES,)
            and np.isfinite(logits).all() and np.isfinite(forecast).all(), 'invalid backbone outputs')
    return logits, forecast, np.concatenate(mu) if mu else None, np.concatenate(mode) if mode else None


def _step_ranks(scores, order, n, mu):
    import numpy as np

    # Legal marginal costs increase strictly within each station, so sorting
    # them together yields the same prefixes as the one-step greedy allocator.
    frames, stations, users = scores.shape
    positions = np.arange(users)
    costs = 2 * positions + 1 - 2 * mu.astype(np.float64)[..., None]
    costs = np.where(positions < n[..., None], costs, np.inf)
    following = -np.take_along_axis(scores, order, axis=2)
    station = np.repeat(np.arange(stations), users)
    steps = np.lexsort((np.broadcast_to(station, (frames, station.size)),
                        following.reshape(frames, -1), costs.reshape(frames, -1)), axis=1)
    return np.argsort(steps, axis=1).reshape(scores.shape)


def _decode(data, method, scores, forecast, mu):
    import numpy as np

    from analysis.phase3b_model import allocate, optional_totals, station_mask
    from analysis.scale_3x10_topk_decoder import TopKDecoder

    optional, forced, n, y = (data[key] for key in ('optional', 'forced', 'n', 'y'))
    available = n.sum(axis=1)
    true_k = y.sum(axis=1)
    mandatory = forced.sum(axis=(1, 2))
    counts = dict(k0=np.clip(np.rint(forecast).astype(int) - mandatory, 0, available),
                  fixed4=np.minimum(4, available))
    if mu is not None:
        require(np.isfinite(mu).all(), 'nonfinite station quota means')
        counts['kq'] = np.clip(np.rint(mu.sum(axis=1, dtype=np.float64)).astype(int), 0, available)
    source = ('fixed4' if method.endswith('_K4') else 'kq' if 'QSum' in method else 'k0')
    k = counts[source]
    if method == 'Uniform_K0':
        mu = np.broadcast_to(k[:, None] / 3., n.shape)

    negatives = np.where(optional, -scores, np.inf)
    order = np.argsort(negatives, axis=2, kind='stable')
    station_rank = np.argsort(order, axis=2)
    global_order = np.argsort(negatives.reshape(FRAMES, -1), axis=1, kind='stable')
    global_rank = np.argsort(global_order, axis=1).reshape(SHAPE)
    global_true = global_rank < true_k[:, None, None]
    oracle_quota = station_rank < y[..., None]
    target = global_rank < k[:, None, None]
    station_true, target_quota = None, None
    if mu is not None:
        steps = _step_ranks(scores, order, n, mu)
        true_quota = (steps < true_k[:, None, None]).sum(axis=2)
        station_true = station_rank < true_quota[..., None]
        if method.startswith('Station_') or method == 'Uniform_K0':
            target_quota = (steps < k[:, None, None]).sum(axis=2)
            target = station_rank < target_quota[..., None]

    for name, mask, totals in (('target', target, k), ('true_total_global', global_true, true_k),
                               ('true_total_station', station_true, true_k),
                               ('true_quota', oracle_quota, true_k)):
        if mask is not None:
            require(not np.any(mask & ~optional) and np.array_equal(mask.sum(axis=(1, 2)), totals),
                    f'infeasible vectorized route: {method}/{name}')

    for t in AUDIT_FRAMES:
        topk = TopKDecoder(scores[t], data['local'][t], data['work'][t],
                           sat_ok=optional[t] | forced[t], bs_ok=~forced[t])
        require(np.array_equal(topk.optional, optional[t]) and topk.is_legal(data['actions'][t]),
                f'invalid teacher route: {method}/{t}')

        def agrees(selected, route):
            return np.array_equal(selected[t], optional[t] & (route == 0))

        require(agrees(global_true, topk.prefix(true_k[t]))
                and agrees(oracle_quota, station_mask(topk, y[t])), 'ranking audit failed')
        means = np.zeros(SHAPE[1]) if mu is None else mu[t]
        k0, kq = optional_totals(forecast[t], mandatory[t], n[t], means)
        require(k0 == counts['k0'][t] and ('kq' not in counts or kq == counts['kq'][t]),
                'count rounding audit failed')
        if station_true is not None:
            q = allocate(true_k[t], mu[t], topk, scores[t])
            require(np.array_equal(q, true_quota[t]) and agrees(station_true, station_mask(topk, q)),
                    'fixed teacher total allocation audit failed')
        if target_quota is None:
            require(agrees(target, topk.prefix(k[t])), 'global target audit failed')
        else:
            q = allocate(k[t], mu[t], topk, scores[t])
            require(np.array_equal(q, target_quota[t]) and agrees(target, station_mask(topk, q)),
                    'station target allocation audit failed')

    return counts, source, dict(target=target, true_total_global=global_true,
                                true_total_station=station_true, true_quota=oracle_quota)


def _count_metrics(pred, ref):
    import numpy as np

    error = pred - ref
    return dict(n_samples=len(ref), pred_mean=float(pred.mean()), ref_mean=float(ref.mean()),
                mae=float(np.abs(error).mean()), rmse=float(np.sqrt(np.mean(error ** 2))),
                bias=float(error.mean()), exact=float((error == 0).mean()),
                within1=float((np.abs(error) <= 1).mean()))


def _station_rows(base, data, mode, routes):
    import numpy as np

    y = data['y']
    actual = data['optional'] & (data['actions'] == 0)
    positive = y > 0
    if mode is not None:
        require(mode.shape == y.shape and np.all((0 <= mode) & (mode <= data['n'])),
                'infeasible station modes')
        error = np.abs(mode - y)
        vector_exact = float((error == 0).all(axis=1).mean())
    route_stats = {}
    for name, mask in routes.items():
        quota_error = None if mask is None else np.abs(mask.sum(axis=2) - y)
        hamming = None if mask is None else np.count_nonzero(mask != actual, axis=2)
        route_stats[name] = quota_error, hamming
    global_route, station_route = routes['true_total_global'], routes['true_total_station']
    route_change = None if station_route is None else float(
        np.count_nonzero(global_route != station_route, axis=(1, 2)).mean())

    rows = []
    for station in range(SHAPE[1]):
        present = positive[:, station]
        row = dict(base, station=station, n_samples=FRAMES, ref_nonzero=int(present.sum()),
                   mode_mae=None if mode is None else float(error[:, station].mean()),
                   mode_exact=None if mode is None else float((error[:, station] == 0).mean()),
                   mode_nonzero_recall=None if mode is None or not present.any()
                   else float((mode[present, station] > 0).mean()),
                   mode_vector_exact=None if mode is None else vector_exact,
                   true_total_global_to_station_hamming=route_change)
        for name, (quota_error, hamming) in route_stats.items():
            row.update({f'{name}_quota_mae': None if quota_error is None
                        else float(quota_error[:, station].mean()),
                        f'{name}_quota_vector_exact': None if quota_error is None
                        else float((quota_error == 0).all(axis=1).mean()),
                        f'{name}_hamming_station': None if hamming is None
                        else float(hamming[:, station].mean()),
                        f'{name}_hamming': None if hamming is None else float(hamming.sum(axis=1).mean())})
        rows.append(row)
    return rows


def _constants(scope, data, references, train_count):
    import numpy as np

    n, y = data['n'], data['y']
    forced = data['forced'].sum(axis=2)
    rows = []
    for name, reference in references.items():
        base = dict(scope, baseline=name, historical_train_n=0 if name == 'fixed4' else train_count)
        if isinstance(reference, list):
            quotas = np.minimum(np.rint(reference).astype(int), n)
            for i, nominal in enumerate(reference):
                rows.append(dict(base, station=i, nominal_optional_count=nominal,
                                 rounded_optional_count=round(nominal),
                                 **_count_metrics(quotas[:, i], y[:, i])))
            nominal_total = sum(reference)
            rounded_total = sum(map(round, reference))
            total = quotas.sum(axis=1)
        else:
            nominal_total, rounded_total = reference, round(reference)
            total = np.minimum(rounded_total, n.sum(axis=1))
        rows.append(dict(base, station='all', nominal_optional_count=nominal_total,
                         rounded_optional_count=rounded_total,
                         **_count_metrics(total + forced.sum(axis=1), (y + forced).sum(axis=1))))
    return rows


def _evaluate(episode, data, models, weights, references, train_count):
    import torch

    from analysis import p0_experiment as p0, phase3b_train, phase3c_inputs as inputs
    from analysis.phase3b_model import head_hash
    from analysis.phase3c_online import Anchor
    from analysis.v2_milestone2_offline import model_signature

    s, r = episode
    scope = dict(scenario=s, **inputs.binding(r), reference_method=CONTROL)
    seed = scope['model_seed']
    actor = p0.bound_model(p0.M2, weights[seed]).eval().requires_grad_(False).to('cuda:0')
    head = phase3b_train.load_head(seed).to('cuda:0').eval().requires_grad_(False)
    initial_head = head_hash(head)
    anchor = Anchor(actor)
    anchor_sha = head_hash(anchor)
    batches = torch.as_tensor(data['states'], device='cuda:0').split(BATCH)
    capacities = torch.as_tensor(data['n'], device='cuda:0').split(BATCH)
    forced = data['forced'].sum(axis=(1, 2))
    reference = data['y'].sum(axis=1) + forced
    totals, stations = [], []

    with torch.inference_mode():
        anchor_sites = tuple(anchor(state) for state in batches)
        for method, (anchor_hash, checkpoints) in models.items():
            use_anchor = method in inputs.ANCHOR
            use_head = method in inputs.HEAD
            require(anchor_hash == (anchor_sha if use_anchor else None),
                    f'bound anchor signature differs: {episode}/{method}')
            for t, actor_hash, quota_hash, snapshot in checkpoints:
                if t == 0:
                    require(actor_hash == weights[seed]['tensor_sha256']
                            and quota_hash == (initial_head if use_head else None),
                            f'bound initial signature differs: {episode}/{method}')
                actor.load_state_dict({key: torch.from_numpy(value)
                                       for key, value in snapshot['actor'].items()}, strict=True)
                if use_head:
                    head.load_state_dict({key: torch.from_numpy(value)
                                          for key, value in snapshot['head'].items()}, strict=True)
                scores, forecast, mu, mode = _forward(actor, head if use_head else None,
                                                      batches, capacities,
                                                      anchor_sites if use_anchor else None)
                require(model_signature(actor)['tensor_sha256'] == actor_hash
                        and (not use_head or head_hash(head) == quota_hash),
                        f'GPU checkpoint signature differs: {episode}/{method}/{t}')
                counts, target_source, routes = _decode(data, method, scores, forecast, mu)
                base = dict(scope, method=method, method_id=inputs.METHODS.index(method),
                            snapshot_frame=t, actor_sha256=actor_hash, head_sha256=quota_hash,
                            head_source=('anchor' if use_anchor else 'live') if use_head else None)
                for name, total in counts.items():
                    totals.append(dict(base, count_source=name, method_target=name == target_source,
                                       **_count_metrics(total + forced, reference)))
                stations.extend(_station_rows(base, data, mode, routes))
    require(head_hash(anchor) == anchor_sha, f'anchor changed during evaluation: {episode}')
    return dict(zip(TABLES, (totals, stations, _constants(scope, data, references, train_count)),
                    strict=True))


def _resume(inputs, path, episode, identity, methods):
    m3.target(inputs.OUT, path)
    checkpoint = m3.read_sealed(path)
    s, r = episode
    require(checkpoint['identity'] == identity and checkpoint['episode'] == [s, r],
            f'stale prediction checkpoint: {path}')
    m3.verify_gate(inputs.OUT, inputs.OUT, checkpoint['gate'])
    receipts = checkpoint['snapshots']
    m3.product(receipts, methods, 'prediction checkpoint snapshot inventory')
    for method in methods:
        m3.check_receipt(inputs.OUT, receipts[method], inputs.snapshot_path(s, r, method))
    reports = checkpoint['reports']
    m3.product(reports, TABLES, 'prediction checkpoint report inventory')
    require(all((row['scenario'], row['replicate_id'], row['n_samples']) == (s, r, FRAMES)
                for rows in reports.values() for row in rows), f'invalid report scope: {path}')
    count_keys = ((method, t, name) for method, t in product(methods, POINTS)
                  for name in ('k0', 'fixed4', 'kq') if name != 'kq' or method in inputs.HEAD)
    m3.product(((row['method'], row['snapshot_frame'], row['count_source'])
                for row in reports['prediction_metrics']), count_keys, 'prediction count rows')
    m3.product(((row['method'], row['snapshot_frame'], row['station'])
                for row in reports['prediction_by_station']), product(methods, POINTS, range(3)),
               'prediction station rows')
    m3.product(((row['baseline'], row['station']) for row in reports['constant_baselines']),
               [(name, station)
                for name in ('fixed4', 'historical_total_median', 'historical_total_mode',
                             'historical_station_median', 'historical_station_mode')
                for station in (('all', 0, 1, 2) if '_station_' in name else ('all',))],
               'prediction constant rows')


def _publish(out, checkpoints):
    fronts = ('scenario', 'replicate_id', 'method', 'method_id', 'snapshot_frame',
              'count_source', 'baseline', 'station', 'n_samples')
    for name in TABLES:
        with StringIO(newline='') as stream:
            writer = None
            for path in checkpoints.values():
                rows = m3.read_sealed(path)['reports'][name]
                if writer is None:
                    fields = [key for key in fronts if key in rows[0]]
                    fields += [key for key in rows[0] if key not in fronts]
                    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
                    writer.writeheader()
                writer.writerows(rows)
            path = out / f'{name}.csv'
            m3.write_atomic(out, path, stream.getvalue().encode('utf-8'))
            print(f'Wrote {path}', flush=True)


def _run(inputs, workers):
    from analysis import phase3b_inputs, phase3b_policy, phase3c_run

    out = inputs.OUT
    science_receipt = m3.receipt(out, out / 'science.json')
    science = phase3c_run.load_science()
    m3.check_receipt(out, science_receipt, out / 'science.json')
    weights = phase3b_policy.weights()
    references, train_count, historical_hashes, history_receipts = _history()
    methods = tuple(method for method in inputs.METHODS if method != CONTROL)
    episodes = tuple(product(inputs.SCENARIOS, range(10)))
    require(len(methods) == 15 and len(episodes) == 80, 'frozen prediction dimensions differ')

    # Bind the replay and reporting implementations even if they postdate the run protocol.
    source_names = ('phase3c_prediction', 'phase3c_states', 'phase3c_online',
                    'phase3b_prediction', 'phase3b_model', 'scale_3x10_topk_decoder')
    source_receipts = [m3.receipt(inputs.ROOT, inputs.ROOT / 'analysis' / f'{name}.py')
                       for name in source_names]
    gate = m3.run_gate(inputs.ROOT, out, out / 'invocations' / uuid4().hex)
    m3.initialize_cuda(out, out, gate)
    import torch

    identity = m3.checksum(dict(science=science_receipt, historical=history_receipts,
                                sources=source_receipts, points=POINTS, references=references,
                                torch=str(torch.__version__), cuda=torch.version.cuda))
    checkpoints = {(s, r): m3.contained(out, out / 'prediction_checkpoints' / s / f'rep{r}.json')
                   for s, r in episodes}
    missing = []
    for episode, path in checkpoints.items():
        if path.exists():
            _resume(inputs, path, episode, identity, methods)
        else:
            missing.append(episode)
    print(f'Verified {len(episodes) - len(missing)} existing prediction checkpoints', flush=True)

    if missing:
        for episode, loaded in _episodes(missing, science, methods, min(workers, len(missing))):
            data, models, receipts = loaded
            require(historical_hashes.isdisjoint(data['exogenous_hash']),
                    f'historical and formal teacher inputs overlap: {episode}')
            reports = _evaluate(episode, data, models, weights, references, train_count)
            m3.seal(out, checkpoints[episode], dict(identity=identity, episode=episode, gate=gate,
                                                     snapshots=receipts, reports=reports))
            print(f'Completed prediction {episode[0]}/{episode[1]}', flush=True)
            del loaded, data, models

    m3.check_receipt(out, science_receipt, out / 'science.json')
    for root, receipts in ((inputs.ROOT, source_receipts), (phase3b_inputs.OUT, history_receipts.values())):
        for receipt in receipts:
            m3.check_receipt(root, receipt, root / receipt['path'])
    m3.verify_gate(out, out, gate)
    _publish(out, checkpoints)


def run(workers=8):
    m3.gpu_environment()
    inputs = m3.module('phase3c_inputs')
    out = inputs.OUT
    require(type(workers) is int and workers >= 1 and Path.cwd() == inputs.ROOT == m3.SOURCE
            and out.is_dir() and out.resolve() == out, 'invalid project root, output or worker count')
    with m3.target(out, out / '.prediction.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _run(inputs, workers)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=8, help='CPU replay and verification workers')
    run(parser.parse_args(argv).workers)


if __name__ == '__main__':
    main()
