"""Evaluate the frozen M2 actor and quota head on committed C teacher states.

Each seed sees the complete historical train and validation splits. The formal
test uses one bound seed per replicate, evaluates all 512 frames, and marks
the 64 protocol sample frames. Each route is a single decoded action.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
import csv
from itertools import product
import json
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np

from analysis import phase3b_inputs as inputs
from analysis import run_v2_milestone3_realistic as m3
from analysis.phase3a_run import _case, _read_protocol
from analysis.phase3a_value import BINS, _bin
from analysis.phase3b_run import _checkpoints, _preflight, _verify_rows, _verify_sources
from analysis.run_v2_milestone3_realistic import require


CONTROL = 'C_trueDPP_b16'
FRAMES = 512
SHAPE = (3, 10)
USERS = SHAPE[0] * SHAPE[1]
BATCH_SIZE = 128
EPISODES = tuple(product(inputs.SCENARIOS, range(10)))
DATA_KEYS = ('states', 'optional', 'forced', 'local', 'actions', 'n', 'y',
             'frame', 'replicate_id', 'scenario', 'state_hash', 'exogenous_hash')
COUNT_MODES = ('k0', 'kq', 'true_k')
ROUTES = (*(f'{mode}_{decoder}' for mode in COUNT_MODES for decoder in ('global', 'station')),
          'oracle_quota')
STAGES = ('total_count', 'station_quota', 'within_station', 'exact')
GROUP_KEYS = ('split', 'model_seed', 'scenario', 'window', 'load_bin')
TABLES = ('prediction_metrics', 'quota_error_breakdown', 'quota_confusion', 'prediction_frames')


def _checked_protocol():
    payload, digest = _read_protocol(inputs.OUT)
    protocol = json.loads(payload)
    require(isinstance(protocol, dict), 'frozen protocol must be an object')
    _verify_sources(inputs.ROOT, protocol.get('runtime_sources'))
    return protocol, digest


def _published(filename):
    path = inputs.OUT / filename
    receipt = m3.receipt(inputs.OUT, path)
    document = m3.read_sealed(path)
    m3.check_receipt(inputs.OUT, receipt, path)
    return document, receipt


def _validate_data(data, scenario, replicate):
    where = f'{scenario}/{replicate}'
    states = data['states']
    require(states.shape == (FRAMES, 6 * USERS + 2 * SHAPE[0])
            and states.dtype == np.float32 and np.isfinite(states).all(),
            f'invalid packed teacher states: {where}')
    require(all(data[name].shape == (FRAMES, *SHAPE) and data[name].dtype == np.bool_
                for name in ('optional', 'forced', 'local')), f'invalid route masks: {where}')
    optional, forced, local = (data[name] for name in ('optional', 'forced', 'local'))
    require(not np.any((optional & forced) | ((optional | forced) & local)),
            f'overlapping route masks: {where}')
    actions = data['actions']
    require(actions.shape == optional.shape and np.isin(actions, (0, 1)).all()
            and not np.any(actions[forced | local])
            and np.all(actions[~(optional | forced | local)] == 1),
            f'invalid teacher actions: {where}')
    for name, expected in (('n', optional.sum(axis=2)),
                           ('y', (optional & (actions == 0)).sum(axis=2))):
        require(data[name].dtype == np.int64 and np.array_equal(data[name], expected),
                f'invalid {name} labels: {where}')
    require(np.array_equal(data['frame'], np.arange(FRAMES))
            and data['replicate_id'].shape == data['scenario'].shape == (FRAMES,)
            and np.all(data['replicate_id'] == replicate) and np.all(data['scenario'] == scenario),
            f'teacher frame identity differs: {where}')
    for name in ('state_hash', 'exogenous_hash'):
        require(data[name].shape == (FRAMES,) and all(map(m3.is_sha, data[name])),
                f'invalid {name}: {where}')


def _set_demand(data, workload):
    from analysis.phase2_search import History, _station_demand_bits

    packed = data['states'][:, :USERS].reshape(FRAMES, *SHAPE)
    require(workload.shape == packed.shape
            and np.array_equal((workload / 1e6).astype(np.float32), packed),
            'teacher workloads differ from their packed state')
    history = History()
    ratios = np.full(FRAMES, np.nan)
    bins = []
    for frame, (work, local) in enumerate(zip(workload, data['local'], strict=True)):
        demand = _station_demand_bits(work, local)
        rolling = history.rolling_demand(demand)
        if rolling.min() > 0:
            ratios[frame] = rolling.max() / rolling.min()
        bins.append(_bin('' if np.isnan(ratios[frame]) else ratios[frame]))
        history.commit(demand, None, None, None, False)
    data.update(workload=workload, rolling_ratio=ratios, load_bin=np.asarray(bins))


def _historical(dataset_receipt):
    from analysis import phase3a_inputs

    path = m3.check_receipt(inputs.OUT, dataset_receipt, inputs.OUT / 'teacher.npz')
    with np.load(path, allow_pickle=False) as archive:
        all_data = {name: archive[name] for name in DATA_KEYS}
        if 'workload_bits' in archive.files:
            all_data['workload_bits'] = archive['workload_bits']
    require(all(value.ndim and len(value) == len(EPISODES) * FRAMES
                for value in all_data.values()), 'historical teacher dataset size differs')

    result = {}
    for scenario, replicate in EPISODES:
        selected = np.flatnonzero((all_data['scenario'] == scenario)
                                  & (all_data['replicate_id'] == replicate))
        ordered = selected[np.argsort(all_data['frame'][selected], kind='stable')]
        data = {name: all_data[name][ordered] for name in DATA_KEYS}
        _validate_data(data, scenario, replicate)
        workload = phase3a_inputs.workloads(scenario, replicate)
        if 'workload_bits' in all_data:
            require(np.array_equal(all_data['workload_bits'][ordered], workload),
                    f'historical workload differs: {scenario}/{replicate}')
        _set_demand(data, workload)
        result[scenario, replicate] = data
    return result


def _formal_episode(scenario, replicate, receipt, identity, binding, input_digest):
    from analysis import phase3b_policy as policy
    from analysis.phase3b_teacher import extract

    job = [scenario, replicate, CONTROL]
    path = m3.check_receipt(inputs.OUT, receipt, inputs.chunk(*job))
    chunk = m3.read_sealed(path)
    require(m3.checksum(chunk['job']) == m3.checksum(job)
            and m3.checksum(chunk['binding']) == m3.checksum(binding)
            and chunk['identity'] == identity and chunk['weight'] is None
            and chunk['head'] is None, f'formal C chunk identity differs: {job}')
    m3.verify_gate(inputs.OUT, inputs.OUT, chunk['gate'])
    case = _case(inputs, scenario, replicate, binding, input_digest)
    rows = chunk['records']
    _verify_rows(policy, rows, case, job, binding, None, None, None)
    for row in rows:
        require(any(candidate['b'] == row['action']['b']
                    and candidate['active_score'] == row['active_score']
                    for candidate in row['search_record']['candidate_path']),
                f'committed action missing from the sealed C path: {job}/{row["frame"]}')

    data = extract(scenario, replicate, rows, case, binding['channel_seed'])
    _validate_data(data, scenario, replicate)
    for name, expected in (
        ('state_hash', [row['state_hash'] for row in rows]),
        ('exogenous_hash', case.hashes),
        ('actions', [row['action']['b'] for row in rows]),
        ('local', [row['action']['l'] for row in rows]),
    ):
        require(np.array_equal(data[name], expected), f'extracted {name} differs: {job}')
    _set_demand(data, case.workloads)
    return {name: data[name] for name in (*DATA_KEYS, 'workload', 'rolling_ratio', 'load_bin')}


def _formal(science, bindings, input_hashes, workers):
    from analysis.run_v2_physical_step2_benchmark import configure_threads

    episodes = {}
    with ProcessPoolExecutor(max_workers=min(workers, len(EPISODES)),
                             mp_context=get_context('spawn'), initializer=configure_threads) as pool:
        futures = {}
        for scenario, replicate in EPISODES:
            key = f'{scenario}/{replicate}'
            args = (scenario, replicate, science['chunks'][f'{key}/{CONTROL}'],
                    science['identity'], bindings[replicate], input_hashes[key])
            futures[pool.submit(_formal_episode, *args)] = (scenario, replicate)
        for future in as_completed(futures):
            episode = futures[future]
            try:
                episodes[episode] = future.result()
            except Exception as exc:
                raise RuntimeError(f'formal C reconstruction failed: {episode}') from exc
            if len(episodes) % 10 == 0:
                print(f'Verified formal C trajectories {len(episodes)}/{len(EPISODES)}', flush=True)
    return episodes


def _hashes(episodes):
    require(set(episodes) == set(EPISODES), 'teacher episode matrix differs')
    inputs_by_hash = {}
    hashes_by_input = {}
    for scenario, replicate in EPISODES:
        data = episodes[scenario, replicate]
        digests, workload = data['exogenous_hash'], data['workload']
        where = f'{scenario}/{replicate}'
        require(len(digests) == len(workload) == FRAMES, f'teacher frame count differs: {where}')
        nominal = inputs.means(scenario, replicate)
        for frame, (digest, work, means) in enumerate(zip(digests, workload, nominal, strict=True)):
            require(m3.is_sha(digest), f'invalid exogenous hash: {where}/{frame}')
            identity = (replicate, frame, tuple(means))
            previous, previous_work = inputs_by_hash.setdefault(digest, (identity, work))
            require(previous == identity and np.array_equal(previous_work, work),
                    f'teacher exogenous hash collision: {where}/{frame}')
            require(hashes_by_input.setdefault(identity, digest) == digest,
                    f'shared teacher exogenous inputs have different hashes: {where}/{frame}')
    return set(inputs_by_hash)


def _predict(actor, head, data):
    import torch

    from analysis.phase3b_model import backbone_outputs, expectations, masked_logits, probabilities

    fields = defaultdict(list)
    with torch.inference_mode():
        for start in range(0, FRAMES, BATCH_SIZE):
            batch = slice(start, start + BATCH_SIZE)
            state = torch.as_tensor(data['states'][batch], device='cuda:0')
            n = torch.as_tensor(data['n'][batch], device='cuda:0')
            logits, forecast, sites = backbone_outputs(actor, state)
            raw = head(sites)
            probs = probabilities(raw, n)
            require(raw.shape == (*n.shape, SHAPE[1] + 1)
                    and torch.isfinite(raw).all().item() and torch.isfinite(probs).all().item(),
                    'invalid quota head distribution')
            for name, tensor in (('logits', logits), ('forecast_total_leo', forecast),
                                 ('station_mu', expectations(probs)),
                                 ('station_argmax', masked_logits(raw, n).argmax(dim=-1))):
                fields[name].append(tensor.cpu().numpy())
    fields = {name: np.concatenate(batches) for name, batches in fields.items()}
    require(fields['logits'].shape == (FRAMES, *SHAPE)
            and fields['forecast_total_leo'].shape == (FRAMES,)
            and fields['station_mu'].shape == fields['station_argmax'].shape == data['n'].shape
            and all(np.isfinite(value).all() for value in fields.values())
            and np.all((fields['station_argmax'] >= 0) & (fields['station_argmax'] <= data['n'])),
            'invalid frozen prediction outputs')
    return fields


def _evaluate(actor, head, data, seed, split):
    from analysis.phase3b_model import allocate, optional_totals, station_mask
    from analysis.scale_3x10_topk_decoder import TopKDecoder

    fields = _predict(actor, head, data)
    y, n = data['y'], data['n']
    actual = data['actions']
    true_k = y.sum(axis=1)
    forced_count = data['forced'].sum(axis=(1, 2))
    k0, kq = np.empty(FRAMES, dtype=np.int64), np.empty(FRAMES, dtype=np.int64)
    masks = {route: np.empty_like(actual, dtype=np.uint8) for route in ROUTES}
    for frame, logits in enumerate(fields.pop('logits')):
        optional, forced = data['optional'][frame], data['forced'][frame]
        topk = TopKDecoder(logits, data['local'][frame], data['workload'][frame],
                           sat_ok=optional | forced, bs_ok=~forced)
        require(np.array_equal(topk.optional, optional) and np.array_equal(topk.forced_leo, forced)
                and topk.is_legal(actual[frame]), f'invalid teacher route reconstruction: {frame}')
        mu = fields['station_mu'][frame]
        k0[frame], kq[frame] = optional_totals(
            float(fields['forecast_total_leo'][frame]), int(forced_count[frame]), n[frame], mu)
        # When the totals tie, both decoders produce the same masks for those totals.
        decoded = {}
        for mode, count in zip(COUNT_MODES, (k0[frame], kq[frame], true_k[frame]), strict=True):
            count = int(count)
            if count not in decoded:
                require(0 <= count <= len(topk.ranking), f'infeasible optional total: {frame}/{mode}')
                quota = allocate(count, mu, topk, logits)
                station = station_mask(topk, quota)
                require(topk.is_legal(station) and topk.optional_count(station) == count
                        and np.array_equal((optional & (station == 0)).sum(axis=1), quota),
                        f'infeasible station allocation: {frame}/{mode}')
                decoded[count] = topk.prefix(count), station
            masks[f'{mode}_global'][frame], masks[f'{mode}_station'][frame] = decoded[count]
        oracle = station_mask(topk, y[frame])
        require(topk.is_legal(oracle), f'illegal oracle action: {frame}')
        masks['oracle_quota'][frame] = oracle

    result = dict(fields, model_seed=np.full(FRAMES, seed), scenario=data['scenario'],
                  frame=data['frame'], load_bin=data['load_bin'], true_k=true_k, true_quota=y,
                  k0=k0, kq=kq)
    for route, mask in masks.items():
        quota = (data['optional'] & (mask == 0)).sum(axis=2)
        hamming = np.count_nonzero(mask != actual, axis=(1, 2))
        stage = np.select((quota.sum(axis=1) != true_k, np.any(quota != y, axis=1),
                           hamming != 0), (0, 1, 2), default=3)
        result[f'{route}_hamming'] = hamming
        result[f'{route}_stage'] = stage
        if route == 'oracle_quota':
            require(np.array_equal(quota, y), 'oracle route did not use the true station quota')
        else:
            result[f'{route}_quota'] = quota
    oracle_exact = result['oracle_quota_hamming'] == 0
    require(np.all(result['oracle_quota_hamming'] % 2 == 0)
            and all(np.all(oracle_exact | (result[f'{route}_hamming'] != 0))
                    for route in ROUTES[:-1]), 'true station quota exact-action bound differs')

    for mode in COUNT_MODES:
        result[f'{mode}_route_hamming'] = np.count_nonzero(
            masks[f'{mode}_global'] != masks[f'{mode}_station'], axis=(1, 2))
    if split == 'test':
        result.update({f'{route}_b': mask for route, mask in masks.items()})
        result.update(true_b=actual, n=n, forced_quota=data['forced'].sum(axis=2),
                      true_total_leo=true_k + forced_count, state_hash=data['state_hash'],
                      exogenous_hash=data['exogenous_hash'], rolling_ratio=data['rolling_ratio'])
    return result


def _groups(data, split):
    spans = defaultdict(list)
    for scenario in inputs.SCENARIOS:
        for window, start, stop in inputs.windows(scenario):
            spans[window].append((scenario, start, stop))
    scenario_masks = {s: data['scenario'] == s for s in inputs.SCENARIOS}
    window_masks = {}
    for window, intervals in spans.items():
        mask = np.zeros(len(data['frame']), dtype=bool)
        for scenario, start, stop in intervals:
            mask |= scenario_masks[scenario] & (data['frame'] >= start) & (data['frame'] < stop)
        window_masks[window] = mask
    for seed, scenario in product(('all', *m3.SEEDS), ('all', *inputs.SCENARIOS)):
        selected = np.ones(len(data['frame']), dtype=bool)
        if seed != 'all':
            selected &= data['model_seed'] == seed
        if scenario != 'all':
            selected &= scenario_masks[scenario]
        for window, mask in window_masks.items():
            at = np.flatnonzero(selected & mask)
            if not len(at):
                continue
            key = dict(zip(GROUP_KEYS, (split, seed, scenario, window, 'all'), strict=True))
            yield key, at
            for load_bin in BINS:
                indices = at[data['load_bin'][at] == load_bin]
                if len(indices):
                    yield dict(key, load_bin=load_bin), indices


def _metrics(data, at):
    result = {'n_samples': len(at)}
    for mode in ('k0', 'kq'):
        error = data[mode][at] - data['true_k'][at]
        hamming = data[f'{mode}_route_hamming'][at]
        global_exact = data[f'{mode}_global_hamming'][at] == 0
        station_exact = data[f'{mode}_station_hamming'][at] == 0
        result.update({f'{mode}_mae': np.abs(error).mean(),
                       f'{mode}_rmse': np.sqrt(np.mean(error ** 2)),
                       f'{mode}_exact': np.mean(error == 0),
                       f'{mode}_within1': np.mean(np.abs(error) <= 1),
                       f'{mode}_route_change_rate': np.mean(hamming != 0),
                       f'{mode}_route_mean_hamming': hamming.mean(),
                       f'{mode}_station_exact_gain': station_exact.mean() - global_exact.mean()})
    for prefix, name in (('', 'station_argmax'), ('global_', 'k0_global_quota'),
                         ('kq_global_', 'kq_global_quota')):
        error = np.abs(data[name][at] - data['true_quota'][at])
        exact = error == 0
        result.update({f'{prefix}station_mae': error.mean(),
                       f'{prefix}station_exact': exact.mean(),
                       f'{prefix}vector_exact': exact.all(axis=1).mean()})
        for station in range(SHAPE[0]):
            result[f'{prefix}station_mae_bs{station}'] = error[:, station].mean()
            result[f'{prefix}station_exact_bs{station}'] = exact[:, station].mean()
    for route in ROUTES:
        result[f'{route}_exact'] = np.mean(data[f'{route}_hamming'][at] == 0)
    result['true_k_route_change_rate'] = np.mean(data['true_k_route_hamming'][at] != 0)
    return result


def _summaries(split, episodes, emit):
    data = {name: np.concatenate([result[name] for result in episodes])
            for name in episodes[0] if not name.endswith('_b')}
    for key, at in _groups(data, split):
        emit('prediction_metrics', dict(key, **_metrics(data, at)))
        if key['load_bin'] != 'all':
            continue
        for route in ROUTES:
            counts = np.bincount(data[f'{route}_stage'][at], minlength=len(STAGES))
            for stage, count in zip(STAGES, counts, strict=True):
                emit('quota_error_breakdown',
                     dict(key, routing=route, error_stage=stage, count=count,
                          n_samples=len(at), rate=count / len(at)))
        true = data['true_quota'][at]
        classes = SHAPE[1] + 1
        for name in ('station_argmax', 'k0_global_quota', 'kq_global_quota',
                     'k0_station_quota', 'kq_station_quota'):
            packed = true * classes + data[name][at]
            for station in range(SHAPE[0]):
                counts = np.bincount(packed[:, station], minlength=classes ** 2)
                for position in np.flatnonzero(counts):
                    actual, predicted = divmod(int(position), classes)
                    emit('quota_confusion',
                         dict(key, predictor=name, station=station, true_quota=actual,
                              predicted_quota=predicted, count=counts[position], n_samples=len(at)))


def _frame_rows(scenario, binding, result):
    replicate = binding['replicate_id']
    frames = inputs.sample_frames(scenario, replicate)
    phase = 3 * replicate + inputs.SCENARIOS.index(scenario)
    require(list(frames) == [8 * b + (b + phase) % 8 for b in range(64)],
            f'invalid protocol frame sample: {scenario}/{replicate}')
    samples = set(frames)
    for frame in range(FRAMES):
        row = dict(split='test', scenario=scenario, **binding, protocol_scenario='S1',
                   method=CONTROL, frame=frame, protocol_sample=int(frame in samples))
        for name, values in result.items():
            if name in row:
                continue
            value = values[frame]
            if isinstance(value, np.ndarray):
                value = json.dumps(value.tolist(), separators=(',', ':'), allow_nan=False)
            elif name.endswith('_stage'):
                value = STAGES[value]
            elif name == 'rolling_ratio' and np.isnan(value):
                value = None
            row[name] = value
        yield row


def _write_reports(evaluations, tests, bindings, verify_inputs):
    with TemporaryDirectory(prefix='.prediction-', dir=inputs.OUT) as directory:
        staged = {name: Path(directory) / f'{name}.csv' for name in TABLES}
        with ExitStack() as stack:
            streams = {name: stack.enter_context(path.open('w', newline='', encoding='utf-8'))
                       for name, path in staged.items()}
            writers = {}

            def emit(name, row):
                if name not in writers:
                    writers[name] = csv.DictWriter(streams[name], fieldnames=list(row),
                                                   lineterminator='\n')
                    writers[name].writeheader()
                writers[name].writerow(row)

            for split, episodes in evaluations.items():
                _summaries(split, episodes, emit)
            for s, r in EPISODES:
                for row in _frame_rows(s, bindings[r], tests[s, r]):
                    emit('prediction_frames', row)
            require(set(writers) == set(TABLES), 'prediction report inventory differs')

        verify_inputs()
        destinations = {name: m3.target(inputs.OUT, inputs.OUT / path.name)
                        for name, path in staged.items()}
        for name, path in staged.items():
            path.replace(destinations[name])
            print(f'Wrote {destinations[name]}', flush=True)


def run(workers):
    out = inputs.OUT
    require(workers >= 1 and Path.cwd() == inputs.ROOT == m3.SOURCE and out.is_dir()
            and out.resolve() == out and inputs.ROOT in out.parents,
            'run prediction from the project root with sealed outputs and a positive worker count')
    m3.gpu_environment()
    p0 = m3.module('p0_experiment')
    policy = m3.module('phase3b_policy')
    train = m3.module('phase3b_train')
    from analysis.phase3b_model import head_hash
    from analysis.v2_milestone2_offline import model_signature

    protocol, protocol_digest = _checked_protocol()
    jobs, episodes, bindings, weights, input_hashes = _preflight(inputs, policy, protocol)
    require(tuple(episodes) == EPISODES, 'frozen prediction episode order differs')
    heads, checkpoint_receipt = _checkpoints(out, train, protocol_digest, protocol['weights'])
    identity = m3.checksum(dict(protocol_sha256=protocol_digest, protocol=protocol,
                                checkpoint_manifest=checkpoint_receipt,
                                checkpoints={str(seed): head for seed, head in heads.items()}))
    science, science_receipt = _published('science.json')
    require(science['identity'] == identity and isinstance(science['chunks'], dict),
            'formal science identity differs')
    m3.product(science['chunks'], ('/'.join(map(str, job)) for job in jobs),
               'formal science chunk inventory')
    m3.verify_gate(out, out, science['gate'])
    teacher, teacher_receipt = _published('teacher_dataset_manifest.json')
    historical = _historical(teacher['dataset'])

    gate = m3.run_gate(inputs.ROOT, out, out / 'invocations' / uuid4().hex)
    m3.verify_gate(out, out, gate)
    formal = _formal(science, bindings, input_hashes, workers)
    require(_hashes(historical).isdisjoint(_hashes(formal)),
            'historical and formal teachers share exogenous inputs')
    m3.initialize_cuda(out, out, gate)

    evaluations = dict(train=[], validation=[], test=[])
    tests = {}
    for seed in m3.SEEDS:
        weight, head_binding = weights[seed], heads[seed]
        actor = p0.bound_model(p0.M2, weight).eval().requires_grad_(False).to('cuda:0')
        head = train.load_head(seed)
        require(all(not module.training for module in head.modules())
                and all(not p.requires_grad and p.device.type == 'cpu' for p in head.parameters())
                and all(buf.device.type == 'cpu' for buf in head.buffers())
                and head_hash(head) == head_binding['head_sha256'], f'unbound quota head: {seed}')
        head.to('cuda:0')
        for scenario, replicate in EPISODES:
            episode = scenario, replicate
            split = 'train' if replicate < 7 else 'validation'
            evaluations[split].append(_evaluate(actor, head, historical[episode], seed, split))
            if seed == bindings[replicate]['model_seed']:
                result = _evaluate(actor, head, formal[episode], seed, 'test')
                tests[episode] = result
                evaluations['test'].append(result)
        require(all(weight[name] == value for name, value in model_signature(actor).items())
                and head_hash(head.cpu()) == head_binding['head_sha256'],
                f'frozen model tensors changed: {seed}')
        print(f'Finished frozen inference for seed {seed}', flush=True)

    m3.product(tests, EPISODES, 'formal test predictions')
    expected_sizes = {'train': 28672, 'validation': 12288, 'test': 8192}
    for split, predictions in evaluations.items():
        counts = defaultdict(int)
        for prediction in predictions:
            counts[int(prediction['model_seed'][0])] += len(prediction['frame'])
        require(counts == dict.fromkeys(m3.SEEDS, expected_sizes[split]),
                f'prediction split sizes differ: {split}')

    def verify_inputs():
        require(_checked_protocol()[1] == protocol_digest, 'frozen protocol changed during prediction')
        require(m3.checksum(policy.weights()) == m3.checksum(weights),
                'M2 weight bindings changed during prediction')
        require(_checkpoints(out, train, protocol_digest, protocol['weights']) == (heads, checkpoint_receipt),
                'quota checkpoint bindings changed during prediction')
        for receipt in (science_receipt, teacher_receipt, teacher['dataset']):
            m3.check_receipt(out, receipt, out / receipt['path'])
        m3.verify_gate(out, out, science['gate'])
        m3.verify_gate(out, out, gate)

    _write_reports(evaluations, tests, bindings, verify_inputs)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=10, help='CPU teacher reconstruction workers')
    run(parser.parse_args(argv).workers)


if __name__ == '__main__':
    main()
