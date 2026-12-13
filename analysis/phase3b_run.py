"""Run the frozen Phase 3B S1 matrix and publish its sealed trajectories."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import json
import multiprocessing
from pathlib import Path
from time import perf_counter
import traceback
from uuid import uuid4

from analysis import run_v2_milestone3_realistic as m3
from analysis.phase3a_run import _case, _progress, _read_protocol
from analysis.run_v2_milestone3_realistic import require


FRAMES = 512
REPLICATES = range(10)
JOB_COUNT = 560
NEW = ('Global_QSum', 'Station_K0', 'Station_QSum')
METHODS = ('Baseline', 'MultiScale', *NEW, 'Gated_DropDuplicate', 'C_trueDPP_b16')
RUN_SOURCES = {
    'analysis/phase3b_inputs.py',
    'analysis/phase3b_policy.py',
    'analysis/phase3b_run.py',
    'analysis/phase3b_train.py',
}
TRAIN = dict(epochs=30, batch_size=128, learning_rate=0.001, weight_decay=0.0001,
             gradient_clip=1.0, optimizer='AdamW', init_seed_offset=50000,
             shuffle_seed_offset=60000)


def _verify_sources(root, sources):
    require(isinstance(sources, dict) and RUN_SOURCES <= sources.keys(),
            'frozen runtime snapshot must include all four Phase 3B modules')
    for name, digest in sources.items():
        path = root / name
        require(path.is_relative_to(root) and path.relative_to(root).as_posix() == name
                and m3.is_sha(digest) and m3.receipt(root, path)['sha256'] == digest,
                f'frozen runtime source differs: {name}')


def _bindings(inputs):
    bindings = {}
    for r in REPLICATES:
        seed = m3.SEEDS[r % len(m3.SEEDS)]
        expected = dict(replicate_id=r, model_seed=seed, policy_seed=seed,
                        workload_seed=42000 + r, channel_seed=32000 + r)
        binding = inputs.binding(r)
        require(binding == expected and all(type(value) is int for value in binding.values()),
                f'frozen replicate binding differs: {r}')
        bindings[r] = binding
    return bindings


def _preflight(inputs, policy, protocol):
    scenarios = m3.module('phase3a_inputs').SCENARIOS
    require(tuple(inputs.SCENARIOS) == scenarios and tuple(inputs.METHODS) == METHODS
            and tuple(policy.NEW) == NEW, 'frozen Phase 3B methods or scenarios differ')
    episodes = [(s, r) for s in scenarios for r in REPLICATES]
    jobs = [[s, r, method] for s, r in episodes for method in METHODS]
    require(len(jobs) == len({tuple(job) for job in jobs}) == JOB_COUNT
            and jobs == [list(job) for job in inputs.jobs()]
            and m3.checksum(protocol.get('jobs')) == m3.checksum(jobs),
            'frozen 560-job order differs')
    require(m3.checksum(protocol.get('train')) == m3.checksum(TRAIN),
            'frozen training configuration differs')

    weights = policy.weights()
    require(set(weights) == set(m3.SEEDS)
            and m3.checksum(protocol.get('weights')) ==
            m3.checksum({str(seed): weight for seed, weight in weights.items()}),
            'frozen M2 weight bindings differ')
    bindings = _bindings(inputs)
    hashes = protocol.get('input_hashes')
    require(isinstance(hashes, dict) and set(hashes) == {f'{s}/{r}' for s, r in episodes},
            'frozen input hash product differs')
    for s, r in episodes:
        _case(inputs, s, r, bindings[r], hashes[f'{s}/{r}'])
    return jobs, episodes, bindings, weights, hashes


def _checkpoints(out, train, protocol_sha, protocol_weights):
    path = m3.contained(out, out / 'checkpoint_manifest.json')
    receipt = m3.receipt(out, path)
    manifest = m3.read_sealed(path)
    require(manifest.get('protocol_sha256') == protocol_sha,
            'checkpoint manifest protocol SHA-256 differs')
    m3.verify_gate(out, out, manifest['gate'])
    if 'weights' in manifest:
        require(m3.checksum(manifest['weights']) == m3.checksum(protocol_weights),
                'checkpoint manifest M2 weight bindings differ')

    heads = train.checkpoints()
    require(set(heads) == set(m3.SEEDS)
            and m3.checksum(manifest.get('checkpoints')) ==
            m3.checksum({str(seed): binding for seed, binding in heads.items()}),
            'checkpoint manifest quota bindings differ')
    for seed, binding in heads.items():
        require(type(seed) is int and type(binding.get('seed')) is int
                and binding['seed'] == seed and m3.is_sha(binding.get('head_sha256')),
                f'invalid quota checkpoint binding: {seed}')
        file = binding['file']
        m3.check_receipt(out, file, out / file['path'])
    m3.check_receipt(out, receipt, path)
    return heads, receipt


def _verify_rows(policy, rows, case, job, binding, weight, head, initial_state):
    scenario, _, method = job
    key = '/'.join(map(str, job))
    device = 'cpu' if weight is None else 'cuda:0'
    require(isinstance(rows, list) and len(rows) == FRAMES, f'horizon differs: {key}')
    first_state = rows[0].get('state_hash')
    require(m3.is_sha(first_state) and (initial_state is None or first_state == initial_state),
            f'first-frame state differs across methods: {key}')
    state = first_state
    for frame, (row, digest) in enumerate(zip(rows, case.hashes, strict=True)):
        require((row.get('scenario'), row.get('seed'), row.get('method'), row.get('frame'))
                == (case.scenario, case.seed, method, frame)
                and type(row['seed']) is int and type(row['frame']) is int
                and row.get('load_scenario') == scenario and row.get('arm') == 'legacy'
                and all(type(row.get(name)) is int and row[name] == value
                        for name, value in binding.items())
                and row.get('compute_device') == device and row.get('exogenous_hash') == digest,
                f'frame identity, input or device differs: {key}/{frame}')
        require(row.get('state_hash') == state and m3.is_sha(row.get('after_state_hash')),
                f'committed state chain differs: {key}/{frame}')
        state = row['after_state_hash']
    policy.verify(rows, case, method, weight, formal=True,
                  head_sha256=None if head is None else head['head_sha256'])
    require(all(type(row['online_updates']) is int and row['online_updates'] in (0, 1)
                for row in rows)
            and sum(row['online_updates'] for row in rows) == (0 if weight is None else 57),
            f'formal update total differs: {key}')
    return first_state


def _trajectory(policy, train, p0, case, method, binding, weight, head_binding):
    seed = binding['model_seed']
    gpu = weight is not None
    if gpu:
        from torch import cuda

        cuda.synchronize(0)
        cuda.reset_peak_memory_stats(0)
    model = p0.bound_model(p0.M2, weight) if gpu else None
    head = train.load_head(seed) if head_binding is not None else None
    rows = policy.trajectory(case, method, model, binding['channel_seed'],
                             profile=False, head=head)
    hardware = ''
    if gpu:
        cuda.synchronize(0)
        hardware = (f' gpu={cuda.get_device_name(0)!r}'
                    f' peak_allocated_bytes={cuda.max_memory_allocated(0)}'
                    f' peak_reserved_bytes={cuda.max_memory_reserved(0)}')
    return rows, hardware


def _episode(scenario, replicate, digest, binding, weight, head_binding, identity, gate,
             progress_log, published=None):
    inputs = m3.module('phase3b_inputs')
    policy = m3.module('phase3b_policy')
    train = m3.module('phase3b_train')
    p0 = m3.module('p0_experiment')
    out = inputs.OUT
    case = _case(inputs, scenario, replicate, binding, digest)
    case.workloads.setflags(write=False)
    for entry in case.legacy_tape:
        for name in ('R_bs', 'R_sat', 'T_prop'):
            entry[name].setflags(write=False)
        entry['rng_state'][1].setflags(write=False)

    receipts = {}
    initial_state = None
    for method in METHODS:
        job = [scenario, replicate, method]
        key = f'{scenario}/{replicate}/{method}'
        started = perf_counter()
        try:
            path = m3.contained(out, inputs.chunk(*job))
            method_weight = None if method == p0.C else weight
            head = head_binding if method in NEW else None
            metadata = dict(job=job, binding=binding, identity=identity,
                            weight=method_weight, head=head)
            hardware = ''
            if published is not None or path.exists():
                if published is None:
                    receipt = m3.receipt(out, path)
                else:
                    receipt = published[key]
                    m3.check_receipt(out, receipt, path)
                document = m3.read_sealed(path)
                require(all(name in document and m3.checksum(document[name]) == m3.checksum(value)
                            for name, value in metadata.items()), f'stale chunk: {path}')
                m3.verify_gate(out, out, document['gate'])
                rows = document['records']
                status = 'RESUMED'
            else:
                _progress(f'START {key}', progress_log)
                rows, hardware = _trajectory(policy, train, p0, case, method, binding,
                                             method_weight, head)
                for row in rows:
                    require(all(name not in row or row[name] == value
                                for name, value in binding.items())
                            and row.get('load_scenario', scenario) == scenario,
                            f'policy row binding differs: {key}')
                    row.update(binding, load_scenario=scenario)
                rows = p0.policy._archive_comparison_value(rows)
                status = 'DONE'

            initial_state = _verify_rows(policy, rows, case, job, binding, method_weight,
                                         head, initial_state)
            if status == 'DONE':
                receipt = m3.seal(out, path, dict(**metadata, gate=gate, records=rows))
            receipts[key] = receipt
            _progress(f'{status} {key} {perf_counter() - started:.1f}s{hardware}', progress_log)
        except Exception as exc:
            message = f'{key} after {perf_counter() - started:.1f}s'
            _progress(f'FAILED {message} {exc}', progress_log)
            raise RuntimeError(message) from exc
    return receipts


def _run(inputs, workers):
    out = inputs.OUT
    payload, protocol_sha = _read_protocol(out)
    protocol = json.loads(payload)
    require(isinstance(protocol, dict), 'frozen protocol must be an object')
    sources = protocol.get('runtime_sources')
    _verify_sources(inputs.ROOT, sources)
    policy = m3.module('phase3b_policy')
    train = m3.module('phase3b_train')
    p0 = m3.module('p0_experiment')
    jobs, episodes, bindings, weights, hashes = _preflight(inputs, policy, protocol)
    heads, manifest = _checkpoints(out, train, protocol_sha, protocol['weights'])
    identity = m3.checksum(dict(protocol_sha256=protocol_sha, protocol=protocol,
                                checkpoint_manifest=manifest,
                                checkpoints={str(seed): head for seed, head in heads.items()}))
    keys = [f'{s}/{r}/{method}' for s, r, method in jobs]
    episode_args = []
    for s, r in episodes:
        seed = bindings[r]['model_seed']
        episode_args.append((s, r, hashes[f'{s}/{r}'], bindings[r], weights[seed],
                             heads[seed], identity))

    science_path = m3.contained(out, out / 'science.json')
    if science_path.exists():
        science = m3.read_sealed(science_path)
        require(science.get('identity') == identity and isinstance(science.get('chunks'), dict)
                and set(science['chunks']) == set(keys), 'published science differs')
        m3.verify_gate(out, out, science['gate'])
        for args in episode_args:
            _episode(*args, None, None, published=science['chunks'])
        _progress(f'VERIFIED {science_path}')
        return science

    invocation = out / 'invocations' / uuid4().hex
    gate = m3.run_gate(inputs.ROOT, out, invocation)
    gate_log = m3.verify_gate(out, out, gate)
    progress_log = m3.target(out, invocation / 'progress.log')
    with progress_log.open('x', encoding='utf-8'):
        pass
    _progress(f'GATE {gate_log}', progress_log)
    _progress(f'PHASE 3B {identity} {JOB_COUNT} jobs with {workers} workers', progress_log)

    receipts, failures = {}, []
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('spawn'),
                             initializer=p0.init_worker, initargs=(str(gate_log),)) as pool:
        futures = {pool.submit(_episode, *args, gate, progress_log): f'{args[0]}/{args[1]}'
                   for args in episode_args}
        for future in as_completed(futures):
            episode = futures[future]
            try:
                receipts.update(future.result())
                _progress(f'PROGRESS {len(receipts)}/{JOB_COUNT} {episode}', progress_log)
            except Exception:
                failures.append(episode)
                _progress(f'FAILED {episode}\n{traceback.format_exc().rstrip()}', progress_log)
    require(not failures and set(receipts) == set(keys),
            f'incomplete Phase 3B matrix, failed episodes {failures}, see {progress_log}')

    _verify_sources(inputs.ROOT, sources)
    require(_read_protocol(out)[1] == protocol_sha, 'frozen protocol changed during execution')
    require(m3.checksum(policy.weights()) == m3.checksum(weights),
            'M2 weight bindings changed during execution')
    require(_checkpoints(out, train, protocol_sha, protocol['weights']) == (heads, manifest),
            'quota checkpoint bindings changed during execution')
    m3.verify_gate(out, out, gate)
    science = dict(identity=identity, gate=gate, chunks={key: receipts[key] for key in keys})
    m3.seal(out, science_path, science)
    _progress(f'SEALED {science_path}', progress_log)
    return science


def run(workers):
    m3.gpu_environment()
    inputs = m3.module('phase3b_inputs')
    root, out = inputs.ROOT, inputs.OUT
    require(Path.cwd() == root and root == m3.SOURCE and out.is_dir()
            and out == out.resolve() and root in out.parents and 1 <= workers <= 20,
            'invalid project root, frozen output directory or worker count')
    with m3.target(out, out / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _run(inputs, workers)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=20)
    args = parser.parse_args(argv)
    started = perf_counter()
    try:
        science = run(args.workers)
    except Exception as exc:
        _progress(f'FAILED Phase 3B after {perf_counter() - started:.1f}s {exc}')
        raise
    completed = len(science['chunks'])
    _progress(f'DONE Phase 3B {completed}/{JOB_COUNT} {perf_counter() - started:.1f}s')
    return science


if __name__ == '__main__':
    main()
