"""Run the frozen Phase 3C matrix and publish sealed trajectories and snapshots."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import json
import multiprocessing
import os
from pathlib import Path
from time import perf_counter
import traceback
from uuid import uuid4

from analysis import run_v2_milestone3_realistic as m3
from analysis.phase3a_run import _case, _progress, _read_protocol
from analysis.phase3b_run import _verify_rows
from analysis.run_v2_milestone3_realistic import require


OUTPUT_RELATIVE = Path('results/v2_physical_scaling_20261205/phase3c_online_quota_5seed')
REPLICATES = range(10)
JOB_COUNT = 1280
METHODS = (
    'Baseline', 'MultiScale', 'Global_QSum', 'Gated_DropDuplicate', 'C_trueDPP_b16',
    'Global_K4', 'Station_K4', 'Uniform_K0', 'Station_K0', 'Station_K0_SD',
    'Station_K0_Anchor', 'Station_K0_AnchorSD', 'Station_QSum', 'Station_QSum_SD',
    'Station_QSum_Anchor', 'Station_QSum_AnchorSD',
)
C = METHODS[4]
FACTOR = METHODS[8:]
HEAD = (METHODS[2], METHODS[6], *FACTOR)
SD = FACTOR[1::2]
ANCHOR = FACTOR[2:4] + FACTOR[6:]
RUN_SOURCES = {f'analysis/phase3c_{name}.py' for name in ('inputs', 'policy', 'run', 'verify')}


def _key(job):
    return '/'.join(map(str, job))


def _protocol(inputs, *, all_cases=False):
    root, out = inputs.ROOT, inputs.OUT
    require(root == m3.SOURCE and out == root / OUTPUT_RELATIVE
            and out.is_dir() and out.resolve() == out, 'invalid Phase 3C output root')
    payload, digest = _read_protocol(out)
    protocol = json.loads(payload)
    require(isinstance(protocol, dict), 'frozen protocol must be an object')
    sources = protocol.get('runtime_sources')
    require(isinstance(sources, dict) and RUN_SOURCES <= sources.keys(),
            'frozen protocol is missing Phase 3C runtime sources')
    for name, sha in sources.items():
        path = root / name
        require(path.is_relative_to(root) and path.relative_to(root).as_posix() == name
                and m3.is_sha(sha) and m3.receipt(root, path)['sha256'] == sha,
                f'frozen runtime source differs: {name}')

    scenarios = m3.module('phase3a_inputs').SCENARIOS
    require(tuple(inputs.SCENARIOS) == scenarios and tuple(inputs.METHODS) == METHODS,
            'frozen Phase 3C methods or scenarios differ')
    episodes = [(s, r) for s in scenarios for r in REPLICATES]
    jobs = [[s, r, method] for s, r in episodes for method in METHODS]
    require(len(episodes) == 80 and len(jobs) == len({_key(job) for job in jobs}) == JOB_COUNT
            and m3.checksum(protocol.get('jobs')) == m3.checksum(jobs)
            == m3.checksum([list(job) for job in inputs.jobs()]), 'frozen 1280-job order differs')

    bindings = []
    for r in REPLICATES:
        seed = m3.SEEDS[r % len(m3.SEEDS)]
        expected = dict(replicate_id=r, model_seed=seed, policy_seed=seed,
                        workload_seed=43000 + r, channel_seed=33000 + r)
        binding = inputs.binding(r)
        require(m3.checksum(binding) == m3.checksum(expected), f'replicate binding differs: {r}')
        bindings.append(binding)
    require(m3.checksum(protocol.get('bindings')) == m3.checksum(bindings),
            'frozen replicate bindings differ')

    weights = m3.module('phase3b_policy').weights()
    heads = m3.module('phase3b_train').checkpoints()
    for name, values in (('weights', weights), ('heads', heads)):
        require(set(values) == set(m3.SEEDS) and m3.checksum(protocol.get(name))
                == m3.checksum({str(seed): value for seed, value in values.items()}),
                f'frozen {name} bindings differ')
    hashes = protocol.get('input_hashes')
    require(isinstance(hashes, dict) and set(hashes) == {_key(episode) for episode in episodes}
            and all(map(m3.is_sha, hashes.values())), 'frozen input hash product differs')
    if all_cases:
        for s, r in episodes:
            _case(inputs, s, r, bindings[r], hashes[_key((s, r))])
    identity = m3.checksum(dict(protocol_sha256=digest, protocol=protocol))
    return dict(identity=identity, episodes=episodes, jobs=jobs, bindings=bindings,
                weights=weights, heads=heads, hashes=hashes)


def _metadata(frozen, job):
    _, r, method = job
    binding = frozen['bindings'][r]
    seed = binding['model_seed']
    return dict(job=list(job), binding=binding, identity=frozen['identity'],
                weight=None if method == C else frozen['weights'][seed],
                head=frozen['heads'][seed] if method in HEAD else None)


def _head_sha(metadata):
    head = metadata['head']
    return None if head is None else head['head_sha256']


def _snapshot_path(inputs, job):
    s, r, method = job
    path = inputs.snapshot_path(*job)
    require(path == inputs.OUT / 'snapshots' / s / f'rep{r}' / f'{method}.pt',
            f'snapshot path differs: {_key(job)}')
    return m3.contained(inputs.OUT, path)


def _replace_snapshot(source, destination):
    require(not destination.exists(), f'snapshot destination already exists: {destination}')
    os.replace(source, destination)
    fd = os.open(destination.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _preserve_orphan(out, path, invocation, metadata, gate, progress_log):
    if not path.exists():
        return
    original = m3.receipt(out, path)
    orphan = m3.target(out, path.with_name(f'.{path.name}.{invocation.name}.orphan'))
    evidence = invocation / 'orphan_snapshots' / path.relative_to(out).with_suffix('.json')
    retained = dict(original, path=orphan.relative_to(out).as_posix())
    m3.seal(out, evidence, dict(metadata, recovery_gate=gate, original=original, retained=retained))
    _replace_snapshot(path, orphan)
    _progress(f'ORPHAN {original["path"]} preserved at {retained["path"]}', progress_log)


def _save_snapshot(out, path, states, invocation):
    import torch

    # Attempt-specific names retain interrupted writes alongside their job and gate log.
    pending = m3.target(out, path.with_name(f'.{path.name}.{invocation.name}.pending'))
    with pending.open('xb') as stream:
        torch.save(states, stream)
        stream.flush()
        os.fsync(stream.fileno())
    _replace_snapshot(pending, path)
    return m3.receipt(out, path)


def _check_rows(verifier, rows, case, metadata, initial_state):
    job, weight = metadata['job'], metadata['weight']
    first = _verify_rows(verifier, rows, case, job, metadata['binding'], weight,
                         metadata['head'], initial_state)
    require(weight is None or rows[0].get('initial_parameter_sha256') == weight['tensor_sha256'],
            f'initial backbone differs: {_key(job)}')
    require(rows[0]['head_before'] == _head_sha(metadata), f'initial quota head differs: {_key(job)}')
    return first


def _read_chunk(inputs, verifier, path, metadata, case, receipt, initial_state=None,
                *, snapshots=False):
    out, job = inputs.OUT, metadata['job']
    method, weight, head_sha = job[-1], metadata['weight'], _head_sha(metadata)
    if receipt is None:
        receipt = m3.receipt(out, path)
    else:
        m3.check_receipt(out, receipt, path)
    doc = m3.read_sealed(path)
    require(all(key in doc and m3.checksum(doc[key]) == m3.checksum(value)
                for key, value in metadata.items()), f'stale or mismatched chunk: {path}')
    m3.verify_gate(out, out, doc['gate'])
    rows = doc['records']
    _check_rows(verifier, rows, case, metadata, initial_state)

    states = None
    if method == C:
        require(doc['snapshot'] is None, f'unexpected control snapshot: {path}')
    else:
        snapshot = m3.check_receipt(out, doc['snapshot'], _snapshot_path(inputs, job))
        if snapshots:
            import torch

            states = torch.load(snapshot, map_location='cpu', weights_only=True)
            require(isinstance(states, dict), f'invalid snapshot dictionary: {snapshot}')
    if snapshots:
        verifier.verify_snapshots({} if method == C else states, rows, method, weight,
                                  head_sha256=head_sha)
    return doc, states, receipt


def _science(inputs, frozen, supplied=None):
    out = inputs.OUT
    science = m3.read_sealed(m3.contained(out, out / 'science.json'))
    require(science.get('identity') == frozen['identity'] and isinstance(science.get('chunks'), dict)
            and set(science['chunks']) == {_key(job) for job in frozen['jobs']}
            and all(isinstance(receipt, dict) for receipt in science['chunks'].values()),
            'published Phase 3C science differs')
    if supplied is not None:
        require(m3.checksum(supplied) == m3.checksum(science), 'supplied science differs from publication')
    m3.verify_gate(out, out, science['gate'])
    return science


def load_science():
    """Validate the frozen protocol and every published trajectory receipt."""
    inputs = m3.module('phase3c_inputs')
    frozen = _protocol(inputs, all_cases=True)
    science = _science(inputs, frozen)
    for job in frozen['jobs']:
        m3.check_receipt(inputs.OUT, science['chunks'][_key(job)], inputs.chunk(*job))
    return science


def load_job(job, science, *, snapshots=False):
    """Return the verified trajectory and, on request, its verified CPU states."""
    inputs = m3.module('phase3c_inputs')
    frozen = _protocol(inputs)
    s, r, method = job
    require(type(r) is int and [s, r, method] in frozen['jobs'], f'unknown Phase 3C job: {job}')
    require(isinstance(science, dict), 'missing Phase 3C science publication')
    published = _science(inputs, frozen, science)
    metadata = _metadata(frozen, job)
    case = _case(inputs, s, r, metadata['binding'], frozen['hashes'][_key((s, r))])
    verifier = m3.module('phase3c_verify')
    doc, states, _ = _read_chunk(inputs, verifier, inputs.chunk(*job), metadata, case,
                                 published['chunks'][_key(job)], snapshots=snapshots)
    return doc, states


def _run_job(inputs, verifier, case, path, metadata, gate, progress_log, initial_state):
    from torch import cuda

    policy = m3.module('phase3c_policy')
    p0 = m3.module('p0_experiment')
    job, weight, binding = (metadata[key] for key in ('job', 'weight', 'binding'))
    scenario, _, method = job
    out, invocation = inputs.OUT, progress_log.parent
    states = {}
    model = head = snapshot = None
    hardware = ''
    if weight is not None:
        snapshot = _snapshot_path(inputs, job)
        _preserve_orphan(out, snapshot, invocation, metadata, gate, progress_log)
        cuda.synchronize(0)
        cuda.reset_peak_memory_stats(0)
        model = p0.bound_model(p0.M2, weight)
    if metadata['head'] is not None:
        head = m3.module('phase3b_train').load_head(binding['model_seed'])
    rows = policy.trajectory(case, method, model, binding['channel_seed'], profile=False,
                             head=head, snapshots=states)
    if weight is not None:
        cuda.synchronize(0)
        hardware = (f' gpu={cuda.get_device_name(0)!r}'
                    f' peak_allocated_bytes={cuda.max_memory_allocated(0)}'
                    f' peak_reserved_bytes={cuda.max_memory_reserved(0)}')
    for row in rows:
        require(all(name not in row or row[name] == value for name, value in binding.items())
                and row.get('load_scenario', scenario) == scenario, f'policy row binding differs: {job}')
        row.update(binding, load_scenario=scenario)
    rows = p0.policy._archive_comparison_value(rows)
    first_state = _check_rows(verifier, rows, case, metadata, initial_state)
    verifier.verify_snapshots(states, rows, method, weight, head_sha256=_head_sha(metadata))
    snapshot_receipt = None if snapshot is None else _save_snapshot(out, snapshot, states, invocation)
    receipt = m3.seal(out, path, dict(metadata, gate=gate, records=rows, snapshot=snapshot_receipt))
    return receipt, first_state, hardware


def _episode(episode, frozen, gate=None, progress_log=None, *, published=None):
    inputs = m3.module('phase3c_inputs')
    verifier = m3.module('phase3c_verify')
    out = inputs.OUT
    s, r = episode
    case = _case(inputs, s, r, frozen['bindings'][r], frozen['hashes'][_key(episode)])
    case.workloads.setflags(write=False)
    for entry in case.legacy_tape:
        for name in ('R_bs', 'R_sat', 'T_prop'):
            entry[name].setflags(write=False)
        entry['rng_state'][1].setflags(write=False)

    receipts, initial_state = {}, None
    for method in METHODS:
        job = (s, r, method)
        key, started = _key(job), perf_counter()
        try:
            path = m3.contained(out, inputs.chunk(*job))
            metadata = _metadata(frozen, job)
            hardware = ''
            if published is not None or path.exists():
                expected = None if published is None else published[key]
                doc, states, receipt = _read_chunk(inputs, verifier, path, metadata, case, expected,
                                                   initial_state, snapshots=published is None)
                initial_state = doc['records'][0]['state_hash']
                del doc, states
                status = 'RESUMED'
            else:
                _progress(f'START {key}', progress_log)
                receipt, initial_state, hardware = _run_job(inputs, verifier, case, path, metadata,
                                                              gate, progress_log, initial_state)
                status = 'DONE'
            receipts[key] = receipt
            _progress(f'{status} {key} {perf_counter() - started:.1f}s{hardware}', progress_log)
        except Exception as exc:
            message = f'{key} after {perf_counter() - started:.1f}s'
            _progress(f'FAILED {message} {exc}', progress_log)
            raise RuntimeError(message) from exc
    return receipts


def _run(inputs, workers):
    out = inputs.OUT
    frozen = _protocol(inputs, all_cases=True)
    science_path = m3.contained(out, out / 'science.json')
    if science_path.exists():
        science = _science(inputs, frozen)
        for episode in frozen['episodes']:
            _episode(episode, frozen, published=science['chunks'])
        _progress(f'VERIFIED {science_path}')
        return science

    invocation = out / 'invocations' / uuid4().hex
    gate = m3.run_gate(inputs.ROOT, out, invocation)
    gate_log = m3.verify_gate(out, out, gate)
    progress_log = m3.target(out, invocation / 'progress.log')
    with progress_log.open('x', encoding='utf-8'):
        pass
    identity = frozen['identity']
    _progress(f'GATE {gate_log}', progress_log)
    _progress(f'PHASE 3C {identity} {JOB_COUNT} jobs with {workers} workers', progress_log)

    p0 = m3.module('p0_experiment')
    receipts, failures = {}, []
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('spawn'),
                             initializer=p0.init_worker, initargs=(str(gate_log),)) as pool:
        futures = {pool.submit(_episode, episode, frozen, gate, progress_log): _key(episode)
                   for episode in frozen['episodes']}
        for future in as_completed(futures):
            episode = futures[future]
            try:
                receipts.update(future.result())
                _progress(f'PROGRESS {len(receipts)}/{JOB_COUNT} {episode}', progress_log)
            except Exception:
                failures.append(episode)
                _progress(f'FAILED {episode}\n{traceback.format_exc().rstrip()}', progress_log)
    keys = [_key(job) for job in frozen['jobs']]
    require(not failures and set(receipts) == set(keys),
            f'incomplete Phase 3C matrix, failed episodes {failures}, see {progress_log}')

    require(_protocol(inputs)['identity'] == identity, 'frozen protocol changed during execution')
    m3.verify_gate(out, out, gate)
    science = dict(identity=identity, gate=gate, chunks={key: receipts[key] for key in keys})
    m3.seal(out, science_path, science)
    _progress(f'SEALED {science_path}', progress_log)
    return science


def run(workers=20):
    m3.gpu_environment()
    inputs = m3.module('phase3c_inputs')
    root, out = inputs.ROOT, inputs.OUT
    require(Path.cwd() == root == m3.SOURCE and out == root / OUTPUT_RELATIVE
            and out.is_dir() and out.resolve() == out and type(workers) is int and 1 <= workers <= 20,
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
        _progress(f'FAILED Phase 3C after {perf_counter() - started:.1f}s {exc}')
        raise
    _progress(f'DONE Phase 3C {len(science["chunks"])}/{JOB_COUNT} {perf_counter() - started:.1f}s')
    return science


if __name__ == '__main__':
    main()
