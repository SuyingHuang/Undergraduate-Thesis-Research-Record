"""Run the frozen Phase 3A matrix with a pinned GPU gate and sealed chunks."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import re
from time import perf_counter
import traceback
from uuid import uuid4

from analysis import run_v2_milestone3_realistic as m3
from analysis.run_v2_milestone3_realistic import require


FRAMES = 512
REPLICATES = range(10)
JOB_COUNT = 480
RUN_SOURCES = {
    'analysis/phase3a_inputs.py',
    'analysis/phase3a_policy.py',
    'analysis/phase3a_run.py',
}


def _read_protocol(out):
    path = m3.contained(out, out / 'protocol.json')
    sidecar = m3.contained(out, out / 'protocol.sha256')
    match = re.fullmatch(r'([0-9a-f]{64}) [ *]([^\n]+)\n?',
                         sidecar.read_text(encoding='utf-8'))
    require(match is not None and Path(match[2]).name == path.name,
            f'invalid sha256sum record: {sidecar}')
    payload = path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    require(digest == match[1], f'frozen protocol SHA-256 differs: {path}')
    return payload, digest


def _verify_sources(root, sources):
    require(isinstance(sources, dict) and RUN_SOURCES <= sources.keys(),
            'frozen runtime snapshot must include the three Phase 3A modules')
    for name, digest in sources.items():
        path = root / name
        require(path.is_relative_to(root) and path.relative_to(root).as_posix() == name
                and m3.is_sha(digest) and m3.receipt(root, path)['sha256'] == digest,
                f'frozen runtime source differs: {name}')


def _case(inputs, scenario, replicate, binding, digest):
    key = f'{scenario}/{replicate}'
    case = inputs.case_for(scenario, replicate)
    require(case.scenario == 'S1' and case.seed == binding['policy_seed']
            and (case.cfg.channel_backend, case.cfg.sim_frames, case.cfg.I, case.cfg.J)
            == ('legacy', FRAMES, 3, 10)
            and case.workloads.shape == (FRAMES, 3, 10)
            and case.legacy_tape is not None and len(case.legacy_tape) == FRAMES
            and case.pass_mask is None and len(case.hashes) == FRAMES
            and all(m3.is_sha(value) for value in case.hashes)
            and m3.checksum(list(case.hashes)) == digest,
            f'frozen case differs: {key}')
    return case


def _preflight(inputs, policy, protocol):
    jobs = [[s, r, m] for s in inputs.SCENARIOS for r in REPLICATES
            for m in inputs.METHODS]
    require(len(jobs) == len({tuple(job) for job in jobs}) == JOB_COUNT
            and jobs == [list(job) for job in inputs.jobs()]
            and m3.checksum(protocol.get('jobs')) == m3.checksum(jobs),
            'frozen 480-job order differs')

    weights = policy.weights()
    require(set(weights) == set(m3.SEEDS)
            and m3.checksum(protocol.get('weights')) ==
            m3.checksum({str(seed): weight for seed, weight in weights.items()}),
            'frozen HierAttn weight bindings differ')
    episodes = [(s, r) for s in inputs.SCENARIOS for r in REPLICATES]
    hashes = protocol.get('input_hashes')
    require(isinstance(hashes, dict) and set(hashes) == {f'{s}/{r}' for s, r in episodes},
            'frozen input hash product differs')
    for scenario, replicate in episodes:
        _case(inputs, scenario, replicate, inputs.binding(replicate),
              hashes[f'{scenario}/{replicate}'])
    return jobs, episodes, weights, hashes


def _progress(message, log=None):
    timestamp = datetime.now(timezone.utc).isoformat(timespec='seconds')
    line = f'{timestamp} {message}'
    if log is not None:
        with log.open('a', encoding='utf-8') as stream:
            stream.write(line + '\n')
    print(line, flush=True)


def _verify_rows(policy, rows, case, job, binding, weight, initial_state):
    scenario, _, method = job
    key = '/'.join(map(str, job))
    device = 'cpu' if weight is None else 'cuda:0'
    require(isinstance(rows, list) and len(rows) == FRAMES, f'horizon differs: {key}')
    first_state = rows[0]['state_hash']
    require(m3.is_sha(first_state) and (initial_state is None or first_state == initial_state),
            f'first-frame state differs across methods: {key}')
    state = first_state
    for frame, (row, digest) in enumerate(zip(rows, case.hashes, strict=True)):
        require((row.get('scenario'), row.get('seed'), row.get('method'), row.get('frame'))
                == (case.scenario, case.seed, method, frame)
                and type(row['seed']) is int and type(row['frame']) is int
                and row.get('load_scenario') == scenario
                and all(type(row.get(name)) is int and row[name] == value
                        for name, value in binding.items())
                and row.get('compute_device') == device and row.get('exogenous_hash') == digest,
                f'frame identity, input or device differs: {key}/{frame}')
        require(row.get('state_hash') == state and m3.is_sha(row.get('after_state_hash')),
                f'committed state chain differs: {key}/{frame}')
        state = row['after_state_hash']
    policy.verify(rows, case, method, weight, formal=True)
    return first_state


def _episode(scenario, replicate, digest, weights, identity, gate, progress_log,
             published=None):
    inputs = m3.module('phase3a_inputs')
    policy = m3.module('phase3a_policy')
    p0 = m3.module('p0_experiment')
    out = inputs.OUT
    binding = inputs.binding(replicate)
    case = _case(inputs, scenario, replicate, binding, digest)
    case.workloads.setflags(write=False)
    for entry in case.legacy_tape:
        for name in ('R_bs', 'R_sat', 'T_prop'):
            entry[name].setflags(write=False)
        entry['rng_state'][1].setflags(write=False)

    receipts = {}
    initial_state = None
    for method in inputs.METHODS:
        job = [scenario, replicate, method]
        key = f'{scenario}/{replicate}/{method}'
        path = m3.contained(out, inputs.chunk(*job))
        weight = None if method == p0.C else weights[binding['model_seed']]
        metadata = dict(job=job, binding=binding, identity=identity, weight=weight)
        started = perf_counter()
        try:
            if published is not None or path.exists():
                receipt = m3.receipt(out, path)
                if published is not None:
                    require(receipt == published[key], f'published receipt differs: {path}')
                document = m3.read_sealed(path)
                require(all(name in document and m3.checksum(document[name]) == m3.checksum(value)
                            for name, value in metadata.items()), f'stale chunk: {path}')
                m3.verify_gate(out, out, document['gate'])
                rows = document['records']
                status = 'RESUMED'
            else:
                _progress(f'START {key}', progress_log)
                model = None if weight is None else p0.bound_model(p0.M2, weight)
                rows = policy.trajectory(case, method, model, binding['channel_seed'], profile=False)
                del model
                for row in rows:
                    require(all(name not in row or row[name] == value
                                for name, value in binding.items())
                            and row.get('load_scenario', scenario) == scenario,
                            f'policy row binding differs: {key}')
                    row.update(binding, load_scenario=scenario)
                rows = p0.policy._archive_comparison_value(rows)
                status = 'DONE'

            initial_state = _verify_rows(policy, rows, case, job, binding, weight, initial_state)
            if status == 'DONE':
                receipt = m3.seal(out, path, dict(**metadata, gate=gate, records=rows))
            receipts[key] = receipt
            _progress(f'{status} {key} {perf_counter() - started:.1f}s', progress_log)
        except Exception as exc:
            raise RuntimeError(f'{key} failed after {perf_counter() - started:.1f}s') from exc
    return receipts


def _run(inputs, workers):
    out = inputs.OUT
    payload, protocol_sha = _read_protocol(out)
    protocol = json.loads(payload)
    require(isinstance(protocol, dict), 'frozen protocol must be an object')
    sources = protocol.get('runtime_sources')
    _verify_sources(inputs.ROOT, sources)
    policy = m3.module('phase3a_policy')
    p0 = m3.module('p0_experiment')
    jobs, episodes, weights, hashes = _preflight(inputs, policy, protocol)
    identity = m3.checksum(dict(protocol_sha256=protocol_sha, protocol=protocol))
    keys = [f'{s}/{r}/{m}' for s, r, m in jobs]
    science_path = m3.contained(out, out / 'science.json')
    if science_path.exists():
        science = m3.read_sealed(science_path)
        require(science.get('identity') == identity and isinstance(science.get('chunks'), dict)
                and set(science['chunks']) == set(keys), 'published science differs')
        m3.verify_gate(out, out, science['gate'])
        for scenario, replicate in episodes:
            _episode(scenario, replicate, hashes[f'{scenario}/{replicate}'], weights,
                     identity, None, None, published=science['chunks'])
        _progress(f'VERIFIED {science_path}')
        return science

    invocation = out / 'invocations' / uuid4().hex
    gate = m3.run_gate(inputs.ROOT, out, invocation)
    gate_log = m3.verify_gate(out, out, gate)
    progress_log = m3.target(out, invocation / 'progress.log')
    with progress_log.open('x', encoding='utf-8'):
        pass
    _progress(f'GATE {gate_log}', progress_log)
    _progress(f'PHASE 3A {identity} {JOB_COUNT} jobs with {workers} workers', progress_log)

    receipts, failures = {}, []
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('spawn'),
                             initializer=p0.init_worker, initargs=(str(gate_log),)) as pool:
        futures = {
            pool.submit(_episode, s, r, hashes[f'{s}/{r}'], weights, identity, gate, progress_log):
                f'{s}/{r}' for s, r in episodes
        }
        for future in as_completed(futures):
            episode = futures[future]
            try:
                receipts.update(future.result())
                _progress(f'PROGRESS {len(receipts)}/{JOB_COUNT} {episode}', progress_log)
            except Exception:
                failures.append(episode)
                _progress(f'FAILED {episode}\n{traceback.format_exc().rstrip()}', progress_log)
    require(not failures and set(receipts) == set(keys),
            f'incomplete Phase 3A matrix, failed episodes {failures}, see {progress_log}')

    _verify_sources(inputs.ROOT, sources)
    require(_read_protocol(out)[1] == protocol_sha, 'frozen protocol changed during execution')
    require(m3.checksum(policy.weights()) == m3.checksum(weights),
            'weight bindings changed during execution')
    m3.verify_gate(out, out, gate)
    science = dict(identity=identity, gate=gate, chunks={key: receipts[key] for key in keys})
    m3.seal(out, science_path, science)
    _progress(f'SEALED {science_path}', progress_log)
    return science


def run(workers):
    m3.gpu_environment()
    inputs = m3.module('phase3a_inputs')
    root, out = inputs.ROOT, inputs.OUT
    require(Path.cwd() == root and root == m3.SOURCE and out.is_dir()
            and out == out.resolve() and root in out.parents and 1 <= workers <= 20,
            'invalid project root, frozen output directory or worker count')
    with m3.target(out, out / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _run(inputs, workers)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=16)
    return run(parser.parse_args(argv).workers)


if __name__ == '__main__':
    main()
