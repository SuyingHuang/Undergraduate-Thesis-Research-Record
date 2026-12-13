"""Profile the Phase 3B S1/legacy prefixes on the pinned host, one job at a time."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import resource
import subprocess
import sys
import time
import traceback
from itertools import count
from pathlib import Path
from statistics import fmean
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

from analysis import phase2_latency as phase2
from analysis import phase3a_latency as phase3a
from analysis import run_v2_milestone3_realistic as m3
from analysis.phase3a_latency import C, FORMAL_FRAMES, MEASURED_RANGE, PREFIX_FRAMES, REPLICATE
from analysis.phase3a_run import _read_protocol

SCHEMA = 'phase3b-serial-latency-v1'
QUOTA_CLOCKS = ('quota_head_ms', 'quota_decode_ms')
COMPONENTS = (*phase3a.COMPONENTS, *QUOTA_CLOCKS)
MEMORY_COLUMNS = ('cuda_peak_allocated_bytes', 'cuda_peak_reserved_bytes')
EXTRA_BINDING = ('load_scenario', 'replicate_id', 'model_seed', 'workload_seed', 'channel_seed')
ARTIFACTS = {'frames': 'latency_frames.csv', 'profile': 'latency_profile.csv'}


def _frozen(inputs):
    root = inputs.OUT
    payload, protocol_sha = _read_protocol(root)
    protocol = json.loads(payload)
    sources = protocol['runtime_sources']
    m3.require(isinstance(sources, dict) and sources, 'missing frozen runtime sources')
    for name, digest in sources.items():
        source = inputs.ROOT / name
        m3.require(m3.is_sha(digest) and m3.receipt(inputs.ROOT, source)['sha256'] == digest,
                   f'frozen runtime source differs: {name}')

    science_path = root / 'science.json'
    science_ref = m3.receipt(root, science_path)
    science = m3.read_sealed(science_path)
    m3.check_receipt(root, science_ref, science_path)
    m3.product(science['chunks'], map(phase3a._job_key, inputs.jobs()), 'Phase 3B science chunks')
    m3.verify_gate(root, root, science['gate'])

    manifest_path = root / 'checkpoint_manifest.json'
    manifest_ref = m3.receipt(root, manifest_path)
    manifest = m3.read_sealed(manifest_path)
    m3.check_receipt(root, manifest_ref, manifest_path)
    m3.require(manifest['protocol_sha256'] == protocol_sha, 'quota manifest protocol differs')
    m3.verify_gate(root, root, manifest['gate'])
    m3.product(manifest['checkpoints'], protocol['weights'], 'quota checkpoint seeds')
    for seed, head in manifest['checkpoints'].items():
        m3.require(type(head['seed']) is int and str(head['seed']) == seed
                   and m3.is_sha(head['head_sha256']), f'invalid quota checkpoint binding: {seed}')
        m3.check_receipt(root, head['file'], root / head['file']['path'])

    evidence = dict(protocol_sha256=protocol_sha, science=science_ref, checkpoint_manifest=manifest_ref,
                    latency_source=m3.receipt(inputs.ROOT, Path(__file__).resolve()))
    return protocol, science, manifest, evidence


def _check_frozen(observed, expected):
    m3.require(all(value == expected[key] for key, value in observed.items()),
               'Phase 3B frozen inputs changed')


def _formal_rows(inputs, science, job, binding, weight, head):
    root = inputs.OUT
    path = inputs.chunk(*job)
    ref = science['chunks'][phase3a._job_key(job)]
    document = m3.read_sealed(m3.check_receipt(root, ref, path))
    header = dict(job=list(job), binding=binding, identity=science['identity'], weight=weight, head=head)
    m3.require(all(key in document and document[key] == value for key, value in header.items()),
               f'formal chunk binding differs: {job}')
    gate = document['gate']
    m3.verify_gate(root, root, gate)
    rows = document['records']
    m3.require(isinstance(rows, list) and len(rows) == FORMAL_FRAMES,
               f'formal frame count differs: {job}')
    for frame, row in enumerate(rows[:PREFIX_FRAMES]):
        m3.require(row.get('load_scenario') == job[0]
                   and all(type(row.get(key)) is int and row[key] == value
                           for key, value in binding.items()), f'formal frame binding differs: {job}/{frame}')
    m3.check_receipt(root, ref, path)
    return rows, ref, gate


def _compare_prefix(job, rows, formal, head_sha, step2):
    m3.require(len(rows) == PREFIX_FRAMES and len(formal) == FORMAL_FRAMES,
               f'invalid profile prefix length: {job}')
    if head_sha is not None:
        for records in (rows, formal):
            m3.require(records[0].get('initial_head_sha256') == head_sha
                       and records[-1].get('final_head_sha256') == head_sha,
                       f'quota head endpoints differ: {job}')
    for frame, (row, archived) in enumerate(zip(rows, formal[:PREFIX_FRAMES], strict=True)):
        if head_sha is not None:
            m3.require(row['quota']['head_sha256'] == head_sha,
                       f'profile quota head differs: {job}/{frame}')
        elif row.get('quota') is not None:
            raise ValueError(f'unexpected profile quota evidence: {job}/{frame}')
        last = frame == PREFIX_FRAMES - 1
        observed = m3.profile_projection(row, terminal_difference=last)
        expected = m3.profile_projection(archived)
        for key in (*EXTRA_BINDING, *QUOTA_CLOCKS):
            observed.pop(key, None)
            expected.pop(key, None)
        if last:
            observed.pop('final_head_sha256', None)
        difference = step2.first_difference(observed, expected)
        if difference is not None:
            raise step2.ParityError(job, frame, difference)


def _trajectory(adapter, case, method, model, channel_seed, head):
    from analysis import phase1_candidate_search as phase1
    from analysis import phase2_search
    from analysis import v2_milestone3_policy as policy

    play = policy._play
    timings = []
    if method in adapter.NEW:
        decoder = adapter.QuotaDecoder
        m3.require(issubclass(decoder, phase1.Phase1HybridSearchDecoder),
                   'quota decoder does not extend the Phase 1 decoder')
    elif method == 'Gated_DropDuplicate':
        decoder = phase2_search.Phase2Decoder
    else:
        decoder = phase1.Phase1HybridSearchDecoder

    def record_play(*args, **kwargs):
        # The active treatment's patches, including the commit wrapper, are in scope here.
        if method != C:
            recorder = phase3a._NeuralRecorder(decoder, method, policy)
            with recorder:
                rows = play(*args, **kwargs)
            timings.extend(recorder.flush())
            return rows

        commit = policy._commit

        def timed_commit(*args, **kwargs):
            start = time.perf_counter()
            result = commit(*args, **kwargs)
            timings.append({'commit_ms': (time.perf_counter() - start) * 1000.0})
            return result

        with patch.object(policy, '_commit', timed_commit):
            return play(*args, **kwargs)

    with patch.object(policy, '_play', record_play):
        rows = adapter.trajectory(case, method, model, channel_seed, profile=True, head=head)
    m3.require(len(rows) == len(timings) == PREFIX_FRAMES,
               f'profile frame or clock count differs: {method}')
    return rows, timings


def _frames(job, binding, rows, timings, quota_enabled):
    measured = phase3a._frames(job, binding, rows, timings)
    quota = []
    for frame, (row, clocks) in enumerate(zip(rows, timings, strict=True)):
        where = f'{phase3a._job_key(job)}/{frame}'
        values = dict.fromkeys(QUOTA_CLOCKS)
        if quota_enabled:
            head, decode = (phase3a._duration(row.get(key), f'{where}/{key}') for key in QUOTA_CLOCKS)
            m3.require(head <= row['decision_ms'] and decode <= clocks['first_batch_ms'],
                       f'quota clocks exceed their enclosing clocks: {where}')
            values.update(zip(QUOTA_CLOCKS, (head, decode), strict=True))
        else:
            m3.require(all(row.get(key) in (None, 0) for key in QUOTA_CLOCKS),
                       f'quota clock outside a quota method: {where}')
        quota.append(values)
    for item, values in zip(measured, quota[slice(*MEASURED_RANGE)], strict=True):
        item.update(values)
    return measured


def _profile_worker(inputs, request):
    root, core = inputs.OUT, request['core']
    step2 = phase2._step2()
    cpu, pid = core['cpu'], os.getpid()
    m3.require(os.sched_getaffinity(0) == {cpu}
               and os.sched_getaffinity(os.getppid()).isdisjoint(core['siblings'])
               and all(core[key] == value for key, value in step2.core_topology(cpu).items()),
               'child is outside the exclusive physical profile core')
    initial = m3.gpu_occupants()
    if initial:
        return dict(contention='pinned GPU occupied before CUDA initialization', gpu_initial=initial)
    hardware = m3.initialize_cuda(root, root, request['gate'])

    from torch import cuda

    from analysis import p0_experiment as p0
    from analysis import phase3b_policy as adapter
    from analysis import phase3b_train as train

    protocol, science, manifest, evidence = _frozen(inputs)
    _check_frozen(evidence, request)
    weights = adapter.weights()
    heads = train.checkpoints()
    m3.require({str(seed): weight for seed, weight in weights.items()} == protocol['weights']
               and {str(seed): head for seed, head in heads.items()} == manifest['checkpoints'],
               'loaded checkpoint bindings differ from the frozen protocol or manifest')
    binding = inputs.binding(REPLICATE)
    seed, channel_seed = binding['model_seed'], binding['channel_seed']
    frames, equivalence, memory, gpu, probes, method_cpu = {}, {}, {}, {}, {}, {}
    ticks0, usage0 = step2.cpu_ticks(), step2.cpu_usage(resource.RUSAGE_SELF)

    def snapshot(key, point):
        before = step2.cpu_usage(resource.RUSAGE_CHILDREN)
        entries = m3.gpu_occupants()
        probes.setdefault(key, {})[point] = step2.cpu_usage_seconds(
            before, step2.cpu_usage(resource.RUSAGE_CHILDREN))
        gpu.setdefault(key, {})[point] = entries
        if phase2._other_gpu_process(entries, pid):
            raise m3.ProfileContention(f'unexpected compute PID at {key}/{point}: {entries}')

    try:
        for job in phase3a._profile_jobs(inputs):
            scenario, replicate, method = job
            key = phase3a._job_key(job)
            device = 'cpu' if method == C else 'cuda:0'
            weight = None if method == C else weights[seed]
            head_ref = heads[seed] if method in adapter.NEW else None
            head_sha = head_ref['head_sha256'] if head_ref is not None else None
            formal, ref, chunk_gate = _formal_rows(inputs, science, job, binding, weight, head_ref)
            case = inputs.case_for(scenario, replicate, frames=PREFIX_FRAMES)
            m3.require(case.scenario == phase3a.PROTOCOL_SCENARIO
                       and case.cfg.channel_backend == 'legacy' and case.seed == binding['policy_seed'],
                       f'off-protocol profile case: {job}')
            model = None if weight is None else p0.bound_model(p0.M2, weight)
            head = None if head_ref is None else train.load_head(seed)
            usage = step2.cpu_usage(resource.RUSAGE_SELF)
            ticks = step2.cpu_ticks()
            snapshot(key, 'before')
            peaks = dict.fromkeys(MEMORY_COLUMNS)
            if device == 'cuda:0':
                cuda.synchronize(device)
                cuda.reset_peak_memory_stats(device)
                peaks.update(cuda_start_allocated_bytes=cuda.memory_allocated(device),
                             cuda_start_reserved_bytes=cuda.memory_reserved(device))
            rows, timings = _trajectory(adapter, case, method, model, channel_seed, head)
            if device == 'cuda:0':
                cuda.synchronize(device)
                peaks.update(cuda_peak_allocated_bytes=cuda.max_memory_allocated(device),
                             cuda_peak_reserved_bytes=cuda.max_memory_reserved(device))
            memory[key] = dict(compute_device=device, **peaks)
            snapshot(key, 'after')
            method_cpu[key] = dict(
                occupancy=step2.occupancy(ticks, step2.cpu_ticks(), core['online_siblings']),
                self_before=usage, self_after=step2.cpu_usage(resource.RUSAGE_SELF))
            m3.require(os.sched_getaffinity(0) == {cpu}, f'profile affinity drift: {job}')
            del model, head

            rows = m3.canonical(p0.policy._archive_comparison_value(rows))
            adapter.verify(rows, case, method, weight, formal=False, head_sha256=head_sha)
            m3.require(all(row['compute_device'] == device for row in rows), f'off-protocol device: {job}')
            _compare_prefix(job, rows, formal, head_sha, step2)
            frames[key] = _frames(job, binding, rows, timings, head_ref is not None)
            equivalence[key] = dict(job=list(job), binding=binding, chunk=ref, chunk_gate=chunk_gate,
                                    weight=weight, head=head_ref, protocol_scenario=case.scenario,
                                    compute_device=device, status='exact', compared_frames=PREFIX_FRAMES,
                                    formal_frames=FORMAL_FRAMES)
    except m3.ProfileContention as error:
        return dict(contention=str(error), gpu_initial=initial, gpu_by_method=gpu, method_cpu=method_cpu,
                    frames=frames, equivalence=equivalence, memory=memory)

    return dict(hardware=hardware, core=core, pid=pid, affinity=[cpu], gpu_initial=initial,
                gpu_by_method=gpu, method_cpu=method_cpu, frames=frames, equivalence=equivalence,
                memory=memory, occupancy_during=step2.occupancy(ticks0, step2.cpu_ticks(), core['online_siblings']),
                accounting=dict(clock_ticks_per_second=os.sysconf('SC_CLK_TCK'), self_before=usage0,
                                self_after=step2.cpu_usage(resource.RUSAGE_SELF), nvidia_smi_seconds=probes))


def _child(inputs, relative):
    root = inputs.OUT
    path = m3.contained(root, root / relative)
    directory = path.parent
    request_ref = m3.receipt(root, path)
    request = m3.read_sealed(path)
    gate = m3.verify_gate(root, root, request['gate'])
    m3.require(request['schema'] == SCHEMA and path.name == 'request.json'
               and directory.parent == gate.parent / 'latency' and directory.name.isdigit(),
               f'invalid Phase 3B profile request: {path}')
    try:
        m3.configure_scratch(root, directory)
        data = _profile_worker(inputs, request)
        m3.check_receipt(root, request_ref, path)
        m3.seal(root, directory / 'response.json', dict(request=request_ref, data=data))
    except BaseException:
        m3.write_atomic(root, directory / 'child_failure.log', traceback.format_exc().encode())
        raise


def _launch_child(inputs, directory, details, lock_fd, evidence, launch):
    root = inputs.OUT
    request_path = directory / 'request.json'
    launch['request'] = m3.seal(root, request_path, details)
    command = ['taskset', '--cpu-list', str(details['core']['cpu']), sys.executable,
               '-B', '-P', '-m', 'analysis.phase3b_latency', '--child', request_path.relative_to(root).as_posix()]
    evidence['gpu_before'] = m3.gpu_occupants()
    if evidence['gpu_before']:
        raise m3.ProfileContention(f'pinned GPU occupied before launch: {evidence["gpu_before"]}')
    log_path = m3.target(root, directory / 'child.log')
    try:
        with log_path.open('xb') as log, subprocess.Popen(
                command, cwd=inputs.ROOT, env=m3.child_env(inputs.ROOT), pass_fds=(lock_fd,),
                stdout=log, stderr=subprocess.STDOUT) as child:
            evidence['child_pid'] = child.pid
            try:
                while True:
                    try:
                        child.wait(timeout=2)
                        break
                    except subprocess.TimeoutExpired:
                        entries = m3.gpu_occupants()
                        evidence['gpu_during'].append(dict(monotonic_seconds=time.monotonic(), entries=entries))
                        if phase2._other_gpu_process(entries, child.pid):
                            raise m3.ProfileContention(f'pinned GPU compute PID interference: {entries}')
            finally:
                if child.poll() is None:
                    child.kill()
                    child.wait()
                evidence['child_returncode'] = child.returncode
                evidence['gpu_after'] = m3.gpu_occupants()
                os.fsync(log.fileno())
    finally:
        for key, filename in (('log', 'child.log'), ('failure', 'child_failure.log'), ('response', 'response.json')):
            path = directory / filename
            if path.is_file():
                launch[key] = m3.receipt(root, path)
    m3.require(child.returncode == 0, f'profile child exit status {child.returncode}: {directory}')
    if evidence['gpu_after']:
        raise m3.ProfileContention(f'pinned GPU occupied after child exit: {evidence["gpu_after"]}')
    _, data = m3.read_response(root, directory, launch['request'], launch['response'])
    return data


def _summary(items, memory):
    labels = {key: items[0][key] for key in ('scenario', 'method', *phase3a.IDENTIFIERS)}
    for component in COMPONENTS:
        values = [row[component] for row in items if row[component] is not None]
        result = dict(labels, component=component, n=len(values),
                      **{key: memory[key] for key in MEMORY_COLUMNS})
        if component == 'candidate_generation_ms':
            result['measurement_basis'] = (phase3a.C_GENERATION if labels['method'] == C
                                           else 'sum of directly timed generation stages')
        elif component in QUOTA_CLOCKS and values:
            result['measurement_basis'] = ('within decision, before decoder construction'
                                           if component == 'quota_head_ms' else 'within first_batch_ms')
        if values:
            result.update(mean_ms=fmean(values), p50_ms=phase2._percentile(values, .50),
                          p95_ms=phase2._percentile(values, .95), max_ms=max(values),
                          le_150_rate=sum(v <= m3.LATENCY_LIMIT_MS for v in values) / len(values))
        yield result


def _publish_once(root, source, destination):
    destination = m3.target(root, destination)
    os.link(source, destination)
    source.unlink()
    directory_fd = os.open(destination.parent, os.O_DIRECTORY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)
    return m3.receipt(root, destination)


def _write_csvs(inputs, staging, frames, memory):
    jobs = list(map(phase3a._job_key, phase3a._profile_jobs(inputs)))
    m3.product(frames, jobs, 'profile CSV jobs')
    m3.product(memory, jobs, 'profile memory jobs')
    expected = list(range(*MEASURED_RANGE))
    for key in jobs:
        m3.require([row['frame'] for row in frames[key]] == expected, f'profile frame range differs: {key}')
    frame_columns = ('scenario', 'method', 'frame', *COMPONENTS, *phase3a.IDENTIFIERS)
    summary_columns = ('scenario', 'method', 'component', 'n', 'mean_ms', 'p50_ms', 'p95_ms', 'max_ms',
                       'le_150_rate', *phase3a.IDENTIFIERS, 'measurement_basis', *MEMORY_COLUMNS)
    phase3a._csv(staging, ARTIFACTS['frames'], frame_columns,
                 (row for key in jobs for row in frames[key]))
    phase3a._csv(staging, ARTIFACTS['profile'], summary_columns,
                 (row for key in jobs for row in _summary(frames[key], memory[key])))
    return {key: _publish_once(inputs.OUT, staging / filename, inputs.OUT / filename)
            for key, filename in ARTIFACTS.items()}


def _serial_profile(inputs, invocation, accepted, science, details, lock_fd):
    root, step2 = inputs.OUT, phase2._step2()
    plan = SimpleNamespace(profile_methods=tuple(map(phase3a._job_key, phase3a._profile_jobs(inputs))))
    rejected = []

    def progress(phase, **evidence):
        print(f'{phase}: {evidence["reason"]}', flush=True)

    for trial in count(1):
        directory = invocation / 'latency' / f'{trial:04d}'
        occupancy, launch = {'gpu_during': []}, {}
        with step2.acquire_profile_core(root, directory, progress) as (core, before, before_ref, failures):
            occupancy.update(core=core, cpu_before=before)
            try:
                try:
                    data = _launch_child(inputs, directory, dict(details, core=core), lock_fd, occupancy, launch)
                finally:
                    try:
                        occupancy['cpu_after'] = step2.sample_core(core)
                    finally:
                        occupancy_ref = m3.seal(root, directory / 'occupancy.json', occupancy)
                if 'contention' not in data:
                    m3.require(data['pid'] == occupancy['child_pid'], 'profile child PID differs')
                estimates = m3.profile_acceptance(plan, data, core, before, occupancy['cpu_after'],
                                                  occupancy['gpu_during'])
            except m3.ProfileContention as error:
                rejected.append(m3.seal(root, directory / 'contention.json', dict(
                    reason=str(error), occupancy=occupancy_ref, launch=launch,
                    cpu_before=before_ref, acquisition_failures=failures)))
                progress(f'latency trial {trial} rejected for contention', reason=str(error))
            except BaseException:
                m3.seal(root, directory / 'failure.json', dict(
                    traceback=traceback.format_exc(), launch=launch, cpu_before=before_ref,
                    acquisition_failures=failures))
                raise
            else:
                trial_ref = m3.seal(root, directory / 'acceptance.json', dict(
                    launch=launch, occupancy=occupancy_ref, cpu_before=before_ref,
                    estimates=estimates, acquisition_failures=failures))
                break
        time.sleep(step2.PROFILE_POLL_SECONDS)

    _, _, _, evidence = _frozen(inputs)
    _check_frozen(evidence, details)
    m3.product(data['equivalence'], plan.profile_methods, 'profile prefix matches')
    for job in phase3a._profile_jobs(inputs):
        record = data['equivalence'][phase3a._job_key(job)]
        m3.check_receipt(root, record['chunk'], inputs.chunk(*job))
        m3.verify_gate(root, root, record['chunk_gate'])
    staging = directory / 'publication'
    csv_receipts = _write_csvs(inputs, staging, data['frames'], data['memory'])
    staged_profile = staging / accepted.name
    m3.seal(root, staged_profile, dict(
        details, science_identity=science['identity'], science_gate=science['gate'],
        prefix_range=[0, PREFIX_FRAMES], warmup_range=[0, MEASURED_RANGE[0]],
        measurement_range=list(MEASURED_RANGE), equivalence=data['equivalence'], memory=data['memory'],
        trial=trial_ref, launch=launch, occupancy=occupancy_ref, cpu_before=before_ref, estimates=estimates,
        hardware=data['hardware'], rejected=rejected, acquisition_failures=failures, csv=csv_receipts,
        limiting_threshold_ms=m3.LATENCY_LIMIT_MS,
        timing=dict(c_candidate_generation=phase3a.C_GENERATION,
                    c_score_batch='M3 CPU joint candidate evaluation clock',
                    nested_components='gate and quota decode are included in first-batch generation; '
                                      'quota head is within decision before decoder construction',
                    dnn_forward='M3 actor forward clock covers the backbone',
                    unavailable='blank when the component did not run; n counts observed frames',
                    training='timed only on update frames',
                    cuda='M3 synchronizes frames, decisions and updates; the actor synchronizes forward',
                    memory='PyTorch CUDA allocator peaks in bytes per job over [0, 96), including warmup; '
                           'peak counters reset before each CUDA trajectory; reserved blocks may carry over')))
    _publish_once(root, staged_profile, accepted)


def _require_unpublished(root):
    for filename in ARTIFACTS.values():
        path = m3.contained(root, root / filename)
        m3.require(not path.exists(), f'profile CSV already exists without an accepted seal: {path}')


def _run(inputs, lock_fd):
    root = inputs.OUT
    accepted = m3.contained(root, root / 'provenance' / 'latency_profile.json')
    _, science, _, evidence = _frozen(inputs)
    if accepted.exists():
        result = m3.read_sealed(accepted)
        m3.require(result['schema'] == SCHEMA, 'prior profile schema differs')
        _check_frozen(evidence, result)
        m3.verify_gate(root, root, result['gate'])
        for key, filename in ARTIFACTS.items():
            m3.check_receipt(root, result['csv'][key], root / filename)
        print(f'latency profile verified: {accepted}', flush=True)
        return

    _require_unpublished(root)
    invocation = root / 'invocations' / uuid4().hex
    try:
        m3.configure_scratch(root, invocation)
        gate = m3.run_gate(inputs.ROOT, root, invocation)
        m3.verify_gate(root, root, gate)
        details = dict(evidence, schema=SCHEMA, gate=gate)
        _serial_profile(inputs, invocation, accepted, science, details, lock_fd)
    except BaseException:
        m3.write_atomic(root, invocation / 'failure.log', traceback.format_exc().encode())
        raise
    print(f'latency profile sealed: {accepted}', flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--child', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    m3.gpu_environment()
    inputs = m3.module('phase3b_inputs')
    m3.require(Path.cwd() == inputs.ROOT == m3.SOURCE and inputs.OUT.is_dir()
               and inputs.OUT.resolve() == inputs.OUT, 'run from the canonical Phase 3B project root')
    if args.child is not None:
        _child(inputs, args.child)
        return
    with m3.target(inputs.OUT, inputs.OUT / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _run(inputs, lock.fileno())


if __name__ == '__main__':
    main()
