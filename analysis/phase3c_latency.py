"""Profile the sealed Phase 3C S1/legacy prefixes on the exclusive M3 core."""
from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import resource
import subprocess
import sys
import time
import traceback
from functools import partial
from itertools import count
from pathlib import Path
from statistics import fmean
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

from analysis import phase2_latency as phase2
from analysis import phase3a_latency as phase3a
from analysis import phase3b_latency as phase3b
from analysis import run_v2_milestone3_realistic as m3
from analysis.phase3a_run import _read_protocol
from analysis.phase3b_latency import ARTIFACTS, MEMORY_COLUMNS

SCHEMA = 'phase3c-serial-latency-v1'
WINDOWS = {'early': (64, 96), 'warm': (288, 320)}
PREFIX_FRAMES = WINDOWS['warm'][1]
UPDATE_CLOCKS = ('feature_ms', 'head_train_ms')
DECISION_CLOCKS = ('anchor_ms', 'probability_ms', *phase3b.QUOTA_CLOCKS)
EXTRA_CLOCKS = ('anchor_ms', 'probability_ms', 'backbone_train_ms', *UPDATE_CLOCKS)
COMPONENTS = (*phase3b.COMPONENTS, *EXTRA_CLOCKS)
MEASUREMENT_BASIS = {
    'anchor_ms': 'within decision, frozen site feature forward',
    'quota_head_ms': 'within decision, before decoder construction',
    'probability_ms': 'within decision, quota probabilities, expectations and CPU transfer',
    'quota_decode_ms': 'within first_batch_ms, included in candidate_generation_ms',
    'backbone_train_ms': 'within training_ms, main learner update',
    'feature_ms': 'within training_ms, quota replay feature recomputation',
    'head_train_ms': 'within training_ms, quota head update',
}


def _frozen(inputs, *, validate_science=False):
    root = inputs.OUT
    payload, digest = _read_protocol(root)
    protocol = json.loads(payload)
    for name, sha in protocol['runtime_sources'].items():
        m3.require(m3.is_sha(sha) and m3.receipt(inputs.ROOT, inputs.ROOT / name)['sha256'] == sha,
                   f'frozen runtime source differs: {name}')
    path = root / 'science.json'
    science_ref = m3.receipt(root, path)
    # The parent checks the entire publication once. The child binds that exact
    # seal and uses load_job to check each measured chunk and its gate.
    science = (m3.module('phase3c_run').load_science() if validate_science else m3.read_sealed(path))
    m3.check_receipt(root, science_ref, path)
    m3.verify_gate(root, root, science['gate'])
    manifest = m3.module('phase3b_inputs').OUT / 'checkpoint_manifest.json'
    evidence = dict(protocol_sha256=digest, science=science_ref,
                    checkpoint_manifest=m3.receipt(inputs.ROOT, manifest),
                    latency_source=m3.receipt(inputs.ROOT, Path(__file__).resolve()))
    return protocol, science, evidence


def _check_frozen(observed, expected):
    m3.require(all(value == expected.get(key) for key, value in observed.items()),
               'Phase 3C frozen inputs changed')


def _compare_prefix(job, rows, formal, weight, head_sha, step2):
    m3.require(len(rows) == PREFIX_FRAMES and len(formal) == phase3a.FORMAL_FRAMES,
               f'invalid profile prefix length: {job}')
    last = rows[-1]
    if weight is not None:
        m3.require(rows[0]['initial_parameter_sha256'] == weight['tensor_sha256']
                   and last['final_parameter_sha256'] == last['parameter_sha256_after'],
                   f'profile backbone endpoints differ: {job}')
    if head_sha is not None:
        m3.require(rows[0]['initial_head_sha256'] == rows[0]['head_before'] == head_sha
                   and last['final_head_sha256'] == last['head_after']
                   == formal[PREFIX_FRAMES - 1]['head_after'], f'profile quota head endpoints differ: {job}')

    def project(row, *, terminal=False):
        value = m3.profile_projection(row, terminal_difference=terminal and weight is not None)
        for key in (*DECISION_CLOCKS, 'backbone_train_ms'):
            value.pop(key, None)
        if value.get('quota_update') is not None:
            for key in UPDATE_CLOCKS:
                value['quota_update'].pop(key, None)
        if terminal and head_sha is not None:
            del value['final_head_sha256']
        return value

    for frame, (row, archived) in enumerate(zip(rows, formal[:PREFIX_FRAMES], strict=True)):
        observed = project(row, terminal=frame == PREFIX_FRAMES - 1)
        difference = step2.first_difference(observed, project(archived))
        if difference is not None:
            raise step2.ParityError(job, frame, difference)


def _trajectory(adapter, case, method, model, channel_seed, head, quota_methods):
    treatments = SimpleNamespace(NEW=quota_methods, QuotaDecoder=adapter.QuotaDecoder,
                                 trajectory=partial(adapter.trajectory, snapshots=None))
    with patch.object(phase3b, 'PREFIX_FRAMES', PREFIX_FRAMES):
        return phase3b._trajectory(treatments, case, method, model, channel_seed, head)


def _frames(inputs, job, binding, rows, timings, quota_enabled):
    # The inherited formatter slices by a module global. Validate the entire
    # prefix there before selecting both Phase 3C windows by frame number.
    with patch.object(phase3a, 'MEASURED_RANGE', (0, PREFIX_FRAMES)):
        frames = phase3a._frames(job, binding, rows, timings)
    method = job[-1]
    for item, row, clocks in zip(frames, rows, timings, strict=True):
        where = f'{phase3a._job_key(job)}/{item["frame"]}'
        update = row['online_update_frame']
        quota_update = row['quota_update']
        trains_head = update and method in inputs.SD
        m3.require(type(update) is bool and (quota_update is not None) == trains_head,
                   f'quota training clock schedule differs: {where}')

        def clock(record, name, enabled):
            value = record.get(name)
            if enabled:
                return phase3a._duration(value, f'{where}/{name}')
            m3.require(value is None, f'clock on an inactive component: {where}/{name}')
            return None

        item.update(
            is_update=update,
            anchor_ms=clock(row, 'anchor_ms', method in inputs.ANCHOR),
            quota_head_ms=clock(row, 'quota_head_ms', method in inputs.HEAD),
            probability_ms=clock(row, 'probability_ms', method in inputs.HEAD),
            quota_decode_ms=clock(row, 'quota_decode_ms', quota_enabled),
            backbone_train_ms=clock(row, 'backbone_train_ms', update),
            **{key: clock(quota_update or {}, key, trains_head) for key in UPDATE_CLOCKS},
        )
        decision = math.fsum(item[key] or 0.0 for key in (
            'dnn_forward_ms', 'candidate_generation_ms', 'score_batch_ms',
            'anchor_ms', 'quota_head_ms', 'probability_ms'))
        training = math.fsum(item[key] or 0.0 for key in ('backbone_train_ms', *UPDATE_CLOCKS))
        m3.require((decision <= item['decision_ms']
                    or math.isclose(decision, item['decision_ms'], rel_tol=1e-12))
                   and (not quota_enabled or item['quota_decode_ms'] <= clocks['first_batch_ms'])
                   and training <= (item['training_ms'] or 0.0),
                   f'component clocks exceed their enclosing clocks: {where}')
    return [dict(item, window=window) for window, limits in WINDOWS.items()
            for item in frames[slice(*limits)]]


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

    adapter = m3.module('phase3c_policy')
    runner = m3.module('phase3c_run')
    verifier = m3.module('phase3c_verify')
    train = m3.module('phase3b_train')
    p0 = m3.module('p0_experiment')
    protocol, science, evidence = _frozen(inputs)
    _check_frozen(evidence, request)
    weights, heads = adapter.weights(), train.checkpoints()
    for name, values in (('weights', weights), ('heads', heads)):
        m3.require(m3.checksum({str(seed): value for seed, value in values.items()})
                   == m3.checksum(protocol[name]), f'loaded {name} differ from the frozen protocol')
    quota_methods = (inputs.METHODS[2], *inputs.METHODS[5:])
    binding = inputs.binding(phase3a.REPLICATE)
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
            neural = method != phase3a.C
            device = 'cuda:0' if neural else 'cpu'
            weight = weights[seed] if neural else None
            head_ref = heads[seed] if method in inputs.HEAD else None
            head_sha = head_ref['head_sha256'] if head_ref is not None else None
            doc, states = runner.load_job(job, science, snapshots=False)
            metadata = dict(job=list(job), binding=binding, identity=science['identity'],
                            weight=weight, head=head_ref)
            m3.require(states is None and all(m3.checksum(doc[field]) == m3.checksum(value)
                                              for field, value in metadata.items()),
                       f'formal chunk binding differs: {job}')
            case = inputs.case_for(scenario, replicate, frames=PREFIX_FRAMES)
            m3.require(case.scenario == phase3a.PROTOCOL_SCENARIO and case.seed == binding['policy_seed']
                       and (case.cfg.channel_backend, case.cfg.sim_frames) == ('legacy', PREFIX_FRAMES)
                       and len(case.hashes) == PREFIX_FRAMES, f'off-protocol profile case: {job}')
            model = p0.bound_model(p0.M2, weight) if neural else None
            head = train.load_head(seed) if head_ref is not None else None
            usage, ticks = step2.cpu_usage(resource.RUSAGE_SELF), step2.cpu_ticks()
            snapshot(key, 'before')
            peaks = dict.fromkeys(MEMORY_COLUMNS)
            if neural:
                cuda.synchronize(device)
                cuda.reset_peak_memory_stats(device)
                peaks.update(cuda_start_allocated_bytes=cuda.memory_allocated(device),
                             cuda_start_reserved_bytes=cuda.memory_reserved(device))
            rows, timings = _trajectory(adapter, case, method, model, channel_seed, head, quota_methods)
            if neural:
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
            row_binding = dict(binding, load_scenario=scenario)
            for row in rows:
                m3.require(row['compute_device'] == device and all(
                    field not in row or (type(row[field]) is type(value) and row[field] == value)
                    for field, value in row_binding.items()), f'profile frame binding differs: {job}')
                row.update(row_binding)
            verifier.verify(rows, case, method, weight, formal=False, head_sha256=head_sha)
            _compare_prefix(job, rows, doc['records'], weight, head_sha, step2)
            frames[key] = _frames(inputs, job, binding, rows, timings, method in quota_methods)
            equivalence[key] = dict(job=list(job), binding=binding, chunk=science['chunks'][key],
                                    chunk_gate=doc['gate'], weight=weight, head=head_ref,
                                    protocol_scenario=case.scenario, compute_device=device, status='exact',
                                    compared_frames=PREFIX_FRAMES, formal_frames=phase3a.FORMAL_FRAMES,
                                    prefix_head_after=rows[-1]['head_after'])
            del doc, rows, timings
    except m3.ProfileContention as error:
        return dict(contention=str(error), gpu_initial=initial, gpu_by_method=gpu, method_cpu=method_cpu)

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
               f'invalid Phase 3C profile request: {path}')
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
               '-B', '-P', '-m', 'analysis.phase3c_latency', '--child', request_path.relative_to(root).as_posix()]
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
    for window in WINDOWS:
        rows = [row for row in items if row['window'] == window]
        labels = {key: rows[0][key] for key in ('scenario', 'method', *phase3a.IDENTIFIERS)}
        for subset, update in (('all', None), ('update', True), ('nonupdate', False)):
            group = rows if update is None else [row for row in rows if row['is_update'] is update]
            for component in COMPONENTS:
                values = [row[component] for row in group if row[component] is not None]
                result = dict(labels, window=window, subset=subset, component=component, n=len(values),
                              **{key: memory[key] for key in MEMORY_COLUMNS})
                if component == 'candidate_generation_ms':
                    result['measurement_basis'] = (phase3a.C_GENERATION if labels['method'] == phase3a.C
                                                   else 'sum of directly timed generation stages')
                elif values and component in MEASUREMENT_BASIS:
                    result['measurement_basis'] = MEASUREMENT_BASIS[component]
                if values:
                    result.update(mean_ms=fmean(values), p50_ms=phase2._percentile(values, .50),
                                  p95_ms=phase2._percentile(values, .95), p99_ms=phase2._percentile(values, .99),
                                  max_ms=max(values),
                                  le_150_rate=sum(v <= m3.LATENCY_LIMIT_MS for v in values) / len(values))
                yield result


def _write_csvs(inputs, staging, frames, memory):
    jobs = list(map(phase3a._job_key, phase3a._profile_jobs(inputs)))
    m3.product(frames, jobs, 'profile CSV jobs')
    m3.product(memory, jobs, 'profile memory jobs')
    expected = [(frame, window) for window, limits in WINDOWS.items() for frame in range(*limits)]
    for key in jobs:
        m3.require([(row['frame'], row['window']) for row in frames[key]] == expected,
                   f'profile frame range differs: {key}')
    m3.require(sum(map(len, frames.values())) == 3072, 'profile must contain 3072 measured frames')
    frame_columns = ('scenario', 'method', 'frame', *phase3b.COMPONENTS, *phase3a.IDENTIFIERS,
                     'window', 'is_update', *EXTRA_CLOCKS)
    summary_columns = ('scenario', 'method', 'component', 'n', 'mean_ms', 'p50_ms', 'p95_ms', 'p99_ms', 'max_ms',
                       'le_150_rate', *phase3a.IDENTIFIERS, 'measurement_basis', *MEMORY_COLUMNS, 'window', 'subset')

    def full_precision(rows):
        for row in rows:
            yield {key: repr(value) if type(value) is float else value for key, value in row.items()}

    phase3a._csv(staging, ARTIFACTS['frames'], frame_columns,
                 full_precision(row for key in jobs for row in frames[key]))
    phase3a._csv(staging, ARTIFACTS['profile'], summary_columns,
                 full_precision(row for key in jobs for row in _summary(frames[key], memory[key])))
    return {key: phase3b._publish_once(inputs.OUT, staging / filename, inputs.OUT / filename)
            for key, filename in ARTIFACTS.items()}


def _check_chunks(inputs, science, equivalence):
    jobs = list(phase3a._profile_jobs(inputs))
    m3.product(equivalence, map(phase3a._job_key, jobs), 'profile prefix matches')
    for job in jobs:
        key = phase3a._job_key(job)
        record = equivalence[key]
        m3.require(record['chunk'] == science['chunks'][key] and record['status'] == 'exact'
                   and record['compared_frames'] == PREFIX_FRAMES, f'profile equivalence differs: {job}')
        m3.check_receipt(inputs.OUT, record['chunk'], inputs.chunk(*job))
        m3.verify_gate(inputs.OUT, inputs.OUT, record['chunk_gate'])


def _serial_profile(inputs, invocation, accepted, science, details, lock_fd):
    root, step2 = inputs.OUT, phase2._step2()
    plan = SimpleNamespace(profile_methods=tuple(map(phase3a._job_key, phase3a._profile_jobs(inputs))))
    rejected = []

    def progress(phase, **evidence):
        print(f'{phase} {evidence["reason"]}', flush=True)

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

    _, _, evidence = _frozen(inputs)
    _check_frozen(evidence, details)
    _check_chunks(inputs, science, data['equivalence'])
    staging = directory / 'publication'
    csv_receipts = _write_csvs(inputs, staging, data['frames'], data['memory'])
    staged_profile = staging / accepted.name
    m3.seal(root, staged_profile, dict(
        details, science_identity=science['identity'], science_gate=science['gate'],
        prefix_range=[0, PREFIX_FRAMES], measurement_ranges=WINDOWS,
        equivalence=data['equivalence'], memory=data['memory'], trial=trial_ref, launch=launch,
        occupancy=occupancy_ref, cpu_before=before_ref, estimates=estimates, hardware=data['hardware'],
        rejected=rejected, acquisition_failures=failures, csv=csv_receipts, limiting_threshold_ms=m3.LATENCY_LIMIT_MS,
        timing=dict(c_candidate_generation=phase3a.C_GENERATION, components=MEASUREMENT_BASIS,
                    c_score_batch='M3 CPU joint candidate evaluation clock',
                    gate='included in first-batch generation',
                    dnn_forward='M3 actor forward clock covers the backbone',
                    training='update wall time includes the backbone and any quota self-distillation',
                    unavailable='blank when the component did not run; n counts observed frames',
                    cuda='M3 synchronizes frames, decisions and updates; CUDA substage clocks synchronize',
                    memory='PyTorch CUDA allocator peaks in bytes per job over [0, 320); '
                           'peak counters reset before each CUDA trajectory; reserved blocks may carry over')))
    phase3b._publish_once(root, staged_profile, accepted)


def _run(inputs, lock_fd):
    root = inputs.OUT
    accepted = m3.contained(root, root / 'provenance' / 'latency_profile.json')
    _, science, evidence = _frozen(inputs, validate_science=True)
    if accepted.exists():
        result = m3.read_sealed(accepted)
        m3.require(result['schema'] == SCHEMA, 'prior profile schema differs')
        _check_frozen(evidence, result)
        m3.verify_gate(root, root, result['gate'])
        _check_chunks(inputs, science, result['equivalence'])
        for key, filename in ARTIFACTS.items():
            m3.check_receipt(root, result['csv'][key], root / filename)
        print(f'latency profile verified: {accepted}', flush=True)
        return

    phase3b._require_unpublished(root)
    invocation = root / 'invocations' / uuid4().hex
    try:
        m3.configure_scratch(root, invocation)
        gate = m3.run_gate(inputs.ROOT, root, invocation)
        m3.verify_gate(root, root, gate)
        _serial_profile(inputs, invocation, accepted, science, dict(evidence, schema=SCHEMA, gate=gate), lock_fd)
    except BaseException:
        m3.write_atomic(root, invocation / 'failure.log', traceback.format_exc().encode())
        raise
    print(f'latency profile sealed: {accepted}', flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--child', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    m3.gpu_environment()
    inputs = m3.module('phase3c_inputs')
    m3.require(Path.cwd() == inputs.ROOT == m3.SOURCE and inputs.OUT.is_dir()
               and inputs.OUT.resolve() == inputs.OUT, 'run from the canonical Phase 3C project root')
    if args.child is not None:
        _child(inputs, args.child)
        return
    with m3.target(inputs.OUT, inputs.OUT / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _run(inputs, lock.fileno())


if __name__ == '__main__':
    main()
