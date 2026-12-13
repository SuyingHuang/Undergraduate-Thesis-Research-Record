"""Profile the Phase 3A formal prefixes serially on the gated host."""
from __future__ import annotations

import argparse
import csv
import fcntl
import io
import math
import os
import resource
import subprocess
import sys
import time
import traceback
from itertools import count, product
from pathlib import Path
from statistics import fmean
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

from analysis import phase2_latency as phase2
from analysis import run_v2_milestone3_realistic as m3

SCENARIOS = ('A0', 'A2', 'A4')
REPLICATE = 0
PROTOCOL_SCENARIO = 'S1'
C = 'C_trueDPP_b16'
GATED = ('Gated_DropDuplicate', 'Gated_AdaptiveBudget')
ADAPTIVE = 'Gated_AdaptiveBudget'
PREFIX_FRAMES = phase2.PREFIX_FRAMES
MEASURED_RANGE = phase2.PROFILE_RANGE
FORMAL_FRAMES = 512
SCHEMA = 'phase3a-serial-latency-v1'
COMPONENTS = (
    'decision_ms', 'dnn_forward_ms', 'gate_ms', 'budget_ms',
    'candidate_generation_ms', 'score_batch_ms', 'training_ms',
    'commit_ms', 'frame_elapsed_ms',
)
IDENTIFIERS = ('protocol_scenario', 'replicate_id', 'model_seed', 'policy_seed',
               'workload_seed', 'channel_seed')
GENERATION_CLOCKS = ('topk_construct_ms', 'first_batch_ms', 'priority_ms',
                     'neighbor_batch_ms')
C_GENERATION = 'CPU decision minus scoring, includes scheduling residual'


def _job_key(job):
    return '/'.join(map(str, job))


def _profile_jobs(inputs):
    return product(SCENARIOS, (REPLICATE,), inputs.METHODS)


def _science(inputs, expected=None):
    path = inputs.OUT / 'science.json'
    ref = m3.receipt(inputs.OUT, path)
    m3.require(expected is None or ref == expected, 'Phase 3A science receipt changed')
    science = m3.read_sealed(path)
    m3.check_receipt(inputs.OUT, ref, path)
    m3.product(science['chunks'], map(_job_key, inputs.jobs()), 'Phase 3A science chunks')
    m3.verify_gate(inputs.OUT, inputs.OUT, science['gate'])
    return science, ref


def _formal_rows(inputs, science, job, binding, weight):
    path = inputs.chunk(*job)
    ref = science['chunks'][_job_key(job)]
    document = m3.read_sealed(m3.check_receipt(inputs.OUT, ref, path))
    header = dict(job=list(job), binding=binding, identity=science['identity'], weight=weight)
    m3.require(all(key in document and document[key] == value for key, value in header.items()),
               f'formal chunk binding differs: {job}')
    gate = document['gate']
    m3.verify_gate(inputs.OUT, inputs.OUT, gate)
    rows = document['records']
    m3.require(isinstance(rows, list) and len(rows) == FORMAL_FRAMES,
               f'formal frame count differs: {job}')
    for frame, row in enumerate(rows[:PREFIX_FRAMES]):
        m3.require(row.get('load_scenario') == job[0] and
                   all(type(row.get(key)) is int and row[key] == value
                       for key, value in binding.items()),
                   f'formal frame binding differs: {job}/{frame}')
        # policy_seed is also an original M3 row field.
        for key in ('load_scenario', 'replicate_id', 'model_seed', 'workload_seed', 'channel_seed'):
            del row[key]
    return rows, ref, gate


class _NeuralRecorder(phase2._FrameRecorder):
    def __init__(self, decoder, method, policy):
        super().__init__(decoder, method)
        self.policy = policy
        self._record_gate = method in GATED
        self._record_budget = method == ADAPTIVE

    def _begin(self):
        super()._begin()
        # _add inserts each nested clock when its hook actually runs.
        del self.current['gate_ms'], self.current['budget_ms']

    def __enter__(self):
        try:
            return super().__enter__()
        except BaseException:
            self.__exit__(*sys.exc_info())
            raise


def _trajectory(adapter, case, method, model, channel_seed):
    from analysis import phase1_candidate_search, phase2_search
    from analysis import v2_milestone3_policy as policy

    play = policy._play
    timings = []

    def record_play(*args, **kwargs):
        # At _play entry the Phase 3A treatment and its commit wrapper are active.
        if method != C:
            decoder = (phase1_candidate_search.Phase1HybridSearchDecoder
                       if method in adapter.PHASE1_METHODS else phase2_search.Phase2Decoder)
            recorder = _NeuralRecorder(decoder, method, policy)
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
        rows = adapter.trajectory(case, method, model, channel_seed, profile=True)
    m3.require(len(rows) == len(timings) == PREFIX_FRAMES,
               f'profile frame or clock count differs: {method}')
    return rows, timings


def _duration(value, where):
    value = phase2._number(value, where)
    m3.require(value >= 0, f'negative duration: {where}')
    return value


def _frames(job, binding, rows, timings):
    scenario, _, method = job
    ids = dict(scenario=scenario, method=method, protocol_scenario=PROTOCOL_SCENARIO, **binding)
    frames = []
    for frame, (row, clocks) in enumerate(zip(rows, timings, strict=True)):
        where = f'{_job_key(job)}/{frame}'

        def clock(record, name):
            return _duration(record.get(name), f'{where}/{name}')

        decision = clock(row, 'decision_ms')
        elapsed = clock(row, 'frame_elapsed_ms')
        commit = clock(clocks, 'commit_ms')
        m3.validate_profile_components(method, row, where)
        item = dict.fromkeys(COMPONENTS)
        item.update(ids, frame=frame, decision_ms=decision, commit_ms=commit, frame_elapsed_ms=elapsed)
        if method == C:
            score = clock(row, 'scoring_ms')
            generation = _duration(decision - score, f'{where}/candidate_generation_ms')
        else:
            score = clock(clocks, 'score_batch_ms')
            generation = math.fsum(clock(clocks, key) for key in GENERATION_CLOCKS)
            item['dnn_forward_ms'] = clock(row, 'dnn_forward_ms')
            if method in GATED:
                item['gate_ms'] = clock(clocks, 'gate_ms')
            budget_called = method == ADAPTIVE and row['search_record']['phase1']['load_duplicate']
            if budget_called:
                item['budget_ms'] = clock(clocks, 'budget_ms')
            m3.require(('gate_ms' in clocks) == (method in GATED)
                       and ('budget_ms' in clocks) == budget_called,
                       f'gate or budget clock differs from the treatment branch: {where}')
            nested = math.fsum(item[key] or 0.0 for key in ('gate_ms', 'budget_ms'))
            m3.require(nested <= clocks['first_batch_ms'],
                       f'nested clocks exceed first-batch time: {where}')
        item.update(score_batch_ms=score, candidate_generation_ms=generation)
        training = clock(row, 'training_ms')
        if row['online_update_frame']:
            item['training_ms'] = training
        else:
            m3.require(training == 0, f'training clock on a frame without an update: {where}')
        m3.require(elapsed >= math.fsum((decision, commit, training)),
                   f'frame clock does not cover decision, commit and training: {where}')
        frames.append(item)
    return frames[slice(*MEASURED_RANGE)]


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

    from analysis import p0_experiment as p0
    from analysis import phase3a_policy as adapter

    science, _ = _science(inputs, request['science'])
    binding = inputs.binding(REPLICATE)
    weights = adapter.weights()
    frames, equivalence, gpu, probes, method_cpu = {}, {}, {}, {}, {}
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
        for job in _profile_jobs(inputs):
            scenario, replicate, method = job
            key = _job_key(job)
            weight = None if method == C else weights[binding['model_seed']]
            formal, ref, chunk_gate = _formal_rows(inputs, science, job, binding, weight)
            case = inputs.case_for(scenario, replicate, frames=PREFIX_FRAMES)
            model = None if weight is None else p0.bound_model(p0.M2, weight)
            ticks, usage = step2.cpu_ticks(), step2.cpu_usage(resource.RUSAGE_SELF)
            snapshot(key, 'before')
            rows, timings = _trajectory(adapter, case, method, model, binding['channel_seed'])
            snapshot(key, 'after')
            method_cpu[key] = dict(
                occupancy=step2.occupancy(ticks, step2.cpu_ticks(), core['online_siblings']),
                self_before=usage, self_after=step2.cpu_usage(resource.RUSAGE_SELF))
            m3.require(os.sched_getaffinity(0) == {cpu}, f'profile affinity drift: {job}')
            del model

            rows = m3.canonical(p0.policy._archive_comparison_value(rows))
            adapter.verify(rows, case, method, weight, formal=False)
            device = 'cpu' if method == C else 'cuda:0'
            m3.require(rows[0]['compute_device'] == device, f'off-protocol profile device: {job}')
            compared = m3.compare_profile(job, rows, formal)
            m3.require(compared == PREFIX_FRAMES, f'incomplete formal prefix comparison: {job}')
            frames[key] = _frames(job, binding, rows, timings)
            equivalence[key] = dict(job=list(job), binding=binding, chunk=ref, chunk_gate=chunk_gate,
                                    weight=weight, protocol_scenario=case.scenario,
                                    compute_device=device, status='exact', compared_frames=compared,
                                    formal_frames=FORMAL_FRAMES)
    except m3.ProfileContention as error:
        return dict(contention=str(error), gpu_initial=initial, gpu_by_method=gpu,
                    method_cpu=method_cpu, equivalence=equivalence)

    return dict(hardware=hardware, core=core, pid=pid, affinity=[cpu], gpu_initial=initial,
                gpu_by_method=gpu, method_cpu=method_cpu, frames=frames, equivalence=equivalence,
                occupancy_during=step2.occupancy(ticks0, step2.cpu_ticks(), core['online_siblings']),
                accounting=dict(clock_ticks_per_second=os.sysconf('SC_CLK_TCK'),
                                self_before=usage0, self_after=step2.cpu_usage(resource.RUSAGE_SELF),
                                nvidia_smi_seconds=probes))


def _sources_digest():
    return m3.checksum(m3.source_snapshot())


def _child(inputs, relative):
    root = inputs.OUT
    path = m3.contained(root, root / relative)
    directory = path.parent
    request_ref = m3.receipt(root, path)
    request = m3.read_sealed(path)
    gate = m3.verify_gate(root, root, request['gate'])
    m3.require(request['schema'] == SCHEMA and path.name == 'request.json'
               and directory.parent == gate.parent / 'latency' and directory.name.isdigit(),
               f'invalid Phase 3A profile request: {path}')
    try:
        m3.configure_scratch(root, directory)
        m3.require(_sources_digest() == request['sources_sha256'], 'profile sources changed before launch')
        data = _profile_worker(inputs, request)
        m3.check_receipt(root, request_ref, path)
        m3.seal(root, directory / 'response.json', dict(request=request_ref, data=data))
    except BaseException:
        m3.write_atomic(root, directory / 'child_failure.log', traceback.format_exc().encode())
        raise


def _launch_child(inputs, directory, details, lock_fd, evidence):
    root = inputs.OUT
    request_path = directory / 'request.json'
    request_ref = m3.seal(root, request_path, details)
    command = ['taskset', '--cpu-list', str(details['core']['cpu']), sys.executable,
               '-B', '-P', '-m', 'analysis.phase3a_latency', '--child',
               request_path.relative_to(root).as_posix()]
    evidence['gpu_before'] = m3.gpu_occupants()
    if evidence['gpu_before']:
        raise m3.ProfileContention(f'pinned GPU occupied before launch: {evidence["gpu_before"]}')
    with subprocess.Popen(command, cwd=inputs.ROOT, env=m3.child_env(inputs.ROOT),
                          pass_fds=(lock_fd,)) as child:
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
    m3.require(child.returncode == 0, f'profile child exit status {child.returncode}: {directory}')
    if evidence['gpu_after']:
        raise m3.ProfileContention(f'pinned GPU occupied after child exit: {evidence["gpu_after"]}')
    response_ref = m3.receipt(root, directory / 'response.json')
    _, data = m3.read_response(root, directory, request_ref, response_ref)
    return data, dict(request=request_ref, response=response_ref)


def _csv(root, name, columns, rows):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator='\n')
    writer.writeheader()
    for row in rows:
        writer.writerow({key: format(value, '.12g') if isinstance(value, float) else value
                         for key, value in row.items()})
    path = root / name
    m3.write_atomic(root, path, stream.getvalue().encode())
    return m3.receipt(root, path)


def _summary(items):
    labels = {key: items[0][key] for key in ('scenario', 'method', *IDENTIFIERS)}
    for component in COMPONENTS:
        values = [row[component] for row in items if row[component] is not None]
        result = dict(labels, component=component, n=len(values))
        if component == 'candidate_generation_ms':
            result['measurement_basis'] = (C_GENERATION if labels['method'] == C
                                           else 'sum of directly timed generation stages')
        if values:
            result.update(mean_ms=fmean(values), p50_ms=phase2._percentile(values, .50),
                          p95_ms=phase2._percentile(values, .95), max_ms=max(values),
                          le_150_rate=sum(v <= m3.LATENCY_LIMIT_MS for v in values) / len(values))
        yield result


def _write_csvs(inputs, frames):
    jobs = list(map(_job_key, _profile_jobs(inputs)))
    m3.product(frames, jobs, 'profile CSV jobs')
    expected = list(range(*MEASURED_RANGE))
    for key in jobs:
        m3.require([row['frame'] for row in frames[key]] == expected,
                   f'profile CSV frame range differs: {key}')
    root = inputs.OUT
    frame_columns = ('scenario', 'method', 'frame', *COMPONENTS, *IDENTIFIERS)
    summary_columns = ('scenario', 'method', 'component', 'n', 'mean_ms', 'p50_ms', 'p95_ms',
                       'max_ms', 'le_150_rate', *IDENTIFIERS, 'measurement_basis')
    return dict(
        frames=_csv(root, 'latency_frames.csv', frame_columns,
                    (row for key in jobs for row in frames[key])),
        profile=_csv(root, 'latency_profile.csv', summary_columns,
                     (row for key in jobs for row in _summary(frames[key]))))


def _serial_profile(inputs, invocation, accepted, science, details, lock_fd):
    root, step2 = inputs.OUT, phase2._step2()
    plan = SimpleNamespace(profile_methods=tuple(map(_job_key, _profile_jobs(inputs))))
    rejected = []

    def progress(phase, **evidence):
        print(f'{phase}: {evidence["reason"]}', flush=True)

    for trial in count(1):
        directory = invocation / 'latency' / f'{trial:04d}'
        occupancy = {'gpu_during': []}
        with step2.acquire_profile_core(root, directory, progress) as (core, before, before_ref, failures):
            occupancy.update(core=core, cpu_before=before)
            launch = None
            try:
                try:
                    data, launch = _launch_child(inputs, directory, dict(details, core=core),
                                                 lock_fd, occupancy)
                finally:
                    occupancy['cpu_after'] = step2.sample_core(core)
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
            else:
                break
        time.sleep(step2.PROFILE_POLL_SECONDS)

    m3.require(_sources_digest() == details['sources_sha256'], 'profile sources changed during launch')
    _science(inputs, details['science'])
    m3.product(data['equivalence'], plan.profile_methods, 'profile prefix matches')
    csv_receipts = _write_csvs(inputs, data['frames'])
    m3.seal(root, accepted, dict(
        details, science_identity=science['identity'], science_gate=science['gate'],
        prefix_range=[0, PREFIX_FRAMES], warmup_range=[0, MEASURED_RANGE[0]],
        measurement_range=list(MEASURED_RANGE), equivalence=data['equivalence'],
        launch=launch, occupancy=occupancy_ref, cpu_before=before_ref, estimates=estimates,
        hardware=data['hardware'], rejected=rejected, acquisition_failures=failures, csv=csv_receipts,
        limiting_threshold_ms=m3.LATENCY_LIMIT_MS,
        timing=dict(c_candidate_generation=C_GENERATION,
                    c_score_batch='M3 CPU joint candidate evaluation clock',
                    nested_components='gate and budget are included in first-batch generation',
                    unavailable='blank when the component did not run; n counts observed frames',
                    training='timed only on update frames',
                    cuda='M3 synchronizes frames, decisions and updates; the actor synchronizes forward')))


def _run(inputs, lock_fd):
    root = inputs.OUT
    accepted = m3.contained(root, root / 'provenance' / 'latency_profile.json')
    science, science_ref = _science(inputs)
    if accepted.exists():
        result = m3.read_sealed(accepted)
        m3.require(result['schema'] == SCHEMA and result['science'] == science_ref,
                   'sealed profile references different science')
        m3.verify_gate(root, root, result['gate'])
        for key, filename in [('frames', 'latency_frames.csv'), ('profile', 'latency_profile.csv')]:
            m3.check_receipt(root, result['csv'][key], root / filename)
        return

    invocation = root / 'invocations' / uuid4().hex
    try:
        m3.configure_scratch(root, invocation)
        gate = m3.run_gate(inputs.ROOT, root, invocation)
        m3.verify_gate(root, root, gate)
        details = dict(schema=SCHEMA, science=science_ref, gate=gate, sources_sha256=_sources_digest())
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
    from analysis import phase3a_inputs as inputs

    m3.require(Path.cwd() == inputs.ROOT == m3.SOURCE and inputs.OUT.is_dir()
               and inputs.OUT.resolve() == inputs.OUT, 'run from the canonical Phase 3A project root')
    if args.child is not None:
        _child(inputs, args.child)
        return
    lock_path = m3.target(inputs.OUT, inputs.OUT / '.lock')
    with lock_path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _run(inputs, lock.fileno())


if __name__ == '__main__':
    main()
