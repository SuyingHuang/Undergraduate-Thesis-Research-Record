"""Phase 1.1 S1/42 serial latency profile.

Formal entry point::

    python -B -u -m analysis.phase11_latency

The parent follows the M3 serial-profile recipe: it loads the pinned GPU
environment, runs the formal gate, acquires one exclusive quiet physical core,
launches one ``taskset`` child, polls ``nvidia-smi`` every two seconds and
applies the unchanged ``m3.profile_acceptance`` (including the strict 5% CPU
residual and foreign GPU-PID checks).  The child executes the four measured
S1/seed42 methods sequentially on the real [0, 96) prefix, reloads the matched
P0/M2 actor before every method and compares the relabelled 96 frames with the
formal prefix using ``m3.compare_profile``.

The two historical load-aware methods are never re-executed here.  Their
Phase 1 chunks are read through the unified ``OUT/science.json`` index under
the names ``LoadAware_DropDuplicate`` and ``MultiScale_LoadAware_DropDuplicate``.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import numbers
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
import traceback
from itertools import count, product
from statistics import fmean
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

from analysis import run_v2_milestone3_realistic as m3


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results/v2_physical_scaling_20261205'
OUT = RESULTS / 'phase1_candidate_ablation_v2_5seed'
OLD = RESULTS / 'phase1_candidate_ablation_5seed'
OLD_SCIENCE_SHA256 = (
    'cd9298372eda0303facb156679cfb37c31df80446993d1d9f151aecb8ba82477')

METHODS = ('Baseline', 'MultiScale', 'LoadAware', 'MultiScale_LoadAware')
ALL_METHODS = METHODS + (
    'LoadAware_DropDuplicate', 'MultiScale_LoadAware_DropDuplicate')
PHASE1_METHODS = {
    'Baseline': 'Baseline',
    'MultiScale': 'MultiScale',
    'LoadAware_DropDuplicate': 'LoadAware',
    'MultiScale_LoadAware_DropDuplicate': 'MultiScale_LoadAware',
}
PHASE11_METHODS = ('LoadAware', 'MultiScale_LoadAware')
SCENARIOS = ('legacy', 'S1', 'S2', 'S3')
SEEDS = (42, 123, 456, 789, 1000)
PROFILE_SCENARIO = 'S1'
PROFILE_SEED = 42
PREFIX_FRAMES = 96
PROFILE_RANGE = (64, 96)
MEASURED_FRAMES = PROFILE_RANGE[1] - PROFILE_RANGE[0]
LATENCY_LIMIT_MS = m3.LATENCY_LIMIT_MS
SCHEMA = 'phase11-serial-latency-v1'

FRAME_COMPONENTS = (
    'decision_ms', 'dnn_forward_ms', 'training_ms', 'frame_elapsed_ms',
    'score_batch_ms', 'commit_ms', 'topk_construct_ms', 'first_batch_ms',
    'priority_ms', 'neighbor_batch_ms', 'candidate_generation_ms',
)
EXTRA_COMPONENTS = (
    'score_batch_ms', 'commit_ms', 'topk_construct_ms', 'first_batch_ms',
    'priority_ms', 'neighbor_batch_ms',
)


def require(condition, message):
    m3.require(condition, message)


def _step2():
    from analysis import run_v2_physical_step2_benchmark as module
    return module


def _sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _chunk_path(root, scenario, seed, method):
    require(scenario in SCENARIOS and seed in SEEDS and method in ALL_METHODS,
            f'invalid science chunk key: {(scenario, seed, method)}')
    return root / 'chunks' / scenario / f'seed{seed}' / f'{method}.json'


def _source_header():
    old_path, new_path = OLD / 'science.json', OUT / 'science.json'
    require(old_path.is_file(), f'missing historical science index: {old_path}')
    require(_sha256_file(old_path) == OLD_SCIENCE_SHA256,
            'historical science.json SHA-256 changed')
    require(new_path.is_file(), f'missing Phase 1.1 science index: {new_path}')
    old, new = m3.read_sealed(old_path), m3.read_sealed(new_path)
    m3.verify_gate(OLD, OLD, old['gate'])
    m3.verify_gate(OUT, OUT, new['gate'])
    require(isinstance(old.get('identity'), str)
            and isinstance(new.get('identity'), str),
            'science identity is missing')
    require(len(old.get('chunks', {}))
            == len(SCENARIOS) * len(SEEDS) * len(PHASE1_METHODS),
            'historical chunk product is incomplete')
    require(len(new.get('chunks', {})) == len(SCENARIOS) * len(SEEDS) * len(ALL_METHODS),
            'Phase 1.1 science index must cover six methods and four scenarios')
    return old, new


def load_science(wanted=None):
    """Verify every unified science chunk and return selected formal records.

    Historical Phase 1 chunks are checked with their original receipt, path,
    method and identity.  They are never re-sealed.  Phase 1.1 chunks are
    checked with the Phase 1.1 identity.  ``wanted`` is a set of
    ``(scenario, seed, method)`` triples whose full records are returned.
    """
    old, new = _source_header()
    wanted = set(wanted or ())
    docs, keys = {}, []
    source_identity = {'phase1': old['identity'], 'phase11': new['identity']}
    for scenario, seed, method in product(SCENARIOS, SEEDS, ALL_METHODS):
        key = f'{scenario}/{seed}/{method}'
        require(key in new['chunks'], f'unified science chunk is missing: {key}')
        entry = new['chunks'][key]
        require(isinstance(entry, dict)
                and entry.get('source') in source_identity
                and isinstance(entry.get('source_method'), str)
                and isinstance(entry.get('identity'), str)
                and isinstance(entry.get('chunk'), dict),
                f'unified science chunk metadata is invalid: {key}')
        if method in PHASE1_METHODS:
            source, source_method, root = 'phase1', PHASE1_METHODS[method], OLD
        else:
            source, source_method, root = 'phase11', method, OUT
        require(entry['source'] == source, f'science source differs: {key}')
        require(entry['source_method'] == source_method,
                f'science source_method differs: {key}')
        require(entry['identity'] == source_identity[source],
                f'science source identity differs: {key}')
        if source == 'phase1':
            old_key = f'{scenario}/{seed}/{source_method}'
            require(old_key in old['chunks'],
                    f'historical science chunk is missing: {old_key}')
            require(entry['chunk'] == old['chunks'][old_key],
                    f'unified science receipt differs from the historical receipt: {key}')
        path = _chunk_path(root, scenario, seed, source_method)
        m3.check_receipt(root, entry['chunk'], path)
        doc = m3.read_sealed(path)
        require(doc.get('identity') == source_identity[source],
                f'chunk identity differs from its source: {path}')
        require(doc.get('job') == [scenario, seed, source_method],
                f'chunk job differs from its source name: {path}')
        records = doc.get('records')
        require(isinstance(records, list) and len(records) >= PREFIX_FRAMES,
                f'formal chunk is shorter than the latency prefix: {path}')
        if (scenario, seed, method) in wanted:
            docs[(scenario, seed, method)] = {
                'source': source, 'source_method': source_method,
                'chunk': entry['chunk'], 'identity': entry['identity'],
                'formal_frames': len(records), 'records': records,
            }
        keys.append(key)
    require(len(keys) == len(set(keys)) == 120,
            'unified science index does not cover the 120 expected blocks')
    require(set(docs) == wanted, 'requested formal science records were not found')
    return {'old': old, 'new': new, 'docs': docs, 'keys': keys}


def _number(value, where):
    require(not isinstance(value, bool) and isinstance(value, numbers.Real)
            and math.isfinite(float(value)), f'non-finite latency value at {where}')
    return float(value)


def _percentile(values, fraction):
    values = sorted(values)
    require(values, 'cannot compute a percentile of an empty sample')
    if len(values) == 1:
        return values[0]
    position = (len(values) - 1) * fraction
    lower = int(math.floor(position))
    upper = min(lower + 1, len(values) - 1)
    weight = position - lower
    return values[lower] * (1.0 - weight) + values[upper] * weight


def _frame_payload(method, rows, timings):
    require(len(rows) == len(timings) == PREFIX_FRAMES,
            f'latency trajectory length differs for {method}')
    payload = []
    for frame in range(*PROFILE_RANGE):
        row, timing = rows[frame], timings[frame]
        item = {'method': method, 'frame': frame}
        for field in ('decision_ms', 'dnn_forward_ms', 'training_ms',
                      'frame_elapsed_ms'):
            item[field] = _number(row.get(field), f'{method} frame {frame} {field}')
        for field in EXTRA_COMPONENTS:
            if field == 'neighbor_batch_ms':
                # An exhausted neighborhood is the only legitimate zero timing.
                value = timing.get(field, 0.0)
            else:
                require(field in timing,
                        f'missing {field} for {method} frame {frame}')
                value = timing[field]
            item[field] = _number(value, f'{method} frame {frame} {field}')
            require(item[field] >= 0.0,
                    f'negative {field} for {method} frame {frame}')
        # Generation, scoring and commit are disjoint clocks.  Generation is
        # the sum of the four generation phases only, never a residual.
        item['candidate_generation_ms'] = math.fsum(
            item[field] for field in ('topk_construct_ms', 'first_batch_ms',
                                      'priority_ms', 'neighbor_batch_ms'))
        payload.append(item)
    return payload


def write_latency_csvs(frames):
    require(set(frames) == set(METHODS), 'latency frame product differs')
    header = ('method,frame,' + ','.join(FRAME_COMPONENTS))
    lines = [header]
    expected_frames = list(range(*PROFILE_RANGE))
    for method in METHODS:
        items = frames[method]
        require(len(items) == MEASURED_FRAMES
                and [item['frame'] for item in items] == expected_frames,
                f'latency frames differ for {method}')
        for item in items:
            require(item['method'] == method, 'latency frame method differs')
            values = ','.join(format(_number(item[field], f'{method} {field}'),
                                     '.12g') for field in FRAME_COMPONENTS)
            lines.append(f'{method},{item["frame"]},{values}')
    frames_path = OUT / 'latency_frames.csv'
    m3.write_atomic(OUT, frames_path, ('\n'.join(lines) + '\n').encode())

    header = 'method,component,n,mean_ms,p50_ms,p95_ms,max_ms,le_150_rate'
    lines = [header]
    for method in METHODS:
        for component in FRAME_COMPONENTS:
            values = [_number(item[component], f'{method} {component}')
                      for item in frames[method]]
            lines.append(','.join((
                method, component, str(len(values)),
                format(fmean(values), '.12g'),
                format(_percentile(values, .50), '.12g'),
                format(_percentile(values, .95), '.12g'),
                format(max(values), '.12g'),
                format(sum(value <= LATENCY_LIMIT_MS for value in values) / len(values),
                       '.12g'),
            )))
    profile_path = OUT / 'latency_profile.csv'
    m3.write_atomic(OUT, profile_path, ('\n'.join(lines) + '\n').encode())
    return {'frames': m3.receipt(OUT, frames_path),
            'profile': m3.receipt(OUT, profile_path)}


class _FrameRecorder:
    """Collect component clocks beside the M3 rows, never inside them."""

    def __init__(self, decoder_cls):
        self.decoder_cls = decoder_cls
        self.frames = []
        self.current = None
        self._patchers = []

    def _begin(self):
        if self.current is not None:
            self.frames.append(self.current)
        # Every clock except an empty neighbor batch must be observed; a
        # missing key is reported instead of being silently recorded as zero.
        self.current = {'neighbor_batch_ms': 0.0}

    def _add(self, name, started):
        require(self.current is not None, 'latency component outside a trajectory frame')
        self.current[name] = (self.current.get(name, 0.0)
                              + (time.perf_counter() - started) * 1000.0)

    def _install(self, target, name, replacement):
        patcher = patch.object(target, name, replacement)
        patcher.start()
        self._patchers.append(patcher)

    def __enter__(self):
        from analysis import v2_hybrid_search as hybrid
        self._hybrid = hybrid
        original_select = hybrid.Milestone2Agent.select_action
        original_score = hybrid.Milestone2Agent._score_batch
        original_priority = hybrid.Milestone2Agent._priority
        original_neighbor = hybrid.HybridSearchDecoder.neighbor_batch
        original_topk = hybrid.TopKDecoder
        original_decoder_init = self.decoder_cls.__init__
        original_commit = self.policy._commit

        def timed_select(instance, *args, **kwargs):
            self._begin()
            return original_select(instance, *args, **kwargs)

        def timed_score(instance, *args, **kwargs):
            started = time.perf_counter()
            try:
                return original_score(instance, *args, **kwargs)
            finally:
                self._add('score_batch_ms', started)

        def timed_priority(instance, *args, **kwargs):
            started = time.perf_counter()
            try:
                return original_priority(instance, *args, **kwargs)
            finally:
                self._add('priority_ms', started)

        def timed_neighbor(instance, *args, **kwargs):
            started = time.perf_counter()
            try:
                return original_neighbor(instance, *args, **kwargs)
            finally:
                self._add('neighbor_batch_ms', started)

        def timed_topk(*args, **kwargs):
            started = time.perf_counter()
            try:
                return original_topk(*args, **kwargs)
            finally:
                self._add('topk_construct_ms', started)

        def timed_decoder_init(instance, *args, **kwargs):
            started = time.perf_counter()
            try:
                return original_decoder_init(instance, *args, **kwargs)
            finally:
                self._add('first_batch_ms', started)

        def timed_commit(*args, **kwargs):
            started = time.perf_counter()
            try:
                return original_commit(*args, **kwargs)
            finally:
                self._add('commit_ms', started)

        self._install(hybrid.Milestone2Agent, 'select_action', timed_select)
        self._install(hybrid.Milestone2Agent, '_score_batch', timed_score)
        self._install(hybrid.Milestone2Agent, '_priority', timed_priority)
        self._install(hybrid.HybridSearchDecoder, 'neighbor_batch', timed_neighbor)
        self._install(hybrid, 'TopKDecoder', timed_topk)
        self._install(self.decoder_cls, '__init__', timed_decoder_init)
        self._install(self.policy, '_commit', timed_commit)
        return self

    def __exit__(self, exc_type, exc, tb):
        for patcher in reversed(self._patchers):
            patcher.stop()
        self._patchers.clear()
        return False

    def flush(self):
        if self.current is not None:
            self.frames.append(self.current)
            self.current = None
        return self.frames


def _run_method(method, case, weight, p0, policy, phase1, phase11):
    name, cfg, learn = p0.configure(case, p0.ONLINE)
    require(name == p0.ONLINE, 'P0 configuration changed the online method')
    model = p0.bound_model(p0.M2, weight)
    if method in ('Baseline', 'MultiScale'):
        decoder_cls = phase1.Phase1HybridSearchDecoder
        treatment = phase1.treatment(method)
    else:
        decoder_cls = phase11.Phase1HybridSearchDecoder
        treatment = phase11.treatment(method)
    recorder = _FrameRecorder(decoder_cls)
    recorder.policy = policy
    with patch.object(policy, '_configured', return_value=(cfg, learn)), \
            patch.object(policy, '_TaskDelayObserver', p0.Observer):
        with treatment:
            with recorder:
                rows = policy.run_trajectory(
                    case, p0.ONLINE, model=model, profile=True)
    timings = recorder.flush()
    require(len(rows) == len(timings) == PREFIX_FRAMES,
            f'trajectory or timing length differs for {method}')
    for row in rows:
        row['method'] = method
    return rows, timings


def _other_gpu_process(entries, pid):
    return any(line.split(',', 1)[0].strip() != str(pid) for line in entries)


def profile_worker(root, attempt, directory, request, core, methods):
    step2 = _step2()
    cpu = core['cpu']
    require(os.sched_getaffinity(0) == {cpu}
            and os.sched_getaffinity(os.getppid()).isdisjoint(core['siblings'])
            and all(core[key] == value for key, value in step2.core_topology(cpu).items()),
            'child is outside the exclusive physical profile core')
    initial = m3.gpu_occupants()
    if initial:
        return {'contention': 'pinned GPU occupied before profiling',
                'gpu_initial': initial}
    gate_path = m3.verify_gate(root, attempt, request['gate'])
    hardware = m3.initialize_cuda(root, attempt, request['gate'])
    pid = os.getpid()

    from analysis import p0_experiment as p0
    from analysis import v2_milestone3_policy as policy
    from analysis import v2_milestone3_scenarios as sc
    from analysis import phase1_candidate_search as phase1
    from analysis import phase11_search as phase11

    require(tuple(phase1.METHODS) == METHODS, 'Phase 1 method matrix changed')
    require(tuple(phase11.METHODS) == METHODS, 'Phase 1.1 method matrix changed')
    p0.init_worker(str(gate_path))
    case = sc.legacy_case(PROFILE_SCENARIO, PROFILE_SEED, PREFIX_FRAMES)
    require(case.scenario == PROFILE_SCENARIO and case.seed == PROFILE_SEED
            and len(case.workloads) == len(case.hashes) == PREFIX_FRAMES,
            'latency case identity differs')
    wanted = {(PROFILE_SCENARIO, PROFILE_SEED, method) for method in methods}
    science = load_science(wanted=wanted)
    manifest = p0.manifest()
    weight = manifest['identity']['weights'][f'HierAttn/seed{PROFILE_SEED}']
    chunks, frames, equivalence = {}, {}, {}
    probes, gpu, method_cpu = {}, {}, {}
    ticks0, usage0 = step2.cpu_ticks(), step2.cpu_usage(resource.RUSAGE_SELF)

    def snapshot(method, point):
        before = step2.cpu_usage(resource.RUSAGE_CHILDREN)
        entries = m3.gpu_occupants()
        probes.setdefault(method, {})[point] = step2.cpu_usage_seconds(
            before, step2.cpu_usage(resource.RUSAGE_CHILDREN))
        gpu.setdefault(method, {})[point] = entries
        if _other_gpu_process(entries, pid):
            raise m3.ProfileContention(
                f'unexpected compute PID on the pinned GPU: {entries}')

    try:
        for method in methods:
            ticks, usage = step2.cpu_ticks(), step2.cpu_usage(resource.RUSAGE_SELF)
            snapshot(method, 'before')
            rows, timings = _run_method(method, case, weight, p0, policy,
                                        phase1, phase11)
            snapshot(method, 'after')
            method_cpu[method] = {
                'occupancy': step2.occupancy(
                    ticks, step2.cpu_ticks(), core['online_siblings']),
                'self_before': usage,
                'self_after': step2.cpu_usage(resource.RUSAGE_SELF),
            }
            require(os.sched_getaffinity(0) == {cpu},
                    f'profile affinity drift after {method}')
            job = (PROFILE_SCENARIO, PROFILE_SEED, method)
            formal = science['docs'][job]
            # compare_profile keeps every non-clock scientific field; normalize
            # live NumPy scalars exactly as M3 archive replay does.
            comparison_rows = policy._archive_comparison_value(rows)
            matched = m3.compare_profile(
                job, comparison_rows,
                policy._archive_comparison_value(formal['records']))
            require(matched == PREFIX_FRAMES,
                    f'formal prefix parity differs for {method}')
            frames[method] = _frame_payload(method, comparison_rows, timings)
            chunks[method] = {
                'source': formal['source'],
                'source_method': formal['source_method'],
                'chunk': formal['chunk'],
                'identity': formal['identity'],
                'formal_frames': formal['formal_frames'],
            }
            equivalence[method] = {
                'job': list(job),
                'compared_frames': matched,
                'formal_frames': formal['formal_frames'],
                'prefix_range': [0, PREFIX_FRAMES],
                'measurement_range': list(PROFILE_RANGE),
                'status': 'exact',
            }
    except m3.ProfileContention as error:
        return {'contention': str(error), 'gpu_initial': initial,
                'gpu_by_method': gpu}

    return {
        'hardware': hardware,
        'core': core,
        'pid': pid,
        'affinity': [cpu],
        'gpu_initial': initial,
        'gpu_by_method': gpu,
        'chunks': chunks,
        'frames': frames,
        'equivalence': equivalence,
        'method_cpu': method_cpu,
        'occupancy_during': step2.occupancy(
            ticks0, step2.cpu_ticks(), core['online_siblings']),
        'accounting': {
            'clock_ticks_per_second': os.sysconf('SC_CLK_TCK'),
            'self_before': usage0,
            'self_after': step2.cpu_usage(resource.RUSAGE_SELF),
            'nvidia_smi_seconds': probes,
        },
        'science': {
            'sha256': _sha256_file(OUT / 'science.json'),
            'identity': science['new']['identity'],
            'chunks': len(science['keys']),
        },
    }


def read_response(root, directory, request_ref, response_ref):
    request_path, response_path = directory / 'request.json', directory / 'response.json'
    request = m3.read_sealed(m3.check_receipt(root, request_ref, request_path))
    response = m3.read_sealed(m3.check_receipt(root, response_ref, response_path))
    require(response['request'] == request_ref,
            f'child response request differs: {directory}')
    return request, response['data']


def launch_child(project, root, attempt, directory, details, lock_fd, *, cpu):
    request_path = directory / 'request.json'
    request_ref = m3.seal(root, request_path,
                          {'stage': 'latency', 'phase': 'profile', **details})
    command = [sys.executable, '-B', '-P', '-m', 'analysis.phase11_latency',
               '--child', str(request_path.relative_to(attempt))]
    command[:0] = ['taskset', '--cpu-list', str(cpu)]
    samples = []
    options = {'cwd': project, 'env': m3.child_env(project),
               'pass_fds': (lock_fd,)}
    with subprocess.Popen(command, **options) as process:
        try:
            while True:
                try:
                    process.wait(timeout=2)
                    break
                except subprocess.TimeoutExpired:
                    entries = m3.gpu_occupants()
                    samples.append({'monotonic_seconds': time.monotonic(),
                                    'entries': entries})
                    if _other_gpu_process(entries, process.pid):
                        m3.seal(root, directory / 'gpu_interference.json',
                                {'pid': process.pid, 'samples': samples})
                        raise m3.ProfileContention(
                            f'pinned GPU compute PID interference: {entries}')
            require(process.returncode == 0,
                    f'profile child exit status: {process.returncode}; '
                    f'failure logs are under {directory}')
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
    response_ref = m3.receipt(root, directory / 'response.json')
    _, data = read_response(root, directory, request_ref, response_ref)
    return data, {'request': request_ref, 'response': response_ref}, samples


def child(project, root, attempt, relative):
    path = m3.contained(root, attempt / relative)
    directory = path.parent
    binding = m3.receipt(root, path)
    request = m3.read_sealed(path)
    require(request.get('stage') == 'latency'
            and request.get('phase') == 'profile'
            and path.name == 'request.json',
            'invalid internal latency request')
    gate = m3.verify_gate(root, attempt, request['gate'])
    invocation = gate.parent
    require(directory.parent == invocation / 'latency' and directory.name.isdigit(),
            f'child request is outside the expected latency namespace: {path}')
    m3.configure_scratch(root, directory)
    try:
        require(request.get('methods') == list(METHODS),
                'latency request method matrix differs')
        require(request.get('source_sha256') == m3.checksum(m3.source_snapshot()),
                'latency source snapshot changed before the child ran')
        require(request.get('science_sha256') == _sha256_file(OUT / 'science.json'),
                'latency science index changed before the child ran')
        data = profile_worker(root, attempt, directory, request,
                              request['core'], tuple(request['methods']))
        m3.check_receipt(root, binding, path)
        m3.seal(root, directory / 'response.json',
                {'request': binding, 'data': data})
        print(f'latency child sealed {directory}', flush=True)
    except BaseException:
        m3.write_atomic(root, directory / f'failure.{uuid4().hex}.log',
                        traceback.format_exc().encode())
        raise


def serial_profile(project, root, attempt, invocation, details, lock_fd):
    step2 = _step2()
    accepted = attempt / 'provenance' / 'latency_profile.json'
    if accepted.exists():
        result = m3.read_sealed(accepted)
        m3.verify_gate(root, attempt, result['gate'])
        require(result['science_sha256'] == _sha256_file(OUT / 'science.json'),
                'sealed latency profile refers to another science index')
        print(f'latency profile already sealed: {accepted}', flush=True)
        return result, m3.receipt(root, accepted)
    rejected = []

    def progress(phase, **evidence):
        print(f'{phase}: {evidence["reason"]}', flush=True)

    for index in count(1):
        directory = invocation / 'latency' / f'{index:04d}'
        try:
            with step2.acquire_profile_core(
                    root, directory, progress) as (core, before, before_ref, failures):
                data, launch, samples = launch_child(
                    project, root, attempt, directory, dict(details, core=core),
                    lock_fd, cpu=core['cpu'])
                after = step2.sample_core(core)
            estimates = m3.profile_acceptance(
                SimpleNamespace(profile_methods=METHODS), data, core, before,
                after, samples)
            occupancy = m3.seal(root, directory / 'occupancy.json',
                                {'before': before, 'after': after, 'gpu': samples})
            csv_receipts = write_latency_csvs(data['frames'])
            result = {
                'schema': SCHEMA,
                'gate': details['gate'],
                'directory': directory.relative_to(attempt).as_posix(),
                'launch': launch,
                'before': before_ref,
                'occupancy': occupancy,
                'estimates': estimates,
                'methods': list(METHODS),
                'frames': PREFIX_FRAMES,
                'measurement_range': list(PROFILE_RANGE),
                'limiting_threshold_ms': LATENCY_LIMIT_MS,
                'science_sha256': details['science_sha256'],
                'science_identity': details['science_identity'],
                'equivalence': data['equivalence'],
                'chunks': data['chunks'],
                'csv': csv_receipts,
                'rejected': rejected,
                'acquisition_failures': failures,
            }
            return result, m3.seal(root, accepted, result)
        except m3.ProfileContention as error:
            rejected.append(m3.seal(root, directory / 'contention.json',
                                    {'reason': str(error)}))
            print(f'latency trial {index} rejected due to contention; '
                  f'retrying after {step2.PROFILE_POLL_SECONDS}s: {error}', flush=True)
            time.sleep(step2.PROFILE_POLL_SECONDS)


def run(lock_fd):
    m3.gpu_environment()
    require(Path.cwd() == ROOT and OUT.resolve() == OUT and OLD.resolve() == OLD,
            'invalid project root or latency namespace')
    from analysis import phase1_candidate_search as phase1
    from analysis import phase11_search as phase11
    require(tuple(phase1.METHODS) == METHODS, 'Phase 1 method matrix changed')
    require(tuple(phase11.METHODS) == METHODS, 'Phase 1.1 method matrix changed')
    old, new = _source_header()
    invocation = OUT / 'invocations' / uuid4().hex
    gate = m3.run_gate(ROOT, OUT, invocation)
    m3.verify_gate(OUT, OUT, gate)
    sources = m3.source_snapshot()
    details = {
        'source_sha256': m3.checksum(sources),
        'science_sha256': _sha256_file(OUT / 'science.json'),
        'science_identity': new['identity'],
        'old_science_sha256': OLD_SCIENCE_SHA256,
        'old_science_identity': old['identity'],
        'methods': list(METHODS),
        'frames': PREFIX_FRAMES,
        'measurement_range': list(PROFILE_RANGE),
        'gate': gate,
    }
    result, receipt = serial_profile(ROOT, OUT, OUT, invocation, details, lock_fd)
    print('latency profile sealed', (OUT / 'provenance' / 'latency_profile.json').relative_to(ROOT),
          json.dumps(receipt, sort_keys=True), flush=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--child', metavar='REQUEST',
                        help='internal child request path relative to the output root')
    parser.add_argument('--project-root', default=None,
                        help='optional canonical project root check')
    args = parser.parse_args(argv)
    if args.project_root is not None:
        require(Path(args.project_root).resolve() == ROOT,
                'project root differs from the module checkout')
    if args.child:
        child(ROOT, OUT, OUT, args.child)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(lock.fileno())


if __name__ == '__main__':
    main()
