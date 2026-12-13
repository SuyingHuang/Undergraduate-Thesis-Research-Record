"""Profile the sealed Phase 3D S1/legacy prefixes on the exclusive M3 core."""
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
from itertools import count, product
from pathlib import Path
from statistics import fmean
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

from analysis import phase2_latency as phase2
from analysis import phase3a_latency as phase3a
from analysis import phase3b_latency as phase3b
from analysis import phase3c_latency as phase3c
from analysis import run_v2_milestone3_realistic as m3
from analysis.phase3a_run import _read_protocol
from analysis.phase3b_latency import MEMORY_COLUMNS
from analysis.phase3c_history import _peak_logs

SCHEMA = 'phase3d-serial-latency-v1'
WINDOWS, PREFIX_FRAMES = phase3c.WINDOWS, phase3c.PREFIX_FRAMES
ADDED_CLOCKS = ('pressure_ms', 'order_ms', 'search_schedule_ms')
COMPONENTS = (*phase3c.COMPONENTS, *ADDED_CLOCKS)
ARTIFACTS = dict(phase3b.ARTIFACTS, resources='resource_usage.csv')
STATION_CACHE = ('bs_cache_requested', 'bs_cache_hits', 'bs_cache_misses', 'bs_cache_coalesced')
COUNTS = ('candidate_budget', 'candidate_count', 'candidate_requests', 'search_calls',
          'score_calls', 'bs_opt_calls', 'leo_opt_calls', 'candidate_cache_hits',
          'duplicate_inputs', 'truncated', *STATION_CACHE)
SCHEDULE_BASIS = (
    'Decision residual after forward, timed generation, scoring, head and probability clocks for N; '
    'after scoring and order for C. Includes uninstrumented decision work and synchronization.'
)
MEASUREMENT_BASIS = {
    **phase3c.MEASUREMENT_BASIS,
    'pressure_ms': 'pressure work inside quota_decode_ms',
    'order_ms': 'teacher visit plan construction inside candidate_generation_ms',
    'search_schedule_ms': SCHEDULE_BASIS,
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
    science = (m3.module('phase3d_run').load_science() if validate_science else m3.read_sealed(path))
    m3.check_receipt(root, science_ref, path)
    m3.verify_gate(root, root, science['gate'])
    manifest = m3.module('phase3b_inputs').OUT / 'checkpoint_manifest.json'
    evidence = dict(protocol_sha256=digest, science=science_ref,
                    checkpoint_manifest=m3.receipt(inputs.ROOT, manifest),
                    latency_source=m3.receipt(inputs.ROOT, Path(__file__).resolve()))
    return protocol, science, evidence


def _check_frozen(observed, expected):
    m3.require(all(value == expected.get(key) for key, value in observed.items()),
               'Phase 3D frozen inputs changed')


def _compare_prefix(job, rows, formal, weight, head_sha, step2):
    clocks = (*phase3c.DECISION_CLOCKS, 'pressure_ms', 'order_ms')
    with patch.object(phase3c, 'DECISION_CLOCKS', clocks):
        phase3c._compare_prefix(job, rows, formal, weight, head_sha, step2)


def _teacher_trajectory(adapter, case, method, channel_seed):
    from analysis import v2_milestone3_policy as policy

    play = policy._play
    timings = []

    def record_play(case, name, cfg, env, agent, *args, **kwargs):
        commit = policy._commit
        solve = agent.bs_opt._solve_candidate_groups
        misses = 0

        def count_pending(load, *args, **kwargs):
            nonlocal misses
            misses += len(load)
            return solve(load, *args, **kwargs)

        def timed_commit(*args, **kwargs):
            nonlocal misses
            started = time.perf_counter()
            result = commit(*args, **kwargs)
            timings.append(dict(commit_ms=(time.perf_counter() - started) * 1000.,
                                bs_cache_misses=misses))
            misses = 0
            return result

        # Observe pending station rows without replacing the teacher's cache.
        with (patch.object(agent.bs_opt, '_solve_candidate_groups', count_pending),
              patch.object(policy, '_commit', timed_commit)):
            return play(case, name, cfg, env, agent, *args, **kwargs)

    with patch.object(policy, '_play', record_play):
        rows = adapter.trajectory(case, method, None, channel_seed, profile=True)
    m3.require(len(rows) == len(timings) == PREFIX_FRAMES, f'profile frame or clock count differs: {method}')
    return rows, timings


def _counts(row, *, teacher, station_misses=None):
    search = row['search_record']
    events, count = search['events'], row['candidate_count']
    score_calls = sum(event['scored'] for event in events)
    # C's budget exception is called once and leaves an attempt, but no event.
    rejected = search['truncated'] if teacher else 0
    requests = sum(event['requested'] for event in events) + rejected
    hits, duplicates, truncated = (search[key] for key in ('cache_hits', 'duplicate_inputs', 'truncated'))
    m3.require(1 <= count == search['used'] == len(search['candidate_path'])
               == sum(event['new'] for event in events) <= search['budget'] == 16
               and requests == count + hits + duplicates + truncated
               and (not teacher or (score_calls == count and rejected in (0, 1))),
               f'invalid candidate accounting: {row["method"]}/{row["frame"]}')
    result = dict(candidate_budget=search['budget'], candidate_count=count, candidate_requests=requests,
                  search_calls=len(events) + rejected, score_calls=score_calls,
                  bs_opt_calls=score_calls, leo_opt_calls=score_calls,
                  candidate_cache_hits=hits, duplicate_inputs=duplicates, truncated=truncated)
    cache = search.get('bs_cache')
    if teacher and station_misses is not None:
        # Each charged teacher batch visits three stations, with one row per station.
        cache = dict(requested=3 * count, misses=station_misses,
                     hits=3 * count - station_misses, coalesced=0)
    result.update(dict.fromkeys(STATION_CACHE))
    if cache is not None:
        m3.require(cache['requested'] == 3 * count
                   and cache['requested'] == cache['hits'] + cache['misses'] + cache['coalesced']
                   and all(type(cache[key]) is int and cache[key] >= 0
                           for key in ('requested', 'hits', 'misses', 'coalesced')),
                   f'invalid station cache accounting: {row["method"]}/{row["frame"]}')
        result.update({key: cache[key.removeprefix('bs_cache_')] for key in STATION_CACHE})
    else:
        m3.require(teacher, f'missing station cache ledger: {row["method"]}/{row["frame"]}')
        # Requests and zero coalescing follow from the singleton score batches.
        result.update(bs_cache_requested=3 * count, bs_cache_coalesced=0)
    return result


def _frames(inputs, job, binding, rows, timings, quota_methods):
    method = job[-1]
    teacher = method in inputs.C
    # The inherited Phase 3A formatter branches on one control name.
    with patch.object(phase3a, 'C', method if teacher else inputs.C[0]):
        frames = phase3c._frames(inputs, job, binding, rows, timings, method in quota_methods)
    for item in frames:
        frame = item['frame']
        row = rows[frame]
        where = f'{phase3a._job_key(job)}/{frame}'
        for name, enabled, parent in (
            ('order_ms', teacher, 'candidate_generation_ms'),
            ('pressure_ms', method in ('Pressure_K0', 'Pressure_K4'), 'quota_decode_ms'),
        ):
            value = row[name]
            if enabled:
                value = phase3a._duration(value, f'{where}/{name}')
                m3.require(value <= item[parent], f'{name} exceeds {parent}: {where}')
            else:
                m3.require(value is None, f'clock on an inactive component: {where}/{name}')
            item[name] = value
        disjoint = ('score_batch_ms', 'order_ms') if teacher else (
            'dnn_forward_ms', 'candidate_generation_ms', 'score_batch_ms', 'quota_head_ms', 'probability_ms')
        covered = math.fsum(item[key] or 0. for key in disjoint)
        # Roundoff is possible when subtracting independently expressed millisecond clocks.
        m3.require(covered <= item['decision_ms'] or math.isclose(covered, item['decision_ms'], rel_tol=1e-12),
                   f'scheduling clocks exceed decision time: {where}')
        item['search_schedule_ms'] = max(0., item['decision_ms'] - covered)
        item.update(_counts(row, teacher=teacher, station_misses=timings[frame].get('bs_cache_misses')))
    return frames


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

    adapter = m3.module('phase3d_policy')
    runner = m3.module('phase3d_run')
    verifier = m3.module('phase3d_verify')
    train = m3.module('phase3b_train')
    p0 = m3.module('p0_experiment')
    protocol, science, evidence = _frozen(inputs)
    _check_frozen(evidence, request)
    weights, heads = adapter.weights(), train.checkpoints()
    for name, values in (('weights', weights), ('heads', heads)):
        m3.require(m3.checksum({str(seed): value for seed, value in values.items()})
                   == m3.checksum(protocol[name]), f'loaded {name} differ from the frozen protocol')
    quota_methods = adapter.QUOTA_METHODS
    m3.require(quota_methods == inputs.N[3:] and inputs.SD == inputs.ANCHOR == (),
               'unexpected quota or training schedule')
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
            neural = method not in inputs.C
            device = 'cuda:0' if neural else 'cpu'
            weight = weights[seed] if neural else None
            head_ref = heads[seed] if method in inputs.HEAD else None
            head_sha = head_ref['head_sha256'] if head_ref is not None else None
            doc, states = runner.load_job(job, science, snapshots=False)
            metadata = dict(job=list(job), binding=binding, identity=science['identity'],
                            weight=weight, head=head_ref)
            m3.require(states is None and (doc['snapshot'] is not None) == neural
                       and all(m3.checksum(doc[field]) == m3.checksum(value) for field, value in metadata.items()),
                       f'formal chunk binding differs: {job}')
            case = inputs.case_for(scenario, replicate, frames=PREFIX_FRAMES)
            m3.require(case.scenario == phase3a.PROTOCOL_SCENARIO and case.seed == binding['policy_seed']
                       and (case.cfg.channel_backend, case.cfg.sim_frames, case.cfg.upper_objective_mode,
                            case.cfg.eval_budget, case.cfg.resource_solver, case.cfg.old_bs_policy,
                            case.cfg.I) == ('legacy', PREFIX_FRAMES, 'true_dpp', 16, 'coupled', 'legacy', 3)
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
            if neural:
                rows, timings = phase3c._trajectory(adapter, case, method, model, channel_seed, head, quota_methods)
                cuda.synchronize(device)
                peaks.update(cuda_peak_allocated_bytes=cuda.max_memory_allocated(device),
                             cuda_peak_reserved_bytes=cuda.max_memory_reserved(device))
            else:
                rows, timings = _teacher_trajectory(adapter, case, method, channel_seed)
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
            frames[key] = _frames(inputs, job, binding, rows, timings, quota_methods)
            equivalence[key] = dict(job=list(job), binding=binding, chunk=science['chunks'][key],
                                    chunk_gate=doc['gate'], weight=weight, head=head_ref,
                                    protocol_scenario=case.scenario, compute_device=device, status='exact',
                                    compared_frames=PREFIX_FRAMES, formal_frames=phase3a.FORMAL_FRAMES,
                                    prefix_head_after=rows[-1]['head_after'])
            print(f'DONE {key} {PREFIX_FRAMES} exact frames on {device}', flush=True)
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
               f'invalid Phase 3D profile request: {path}')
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
               '-B', '-P', '-m', 'analysis.phase3d_latency', '--child', request_path.relative_to(root).as_posix()]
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


def _summary(items, memory, *, teacher):
    for window in WINDOWS:
        rows = [row for row in items if row['window'] == window]
        labels = {key: rows[0][key] for key in ('scenario', 'method', *phase3a.IDENTIFIERS)}
        for subset, update in (('all', None), ('update', True), ('nonupdate', False)):
            group = rows if update is None else [row for row in rows if row['is_update'] is update]
            for component in COMPONENTS:
                values = [row[component] for row in group if row[component] is not None]
                result = dict(labels, window=window, subset=subset, component=component, n=len(values),
                              **{key: memory[key] for key in MEMORY_COLUMNS})
                if values and component == 'candidate_generation_ms':
                    result['measurement_basis'] = (phase3a.C_GENERATION if teacher
                                                   else 'sum of directly timed generation stages')
                elif values and component in MEASUREMENT_BASIS:
                    result['measurement_basis'] = MEASUREMENT_BASIS[component]
                if values:
                    result.update(mean_ms=fmean(values), p50_ms=phase2._percentile(values, .50),
                                  p95_ms=phase2._percentile(values, .95), p99_ms=phase2._percentile(values, .99),
                                  max_ms=max(values),
                                  le_150_rate=sum(v <= m3.LATENCY_LIMIT_MS for v in values) / len(values))
                yield result


def _resource_rows(inputs, science, frames, memory):
    root = inputs.OUT
    gates = {}
    observations = []
    for s, r in product(inputs.SCENARIOS, range(10)):
        for method in inputs.METHODS:
            job = (s, r, method)
            key = phase3a._job_key(job)
            path = m3.check_receipt(root, science['chunks'][key], inputs.chunk(*job))
            doc = m3.read_sealed(path)
            gate = doc['gate']
            previous_gate = gates.get(gate['path'])
            if previous_gate is None:
                m3.verify_gate(root, root, gate)
                gates[gate['path']] = gate
            else:
                m3.require(gate == previous_gate, f'inconsistent chunk gate: {key}')
            teacher = method in inputs.C
            rows = doc['records']
            m3.require(doc['job'] == list(job) and doc['identity'] == science['identity']
                       and doc['binding'] == inputs.binding(r) and len(rows) == phase3a.FORMAL_FRAMES
                       and (doc['weight'] is None) == teacher and (doc['snapshot'] is None) == teacher,
                       f'closed-loop resource binding differs: {key}')
            totals = dict.fromkeys(COUNTS, 0)
            cache_frames = budget_exhausted = updates = 0
            times = []
            for frame, row in enumerate(rows):
                m3.require(row['frame'] == frame and row['method'] == method
                           and row['compute_device'] == ('cpu' if teacher else 'cuda:0'),
                           f'closed-loop resource frame differs: {key}/{frame}')
                values = _counts(row, teacher=teacher)
                for name, value in values.items():
                    totals[name] += value or 0
                cache_frames += values['bs_cache_hits'] is not None
                budget_exhausted += values['candidate_count'] == values['candidate_budget']
                updates += row['online_updates']
                times.append(row.get('frame_elapsed_ms'))
            elapsed = math.fsum(times) if all(m3.nonnegative(t) and t > 0 for t in times) else None
            observations.append((method, key, gate['path'], totals, cache_frames, budget_exhausted, updates, elapsed))
            del doc, rows

    m3.product((item[1] for item in observations), science['chunks'], 'closed-loop resource jobs')
    peaks = _peak_logs(root, gates)
    for method in inputs.METHODS:
        jobs = [item for item in observations if item[0] == method]
        _, keys, gate_paths, totals, cache_frames, exhausted, updates, elapsed = zip(*jobs, strict=True)
        closed_frames = len(jobs) * phase3a.FORMAL_FRAMES
        measured = [row for s in phase3a.SCENARIOS
                    for row in frames[phase3a._job_key((s, phase3a.REPLICATE, method))]]
        profile_memory = [memory[phase3a._job_key((s, phase3a.REPLICATE, method))]
                          for s in phase3a.SCENARIOS]
        logged = [peaks.get(pair) for pair in zip(gate_paths, keys, strict=True)]
        memory_complete = all(value is not None for value in logged)
        timing_complete = all(value is not None for value in elapsed)
        cache_complete = sum(cache_frames) == closed_frames
        row = dict(method=method, compute_device=profile_memory[0]['compute_device'],
                   closed_loop_job_count=len(jobs), closed_loop_frames=closed_frames,
                   closed_loop_budget_per_frame=16, closed_loop_budget_exhausted_frames=sum(exhausted),
                   closed_loop_online_updates=sum(updates), closed_loop_bs_cache_observed_frames=sum(cache_frames),
                   closed_loop_peak_logged_jobs=sum(value is not None for value in logged),
                   closed_loop_throughput_timed_jobs=sum(value is not None for value in elapsed),
                   closed_loop_peak_cuda_allocated_bytes=max(value[0] for value in logged)
                   if memory_complete else None,
                   closed_loop_peak_cuda_reserved_bytes=max(value[1] for value in logged)
                   if memory_complete else None,
                   closed_loop_frames_per_second=1000 * closed_frames / math.fsum(elapsed)
                   if timing_complete else None,
                   profile_job_count=len(profile_memory), profile_prefix_frames=len(profile_memory) * PREFIX_FRAMES,
                   profile_measured_frames=len(measured))
        for name in COUNTS:
            missing = name in ('bs_cache_hits', 'bs_cache_misses') and not cache_complete
            row[f'closed_loop_{name}'] = None if missing else sum(item[name] for item in totals)
            row[f'profile_measured_{name}'] = sum(item[name] for item in measured)
        for name in MEMORY_COLUMNS:
            row[f'profile_{name}'] = max((item[name] for item in profile_memory if item[name] is not None),
                                        default=None)
        yield row


def _write_csvs(inputs, staging, science, frames, memory):
    jobs = list(phase3a._profile_jobs(inputs))
    keys = [phase3a._job_key(job) for job in jobs]
    m3.product(frames, keys, 'profile CSV jobs')
    m3.product(memory, keys, 'profile memory jobs')
    expected = [(frame, window) for window, limits in WINDOWS.items() for frame in range(*limits)]
    for key in keys:
        m3.require([(row['frame'], row['window']) for row in frames[key]] == expected,
                   f'profile frame range differs: {key}')
    m3.require(sum(map(len, frames.values())) == 2880, 'profile must contain 2880 measured frames')
    frame_columns = ('scenario', 'method', 'frame', *phase3b.COMPONENTS, *phase3a.IDENTIFIERS,
                     'window', 'is_update', *phase3c.EXTRA_CLOCKS, *ADDED_CLOCKS, *COUNTS)
    summary_columns = ('scenario', 'method', 'component', 'n', 'mean_ms', 'p50_ms', 'p95_ms', 'p99_ms', 'max_ms',
                       'le_150_rate', *phase3a.IDENTIFIERS, 'measurement_basis', *MEMORY_COLUMNS, 'window', 'subset')

    def full_precision(rows):
        for row in rows:
            yield {key: repr(value) if type(value) is float else value for key, value in row.items()}

    phase3a._csv(staging, ARTIFACTS['frames'], frame_columns,
                 full_precision(row for key in keys for row in frames[key]))
    phase3a._csv(staging, ARTIFACTS['profile'], summary_columns,
                 full_precision(row for key, job in zip(keys, jobs, strict=True)
                                for row in _summary(frames[key], memory[key], teacher=job[-1] in inputs.C)))
    resources = list(_resource_rows(inputs, science, frames, memory))
    phase3a._csv(staging, ARTIFACTS['resources'], tuple(resources[0]), full_precision(resources))
    return {key: phase3b._publish_once(inputs.OUT, staging / filename, inputs.OUT / filename)
            for key, filename in ARTIFACTS.items()}


def _check_chunks(inputs, science, equivalence):
    jobs = list(phase3a._profile_jobs(inputs))
    m3.product(equivalence, map(phase3a._job_key, jobs), 'profile prefix matches')
    for job in jobs:
        key = phase3a._job_key(job)
        record = equivalence[key]
        device = 'cpu' if job[-1] in inputs.C else 'cuda:0'
        m3.require(record['job'] == list(job) and record['binding'] == inputs.binding(job[1])
                   and record['chunk'] == science['chunks'][key] and record['status'] == 'exact'
                   and record['protocol_scenario'] == phase3a.PROTOCOL_SCENARIO
                   and record['compute_device'] == device and record['compared_frames'] == PREFIX_FRAMES
                   and record['formal_frames'] == phase3a.FORMAL_FRAMES,
                   f'profile equivalence differs: {job}')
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
    csv_receipts = _write_csvs(inputs, staging, science, data['frames'], data['memory'])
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
                    training='update wall time covers the backbone learner',
                    unavailable='blank when the component did not run; n counts observed frames',
                    cuda='M3 synchronizes frames, decisions and updates; CUDA substage clocks synchronize',
                    memory='PyTorch CUDA allocator peaks in bytes per job over [0, 320); '
                           'peak counters reset before each CUDA trajectory; reserved blocks may carry over'),
        resources=dict(
            closed_loop='All 80 sealed 512-frame jobs per method; counters sum across frames.',
            closed_loop_memory='Maximum from a complete set of original runner DONE logs.',
            score_calls='Charged nonempty batches; each batch calls the BS and LEO solver once.',
            search_calls='Ledger calls include cache-only calls and the rejected final C attempt.',
            station_cache='N uses the archived BS cache ledger. For C, singleton score batches provide '
                          'station requests, and the profile counts rows pending a BS solve.',
            profile='Measured counters cover early and warm windows. CUDA peaks cover the full prefix.')))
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

    for filename in ARTIFACTS.values():
        path = m3.contained(root, root / filename)
        m3.require(not path.exists(), f'profile CSV already exists without an accepted seal: {path}')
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
    inputs = m3.module('phase3d_inputs')
    m3.require(Path.cwd() == inputs.ROOT == m3.SOURCE and inputs.OUT.is_dir()
               and inputs.OUT.resolve() == inputs.OUT, 'run from the canonical Phase 3D project root')
    if args.child is not None:
        _child(inputs, args.child)
        return
    with m3.target(inputs.OUT, inputs.OUT / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _run(inputs, lock.fileno())


if __name__ == '__main__':
    main()
