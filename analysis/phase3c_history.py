"""Audit Phase 3C replay batches, update timing and resource use on CPU.

Frames are zero-based. An update follows the commit in its frame. Archived
feature hashes describe that update's original device, while CPU hashes and
CPU backbone gradients come from replaying the verified tensors and inputs.
"""

import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import csv
from itertools import islice
import math
from multiprocessing import get_context
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

from analysis import run_v2_milestone3_realistic as m3
from analysis.phase3a_replay import _csv_value


FILES = ('online_update_history.csv', 'quota_update_history.csv', 'quota_labels.csv', 'resource_usage.csv')
FRAMES = 512
CONTROL = 'C_trueDPP_b16'
DONE = re.compile(r"\S+ DONE (\S+) \d+(?:\.\d+)?s gpu=.+ peak_allocated_bytes=(\d+) peak_reserved_bytes=(\d+)")


def _init_cpu(science):
    from analysis.run_v2_physical_step2_benchmark import configure_threads

    global _science
    _science = science
    configure_threads()


def _label(replayed, row, where):
    import numpy as np

    from analysis.phase3c_online import _tensor_hash, label
    from analysis.v2_milestone3_policy import _legacy_route_masks

    work, action = replayed['work'], replayed['action']
    b, local = action['b'], action['l']
    bs_ok, sat_ok = _legacy_route_masks(replayed['env'], work, replayed['rates'])
    optional, n, y = label(work, local, b, bs_ok, sat_ok)
    eligible = (work > 0) & (local == 0) & sat_ok
    forced = eligible & ~bs_ok
    forced_by_site = forced.sum(axis=1).tolist()
    m3.require(replayed['frame'] == row['frame'] and row['true_dpp_accepted'] is True
               and np.array_equal(eligible, row['eligible_sat_mask'])
               and np.array_equal(forced, row['forced_sat_mask'])
               and np.array_equal(optional, replayed['optional'])
               and np.array_equal(n, replayed['n']) and np.array_equal(y, replayed['y'])
               and np.array_equal(b, row['action']['b']) and not b[forced].any()
               and int(forced.sum()) == row['forced_sat_users_count']
               and int(y.sum()) == row['selected_optional_k']
               and (y + forced.sum(axis=1)).tolist() == row['leo_users_by_bs'],
               f'committed replay label differs at {where}')
    state = replayed['state'][0]
    payload = dict(frame=row['frame'], state_sha256=_tensor_hash(state), optional=optional.tolist(),
                   n=n.tolist(), y=y.tolist(), b=row['action']['b'],
                   corrected=row['search_record']['successful_moves'] > 0)
    return payload, state, eligible, forced_by_site


def _parameter_delta(before, after, names):
    return math.sqrt(math.fsum(float((after[name].double() - before[name]).square().sum())
                               for name in names))


def _backbone_gradient(actor, states, batch, masks):
    import torch

    from analysis.v2_hybrid_search import distillation_loss
    from core.models.v2_actors import actor_outputs

    actor.train()
    params = tuple(actor.parameters())
    with torch.enable_grad():
        logits, count = actor_outputs(actor, states)
        loss = distillation_loss(logits, torch.as_tensor([item['b'] for item in batch]), masks, count)
        gradients = torch.autograd.grad(loss, params)
    norm = math.sqrt(math.fsum(float(grad.detach().double().square().sum()) for grad in gradients))
    actor.eval()
    return loss.item(), norm


def _quota_history(row, common, batch, states, actor, anchor, before, after, where):
    import torch

    from analysis.phase3c_online import _tensor_hash, sites_of

    update = row['quota_update']
    label_sha256 = m3.checksum(batch)
    delta = _parameter_delta(before['head'], after['head'], before['head'])
    m3.require(update['batch_frames'] == common['batch_frames']
               and update['corrected_batch_count'] == common['corrected_batch_count']
               and (update['head_before'], update['head_after']) == (row['head_before'], row['head_after'])
               and label_sha256 == update['label_sha256'] and m3.is_sha(update['sites_sha256'])
               and all(m3.nonnegative(update[k]) for k in ('loss', 'grad_norm', 'delta_norm',
                                                           'feature_ms', 'head_train_ms'))
               and math.isclose(delta, update['delta_norm'], rel_tol=1e-5, abs_tol=1e-8),
               f'quota update evidence differs at {where}')
    # Live quota SD uses the actor after the same commit's backbone step.
    with torch.no_grad():
        cpu_sites_sha256 = _tensor_hash(sites_of(actor if anchor is None else anchor, states))
    if row['compute_device'] == 'cpu':
        m3.require(cpu_sites_sha256 == update['sites_sha256'], f'CPU quota features differ at {where}')
    return dict(common, label_sha256=label_sha256, sites_sha256=update['sites_sha256'],
                cpu_sites_sha256=cpu_sites_sha256, feature_source='live' if anchor is None else 'anchor',
                feature_source_sha256=row['parameter_sha256_after'] if anchor is None else row['anchor_sha256'],
                feature_snapshot_boundary=common['snapshot_after'] if anchor is None else 0,
                decision_site_sha256=row['quota']['site_sha256'],
                decision_live_site_sha256=row['quota']['live_site_sha256'],
                **{k: update[k] for k in ('loss', 'grad_norm', 'delta_norm', 'feature_ms', 'head_train_ms')},
                snapshot_delta_norm=delta)


def _histories(job, identity, rows, snapshots, case):
    import numpy as np
    import torch

    from analysis import phase3c_inputs as inputs, phase3c_states as replay
    from analysis.phase3b_model import head_hash
    from analysis.phase3c_online import Anchor
    from analysis.v2_hybrid_search import BATCH_SIZE, REPLAY_CAPACITY, UPDATE_INTERVAL, select_replay_indices
    from core.models.v2_actors import make_actor

    method = job[2]
    sd = method in inputs.SD
    backbone, quota, labels = [], [], []
    memory = deque(maxlen=REPLAY_CAPACITY)
    samples = {}
    rng = np.random.default_rng(identity['policy_seed'])
    before = replay.snapshot_at(snapshots, rows, 0)
    actor = make_actor('HierAttn').cpu().eval()
    actor.load_state_dict(before['actor'], strict=True)
    anchor = Anchor(actor) if method in inputs.ANCHOR else None
    anchor_sha = None if anchor is None else head_hash(anchor)
    params = tuple(name for name, _ in actor.named_parameters())
    previous = (rows[0]['parameter_sha256_before'], rows[0]['head_before'])
    for item, row in zip(replay.iter_states(job, rows, case, identity['channel_seed']), rows, strict=True):
        frame = row['frame']
        where = f'{identity["job_key"]}/{frame}'
        m3.require((row['parameter_sha256_before'], row['head_before']) == previous
                   and row['anchor_sha256'] == anchor_sha, f'checkpoint chain differs at {where}')
        previous = (row['parameter_sha256_after'], row['head_after'])
        payload, state, eligible, forced = _label(item, row, where)
        accepted = bool(eligible.any())
        if accepted:
            if len(memory) == REPLAY_CAPACITY:
                del samples[memory[0]]
            memory.append(frame)
            samples[frame] = payload, state, eligible
        update, quota_update = row['online_update'], row['quota_update']
        due = len(memory) >= BATCH_SIZE and (frame + 1) % UPDATE_INTERVAL == 0
        m3.require(row['replay_size'] == len(memory) and row['online_updates'] == int(due)
                   and row['online_update_frame'] is due and (update is not None) == due
                   and (quota_update is not None) == (sd and due)
                   and (due or row['parameter_sha256_before'] == row['parameter_sha256_after'])
                   and ((sd and due) or row['head_before'] == row['head_after']),
                   f'commit/update order differs at {where}')
        frame_info = dict(identity, state_hash=row['state_hash'], after_state_hash=row['after_state_hash'],
                          exogenous_hash=row['exogenous_hash'], compute_device=row['compute_device'],
                          parameter_sha256_before=row['parameter_sha256_before'],
                          parameter_sha256_after=row['parameter_sha256_after'],
                          head_before=row['head_before'], head_after=row['head_after'], anchor_sha256=anchor_sha)
        if sd:
            m3.require(payload['n'] == row['quota']['n'] and row['quota']['head_sha256'] == row['head_before'],
                       f'quota decision binding differs at {where}')
            labels.append(dict(frame_info, **payload, recorded=accepted, eligible=eligible.tolist(),
                               forced_leo_count=sum(forced), forced_leo_by_site=forced,
                               decision_site_sha256=row['quota']['site_sha256'],
                               decision_live_site_sha256=row['quota']['live_site_sha256']))
        if not due:
            continue
        frames = update['batch_frames']
        indices = select_replay_indices(rng, [samples[t][0]['corrected'] for t in memory])
        m3.require(frames == [memory[index] for index in indices] and max(frames) <= frame,
                   f'actor batch draw differs at {where}')
        batch, batch_states, masks = zip(*(samples[t] for t in frames), strict=True)
        corrected = sum(label['corrected'] for label in batch)
        m3.require(corrected == update['corrected_batch_count'] and m3.nonnegative(update['loss']),
                   f'actor batch accounting differs at {where}')
        with torch.inference_mode(False):
            batch_states = torch.stack(batch_states)
            masks = torch.from_numpy(np.stack(masks))
            cpu_loss, cpu_grad_norm = _backbone_gradient(actor, batch_states, batch, masks)
        actor_labels = [dict(frame=label['frame'], state_sha256=label['state_sha256'],
                             b=label['b'], corrected=label['corrected'], eligible=mask.tolist())
                        for label, mask in zip(batch, masks, strict=True)]
        m3.require(m3.nonnegative(cpu_loss) and m3.nonnegative(cpu_grad_norm),
                   f'CPU backbone gradient differs at {where}')
        after = replay.snapshot_at(snapshots, rows, frame + 1)
        delta = _parameter_delta(before['actor'], after['actor'], params)
        m3.require(m3.nonnegative(delta) and delta > 0, f'backbone snapshot did not change at {where}')
        common = dict(frame_info, frame=frame, update_index=len(backbone) + 1,
                      snapshot_before=replay.boundary(frame), snapshot_after=replay.boundary(frame + 1),
                      batch_frames=frames, batch_size=len(frames), batch_latest_frame=max(frames),
                      batch_has_current_frame=frame in frames, corrected_batch_count=corrected,
                      replay_size=row['replay_size'], actor_batch_sha256=m3.checksum(actor_labels))
        backbone.append(dict(common, loss=update['loss'], grad_norm=update.get('grad_norm'),
                             cpu_loss=cpu_loss, cpu_grad_norm=cpu_grad_norm, delta_norm=delta,
                             training_ms=row['training_ms'], backbone_train_ms=row['backbone_train_ms'],
                             training_ms_scope='backbone, quota SD and snapshot' if sd else
                             'backbone and snapshot'))
        actor.load_state_dict(after['actor'], strict=True)
        if sd:
            quota.append(_quota_history(row, common, batch, batch_states, actor, anchor, before, after, where))
        before = after
    return backbone, quota, labels


def _read_job(job):
    from analysis import phase3c_inputs as inputs, phase3c_run as runner

    scenario, replicate, method = job
    key = '/'.join(map(str, job))
    doc, snapshots = runner.load_job(job, _science, snapshots=method != CONTROL)
    rows, snapshot = doc['records'], doc['snapshot']
    chunk = _science['chunks'][key]
    identity = dict(job_key=key, scenario=scenario, method=method, method_id=inputs.METHODS.index(method),
                    **doc['binding'], science_identity=_science['identity'], chunk_path=chunk['path'],
                    chunk_sha256=chunk['sha256'], snapshot_path=None if snapshot is None else snapshot['path'],
                    snapshot_sha256=None if snapshot is None else snapshot['sha256'],
                    initial_parameter_sha256=rows[0]['parameter_sha256_before'],
                    initial_head_sha256=rows[0]['head_before'])
    tables = ([], [], [])
    if method != CONTROL:
        tables = _histories(job, identity, rows, snapshots, inputs.case_for(scenario, replicate))
    expected = (0 if method == CONTROL else 57, 57 if method in inputs.SD else 0,
                FRAMES if method in inputs.SD else 0)
    m3.require(tuple(map(len, tables)) == expected, f'wrong update or label count for {key}')
    times = [row.get('frame_elapsed_ms') for row in rows]
    elapsed = math.fsum(times) if all(m3.nonnegative(t) and t > 0 for t in times) else None
    return tables, (key, doc['gate']['path'], elapsed)


def _inventory(module, online):
    params = tuple(module.parameters())
    param_count = sum(p.numel() for p in params)
    size = sum(t.numel() * t.element_size() for t in module.state_dict().values())
    # Adam's two parameter-dtype moment tensors and one float32 step per tensor.
    moments = 2 * sum(p.numel() * p.element_size() for p in params) if online else 0
    steps = 4 * len(params) if online else 0
    return param_count if online else 0, 0 if online else param_count, size, moments, steps


def _resource_inventory():
    from torch import nn

    from analysis import p0_experiment as p0, phase3b_train, phase3c_inputs as inputs, phase3c_policy
    from analysis.phase3c_online import Anchor
    from analysis.v2_hybrid_search import BATCH_SIZE
    from core.models.v2_actors import _NUM_SITES, _USERS_PER_SITE

    def linear_macs(module):
        # MultiheadAttention's output projection is already counted as a Linear.
        return sum(layer.weight.numel() for layer in module.modules() if isinstance(layer, nn.Linear)) + sum(
            layer.in_proj_weight.numel() for layer in module.modules() if isinstance(layer, nn.MultiheadAttention))

    stations = _NUM_SITES
    users = stations * _USERS_PER_SITE
    inventory = []
    for seed, weight in phase3c_policy.weights().items():
        actor = p0.bound_model(p0.M2, weight)
        head = phase3b_train.load_head(seed)
        anchor = Anchor(actor)
        feature_macs = users * linear_macs(actor.site_encoder) + stations * linear_macs(actor.cross_site)
        actor_macs = feature_macs + users * linear_macs(actor.logit_head) + linear_macs(actor.count_head)
        inventory.append((_inventory(actor, True), _inventory(head, False), _inventory(head, True),
                          _inventory(anchor, False), actor_macs, feature_macs, stations * linear_macs(head)))
    m3.require(len(inventory) == len(m3.SEEDS) and all(item == inventory[0] for item in inventory),
               'resource inventory differs across model seeds')
    actor, frozen_head, train_head, anchor, actor_macs, feature_macs, head_macs = inventory[0]
    empty = (0,) * len(actor)
    for number, method in enumerate(inputs.METHODS):
        neural, sd = method != CONTROL, method in inputs.SD
        parts = dict(backbone=actor if neural else empty,
                     quota=(train_head if sd else frozen_head) if method in inputs.HEAD else empty,
                     anchor=anchor if method in inputs.ANCHOR else empty)
        units = ('trainable_parameters', 'frozen_parameters', 'tensor_bytes',
                 'adam_moment_bytes_estimate', 'adam_step_bytes_estimate')
        row = dict(method=method, method_id=number)
        for role, values in parts.items():
            row.update({f'{role}_{unit}': value for unit, value in zip(units, values, strict=True)})
        row.update(dict(zip(units, map(sum, zip(*parts.values(), strict=True)), strict=True)))
        backbone_samples = BATCH_SIZE if neural else 0
        quota_samples = BATCH_SIZE if sd else 0
        backbone_forward = backbone_samples * actor_macs
        quota_features = quota_samples * feature_macs
        head_forward = quota_samples * head_macs
        yield dict(row, adam_state_bytes_estimate=row['adam_moment_bytes_estimate'] + row['adam_step_bytes_estimate'],
                   backbone_samples_per_update=backbone_samples, quota_samples_per_update=quota_samples,
                   quota_station_labels_per_update=stations * quota_samples,
                   backbone_forward_linear_macs_per_update_estimate=backbone_forward,
                   quota_feature_linear_macs_per_update_estimate=quota_features,
                   quota_head_forward_linear_macs_per_update_estimate=head_forward,
                   training_linear_macs_per_update_proxy=3 * (backbone_forward + head_forward) + quota_features,
                   linear_macs_scope='Forward dense weights incl. attention projections; excludes attention scores, '
                                     'nonlinearities, backward and optimizer arithmetic',
                   training_linear_macs_basis='Three forwards per trained module plus one feature forward for quota SD',
                   tensor_bytes_source='Verified initial checkpoint tensor payloads plus Anchor copy',
                   optimizer_bytes_source='Adam theory: two moments and a float32 step per trainable tensor')


def _peak_logs(out, gate_paths):
    peaks = {}
    for gate in set(gate_paths):
        path = out / Path(gate).with_name('progress.log')
        if path.resolve() != path or not path.is_file():
            continue
        try:
            lines = path.read_text(encoding='utf-8', errors='replace').splitlines()
        except OSError:
            continue
        for line in lines:
            match = DONE.fullmatch(line)
            if match:
                key, allocated, reserved = match.groups()
                pair = gate, key
                # An ambiguous DONE line cannot substantiate a job measurement.
                values = int(allocated), int(reserved)
                peaks[pair] = values if pair not in peaks and 0 < values[0] <= values[1] else None
    return peaks


def _resources(out, observations):
    peaks = _peak_logs(out, [gate for _, gate, _ in observations])
    for row in _resource_inventory():
        method = row['method']
        jobs = [(key, gate, ms) for key, gate, ms in observations if key.rsplit('/', 1)[1] == method]
        memory = [peaks[gate, key] for key, gate, _ in jobs if peaks.get((gate, key)) is not None]
        timed_ms = [ms for _, _, ms in jobs if ms is not None]
        memory_complete = len(memory) == len(jobs)
        timing_complete = len(timed_ms) == len(jobs)
        yield dict(row, job_count=len(jobs), peak_logged_jobs=len(memory), throughput_timed_jobs=len(timed_ms),
                   closed_loop_peak_cuda_allocated_bytes=max(x[0] for x in memory) if memory_complete else None,
                   closed_loop_peak_cuda_reserved_bytes=max(x[1] for x in memory) if memory_complete else None,
                   closed_loop_peak_cuda_source=('runner DONE lines in chunk gate invocation (unsealed log)'
                                                 if memory_complete else 'not_applicable_cpu' if method == CONTROL
                                                 else 'unknown'),
                   closed_loop_frames_per_second=1000 * FRAMES * len(jobs) / math.fsum(timed_ms)
                   if timing_complete else None,
                   closed_loop_throughput_source='sealed frame_elapsed_ms (original loop with snapshot capture)'
                   if timing_complete else 'unknown')


def _job_results(jobs, science, workers):
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn'),
                             initializer=_init_cpu, initargs=(science,)) as pool:
        pending = deque(pool.submit(_read_job, job) for job in islice(jobs, 2 * workers))
        while pending:
            yield pending.popleft().result()
            job = next(jobs, None)
            if job is not None:
                pending.append(pool.submit(_read_job, job))


def _write_rows(stream, writer, rows):
    for row in rows:
        if writer is None:
            writer = csv.DictWriter(stream, fieldnames=tuple(row), lineterminator='\n')
            writer.writeheader()
        writer.writerow({key: _csv_value(value) for key, value in row.items()})
    return writer


def run(workers=10):
    m3.require(type(workers) is int and workers > 0, 'worker count must be a positive integer')
    os.environ.update(CUDA_VISIBLE_DEVICES='', LDA_DEVICE='cpu', PYTHONDONTWRITEBYTECODE='1',
                      OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                      BLIS_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
    sys.dont_write_bytecode = True
    _init_cpu(None)

    from analysis import phase3c_inputs as inputs, phase3c_run as runner

    out = inputs.OUT
    science_path = out / 'science.json'
    science_receipt = m3.receipt(out, science_path)
    science = runner.load_science()
    targets = [m3.target(out, out / name) for name in FILES]
    counts = Counter()
    observations = []
    with TemporaryDirectory(prefix='.phase3c_history.', dir=out) as temporary:
        staging = [Path(temporary) / name for name in FILES]
        with ExitStack() as stack:
            streams = [stack.enter_context(path.open('x', encoding='utf-8', newline='')) for path in staging]
            writers = [None] * 3
            jobs = iter(inputs.jobs())
            for tables, observation in _job_results(jobs, science, workers):
                observations.append(observation)
                for i, rows in enumerate(tables):
                    writers[i] = _write_rows(streams[i], writers[i], rows)
                    counts[FILES[i]] += len(rows)
            m3.product((key for key, _, _ in observations), science['chunks'], 'Phase 3C history jobs')
            m3.require(tuple(counts[name] for name in FILES[:3]) == (68400, 18240, 163840),
                       f'wrong Phase 3C history totals: {dict(counts)}')
            resources = list(_resources(out, observations))
            m3.require(tuple(row['method'] for row in resources) == inputs.METHODS,
                       'wrong resource usage method order')
            _write_rows(streams[-1], None, resources)
        m3.check_receipt(out, science_receipt, science_path)
        for source, target in zip(staging, targets, strict=True):
            os.replace(source, target)
    return dict(counts, **{FILES[-1]: len(resources)})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=10)
    args = parser.parse_args(argv)
    for name, count in run(args.workers).items():
        print(f'{name} {count} rows')


if __name__ == '__main__':
    main()
