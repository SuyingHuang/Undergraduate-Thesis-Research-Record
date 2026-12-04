"""Run the teacher, paired 3×10 evaluation, and serial profile on the host."""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import io
import json
import multiprocessing
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch

from analysis.run_scale_3x10_true_dpp import (
    EXACT_DPP_ATOL, GPU_UUID, HORIZONS, METRIC_KEYS, METHODS as ARCHIVE_METHODS,
    RESULT_ROOT as ARCHIVE_ROOT, SEEDS, arm_config, checksum, describe, initialize_worker,
    legacy_workloads, physical_cores, prepare_protocol, protected_sources, read_json,
    require_gpu, summarize_window, window_bounds,
)
from analysis.run_search_ablation import build_exogenous_tape
from analysis.run_solver_objective_audit import (
    OutputLock, atomic_bytes, atomic_json, atomic_jsonl, digest, git_identity,
    software_identity, write_csv,
)
from analysis.scale_3x10_trajectory import exogenous_reference, hash_inputs
from config import SystemConfig
from run_sweeps import platform_workloads


OUTPUT_ROOT = ARCHIVE_ROOT.parent / 'scale_3x10_pretrained_dnn'
ARCHIVE_FRAMES_SHA = '0a930f2313ac285a596d9caa130fcb1bbb7b54565ac6b65ea05d4f19315718ec'
SCHEMA = 'lda-3x10-pretrained-true-dpp-v1'
TEACHER = 'LDA_trueDPP_teacher'
FROZEN_8 = 'A_trueDPP_pre_frozen_b8'
FROZEN_16 = 'A_trueDPP_pre_frozen_b16'
ONLINE_16 = 'A_trueDPP_pre_online_b16'
CLIMB_16 = 'C_trueDPP_b16'
COLD_A = 'A_trueDPP_interleave_b16'
TREATMENTS = {'legacy': (FROZEN_16, ONLINE_16, FROZEN_8), 'rf': (FROZEN_16, FROZEN_8)}
PROFILE_METHODS = (FROZEN_8, FROZEN_16, CLIMB_16)
COMPONENTS = ('dnn_forward_ms', 'bs_opt_ms', 'leo_opt_ms', 'other_ms')
PRETRAIN_FRAMES, TRAIN_FRAMES, EPOCHS = 512, 448, 50
PRETRAIN_SMOKE_FRAMES, TRAIN_SMOKE_FRAMES, SMOKE_EPOCHS = 12, 8, 2
PROFILE_FRAMES = 32
EXTRA_METRICS = (
    'fallback_rate', 'fallback_mtd_rate', 'fallback_cob_rate',
    'mean_leo_bs0', 'mean_leo_bs1', 'mean_leo_bs2',
    'dnn_base_leo_users', 'dnn_base_leo_bs0', 'dnn_base_leo_bs1', 'dnn_base_leo_bs2',
    'dnn_base_bit_agreement', 'dnn_base_eligible_bit_agreement', 'dnn_base_action_selected_rate',
)
PHASES = ('pretrain', 'evaluate', 'profile')


def paper_legacy_config(frames):
    cfg = arm_config(SystemConfig())
    cfg.channel_backend = 'legacy'
    cfg.sim_frames = frames
    return cfg


def archive_manifest():
    path = ARCHIVE_ROOT / 'manifest.json'
    manifest = read_json(path)
    complete = read_json(ARCHIVE_ROOT / 'complete.json')
    if (manifest['status'] != complete['status'] or manifest['status'] != 'complete'
            or manifest['identity_sha256'] != checksum(manifest['identity'])
            or complete['identity_sha256'] != manifest['identity_sha256']
            or complete['checksums'] != manifest['checksums']
            or manifest['exogenous_pairing']['mismatches'] != 0
            or manifest['checksums']['aggregates']['frames.jsonl'] != ARCHIVE_FRAMES_SHA):
        raise ValueError('archive complete marker, identity, or raw frame receipt disagrees')
    return manifest


def make_identity(smoke, hardware):
    sources = protected_sources()
    for name in ('analysis/run_scale_3x10_pretrained_dnn.py',
                 'analysis/scale_3x10_pretrain_teacher.py',
                 'analysis/scale_3x10_pretrained_trajectory.py'):
        sources[name] = digest(name)
    archive = archive_manifest()
    seeds = list(SEEDS[:1] if smoke else SEEDS)
    return {
        'schema': SCHEMA, 'smoke': smoke, 'gpu': hardware, 'software': software_identity(),
        'git': git_identity(), 'sources_sha256': sources, 'evaluation_seeds': seeds,
        'teacher': {
            'seed_pairs': {str(seed): 7000 + seed for seed in seeds},
            'legacy_only': True, 'fixed_delta_t': 0.5, 'online_training': False,
            'horizon': PRETRAIN_SMOKE_FRAMES if smoke else PRETRAIN_FRAMES,
            'train_frames': TRAIN_SMOKE_FRAMES if smoke else TRAIN_FRAMES,
            'epochs': SMOKE_EPOCHS if smoke else EPOCHS, 'batch_size': 64,
            'actor_initialization_seed': 'evaluation seed', 'adam_lr': 1e-3,
            'focal_alpha': 0.5, 'focal_gamma': 0.0,
        },
        'evaluations': {
            arm: {'frames': (12 if arm == 'legacy' else 40) if smoke else HORIZONS[arm],
                  'windows': window_bounds(arm, (12 if arm == 'legacy' else 40)
                                           if smoke else HORIZONS[arm]),
                  'methods': list(methods), 'paired_seed_policy': 'evaluation seed'}
            for arm, methods in TREATMENTS.items()
        },
        'profile': {'seed': 42, 'frames': PROFILE_FRAMES, 'methods': list(PROFILE_METHODS)},
        'archive': {'path': str(ARCHIVE_ROOT.resolve()),
                    'frames_sha256': ARCHIVE_FRAMES_SHA,
                    'manifest_sha256': digest(ARCHIVE_ROOT / 'manifest.json'),
                    'complete_sha256': digest(ARCHIVE_ROOT / 'complete.json'),
                    'identity_sha256': archive['identity_sha256']},
        'frozen_rf_binding': archive['identity']['rf_binding'],
        'threads': {name: os.environ.get(name) for name in (
            'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS',
            'CUBLAS_WORKSPACE_CONFIG', 'PYTHONHASHSEED')},
    }


def archive_references(rf_mask, *, summary=True):
    """Check identities against raw content and recompute the archived statistics."""
    path = ARCHIVE_ROOT / 'frames.jsonl'
    expected = {(arm, seed, method): HORIZONS[arm] for arm, methods in ARCHIVE_METHODS.items()
                for seed in SEEDS for method in methods}
    next_frame = dict.fromkeys(expected, 0)
    refs = defaultdict(dict)
    earlier = defaultdict(list)
    sha256 = hashlib.sha256()
    with path.open('rb') as stream:
        for line in stream:
            sha256.update(line)
            row = json.loads(line)
            key = row['arm'], row['seed'], row['method']
            frame = row['frame']
            if key not in expected or frame != next_frame[key] or frame >= expected[key]:
                raise ValueError(f'archive frame order/identity mismatch: {key} frame {frame}')
            next_frame[key] += 1
            frame_hash = row['exogenous_hash']
            if hash_inputs(row) != frame_hash:
                raise ValueError(f'archive raw exogenous data mismatch: {key} frame {frame}')
            previous = refs[key[:2]].setdefault(frame, frame_hash)
            if previous != frame_hash:
                raise ValueError(f'archive methods disagree about exogenous input: {key} frame {frame}')
            if key[0] == 'rf' and row['pass_available'] != bool(rf_mask[frame]):
                raise ValueError(f'archive RF mask mismatch at {key} frame {frame}')
            if summary:
                fields = (
                    'cost_mean_seconds', 'backlog_total_mbit', 'backlog_per_user_mbit',
                    'bs_node_energy_j', 'bs_virtual_queue_j', 'decision_ms', 'leo_users',
                    'leo_users_by_bs', 'fallback_winner', 'online_updates', 'online_update_frame',
                    'delta_t_before', 'delta_t_after', 'fallback_selected', 'candidate_count',
                )
                earlier[key].append({name: row[name] for name in fields})
    if sha256.hexdigest() != ARCHIVE_FRAMES_SHA or next_frame != expected:
        raise ValueError('archive raw frame checksum or method coverage mismatch')
    return {
        key: [by_frame[i] for i in range(HORIZONS[key[0]])] for key, by_frame in refs.items()
    }, earlier


def phase_inputs(identity, *, with_archive_summary):
    protocol, rf_cfg, binding, mask = prepare_protocol()
    if binding != identity['frozen_rf_binding']:
        raise ValueError('current frozen RF binding differs from the archived experiment')
    configs = {'rf': arm_config(rf_cfg)}
    counts = {arm: data['frames'] for arm, data in identity['evaluations'].items()}
    configs['legacy'] = paper_legacy_config(counts['legacy'])
    configs['rf'].sim_frames = counts['rf']
    archive, earlier = archive_references(mask, summary=with_archive_summary)
    different = {}
    inputs = {}
    for arm, count in counts.items():
        for seed in identity['evaluation_seeds']:
            cfg = configs[arm]
            tape = build_exogenous_tape(cfg, count, seed) if arm == 'legacy' else None
            work = (legacy_workloads(cfg, count, seed) if arm == 'legacy'
                    else platform_workloads(protocol, seed)[:count].copy())
            prefix = mask[:count] if arm == 'rf' else None
            independent = exogenous_reference(cfg, work, seed, legacy_tape=tape)
            expected = archive[arm, seed][:count]
            disagreement = [i for i, (row, old) in enumerate(zip(independent, expected, strict=True))
                            if row['exogenous_hash'] != old
                            or (prefix is not None and row['pass_available'] != bool(prefix[i]))]
            if disagreement:
                different[f'{arm}/{seed}'] = disagreement
            inputs[arm, seed] = cfg, work, prefix, tape, expected
    if different:
        raise ValueError(f'current and archive exogenous inputs differ: {different}')
    return inputs, earlier, archive


def paths_for_teacher(output, seed):
    folder = output / 'teacher' / f'seed{seed}'
    return {
        'labels': folder / 'labels.npz', 'frames': folder / 'frames.jsonl',
        'capture': folder / 'capture.json', 'training': folder / 'training.json',
        'checkpoint': output / 'checkpoints' / f'pretrained_seed{seed}.pt',
    }


def file_receipt(output, path):
    return {'path': str(path.relative_to(output)), 'sha256': digest(path),
            'bytes': path.stat().st_size}


def validate_receipt(output, path, receipt):
    if file_receipt(output, path) != receipt:
        raise ValueError(f'artifact receipt mismatch for {path}')


def read_records(path):
    with path.open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream]


def validate_records(rows, key, expected, mask=None, *, profile=False, is_teacher=False):
    arm, seed, method = key
    if len(rows) != len(expected):
        raise ValueError(f'frame count mismatch for {key}')
    max_error = 0.0
    for frame, (row, old_hash) in enumerate(zip(rows, expected, strict=True)):
        where = (*key, frame)
        if (row['arm'], row['seed'], row['method'], row['frame']) != where:
            raise ValueError(f'frame identity mismatch at {where}')
        if row['exogenous_hash'] != old_hash or hash_inputs(row) != old_hash:
            raise ValueError(f'exogenous hash mismatch at {where}')
        if mask is not None and (row['pass_available'] != bool(mask[frame])
                                 or row['reference_relay_tx_power_w'] != 10.0):
            raise ValueError(f'RF pass mask or relay power mismatch at {where}')
        if (set(row['physical_violations']) != {'sat_energy', 'sat_frequency', 'bs_frequency'}
                or any(row['physical_violations'].values())):
            raise ValueError(f'physical constraint failure at {where}: {row["physical_violations"]}')
        err = row['true_dpp_abs_error']
        if (row['upper_objective_mode'] != 'true_dpp' or err is None or not np.isfinite(err)
                or not 0 <= err <= EXACT_DPP_ATOL):
            raise ValueError(f'posterior true DPP discrepancy at {where}: {err}')
        max_error = max(err, max_error)
        if (row['fallback_selected'] != (row['fallback_winner'] in ('COB', 'MTD'))
                or any(not np.isfinite(row[name]) or row[name] < 0 for name in (
                    'cost_mean_seconds', 'decision_ms', 'backlog_total_mbit'))):
            raise ValueError(f'invalid decision or fallback audit at {where}')
        budget = 8 if method == FROZEN_8 else 16
        count = row['candidate_count']
        if count < 1 or (not is_teacher and count > budget):
            raise ValueError(f'invalid candidate count at {where}: {count}')
        expected_updates = 3 if method == ONLINE_16 and frame >= 255 and frame % 5 == 0 else 0
        if (row['online_updates'] != expected_updates
                or row['online_update_frame'] != bool(expected_updates)):
            raise ValueError(f'unexpected online update at {where}')
        if (is_teacher or method in (FROZEN_8, FROZEN_16)) and (
                row['delta_t_before'] != 0.5 or row['delta_t_after'] != 0.5):
            raise ValueError(f'frozen search radius moved at {where}')
        if method != CLIMB_16 and row['compute_device'] != 'cuda:0':
            raise ValueError(f'DNN path did not use the pinned GPU at {where}')
        if method in (FROZEN_8, FROZEN_16, ONLINE_16):
            by_bs = row['dnn_base_leo_by_bs']
            agreement = row['dnn_base_bit_agreement']
            if (len(by_bs) != 3 or any(not 0 <= value <= 10 for value in by_bs)
                    or sum(by_bs) != row['dnn_base_leo_users']
                    or not 0 <= agreement <= 1
                    or row['dnn_base_action_selected'] != (agreement == 1.0)):
                raise ValueError(f'invalid DNN base diagnostic at {where}')
        if profile:
            values = [row[name] for name in COMPONENTS]
            if (any(not np.isfinite(v) or v < 0 for v in values)
                    or abs(sum(values) - row['decision_ms']) > 1e-6):
                raise ValueError(f'invalid additive profile at {where}')
    return max_error


def teacher_job(output, seed, identity_sha, cfg, frames, train_frames, epochs):
    from analysis.scale_3x10_pretrain_teacher import collect_teacher, summarize_teacher, train_student

    paths = paths_for_teacher(output, seed)
    paths['labels'].parent.mkdir(parents=True, exist_ok=True)
    paths['checkpoint'].parent.mkdir(parents=True, exist_ok=True)
    train_seed = 7000 + seed
    work = legacy_workloads(cfg, frames, train_seed)
    tape = build_exogenous_tape(cfg, frames, train_seed)
    reference = exogenous_reference(cfg, work, train_seed, legacy_tape=tape)
    expected = [row['exogenous_hash'] for row in reference]
    ids = {'identity_sha256': identity_sha, 'train_seed': train_seed, 'eval_seed': seed}
    if paths['capture'].exists():
        capture = read_json(paths['capture'])
        if any(capture[name] != value for name, value in ids.items()):
            raise ValueError(f'teacher capture identity mismatch for seed {seed}')
        for kind in ('labels', 'frames'):
            validate_receipt(output, paths[kind], capture[kind])
    else:
        began = time.perf_counter()
        def progress(seen):
            print(f'teacher {train_seed}: {seen}/{frames} frames', flush=True)

        rows, labels = collect_teacher(seed, cfg, work, legacy_tape=tape, progress=progress)
        error = validate_records(rows, ('legacy', train_seed, TEACHER), expected, is_teacher=True)
        buffer = io.BytesIO()
        np.savez_compressed(buffer, **labels)
        atomic_bytes(paths['labels'], buffer.getvalue())
        atomic_jsonl(paths['frames'], rows)
        capture = {
            **ids, 'frames_collected': len(rows), 'true_dpp_max_abs_error': error,
            'elapsed_seconds': time.perf_counter() - began, 'teacher': summarize_teacher(rows),
            **{kind: file_receipt(output, paths[kind]) for kind in ('labels', 'frames')},
        }
        atomic_json(paths['capture'], capture)
        print(f'teacher capture {train_seed}: {len(rows)} verified frames '
              f'in {capture["elapsed_seconds"]:.2f}s', flush=True)

    if paths['training'].exists():
        training = read_json(paths['training'])
        if (any(training[name] != value for name, value in ids.items())
                or training['trained_on_labels_sha256'] != capture['labels']['sha256']):
            raise ValueError(f'offline training identity mismatch for seed {seed}')
        validate_receipt(output, paths['checkpoint'], training['checkpoint'])
    else:
        began = time.perf_counter()
        with np.load(paths['labels'], allow_pickle=False) as archive:
            labels = {name: archive[name] for name in archive.files}
        weights, results = train_student(seed, cfg, labels, train_frames=train_frames, epochs=epochs)
        buffer = io.BytesIO()
        torch.save(weights, buffer)
        atomic_bytes(paths['checkpoint'], buffer.getvalue())
        training = {
            **ids, 'trained_on_labels_sha256': capture['labels']['sha256'],
            'checkpoint': file_receipt(output, paths['checkpoint']),
            'elapsed_seconds': time.perf_counter() - began, 'supervised_training': results,
        }
        atomic_json(paths['training'], training)
        print(f'offline training {seed}: {epochs} epochs in {training["elapsed_seconds"]:.2f}s',
              flush=True)
    return {
        **ids, 'capture_receipt': file_receipt(output, paths['capture']),
        'training_receipt': file_receipt(output, paths['training']),
        'capture': capture, 'training': training,
    }


def run_tasks(tasks, worker, workers, cores, on_result):
    if not tasks:
        return
    if workers == 1:
        for key, arguments in tasks.items():
            on_result(key, worker(*arguments))
        return
    context = multiprocessing.get_context('spawn')
    counter = context.Value('i', 0)
    failures = {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=context, initializer=initialize_worker,
                             initargs=(cores, counter)) as executor:
        pending = {executor.submit(worker, *args): key for key, args in tasks.items()}
        for future in as_completed(pending):
            key = pending[future]
            try:
                on_result(key, future.result())
            except Exception as error:
                failures[str(key)] = repr(error)
                print(f'FAILED {key}: {error!r}', flush=True)
    if failures:
        raise RuntimeError(f'{len(failures)} failed chunk(s): {failures}')


def pretrain_phase(output, manifest, args, cores):
    identity = manifest['identity']
    spec = identity['teacher']
    cfg = paper_legacy_config(spec['horizon'])
    tasks = {seed: (output, seed, manifest['identity_sha256'], cfg, spec['horizon'],
                    spec['train_frames'], spec['epochs'])
             for seed in identity['evaluation_seeds']}
    completed = {}

    def persist(seed, result):
        completed[seed] = result
        stage_progress(output, manifest, 'pretrain', len(completed), len(tasks), seed)

    run_tasks(tasks, teacher_job, args.workers, cores, persist)
    summary = {'schema': SCHEMA, 'identity_sha256': manifest['identity_sha256'],
               'seed_pairs': spec['seed_pairs'],
               'training_channel': 'legacy', 'evaluation_frames_used': 0, 'rf_frames_used': 0,
               'checkpoints': [completed[key] for key in tasks]}
    atomic_json(output / 'pretrain_summary.json', summary)
    return {
        'chunks': len(completed), 'teacher_frames': spec['horizon'] * len(completed),
        'max_true_dpp_abs_error': max(entry['capture']['true_dpp_max_abs_error']
                                      for entry in completed.values()),
        'teacher_exogenous_hash_mismatches': 0,
        'committed_teacher_chunks': list(completed.values()),
        'summary': file_receipt(output, output / 'pretrain_summary.json'),
    }


def load_pretraining(output, manifest):
    receipt = manifest['stages']['pretrain']['summary']
    path = output / 'pretrain_summary.json'
    validate_receipt(output, path, receipt)
    summary = read_json(path)
    checkpoints = {}
    for trained in summary['checkpoints']:
        seed = trained['eval_seed']
        paths = paths_for_teacher(output, seed)
        for kind in ('capture', 'training'):
            validate_receipt(output, paths[kind], trained[f'{kind}_receipt'])
        for kind in ('labels', 'frames'):
            validate_receipt(output, paths[kind], trained['capture'][kind])
        weight = trained['training']['checkpoint']
        validate_receipt(output, paths['checkpoint'], weight)
        if (trained['train_seed'] != 7000 + seed
                or trained['training']['trained_on_labels_sha256'] != trained['capture']['labels']['sha256']):
            raise ValueError(f'pretrained weights do not bind to isolated teacher seed {seed}')
        checkpoints[seed] = paths['checkpoint'], weight['sha256']
    if (summary['identity_sha256'] != manifest['identity_sha256']
            or set(checkpoints) != set(manifest['identity']['evaluation_seeds'])
            or summary['evaluation_frames_used'] != 0 or summary['rf_frames_used'] != 0):
        raise ValueError('invalid pretraining summary')
    return checkpoints, summary


def evaluation_job(key, cfg, work, mask, tape, hashes, checkpoint, profile):
    from analysis.scale_3x10_pretrained_trajectory import run_trajectory

    started = time.perf_counter()
    rows = run_trajectory(*key, cfg, work, mask, legacy_tape=tape, checkpoint=checkpoint,
                          profile=profile, expected_hashes=hashes)
    return rows, time.perf_counter() - started


def read_checkpoint(path, key, hashes, mask, manifest, weight_hash, profile):
    chunk = read_json(path)
    if chunk.pop('checksum', None) != checksum(chunk):
        raise ValueError(f'chunk checksum mismatch: {path}')
    if (chunk['identity_sha256'] != manifest['identity_sha256'] or chunk['key'] != list(key)
            or chunk['checkpoint_sha256'] != weight_hash or chunk['profile'] != profile
            or not np.isfinite(chunk['elapsed_seconds']) or chunk['elapsed_seconds'] < 0):
        raise ValueError(f'chunk identity metadata does not match: {path}')
    error = validate_records(chunk['records'], key, hashes, mask, profile=profile)
    if chunk['max_true_dpp_abs_error'] != error:
        raise ValueError(f'chunk true DPP error summary does not match: {path}')
    return chunk


def checkpoint_path(folder, key):
    return folder / ('-'.join(map(str, key)) + '.json')


def stage_progress(output, manifest, phase, completed, total, last):
    stage = manifest['stages'][phase]
    stage.update(complete_chunks=completed, expected_chunks=total, last_key=last)
    atomic_json(output / 'manifest.json', manifest)
    print(f'{phase} {completed}/{total} verified {last}', flush=True)


def evaluation_chunks(output, manifest, tasks, run_arguments, args, cores, *, profile=False):
    phase = 'profile' if profile else 'evaluate'
    folder = output / ('profile' if profile else 'chunks')
    folder.mkdir(exist_ok=True)
    extras = set(folder.glob('*.json')) - {checkpoint_path(folder, key) for key in tasks}
    if extras:
        raise ValueError(f'unexpected checkpoint(s) in {folder}: {sorted(extras)}')
    results = {}

    def persist(key, result):
        rows, seconds = result
        _, _, mask, _, hashes, _, weight_hash = tasks[key]
        try:
            error = validate_records(rows, key, hashes, mask, profile=profile)
        except Exception:
            failed = output / 'failed' / phase
            failed.mkdir(parents=True, exist_ok=True)
            atomic_jsonl(checkpoint_path(failed, key).with_suffix('.jsonl'), rows)
            raise
        chunk = {
            'identity_sha256': manifest['identity_sha256'], 'key': list(key),
            'checkpoint_sha256': weight_hash, 'profile': profile,
            'elapsed_seconds': seconds, 'max_true_dpp_abs_error': error, 'records': rows,
        }
        atomic_json(checkpoint_path(folder, key), dict(chunk, checksum=checksum(chunk)))
        results[key] = chunk
        stage_progress(output, manifest, phase, len(results), len(tasks), list(key))

    remaining = {}
    for key, (_, _, mask, _, hashes, _, weight_hash) in tasks.items():
        path = checkpoint_path(folder, key)
        if path.exists():
            results[key] = read_checkpoint(path, key, hashes, mask, manifest, weight_hash, profile)
        else:
            remaining[key] = run_arguments[key]
    stage_progress(output, manifest, phase, len(results), len(tasks), None)
    if profile:
        for key, arguments in remaining.items():
            verify_serial_gpu()
            persist(key, evaluation_job(*arguments))
            verify_serial_gpu()
    else:
        run_tasks(remaining, evaluation_job, args.workers, cores, persist)
    return [results[key] for key in tasks], folder


def summarize_rows(key, rows, source):
    arm, seed, method = key
    for window, (start, stop) in window_bounds(arm, len(rows)).items():
        selected = rows[start:stop]
        stats = summarize_window(selected)
        leo_by_bs = np.mean([row['leo_users_by_bs'] for row in selected], axis=0)
        raw = None
        if 'dnn_base_leo_users' in selected[0]:
            raw_by_bs = np.mean([row['dnn_base_leo_by_bs'] for row in selected], axis=0)
            raw = {
                'dnn_base_leo_by_bs': raw_by_bs.tolist(),
                **{f'dnn_base_leo_bs{i}': float(value) for i, value in enumerate(raw_by_bs)},
                **{name: float(np.mean(values))
                   for name in ('dnn_base_leo_users', 'dnn_base_bit_agreement',
                                'dnn_base_eligible_bit_agreement')
                   if (values := [row[name] for row in selected if row[name] is not None])},
                'dnn_base_action_selected_rate': float(np.mean(
                    [row['dnn_base_action_selected'] for row in selected])),
            }
        yield {
            'arm': arm, 'seed': seed, 'method': method, 'window': window, 'source': source,
            'frames': len(selected), 'frame_start': start, 'frame_stop_exclusive': stop,
            **stats, **{f'mean_leo_bs{i}': float(value) for i, value in enumerate(leo_by_bs)},
            'mean_leo_by_bs': leo_by_bs.tolist(),
            **{f'{name}_rate': stats[name] / len(selected)
               for name in ('fallback_cob', 'fallback_mtd')},
            'fallback_rate': stats['fallback_selected'] / len(selected),
            'raw_dnn_measured': raw is not None, **(raw or {}),
        }


def summarize_evaluation(chunks, earlier, manifest):
    seeds = set(manifest['identity']['evaluation_seeds'])
    horizons = {arm: data['frames'] for arm, data in manifest['identity']['evaluations'].items()}
    summary = [
        metric for chunk in chunks
        for metric in summarize_rows(tuple(chunk['key']), chunk['records'], 'pretrained')
    ]
    summary.extend(metric for key, rows in earlier.items() if key[1] in seeds
                   for metric in summarize_rows(key, rows[:horizons[key[0]]], 'archive'))
    groups = defaultdict(lambda: defaultdict(dict))
    for row in summary:
        groups[row['arm'], row['window']][row['method']][row['seed']] = row
    intervals, pairs = [], []
    for (arm, window), by_method in groups.items():
        if any(set(rows) != seeds for rows in by_method.values()):
            raise ValueError(f'missing paired evaluation seeds for {arm}/{window}')
        for metric in (*METRIC_KEYS, *EXTRA_METRICS):
            values = {method: {seed: row[metric] for seed, row in rows.items()
                               if row.get(metric) is not None}
                      for method, rows in by_method.items()}
            for method, by_seed in values.items():
                if by_seed:
                    intervals.append(dict(arm=arm, window=window, method=method, metric=metric,
                                          **describe(by_seed)))
            for left in TREATMENTS[arm]:
                for right in by_method:
                    if left == right:
                        continue
                    by_seed = {seed: value - values[right][seed]
                               for seed, value in values[left].items() if seed in values[right]}
                    if by_seed:
                        pairs.append(dict(arm=arm, window=window, first=left, second=right,
                                          metric=metric, **describe(by_seed)))
    return summary, intervals, pairs


def evaluate_phase(output, manifest, args, cores):
    checkpoints, _ = load_pretraining(output, manifest)
    inputs, earlier, archive = phase_inputs(manifest['identity'], with_archive_summary=True)
    evaluation_hashes = {frame_hash for prefix in archive.values() for frame_hash in prefix}
    teacher_hashes = set()
    for seed in checkpoints:
        with np.load(paths_for_teacher(output, seed)['labels'], allow_pickle=False) as labels:
            teacher_hashes.update(labels['exogenous_hashes'].tolist())
    intersection = teacher_hashes & evaluation_hashes
    if intersection:
        raise ValueError(f'{len(intersection)} teacher frames overlap archived evaluation inputs')
    tasks = {(arm, seed, method): (*values, *checkpoints[seed])
             for (arm, seed), values in inputs.items() for method in TREATMENTS[arm]}
    arguments = {key: (key, *values[:-1], False) for key, values in tasks.items()}
    chunks, folder = evaluation_chunks(output, manifest, tasks, arguments, args, cores)
    summary, intervals, pairs = summarize_evaluation(chunks, earlier, manifest)
    atomic_jsonl(output / 'frames.jsonl', (row for chunk in chunks for row in chunk['records']))
    atomic_json(output / 'summary.json', {'rows': summary, 'method_intervals': intervals,
                                         'paired_unit': 'environment seed'})
    write_csv(output / 'summary.csv', summary)
    atomic_json(output / 'pair_differences.json', {
        'rows': pairs, 'difference': 'first - second', 'paired_unit': 'environment seed'})
    write_csv(output / 'pair_differences.csv', pairs)
    return {
        'chunks': len(chunks), 'frames': sum(len(chunk['records']) for chunk in chunks),
        'online_updates_by_chunk': {
            '/'.join(map(str, chunk['key'])): sum(row['online_updates'] for row in chunk['records'])
            for chunk in chunks},
        'max_true_dpp_abs_error': max(chunk['max_true_dpp_abs_error'] for chunk in chunks),
        'archive_exogenous_mismatches': 0,
        'independent_exogenous_frames_checked': sum(len(values[-1]) for values in inputs.values()),
        'rf_pass_mask_mismatches': 0,
        'teacher_evaluation_exogenous_hash_intersection': {
            'teacher_unique_frames': len(teacher_hashes),
            'archive_unique_frames': len(evaluation_hashes),
            'shared_frames': len(intersection),
        },
        'checkpoints_sha256_by_seed': {str(seed): sha for seed, (_, sha) in checkpoints.items()},
        'chunk_receipts': [file_receipt(output, checkpoint_path(folder, key)) for key in tasks],
        'artifacts': {name: file_receipt(output, output / name) for name in (
            'frames.jsonl', 'summary.json', 'summary.csv', 'pair_differences.json',
            'pair_differences.csv')},
    }


def verify_serial_gpu():
    result = subprocess.run(
        ['nvidia-smi', '--id=' + GPU_UUID, '--query-compute-apps=pid,process_name,used_gpu_memory',
         '--format=csv,noheader,nounits'],
        check=True, capture_output=True, text=True, timeout=10,
    )
    entries = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    occupants = [line for line in entries if line.split(',', 1)[0].strip() != str(os.getpid())]
    if occupants:
        raise RuntimeError(f'profile GPU has another compute process: {occupants}')
    return entries


def profile_summary(chunks):
    output = []
    for chunk in chunks:
        results = chunk['records']
        decision = np.asarray([row['decision_ms'] for row in results])
        components = {name: float(np.mean([row[name] for row in results])) for name in COMPONENTS}
        output.append({
            'method': chunk['key'][2], 'frames': len(results),
            'seed': chunk['key'][1], 'elapsed_seconds': chunk['elapsed_seconds'],
            'decision_mean_ms': float(decision.mean()),
            'decision_p95_ms': float(np.percentile(decision, 95)),
            'decision_le_150_ms_rate': float((decision <= 150).mean()),
            **components,
            'component_shares': {key: value / decision.mean() for key, value in components.items()},
        })
    return output


def profile_phase(output, manifest, args, cores):
    if args.workers != 1 or len(os.sched_getaffinity(0)) != 1:
        raise RuntimeError('the profile requires one process pinned to one logical CPU')
    before = verify_serial_gpu()
    checkpoints, _ = load_pretraining(output, manifest)
    _, _, binding, mask = prepare_protocol()
    if binding != manifest['identity']['frozen_rf_binding']:
        raise ValueError('frozen RF binding changed while preparing the profile')
    archive, _ = archive_references(mask, summary=False)
    cfg = paper_legacy_config(PROFILE_FRAMES)
    seed = 42
    work = legacy_workloads(cfg, PROFILE_FRAMES, seed)
    tape = build_exogenous_tape(cfg, PROFILE_FRAMES, seed)
    hashes = archive['legacy', seed][:PROFILE_FRAMES]
    reference = exogenous_reference(cfg, work, seed, legacy_tape=tape)
    if [row['exogenous_hash'] for row in reference] != hashes:
        raise ValueError('profile inputs differ from the archived legacy prefix')
    tasks = {('legacy', seed, method): (
        cfg, work, None, tape, hashes, *(checkpoints[seed] if method != CLIMB_16 else (None, None)))
        for method in PROFILE_METHODS}
    arguments = {key: (key, *values[:-1], True) for key, values in tasks.items()}
    chunks, folder = evaluation_chunks(output, manifest, tasks, arguments, args, cores, profile=True)
    after = verify_serial_gpu()
    cpu, = os.sched_getaffinity(0)
    topology = Path(f'/sys/devices/system/cpu/cpu{cpu}/topology')
    machine = {name: (topology / name).read_text().strip()
               for name in ('physical_package_id', 'core_id', 'thread_siblings_list')}
    summary = {
        'pid': os.getpid(), 'logical_cpu': cpu, 'topology': machine,
        'compute_processes_before': before, 'compute_processes_after': after,
        'external_compute_processes_detected': 0,
        'same_archived_exogenous_prefix': True, 'methods': profile_summary(chunks),
    }
    atomic_jsonl(output / 'profile_frames.jsonl',
                 (row for chunk in chunks for row in chunk['records']))
    atomic_json(output / 'profile_summary.json', summary)
    return {
        'chunks': len(chunks), 'frames': sum(len(chunk['records']) for chunk in chunks),
        'archive_exogenous_mismatches': 0,
        'max_true_dpp_abs_error': max(chunk['max_true_dpp_abs_error'] for chunk in chunks),
        'chunk_receipts': [file_receipt(output, checkpoint_path(folder, key)) for key in tasks],
        'artifacts': {name: file_receipt(output, output / name)
                      for name in ('profile_frames.jsonl', 'profile_summary.json')},
    }


def number(value, precision=3):
    return '—' if value is None else f'{value:.{precision}f}'


def percent(value):
    return '—' if value is None else f'{100 * value:.1f}%'


def table(headers, rows):
    return ['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |',
            *('| ' + ' | '.join(map(str, row)) + ' |' for row in rows), '']


def report(output, manifest):
    """Render point estimates and key seed-paired contrasts for every window."""
    pretrain = read_json(output / 'pretrain_summary.json')
    closed_loop = read_json(output / 'summary.json')
    profile = read_json(output / 'profile_summary.json')
    pairs = read_json(output / 'pair_differences.json')['rows']
    lookup = {(row['arm'], row['window'], row['method'], row['metric']): row['mean']
              for row in closed_loop['method_intervals']}
    diff = {(row['arm'], row['window'], row['first'], row['second'], row['metric']): row
            for row in pairs}

    def stats(arm, window, method, metrics, proportions=()):
        return [(percent if key in proportions else number)(lookup.get((arm, window, method, key)))
                for key in metrics]

    lines = [
        '# 3 BS × 10 UE 高质量老师预训练与小预算验证', '',
        '老师使用独立 legacy 环境种子 7042、7123、7456，以固定 Δt = 0.5 的原生宽搜索生成标签。'
        '每个学生按自己的老师轨迹作 448 帧训练与 64 帧验证，评估与 RF 轨迹均未参与离线训练。'
        '验证损失最低的训练轮次决定各种子的 checkpoint。', '',
        '评估表为环境种子的等权均值。配对差使用同一环境种子内的前者减后者。'
        '描述性 95% 区间为种子间 t 区间。全部指标的逐种子值、均值和区间见 '
        '`summary.json` 与 `pair_differences.json`。', '',
        '## Phase 0 老师轨迹', '',
    ]
    teacher_rows, student_rows = [], []
    for saved in pretrain['checkpoints']:
        seed = saved['eval_seed']
        teacher = saved['capture']['teacher']
        student = saved['training']['supervised_training']
        teacher_rows.append([seed, saved['train_seed'], number(teacher['delay_penalty_s']),
                             number(teacher['mean_backlog_mbit']),
                             number(teacher['final_backlog_mbit']),
                             number(teacher['mean_leo_users']),
                             '/'.join(map(number, teacher['mean_leo_users_by_bs'])),
                             percent(teacher['fallback_mtd_rate'])])
        for split, label in (('train', '训练'), ('validation', '验证')):
            metrics = student[split]
            student_rows.append([
                seed, label, student['best_epoch'], number(student['epoch_history'][0][split]['loss'], 5),
                number(metrics['loss'], 5), percent(metrics['bit_accuracy']),
                percent(metrics['leo_precision']), percent(metrics['leo_recall']),
                percent(metrics['leo_f1']), percent(metrics['teacher_leo_bit_rate']),
                percent(metrics['predicted_leo_bit_rate']),
                number(metrics['teacher_mean_leo_users']), number(metrics['b_base_mean_leo_users']),
            ])
    lines += table(('评估种子', '老师种子', '时延 s', '平均积压 Mbit', '末帧积压 Mbit',
                    'LEO/帧', 'BS0/1/2 上星数', 'MTD 兜底'), teacher_rows)
    lines += ['## Phase 0 监督学习', '',
              '逐位指标和上星类占比基于可卸载位置，b=0 为上星类。', '']
    lines += table(('种子', '数据', '最优 epoch', '初始 loss', '最佳 checkpoint loss',
                    '逐位准确率', 'LEO Precision', 'LEO Recall', 'LEO F1', '老师 LEO 类占比',
                    'DNN LEO 类占比', '老师 LEO/帧', 'DNN LEO/帧'), student_rows)

    main_metrics = (
        'delay_penalty_s', 'mean_backlog_mbit', 'final_backlog_mbit', 'mean_backlog_mbit_per_ue',
        'final_backlog_mbit_per_ue', 'backlog_positive_rate', 'bs_energy_j_per_bs_frame',
        'bs_over_180_j_rate', 'bs_virtual_mean_j', 'bs_virtual_final_j',
        'decision_mean_ms', 'decision_p95_ms', 'decision_le_150_ms_rate')
    main_headers = ('方法', '时延 s', '平均积压 Mbit', '末帧积压 Mbit', '平均积压/UE Mbit',
                    '末帧积压/UE Mbit', '积压>0 帧', '能耗 J/BS/帧', '单站>180 J',
                    '虚拟队列均值 J', '虚拟队列末值 J', '决策均值 ms', 'P95 ms', '≤150 ms')
    diagnostics = (
        'mean_leo_users', 'mean_leo_bs0', 'mean_leo_bs1', 'mean_leo_bs2',
        'dnn_base_leo_users', 'dnn_base_leo_bs0', 'dnn_base_leo_bs1', 'dnn_base_leo_bs2',
        'dnn_base_bit_agreement', 'dnn_base_eligible_bit_agreement', 'dnn_base_action_selected_rate',
        'fallback_rate', 'fallback_cob_rate', 'fallback_mtd_rate', 'mean_candidate_count',
        'online_updates', 'delta_t_first', 'delta_t_final')
    diagnostics_headers = (
        '方法', 'LEO/帧', 'BS0', 'BS1', 'BS2', 'DNN 原始 LEO/帧', 'DNN BS0', 'DNN BS1',
        'DNN BS2', '30 位重合', '可卸载位重合', '原始动作直接选中', '兜底率', 'COB 兜底',
        'MTD 兜底', '候选/帧', '更新次数/种子', '起点 Δt', '末帧 Δt')
    for arm in TREATMENTS:
        lines += [f'## Phase 1 · {arm}', '']
        methods = (*TREATMENTS[arm], *ARCHIVE_METHODS[arm])
        for window in manifest['identity']['evaluations'][arm]['windows']:
            lines += [f'### {window}', '']
            lines += table(main_headers, (
                [method, *stats(arm, window, method, main_metrics, (
                    'backlog_positive_rate', 'bs_over_180_j_rate', 'decision_le_150_ms_rate'))]
                for method in methods))
            lines += table(diagnostics_headers, (
                [method, *stats(arm, window, method, diagnostics, (
                    'dnn_base_bit_agreement', 'dnn_base_eligible_bit_agreement',
                    'dnn_base_action_selected_rate', 'fallback_rate', 'fallback_cob_rate',
                    'fallback_mtd_rate'))] for method in methods))
            lines += ['配对差为均值 [描述性 95% 区间]。', '']
            core = ('delay_penalty_s', 'mean_backlog_mbit', 'final_backlog_mbit',
                    'bs_energy_j_per_bs_frame', 'fallback_mtd_rate')
            rows = []
            for method in TREATMENTS[arm]:
                for baseline in (CLIMB_16, 'LDA_trueDPP', 'MTD', COLD_A):
                    deltas = [diff[arm, window, method, baseline, metric] for metric in core]
                    rows.append([method, baseline, *[
                        f'{number(row["mean"])} [{number(row["ci95_low"])}, '
                        f'{number(row["ci95_high"])}]' for row in deltas]])
            lines += table(('处理', '基线', 'Δ时延 s', 'Δ平均积压 Mbit', 'Δ末帧积压 Mbit',
                            'Δ能耗 J/BS/帧', 'ΔMTD 兜底比例'), rows)

    lines += [
        '## Phase 2 · 单进程剖析', '',
        f'种子 42 的 legacy 前 32 帧。单进程绑定逻辑 CPU {profile["logical_cpu"]}，'
        f'对应物理核 {profile["topology"]["core_id"]}。运行前后及处理切换处检查 GPU 计算进程。'
        '决策墙钟含 GPU 同步，DNN 项含特征组装。百分比为分项均值除以总均值。', '',
    ]
    lines += table(('处理', '决策均值 ms', 'P95 ms', '≤150 ms', 'DNN ms（占比）',
                    'BS 优化 ms（占比）', 'LEO 优化 ms（占比）', '其他 ms（占比）'), (
        [m['method'], number(m['decision_mean_ms']), number(m['decision_p95_ms']),
         percent(m['decision_le_150_ms_rate']),
         *(f'{number(m[name])} ({percent(m["component_shares"][name])})' for name in COMPONENTS)]
        for m in profile['methods']))
    lines += [
        '## 校验', '',
        f'- 评估 {manifest["stages"]["evaluate"]["frames"]} 帧和剖析 '
        f'{manifest["stages"]["profile"]["frames"]} 帧均与上一轮外生输入逐帧配对，错配为零。',
        '- 老师采集和归档评估的外生哈希集合无交集。老师、闭环与剖析的物理约束越界计数均为零。'
        f'解析与后验 true_dpp 最大绝对误差为 {manifest["max_true_dpp_abs_error"]:.3e}。',
        '- Phase 1 的跨轮决策计时来自各自并行运行。Phase 2 提供同一核、同一 GPU '
        '和同一前缀上的实测墙钟对照。',
        '- DNN 原始动作以 0.5 量化，30 位重合率将两侧不可卸载的本地位规范为 0。'
        'RF 不可用链路仍可出现在 DNN 原始提议中，实际搜索按物理可行性投影。',
        '',
    ]
    atomic_bytes(output / 'report.md', '\n'.join(lines).encode())


def validate_complete_stage(output, manifest, phase):
    stage = manifest['stages'][phase]
    if phase == 'pretrain':
        load_pretraining(output, manifest)
        return
    for receipt in (*stage['artifacts'].values(), *stage['chunk_receipts']):
        validate_receipt(output, output / receipt['path'], receipt)


def run(args):
    phase = args.phase
    root = OUTPUT_ROOT.resolve()
    output = root / 'smoke' if args.smoke else root
    if args.workers < 1 or args.workers > len(physical_cores()):
        raise ValueError('worker count exceeds the available distinct physical cores')
    if phase == 'profile' and args.workers != 1:
        raise ValueError('profile requires --workers 1')
    available = os.sched_getaffinity(0)
    cores = physical_cores()
    if args.workers == 1:
        os.sched_setaffinity(0, {cores[0]})
    try:
        hardware, gate = require_gpu(args.gate_log)
        identity = json.loads(json.dumps(make_identity(args.smoke, hardware), allow_nan=False))
        identity_sha = checksum(identity)
        output.mkdir(parents=True, exist_ok=True)
        manifest_path = output / 'manifest.json'
        with OutputLock(output):
            if manifest_path.is_file():
                manifest = read_json(manifest_path)
                if manifest['identity_sha256'] != identity_sha or manifest['identity'] != identity:
                    raise ValueError('refusing to resume an experiment with a changed identity')
                if phase in manifest['stages'] and not args.resume:
                    raise FileExistsError(f'{phase} already started, use --resume to verify or continue')
            else:
                allowed = {'.solver-objective-audit.lock', 'provenance'}
                if output == root:
                    allowed.add('smoke')
                if any(path.name not in allowed and not path.name.startswith('manifest.json.tmp.')
                       for path in output.iterdir()):
                    raise FileExistsError('refusing to write into an unrelated result directory')
                manifest = {'schema': SCHEMA, 'identity': identity, 'identity_sha256': identity_sha,
                            'status': 'running', 'stages': {}}
            for earlier in PHASES[:PHASES.index(phase)]:
                if manifest['stages'].get(earlier, {}).get('status') != 'complete':
                    raise RuntimeError(f'phase {phase} requires completed phase {earlier}')
                validate_complete_stage(output, manifest, earlier)
            if manifest['stages'].get(phase, {}).get('status') == 'complete':
                validate_complete_stage(output, manifest, phase)
                if phase == 'profile':
                    validate_receipt(output, output / 'report.md', manifest['report'])
                print(f'{phase} already complete and verified', flush=True)
                return
            stages = manifest['stages']
            prior_stage = stages.get(phase, {})
            if (phase == 'profile' and prior_stage.get('complete_chunks')
                    and prior_stage['cpu_affinity_per_worker'] != cores[:1]):
                raise ValueError('profile resume must use the same physical CPU core')
            stages[phase] = {'status': 'running', 'workers': args.workers,
                             'cpu_affinity_per_worker': cores[:args.workers], 'gpu_gate': gate,
                             'attempts': [*stages.get(phase, {}).get('attempts', []), {
                                 'workers': args.workers, 'gpu_gate': gate,
                                 'unix_started': time.time()}]}
            manifest['status'] = 'running'
            atomic_json(manifest_path, manifest)
            began = time.perf_counter()
            try:
                worker = {'pretrain': pretrain_phase, 'evaluate': evaluate_phase,
                          'profile': profile_phase}[phase]
                result = worker(output, manifest, args, cores)
                stages[phase].update(result, status='complete',
                                     invocation_elapsed_seconds=time.perf_counter() - began)
                if phase == 'profile':
                    manifest.update(
                        status='complete', max_true_dpp_abs_error=max(
                            item['max_true_dpp_abs_error'] for item in stages.values()),
                        true_dpp_atol=EXACT_DPP_ATOL, exogenous_pairing_mismatches=0,
                        physical_violations={'bs_frequency': 0, 'sat_energy': 0,
                                             'sat_frequency': 0})
                    report(output, manifest)
                    manifest['report'] = file_receipt(output, output / 'report.md')
            except Exception as error:
                stages[phase].update(status='failed', error=repr(error),
                                     invocation_elapsed_seconds=time.perf_counter() - began)
                manifest['status'] = 'failed'
                atomic_json(manifest_path, manifest)
                raise
            atomic_json(manifest_path, manifest)
    finally:
        os.sched_setaffinity(0, available)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=PHASES, required=True)
    parser.add_argument('--gate-log', type=Path, default=os.environ.get('LDA_GPU_GATE_LOG'))
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args(argv)
    if args.gate_log is None:
        parser.error('provide --gate-log or set LDA_GPU_GATE_LOG to the host PASS receipt')
    if args.smoke and args.phase == 'profile':
        parser.error('profile uses the exact 32 frame formal prefix and formal checkpoints')
    run(args)


if __name__ == '__main__':
    main()
