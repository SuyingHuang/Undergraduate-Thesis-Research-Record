"""Reproduce the frozen five-seed inputs and complete the pooled actor weights."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch

from analysis.run_scale_3x10_pretrained_dnn import paper_legacy_config, validate_receipt
from analysis.run_scale_3x10_true_dpp import (
    HORIZONS, arm_config, checksum, legacy_workloads, prepare_protocol, read_json, require_gpu,
)
from analysis.run_search_ablation import build_exogenous_tape
from analysis.run_solver_objective_audit import atomic_json, digest
from analysis.scale_3x10_equivariant_offline import DEVICE, _save_weights, read_teacher_archive
from analysis.scale_3x10_pooled_topk_training import (
    ALPHA, K_FIXED, OUTPUT_ROOT as POOLED_ROOT, PARAMETERS, SCHEMA as TRAINING_SCHEMA,
    fit_seed, pooled_split, selection_key,
)
from analysis.scale_3x10_pretrain_teacher import (
    BATCH_SIZE, EPOCHS, EVAL_SEEDS, FRAMES, LEARNING_RATE, TRAIN_FRAMES, TRAIN_SEED_OFFSET,
)
from analysis.scale_3x10_topk_offline import METRICS, _absolute_receipt
from analysis.scale_3x10_trajectory import exogenous_reference
from run_sweeps import _scenario_hash, platform_workloads


SEEDS = (42, 123, 456, 789, 1000)
TEACHER_SEEDS = tuple(TRAIN_SEED_OFFSET + seed for seed in EVAL_SEEDS)
NEW_INIT_SEEDS = (789, 1000)


def prepare_legacy(seed):
    """Use the full legacy workload and tape for either a rollout or its prefix."""
    frames = HORIZONS['legacy']
    cfg = paper_legacy_config(frames)
    if cfg.resource_solver != 'coupled':
        raise ValueError('formal legacy arm requires the coupled resource solver')
    return {'cfg': cfg, 'workloads': legacy_workloads(cfg, frames, seed), 'pass_mask': None,
            'legacy_tape': build_exogenous_tape(cfg, frames, seed)}


def prepare_inputs():
    """Bind each arm to a single exogenous workload and optional channel tape."""
    protocol, rf_cfg, receipt, mask = prepare_protocol()
    if tuple(protocol['seeds'][:len(SEEDS)]) != SEEDS:
        raise ValueError('requested seeds differ from the first five frozen RF seeds')
    if protocol['frames'] < HORIZONS['rf'] or protocol['policy_seed_rule'] != 'matching environment seed':
        raise ValueError('frozen protocol horizon or policy seed rule differs')
    rf_cfg = arm_config(rf_cfg)
    rf_cfg.sim_frames = HORIZONS['rf']
    if rf_cfg.resource_solver != 'coupled':
        raise ValueError('formal RF arm requires the coupled resource solver')

    specs, full_hashes, prefix_hashes = {}, {}, {}
    for seed in SEEDS:
        specs['legacy', seed] = prepare_legacy(seed)
        full = platform_workloads(protocol, seed)
        full_hashes[str(seed)] = _scenario_hash(full)
        prefix = full[:HORIZONS['rf']].copy()
        prefix_hashes[str(seed)] = _scenario_hash(prefix)
        specs['rf', seed] = {'cfg': rf_cfg, 'workloads': prefix,
                             'pass_mask': mask[:HORIZONS['rf']].copy(), 'legacy_tape': None}
    if full_hashes != {str(seed): protocol['workload_hashes'][str(seed)] for seed in SEEDS}:
        raise ValueError('full RF workload hashes differ from the frozen protocol')
    return specs, {**receipt, 'workload_hashes': full_hashes, 'workload_hashes_match_protocol': True,
                   'workload_full_frames': protocol['frames'], 'workload_prefix_frames': HORIZONS['rf'],
                   'workload_prefix_hashes': prefix_hashes}


def expected_hashes(specs):
    """Make an independent episode without policy or queue updates for each seed."""
    fingerprints = {}
    for (arm, seed), spec in specs.items():
        reference = exogenous_reference(spec['cfg'], spec['workloads'], seed,
                                        legacy_tape=spec['legacy_tape'])
        if len(reference) != len(spec['workloads']):
            raise ValueError(f'incomplete independent input stream: {(arm, seed)}')
        if arm == 'rf' and not np.array_equal([row['pass_available'] for row in reference], spec['pass_mask']):
            raise ValueError(f'independent RF stream disagrees with the pass mask for seed {seed}')
        fingerprints[arm, seed] = tuple(row['exogenous_hash'] for row in reference)
    return fingerprints


def verify_teacher_isolation(fingerprints, offline):
    """Check frame-level overlap after offline completion and before evaluation."""
    teacher_hashes = set()
    for seed in TEACHER_SEEDS:
        receipt = offline['teacher_label_receipts'][str(seed)]
        path = Path(receipt['path'])
        if _absolute_receipt(path) != receipt:
            raise ValueError(f'teacher labels changed for seed {seed}')
        with np.load(path, allow_pickle=False) as labels:
            if (labels['train_seed'].item() != seed or labels['channel_backend'].item() != 'legacy'
                    or len(labels['exogenous_hashes']) != FRAMES):
                raise ValueError(f'wrong teacher episode for seed {seed}')
            teacher_hashes.update(labels['exogenous_hashes'].tolist())
    eval_hashes = {value for episode in fingerprints.values() for value in episode}
    overlap = teacher_hashes & eval_hashes
    if (len(teacher_hashes) != FRAMES * len(TEACHER_SEEDS)
            or len(eval_hashes) != sum(HORIZONS.values()) * len(SEEDS) or overlap):
        raise ValueError(f'nonunique formal inputs or teacher/evaluation overlap of {len(overlap)} frames')
    return {'teacher_unique_frames': len(teacher_hashes), 'evaluation_unique_frames': len(eval_hashes),
            'shared_frames': len(overlap)}


def _validate_ranking(seed, validation_matrix, details):
    subsets = (None, *TEACHER_SEEDS)
    if (len(validation_matrix) != len(subsets)
            or {row['validation_teacher_seed'] for row in validation_matrix} != set(subsets)):
        raise ValueError(f'incomplete ranking validation for initialization seed {seed}')
    for row in validation_matrix:
        teacher = row['validation_teacher_seed']
        expected_frames = (FRAMES - TRAIN_FRAMES) * (len(TEACHER_SEEDS) if teacher is None else 1)
        if (row['init_seed'] != seed or row['frames'] != expected_frames
                or any(not np.isfinite(row[name]) or not 0 <= row[name] <= 1 for name in METRICS)):
            raise ValueError(f'invalid ranking validation for initialization seed {seed}, subset {teacher}')
    history = details['history']
    if [row['epoch'] for row in history] != list(range(EPOCHS + 1)):
        raise ValueError(f'incomplete training history for seed {seed}')
    best = max(history[1:], key=lambda row: selection_key(row, row['epoch']))
    combined = next(row for row in validation_matrix if row['validation_teacher_seed'] is None)
    if (details['init_seed'] != seed or details['shuffle_seed'] != seed
            or best['epoch'] != details['best_epoch']
            or details['optimizer_steps'] != EPOCHS * len(EVAL_SEEDS) * TRAIN_FRAMES // BATCH_SIZE
            or any(best[name] != combined[name] for name in METRICS)):
        raise ValueError(f'published checkpoint does not match the prescribed selection for seed {seed}')
    return {**combined, 'best_epoch': details['best_epoch']}


def _archived_training(provenance, teacher_manifest_sha):
    manifest_path = POOLED_ROOT / 'manifest.json'
    summary_path = POOLED_ROOT / 'offline_summary.json'
    manifest = read_json(manifest_path)
    identity = manifest['identity']
    if manifest['status'] != 'complete' or manifest['identity_sha256'] != checksum(identity):
        raise ValueError('archived pooled run is incomplete or has an invalid identity')
    validate_receipt(POOLED_ROOT, summary_path, identity['offline_summary'])
    summary = read_json(summary_path)
    spec = summary['training_spec']
    expected = {
        'schema': TRAINING_SCHEMA, 'epochs': EPOCHS, 'batch_size': BATCH_SIZE,
        'num_bs': 3, 'num_users': 10, 'hidden_dim': 64, 'parameters': PARAMETERS,
        'alpha': ALPHA, 'gamma': 0.0, 'optimizer': 'Adam', 'learning_rate': LEARNING_RATE,
        'training_domain': 'legacy_teacher_only', 'teacher_seeds': list(TEACHER_SEEDS),
        'init_seeds': list(EVAL_SEEDS), 'shuffle_seed_policy': 'same as initialization seed',
        'train_frame_bounds_per_teacher': [0, TRAIN_FRAMES],
        'validation_frame_bounds_per_teacher': [TRAIN_FRAMES, FRAMES],
        'train_frames': len(TEACHER_SEEDS) * TRAIN_FRAMES,
        'validation_frames': len(TEACHER_SEEDS) * (FRAMES - TRAIN_FRAMES),
        'checkpoint_selection': ['pooled validation average precision',
                                 'pooled validation Top-5 precision', 'earliest epoch'],
        'teacher_archive_manifest_sha256': teacher_manifest_sha,
    }
    if (any(spec[key] != value for key, value in expected.items())
            or summary['training_data'] != provenance
            or summary['metric_protocol']['evaluation_or_rf_frames_read'] != 0
            or summary['selected_alpha'] != ALPHA or summary['k_fixed'] != K_FIXED
            or identity['checkpoint_by_seed'] != summary['checkpoints_by_seed']):
        raise ValueError('archived pooled training does not match the prescribed offline protocol')
    for path, sha256 in spec['sources_sha256'].items():
        if digest(path) != sha256:
            raise ValueError(f'archived training implementation differs at {path}')
    return summary, [_absolute_receipt(manifest_path), _absolute_receipt(summary_path)]


def prepare_weights(output):
    """Verify reused weights and train only the two missing seed checkpoints on GPU."""
    output = Path(output).resolve()
    if output.name != 'formal_3x10_unified_5seed' or output.parent != POOLED_ROOT.resolve().parent:
        raise ValueError('weight outputs must be isolated in the unified five-seed directory')
    gate_log = os.environ.get('LDA_GPU_GATE_LOG')
    if not gate_log:
        raise RuntimeError('attach the host formal GPU gate receipt before preparing weights')
    hardware, gate = require_gpu(Path(gate_log))
    if set(TEACHER_SEEDS) & set(SEEDS):
        raise ValueError('teacher and evaluation seeds overlap')
    datasets, provenance, _, teacher_manifest_sha = read_teacher_archive()
    train, valid = pooled_split(datasets)
    archive, source_receipts = _archived_training(provenance, teacher_manifest_sha)
    spec = {**archive['training_spec'], 'init_seeds': list(SEEDS)}
    if (len(train[0]), len(valid[0]), int(train[1].size), int(train[2].sum())) != (
            spec['train_frames'], spec['validation_frames'], spec['train_user_rows'], spec['train_eligible_users']):
        raise ValueError('loaded pooled teacher split does not match archive metadata')
    teacher_receipts = {str(entry['teacher_seed']): _absolute_receipt(Path(entry['labels_path']))
                        for entry in provenance.values()}
    if any(teacher_receipts[str(entry['teacher_seed'])]['sha256'] != entry['labels_sha256']
           for entry in provenance.values()):
        raise ValueError('teacher data changed after read')
    training_sha = checksum({'spec': spec, 'teachers': teacher_receipts, 'archive': source_receipts})

    checkpoint_paths, receipts, metrics, matrix, models = {}, {}, {}, [], {}
    for seed in EVAL_SEEDS:
        key = str(seed)
        path = POOLED_ROOT / 'checkpoints' / f'pooled_equivariant_seed{seed}.pt'
        receipt = _absolute_receipt(path)
        details = archive['models'][key]
        if receipt != archive['checkpoints_by_seed'][key] or receipt != details['checkpoint']:
            raise ValueError(f'reused actor checkpoint receipt failed for seed {seed}')
        ranking = [row for row in archive['validation_matrix'] if row['init_seed'] == seed]
        metrics[key] = _validate_ranking(seed, ranking, details)
        checkpoint_paths[seed], receipts[key] = path.resolve(), receipt
        models[key] = {**details, 'source': 'reused_read_only'}
        matrix.extend(ranking)

    folder = output / 'checkpoints'
    folder.mkdir(parents=True, exist_ok=True)
    gpu_data = None
    for seed in NEW_INIT_SEEDS:
        key = str(seed)
        path = folder / f'pooled_equivariant_seed{seed}.pt'
        receipt_path = path.with_suffix('.json')
        if receipt_path.exists():
            record = read_json(receipt_path)
            if (record.pop('receipt_sha256', None) != checksum(record)
                    or record['training_identity_sha256'] != training_sha
                    or _absolute_receipt(path) != record['checkpoint']):
                raise ValueError(f'seed {seed} training receipt, lineage or weight hash failed')
        else:
            if gpu_data is None:
                gpu_train = tuple(torch.as_tensor(array, device=DEVICE, dtype=torch.float32)
                                  for array in (train[0][:, 0, :], *train[1:]))
                gpu_data = gpu_train, (torch.as_tensor(valid[0][:, 0, :], device=DEVICE), *valid[1:])
            weights, ranking, details = fit_seed(seed, *gpu_data)
            _validate_ranking(seed, ranking, details)
            _save_weights(path, weights)
            record = {'training_identity_sha256': training_sha, 'checkpoint': _absolute_receipt(path),
                      'model': details, 'validation_matrix': ranking, 'gpu': hardware, 'gpu_gate': gate}
            atomic_json(receipt_path, {**record, 'receipt_sha256': checksum(record)})
        ranking, details = record['validation_matrix'], record['model']
        metrics[key] = _validate_ranking(seed, ranking, details)
        checkpoint_paths[seed], receipts[key] = path, record['checkpoint']
        models[key] = {**details, 'source': 'trained_for_unified_run', 'gpu_gate': record['gpu_gate'],
                       'training_receipt': _absolute_receipt(receipt_path)}
        matrix.extend(ranking)
        print(f'pooled init_seed={seed} best_epoch={details["best_epoch"]} '
              f'val_ap={metrics[key]["average_precision"]:.6f}', flush=True)

    offline = {'training_identity_sha256': training_sha, 'training_spec': spec,
               'metrics_by_seed': metrics, 'validation_matrix': matrix, 'models': models,
               'checkpoints_by_seed': receipts, 'k_fixed': K_FIXED, 'selected_alpha': ALPHA,
               'teacher_label_receipts': teacher_receipts, 'source_archive_receipts': source_receipts,
               'evaluation_frames_used': 0, 'rf_frames_used': 0}
    atomic_json(output / 'offline_summary.json', offline)
    return checkpoint_paths, offline
