"""Audit archived rankers on legacy teacher holdouts and choose a frozen alpha."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from analysis.run_scale_3x10_pretrained_dnn import (
    OUTPUT_ROOT as TEACHER_ROOT,
    file_receipt,
    paths_for_teacher,
    validate_receipt,
)
from analysis.run_scale_3x10_true_dpp import checksum, read_json, require_gpu
from analysis.run_solver_objective_audit import OutputLock, atomic_json, digest, write_csv
from analysis.scale_3x10_equivariant_offline import (
    OUTPUT_ROOT as EQUIVARIANT_ROOT,
    read_teacher_archive,
)
from analysis.scale_3x10_pretrain_teacher import EVAL_SEEDS, FRAMES, TRAIN_FRAMES, TRAIN_SEED_OFFSET
from analysis.scale_3x10_trajectory import hash_inputs
from core.models.dnn_model import OffloadingActor
from core.models.equivariant_actor import EquivariantOffloadingActor


OUTPUT_ROOT = EQUIVARIANT_ROOT.with_name('scale_3x10_equivariant_topk')
ALPHAS = (0.15, 0.20, 0.25, 0.30, 0.50)
DEVICE = torch.device('cuda:0')
SCHEMA = 'lda-3x10-topk-offline-ranking-v1'
METRICS = ('average_precision', 'roc_auc', 'top5_precision', 'top5_recall', 'precision_at_k_true')


def _absolute_receipt(path):
    return {'path': str(path.resolve()), 'sha256': digest(path), 'bytes': path.stat().st_size}


def _equivariant_checkpoints():
    """Check the candidate weights against the prior manifest and training history."""
    manifest_path = EQUIVARIANT_ROOT / 'manifest.json'
    manifest = read_json(manifest_path)
    if manifest['status'] != 'complete' or manifest['identity_sha256'] != checksum(manifest['identity']):
        raise ValueError('equivariant source experiment is incomplete or has an invalid identity')
    summary_path = EQUIVARIANT_ROOT / 'offline_summary.json'
    validate_receipt(EQUIVARIANT_ROOT, summary_path, manifest['identity']['offline_summary'])
    source = read_json(summary_path)
    spec = source['training_spec']
    if (set(spec['alphas']) != set(ALPHAS) or spec['training_domain'] != 'legacy_teacher_only'
            or spec['train_frames'] != [0, TRAIN_FRAMES]
            or spec['validation_frames'] != [TRAIN_FRAMES, FRAMES]):
        raise ValueError('unexpected equivariant teacher-training specification')
    for name in ('core/models/dnn_model.py', 'core/models/equivariant_actor.py'):
        if digest(name) != spec['sources_sha256'][name]:
            raise ValueError(f'archived actor source differs for {name}')
    histories_path = EQUIVARIANT_ROOT / 'offline_histories.json'
    validate_receipt(EQUIVARIANT_ROOT, histories_path, source['artifacts'][histories_path.name])
    records = read_json(histories_path)
    expected = {(seed, alpha) for seed in EVAL_SEEDS for alpha in ALPHAS}
    candidates = {}
    for row in records:
        seed = row['teacher_seed'] - TRAIN_SEED_OFFSET
        alpha = row['alpha']
        key = seed, alpha
        if key not in expected or key in candidates:
            raise ValueError(f'unknown or duplicate archived candidate {key}')
        path = (EQUIVARIANT_ROOT / 'checkpoints' / 'offline_candidates'
                / f'equivariant_seed{seed}_alpha{alpha:.2f}.pt')
        validate_receipt(EQUIVARIANT_ROOT, path, row['checkpoint'])
        candidates[key] = path
    if set(candidates) != expected:
        raise ValueError('archived checkpoint sweep is incomplete')
    receipts = [_absolute_receipt(path) for path in (manifest_path, summary_path, histories_path)]
    return candidates, receipts, spec


def _archived_channel_scores(seed, dataset, archived_entry):
    """Read the teacher's exact physical values and bind them to the NPZ frames."""
    states, targets, eligible = dataset
    paths = paths_for_teacher(TEACHER_ROOT, seed)
    with np.load(paths['labels'], allow_pickle=False) as payload:
        hashes = payload['exogenous_hashes'].tolist()
    validate_receipt(TEACHER_ROOT, paths['frames'], archived_entry['capture']['frames'])
    with paths['frames'].open(encoding='utf-8') as stream:
        rows = [json.loads(line) for line in stream]
    count = targets.shape[1] * targets.shape[2]
    sat_slice = slice(4 * count + 2 * targets.shape[1], 5 * count + 2 * targets.shape[1])
    if len(rows) != FRAMES:
        raise ValueError(f'wrong teacher trajectory length for seed {seed}')
    scores = []
    for frame, row in enumerate(rows[TRAIN_FRAMES:], TRAIN_FRAMES):
        workload = np.asarray(row['workload_bits'], dtype=float)
        sat_rate = np.asarray(row['channels']['R_sat_bps'], dtype=float)
        if (row['arm'] != 'legacy' or row['seed'] != TRAIN_SEED_OFFSET + seed
                or row['frame'] != frame or hashes[frame] != row['exogenous_hash']
                or hash_inputs(row) != hashes[frame]
                or not np.array_equal(np.asarray(row['action']['b']), targets[frame])
                or not np.array_equal(np.asarray(row['action']['l']) == 0, eligible[frame])
                or not np.array_equal((workload.ravel() / 1e6).astype(np.float32),
                                      states[frame, 0, :count])
                or not np.array_equal((sat_rate.ravel() / 1e7).astype(np.float32),
                                      states[frame, 0, sat_slice])):
            raise ValueError(f'teacher physical inputs do not match NPZ seed {seed}, frame {frame}')
        scores.append(-workload / (sat_rate + 1e-9))
    return np.stack(scores), _absolute_receipt(paths['frames'])


def _flat_auc_metrics(scores, positive):
    """Compute non-interpolated AP and tie-averaged ROC AUC by score groups."""
    positives = int(positive.sum())
    negatives = len(positive) - positives
    if not positives:
        return None, None
    order = np.argsort(-scores, kind='stable')
    scores, positive = scores[order], positive[order]
    ends = np.r_[np.flatnonzero(scores[:-1] != scores[1:]), len(scores) - 1]
    true_positive = np.cumsum(positive)[ends]
    group_positive = np.diff(np.r_[0, true_positive])
    average_precision = float(np.dot(group_positive, true_positive / (ends + 1)) / positives)
    if not negatives:
        return average_precision, None
    false_positive = ends + 1 - true_positive
    group_negative = np.diff(np.r_[0, false_positive])
    pair_wins = np.dot(group_positive, negatives - false_positive + 0.5 * group_negative)
    return average_precision, float(pair_wins / (positives * negatives))


def ranking_metrics(scores, targets, eligible):
    """Score within a validation teacher and macro-average its framewise Top-k values."""
    scores, targets, eligible = np.asarray(scores), np.asarray(targets), np.asarray(eligible, bool)
    if scores.shape != targets.shape or scores.shape != eligible.shape or not len(scores):
        raise ValueError('expected nonempty, matching [frame, BS, user] scores and labels')
    scores = scores.reshape(len(scores), -1)
    targets = targets.reshape(len(targets), -1)
    eligible = eligible.reshape(len(eligible), -1)
    if not np.isfinite(scores[eligible]).all() or not np.isin(targets[eligible], (0, 1)).all():
        raise ValueError('nonfinite ranking score or nonbinary offloading label')
    positive = targets == 0
    ap, roc = _flat_auc_metrics(scores[eligible], positive[eligible])
    top5_precision, top5_recall, precision_at_k_true = [], [], []
    empty_frames, no_positive_frames = 0, 0
    for frame_scores, frame_labels, mask in zip(scores, positive, eligible, strict=True):
        # Masking retains flattened station/user order, the stable secondary key.
        labels = frame_labels[mask]
        ranked = labels[np.argsort(-frame_scores[mask], kind='stable')]
        k5 = min(5, len(ranked))
        k_true = int(ranked.sum())
        hits = int(ranked[:k5].sum())
        empty_frames += k5 == 0
        no_positive_frames += k_true == 0
        top5_precision.append(hits / k5 if k5 else 0.0)
        top5_recall.append(hits / k_true if k_true else 0.0)
        precision_at_k_true.append(float(ranked[:k_true].mean()) if k_true else 0.0)
    return {
        'average_precision': ap, 'roc_auc': roc,
        'top5_precision': float(np.mean(top5_precision)), 'top5_recall': float(np.mean(top5_recall)),
        'precision_at_k_true': float(np.mean(precision_at_k_true)),
        'eligible_bits': int(eligible.sum()), 'positive_bits': int((positive & eligible).sum()),
        'frames': len(scores), 'empty_eligible_frames': empty_frames,
        'zero_positive_frames': no_positive_frames,
    }


@torch.inference_mode()
def _validate_model(model, predict, val_states, datasets):
    results = {}
    model.eval()
    for seed, states in val_states.items():
        logits = predict(states)
        targets, eligible = datasets[seed][1:]
        if (tuple(logits.shape) != targets[TRAIN_FRAMES:].shape or logits.device != DEVICE
                or not torch.isfinite(logits).all().item()):
            raise ValueError('actor returned invalid validation logits or used a different device')
        scores = (1 - torch.sigmoid(logits)).cpu().numpy()
        results[seed] = ranking_metrics(scores, targets[TRAIN_FRAMES:], eligible[TRAIN_FRAMES:])
    return results


def _rows(training_seed, family, alpha, results):
    for seed in EVAL_SEEDS:
        yield {
            'model_family': family, 'alpha': alpha,
            'train_teacher_seed': TRAIN_SEED_OFFSET + training_seed,
            'validation_teacher_seed': TRAIN_SEED_OFFSET + seed,
            'relation': 'same' if seed == training_seed else 'cross',
            **results[seed],
        }


def _macro_rows(matrix):
    groups = [('equivariant', alpha) for alpha in ALPHAS] + [('mlp', 0.50), ('satdelay', None)]
    macro = []
    for family, alpha in groups:
        for relation in ('same', 'cross'):
            rows = [row for row in matrix if (row['model_family'], row['alpha'], row['relation'])
                    == (family, alpha, relation)]
            macro_row = {'model_family': family, 'alpha': alpha, 'relation': relation,
                         'pairs': len(rows)}
            for key in METRICS:
                values = [row[key] for row in rows if row[key] is not None]
                macro_row[key] = float(np.mean(values)) if values else None
            macro.append(macro_row)
    return macro


def run_offline(gate_log):
    """Complete Phase 0 without loading or generating evaluation or RF frames."""
    started = perf_counter()
    hardware, gate = require_gpu(Path(gate_log))
    candidates, receipts, equiv_spec = _equivariant_checkpoints()
    datasets, provenance, entries, teacher_manifest_sha = read_teacher_archive()
    if (equiv_spec['teacher_archive_manifest_sha256'] != teacher_manifest_sha
            or equiv_spec['training_data'] != provenance):
        raise ValueError('saved equivariant candidates and teacher input receipts disagree')
    for path in (TEACHER_ROOT / 'manifest.json', TEACHER_ROOT / 'pretrain_summary.json'):
        receipts.append(_absolute_receipt(path))
    receipts.extend(_absolute_receipt(path) for path in candidates.values())
    val_states = {
        seed: torch.as_tensor(data[0][TRAIN_FRAMES:], device=DEVICE)
        for seed, data in datasets.items()
    }
    fair_counts, satdelay_results = {}, {}
    for seed, dataset in datasets.items():
        source = provenance[str(seed)]
        paths = paths_for_teacher(TEACHER_ROOT, seed)
        receipts.extend(_absolute_receipt(paths[kind]) for kind in ('capture', 'training'))
        for name, expected in (('labels', 'labels_sha256'), ('mlp_checkpoint', 'mlp_checkpoint_sha256')):
            receipt = _absolute_receipt(Path(source[f'{name}_path']))
            if receipt['sha256'] != source[expected]:
                raise ValueError(f'{name} hash changed while reading seed {seed}')
            receipts.append(receipt)
        satdelay_scores, frame_receipt = _archived_channel_scores(seed, dataset, entries[seed])
        receipts.append(frame_receipt)
        _, targets, eligible = dataset
        counts = ((targets[:TRAIN_FRAMES] == 0) & eligible[:TRAIN_FRAMES]).sum(axis=(1, 2))
        fair_counts[str(seed)] = {'teacher_seed': TRAIN_SEED_OFFSET + seed, 'frames': len(counts),
                                  'leo_users_total': int(counts.sum()), 'mean_leo_users': float(counts.mean())}
        satdelay_results[seed] = ranking_metrics(satdelay_scores, targets[TRAIN_FRAMES:],
                                                eligible[TRAIN_FRAMES:])
    teacher_mean = (sum(value['leo_users_total'] for value in fair_counts.values())
                    / sum(value['frames'] for value in fair_counts.values()))

    matrix = []
    shared = EquivariantOffloadingActor(num_bs=3, num_users=10, hidden_dim=64).to(DEVICE)
    legacy = nn.ModuleList([OffloadingActor(10, num_bs=3, hidden_dim=640) for _ in range(3)]).to(DEVICE)

    def predict_shared(states):
        return shared(states[:, 0, :])

    def predict_mlp(states):
        return torch.stack([head(states[:, bs]) for bs, head in enumerate(legacy)], dim=1)

    for seed in EVAL_SEEDS:
        for alpha in ALPHAS:
            weights = torch.load(candidates[seed, alpha], map_location='cpu', weights_only=True)
            shared.load_state_dict(weights, strict=True)
            results = _validate_model(shared, predict_shared, val_states, datasets)
            matrix.extend(_rows(seed, 'equivariant', alpha, results))
        mlp_path = Path(provenance[str(seed)]['mlp_checkpoint_path'])
        weights = torch.load(mlp_path, map_location='cpu', weights_only=True)
        for head, state in zip(legacy, weights, strict=True):
            head.load_state_dict(state, strict=True)
        results = _validate_model(legacy, predict_mlp, val_states, datasets)
        matrix.extend(_rows(seed, 'mlp', 0.50, results))
        # The channel score has no fitted parameters. The same directed-pair
        # grouping provides matched aggregate comparisons with the learned rankers.
        matrix.extend(_rows(seed, 'satdelay', None, satdelay_results))

    macro = _macro_rows(matrix)
    alpha_candidates = [row for row in macro if row['model_family'] == 'equivariant'
                        and row['relation'] == 'same']
    winner = min(alpha_candidates, key=lambda row: (
        -row['average_precision'], -row['top5_precision'], row['alpha']))
    selected_alpha = winner['alpha']
    # The selection cites the same verified candidate receipts already listed among inputs.
    by_path = {receipt['path']: receipt for receipt in receipts}
    checkpoints = {
        str(seed): by_path[str(candidates[seed, selected_alpha].resolve())] for seed in EVAL_SEEDS
    }
    return {
        'schema': SCHEMA,
        'selected_alpha': selected_alpha,
        'k_fixed': round(teacher_mean),
        'k_fixed_teacher_mean': teacher_mean,
        'k_fixed_training_counts': fair_counts,
        'checkpoints_by_seed': checkpoints,
        'validation_matrix': matrix,
        'validation_macro': macro,
        'alpha_selection': {
            'primary': 'matched teacher average precision',
            'secondary': 'matched teacher Top-5 precision',
            'exact_tie': 'smallest alpha',
            'matched_equivariant_metrics': alpha_candidates,
        },
        'metric_protocol': {
            'score': '1 - sigmoid(logit); channel score -workload_bits / (satellite_rate_bps + 1e-9)',
            'eligible': 'teacher offload_mask in legacy teacher validation frames only',
            'positive': 'teacher b=0',
            'auc_scope': 'pool eligible bits within each target holdout; equal-weight teacher-pair means',
            'auc_undefined': 'AP and ROC AUC omitted from means if no positives; ROC AUC also if no negatives',
            'topk_scope': 'macro over frames within each target holdout; equal-weight teacher-pair means',
            'top5': 'take min(5, eligible_count), break ties by flattened station/user index',
            'topk_zero_denominator': 'use zero for the corresponding frame-level metric',
            'satdelay_pairing': 'fitted on no seed; reevaluate the same target under each directed pairing',
            'train_count_frames': [0, TRAIN_FRAMES],
            'validation_frames': [TRAIN_FRAMES, FRAMES],
            'teacher_seeds': [TRAIN_SEED_OFFSET + seed for seed in EVAL_SEEDS],
            'evaluation_or_rf_frames_read': 0,
            'training_steps': 0,
        },
        'input_receipts': sorted(receipts, key=lambda receipt: receipt['path']),
        'hardware': hardware,
        'gpu_gate': gate,
        'elapsed_seconds': perf_counter() - started,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gate-log', type=Path, default=os.environ.get('LDA_GPU_GATE_LOG'))
    args = parser.parse_args()
    if args.gate_log is None:
        parser.error('supply --gate-log or LDA_GPU_GATE_LOG from scripts/formal_gpu_gate')
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    with OutputLock(OUTPUT_ROOT):
        summary = run_offline(args.gate_log)
        matrix_path = OUTPUT_ROOT / 'offline_ranking_matrix.csv'
        macro_path = OUTPUT_ROOT / 'offline_ranking_macro.csv'
        write_csv(matrix_path, summary['validation_matrix'])
        write_csv(macro_path, summary['validation_macro'])
        summary['artifacts'] = {
            path.name: file_receipt(OUTPUT_ROOT, path) for path in (matrix_path, macro_path)
        }
        atomic_json(OUTPUT_ROOT / 'offline_summary.json', summary)
    print(f'top-k offline complete: alpha={summary["selected_alpha"]:.2f}, '
          f'k_fixed={summary["k_fixed"]}, {summary["elapsed_seconds"]:.2f}s', flush=True)


if __name__ == '__main__':
    main()
