"""Train frozen Top-k actors on pooled, independently collected legacy teachers."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from analysis.run_scale_3x10_pretrained_dnn import file_receipt, validate_receipt
from analysis.run_scale_3x10_true_dpp import checksum, read_json, require_gpu
from analysis.run_solver_objective_audit import OutputLock, atomic_json, digest, write_csv
from analysis.scale_3x10_equivariant_offline import (
    DEVICE, OLD_ROOT as TEACHER_ROOT, _save_weights, _shared_actor, read_teacher_archive,
)
from analysis.scale_3x10_pretrain_teacher import (
    BATCH_SIZE, EPOCHS, EVAL_SEEDS, FRAMES, LEARNING_RATE, TRAIN_FRAMES, TRAIN_SEED_OFFSET,
)
from analysis.scale_3x10_topk_offline import (
    METRICS, OUTPUT_ROOT as TOPK_ROOT, _absolute_receipt, ranking_metrics,
)
from core.models.dnn_model import FocalLoss
from utils.reproducibility import set_seed


OUTPUT_ROOT = TOPK_ROOT.with_name('scale_3x10_equivariant_pooled_topk')
SCHEMA = 'lda-3x10-pooled-topk-offline-v1'
ALPHA = 0.25
K_FIXED = 5
PARAMETERS = 36_353


def pooled_split(datasets):
    """Split within each teacher before concatenating in a fixed seed order."""
    if set(datasets) != set(EVAL_SEEDS) or any(
            any(len(value) != FRAMES for value in datasets[seed]) for seed in EVAL_SEEDS):
        raise ValueError('expected three complete, verified 512-frame teachers')
    train = tuple(np.concatenate([datasets[seed][i][:TRAIN_FRAMES] for seed in EVAL_SEEDS])
                  for i in range(3))
    valid = tuple(np.concatenate([datasets[seed][i][TRAIN_FRAMES:] for seed in EVAL_SEEDS])
                  for i in range(3))
    return train, valid


def selection_key(metrics, epoch):
    """Maximize validation AP, then Top-5 precision, with an earliest-epoch tie."""
    ap = metrics['average_precision']
    precision = metrics['top5_precision']
    if ap is None or not np.isfinite(ap) or not np.isfinite(precision):
        raise ValueError('pooled validation metrics must be finite')
    return ap, precision, -epoch


def state_coverage(datasets):
    """Audit physical predecision features of the archived inputs."""
    records = []
    for seed in EVAL_SEEDS:
        states = datasets[seed][0][:, 0]
        for split, subset in (('train', slice(0, TRAIN_FRAMES)),
                              ('validation', slice(TRAIN_FRAMES, FRAMES)), ('all', slice(None))):
            features = states[subset]
            # get_input_vector uses Mbit for queues and divides energy in J by 10.
            bs = features[:, 30:60].sum(axis=1, dtype=float)
            sat = features[:, 60:90].sum(axis=1, dtype=float)
            energy = features[:, 90:93] * 10.0
            records.append({
                'teacher_seed': TRAIN_SEED_OFFSET + seed, 'split': split, 'frames': len(features),
                'frames_with_nonzero_bs_queue': int(np.count_nonzero(bs > 0)),
                'frames_with_nonzero_sat_queue': int(np.count_nonzero(sat > 0)),
                'frames_with_nonzero_virtual_energy': int(np.any(energy > 0, axis=1).sum()),
                'mean_total_bs_queue_mbit': float(bs.mean()),
                'mean_total_sat_queue_mbit': float(sat.mean()), 'max_virtual_energy_j': float(energy.max()),
            })
    return records


def archived_reference():
    """Read only hash-bound ranking summaries from the single-teacher run."""
    manifest_path, summary_path = (TOPK_ROOT / name for name in ('manifest.json', 'offline_summary.json'))
    manifest = read_json(manifest_path)
    if (manifest['status'] != 'complete' or manifest['identity_sha256'] != checksum(manifest['identity'])
            or manifest['identity']['selected_alpha'] != ALPHA
            or manifest['identity']['k_fixed'] != K_FIXED):
        raise ValueError('expected the complete alpha=0.25, k=5 Top-k source experiment')
    validate_receipt(TOPK_ROOT, summary_path, manifest['identity']['offline_summary'])
    source = read_json(summary_path)
    if (source['selected_alpha'] != ALPHA or source['k_fixed'] != K_FIXED
            or source['metric_protocol']['evaluation_or_rf_frames_read'] != 0):
        raise ValueError('stored single-teacher ranking validation differs from the pooled protocol')
    selection = {('equivariant', ALPHA), ('mlp', 0.50), ('satdelay', None)}
    reference = [row for row in source['validation_macro'] if row['relation'] == 'cross'
                 and (row['model_family'], row['alpha']) in selection]
    if len(reference) != len(selection) or any(row['pairs'] != 6 for row in reference):
        raise ValueError('expected all three archived cross-teacher ranking references')
    return reference, [_absolute_receipt(path) for path in (manifest_path, summary_path)]


@torch.inference_mode()
def ranking_scores(model, states):
    logits = torch.cat([model(batch) for batch in states.split(BATCH_SIZE)])
    if logits.device != DEVICE or not torch.isfinite(logits).all().item():
        raise ValueError('invalid or non-RTX-4090 validation logits')
    return (1 - torch.sigmoid(logits)).cpu().numpy()


def fit_seed(init_seed, train, validation):
    set_seed(init_seed, use_cuda=True)
    rng = np.random.default_rng(init_seed)
    model = _shared_actor()
    if sum(param.numel() for param in model.parameters()) != PARAMETERS:
        raise ValueError('unexpected actor parameter count')
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = FocalLoss(alpha=ALPHA, gamma=0.0)
    states, targets, eligible = train
    valid_states, valid_targets, valid_eligible = validation
    started = perf_counter()
    history, best_key, best_weights = [], None, None

    for epoch in range(EPOCHS + 1):
        if epoch:
            model.train()
            for batch in np.split(rng.permutation(len(states)), len(states) // BATCH_SIZE):
                indices = torch.as_tensor(batch, device=DEVICE)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(states[indices]), targets[indices], mask=eligible[indices])
                loss.backward()
                optimizer.step()
        model.eval()
        scores = ranking_scores(model, valid_states)
        metrics = ranking_metrics(scores, valid_targets, valid_eligible)
        history.append({'epoch': epoch, **metrics})
        key = selection_key(metrics, epoch)
        if epoch and (best_key is None or key > best_key):
            best_key, best_epoch = key, epoch
            best_weights = {name: tensor.detach().cpu().clone()
                            for name, tensor in model.state_dict().items()}

    model.load_state_dict(best_weights, strict=True)
    scores = ranking_scores(model, valid_states)
    matrix = [{'init_seed': init_seed, 'validation_teacher_seed': None,
               **ranking_metrics(scores, valid_targets, valid_eligible)}]
    holdout_frames = FRAMES - TRAIN_FRAMES
    for i, seed in enumerate(EVAL_SEEDS):
        subset = slice(i * holdout_frames, (i + 1) * holdout_frames)
        matrix.append({'init_seed': init_seed, 'validation_teacher_seed': TRAIN_SEED_OFFSET + seed,
                       **ranking_metrics(scores[subset], valid_targets[subset], valid_eligible[subset])})
    return best_weights, matrix, {
        'init_seed': init_seed, 'shuffle_seed': init_seed, 'best_epoch': best_epoch,
        'optimizer_steps': EPOCHS * (len(states) // BATCH_SIZE),
        'history': history, 'training_seconds': perf_counter() - started,
    }


def run_training(gate_log):
    """Bind provenance, fit raw actor state dicts, and atomically publish the results."""
    began = perf_counter()
    hardware, gate = require_gpu(Path(gate_log))
    datasets, provenance, _, teacher_manifest_sha = read_teacher_archive()
    train, valid = pooled_split(datasets)
    reference, input_receipts = archived_reference()
    for source in provenance.values():
        label = _absolute_receipt(Path(source['labels_path']))
        if label['sha256'] != source['labels_sha256']:
            raise ValueError(f'teacher label changed after read: {label["path"]}')
        input_receipts.append(label)
    input_receipts.extend(_absolute_receipt(TEACHER_ROOT / name)
                          for name in ('manifest.json', 'pretrain_summary.json'))
    input_receipts.sort(key=lambda receipt: receipt['path'])

    teacher_counts = ((train[1] == 0) & train[2]).sum(axis=(1, 2))
    mean_leo = float(teacher_counts.mean())
    if round(mean_leo) != K_FIXED or len(train[0]) % BATCH_SIZE:
        raise ValueError('training data differs from the fixed-k or batch-size contract')
    spec = {
        'schema': SCHEMA, 'epochs': EPOCHS, 'batch_size': BATCH_SIZE,
        'num_bs': 3, 'num_users': 10, 'hidden_dim': 64, 'parameters': PARAMETERS,
        'alpha': ALPHA, 'gamma': 0.0, 'optimizer': 'Adam', 'learning_rate': LEARNING_RATE,
        'training_domain': 'legacy_teacher_only',
        'teacher_seeds': [TRAIN_SEED_OFFSET + seed for seed in EVAL_SEEDS],
        'init_seeds': list(EVAL_SEEDS), 'shuffle_seed_policy': 'same as initialization seed',
        'train_frame_bounds_per_teacher': [0, TRAIN_FRAMES],
        'validation_frame_bounds_per_teacher': [TRAIN_FRAMES, FRAMES],
        'train_frames': len(train[0]), 'train_user_rows': int(train[1].size),
        'train_eligible_users': int(train[2].sum()), 'validation_frames': len(valid[0]),
        'checkpoint_selection': ['pooled validation average precision',
                                 'pooled validation Top-5 precision', 'earliest epoch'],
        'teacher_archive_manifest_sha256': teacher_manifest_sha,
        'input_receipts': input_receipts,
        'sources_sha256': {name: digest(name) for name in (
            'analysis/scale_3x10_pooled_topk_training.py', 'analysis/scale_3x10_equivariant_offline.py',
            'analysis/scale_3x10_topk_offline.py', 'analysis/scale_3x10_pretrain_teacher.py',
            'core/models/equivariant_actor.py', 'core/models/dnn_model.py',
        )},
    }
    summary_path = OUTPUT_ROOT / 'offline_summary.json'
    if summary_path.exists():
        previous = read_json(summary_path)
        if previous['training_spec'] != spec:
            raise ValueError('training inputs differ from existing outputs')
        for receipt in (*previous['checkpoints_by_seed'].values(), *previous['artifacts'].values()):
            if _absolute_receipt(OUTPUT_ROOT / receipt['path']) != receipt:
                raise ValueError(f'training artifact failed integrity check: {receipt["path"]}')
        return previous

    gpu_train = tuple(torch.as_tensor(array, device=DEVICE, dtype=torch.float32)
                      for array in (train[0][:, 0, :], *train[1:]))
    validation = (torch.as_tensor(valid[0][:, 0, :], device=DEVICE), *valid[1:])
    checkpoint_dir = OUTPUT_ROOT / 'checkpoints'
    checkpoint_dir.mkdir(exist_ok=True)
    models, checkpoints, matrix = {}, {}, []
    for seed in EVAL_SEEDS:
        weights, rows, details = fit_seed(seed, gpu_train, validation)
        checkpoint = checkpoint_dir / f'pooled_equivariant_seed{seed}.pt'
        _save_weights(checkpoint, weights)
        checkpoints[str(seed)] = _absolute_receipt(checkpoint)
        models[str(seed)] = {**details, 'checkpoint': checkpoints[str(seed)]}
        matrix.extend(rows)
        print(f'pooled train init_seed={seed} best_epoch={details["best_epoch"]} '
              f'val_ap={rows[0]["average_precision"]:.6f}', flush=True)

    macro = []
    for subset in (None, *(TRAIN_SEED_OFFSET + s for s in EVAL_SEEDS)):
        rows = [row for row in matrix if row['validation_teacher_seed'] == subset]
        macro.append({'validation_teacher_seed': subset, 'n_init_seeds': len(rows),
                      **{metric: float(np.mean([row[metric] for row in rows])) for metric in METRICS}})

    matrix_path, macro_path = (OUTPUT_ROOT / name for name in
                               ('pooled_validation_matrix.csv', 'pooled_validation_macro.csv'))
    write_csv(matrix_path, matrix)
    write_csv(macro_path, macro)
    summary = {
        'schema': SCHEMA, 'selected_alpha': ALPHA, 'k_fixed': K_FIXED, 'k_fixed_teacher_mean': mean_leo,
        'training_spec': spec, 'input_receipts': input_receipts, 'training_data': provenance,
        'checkpoints_by_seed': checkpoints, 'validation_matrix': matrix, 'validation_macro': macro,
        'reference_validation_macro': reference, 'models': models, 'teacher_state_coverage': state_coverage(datasets),
        'metric_protocol': {
            'score': '1 - sigmoid(logit)', 'positive': 'teacher b=0',
            'eligible': 'teacher offload_mask', 'evaluation_or_rf_frames_read': 0,
            'auc_scope': 'pool eligible bits within the overall or per-teacher holdout',
            'topk_scope': 'mean over frames within the overall or per-teacher holdout',
            'total_optimizer_steps': sum(model['optimizer_steps'] for model in models.values()),
        },
        'archived_comparison_design': {
            'single_teacher_init_and_shuffle_seeds': [TRAIN_SEED_OFFSET + seed for seed in EVAL_SEEDS],
            'single_teacher_checkpoint_selection': 'threshold LEO F1, count gap, loss, epoch',
            'steps_per_model_single_teacher': EPOCHS * (TRAIN_FRAMES // BATCH_SIZE),
            'steps_per_model_pooled': EPOCHS * (len(train[0]) // BATCH_SIZE),
        },
        'hardware': hardware, 'gpu_gate': gate, 'elapsed_seconds': perf_counter() - began,
        'artifacts': {path.name: _absolute_receipt(path) for path in (matrix_path, macro_path)},
    }
    atomic_json(summary_path, summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gate-log', type=Path, default=os.environ.get('LDA_GPU_GATE_LOG'))
    args = parser.parse_args()
    if args.gate_log is None:
        parser.error('supply --gate-log or LDA_GPU_GATE_LOG from scripts/formal_gpu_gate')
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    with OutputLock(OUTPUT_ROOT):
        summary = run_training(args.gate_log)
    print(f'pooled training complete, {summary["elapsed_seconds"]:.2f}s', flush=True)


if __name__ == '__main__':
    main()
