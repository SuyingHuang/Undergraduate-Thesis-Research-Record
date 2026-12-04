"""Compare shared-actor supervision using only frozen legacy teachers."""
from __future__ import annotations

import argparse
from collections.abc import Callable
import io
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from analysis.run_scale_3x10_pretrained_dnn import (
    OUTPUT_ROOT as OLD_ROOT, file_receipt, load_pretraining, paper_legacy_config,
    paths_for_teacher, validate_receipt,
)
from analysis.run_scale_3x10_true_dpp import checksum, read_json, require_gpu
from analysis.run_solver_objective_audit import OutputLock, atomic_bytes, atomic_json, digest, write_csv
from analysis.scale_3x10_pretrain_teacher import (
    BATCH_SIZE, EPOCHS, EVAL_SEEDS, FRAMES, LEARNING_RATE, TRAIN_FRAMES,
    TRAIN_SEED_OFFSET, classification_metrics, validate_labels,
)
from core.models.dnn_model import FocalLoss, OffloadingActor
from core.models.equivariant_actor import EquivariantOffloadingActor
from utils.reproducibility import set_seed


OUTPUT_ROOT = OLD_ROOT.with_name('scale_3x10_equivariant_dnn')
BALANCED_ALPHAS = (0.15, 0.20, 0.25, 0.30)
PLAIN_ALPHA = 0.50
HIDDEN_DIM = 64
DEVICE = torch.device('cuda:0')
MODEL_MLP = 'mlp_alpha_0p50'
MODEL_PLAIN = 'equiv_alpha_0p50'
MODEL_BALANCED = 'equiv_balanced'
METRICS = (
    'bit_accuracy', 'leo_precision', 'leo_recall', 'leo_f1',
    'b_base_mean_leo_users', 'teacher_mean_leo_users', 'action_exact_rate',
)
SCHEMA = 'lda-3x10-equivariant-offline-v1'


def read_teacher_archive():
    """Reverify previous manifests and read only the independent teacher labels."""
    manifest_path = OLD_ROOT / 'manifest.json'
    manifest = read_json(manifest_path)
    if (manifest['status'] != 'complete' or manifest['identity']['smoke']
            or manifest['identity_sha256'] != checksum(manifest['identity'])
            or manifest['stages']['pretrain']['status'] != 'complete'):
        raise ValueError('a complete formal pretraining archive is required')
    original_actor = 'core/models/dnn_model.py'
    if manifest['identity']['sources_sha256'][original_actor] != digest(original_actor):
        raise ValueError('archived MLP source differs from the current implementation')
    checkpoints, previous_summary = load_pretraining(OLD_ROOT, manifest)
    archives = {entry['eval_seed']: entry for entry in previous_summary['checkpoints']}
    datasets, provenance, seen_hashes = {}, {}, set()
    cfg = paper_legacy_config(FRAMES)
    for seed in EVAL_SEEDS:
        paths = paths_for_teacher(OLD_ROOT, seed)
        with np.load(paths['labels'], allow_pickle=False) as archive:
            labels = {key: archive[key] for key in archive.files}
        states, targets, offload = validate_labels(seed, cfg, labels, TRAIN_FRAMES)
        if not np.all(states == states[:, :1, :]):
            raise ValueError(f'archived station inputs differ within a frame for seed {seed}')
        hashes = set(labels['exogenous_hashes'].tolist())
        if seen_hashes & hashes:
            raise ValueError(f'duplicate exogenous hashes between teacher seeds at {seed}')
        seen_hashes.update(hashes)
        datasets[seed] = (states, targets, offload)
        label_hash = archives[seed]['capture']['labels']['sha256']
        checkpoint, checkpoint_hash = checkpoints[seed]
        provenance[str(seed)] = {
            'teacher_seed': TRAIN_SEED_OFFSET + seed,
            'labels_path': str(paths['labels'].resolve()),
            'labels_sha256': label_hash,
            'mlp_checkpoint_path': str(checkpoint.resolve()),
            'mlp_checkpoint_sha256': checkpoint_hash,
        }
    if len(seen_hashes) != len(EVAL_SEEDS) * FRAMES:
        raise ValueError('teacher source contains duplicate frames')
    return datasets, provenance, archives, digest(manifest_path)


def _shared_actor():
    return EquivariantOffloadingActor(num_bs=3, num_users=10, hidden_dim=HIDDEN_DIM).to(DEVICE)


def _gpu_dataset(archive):
    return tuple(torch.as_tensor(array, device=DEVICE, dtype=torch.float32) for array in archive)


@torch.inference_mode()
def _classify(predict: Callable, criterion, dataset, start, stop):
    states, targets, mask = dataset
    logits = torch.cat([
        predict(states[frame:min(frame + BATCH_SIZE, stop)])
        for frame in range(start, stop, BATCH_SIZE)
    ])
    targets, mask = targets[start:stop], mask[start:stop]
    if not torch.isfinite(logits).all().item() or logits.shape != targets.shape:
        raise ValueError('model produced invalid logits')
    loss = criterion(logits, targets, mask=mask).item()
    predicted = (logits.sigmoid() >= 0.5).cpu().numpy()
    actions = targets.cpu().numpy()
    eligible = mask.bool().cpu().numpy()
    metrics = classification_metrics(predicted, actions, eligible)
    return dict(metrics, loss=loss, frames=stop - start, action_exact_rate=float(
        ((predicted == actions) | ~eligible).all(axis=(1, 2)).mean()))


def _fit_equivariant(dataset, teacher_seed, alpha, epochs):
    set_seed(teacher_seed, use_cuda=True)
    rng = np.random.default_rng(teacher_seed)
    model = _shared_actor()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = FocalLoss(alpha=alpha, gamma=0.0)
    states, targets, mask = dataset
    began = perf_counter()
    history = []
    best_key, best_weights = None, None
    for epoch in range(epochs + 1):
        if epoch:
            order = rng.permutation(TRAIN_FRAMES)
            model.train()
            for offset in range(0, TRAIN_FRAMES, BATCH_SIZE):
                batch = torch.as_tensor(order[offset:offset + BATCH_SIZE], device=DEVICE)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(states[batch, 0]), targets[batch], mask=mask[batch])
                loss.backward()
                optimizer.step()
        model.eval()

        def predict(state):
            return model(state[:, 0, :])

        train = _classify(predict, criterion, dataset, 0, TRAIN_FRAMES)
        validation = _classify(predict, criterion, dataset, TRAIN_FRAMES, FRAMES)
        history.append({'epoch': epoch, 'train': train, 'validation': validation})
        leo_gap = abs(validation['b_base_mean_leo_users'] - validation['teacher_mean_leo_users'])
        key = ((validation['loss'], epoch) if alpha == PLAIN_ALPHA else
               (-validation['leo_f1'], leo_gap, validation['loss'], epoch))
        if epoch and (best_key is None or key < best_key):
            best_key, best_epoch = key, epoch
            best_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    return best_weights, {
        'teacher_seed': teacher_seed, 'initialization_seed': teacher_seed,
        'shuffle_seed': teacher_seed, 'alpha': alpha, 'gamma': 0.0,
        'epochs': epochs, 'optimizer_steps': epochs * (TRAIN_FRAMES // BATCH_SIZE),
        'best_epoch': best_epoch, 'best': history[best_epoch], 'history': history,
        'training_seconds': perf_counter() - began,
    }


def _choose_alpha(trained):
    scan = []
    for alpha in BALANCED_ALPHAS:
        rows = [trained[seed, alpha]['best']['validation'] for seed in EVAL_SEEDS]
        scan.append({
            'alpha': alpha,
            'mean_leo_f1': float(np.mean([row['leo_f1'] for row in rows])),
            'mean_leo_prediction_gap': float(np.mean([
                abs(row['b_base_mean_leo_users'] - row['teacher_mean_leo_users']) for row in rows])),
            'best_epochs': [trained[seed, alpha]['best_epoch'] for seed in EVAL_SEEDS],
            'per_teacher': {str(TRAIN_SEED_OFFSET + seed): row
                            for seed, row in zip(EVAL_SEEDS, rows, strict=True)},
        })
    best = min(scan, key=lambda row: (-row['mean_leo_f1'], row['mean_leo_prediction_gap'], row['alpha']))
    return best['alpha'], scan


def _compare_checkpoints(datasets, weights, provenance, archives, selected_alpha):
    matrix, counts = [], {}
    for seed in EVAL_SEEDS:
        source = provenance[str(seed)]
        old_path = Path(source['mlp_checkpoint_path'])
        if digest(old_path) != source['mlp_checkpoint_sha256']:
            raise ValueError(f'old MLP checkpoint changed while running for seed {seed}')
        old_states = torch.load(old_path, map_location='cpu', weights_only=True)
        old = nn.ModuleList([OffloadingActor(10, num_bs=3, hidden_dim=640) for _ in range(3)]).to(DEVICE)
        for model, state in zip(old, old_states, strict=True):
            model.load_state_dict(state)
        old.eval()
        shared = _shared_actor().eval()
        for model_name, alpha in (
            (MODEL_MLP, PLAIN_ALPHA), (MODEL_PLAIN, PLAIN_ALPHA), (MODEL_BALANCED, selected_alpha),
        ):
            if model_name == MODEL_MLP:
                actor = old

                def predict(state):
                    return torch.stack([head(state[:, bs]) for bs, head in enumerate(old)], dim=1)
            else:
                actor = shared
                shared.load_state_dict(weights[seed, alpha])

                def predict(state):
                    return shared(state[:, 0, :])

            parameter_count = sum(p.numel() for p in actor.parameters() if p.requires_grad)
            if counts.setdefault(model_name, parameter_count) != parameter_count:
                raise ValueError('parameter count changed across seeds')
            criterion = FocalLoss(alpha=alpha, gamma=0.0)
            for target_seed, dataset in datasets.items():
                row = _classify(predict, criterion, dataset, TRAIN_FRAMES, FRAMES)
                if seed == target_seed and model_name == MODEL_MLP:
                    archived = archives[seed]['training']['supervised_training']['validation']
                    if any(row[key] != archived[key] for key in METRICS if key in archived):
                        raise ValueError(f'could not reproduce the archived MLP metrics for {seed}')
                matrix.append(dict(
                    row, model=model_name, alpha=alpha, parameter_count=parameter_count,
                    train_teacher_seed=TRAIN_SEED_OFFSET + seed,
                    validation_teacher_seed=TRAIN_SEED_OFFSET + target_seed,
                    relation='same' if seed == target_seed else 'cross',
                ))
    return matrix, counts


def _macro_summary(matrix):
    summary = []
    for model in (MODEL_MLP, MODEL_PLAIN, MODEL_BALANCED):
        for relation in ('same', 'cross'):
            rows = [row for row in matrix if row['model'] == model and row['relation'] == relation]
            summary.append({
                'model': model, 'relation': relation, 'alpha': rows[0]['alpha'], 'pairs': len(rows),
                **{name: float(np.mean([row[name] for row in rows])) for name in METRICS},
            })
    return summary


def _save_weights(path, state):
    with io.BytesIO() as stream:
        torch.save(state, stream)
        atomic_bytes(path, stream.getvalue())


def run_offline(output: Path, gate_log: Path, *, epochs=EPOCHS) -> dict:
    """Train the ablations and select one alpha before any online-evaluation inputs."""
    output = Path(output)
    if output.resolve() == OLD_ROOT.resolve() or OLD_ROOT.resolve() in output.resolve().parents:
        raise ValueError('offline outputs must live outside the archived result tree')
    if epochs < 1:
        raise ValueError('at least one training epoch is required')
    hardware, gate = require_gpu(Path(gate_log))
    datasets, provenance, archives, source_manifest_sha = read_teacher_archive()
    spec = {
        'schema': SCHEMA, 'epochs': epochs, 'batch_size': BATCH_SIZE, 'hidden_dim': HIDDEN_DIM,
        'alphas': [PLAIN_ALPHA, *BALANCED_ALPHAS], 'gamma': 0.0, 'optimizer': 'Adam',
        'learning_rate': LEARNING_RATE, 'train_frames': [0, TRAIN_FRAMES],
        'validation_frames': [TRAIN_FRAMES, FRAMES], 'training_domain': 'legacy_teacher_only',
        'teacher_archive_manifest_sha256': source_manifest_sha,
        'training_data': provenance,
        'sources_sha256': {name: digest(name) for name in (
            'analysis/scale_3x10_equivariant_offline.py', 'core/models/equivariant_actor.py',
            'core/models/dnn_model.py',
        )},
    }
    summary_path = output / 'offline_summary.json'
    if summary_path.exists():
        summary = read_json(summary_path)
        if summary['training_spec'] != spec:
            raise ValueError('offline training inputs differ from the existing result')
        for receipt in (*summary['checkpoint_by_seed'].values(), *summary['artifacts'].values()):
            validate_receipt(output, output / receipt['path'], receipt)
        return summary

    began = perf_counter()
    gpu_datasets = {seed: _gpu_dataset(data) for seed, data in datasets.items()}
    weights, trained = {}, {}
    for seed, dataset in gpu_datasets.items():
        for alpha in (PLAIN_ALPHA, *BALANCED_ALPHAS):
            state, diagnostics = _fit_equivariant(dataset, TRAIN_SEED_OFFSET + seed, alpha, epochs)
            weights[seed, alpha], trained[seed, alpha] = state, diagnostics
            print(f'equiv train seed={TRAIN_SEED_OFFSET+seed} alpha={alpha:.2f} '
                  f'best_epoch={diagnostics["best_epoch"]} '
                  f'val_f1={diagnostics["best"]["validation"]["leo_f1"]:.6f}', flush=True)

    selected_alpha, scan = _choose_alpha(trained)
    print(f'equiv selected alpha={selected_alpha:.2f} using matched teacher validation only', flush=True)
    matrix, counts = _compare_checkpoints(gpu_datasets, weights, provenance, archives, selected_alpha)
    if counts[MODEL_MLP] != 3_458_910 or not 20_000 <= counts[MODEL_BALANCED] <= 80_000:
        raise ValueError(f'parameter counts outside experiment bounds: {counts}')
    torch.cuda.synchronize(DEVICE)

    checkpoints = output / 'checkpoints'
    candidates = checkpoints / 'offline_candidates'
    candidates.mkdir(parents=True, exist_ok=True)
    for (seed, alpha), state in weights.items():
        candidate_path = candidates / f'equivariant_seed{seed}_alpha{alpha:.2f}.pt'
        _save_weights(candidate_path, state)
        trained[seed, alpha]['checkpoint'] = file_receipt(output, candidate_path)
    selected = {}
    for seed in EVAL_SEEDS:
        path = checkpoints / f'equivariant_seed{seed}.pt'
        candidate = trained[seed, selected_alpha]['checkpoint']
        atomic_bytes(path, (output / candidate['path']).read_bytes())
        selected[str(seed)] = file_receipt(output, path)
    history_path = output / 'offline_histories.json'
    matrix_path = output / 'offline_validation.csv'
    atomic_json(history_path, list(trained.values()))
    write_csv(matrix_path, matrix)
    summary = {
        'training_spec': spec, 'training_data': provenance, 'gpu': hardware, 'gpu_gate': gate,
        'parameter_counts': counts, 'selected_alpha': selected_alpha, 'alpha_scan': scan,
        'checkpoint_by_seed': selected, 'validation_matrix': matrix,
        'validation_macro': _macro_summary(matrix),
        'elapsed_seconds': perf_counter() - began,
        'candidate_selection': {
            'plain_checkpoint': 'minimum matched validation loss, then earliest epoch',
            'balanced_checkpoint': 'maximum matched LEO F1, then smallest action count gap, '
                                   'then validation loss, then earliest epoch',
            'unified_alpha': 'maximum mean matched LEO F1, then minimum mean absolute LEO count gap, '
                             'then smallest alpha',
            'cross_teacher_validation': 'diagnostic only, after checkpoint and alpha selection',
        },
        'artifacts': {path.name: file_receipt(output, path) for path in (history_path, matrix_path)},
    }
    atomic_json(summary_path, summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT_ROOT)
    parser.add_argument('--gate-log', type=Path, default=os.environ.get('LDA_GPU_GATE_LOG'))
    parser.add_argument('--epochs', type=int, default=EPOCHS)
    args = parser.parse_args()
    if args.gate_log is None:
        parser.error('supply --gate-log or LDA_GPU_GATE_LOG from the formal host GPU gate')
    args.output.mkdir(parents=True, exist_ok=True)
    with OutputLock(args.output):
        summary = run_offline(args.output, args.gate_log, epochs=args.epochs)
    print(f'offline complete, selected alpha={summary["selected_alpha"]:.2f}', flush=True)


if __name__ == '__main__':
    main()
