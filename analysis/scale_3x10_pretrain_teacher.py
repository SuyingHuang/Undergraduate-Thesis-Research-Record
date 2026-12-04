"""Collect fixed-width legacy teacher labels and fit the existing actor offline."""
from __future__ import annotations

from types import SimpleNamespace
import time

import numpy as np
import torch

from analysis.run_scale_3x10_true_dpp import legacy_workloads, summarize_window
from analysis.scale_3x10_trajectory import (
    AuditedLDAAgent, assert_pinned_cuda, exogenous_reference,
)
from analysis.search_ablation import parameter_summary
from core.models.dnn_model import FocalLoss, OffloadingActor
from utils.reproducibility import set_seed


EVAL_SEEDS = (42, 123, 456)
TRAIN_SEED_OFFSET = 7000
TEACHER_METHOD = 'LDA_trueDPP_teacher'
DELTA = 0.5
FRAMES = 512
TRAIN_FRAMES = 448
EPOCHS = 50
BATCH_SIZE = 64
LEARNING_RATE = 1e-3


class TeacherCapture(AuditedLDAAgent):
    """Keep the native action and write its supervision tuple to a private list."""

    def __init__(self, cfg, progress=None):
        super().__init__(cfg)
        self.samples = []
        self.progress = progress

    def store_experience(self, state_tensor, best_action_b, offload_mask=None):
        if self.delta_t != DELTA or offload_mask is None:
            raise RuntimeError('teacher label requires fixed delta and the native offload mask')
        self.samples.append((
            state_tensor.detach().cpu().numpy().copy(),
            np.asarray(best_action_b, dtype=np.uint8).copy(),
            np.asarray(offload_mask, dtype=bool).copy(),
        ))
        if self.progress is not None and len(self.samples) % 64 == 0:
            self.progress(len(self.samples))

    def train(self, current_frame):
        raise RuntimeError(f'teacher must collect without training at frame {current_frame}')


def _training_seed(eval_seed):
    if eval_seed not in EVAL_SEEDS:
        raise ValueError(f'unknown evaluation seed {eval_seed}')
    return TRAIN_SEED_OFFSET + eval_seed


def _require_legacy(cfg):
    if ((cfg.I, cfg.J, cfg.L_mean, cfg.L_std, cfg.hidden_dim)
            != (3, 10, 12e6, 3e6, 640) or cfg.channel_backend != 'legacy'):
        raise ValueError('teacher and offline training require the legacy 3-BS 10-UE configuration')


def collect_teacher(eval_seed, cfg, workloads, *, legacy_tape, progress=None):
    """Capture the state and the exact action executed on the independent seed."""
    from analysis.scale_3x10_pretrained_trajectory import run_trajectory

    _require_legacy(cfg)
    train_seed = _training_seed(eval_seed)
    if len(workloads) < 2:
        raise ValueError('teacher needs both training and validation frames')
    if not np.array_equal(workloads, legacy_workloads(cfg, len(workloads), train_seed)):
        raise ValueError(f'teacher workloads must come from independent seed {train_seed}')
    expected_hashes = [
        row['exogenous_hash'] for row in exogenous_reference(cfg, workloads, train_seed)
    ]
    capture = []

    def make_teacher(config):
        teacher = TeacherCapture(config, progress)
        capture.append(teacher)
        return teacher

    rows = run_trajectory(
        'legacy', train_seed, TEACHER_METHOD, cfg, workloads,
        legacy_tape=legacy_tape, agent_factory=make_teacher, expected_hashes=expected_hashes,
    )
    teacher, = capture
    if len(teacher.samples) != len(rows) or any(
            row['online_updates'] or row['delta_t_before'] != DELTA
            or row['delta_t_after'] != DELTA for row in rows):
        raise RuntimeError('teacher lost a label, trained, or changed its window')
    states, actions, masks = (np.stack(values) for values in zip(*teacher.samples))
    for row, action, mask in zip(rows, actions, masks):
        if not (np.array_equal(action, row['action']['b'])
                and np.array_equal(mask, np.asarray(row['action']['l']) == 0)):
            raise RuntimeError('stored supervision differs from the action executed')
    labels = {
        'states': states, 'best_action_b': actions, 'offload_mask': masks,
        'source_frames': np.arange(len(rows), dtype=np.int64),
        'train_seed': np.asarray(train_seed), 'eval_seed': np.asarray(eval_seed),
        'channel_backend': np.asarray('legacy'),
        'exogenous_hashes': np.asarray([row['exogenous_hash'] for row in rows]),
    }
    return rows, labels


def summarize_teacher(rows):
    """Use the closed-loop evaluation's units for the teacher trajectory."""
    stats = summarize_window(rows)
    return dict(
        stats,
        frames=len(rows),
        mean_leo_users_by_bs=np.mean([row['leo_users_by_bs'] for row in rows], axis=0).tolist(),
        fallback_mtd_rate=stats['fallback_mtd'] / len(rows),
        fallback_cob_rate=stats['fallback_cob'] / len(rows),
    )


def _ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else 0.0


def classification_metrics(predicted_b, teacher_b, offload_mask):
    """Measure b=0 as the LEO class, omitting each fixed local-execution bit."""
    prediction = np.asarray(predicted_b)
    teacher = np.asarray(teacher_b)
    mask = np.asarray(offload_mask, dtype=bool)
    if (prediction.shape != teacher.shape or prediction.shape != mask.shape
            or mask.ndim != 3 or not len(mask)):
        raise ValueError('prediction, teacher, and offload mask must share [frame, BS, user] shape')
    if not (np.isin(prediction, (0, 1)).all() and np.isin(teacher, (0, 1)).all()):
        raise ValueError('classification requires binary actions')
    predicted_leo = (prediction == 0) & mask
    teacher_leo = (teacher == 0) & mask
    tp = int((predicted_leo & teacher_leo).sum())
    predicted_count = int(predicted_leo.sum())
    teacher_count = int(teacher_leo.sum())
    eligible = int(mask.sum())
    return {
        'eligible_bits': eligible,
        'predicted_leo_bits': predicted_count,
        'teacher_leo_bits': teacher_count,
        'leo_true_positive_bits': tp,
        'bit_accuracy': _ratio(((prediction == teacher) & mask).sum(), eligible),
        'leo_precision': _ratio(tp, predicted_count),
        'leo_recall': _ratio(tp, teacher_count),
        'leo_f1': _ratio(2 * tp, predicted_count + teacher_count),
        'predicted_leo_bit_rate': _ratio(predicted_count, eligible),
        'teacher_leo_bit_rate': _ratio(teacher_count, eligible),
        'b_base_mean_leo_users': predicted_count / len(mask),
        'b_base_mean_leo_by_bs': (predicted_leo.sum(axis=(0, 2)) / len(mask)).tolist(),
        'teacher_mean_leo_users': teacher_count / len(mask),
        'teacher_mean_leo_by_bs': (teacher_leo.sum(axis=(0, 2)) / len(mask)).tolist(),
    }


def validate_labels(eval_seed, cfg, labels, train_frames):
    """Check chronology, source domain and exact training tensor shapes."""
    _require_legacy(cfg)
    train_seed = _training_seed(eval_seed)
    states = np.asarray(labels['states'])
    targets = np.asarray(labels['best_action_b'])
    eligible = np.asarray(labels['offload_mask'])
    frames = len(states)
    frame_range = np.arange(frames, dtype=np.int64)
    hashes = np.asarray(labels['exogenous_hashes'])
    if (not 0 < train_frames < frames or
            (frames == FRAMES and train_frames != TRAIN_FRAMES) or
            (train_frames == TRAIN_FRAMES and frames != FRAMES)):
        raise ValueError('training and validation must be nonempty, with a 448/64 split at 512 frames')
    if (labels['train_seed'].item() != train_seed or labels['eval_seed'].item() != eval_seed
            or labels['channel_backend'].item() != 'legacy'
            or not np.array_equal(labels['source_frames'], frame_range)
            or hashes.shape != (frames,) or len(set(hashes.tolist())) != frames
            or any(len(value) != 64 for value in hashes)):
        raise ValueError('labels must be chronological unique frames from the matched legacy training seed')
    if (states.shape != (frames, cfg.I, 6 * cfg.I * cfg.J + 2 * cfg.I)
            or states.dtype != np.float32 or not np.isfinite(states).all()
            or targets.shape != (frames, cfg.I, cfg.J) or not np.isin(targets, (0, 1)).all()
            or eligible.shape != targets.shape or eligible.dtype != np.bool_):
        raise ValueError('invalid states, targets or offload mask')
    if (not eligible[:train_frames].any(axis=(0, 2)).all()
            or not eligible[train_frames:].any(axis=(0, 2)).all()):
        raise ValueError('each BS needs eligible training and validation supervision')
    return states, targets, eligible


@torch.inference_mode()
def _evaluate(actors, criterion, states, targets, mask, start, stop):
    predictions = []
    summed_loss = 0.0
    for station, actor in enumerate(actors):
        actor.eval()
        logits = torch.cat([
            actor(states[frame:min(frame + BATCH_SIZE, stop), station])
            for frame in range(start, stop, BATCH_SIZE)
        ])
        station_mask = mask[start:stop, station]
        summed_loss += (
            criterion(logits, targets[start:stop, station], mask=station_mask)
            * station_mask.sum()
        ).item()
        predictions.append((torch.sigmoid(logits) >= 0.5).cpu().numpy())
    metrics = classification_metrics(
        np.stack(predictions, axis=1),
        targets[start:stop].cpu().numpy(),
        mask[start:stop].cpu().numpy(),
    )
    return dict(metrics, loss=summed_loss / metrics['eligible_bits'])


def train_student(eval_seed, cfg, labels, *, train_frames=TRAIN_FRAMES, epochs=EPOCHS):
    """Return CUDA-trained weights at the lowest masked chronological validation loss."""
    if epochs < 1:
        raise ValueError('offline training needs at least one epoch')
    state_array, target_array, mask_array = validate_labels(eval_seed, cfg, labels, train_frames)
    assert_pinned_cuda(cfg)
    torch.use_deterministic_algorithms(True)
    set_seed(eval_seed, use_cuda=True)
    train_seed = _training_seed(eval_seed)
    rng = np.random.default_rng(train_seed)
    device = torch.device('cuda:0')
    actors = torch.nn.ModuleList([
        OffloadingActor(cfg.J, num_bs=cfg.I, hidden_dim=cfg.hidden_dim)
        for _ in range(cfg.I)
    ]).to(device)
    initial = parameter_summary(SimpleNamespace(actors=actors))
    criterion = FocalLoss(alpha=0.5, gamma=0.0)
    optimizers = [torch.optim.Adam(actor.parameters(), lr=LEARNING_RATE) for actor in actors]
    states, targets, mask = [
        torch.as_tensor(array, dtype=torch.float32, device=device)
        for array in (state_array, target_array, mask_array)
    ]
    frames = len(states)
    started = time.perf_counter()
    history = [{
        'epoch': 0,
        'train': _evaluate(actors, criterion, states, targets, mask, 0, train_frames),
        'validation': _evaluate(actors, criterion, states, targets, mask, train_frames, frames),
    }]
    best_checkpoint = None
    best_val_loss = float('inf')
    updates = [0] * cfg.I
    for epoch in range(1, epochs + 1):
        order = rng.permutation(train_frames)
        for actor in actors:
            actor.train()
        for offset in range(0, train_frames, BATCH_SIZE):
            batch = order[offset:offset + BATCH_SIZE]
            indices = torch.as_tensor(batch, device=device)
            for station, (actor, optimizer) in enumerate(zip(actors, optimizers)):
                if not mask_array[batch, station].any():
                    continue
                optimizer.zero_grad()
                logits = actor(states[indices, station])
                loss = criterion(logits, targets[indices, station], mask=mask[indices, station])
                loss.backward()
                optimizer.step()
                updates[station] += 1
        record = {
            'epoch': epoch,
            'train': _evaluate(actors, criterion, states, targets, mask, 0, train_frames),
            'validation': _evaluate(actors, criterion, states, targets, mask, train_frames, frames),
        }
        history.append(record)
        val_loss = record['validation']['loss']
        if not np.isfinite(val_loss) or not np.isfinite(record['train']['loss']):
            raise RuntimeError(f'nonfinite offline loss at epoch {epoch}')
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_record = record
            best_parameters = parameter_summary(SimpleNamespace(actors=actors))
            best_checkpoint = [
                {name: tensor.detach().cpu().clone() for name, tensor in actor.state_dict().items()}
                for actor in actors
            ]
    torch.cuda.synchronize(device)
    return best_checkpoint, {
        'eval_seed': int(eval_seed), 'train_seed': train_seed,
        'student_initialization_seed': int(eval_seed), 'training_shuffle_seed': train_seed,
        'channel_backend': 'legacy', 'device': str(device),
        'train_frame_range_start_stop': [0, train_frames],
        'validation_frame_range_start_stop': [train_frames, frames],
        'epochs': int(epochs), 'batch_size': BATCH_SIZE,
        'optimizer': 'Adam', 'lr': LEARNING_RATE,
        'criterion': {'name': 'FocalLoss', 'alpha': 0.5, 'gamma': 0.0, 'masked': True},
        'class_metric_scope': 'eligible bits only; LEO is b=0; zero-denominator ratios are 0',
        'optimizer_steps_per_bs': updates, 'best_epoch': best_record['epoch'],
        'train': best_record['train'], 'validation': best_record['validation'],
        'epoch_history': history, 'training_seconds': time.perf_counter() - started,
        'initial_parameters': initial, 'checkpoint_parameters': best_parameters,
    }
