"""Read the accepted Path B labels and qualify offline actor checkpoints."""
from __future__ import annotations

from io import BytesIO
from time import perf_counter
from types import SimpleNamespace

from analysis import run_v2_physical_step2_benchmark as step2
from analysis.v2_milestone2_report import RANK_METRICS, latency

TEACHER_FRAMES, TRAIN_FRAMES, BATCH_SIZE, EPOCHS = 512, 448, 64, 50
ALPHA, GAMMA, LEARNING_RATE, COUNT_WEIGHT = .25, 0., .001, .02
FORWARD_WARMUP, FORWARD_SAMPLES = 32, 128
NEW_ARCHITECTURES = ('ResMLP', 'LocalEquiv', 'HierAttn')
TRAINING_RECIPE = {
    'train_range_per_teacher': [0, TRAIN_FRAMES],
    'validation_range_per_teacher': [TRAIN_FRAMES, TEACHER_FRAMES],
    'optimizer': 'Adam', 'learning_rate': LEARNING_RATE, 'batch_size': BATCH_SIZE,
    'focal_alpha': ALPHA, 'focal_gamma': GAMMA, 'hier_count_weight': COUNT_WEIGHT,
    'hier_count_target': 'unscaled sum of eligible committed LEO routes per frame',
    'selection': ['pooled average precision', 'pooled Top-5 precision', 'earliest epoch'],
    'forward_warmup': FORWARD_WARMUP, 'forward_samples': FORWARD_SAMPLES,
    'forward_sample': 'same first pooled validation state, batch size one, synchronized CUDA',
}


def datasets_from_archive(root, manifest, evaluation):
    import numpy as np
    from analysis import scale_3x10_pooled_topk_training as training
    from analysis.scale_3x10_pretrain_teacher import validate_labels

    archived = manifest['offline']
    step2.require_product(archived['teachers'], map(str, step2.TEACHER_SEEDS), 'archived teachers')
    datasets, hashes, receipts = {}, {}, {}
    for base, seed in zip(step2.TEACHER_BASE_SEEDS, step2.TEACHER_SEEDS, strict=True):
        entry = archived['teachers'][str(seed)]
        step2.require((entry['teacher_seed'], entry['base_eval_seed']) == (seed, base),
                      f'wrong teacher provenance: {seed}')
        trajectory = step2.read_sealed(step2.check_receipt(root, entry['trajectory']))
        path = step2.check_receipt(root, entry['labels'])
        step2.require(path.name == 'labels.npz' and path.parent.name == f'seed{seed}'
                      and entry['trajectory']['path'] == str(path.with_name('trajectory.json').relative_to(root)),
                      f'archived teacher label and trajectory paths differ: {seed}')
        rows = trajectory['records']
        step2.require(trajectory['schema'] == step2.SCHEMA
                      and trajectory['job'] == ['legacy', seed, step2.TEACHER]
                      and len(rows) == TEACHER_FRAMES, f'incomplete teacher trajectory: {seed}')
        cfg = step2.step1.case_config(step2.BASE_V, TEACHER_FRAMES)
        with np.load(path, allow_pickle=False) as arrays:
            states, targets, mask = validate_labels(base, cfg, arrays, TRAIN_FRAMES)
            hashes[seed] = arrays['exogenous_hashes'].tolist()
        step2.require(all((r['arm'], r['seed'], r['method'], r['frame'], r['exogenous_hash'])
                          == ('legacy', seed, step2.TEACHER, i, hashes[seed][i])
                          for i, r in enumerate(rows))
                      and entry['reference_sha256'] == trajectory['reference_sha256']
                      == step2.checksum(hashes[seed])
                      and np.array_equal(targets, [r['action']['b'] for r in rows])
                      and np.array_equal(mask, np.asarray([r['action']['l'] for r in rows]) == 0)
                      and np.all(states == states[:, :1, :]),
                      f'archived teacher inputs, mask or committed action differs: {seed}')
        datasets[base] = (states, targets, mask)
        for name, bounds in (('train', slice(0, TRAIN_FRAMES)), ('validation', slice(TRAIN_FRAMES, None))):
            counts = step2.split_counts(tuple(array[bounds] for array in datasets[base]))
            step2.require(counts == archived['split_counts_by_base_seed'][str(base)][name],
                          f'archived split counts differ: {seed}, {name}')
        receipts[str(seed)] = {'labels': entry['labels'], 'trajectory': entry['trajectory'],
                               'frame_hash_sha256': entry['reference_sha256']}
    isolation = step2.teacher_isolation(hashes, evaluation, TEACHER_FRAMES,
                                        len(evaluation) // 2 * sum(step2.HORIZONS.values()))
    train, validation = training.pooled_split(datasets)
    counts = {'train': step2.split_counts(train), 'validation': step2.split_counts(validation)}
    step2.require(counts == archived['pooled_counts'], 'archived pooled split counts differ')
    return train, validation, {'teachers': receipts, 'split_counts': counts, 'isolation': isolation}


def make_actor(architecture):
    from core.models.v2_actors import make_actor as factory

    return factory(architecture)


def actor_outputs(model, states):
    from core.models.v2_actors import actor_outputs as outputs

    return outputs(model, states)


def model_signature(model):
    import torch
    from analysis.search_ablation import parameter_summary

    step2.require(all(torch.isfinite(value).all().item() for value in model.state_dict().values()),
                  'nonfinite checkpoint tensor')
    summary = parameter_summary(SimpleNamespace(actors=model))
    step2.require(summary['parameter_count'] > 0 and step2.is_sha(summary['hash']),
                  'checkpoint parameter summary invalid')
    return {'tensor_sha256': summary['hash'], 'parameter_count': summary['parameter_count']}


def bound_model(root, binding):
    import torch

    path = step2.check_receipt(root, binding['file'])
    model = make_actor(binding['architecture']).cpu()
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
    observed = model_signature(model)
    step2.require(all(binding[key] == value for key, value in observed.items()),
                  f'checkpoint tensor signature differs: {path}')
    return model


def to_tensors(dataset, device):
    import torch

    states, targets, mask = dataset
    return (torch.as_tensor(states[:, 0, :], dtype=torch.float32, device=device),
            torch.as_tensor(targets, dtype=torch.float32, device=device),
            torch.as_tensor(mask, dtype=torch.bool, device=device))


def validation_predictions(model, states, architecture):
    import torch

    scores, counts = [], []
    with torch.inference_mode():
        for batch in states.split(BATCH_SIZE):
            logits, count = actor_outputs(model, batch)
            validate_outputs(logits, count, len(batch), architecture)
            scores.append(torch.sigmoid(logits).cpu())
            if count is not None:
                counts.append(count.cpu())
    return torch.cat(scores).numpy(), torch.cat(counts).numpy() if counts else None


def validate_outputs(logits, count, size, architecture):
    step2.require(logits.shape == (size, 3, 10) and logits.isfinite().all().item()
                  and (count is not None) == (architecture == 'HierAttn'),
                  f'nonfinite or unexpected actor output: {architecture}')
    if count is not None:
        step2.require(count.shape == (size,) and count.isfinite().all().item(),
                      'HierAttn must expose one finite count per frame')


def fit_model(architecture, seed, train, validation, *, epochs=EPOCHS, device='cuda:0'):
    import numpy as np
    import torch
    from analysis.scale_3x10_pooled_topk_training import selection_key
    from analysis.scale_3x10_topk_offline import ranking_metrics
    from core.models.dnn_model import FocalLoss
    from utils.reproducibility import set_seed

    step2.require(architecture in NEW_ARCHITECTURES and epochs > 0
                  and len(train[0]) % BATCH_SIZE == 0, 'invalid offline training recipe')
    set_seed(seed, use_cuda=torch.device(device).type == 'cuda')
    rng = np.random.default_rng(seed)
    model = make_actor(architecture).to(device)
    states, targets, masks = to_tensors(train, device)
    val_states, _, _ = to_tensors(validation, device)
    _, val_b, val_mask = validation
    criterion = FocalLoss(alpha=ALPHA, gamma=GAMMA)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    count_loss = torch.nn.SmoothL1Loss()
    best, weights, history = None, None, []
    started = perf_counter()
    for epoch in range(epochs + 1):
        if epoch:
            model.train()
            for batch in np.split(rng.permutation(len(states)), len(states) // BATCH_SIZE):
                index = torch.as_tensor(batch, device=device)
                logits, count = actor_outputs(model, states[index])
                batch_b, batch_mask = targets[index], masks[index]
                loss = criterion(-logits, batch_b, mask=batch_mask)
                if count is not None:
                    true_count = ((batch_b == 0) & batch_mask).sum(dim=(1, 2)).to(count.dtype)
                    loss = loss + COUNT_WEIGHT * count_loss(count, true_count)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        model.eval()
        scores, _ = validation_predictions(model, val_states, architecture)
        metrics = ranking_metrics(scores, val_b, val_mask)
        history.append(dict(metrics, epoch=epoch))
        key = selection_key(metrics, epoch)
        if epoch and (best is None or key > best):
            best, selected = key, epoch
            weights = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
    model.load_state_dict(weights, strict=True)
    scores, counts = validation_predictions(model, val_states, architecture)
    holdout = TEACHER_FRAMES - TRAIN_FRAMES
    subsets = [(None, slice(None)), *((seed, slice(i * holdout, (i + 1) * holdout))
                                     for i, seed in enumerate(step2.TEACHER_SEEDS))]
    ranking = []
    for teacher, subset in subsets:
        metrics = ranking_metrics(scores[subset], val_b[subset], val_mask[subset])
        count_mae = None
        if counts is not None:
            truth = ((val_b[subset] == 0) & val_mask[subset]).sum(axis=(1, 2))
            count_mae = float(np.abs(counts[subset] - truth).mean())
        ranking.append(dict(metrics, init_seed=seed, validation_teacher_seed=teacher, count_mae=count_mae))
    return model.cpu(), ranking, {'history': history, 'init_seed': seed, 'shuffle_seed': seed,
                                  'best_epoch': selected, 'training_seconds': perf_counter() - started,
                                  'optimizer_steps': epochs * (len(states) // BATCH_SIZE)}


def save_checkpoint(root, path, model, architecture, seed):
    import torch
    from analysis.run_solver_objective_audit import atomic_bytes

    with BytesIO() as buffer:
        torch.save(model.state_dict(), buffer)
        atomic_bytes(step2.target(root, path), buffer.getvalue())
    return {'architecture': architecture, 'seed': seed, 'file': step2.file_receipt(root, path),
            **model_signature(model)}


def qualify_archived(root, manifest, seed, path_expected):
    offline = manifest['offline']
    plan = step2.plan_for('run')
    weight = offline['models'][str(seed)]
    archived = step2.read_sealed(step2.check_receipt(root, weight['history']))
    ranking = [r for r in offline['ranking'] if r['init_seed'] == seed]
    step2.require(archived['schema'] == step2.SCHEMA and archived['binding'] == weight['weight']
                  and [{k: r[k] for k in raw} for r, raw in zip(ranking, archived['ranking'], strict=True)]
                  == archived['ranking'] and weight['best_epoch'] == archived['details']['best_epoch'],
                  f'historical DeepSets ranking diverges from its archived history: {seed}')
    step2.require(offline['training_spec'] == step2.training_recipe(plan)[1],
                  'historical DeepSets training recipe differs')
    step2.validate_ranking(seed, ranking, archived['details'], plan)
    file = weight['weight']['file']
    published = manifest['artifacts'][path_expected]
    step2.check_receipt(root, published, root / path_expected)
    step2.require((file['sha256'], file['bytes']) == (published['sha256'], published['bytes'])
                  and weight['weight']['seed'] == seed
                  and weight['weight']['training_lineage_sha256'] == offline['training_lineage_sha256'],
                  f'historical DeepSets weight differs from the archived fit: {seed}')
    binding = {'architecture': 'DeepSets', 'seed': seed, 'file': file,
               'parameter_count': 36_353, 'tensor_sha256': weight['weight']['tensor_sha256']}
    bound_model(root, binding)
    return binding, ranking, weight['history']


def time_forward(model, dataset, architecture):
    import torch

    device = torch.device('cuda:0')
    model = model.to(device).eval()
    state = to_tensors(tuple(array[:1] for array in dataset), device)[0]
    measured = []
    with torch.inference_mode():
        validate_outputs(*actor_outputs(model, state), len(state), architecture)
        for i in range(FORWARD_WARMUP + FORWARD_SAMPLES):
            torch.cuda.synchronize(device)
            started = perf_counter()
            actor_outputs(model, state)
            torch.cuda.synchronize(device)
            elapsed = (perf_counter() - started) * 1000.
            if i >= FORWARD_WARMUP:
                measured.append(elapsed)
    model.cpu()
    return {'raw_ms': measured, **latency(measured)}


def offline_rows(evidence, source):
    return [dict(row, source=source, architecture=evidence['binding']['architecture'],
                 parameter_count=evidence['binding']['parameter_count'],
                 checkpoint_tensor_sha256=evidence['binding']['tensor_sha256'],
                 best_epoch=evidence['best_epoch'],
                 **{f'forward_{key}': value for key, value in evidence['forward'].items() if key != 'raw_ms'})
            for row in evidence['ranking']]


def validate_snapshot(evidence, architecture, seed, epochs):
    step2.require(evidence['binding']['architecture'] == architecture
                  and evidence['binding']['seed'] == seed, 'offline checkpoint identity differs')
    ranking = evidence['ranking']
    step2.require(len(ranking) == 4 and all(
        row['init_seed'] == seed and all(0 <= row[k] <= 1 for k in RANK_METRICS)
        for row in ranking), f'invalid offline rankings: {architecture}, {seed}')
    step2.require(len(evidence['forward']['raw_ms']) == FORWARD_SAMPLES
                  and evidence['forward'] == {'raw_ms': evidence['forward']['raw_ms'],
                                               **latency(evidence['forward']['raw_ms'])},
                  'offline synchronized forward summary differs from samples')
    if architecture != 'DeepSets':
        full = step2.plan_for('run')
        if epochs != full.epochs:
            from dataclasses import replace
            full = replace(full, epochs=epochs)
        step2.validate_ranking(seed, ranking, evidence['details'], full)
        step2.require(evidence['best_epoch'] == evidence['details']['best_epoch'],
                      'offline selected epoch differs from its history')
