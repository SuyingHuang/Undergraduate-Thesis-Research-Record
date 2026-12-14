"""Cross-site offline comparison built on the accepted Milestone 2 archive.

The accepted Milestone 2 ``LocalEquiv`` and ``HierAttn`` checkpoints are
read-only inputs.  They are loaded, their file SHA-256 and tensor signature are
verified, and their pure state dictionaries are republished under ``out``.
Only the two new count-head actors are trained, and they use
``v2_milestone2_offline.datasets_from_archive`` and the original 50-epoch,
448/64 recipe for the five model-initialization seeds.  The accepted archive
pools the three independent teacher trajectories; that teacher product is not
changed here.

The module deliberately does not write anything into the archive roots.  All
outputs are written below the caller supplied ``out`` path.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import math
import os
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean
from time import perf_counter
from typing import Any, Mapping, Optional, Tuple

import numpy as np
import torch

from analysis import v2_milestone2_offline as offline
from core.models import v2_actors
from core.models.equivariant_actor import unpack_offloading_state


DEVICE = 'cuda:0'
SEEDS = (42, 123, 456, 789, 1000)
EPOCHS = 50
BATCH_SIZE = 64
TRAIN_FRAMES = 448
TEACHER_FRAMES = 512
HOLDOUT_FRAMES = TEACHER_FRAMES - TRAIN_FRAMES
NUM_SITES = 3
USERS_PER_SITE = 10
FORWARD_WARMUP = 32
P95 = 95.0
NUM_TEACHERS = 3

ARMS = ('LocalEquiv', 'HierAttn', 'LocalEquiv_K', 'CrossPool_K')
ARCHIVED_ARMS = ('LocalEquiv', 'HierAttn')
NEW_ARMS = ('LocalEquiv_K', 'CrossPool_K')
COUNT_HEAD_ARMS = frozenset(('HierAttn', 'LocalEquiv_K', 'CrossPool_K'))
SUMMARY_FIELDS = ('name', 'seed', 'params', 'ap', 'top5', 'mae', 'mean_ms', 'p95_ms')

WEIGHT_SCHEMA = 'cross-site-offline-weights-v1'
SUMMARY_SCHEMA = 'cross-site-offline-summary-v1'
M2_OUTPUT_RELATIVE = Path('results/v2_physical_scaling_20261205/milestone2_algo_upgrade_5seed')
STEP2_OUTPUT_RELATIVE = Path('results/v2_physical_scaling_20261205/step2_unified_and_pareto_5seed')
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _sha256(payload):
    return hashlib.sha256(payload).hexdigest()


def _read_json(path):
    import json

    return json.loads(Path(path).read_text(encoding='utf-8'))


def _write_json(path, value):
    from analysis.run_solver_objective_audit import atomic_json

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(path, value)


def _write_bytes(path, payload):
    from analysis.run_solver_objective_audit import atomic_bytes

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_bytes(path, payload)


def _file_receipt(root, path):
    root, path = Path(root), Path(path)
    _require(path.is_file() and path.resolve() == path and path.is_relative_to(root),
             f'noncanonical or missing file receipt: {path}')
    payload = path.read_bytes()
    return {'path': path.relative_to(root).as_posix(), 'bytes': len(payload),
            'sha256': _sha256(payload)}


def _resolve_out(out):
    """Resolve the caller supplied output path without writing anything."""
    raw = Path(out).expanduser()
    if not raw.is_absolute():
        raw = Path.cwd() / raw
    _require(raw.resolve() == raw or not raw.exists(), f'symlink in output path: {raw}')
    return raw.resolve()


def _prepare_out(out):
    """Resolve the caller supplied output path and create its directory."""
    out = _resolve_out(out)
    out.mkdir(parents=True, exist_ok=True)
    _require(out.is_dir() and out.resolve() == out, f'output is not a canonical directory: {out}')
    return out


def _infer_project_root(path, project_root):
    if project_root is not None:
        root = Path(project_root).expanduser().resolve()
        _require(root.is_dir() and root.resolve() == root, f'invalid project root: {root}')
        return root
    configured = os.environ.get('LDA_PROJECT_ROOT')
    if configured:
        root = Path(configured).expanduser().resolve()
        _require(root.is_dir() and root.resolve() == root, f'invalid LDA_PROJECT_ROOT: {root}')
        return root
    for parent in (Path(path).expanduser().resolve(), *Path(path).expanduser().resolve().parents):
        if parent.name == 'results':
            return parent.parent
    return PROJECT_ROOT.resolve()


def _load_manifest(root, label):
    from analysis import run_v2_physical_step2_benchmark as step2

    root = Path(root)
    path = root / 'manifest.json'
    _require(path.is_file(), f'missing {label} manifest: {path}')
    manifest = step2.read_json(path)
    _require(manifest.get('status') == 'complete' and isinstance(manifest.get('identity'), dict)
             and isinstance(manifest.get('identity_receipt'), dict),
             f'{label} manifest is not a complete sealed archive: {path}')
    _require(step2.checksum(manifest['identity']) == manifest.get('identity_sha256'),
             f'{label} identity checksum differs: {path}')
    identity_path = step2.check_receipt(root, manifest['identity_receipt'])
    _require(step2.read_sealed(identity_path) == manifest['identity'],
             f'{label} sealed identity differs: {path}')
    return manifest, step2.file_receipt(root, path)


def _load_evaluation(step2_root, step2_manifest):
    from analysis import run_v2_physical_step2_benchmark as step2

    receipt = step2_manifest['identity']['evaluation_references']
    path = step2.check_receipt(step2_root, receipt)
    document = step2.read_sealed(path)
    _require(isinstance(document.get('references'), list)
             and isinstance(document.get('frozen_rf'), dict),
             'Step 2 evaluation reference document is malformed')
    evaluation = {}
    for row in document['references']:
        key = (str(row['arm']), int(row['seed']))
        _require(key not in evaluation, f'duplicate evaluation reference: {key}')
        hashes = tuple(row['frame_hashes'])
        _require(len(hashes) == step2.HORIZONS[key[0]] and all(map(step2.is_sha, hashes)),
                 f'invalid evaluation frame hashes: {key}')
        _require(row.get('reference_sha256') == step2.checksum(list(hashes)),
                 f'evaluation reference checksum differs: {key}')
        evaluation[key] = hashes
    expected = {(arm, seed) for arm in step2.HORIZONS for seed in SEEDS}
    _require(set(evaluation) == expected, 'Step 2 evaluation reference product differs')
    return evaluation, document


@dataclass(frozen=True)
class ArchiveContext:
    project_root: Path
    m2_root: Path
    m2_manifest: Mapping[str, Any]
    step2_root: Path
    step2_manifest: Mapping[str, Any]
    evaluation: Mapping[Tuple[str, int], Tuple[str, ...]]
    m2_manifest_sha256: Optional[str] = None
    step2_manifest_sha256: Optional[str] = None


def _load_context(*, project_root=None, archive_root=None, step2_root=None, out=None):
    from analysis import run_v2_physical_step2_benchmark as step2

    infer_from = archive_root if archive_root is not None else out
    _require(infer_from is not None, 'a project root, archive root or output path is required')
    project = _infer_project_root(infer_from, project_root)
    m2_root = (Path(archive_root).expanduser().resolve() if archive_root is not None
               else project / M2_OUTPUT_RELATIVE)
    step2_path = (Path(step2_root).expanduser().resolve() if step2_root is not None
                  else project / STEP2_OUTPUT_RELATIVE)
    _require(m2_root.is_dir() and m2_root.resolve() == m2_root,
             f'invalid Milestone 2 archive root: {m2_root}')
    _require(step2_path.is_dir() and step2_path.resolve() == step2_path,
             f'invalid Step 2 archive root: {step2_path}')
    m2_manifest, m2_receipt = _load_manifest(m2_root, 'Milestone 2')
    _require(m2_manifest.get('stage') == 'run', 'Milestone 2 archive is not the formal run')
    _require(isinstance(m2_manifest.get('offline'), dict)
             and isinstance(m2_manifest['offline'].get('models'), dict)
             and isinstance(m2_manifest['offline'].get('lineage'), dict),
             'Milestone 2 archive lacks offline lineage or checkpoints')
    archives = m2_manifest['identity'].get('archive_manifests')
    _require(isinstance(archives, dict) and isinstance(archives.get('step2'), dict),
             'Milestone 2 identity lacks the Step 2 archive receipt')
    step2_manifest, step2_receipt = _load_manifest(step2_path, 'Step 2')
    _require(step2_receipt == archives['step2'],
             'Step 2 manifest receipt differs from the Milestone 2 binding')
    evaluation, document = _load_evaluation(step2_path, step2_manifest)
    _require(m2_manifest.get('rf_frozen_protocol') == document['frozen_rf'],
             'frozen RF protocol differs from the accepted Step 2 evaluation')
    _require(step2_manifest.get('schema') == step2.SCHEMA,
             'Step 2 archive schema differs from the accepted benchmark')
    return ArchiveContext(
        project_root=project, m2_root=m2_root, m2_manifest=m2_manifest,
        step2_root=step2_path, step2_manifest=step2_manifest, evaluation=evaluation,
        m2_manifest_sha256=m2_receipt['sha256'],
        step2_manifest_sha256=step2_receipt['sha256'],
    )


def validate_outputs(logits, count, size, architecture):
    """Accept the count head for every count-head architecture, not only HierAttn."""
    from analysis import run_v2_physical_step2_benchmark as step2

    has_count = architecture in COUNT_HEAD_ARMS
    step2.require(logits.shape == (size, NUM_SITES, USERS_PER_SITE)
                  and logits.isfinite().all().item()
                  and (count is not None) == has_count,
                  f'nonfinite or unexpected actor output: {architecture}')
    if count is not None:
        step2.require(count.shape == (size,) and count.isfinite().all().item(),
                      f'{architecture} must expose one finite count per frame')


def make_actor(name):
    """Construct an actor from the registered cross-site architectures."""
    _require(name in ARMS, f'unknown cross-site arm: {name!r}')
    return v2_actors.make_actor(name)


def actor_outputs(model, states):
    return v2_actors.actor_outputs(model, states)


def datasets_from_archive(*args, **kwargs):
    """Call the accepted Milestone 2 dataset reader without reimplementing it."""
    return offline.datasets_from_archive(*args, **kwargs)


def fit_model(*args, **kwargs):
    """Call the accepted Milestone 2 training recipe without reimplementing it."""
    return offline.fit_model(*args, **kwargs)


@contextmanager
def _new_architecture_support():
    """Temporarily lift Milestone 2's hard-coded architecture restrictions."""
    previous = (offline.NEW_ARCHITECTURES, offline.make_actor, offline.validate_outputs)
    offline.NEW_ARCHITECTURES = tuple(dict.fromkeys((*previous[0], *NEW_ARMS)))
    offline.make_actor = make_actor
    offline.validate_outputs = validate_outputs
    try:
        yield
    finally:
        offline.NEW_ARCHITECTURES, offline.make_actor, offline.validate_outputs = previous


def _validate_datasets(train, validation):
    expected = {'train': NUM_TEACHERS * TRAIN_FRAMES,
                'validation': NUM_TEACHERS * HOLDOUT_FRAMES}
    for label, dataset, frames in (('train', train, expected['train']),
                                   ('validation', validation, expected['validation'])):
        states, targets, mask = dataset
        _require(len(states) == len(targets) == len(mask) == frames,
                 f'{label} dataset length differs from the accepted split')
        _require(states.ndim == 3 and states.shape[1] in (1, NUM_SITES)
                 and states.shape[2] > 0,
                 f'{label} states must have shape [frames, 1 or {NUM_SITES}, features]')
        _require(targets.shape == mask.shape == (frames, NUM_SITES, USERS_PER_SITE),
                 f'{label} targets or mask shape differs')
        _require(np.isfinite(states).all() and np.isin(targets, (0, 1)).all(),
                 f'{label} dataset contains nonfinite states or nonbinary labels')
    _require(len(train[0]) % BATCH_SIZE == 0,
             'training frames are not a multiple of the batch size')


def _validate_fit(details, seed, train):
    _require(details.get('init_seed') == details.get('shuffle_seed') == seed,
             f'fit lineage differs for seed {seed}')
    _require(isinstance(details.get('best_epoch'), int)
             and 1 <= details['best_epoch'] <= EPOCHS, f'invalid selected epoch for seed {seed}')
    _require(details.get('optimizer_steps') == EPOCHS * (len(train[0]) // BATCH_SIZE),
             f'optimizer steps differ from the original recipe for seed {seed}')
    history = details.get('history')
    _require(isinstance(history, list) and len(history) == EPOCHS + 1
             and [row.get('epoch') for row in history] == list(range(EPOCHS + 1)),
             f'epoch history differs from the original recipe for seed {seed}')


def _load_archived_model(context, name, seed, lineage):
    """Load one accepted M2 checkpoint after file and tensor SHA-256 verification."""
    from analysis import run_v2_physical_step2_benchmark as step2

    _require(name in ARCHIVED_ARMS, f'not an archived arm: {name}')
    models = context.m2_manifest['offline']['models']
    key = f'{name}/seed{seed}'
    _require(key in models, f'accepted M2 archive lacks {key}')
    evidence_path = step2.check_receipt(context.m2_root, models[key])
    evidence = step2.read_sealed(evidence_path)
    binding = evidence.get('binding')
    _require(isinstance(binding, dict)
             and (binding.get('architecture'), binding.get('seed')) == (name, seed),
             f'accepted M2 checkpoint identity differs: {key}')
    _require(isinstance(binding.get('file'), dict)
             and step2.is_sha(binding.get('tensor_sha256')),
             f'accepted M2 checkpoint receipt is malformed: {key}')
    _require(evidence.get('identity_sha256') == context.m2_manifest.get('identity_sha256'),
             f'accepted M2 checkpoint identity receipt differs: {key}')
    _require(evidence.get('lineage_sha256') == step2.checksum(lineage),
             f'accepted M2 checkpoint training lineage differs: {key}')
    model = offline.bound_model(context.m2_root, binding)
    _require(binding.get('parameter_count') == sum(p.numel() for p in model.parameters()),
             f'accepted M2 parameter count differs: {key}')
    _require(offline.model_signature(model)['tensor_sha256'] == binding['tensor_sha256'],
             f'accepted M2 tensor SHA-256 differs: {key}')
    return model, {
        'source': 'm2_archive_read_only',
        'evidence': models[key],
        'source_checkpoint': binding['file'],
        'source_tensor_sha256': binding['tensor_sha256'],
    }


def _model_state(model):
    state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    _require(all(torch.isfinite(value).all().item() for value in state.values()),
             'refusing to save a nonfinite checkpoint')
    return state


def save_weight(out, name, seed, model, *, source, provenance=None):
    """Save a pure state dictionary and return its verified weight receipt."""
    from io import BytesIO

    out = Path(out).expanduser().resolve()
    _require(name in ARMS and seed in SEEDS, f'invalid weight identity: {name}/{seed}')
    model = model.cpu()
    state = _model_state(model)
    signature = offline.model_signature(model)
    _require(signature['parameter_count'] == sum(p.numel() for p in model.parameters()),
             f'parameter summary differs for {name}/{seed}')
    with BytesIO() as buffer:
        torch.save(state, buffer)
        payload = buffer.getvalue()
    path = out / 'weights' / f'{name}_{seed}.pt'
    _write_bytes(path, payload)
    receipt = _file_receipt(out, path)
    entry = {
        'name': name, 'seed': seed, 'architecture': name,
        'file': receipt['path'], 'sha256': receipt['sha256'], 'bytes': receipt['bytes'],
        'parameter_count': signature['parameter_count'],
        'tensor_sha256': signature['tensor_sha256'], 'source': source,
    }
    if provenance is not None:
        entry['provenance'] = provenance
    return entry


def _entry_key(entry):
    return f'{entry["name"]}/seed{entry["seed"]}'


def write_weight_manifest(out, entries):
    """Write the JSON SHA-256 manifest and a plain SHA256SUMS companion."""
    out = Path(out).expanduser().resolve()
    _require(entries, 'cannot publish an empty weight manifest')
    keys = [_entry_key(entry) for entry in entries]
    _require(len(keys) == len(set(keys)), 'duplicate weight identity in manifest')
    ordered = sorted(entries, key=lambda entry: (ARMS.index(entry['name']), entry['seed']))
    manifest = {'schema': WEIGHT_SCHEMA, 'count': len(ordered),
                'weights': {_entry_key(entry): entry for entry in ordered},
                'files': ordered,
                'sha256': {_entry_key(entry): entry['sha256'] for entry in ordered}}
    _write_json(out / 'weights' / 'manifest.json', manifest)
    lines = ''.join(f'{entry["sha256"]}  {Path(entry["file"]).name}\n' for entry in ordered)
    _write_bytes(out / 'weights' / 'SHA256SUMS', lines.encode('ascii'))
    return manifest


def _manifest_entry(manifest, name, seed):
    weights = manifest.get('weights')
    _require(isinstance(weights, dict), 'weight manifest lacks a weights object')
    for entry in weights.values():
        if entry.get('name') == name and entry.get('seed') == seed:
            return entry
    raise ValueError(f'weight manifest lacks {name}/seed{seed}')


def _check_device(device):
    device = torch.device(device)
    if device.type == 'cuda':
        _require(torch.cuda.is_available(), 'CUDA device is unavailable')
        _require(device.index in (None, 0), 'cross-site offline requires cuda:0')
    return device


def load(out, name, seed, *, device=DEVICE):
    """Verify and load one published pure state dictionary as an eval model."""
    out = Path(out).expanduser().resolve()
    _require(name in ARMS and seed in SEEDS, f'unknown weight identity: {name}/{seed}')
    manifest_path = out / 'weights' / 'manifest.json'
    _require(manifest_path.is_file(), f'missing weight manifest: {manifest_path}')
    manifest = _read_json(manifest_path)
    _require(manifest.get('schema') == WEIGHT_SCHEMA, 'weight manifest schema differs')
    entry = _manifest_entry(manifest, name, seed)
    _require(entry.get('name') == entry.get('architecture') == name
             and entry.get('seed') == seed, f'weight manifest identity differs: {name}/{seed}')
    path = out / entry['file']
    _require(path.resolve() == path and path.is_relative_to(out),
             f'weight path is outside the output tree: {path}')
    receipt = _file_receipt(out, path)
    _require(receipt['sha256'] == entry.get('sha256') and receipt['bytes'] == entry.get('bytes'),
             f'weight file receipt changed: {path}')
    state = torch.load(path, map_location='cpu', weights_only=True)
    _require(isinstance(state, dict), f'checkpoint is not a pure state dictionary: {path}')
    _require(all(torch.isfinite(value).all().item() for value in state.values()),
             f'checkpoint contains a nonfinite tensor: {path}')
    model = make_actor(name)
    model.load_state_dict(state, strict=True)
    signature = offline.model_signature(model)
    _require(signature['parameter_count'] == entry.get('parameter_count')
             and signature['tensor_sha256'] == entry.get('tensor_sha256'),
             f'checkpoint tensor signature differs: {path}')
    target = _check_device(device)
    return model.to(target).eval()


def _sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def time_validation(model, dataset, architecture, *, device, warmup=FORWARD_WARMUP):
    """Time batch-one forwards with synchronization on the validation samples."""
    states = torch.as_tensor(dataset[0][:, 0, :], dtype=torch.float32)
    _require(len(states) > 0, 'cannot time an empty validation split')
    device = torch.device(device)
    model = model.to(device).eval()
    moved = states.to(device)
    count = min(int(warmup), len(moved))
    with torch.inference_mode():
        first = actor_outputs(model, moved[:1])
        validate_outputs(*first, 1, architecture)
        for index in range(count):
            _sync(device)
            actor_outputs(model, moved[index:index + 1])
            _sync(device)
        raw = []
        for index in range(len(moved)):
            state = moved[index:index + 1]
            _sync(device)
            started = perf_counter()
            actor_outputs(model, state)
            _sync(device)
            raw.append((perf_counter() - started) * 1000.0)
    _require(all(math.isfinite(value) and value >= 0 for value in raw),
             'invalid batch-one validation timing')
    return {'raw_ms': raw, 'mean_ms': float(fmean(raw)),
            'p95_ms': float(np.percentile(raw, P95))}


def count_targets(dataset):
    targets = np.asarray(dataset[1])
    mask = np.asarray(dataset[2], dtype=bool)
    return ((targets == 0) & mask).sum(axis=(1, 2)).astype(np.int64)


def _route_inputs(dataset):
    """Recover legacy workload and route masks from the packed validation state."""
    from config import SystemConfig
    from analysis.search_ablation import local_decisions

    states = torch.as_tensor(dataset[0][:, 0, :], dtype=torch.float64)
    users, _ = unpack_offloading_state(states, NUM_SITES, USERS_PER_SITE)
    users = users.numpy()
    cfg = SystemConfig()
    workload = np.maximum(users[..., 0] * 1e6, 0.0)
    bs_rate = np.maximum(users[..., 3] * 2e7, 0.0)
    sat_rate = np.maximum(users[..., 4] * 1e7, 0.0)
    sat_time = np.clip(users[..., 5], 0.0, None)
    sat_transfer = np.divide(workload, sat_rate, out=np.zeros_like(workload),
                             where=sat_rate > 0)
    propagation = np.maximum(0.0, cfg.tau - sat_transfer - sat_time * cfg.tau)
    bs_time = np.divide(workload, bs_rate, out=np.full_like(workload, np.inf),
                        where=bs_rate > 0)
    # The archive stores normalized float32 features; allow their roundoff at a route edge.
    tolerance = 1e-6 * cfg.tau
    bs_ok = (bs_rate > 0) & (bs_time <= cfg.tau + tolerance)
    sat_ok = (sat_rate > 0) & (sat_transfer + propagation <= cfg.tau + tolerance)
    local = local_decisions(cfg, workload)
    return {'cfg': cfg, 'workload': workload, 'local': local,
            'bs_ok': bs_ok, 'sat_ok': sat_ok}


def expected_leo_counts(dataset, logits):
    """Return M3 eligible expected LEO counts for a count-head-free actor."""
    from analysis.scale_3x10_topk_decoder import TopKDecoder
    from analysis.v2_milestone3_policy import expected_leo_count

    logits = np.asarray(logits, dtype=float)
    expected_shape = (len(dataset[0]), NUM_SITES, USERS_PER_SITE)
    _require(logits.shape == expected_shape and np.isfinite(logits).all(),
             'LEO logits and validation states differ')
    routes = _route_inputs(dataset)
    values = []
    for frame in range(len(logits)):
        decoder = TopKDecoder(logits[frame], routes['local'][frame], routes['workload'][frame],
                              bs_ok=routes['bs_ok'][frame], sat_ok=routes['sat_ok'][frame])
        values.append(expected_leo_count(logits[frame], decoder))
    return np.asarray(values, dtype=float)


def _predict(model, dataset, architecture, device):
    states = torch.as_tensor(dataset[0][:, 0, :], dtype=torch.float32)
    logits_chunks, scores, counts = [], [], []
    with torch.inference_mode():
        for batch in states.split(BATCH_SIZE):
            logits, count = actor_outputs(model, batch.to(device))
            validate_outputs(logits, count, len(batch), architecture)
            logits_chunks.append(logits.cpu())
            scores.append(torch.sigmoid(logits).cpu())
            if count is not None:
                counts.append(count.cpu())
    return (torch.cat(logits_chunks).numpy(), torch.cat(scores).numpy(),
            torch.cat(counts).numpy() if counts else None)


def evaluate_model(model, name, dataset, *, device):
    """Compute pooled AP, Top-5 precision, count MAE and synchronized timing."""
    from analysis.scale_3x10_topk_offline import ranking_metrics

    device = torch.device(device)
    model = model.to(device).eval()
    logits, scores, counts = _predict(model, dataset, name, device)
    targets = np.asarray(dataset[1])
    mask = np.asarray(dataset[2], dtype=bool)
    metrics = ranking_metrics(scores, targets, mask)
    _require(metrics['average_precision'] is not None
             and math.isfinite(metrics['average_precision'])
             and math.isfinite(metrics['top5_precision']),
             f'pooled ranking metrics are undefined for {name}')
    truth = count_targets(dataset)
    if name in COUNT_HEAD_ARMS:
        _require(counts is not None and counts.shape == truth.shape,
                 f'count head output differs from the validation frames: {name}')
        predicted = counts
    else:
        _require(counts is None, f'{name} unexpectedly exposed a count head')
        predicted = expected_leo_counts(dataset, logits)
    mae = float(np.abs(predicted - truth).mean())
    timing = time_validation(model, dataset, name, device=device)
    model.cpu()
    return {'ap': float(metrics['average_precision']),
            'top5': float(metrics['top5_precision']), 'mae': mae,
            'mean_ms': timing['mean_ms'], 'p95_ms': timing['p95_ms']}


def _summary_row(entry, metrics):
    return {'name': entry['name'], 'seed': entry['seed'],
            'params': int(entry['parameter_count']),
            'ap': float(metrics['ap']), 'top5': float(metrics['top5']),
            'mae': float(metrics['mae']),
            'mean_ms': float(metrics['mean_ms']), 'p95_ms': float(metrics['p95_ms'])}


def write_summary_csv(path, rows):
    """Write the exact per-seed four-arm summary schema requested by the ticket."""
    path = Path(path).expanduser().resolve()
    _require(rows, 'refusing to write an empty offline summary')
    for row in rows:
        _require(set(row) == set(SUMMARY_FIELDS),
                 f'summary row schema differs: {sorted(row)}')
        _require(row['name'] in ARMS and row['seed'] in SEEDS, 'summary row identity differs')
        _require(isinstance(row['params'], (int, np.integer)) and row['params'] > 0,
                 f'invalid summary params: {row["params"]}')
        for key in ('ap', 'top5', 'mae', 'mean_ms', 'p95_ms'):
            _require(math.isfinite(float(row[key])), f'nonfinite summary {key}')
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'{path.name}.tmp.{os.getpid()}')
    with temporary.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=SUMMARY_FIELDS, extrasaction='raise')
        writer.writeheader()
        writer.writerows({key: row[key] for key in SUMMARY_FIELDS} for row in rows)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    return _file_receipt(path.parent, path)


def _pooled_rows(rows):
    pooled = {}
    for name in ARMS:
        selected = [row for row in rows if row['name'] == name]
        _require(selected, f'missing summary rows for {name}')
        pooled[name] = {key: float(fmean(row[key] for row in selected))
                        for key in ('ap', 'top5', 'mae', 'mean_ms', 'p95_ms')}
    return pooled


def _summary_document(context, rows, entries):
    return {
        'schema': SUMMARY_SCHEMA,
        'seeds': list(SEEDS), 'arms': list(ARMS),
        'training_recipe': {'epochs': EPOCHS, 'batch_size': BATCH_SIZE,
                             'train_frames_per_teacher': TRAIN_FRAMES,
                             'teacher_frames': TEACHER_FRAMES,
                             'seeds': list(SEEDS)},
        'metric_protocol': {
            'ap': 'pooled eligible-bit average precision over all validation teachers',
            'top5': 'macro mean of per-frame Top-5 precision over all validation teachers',
            'mae': 'mean absolute per-frame eligible LEO count error',
            'local_equiv_count': 'Milestone 3 eligible expected LEO count',
            'timing': 'batch size one, synchronized CUDA, every validation sample',
        },
        'rows': rows, 'pooled': _pooled_rows(rows),
        'weights': {_entry_key(entry): {'sha256': entry['sha256'],
                                        'tensor_sha256': entry['tensor_sha256'],
                                        'parameter_count': entry['parameter_count'],
                                        'source': entry['source']}
                    for entry in entries},
        'archive': {
            'm2_root': str(context.m2_root),
            'm2_manifest_sha256': context.m2_manifest_sha256,
            'step2_root': str(context.step2_root),
            'step2_manifest_sha256': context.step2_manifest_sha256,
        },
    }


def _run(out, context, *, device=DEVICE):
    from analysis import run_v2_physical_step2_benchmark as step2

    _require((offline.EPOCHS, offline.BATCH_SIZE, offline.TRAIN_FRAMES, offline.TEACHER_FRAMES)
             == (EPOCHS, BATCH_SIZE, TRAIN_FRAMES, TEACHER_FRAMES),
             'Milestone 2 training recipe drifted from the accepted constants')
    _require(len(SEEDS) == 5, 'the five-seed cross-site product differs')
    _require(len(step2.TEACHER_SEEDS) == NUM_TEACHERS,
             'the accepted teacher product differs from three teachers')
    target = _check_device(device)
    if target.type == 'cuda':
        step2.configure_threads()
    out = Path(out)
    _require(not out.is_relative_to(context.m2_root) and not out.is_relative_to(context.step2_root),
             'output must not be written inside a read-only archive')
    train, validation, lineage = datasets_from_archive(
        context.step2_root, context.step2_manifest, context.evaluation)
    _validate_datasets(train, validation)
    _require(lineage == context.m2_manifest['offline']['lineage'],
             'dataset lineage differs from the accepted Milestone 2 archive')
    entries = []
    for name in ARCHIVED_ARMS:
        for seed in SEEDS:
            model, provenance = _load_archived_model(context, name, seed, lineage)
            entries.append(save_weight(out, name, seed, model,
                                       source='m2_archive_read_only', provenance=provenance))
            print(f'copied verified M2 {name} seed{seed}', flush=True)
    with _new_architecture_support():
        for name in NEW_ARMS:
            for seed in SEEDS:
                model, ranking, details = fit_model(
                    name, seed, train, validation, epochs=EPOCHS, device=device)
                _validate_fit(details, seed, train)
                entries.append(save_weight(
                    out, name, seed, model, source='trained_original_recipe',
                    provenance={'best_epoch': details['best_epoch'],
                                'optimizer_steps': details['optimizer_steps'],
                                'training_seconds': details['training_seconds'],
                                'validation_teacher_seed': [row['validation_teacher_seed']
                                                            for row in ranking]}))
                print(f'trained {name} seed{seed}, epoch {details["best_epoch"]}', flush=True)
    write_weight_manifest(out, entries)
    rows = []
    for entry in entries:
        model = load(out, entry['name'], entry['seed'], device=device)
        metrics = evaluate_model(model, entry['name'], validation, device=device)
        rows.append(_summary_row(entry, metrics))
        print(f'evaluated {entry["name"]} seed{entry["seed"]}', flush=True)
    _require(len(rows) == len(ARMS) * len(SEEDS),
             'offline summary does not contain the four-arm five-seed product')
    csv_receipt = write_summary_csv(out / 'offline_summary.csv', rows)
    summary = _summary_document(context, rows, entries)
    summary['artifacts'] = {'offline_summary.csv': csv_receipt}
    _write_json(out / 'offline_summary.json', summary)
    return summary


def run(out, *, project_root=None, archive_root=None, step2_root=None, device=DEVICE):
    """Train the new arms and publish the four-arm offline comparison under ``out``."""
    out = _resolve_out(out)
    context = _load_context(project_root=project_root, archive_root=archive_root,
                            step2_root=step2_root, out=out)
    _require(not out.is_relative_to(context.m2_root)
             and not out.is_relative_to(context.step2_root),
             'output must not be written inside a read-only archive')
    out = _prepare_out(out)
    return _run(out, context, device=device)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True,
                        help='caller supplied output directory')
    parser.add_argument('--project-root', type=Path, default=None)
    parser.add_argument('--archive-root', type=Path, default=None)
    parser.add_argument('--step2-root', type=Path, default=None)
    parser.add_argument('--device', default=DEVICE)
    args = parser.parse_args(argv)
    summary = run(args.out, project_root=args.project_root, archive_root=args.archive_root,
                  step2_root=args.step2_root, device=args.device)
    print(f'complete: {Path(args.out).resolve() / "offline_summary.csv"} '
          f'({len(summary["rows"])} rows)', flush=True)
    return summary


if __name__ == '__main__':
    main()
