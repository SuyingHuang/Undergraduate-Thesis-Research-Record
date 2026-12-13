"""Fit Phase 3B quota heads against the sealed S1 teacher dataset."""
from __future__ import annotations

import csv
import fcntl
import hashlib
from io import BytesIO, StringIO
import json
import math
import os
from pathlib import Path
import re
import tempfile
from time import perf_counter
from uuid import uuid4

from analysis import run_v2_milestone3_realistic as m3
from analysis.run_v2_milestone3_realistic import require


TRAIN = dict(epochs=30, batch_size=128, learning_rate=0.001, weight_decay=0.0001,
             gradient_clip=1.0, optimizer='AdamW', init_seed_offset=50000,
             shuffle_seed_offset=60000)
FRAMES = 512
SCENARIO_COUNT = 8
REPLICATES = range(10)
SPLIT_REPLICATES = {'train': range(7), 'validation': range(7, 10)}
SPLIT_FRAMES = {name: SCENARIO_COUNT * len(replicates) * FRAMES
                for name, replicates in SPLIT_REPLICATES.items()}
TOTAL_FRAMES = sum(SPLIT_FRAMES.values())
SOURCES = {'analysis/phase3b_inputs.py', 'analysis/phase3b_model.py',
           'analysis/phase3b_train.py'}
METRICS = ('k0_mae', 'kq_mae', 'vector_hit_rate', *(
    f'station_{station}_argmax_{metric}' for station in range(3) for metric in ('mae', 'hit_rate')
))
HISTORY_FIELDS = ('seed', 'epoch', 'train_ce', 'validation_ce', *(
    f'{split}_{metric}' for split in SPLIT_REPLICATES for metric in METRICS
))


def _protocol(out):
    path = m3.contained(out, out / 'protocol.json')
    sidecar = m3.contained(out, out / 'protocol.sha256')
    match = re.fullmatch(r'([0-9a-f]{64}) [ *]([^\n]+)\n?',
                         sidecar.read_text(encoding='utf-8'))
    payload = path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    require(match is not None and Path(match[2]).name == path.name and digest == match[1],
            'frozen Phase 3B protocol SHA-256 differs')
    protocol = json.loads(payload)
    require(isinstance(protocol, dict) and isinstance(protocol.get('train'), dict)
            and m3.checksum({key: protocol['train'].get(key) for key in TRAIN})
            == m3.checksum(TRAIN), 'frozen Phase 3B training settings differ')
    teacher = protocol.get('teacher')
    require(isinstance(teacher, dict) and all(
        m3.checksum(teacher.get(f'{name}_replicates')) == m3.checksum(list(replicates))
        and type(teacher.get(f'{name}_frames')) is int
        and teacher[f'{name}_frames'] == SPLIT_FRAMES[name]
        for name, replicates in SPLIT_REPLICATES.items()),
        'frozen Phase 3B teacher split differs')
    return protocol, digest


def _verify_sources(root, sources):
    require(isinstance(sources, dict) and SOURCES <= sources.keys(),
            'frozen runtime snapshot is missing Phase 3B training sources')
    for name, digest in sources.items():
        path = root / name
        require(path.is_relative_to(root) and path.relative_to(root).as_posix() == name
                and m3.is_sha(digest) and m3.receipt(root, path)['sha256'] == digest,
                f'frozen runtime source differs: {name}')


def _teacher_receipts(out, protocol_sha):
    path = out / 'teacher_dataset_manifest.json'
    manifest_receipt = m3.receipt(out, path)
    manifest = m3.read_sealed(path)
    require(manifest.get('protocol_sha256', protocol_sha) == protocol_sha,
            'teacher manifest references a different frozen protocol')
    require(manifest.get('rows', TOTAL_FRAMES) == TOTAL_FRAMES
            and manifest.get('trajectories', SCENARIO_COUNT * len(REPLICATES))
            == SCENARIO_COUNT * len(REPLICATES), 'teacher manifest sample count differs')
    if 'split' in manifest:
        require(all(manifest['split'].get(f'{name}_replicate_ids') == list(replicates)
                    for name, replicates in SPLIT_REPLICATES.items()),
                'teacher manifest split differs from frozen protocol')
    if 'train_validation_split' in manifest:
        m3.check_receipt(out, manifest['train_validation_split'], out / 'train_validation_split.csv')
    dataset = manifest['dataset']
    m3.check_receipt(out, dataset, out / 'teacher.npz')
    return dict(teacher_manifest=manifest_receipt, dataset=dataset)


def _dataset(inputs, receipt):
    import numpy as np

    total = TOTAL_FRAMES
    shapes = dict(states=(total, 186), optional=(total, 3, 10), forced=(total, 3, 10),
                  local=(total, 3, 10), actions=(total, 3, 10), n=(total, 3), y=(total, 3))
    shapes.update({key: (total,) for key in
                   ('frame', 'replicate_id', 'scenario', 'state_hash', 'exogenous_hash')})
    with np.load(inputs.OUT / receipt['path'], allow_pickle=False) as archive:
        require(shapes.keys() <= set(archive.files), 'incomplete Phase 3B teacher arrays')
        data = {key: archive[key] for key in shapes}
    require(all(data[key].shape == shape for key, shape in shapes.items())
            and data['states'].dtype == np.float32 and np.isfinite(data['states']).all()
            and all(data[key].dtype == np.bool_ for key in ('optional', 'forced', 'local'))
            and all(data[key].dtype == np.int64 for key in ('n', 'y'))
            and all(data[key].dtype.kind in 'iu' for key in ('frame', 'replicate_id'))
            and all(data[key].dtype.kind in 'US' for key in ('scenario', 'state_hash',
                                                          'exogenous_hash')),
            'invalid Phase 3B teacher shapes or types')
    optional, forced, local, actions = (data[key] for key in ('optional', 'forced', 'local', 'actions'))
    require(not (optional & (forced | local)).any() and not (forced & local).any()
            and np.isin(actions, (0, 1)).all() and not actions[forced | local].any()
            and np.array_equal(data['n'], optional.sum(axis=2))
            and np.array_equal(data['y'], (optional & (actions == 0)).sum(axis=2))
            and all(m3.is_sha(value) for key in ('state_hash', 'exogenous_hash')
                    for value in data[key].astype(str)), 'invalid Phase 3B teacher labels or hashes')
    scenario = data['scenario'].astype(str)
    episodes = {}
    frames = np.arange(FRAMES)
    require(len(inputs.SCENARIOS) == len(set(inputs.SCENARIOS)) == SCENARIO_COUNT,
            'wrong Phase 3B scenario count')
    for s in inputs.SCENARIOS:
        for r in REPLICATES:
            indices = np.flatnonzero((scenario == s) & (data['replicate_id'] == r))
            order = indices[np.argsort(data['frame'][indices])]
            require(np.array_equal(data['frame'][order], frames),
                    f'incomplete Phase 3B teacher episode: {s}/{r}')
            episodes[s, r] = order
    require(len(episodes) * FRAMES == total, 'wrong teacher episode product')
    return dict(states=data['states'], n=data['n'], y=data['y'],
                mandatory=forced.sum(axis=(1, 2))), episodes


def _split(inputs, episodes, seed):
    """Select the same complete scenario-by-replicate partition for each backbone."""
    import numpy as np

    rows = {}
    for name, replicates in SPLIT_REPLICATES.items():
        selected = [np.asarray(episodes[s, r]) for s in inputs.SCENARIOS for r in replicates]
        require(all(episode.shape == (FRAMES,) and episode.dtype.kind in 'iu' for episode in selected),
                f'invalid {name} teacher episode indices for seed {seed}')
        rows[name] = np.concatenate(selected)
        require(rows[name].shape == (SPLIT_FRAMES[name],),
                f'incomplete {name} teacher split for seed {seed}')
    combined = np.concatenate((rows['train'], rows['validation']))
    require(np.unique(combined).size == TOTAL_FRAMES,
            f'overlapping teacher rows for seed {seed}')
    return rows, {f'{name}_replicates': list(replicates)
                  for name, replicates in SPLIT_REPLICATES.items()}


def _cache(actor, model, data, rows, device):
    import torch

    cache = {}
    with torch.no_grad():
        for split, indices in rows.items():
            sites, counts = [], []
            states = torch.from_numpy(data['states'][indices])
            for batch in states.split(TRAIN['batch_size']):
                _, forecast, tokens = model.backbone_outputs(actor, batch.to(device))
                require(forecast.shape == (len(batch),) and tokens.shape == (len(batch), 3, 64)
                        and forecast.isfinite().all().item() and tokens.isfinite().all().item(),
                        f'invalid frozen HierAttn outputs: {split}')
                sites.append(tokens)
                counts.append(forecast.cpu())
            n, y = data['n'][indices], data['y'][indices]
            cache[split] = (torch.cat(sites), torch.from_numpy(n).to(device),
                            torch.from_numpy(y).to(device), torch.cat(counts).numpy(),
                            data['mandatory'][indices], n, y)
    return cache


def _evaluate(head, model, split):
    import numpy as np
    import torch

    sites, n, y, forecast, mandatory, capacity, labels = split
    ce, means, predictions = [], [], []
    size = TRAIN['batch_size']
    with torch.no_grad():
        for features, counts, target in zip(sites.split(size), n.split(size), y.split(size), strict=True):
            raw = head(features)
            ce.append(float(model.quota_loss(raw, counts, target)) * len(features))
            means.append(model.expectations(model.probabilities(raw, counts)).cpu().numpy())
            predictions.append(model.masked_logits(raw, counts).argmax(dim=-1).cpu().numpy())
    mu = np.concatenate(means)
    prediction = np.concatenate(predictions)
    loss = math.fsum(ce) / len(labels)
    require(math.isfinite(loss) and np.isfinite(mu).all(), 'nonfinite quota evaluation')
    totals = np.asarray([model.optional_totals(float(f), int(m), avail, expectation)
                         for f, m, avail, expectation in zip(forecast, mandatory, capacity, mu, strict=True)])
    k0_mae, kq_mae = np.abs(totals - labels.sum(axis=1, keepdims=True)).mean(axis=0)
    hits = prediction == labels
    station_mae = np.abs(prediction - labels).mean(axis=0)
    station_hit = hits.mean(axis=0)
    metrics = dict(ce=loss, k0_mae=float(k0_mae), kq_mae=float(kq_mae),
                   vector_hit_rate=float(hits.all(axis=1).mean()))
    for station in range(3):
        metrics[f'station_{station}_argmax_mae'] = float(station_mae[station])
        metrics[f'station_{station}_argmax_hit_rate'] = float(station_hit[station])
    return metrics


def _fit(model, p0, signature, seed, weight, data, rows):
    import torch

    device = torch.device('cuda:0')
    require(torch.are_deterministic_algorithms_enabled() and torch.backends.cudnn.deterministic
            and not torch.backends.cudnn.benchmark, 'M3 CUDA determinism is not enabled')
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)
    actor = p0.bound_model(p0.M2, weight).to(device).eval().requires_grad_(False)
    before = signature(actor)['tensor_sha256']
    require(before == weight['tensor_sha256'], f'frozen backbone initial signature differs: {seed}')
    cache = _cache(actor, model, data, rows, device)

    init_seed = seed + TRAIN['init_seed_offset']
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(init_seed)
        head = model.QuotaHead().to(device)
    torch.cuda.manual_seed(init_seed)
    rng = torch.Generator(device='cpu').manual_seed(seed + TRAIN['shuffle_seed_offset'])
    initial = model.head_hash(head)
    parameters = tuple(head.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=TRAIN['learning_rate'],
                                  weight_decay=TRAIN['weight_decay'])
    sites, n, y, *_ = cache['train']
    history, best, best_ce = [], None, math.inf
    torch.cuda.synchronize(device)
    started = perf_counter()
    for epoch in range(1, TRAIN['epochs'] + 1):
        head.train()
        order = torch.randperm(len(sites), generator=rng, device='cpu').to(device)
        for batch in order.split(TRAIN['batch_size']):
            optimizer.zero_grad(set_to_none=True)
            loss = model.quota_loss(head(sites[batch]), n[batch], y[batch])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, TRAIN['gradient_clip'], error_if_nonfinite=True)
            optimizer.step()
        head.eval()
        row = dict(seed=seed, epoch=epoch)
        for name, split in cache.items():
            row.update({f'{name}_{key}': value for key, value in _evaluate(head, model, split).items()})
        history.append(row)
        if row['validation_ce'] < best_ce:
            best_ce = row['validation_ce']
            best_epoch = epoch
            best_hash = model.head_hash(head)
            best = {key: value.detach().cpu().clone() for key, value in head.state_dict().items()}

    torch.cuda.synchronize(device)
    elapsed = perf_counter() - started
    after = signature(actor)['tensor_sha256']
    require(after == before, f'frozen backbone was modified: {seed}')
    evidence = dict(seed=seed, best_epoch=best_epoch, validation_ce=best_ce, head_sha256=best_hash,
                    initial_head_sha256=initial, final_head_sha256=model.head_hash(head),
                    backbone_sha256_before=before, backbone_sha256_after=after,
                    parameter_count=sum(p.numel() for p in parameters),
                    tensor_bytes=sum(t.numel() * t.element_size() for t in best.values()),
                    training_seconds=elapsed, cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                    cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
    return best, evidence, history


def _head(path, model, binding):
    import torch

    state = torch.load(path, map_location='cpu', weights_only=True)
    with torch.random.fork_rng(devices=[]):
        head = model.QuotaHead().cpu()
    expected = head.state_dict()
    require(isinstance(state, dict) and state.keys() == expected.keys()
            and all(torch.is_tensor(value) and value.shape == expected[name].shape
                    and value.dtype == expected[name].dtype and value.isfinite().all().item()
                    for name, value in state.items()), f'invalid quota checkpoint tensors: {path}')
    head.load_state_dict(state, strict=True)
    require(model.head_hash(head) == binding['head_sha256']
            and sum(p.numel() for p in head.parameters()) == binding['parameter_count']
            and sum(t.numel() * t.element_size() for t in state.values()) == binding['tensor_bytes'],
            f'quota checkpoint signature differs: {path}')
    return head.eval().requires_grad_(False)


def _save_seed(out, directory, model, state, binding, document):
    import torch

    m3.contained(out, directory)
    require(not directory.exists(), f'quota checkpoint already exists: {directory}')
    # Publish the tensors and their sealed evidence together, under the training lock.
    with tempfile.TemporaryDirectory(prefix=f'.{directory.name}.', dir=directory.parent) as temp:
        stage = Path(temp)
        path = stage / 'head.pt'
        payload = BytesIO()
        torch.save(state, payload)
        m3.write_atomic(out, path, payload.getvalue())
        binding['file'] = m3.receipt(out, path)
        binding['file']['path'] = (directory / path.name).relative_to(out).as_posix()
        _head(path, model, binding)
        m3.seal(out, stage / 'evidence.json', dict(document, binding=binding))
        stage.rename(directory)
        fd = os.open(directory.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _read_seed(out, directory, seed, model, identity):
    path = m3.contained(out, directory / 'evidence.json')
    document = m3.read_sealed(path)
    require(all(document.get(key) == value for key, value in identity.items()),
            f'quota checkpoint lineage differs: {seed}')
    m3.verify_gate(out, out, document['gate'])
    m3.verify_hardware(document['hardware'])
    binding, history = document['binding'], document['history']
    require(len(history) == TRAIN['epochs'] and all(
        row.keys() == set(HISTORY_FIELDS) and row['seed'] == seed and row['epoch'] == epoch
        and all(m3.nonnegative(value) for value in row.values())
        for epoch, row in enumerate(history, 1)), f'invalid saved training history: {seed}')
    best = min(history, key=lambda row: row['validation_ce'])
    require(binding['seed'] == seed and binding['best_epoch'] == best['epoch']
            and binding['validation_ce'] == best['validation_ce']
            and binding['backbone_sha256_before'] == binding['backbone_sha256_after']
            == identity['weight']['tensor_sha256']
            and all(m3.is_sha(binding[key]) for key in ('head_sha256', 'initial_head_sha256',
                                                       'final_head_sha256'))
            and m3.nonnegative(binding['training_seconds'])
            and 0 < binding['cuda_peak_allocated_bytes'] <= binding['cuda_peak_reserved_bytes'],
            f'invalid saved training evidence: {seed}')
    _head(m3.check_receipt(out, binding['file'], directory / 'head.pt'), model, binding)
    return document


def checkpoints():
    """Return the verified manifest's five checkpoint bindings, keyed by model seed."""
    out = m3.module('phase3b_inputs').OUT
    path = m3.contained(out, out / 'checkpoint_manifest.json')
    manifest = m3.read_sealed(path)
    protocol, protocol_sha = _protocol(out)
    seeds = {str(seed) for seed in m3.SEEDS}
    require(manifest['protocol_sha256'] == protocol_sha
            and manifest['weights'] == protocol['weights'] and set(manifest['weights']) == seeds
            and set(manifest['checkpoints']) == seeds, 'checkpoint manifest lineage differs')
    m3.verify_gate(out, out, manifest['gate'])
    result = {}
    for seed in m3.SEEDS:
        binding = manifest['checkpoints'][str(seed)]
        require(type(binding['seed']) is int and binding['seed'] == seed
                and m3.is_sha(binding['head_sha256']), f'invalid checkpoint binding: {seed}')
        m3.check_receipt(out, binding['file'], out / 'checkpoints' / f'seed{seed}' / 'head.pt')
        result[seed] = binding
    return result


def load_head(seed):
    """Load a strictly verified, frozen Phase 3B head for CPU inference."""
    require(type(seed) is int and seed in m3.SEEDS, f'unknown quota model seed: {seed!r}')
    out = m3.module('phase3b_inputs').OUT
    binding = checkpoints()[seed]
    path = m3.check_receipt(out, binding['file'], out / 'checkpoints' / f'seed{seed}' / 'head.pt')
    return _head(path, m3.module('phase3b_model'), binding)


def _history(out, rows):
    path = m3.contained(out, out / 'training_history.csv')
    stream = StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=HISTORY_FIELDS, lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    payload = stream.getvalue().encode('utf-8')
    if path.exists():
        require(path.read_bytes() == payload, 'prior training history differs')
    else:
        m3.write_atomic(out, path, payload)
    return m3.receipt(out, path)


def _run(inputs):
    root, out = inputs.ROOT, inputs.OUT
    protocol, protocol_sha = _protocol(out)
    _verify_sources(root, protocol['runtime_sources'])
    originals = m3.module('phase3a_policy').weights()
    weights = {str(seed): weight for seed, weight in originals.items()}
    require(set(originals) == set(m3.SEEDS) and m3.checksum(weights) == m3.checksum(protocol['weights']),
            'frozen M2 HierAttn weight bindings differ')
    teacher = _teacher_receipts(out, protocol_sha)
    identity = dict(protocol_sha256=protocol_sha, **teacher)
    data, episodes = _dataset(inputs, teacher['dataset'])
    rows, split = _split(inputs, episodes, m3.SEEDS[0])
    model = m3.module('phase3b_model')
    p0 = m3.module('p0_experiment')
    signature = m3.module('v2_milestone2_offline').model_signature
    manifest = m3.contained(out, out / 'checkpoint_manifest.json')
    published = m3.read_sealed(manifest) if manifest.exists() else None
    directory = m3.contained(out, out / 'checkpoints')
    documents, gate, hardware = {}, None, None

    for seed in m3.SEEDS:
        path = m3.contained(out, directory / f'seed{seed}')
        if path.exists():
            lineage = dict(identity, weight=originals[seed], split=split)
            documents[str(seed)] = _read_seed(out, path, seed, model, lineage)
        else:
            require(published is None, f'published checkpoint directory is missing: {path}')

    for seed in m3.SEEDS:
        key = str(seed)
        if key not in documents:
            if gate is None:
                gate = m3.run_gate(root, out, out / 'invocations' / uuid4().hex)
                m3.verify_gate(out, out, gate)
                hardware = m3.initialize_cuda(out, out, gate)
                m3.verify_hardware(hardware)
            directory.mkdir(exist_ok=True)
            path = m3.contained(out, directory / f'seed{seed}')
            lineage = dict(identity, weight=originals[seed], split=split)
            state, binding, history = _fit(model, p0, signature, seed, originals[seed], data, rows)
            _save_seed(out, path, model, state, binding,
                       dict(lineage, gate=gate, hardware=hardware, history=history))
            documents[key] = _read_seed(out, path, seed, model, lineage)
        print(f'Phase 3B seed {seed} verified, best epoch {documents[key]["binding"]["best_epoch"]}',
              flush=True)

    _verify_sources(root, protocol['runtime_sources'])
    require(_protocol(out)[1] == protocol_sha and _teacher_receipts(out, protocol_sha) == teacher,
            'frozen protocol or teacher dataset changed during training')
    for weight in originals.values():
        m3.check_receipt(p0.M2, weight['file'], p0.M2 / weight['file']['path'])
    bindings = {seed: doc['binding'] for seed, doc in documents.items()}
    evidence = {seed: m3.receipt(out, directory / f'seed{seed}' / 'evidence.json')
                for seed in documents}
    history = [row for seed in m3.SEEDS for row in documents[str(seed)]['history']]
    if published is not None:
        m3.check_receipt(out, published['training_history'], out / 'training_history.csv')
    history_receipt = _history(out, history)
    if gate is None:
        gate = published['gate'] if published is not None else documents[str(m3.SEEDS[-1])]['gate']
    m3.verify_gate(out, out, gate)
    m3.seal(out, manifest, dict(identity, gate=gate, weights=weights, checkpoints=bindings,
                               checkpoint_evidence=evidence, training_history=history_receipt))


def main():
    m3.gpu_environment()
    inputs = m3.module('phase3b_inputs')
    root, out = inputs.ROOT, inputs.OUT
    require(Path.cwd() == root == m3.SOURCE and root in out.parents
            and out.is_dir() and out.resolve() == out, 'invalid Phase 3B project or output root')
    with m3.target(out, out / '.phase3b_train.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _run(inputs)


if __name__ == '__main__':
    main()
