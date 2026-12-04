"""Official resumable solver-objective trajectory audit.

The formal trajectory protocol compares the five production search policies
(A, A0, B, C and the G1 oracle) with a fully evaluated one-step DPP oracle.
Every method owns its live trajectory; the exogenous channel tape and workload
stream are shared per (seed, load).  The short CPU path uses exactly the same
code, only with fewer frames.
"""
from __future__ import annotations

import argparse
import copy
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np
import torch

from analysis.run_search_ablation import (build_config, build_exogenous_tape,
    exogenous_hash, json_default, load_profile, make_agent, make_env,
    replay_channel, state_summary)
from analysis.search_ablation import local_decisions
from analysis.solver_objective_audit import (audit_state, compare_scientific,
    scientific_hash, scientific_record, select_oracle, select_oracle_from_table,
    transition, true_dpp_rows, true_oracle_top)
from analysis.solver_search_diagnostics import exhaustive_scores
from core.agents.baselines import HeuristicAgent, MTDAgent
from core.agents.lda_agent import resolve_dnn_device
from utils.reproducibility import set_seed


PROTOCOL = 'solver-objective-trajectory-v1'
METHODS = ('A', 'A0', 'B', 'C', 'Oracle_G1', 'Oracle_trueDPP')
ORACLE_METHODS = ('Oracle_G1', 'Oracle_trueDPP')
PAIR_METHODS = ('A', 'C', 'Oracle_G1', 'Oracle_trueDPP')
WINDOWS = {'prefix16': [0, 16], 'full64': [0, 64],
           'second_half': [32, 64]}
WINDOW_NAMES = tuple(WINDOWS)
SUMMARY_METRICS = (
    'cost_mean_seconds',
    'backlog_total_mbit_mean', 'backlog_total_mbit_last',
    'backlog_per_user_mbit_mean', 'backlog_per_user_mbit_last',
    'bs_energy_sum_j', 'bs_virtual_queue_max_j_end',
    'decision_ms_mean',
)
LEO_PATH = 'core/optimizers/leo_optimizer.py'
SOURCE_PATHS = (
    'analysis/run_solver_objective_audit.py',
    'analysis/solver_objective_audit.py',
    'analysis/run_search_ablation.py',
    'analysis/search_ablation.py',
    'analysis/solver_search_diagnostics.py',
    'tests/test_solver_objective_audit.py',
    'config.py',
    'scripts/formal_gpu_gate',
    'systemd/formal-gpu.env',
)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_hashes():
    extra = sorted(str(path) for directory in ('core', 'utils')
                   for path in Path(directory).rglob('*.py'))
    return {name: digest(name) for name in (*SOURCE_PATHS, *extra)}


def git_identity():
    def read(*arguments):
        try:
            result = subprocess.run(['git', *arguments], capture_output=True,
                                    text=True, check=True)
        except (OSError, subprocess.CalledProcessError):
            return None
        return result.stdout.strip()

    head = read('rev-parse', 'HEAD')
    status = read('status', '--porcelain') if head else None
    return {'head': head, 'dirty': bool(status) if status is not None else None}


def _json_bytes(value):
    return json.dumps(value, sort_keys=True, allow_nan=False,
                      default=json_default).encode()


def atomic_bytes(path, payload):
    path = Path(path)
    temp = path.with_name(f'{path.name}.tmp.{os.getpid()}')
    with temp.open('wb') as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)
    try:
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    except OSError:
        pass


def atomic_json(path, value):
    atomic_bytes(path, _json_bytes(value))


def atomic_jsonl(path, rows):
    payload = ''.join(json.dumps(row, sort_keys=True, allow_nan=False,
                                 default=json_default) + '\n' for row in rows)
    atomic_bytes(path, payload.encode())


def write_csv(path, rows):
    path = Path(path)
    if not rows:
        atomic_bytes(path, b'')
        return
    keys = sorted({key for row in rows for key in row})
    temp = path.with_name(f'{path.name}.tmp.{os.getpid()}')
    with temp.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: (json.dumps(value, sort_keys=True, default=json_default)
                      if isinstance(value, (dict, list, tuple)) else value)
                for key, value in row.items()})
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


class OutputLock:
    """Non-blocking process lock so two runs cannot clobber the same tree."""

    def __init__(self, root):
        self.path = Path(root) / '.solver-objective-audit.lock'
        self.handle = None

    def __enter__(self):
        self.handle = self.path.open('a+')
        try:
            fcntl.flock(self.handle.fileno(),
                        fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            self.handle.close()
            raise RuntimeError(
                f'output is already locked by another run: {self.path}') from error
        return self

    def __exit__(self, *exc):
        if self.handle is not None:
            fcntl.flock(self.handle.fileno(), fcntl.LOCK_UN)
            self.handle.close()


def reference_values(row):
    terms = row['G1_terms']
    return {'g1': row['G1'], 'queue': terms['queue_weighted'],
        'penalty': terms['paoi_weighted'], 'energy': terms['energy_weighted'],
        'true_dpp': row['true_dpp'], 'delay_s': row['cost_mean_seconds'],
        'backlog_mbit': row['backlog_per_user_mbit']}


def static_export(args, manifest, device):
    """Replay the archived MTD states, persisting one complete state per chunk."""
    base = Path('results/solver_objective_diagnostics_20261202/static')
    if args.mode == 'paired' and (args.load != 'high' or args.all_loads):
        raise ValueError('paired mode requires high load')
    if args.frame is not None and not 0 <= args.frame < 16:
        raise ValueError('static frame must be in 0..15')
    pairs = manifest['seed_pairs'] if args.all_seeds else [[args.seed, args.train_seed]]
    if any(pair not in manifest['seed_pairs'] for pair in pairs):
        raise ValueError('seed pair absent from static manifest')
    loads = manifest['loads'] if args.all_loads else [args.load]
    states_path = base / 'states.jsonl'
    identity = {'mode': args.mode, 'seed_pairs': pairs, 'loads': loads,
        'frame': args.frame, 'requested_device': args.device, 'resolved_device': device,
        'manifest_sha256': digest(base / 'manifest.json'), 'states_sha256': digest(states_path),
        'source_sha256': {name: digest(Path(name)) for name in (
            'analysis/run_solver_objective_audit.py', 'analysis/solver_objective_audit.py',
            'analysis/run_search_ablation.py', 'analysis/search_ablation.py',
            'analysis/solver_search_diagnostics.py', 'core/env.py', 'config.py')}}
    args.output.mkdir(parents=True, exist_ok=True)
    identity_path = args.output / 'identity.json'
    if identity_path.exists():
        if json.loads(identity_path.read_text()) != identity:
            raise ValueError('output identity does not match requested inputs')
    else:
        if any(args.output.iterdir()):
            raise FileExistsError('nonempty output has no identity')
        atomic_json(identity_path, identity)
    (args.output / 'complete.json').unlink(missing_ok=True)
    frozen = {}
    with states_path.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row['budget'] == 8 and row['method'] in ('A', 'B'):
                key = (row['environment_seed'], row['load'], row['frame'], row['method'])
                if key in frozen:
                    raise ValueError('duplicate frozen state')
                frozen[key] = row
    config_args = argparse.Namespace(**manifest['source_arguments'])
    config_args.device, config_args.frames = device, 16
    cfg = build_config(config_args, 8)
    cfg.channel_backend = 'legacy'
    completed, exported = [], []
    for seed, train_seed in pairs:
        for load in loads:
            env, policy, scorer = make_env(cfg, seed), MTDAgent(cfg), HeuristicAgent(cfg)
            tape = build_exogenous_tape(cfg, 16, seed)
            workloads = load_profile(cfg, 16, seed + 7777, load)
            for frame, workload in enumerate(workloads):
                rates = replay_channel(env, tape[frame])
                env.prepare_frame()
                state_hash = state_summary(env)['hash']
                ext_hash = exogenous_hash(workload, *rates)
                rows = [frozen[seed, load, frame, m] for m in ('A', 'B')]
                if any((r['state_hash'], r['exogenous_hash']) != (state_hash, ext_hash) for r in rows):
                    raise ValueError(f'frozen state mismatch: {seed}/{load}/{frame}')
                if args.frame is None or frame == args.frame:
                    key = f'{seed}-{load}-{frame:02d}'
                    path = args.output / (key + '.json')
                    if path.exists():
                        chunk = json.loads(path.read_text())
                        checksum = chunk.pop('checksum', None)
                        actual = hashlib.sha256(json.dumps(chunk, sort_keys=True, allow_nan=False).encode()).hexdigest()
                        if checksum != actual:
                            raise ValueError(f'corrupt completed chunk: {path}')
                        if chunk['key'] != key or chunk['state_hash'] != state_hash or chunk['exogenous_hash'] != ext_hash:
                            raise ValueError(f'invalid completed chunk: {path}')
                        expected_count = 2 if args.mode == 'paired' else 64
                        if len(chunk['actions']) != expected_count:
                            raise ValueError(f'incomplete chunk: {path}')
                    else:
                        if args.mode == 'ranking':
                            result = audit_state(cfg, env, workload, *rates)
                            actions, ranking = result['actions'], result['ranking']
                        else:
                            masks = [np.asarray(r['metrics']['final_mask']).reshape(cfg.I, cfg.J) for r in rows]
                            cache = {}
                            scorer._evaluate_joint_candidates(env, workload, *rates,
                                local_decisions(cfg, workload), masks, solution_cache=cache)
                            scored = {tuple(a['b'].ravel()): a for a in cache.values()}
                            actions = []
                            for method, mask, frozen_row in zip(('A', 'B'), masks, rows):
                                action = scored[tuple(mask.ravel())]
                                if not np.isclose(action['G1'], frozen_row['final_G1'], rtol=1e-10, atol=1e-9):
                                    raise ValueError(f'frozen score mismatch: {key}/{method}')
                                record = transition(env, workload, action)
                                record.update(method=method, mask=mask.ravel().tolist())
                                actions.append(record)
                            ranking = None
                        chunk = {'key': key, 'seed': seed, 'train_seed': train_seed,
                            'load': load, 'frame': frame, 'state_hash': state_hash,
                            'exogenous_hash': ext_hash, 'actions': actions, 'ranking': ranking}
                        chunk['checksum'] = hashlib.sha256(json.dumps(
                            chunk, sort_keys=True, allow_nan=False).encode()).hexdigest()
                        atomic_json(path, chunk)
                        chunk.pop('checksum')
                    completed.append(key)
                    exported.append(chunk)
                env.step(policy.select_action(env, workload, *rates, t=frame), workload)
    expected = len(pairs) * len(loads) * (1 if args.frame is not None else 16)
    if len(completed) != expected or len(set(completed)) != expected:
        raise RuntimeError('incomplete static coverage')
    if args.mode == 'paired':
        reference = Path('tmp/solver-objective-followup-20261202/host-high-paired-transitions')
        with (reference / 'endpoints.csv').open(newline='') as stream:
            ref_end = {(int(r['seed']), int(r['frame']), r['method']): r for r in csv.DictReader(stream)}
        with (reference / 'differences.csv').open(newline='') as stream:
            ref_diff = {(int(r['seed']), int(r['frame'])): r for r in csv.DictReader(stream)}
        endpoints, differences = [], []
        for chunk in exported:
            values = {}
            for row in chunk['actions']:
                values[row['method']] = reference_values(row)
                ref = ref_end[chunk['seed'], chunk['frame'], row['method']]
                if ''.join(map(str, row['mask'])) != ref['mask'] or chunk['state_hash'] != ref['state_hash']:
                    raise ValueError('endpoint key mismatch')
                for name, value in values[row['method']].items():
                    if abs(value - float(ref[name])) > 1e-9:
                        raise ValueError(f'endpoint mismatch: {chunk["key"]}/{name}')
                endpoints.append({'key': chunk['key'], **row})
            delta = {name: values['B'][name] - value for name, value in values['A'].items()}
            ref = ref_diff[chunk['seed'], chunk['frame']]
            if any(abs(value - float(ref[name])) > 1e-9 for name, value in delta.items()):
                raise ValueError(f'difference mismatch: {chunk["key"]}')
            differences.append({'key': chunk['key'], **delta})
        wins = [r['key'] for r in differences if r['g1'] < -1e-9]
        if expected == 80 and len(wins) != 30:
            raise ValueError('unexpected strict win count')
        atomic_json(args.output / 'endpoints.json', endpoints)
        atomic_json(args.output / 'differences.json', differences)
        groups = {'all': differences, 'b_wins': [r for r in differences if r['g1'] < -1e-9]}
        statistics = {group: {name: {
            'mean': float(np.mean([r[name] for r in items])),
            'improved': sum(r[name] < -1e-9 for r in items),
            'worsened': sum(r[name] > 1e-9 for r in items)}
            for name in ('g1', 'queue', 'penalty', 'energy', 'true_dpp', 'delay_s', 'backlog_mbit')}
            for group, items in groups.items() if items}
        if expected == 80:
            baseline = json.loads((reference / 'summary.json').read_text())
            for group, fields in statistics.items():
                for name, values in fields.items():
                    ref = baseline['differences'][group][name]
                    if (abs(values['mean'] - ref['mean']) > 1e-9 or
                        values['improved'] != ref['improved'] or values['worsened'] != ref['worsened']):
                        raise ValueError(f'summary mismatch: {group}/{name}')
        atomic_json(args.output / 'summary.json', {'states': expected, 'strict_wins': wins,
            'threshold': 1e-9, 'differences': statistics, 'reference_verified': True})
    else:
        atomic_json(args.output / 'rankings.json', [dict(key=c['key'], **c['ranking']) for c in exported])
    atomic_json(args.output / 'complete.json', {'identity': identity, 'keys': completed,
        'states': expected, 'action_rows': expected * (2 if args.mode == 'paired' else 64)})
    print(f'{expected} states completed in {args.output}')


def trajectory_workloads(cfg, frames, seed, load, *, adjustments=None):
    """Preserve frozen draws except those that would remove a legal mask bit."""
    rng = np.random.RandomState(seed)
    mean = np.full(frames, float(cfg.L_mean))
    if load == 'high':
        mean *= 1.5
    elif load == 'step':
        mean[8:] *= 1.5
    elif load != 'default':
        raise ValueError(f'unknown load profile: {load}')
    values = mean[:, None, None] + rng.normal(
        0.0, cfg.L_std, (frames, cfg.I, cfg.J))
    # Local processing is fixed when a task fits a whole frame. Raise just
    # those draws to the smallest whole-bit size that cannot fit locally.
    values = np.maximum(0.0, values)
    min_offload_bits = int(np.floor(cfg.tau * cfg.f_max_UE / cfg.phi)) + 1
    for frame, bs, user in np.argwhere(cfg.phi * values / cfg.f_max_UE <= cfg.tau):
        if adjustments is not None:
            adjustments.append({'frame': int(frame), 'bs': int(bs),
                                'user': int(user),
                                'original_bits': float(values[frame, bs, user]),
                                'adjusted_bits': min_offload_bits})
        values[frame, bs, user] = min_offload_bits
    return values


def frame_input_hash(workload, entry):
    return exogenous_hash(workload, entry['R_bs'], entry['R_sat'], entry['T_prop'])


def gpu_identity(device):
    """Record the physical device facts relevant to independent review."""
    identity = {'requested_device': str(device), 'cuda_available': False,
                'name': None, 'uuid': None, 'capability': None,
                'total_memory_bytes': None, 'cuda_version': None,
                'visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
                'expected_uuid': os.environ.get('LDA_EXPECTED_GPU_UUID')}
    try:
        identity['cuda_available'] = bool(torch.cuda.is_available())
        identity['cuda_version'] = getattr(torch.version, 'cuda', None)
        if identity['cuda_available'] and str(device).startswith('cuda'):
            index = torch.device(str(device)).index or 0
            props = torch.cuda.get_device_properties(index)
            identity.update({
                'name': props.name,
                'uuid': str(getattr(props, 'uuid', '')) or None,
                'capability': [int(x) for x in torch.cuda.get_device_capability(index)],
                'total_memory_bytes': int(props.total_memory),
            })
    except Exception as error:  # provenance must not hide the original failure
        identity['probe_error'] = f'{type(error).__name__}: {error}'
    return identity


def software_identity():
    import scipy
    return {'python': sys.version, 'platform': platform.platform(),
            'torch': torch.__version__, 'numpy': np.__version__,
            'scipy': scipy.__version__, 'protocol': PROTOCOL,
            'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
            'cudnn_deterministic': bool(torch.backends.cudnn.deterministic),
            'cudnn_benchmark': bool(torch.backends.cudnn.benchmark)}


def build_identity(args, manifest, device, pairs, loads, weights, cfg):
    source = source_hashes()
    leo_patch = {'path': LEO_PATH, 'sha256': source[LEO_PATH]}
    manifest_sha = digest(Path(args.manifest))
    return {
        'protocol': {
            'name': PROTOCOL, 'frames': args.frames, 'methods': list(METHODS),
            'oracle_methods': list(ORACLE_METHODS), 'budget': 8,
            'channel_backend': 'legacy', 'windows': WINDOWS,
            'warmup': manifest['source_arguments'].get('warmup', 1),
            'seed_pairs': pairs, 'loads': loads,
            'step_from_frame': 8, 'step_multiplier': 1.5,
            'calibration_id': cfg.calibration_id,
            'min_offload_workload_bits': int(np.floor(
                cfg.tau * cfg.f_max_UE / cfg.phi)) + 1,
            'prefix_verification': bool(args.frames >= 64),
            'search_seed': manifest['source_arguments'].get('search_seed', 202405),
            'rounds': manifest['source_arguments'].get('rounds', 3),
            'climb_passes': manifest['source_arguments'].get('climb_passes', 8),
        },
        'requested_device': args.device, 'resolved_device': str(device),
        'gpu': gpu_identity(device), 'software': software_identity(),
        'manifest': {'path': str(args.manifest), 'sha256': manifest_sha,
                     'reference': manifest['reference'],
                     'archived_source_sha256': manifest.get('source_sha256')},
        'source_sha256': source,
        'git': git_identity(),
        'leo_patch': leo_patch,
        'leo_patch_sha256': leo_patch['sha256'],
        'weights': weights,
        'environment': {
            'CUDA_VISIBLE_DEVICES': os.environ.get('CUDA_VISIBLE_DEVICES'),
            'LDA_EXPECTED_GPU_UUID': os.environ.get('LDA_EXPECTED_GPU_UUID'),
            'CUBLAS_WORKSPACE_CONFIG': os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
        },
    }


def prepare_weights(manifest, pairs):
    """Verify every selected A weight against the archived manifest hash."""
    weights, paths = {}, {}
    for seed, train_seed in pairs:
        key = str(train_seed)
        if key not in manifest.get('weight_sha256', {}):
            raise ValueError(f'no archived weight hash for train seed {train_seed}')
        path = Path(manifest['reference']) / 'pretrain' / f"train{train_seed}_policy{manifest['source_arguments'].get('policy_seed', 42)}.pt"
        if not path.is_file():
            raise FileNotFoundError(path)
        actual = digest(path)
        expected = manifest['weight_sha256'][key]
        if actual != expected:
            raise ValueError(
                f'weight hash mismatch for train seed {train_seed}: '
                f'{actual} != {expected}')
        weights[key] = {'path': str(path), 'sha256': actual,
                        'archived_sha256': expected, 'verified': True}
        paths[train_seed] = path
    return weights, paths


def _scientific_prefix(records):
    return [scientific_record(row) for row in records]


def _make_chunk(args, identity_sha, seed, train_seed, load, method,
                records, chunk_seconds, prefix_verification=None):
    if args.frames >= 16:
        prefix_count = min(16, len(records))
    else:
        prefix_count = len(records)
    prefix = {
        'window': [0, prefix_count],
        'sha256': scientific_hash(records[:prefix_count]),
        'frames': _scientific_prefix(records[:prefix_count]),
    }
    if prefix_verification is not None:
        prefix['verification'] = prefix_verification
    chunk = {
        'schema': PROTOCOL, 'key': f'{seed}-{load}-{method}',
        'seed': seed, 'train_seed': train_seed, 'load': load,
        'method': method, 'frames_requested': args.frames,
        'identity_sha256': identity_sha,
        'chunk_seconds': float(chunk_seconds),
        'records': records, 'prefix': prefix,
    }
    chunk = json.loads(json.dumps(chunk, allow_nan=False,
                                  default=json_default))
    chunk['checksum'] = hashlib.sha256(_json_bytes(chunk)).hexdigest()
    return chunk


def _validate_finite(value, path=''):
    if isinstance(value, dict):
        for key, item in value.items():
            _validate_finite(item, f'{path}.{key}' if path else key)
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _validate_finite(item, f'{path}[{index}]')
        return
    if isinstance(value, float) and not np.isfinite(value):
        raise ValueError(f'nonfinite numeric value at {path}')


def load_chunk(path, identity_sha, frames, key, *, expected_hashes=None, train_seed=None):
    path = Path(path)
    try:
        chunk = json.loads(path.read_text())
    except Exception as error:
        raise ValueError(f'corrupt completed chunk: {path}: {error}') from error
    checksum = chunk.pop('checksum', None)
    if checksum != hashlib.sha256(_json_bytes(chunk)).hexdigest():
        raise ValueError(f'corrupt completed chunk: {path}')
    if chunk.get('schema') != PROTOCOL:
        raise ValueError(f'mismatched chunk protocol: {path}')
    if chunk.get('identity_sha256') != identity_sha:
        raise ValueError(f'mismatched chunk identity: {path}')
    if chunk.get('key') != key or int(chunk.get('frames_requested', -1)) != frames:
        raise ValueError(f'mismatched chunk key/frames: {path}')
    records = chunk.get('records')
    if not isinstance(records, list) or len(records) != frames:
        raise ValueError(f'incomplete or partial chunk: {path}')
    seed, load, method = key.split('-', 2)
    if (chunk.get('seed'), chunk.get('load'), chunk.get('method')) != (
            int(seed), load, method):
        raise ValueError(f'mismatched chunk identifiers: {path}')
    if train_seed is None:
        train_seed = chunk.get('train_seed')
    if chunk.get('train_seed') != train_seed:
        raise ValueError(f'mismatched chunk train seed: {path}')
    if expected_hashes is not None and len(expected_hashes) != frames:
        raise ValueError(f'mismatched expected exogenous coverage: {path}')
    previous = None
    for index, row in enumerate(records):
        if int(row.get('frame', -1)) != index:
            raise ValueError(f'mismatched frame index in chunk: {path}')
        if (row.get('seed'), row.get('train_seed'), row.get('load'),
                row.get('method')) != (int(seed), train_seed, load, method):
            raise ValueError(f'mismatched method/frame/seed/load in chunk: {path}')
        for field in ('state_hash', 'after_state_hash', 'exogenous_hash'):
            if not isinstance(row.get(field), str) or len(row[field]) != 64:
                raise ValueError(f'missing or invalid {field} in chunk: {path}')
        if previous is not None and row['state_hash'] != previous['after_state_hash']:
            raise ValueError(f'discontinuous state hash in chunk: {path} frame {index}')
        channels = row['channels']
        observed = exogenous_hash(row['workload_bits'], channels['R_bs_bps'],
                                  channels['R_sat_bps'], channels['T_prop_s'])
        if (observed != row['exogenous_hash'] or
                row.get('tape_hash') != observed or
                (expected_hashes is not None and observed != expected_hashes[index])):
            raise ValueError(f'exogenous hash mismatch: {path} frame {index}')
        count = row.get('candidate_count')
        if method in ORACLE_METHODS:
            if (count != 64 or row.get('oracle', {}).get('candidate_count') != 64
                    or (method == 'Oracle_trueDPP' and
                        row.get('search_record', {}).get('transitions') != 64)):
                raise ValueError(f'oracle did not score 64 candidates: {path}')
        elif (type(count) is not int or not 1 <= count <= 8 or
              row.get('search_record', {}).get('used') != count or
              row.get('search_record', {}).get('budget') != 8):
            raise ValueError(f'invalid production search budget: {path} frame {index}')
        _validate_finite(row, f'{key}.records[{index}]')
        previous = row
    prefix = chunk.get('prefix')
    if not isinstance(prefix, dict):
        raise ValueError(f'missing prefix evidence: {path}')
    expected_prefix = min(16, frames)
    if prefix.get('window') != [0, expected_prefix] or \
            len(prefix.get('frames', [])) != expected_prefix:
        raise ValueError(f'invalid prefix evidence: {path}')
    if prefix.get('sha256') != scientific_hash(prefix['frames']):
        raise ValueError(f'prefix checksum mismatch: {path}')
    if prefix.get('sha256') != scientific_hash(records[:expected_prefix]):
        raise ValueError(f'prefix differs from chunk records: {path}')
    if frames >= 64:
        verification = prefix.get('verification')
        if not isinstance(verification, dict) or \
                not verification.get('match') or \
                verification.get('frames') != 16 or \
                verification.get('mismatches'):
            raise ValueError(f'prefix was not independently verified: {path}')
        evidence = verification.get('frames_evidence')
        if not isinstance(evidence, list) or len(evidence) != 16:
            raise ValueError(f'missing independent prefix evidence: {path}')
        if verification.get('independent_sha256') != scientific_hash(evidence):
            raise ValueError(f'independent prefix checksum mismatch: {path}')
        if verification.get('sha256') != scientific_hash(evidence):
            raise ValueError(f'independent prefix differs from receipt: {path}')
        if compare_scientific(evidence, prefix['frames']):
            raise ValueError(f'prefix evidence disagrees with chunk: {path}')
    chunk['records_path'] = str(path)
    return chunk


def _complete_output(output, identity, chunks, running, adjustments,
                     args, started_all):
    protocol = identity['protocol']
    rows = sorted((row for chunk in chunks for row in chunk['records']),
                  key=lambda row: (row['seed'], row['load'],
                                   METHODS.index(row['method']), row['frame']))
    atomic_jsonl(output / 'frames.jsonl', rows)
    summary_rows, interval_rows = summarize_rows(rows)
    pair_rows = pair_differences(summary_rows)
    atomic_json(output / 'summary.json', {
        'protocol': protocol, 'grouping': 'seed x load x method x window',
        'windows': WINDOWS, 'rows': summary_rows,
        'method_intervals': interval_rows,
        'interval': '95% Student t on seed-wise values; frames are not pooled',
    })
    write_csv(output / 'summary.csv', summary_rows)
    atomic_json(output / 'pair_differences.json', {
        'protocol': protocol, 'pairs': [
            {'first': first, 'second': second,
             'difference': f'{first}-{second}'}
            for first, second in _pairs(PAIR_METHODS)],
        'windows': WINDOWS, 'rows': pair_rows,
        'interval': 'paired seed-wise differences; 95% Student t; '
                    'loads and frames are never pooled',
    })
    write_csv(output / 'pair_differences.csv', pair_rows)
    aggregate_paths = ('frames.jsonl', 'summary.json', 'summary.csv',
                       'pair_differences.json', 'pair_differences.csv')
    checksums = {name: digest(output / name) for name in aggregate_paths}
    chunk_index = []
    evidence = {'frames': 0, 'decisions': 0, 'candidate_evaluations': 0,
                'true_dpp_transitions': 0, 'oracle_decisions': 0,
                'prefix_verifications': 0}
    for chunk in chunks:
        path = Path(chunk['records_path'])
        frame_rows = chunk['records']
        evidence['frames'] += len(frame_rows)
        evidence['decisions'] += len(frame_rows)
        evidence['candidate_evaluations'] += sum(
            int(row.get('candidate_count', 0)) for row in frame_rows)
        evidence['oracle_decisions'] += sum(
            row['method'] in ORACLE_METHODS for row in frame_rows)
        evidence['true_dpp_transitions'] += sum(
            int(row.get('candidate_count', 0)) for row in frame_rows
            if row['method'] == 'Oracle_trueDPP')
        prefix = chunk.get('prefix') or {}
        verification = prefix.get('verification') or {}
        if verification:
            evidence['prefix_verifications'] += 1
            evidence['true_dpp_transitions'] += sum(
                int(row.get('candidate_count', 0))
                for row in verification.get('frames_evidence', [])
                if row['method'] == 'Oracle_trueDPP')
        chunk_index.append({
            'key': chunk['key'], 'seed': chunk['seed'],
            'train_seed': chunk['train_seed'], 'load': chunk['load'],
            'method': chunk['method'], 'frames': len(frame_rows),
            'sha256': digest(path), 'chunk_seconds': chunk['chunk_seconds'],
            'prefix_verified': bool(verification.get('match')),
            'prefix_sha256': prefix.get('sha256'),
        })
    coverage = {
        'expected_chunks': len(identity['protocol']['seed_pairs'])
        * len(identity['protocol']['loads']) * len(METHODS),
        'complete_chunks': len(chunks),
        'keys': [chunk['key'] for chunk in chunks],
    }
    manifest_value = {
        'status': 'complete', 'protocol': protocol,
        'identity_sha256': hashlib.sha256(_json_bytes(identity)).hexdigest(),
        'identity': identity, 'coverage': coverage,
        'gpu': identity['gpu'], 'software': identity['software'],
        'started_unix': running['started_unix'],
        'last_started_unix': running['last_started_unix'],
        'finished_unix': time.time(),
        'wall_seconds': time.perf_counter() - started_all,
        'time_since_first_start_seconds': time.time() - running['started_unix'],
        'gpu_gate': {
            'log': os.environ.get('LDA_GPU_GATE_LOG'),
            'sha256': os.environ.get('LDA_GPU_GATE_SHA256'),
        },
        'workload_adjustments': {'count': len(adjustments), 'tasks': adjustments},
        'exogenous_verification': {
            'paired_seed_load_frames': len(identity['protocol']['seed_pairs'])
            * len(identity['protocol']['loads']) * args.frames,
            'per_method_frames': len(rows),
            'each_frame_recomputed_from_shared_tape_and_saved_inputs': True,
        },
        'chunk_seconds_total': float(sum(
            chunk['chunk_seconds'] for chunk in chunks)),
        'chunks': chunk_index, 'evidence_counts': evidence,
        'checksums': {'aggregates': checksums,
                      'chunks': {item['key']: item['sha256']
                                 for item in chunk_index}},
        'prefix_verification': {
            'required': bool(args.frames >= 64),
            'verified_chunks': evidence['prefix_verifications'],
            'frames': 16,
        },
        'arguments': {key: value for key, value in vars(args).items()
                      if key != 'output'},
        'output': str(output),
    }
    atomic_json(output / 'manifest.json', manifest_value)
    atomic_json(output / 'complete.json', {
        'status': 'complete',
        'identity_sha256': manifest_value['identity_sha256'],
        'checksums': manifest_value['checksums'],
        'coverage': coverage,
    })


def _pairs(methods):
    return [(methods[i], methods[j])
            for i in range(len(methods)) for j in range(i + 1, len(methods))]


def _window_bounds(name, count):
    if name == 'prefix16':
        return 0, min(16, count)
    if name == 'full64':
        return 0, min(64, count)
    if name == 'second_half':
        if count >= 64:
            return 32, min(64, count)
        return count // 2, count
    raise ValueError(f'unknown window: {name}')


def _mean(values):
    return float(np.mean(values)) if values else None


def _interval(values):
    values = [float(value) for value in values if value is not None
              and np.isfinite(float(value))]
    n = len(values)
    if not n:
        return {'n': 0, 'mean': None, 'std': None, 'ci95_low': None,
                'ci95_high': None, 'half_width': None,
                't_critical': None}
    mean = float(np.mean(values))
    if n < 2:
        return {'n': n, 'mean': mean, 'std': None, 'ci95_low': None,
                'ci95_high': None, 'half_width': None,
                't_critical': None}
    from scipy.stats import t as student_t
    std = float(np.std(values, ddof=1))
    critical = float(student_t.ppf(0.975, n - 1))
    half = critical * std / np.sqrt(n)
    return {'n': n, 'mean': mean, 'std': std,
            'ci95_low': mean - half, 'ci95_high': mean + half,
            'half_width': half, 't_critical': critical}


def _window_metrics(rows):
    if not rows:
        raise ValueError('window has no rows')
    last = rows[-1]
    return {
        'cost_mean_seconds': _mean([r['cost_mean_seconds'] for r in rows]),
        'backlog_total_mbit_mean': _mean(
            [r['backlog_total_mbit'] for r in rows]),
        'backlog_total_mbit_last': float(last['backlog_total_mbit']),
        'backlog_per_user_mbit_mean': _mean(
            [r['backlog_per_user_mbit'] for r in rows]),
        'backlog_per_user_mbit_last': float(last['backlog_per_user_mbit']),
        'bs_energy_sum_j': float(sum(r['bs_energy_sum_j'] for r in rows)),
        'bs_virtual_queue_max_j_end': float(
            last['bs_virtual_queue_max_j']),
        'bs_virtual_queue_max_j_max': float(max(
            r['bs_virtual_queue_max_j'] for r in rows)),
        'decision_ms_mean': _mean([r['decision_ms'] for r in rows]),
        'decision_ms_total': float(sum(r['decision_ms'] for r in rows)),
        'G1_mean': _mean([r['G1'] for r in rows]),
        'true_dpp_mean': _mean([r['true_dpp'] for r in rows]),
    }


def summarize_rows(rows):
    grouped = {}
    for row in rows:
        grouped.setdefault((row['seed'], row['load'], row['method']),
                           []).append(row)
    summary = []
    for (seed, load, method), group in sorted(grouped.items()):
        group.sort(key=lambda row: row['frame'])
        for window in WINDOW_NAMES:
            start, end = _window_bounds(window, len(group))
            selected = group[start:end]
            if not selected:
                continue
            values = _window_metrics(selected)
            summary.append({
                'seed': seed, 'train_seed': group[0]['train_seed'],
                'load': load, 'method': method, 'window': window,
                'frame_start': start, 'frame_end': end,
                'frames': len(selected),
                'backlog_unit': 'Mbit: total system and per historical user',
                'bs_energy_unit': 'J summed over BS nodes and selected frames',
                **values,
            })
    intervals = []
    by_window = {}
    for row in summary:
        by_window.setdefault((row['load'], row['window']), []).append(row)
    for (load, window), group in sorted(by_window.items()):
        for method in METHODS:
            selected = [row for row in group if row['method'] == method]
            if not selected:
                continue
            for metric in SUMMARY_METRICS:
                stats = _interval([row[metric] for row in selected])
                intervals.append({'load': load, 'window': window,
                                  'method': method, 'metric': metric,
                                  **stats})
    return summary, intervals


def pair_differences(summary):
    groups = {}
    for row in summary:
        groups.setdefault((row['load'], row['window']), {}).setdefault(
            row['method'], {})[row['seed']] = row
    output = []
    for (load, window), per_method in groups.items():
        for first, second in _pairs(PAIR_METHODS):
            left, right = per_method[first], per_method[second]
            seeds = sorted(left.keys() & right.keys())
            for metric in SUMMARY_METRICS:
                left_values = [left[seed][metric] for seed in seeds]
                right_values = [right[seed][metric] for seed in seeds]
                diffs = [x - y for x, y in zip(left_values, right_values)]
                stats = _interval(diffs)
                output.append({
                    'load': load, 'window': window, 'first': first,
                    'second': second, 'difference': f'{first}-{second}',
                    'metric': metric, 'n': stats['n'],
                    'mean_first': _mean(left_values),
                    'mean_second': _mean(right_values),
                    'mean_difference': stats['mean'],
                    'std_difference': stats['std'],
                    'ci95_low': stats['ci95_low'],
                    'ci95_high': stats['ci95_high'],
                    't_critical': stats['t_critical'],
                    'seeds': seeds,
                    'values_by_seed': dict(zip(map(str, seeds), diffs)),
                })
    return output


def private_env_factory():
    """Create private copies of pristine environments for one fixed run config."""
    prototypes = {}

    def clone(cfg, seed):
        key = seed, cfg.sim_frames
        if key not in prototypes:
            prototypes[key] = make_env(cfg, seed)
        return copy.deepcopy(prototypes[key])

    return clone


def execute_trajectory(cfg, seed, train_seed, load, method, frames,
                       weight_path, warmup, workloads=None, tape=None,
                       device=None, env_factory=make_env):
    """Run one live trajectory and return raw frame records."""
    cfg = copy.deepcopy(cfg)
    cfg.channel_backend = 'legacy'
    cfg.sim_frames = frames
    if workloads is None:
        workloads = trajectory_workloads(cfg, frames, seed + 7777, load)
    if tape is None:
        tape = build_exogenous_tape(cfg, frames, seed)
    if len(workloads) < frames or len(tape) < frames:
        raise ValueError('shared tape is shorter than the requested trajectory')
    set_seed(cfg.policy_seed if hasattr(cfg, 'policy_seed') else 42,
             use_cuda=(device is not None and getattr(device, 'type', '') == 'cuda'))
    env = env_factory(cfg, seed)
    agent = None if method in ORACLE_METHODS else make_agent(
        method, cfg, weight_path if method == 'A' else None)
    if agent is not None and warmup:
        saved = np.random.get_state()
        warm = make_agent(method, cfg,
                          weight_path if method == 'A' else None)
        warm_env = env_factory(cfg, seed ^ 0x9E3779B9)
        warm_L = load_profile(cfg, warmup, seed ^ 0x51ED, load)
        np.random.seed(seed ^ 0x9E3779B9)
        for t in range(warmup):
            bs, sat, prop = warm_env.generate_channel_states()
            action = warm.select_action(warm_env, warm_L[t], bs, sat, prop, t=t)
            warm_env.step(action, warm_L[t])
        np.random.set_state(saved)
    records = []
    for t in range(frames):
        search_record = None
        top = None
        train_seconds = 0.0
        candidate_count = 0
        bs, sat, prop = replay_channel(env, tape[t])
        workload = workloads[t]
        state = state_summary(env)
        exog_hash = exogenous_hash(workload, bs, sat, prop)
        tape_hash = frame_input_hash(workload, tape[t])
        if tape_hash != exog_hash:
            raise RuntimeError(
                f'frame {t} exogenous hash does not match the shared tape')
        if method in ORACLE_METHODS:
            sync(device)
            started = time.perf_counter()
            env.prepare_frame()
            table = exhaustive_scores(
                cfg, env, workload, bs, sat, prop,
                local_decisions(cfg, workload), max_bits=12)
            if len(table) != 64:
                raise RuntimeError(
                    f'{method} requires all 64 masks, got {len(table)}')
            if method == 'Oracle_G1':
                mask, action = select_oracle_from_table(table, 'G1')
                sync(device)
                decision_seconds = time.perf_counter() - started
                verification_started = time.perf_counter()
                evidence = transition(env, workload, action)
                sync(device)
                verification_seconds = time.perf_counter() - verification_started
                ranked = sorted(
                    table, key=lambda key: (float(table[key]['G1']),
                                            tuple(int(x) for x in key)))
                top = [{
                    'rank': index + 1,
                    'mask': [int(x) for x in key],
                    'G1': float(table[key]['G1']),
                } for index, key in enumerate(ranked[:2])]
                oracle = {'method': method, 'candidate_count': 64,
                          'best_mask': [int(x) for x in mask],
                          'best_G1': float(table[mask]['G1']),
                          'top': top}
                search_record = {'budget': 8, 'oracle': True,
                                 'candidate_count': 64,
                                 'search_seed': getattr(cfg, 'search_seed', 202405)}
                evidence['mask'] = [int(x) for x in mask]
                candidate_count = 64
            else:
                rows = true_dpp_rows(cfg, env, workload, bs, sat, prop,
                                     table=table)
                best = select_oracle(rows, 'true_dpp')
                mask = tuple(int(x) for x in best['mask'])
                action = table[mask]
                sync(device)
                decision_seconds = time.perf_counter() - started
                verification_seconds = 0.0
                evidence = best
                top = true_oracle_top(rows, count=2)
                best_g1 = select_oracle(rows, 'G1')
                oracle = {'method': method, 'candidate_count': 64,
                          'best_mask': list(mask),
                          'best_true_dpp': float(best['true_dpp']),
                          'second_best_mask': top[1]['mask'],
                          'second_best_true_dpp': top[1]['true_dpp'],
                          'best_G1_mask': best_g1['mask'],
                          'best_G1_true_dpp': best_g1['true_dpp'],
                          'G1_true_regret': best_g1['true_dpp'] - best['true_dpp'],
                          'top': top}
                candidate_count = 64
                search_record = {'budget': 8, 'oracle': True,
                                 'candidate_count': 64,
                                 'search_seed': getattr(cfg, 'search_seed', 202405),
                                 'transitions': len(rows)}
        else:
            sync(device)
            started = time.perf_counter()
            action = agent.select_action(env, workload, bs, sat, prop, t=t)
            sync(device)
            decision_seconds = time.perf_counter() - started
            train_seconds = 0.0
            if method == 'A':
                sync(device)
                train_started = time.perf_counter()
                agent.train(t)
                sync(device)
                train_seconds = time.perf_counter() - train_started
            else:
                train_seconds = 0.0
            verification_started = time.perf_counter()
            evidence = transition(env, workload, action)
            sync(device)
            verification_seconds = time.perf_counter() - verification_started
            search_record = action.get('search_record')
            candidate_count = int(search_record.get('used', 0)) \
                if search_record else 0
            oracle = None
            evidence['mask'] = [int(x) for x in np.where(
                np.asarray(action['l']) == 0,
                np.asarray(action['b']), 0).ravel()]
        # Apply the chosen continuous solution exactly once through the real
        # environment.  For the true oracle the already-computed private
        # transition is the evidence, so no selected transition is repeated.
        before_arrays = {
            'Q_bs_bits': np.asarray(env.Q_bs).copy(),
            'Q_sat_bits': np.asarray(env.Q_sat).copy(),
            'E_BS_j': np.asarray(env.E_BS).copy(),
        }
        for name, expected in before_arrays.items():
            actual = np.asarray(evidence['before'][name])
            if not np.array_equal(actual, expected):
                raise RuntimeError(
                    f'pre-step state mismatch for {method}/{t}/{name}')
        frame_before = int(env.frame_count)
        env.step(copy.deepcopy(action), workload)
        sync(device)
        if int(env.frame_count) != frame_before + 1:
            raise RuntimeError('real step did not advance exactly one frame')
        for name, actual in (
                ('Q_bs_bits', env.Q_bs), ('Q_sat_bits', env.Q_sat),
                ('E_BS_j', env.E_BS)):
            expected = np.asarray(evidence['after'][name])
            if not np.array_equal(np.asarray(actual), expected):
                raise RuntimeError(
                    f'exact state-transfer failure for {method}/{t}/{name}')
        after_state = state_summary(env)
        terms = evidence['G1_terms']
        if not all(np.isfinite(float(terms[key])) for key in
                   ('queue_weighted', 'paoi_weighted', 'energy_weighted')):
            raise RuntimeError('nonfinite objective term')
        if not np.isclose(evidence['G1'],
                          sum(float(terms[key]) for key in
                              ('queue_weighted', 'paoi_weighted',
                               'energy_weighted')),
                          rtol=1e-10, atol=1e-10):
            raise RuntimeError('objective terms do not reconstruct G1')
        record = dict(evidence)
        record.update({
            'method': method, 'frame': t, 'seed': seed,
            'environment_seed': seed, 'train_seed': train_seed,
            'load': load, 'budget': 8,
            'state_hash': state['hash'],
            'state_frame_count': state['frame_count'],
            'after_state_hash': after_state['hash'],
            'exogenous_hash': exog_hash,
            'tape_hash': tape_hash,
            'tape_match': True,
            'workload_bits': np.asarray(workload).tolist(),
            'channels': {
                'R_bs_bps': np.asarray(bs).tolist(),
                'R_sat_bps': np.asarray(sat).tolist(),
                'T_prop_s': np.asarray(prop).tolist(),
            },
            'decision_seconds': float(decision_seconds),
            'decision_ms': 1000.0 * float(decision_seconds),
            'verification_seconds': float(verification_seconds),
            'train_seconds': float(train_seconds),
            'timing': {'decision_seconds': float(decision_seconds),
                       'verification_seconds': float(verification_seconds),
                       'train_seconds': float(train_seconds)},
            'search_cap': 8,
            'search_record': search_record,
            'candidate_count': int(candidate_count),
            'oracle': oracle,
        })
        if top is not None:
            record['oracle_top'] = top
        _validate_finite(record, f'{method}[{t}]')
        records.append(record)
    return records


def sync(device):
    if device is not None and str(device).startswith('cuda'):
        torch.cuda.synchronize()


def run(args):
    started_all = time.perf_counter()
    manifest = json.loads(Path(args.manifest).read_text())
    if manifest.get('status') != 'complete':
        raise ValueError('frozen manifest is not complete')
    if args.frame is not None:
        raise ValueError('--frame is only valid in static modes')
    if args.frames < 1:
        raise ValueError('frames must be positive')
    if args.device == 'cuda':
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    device = resolve_dnn_device(args.device)
    if args.all_seeds:
        pairs = [list(pair) for pair in manifest['seed_pairs']]
    else:
        pair = [args.seed, args.train_seed]
        if pair not in manifest['seed_pairs']:
            raise ValueError('seed pair absent from static manifest')
        pairs = [pair]
    loads = list(manifest['loads']) if args.all_loads else [args.load]
    if any(load not in manifest['loads'] for load in loads):
        raise ValueError('load absent from frozen manifest')
    config_args = argparse.Namespace(**manifest['source_arguments'])
    config_args.device = str(device)
    config_args.frames = args.frames
    cfg = build_config(config_args, 8)
    cfg.channel_backend = 'legacy'
    cfg.policy_seed = manifest['source_arguments'].get('policy_seed', 42)
    weights, weight_paths = prepare_weights(manifest, pairs)
    identity = build_identity(args, manifest, device, pairs, loads, weights, cfg)
    identity_sha = hashlib.sha256(_json_bytes(identity)).hexdigest()
    args.output.mkdir(parents=True, exist_ok=True)
    identity_path = args.output / 'identity.json'
    existing_names = {path.name for path in args.output.iterdir()}
    if 'identity.json' not in existing_names and existing_names - {'.solver-objective-audit.lock'}:
        raise FileExistsError('nonempty output has no identity')
    with OutputLock(args.output):
        if identity_path.exists():
            existing = json.loads(identity_path.read_text())
            if existing != identity:
                raise ValueError('output identity does not match requested inputs')
        else:
            if any(path.name not in ('.solver-objective-audit.lock',)
                   for path in args.output.iterdir()):
                raise FileExistsError('nonempty output has no identity')
            atomic_json(identity_path, identity)
        (args.output / 'complete.json').unlink(missing_ok=True)
        chunks_dir = args.output / 'chunks'
        chunks_dir.mkdir(exist_ok=True)
        # Stale temp files are never evidence.  They are left untouched rather
        # than promoted; the atomic writer always uses a fresh final path.
        expected = [(seed, train_seed, load, method)
                    for seed, train_seed in pairs for load in loads
                    for method in METHODS]
        chunks = []
        tapes = {}
        prefix_tapes = {}
        env_factory = private_env_factory()
        adjustments = []
        shared = {}
        manifest_path = args.output / 'manifest.json'
        previous = (json.loads(manifest_path.read_text())
                    if manifest_path.exists() else {})
        now = time.time()
        running = {'status': 'running', 'protocol': identity['protocol'],
                   'identity_sha256': identity_sha,
                   'expected_chunks': len(expected), 'complete_chunks': 0,
                   'started_unix': previous.get('started_unix', now),
                   'last_started_unix': now}
        atomic_json(manifest_path, running)
        try:
            for seed, train_seed, load, method in expected:
                shared_key = seed, load
                if shared_key not in shared:
                    if seed not in tapes:
                        tapes[seed] = build_exogenous_tape(cfg, args.frames, seed)
                    replacements = []
                    workloads = trajectory_workloads(
                        cfg, args.frames, seed + 7777, load,
                        adjustments=replacements)
                    adjustments.extend(
                        dict(row, seed=seed, load=load) for row in replacements)
                    tape = tapes[seed]
                    hashes = [frame_input_hash(workload, entry)
                              for workload, entry in zip(workloads, tape)]
                    shared[shared_key] = workloads, tape, hashes
                workloads, tape, hashes = shared[shared_key]
                key = f'{seed}-{load}-{method}'
                path = chunks_dir / f'{key}.json'
                if not path.exists():
                    chunk_started = time.perf_counter()
                    records = execute_trajectory(
                        cfg, seed, train_seed, load, method, args.frames,
                        weight_paths[train_seed],
                        config_args.warmup, workloads=workloads, tape=tape,
                        device=device, env_factory=env_factory)
                    verification = None
                    if args.frames >= 64:
                        prefix_cfg = copy.deepcopy(cfg)
                        prefix_cfg.sim_frames = 16
                        if seed not in prefix_tapes:
                            prefix_tapes[seed] = build_exogenous_tape(prefix_cfg, 16, seed)
                        prefix_started = time.perf_counter()
                        prefix_records = execute_trajectory(
                            prefix_cfg, seed, train_seed, load, method, 16,
                            weight_paths[train_seed], config_args.warmup,
                            tape=prefix_tapes[seed], device=device,
                            env_factory=env_factory)
                        mismatches = compare_scientific(
                            records[:16], prefix_records)
                        if mismatches:
                            raise RuntimeError(
                                f'16-frame prefix mismatch for {key}: '
                                f'{mismatches[:3]}')
                        verification = {
                            'frames': 16,
                            'match': True,
                            'seconds': time.perf_counter() - prefix_started,
                            'sha256': scientific_hash(records[:16]),
                            'independent_sha256': scientific_hash(prefix_records),
                            'mismatches': [],
                            'frames_evidence': scientific_record(prefix_records),
                        }
                    chunk = _make_chunk(
                        args, identity_sha, seed, train_seed, load, method,
                        records, time.perf_counter() - chunk_started, verification)
                    atomic_json(path, chunk)
                chunk = load_chunk(path, identity_sha, args.frames, key,
                                   expected_hashes=hashes, train_seed=train_seed)
                chunks.append(chunk)
                running.update({'complete_chunks': len(chunks),
                                'last_key': key})
                atomic_json(manifest_path, running)
            _complete_output(args.output, identity, chunks, running,
                             adjustments, args, started_all)
        except Exception as error:
            failure = dict(running)
            failure.update({'status': 'failed', 'error': str(error),
                            'failed_unix': time.time()})
            try:
                atomic_json(args.output / 'manifest.json', failure)
            finally:
                (args.output / 'complete.json').unlink(missing_ok=True)
            raise
    print(f'{len(chunks)} trajectory chunks complete in {args.output}')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--seed', type=int, default=101)
    parser.add_argument('--train-seed', type=int, default=7101)
    parser.add_argument('--load', choices=('default', 'high', 'step'), default='high')
    parser.add_argument('--frames', type=int, default=2)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--mode', choices=('trajectory', 'paired', 'ranking'), default='trajectory')
    parser.add_argument('--frame', type=int, help='static mode: one zero-based frame')
    parser.add_argument('--all-seeds', action='store_true')
    parser.add_argument('--all-loads', action='store_true')
    parser.add_argument('--manifest', type=Path, default=Path(
        'results/solver_objective_diagnostics_20261202/static/manifest.json'))
    args = parser.parse_args(argv)
    if args.frames < 1:
        parser.error('frames must be positive')
    if args.mode != 'trajectory':
        resolved = resolve_dnn_device(args.device)
        manifest = json.loads(args.manifest.read_text())
        return static_export(args, manifest, str(resolved))
    return run(args)


if __name__ == '__main__':
    main()
