"""Paired oracle audit for the current-task-size DNN input.

The experiment collects a common state bank under a fixed MTD behaviour
policy, labels sampled states by exhaustive *joint* BS/satellite action
enumeration, trains matched actors with different input masks, and decomposes
candidate error into proposal-support and coordinate-search gaps.

This is intentionally a diagnostic entry point.  The oracle is exact over the
discrete offloading bits under the current coupled resource allocator and G1
scorer; it is not a claim of global continuous-control optimality.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
import csv
from datetime import datetime
import hashlib
import itertools
import json
import math
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('MPLCONFIGDIR', '/tmp/lda-task-input-oracle-mpl')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('NUMEXPR_NUM_THREADS', '1')

import numpy as np
import torch

from config import SystemConfig
from core.agents.baselines import HeuristicAgent
from core.agents.heuristic_actions import baseline_actions
from core.agents.lda_agent import LDAAgent
from core.env import SAGINEnvironment
from core.models.dnn_model import FocalLoss, OffloadingActor, get_input_vector
from core.models.tcopq import check_local_feasibility, generate_candidates
from utils.reproducibility import set_seed


INPUT_VARIANTS = ('full_l', 'no_raw_l', 'no_l_info')
DEFAULT_TRAIN_SEEDS = (42, 123, 456, 789)
DEFAULT_EVAL_SEEDS = (1000, 2003, 3141, 6283)
DEFAULT_POLICY_SEEDS = (42, 123, 456, 789)
DEFAULT_TOP_K = (1, 2, 4, 8, 16, 32, 64)


def configuration(i_count=3, j_count=4, hidden_dim=640, device='cpu'):
    cfg = SystemConfig()
    cfg.I = int(i_count)
    cfg.J = int(j_count)
    cfg.hidden_dim = int(hidden_dim)
    cfg.dnn_device = str(device)
    cfg.resource_solver = 'coupled'
    cfg.old_bs_policy = 'legacy'
    cfg.include_baseline_candidates = True
    cfg.audit_baseline_candidates = True
    cfg._update_bandwidth_params()
    return cfg


def state_block_slices(i_count, j_count):
    """Return the frozen block layout used by ``get_input_vector``."""
    n = i_count * j_count
    return {
        'L_t': slice(0, n),
        'Q_bs': slice(n, 2 * n),
        'Q_sat': slice(2 * n, 3 * n),
        'E_BS': slice(3 * n, 3 * n + i_count),
        'T_left': slice(3 * n + i_count, 3 * n + 2 * i_count),
        'R_BS': slice(3 * n + 2 * i_count, 4 * n + 2 * i_count),
        'R_LEOS': slice(4 * n + 2 * i_count, 5 * n + 2 * i_count),
        'sat_available': slice(5 * n + 2 * i_count,
                               6 * n + 2 * i_count),
    }


def mask_states(states, variant, i_count, j_count):
    if variant not in INPUT_VARIANTS:
        raise ValueError(f'unknown input variant: {variant}')
    masked = np.asarray(states, dtype=np.float32).copy()
    blocks = state_block_slices(i_count, j_count)
    expected = 6 * i_count * j_count + 2 * i_count
    if masked.shape[-1] != expected:
        raise ValueError(
            f'state width {masked.shape[-1]} does not match {expected}')
    if variant in ('no_raw_l', 'no_l_info'):
        masked[..., blocks['L_t']] = 0.0
    if variant == 'no_l_info':
        masked[..., blocks['sat_available']] = 0.0
    return masked


def action_codes(actions):
    actions = np.asarray(actions, dtype=np.uint64)
    if actions.ndim < 2:
        raise ValueError('actions must have a candidate dimension')
    flat = actions.reshape(actions.shape[0], -1)
    if flat.shape[1] > 63:
        raise ValueError('action code supports at most 63 bits')
    weights = np.left_shift(
        np.uint64(1), np.arange(flat.shape[1], dtype=np.uint64))
    return np.sum(flat * weights[None, :], axis=1, dtype=np.uint64)


def action_code(action):
    return int(action_codes(np.asarray(action)[None, ...])[0])


def canonical_offload_action(action, local):
    """Zero physically irrelevant offloading bits for local tasks."""
    action = np.asarray(action, dtype=int)
    local = np.asarray(local, dtype=int)
    if action.shape != local.shape:
        raise ValueError('action and local mask must have the same shape')
    return np.where(local == 0, action, 0).astype(int)


def decode_codes(codes, shape):
    codes = np.asarray(codes, dtype=np.uint64).reshape(-1)
    n_bits = int(np.prod(shape))
    if n_bits > 63:
        raise ValueError('action code supports at most 63 bits')
    bit_positions = np.arange(n_bits, dtype=np.uint64)
    flat = ((codes[:, None] >> bit_positions[None, :]) & 1).astype(int)
    return flat.reshape((len(codes),) + tuple(shape))


def enumerate_joint_actions(local, max_bits=12):
    """Enumerate all joint BS/satellite assignments for non-local tasks."""
    local = np.asarray(local, dtype=int)
    offload = np.flatnonzero(local.reshape(-1) == 0)
    if len(offload) > max_bits:
        raise ValueError(
            f'joint oracle requested for {len(offload)} bits; '
            f'limit is {max_bits}')
    assignments = np.arange(1 << len(offload), dtype=np.uint64)
    flat = np.zeros((len(assignments), local.size), dtype=int)
    if len(offload):
        bits = ((assignments[:, None]
                 >> np.arange(len(offload), dtype=np.uint64)[None, :])
                & 1).astype(int)
        flat[:, offload] = bits
    actions = flat.reshape((len(assignments),) + local.shape)
    return actions, action_codes(actions)


def make_workloads(cfg, frames, seed):
    rng = np.random.RandomState(seed)
    return np.maximum(
        0.0,
        cfg.L_mean + rng.normal(
            0.0, cfg.L_std, (frames, cfg.I, cfg.J)),
    )


def score_actions(evaluator, env, workload, r_bs, r_sat, t_prop,
                  local, actions):
    cache = {}
    evaluator._evaluate_joint_candidates(
        env, workload, r_bs, r_sat, t_prop, local, actions,
        solution_cache=cache,
    )
    codes = action_codes(actions)
    scores = np.empty(len(actions), dtype=float)
    solutions = {}
    for index, (code, action) in enumerate(zip(codes, actions)):
        key = np.asarray(action, dtype=np.int8).tobytes()
        solution = cache[key]
        scores[index] = float(solution['G1'])
        solutions[int(code)] = solution
    return codes, scores, solutions


def collect_seed(cfg, seed, frames, sample_every, max_oracle_bits):
    """Collect paired decision states under a common MTD trajectory."""
    if frames < 1 or sample_every < 1:
        raise ValueError('frames and sample_every must be positive')
    workloads = make_workloads(cfg, frames, seed)
    np.random.seed(seed)
    env = SAGINEnvironment(cfg)
    evaluator = HeuristicAgent(cfg)
    n_bits = cfg.I * cfg.J
    score_width = 1 << n_bits

    records = defaultdict(list)
    oracle_seconds = 0.0
    for frame in range(frames):
        r_bs, r_sat, t_prop = env.generate_channel_states()
        workload = workloads[frame]
        local = check_local_feasibility(
            workload, np.full((cfg.I, cfg.J), cfg.f_max_UE), cfg)
        cob, mtd = baseline_actions(local, workload, r_sat)
        # Baseline helpers use b=1 for some local tasks.  The evaluator ignores
        # those bits, while the exhaustive oracle deliberately stores the
        # canonical b=0 representation.  Canonicalize before looking the
        # behaviour action up in the oracle cache.
        cob = canonical_offload_action(cob, local)
        mtd = canonical_offload_action(mtd, local)
        env.prepare_frame()

        if frame % sample_every == 0:
            state = get_input_vector(
                workload, env.Q_bs, env.Q_sat, env.E_BS,
                env.T_BS_left_prev, r_bs, r_sat,
                T_prop=t_prop, tau=cfg.tau,
            )[0].numpy()
            actions, _ = enumerate_joint_actions(
                local, max_bits=max_oracle_bits)
            started = time.monotonic()
            codes, scores, solutions = score_actions(
                evaluator, env, workload, r_bs, r_sat, t_prop,
                local, actions)
            oracle_seconds += time.monotonic() - started
            score_grid = np.full(score_width, np.nan, dtype=float)
            score_grid[codes.astype(int)] = scores
            oracle_score = float(np.min(scores))
            tolerance = 1e-9 * max(1.0, abs(oracle_score))
            oracle_codes = codes[scores <= oracle_score + tolerance]
            label_code = int(np.min(oracle_codes))

            records['states'].append(state)
            records['local'].append(local.astype(np.int8))
            records['labels'].append(
                decode_codes([label_code], local.shape)[0].astype(np.int8))
            records['score_grid'].append(score_grid)
            records['frames'].append(frame)
            records['cob_codes'].append(action_code(cob))
            records['mtd_codes'].append(action_code(mtd))
            behaviour_action = solutions[action_code(mtd)]
        else:
            _, _, solutions = score_actions(
                evaluator, env, workload, r_bs, r_sat, t_prop,
                local, np.asarray([mtd], dtype=int))
            behaviour_action = solutions[action_code(mtd)]

        env.step(behaviour_action, workload)

    output = {key: np.asarray(value) for key, value in records.items()}
    output['environment_seed'] = np.asarray(seed)
    output['oracle_seconds'] = np.asarray(oracle_seconds)
    output['scenario_hash'] = np.asarray(
        hashlib.sha256(np.ascontiguousarray(workloads).view(np.uint8)).hexdigest())
    return output


def collect_seed_worker(task):
    (i_count, j_count, hidden_dim, seed, frames, sample_every,
     max_oracle_bits, torch_threads) = task
    torch.set_num_threads(torch_threads)
    cfg = configuration(i_count, j_count, hidden_dim, 'cpu')
    started = time.monotonic()
    bank = collect_seed(
        cfg, seed, frames, sample_every, max_oracle_bits)
    return seed, bank, time.monotonic() - started


def save_seed_bank(path, bank):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('wb') as output:
        np.savez_compressed(output, **bank)
        output.flush()
        os.fsync(output.fileno())
    os.replace(temporary, path)


def load_seed_bank(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def concatenate_banks(banks):
    keys = ('states', 'local', 'labels', 'score_grid', 'frames',
            'cob_codes', 'mtd_codes')
    output = {key: np.concatenate([bank[key] for bank in banks], axis=0)
              for key in keys}
    output['environment_seeds'] = np.concatenate([
        np.full(len(bank['states']), int(bank['environment_seed']))
        for bank in banks
    ])
    return output


def matched_initial_states(cfg, policy_seed):
    set_seed(policy_seed, use_cuda=str(cfg.dnn_device).startswith('cuda'))
    actors = [OffloadingActor(
        cfg.J, num_bs=cfg.I, hidden_dim=cfg.hidden_dim)
        for _ in range(cfg.I)]
    return [copy.deepcopy(actor.state_dict()) for actor in actors]


def train_variant(cfg, variant, initial_states, train_bank, policy_seed,
                  epochs, batch_size, device):
    x = mask_states(train_bank['states'], variant, cfg.I, cfg.J)
    y = np.asarray(train_bank['labels'], dtype=np.float32)
    masks = (np.asarray(train_bank['local']) == 0).astype(np.float32)
    actors, losses = [], []
    criterion = FocalLoss(alpha=cfg.focal_alpha, gamma=cfg.focal_gamma)

    for node in range(cfg.I):
        actor = OffloadingActor(
            cfg.J, num_bs=cfg.I, hidden_dim=cfg.hidden_dim).to(device)
        actor.load_state_dict(initial_states[node])
        optimizer = torch.optim.Adam(actor.parameters(), lr=cfg.lr)
        node_losses = []
        for epoch in range(epochs):
            rng = np.random.RandomState(
                int(policy_seed) + 100003 * node + 7919 * epoch)
            order = rng.permutation(len(x))
            for start in range(0, len(order), batch_size):
                indices = order[start:start + batch_size]
                xb = torch.as_tensor(
                    x[indices], dtype=torch.float32, device=device)
                yb = torch.as_tensor(
                    y[indices, node], dtype=torch.float32, device=device)
                mb = torch.as_tensor(
                    masks[indices, node], dtype=torch.float32, device=device)
                if mb.sum().item() == 0:
                    continue
                actor.train()
                optimizer.zero_grad()
                loss = criterion(actor(xb), yb, mask=mb)
                loss.backward()
                optimizer.step()
                node_losses.append(float(loss.item()))
        actors.append(actor)
        losses.append(node_losses)
    return actors, losses


def infer_probabilities(actors, states, variant, cfg, device,
                        batch_size=256):
    x = mask_states(states, variant, cfg.I, cfg.J)
    probabilities = np.zeros((len(x), cfg.I, cfg.J), dtype=float)
    for node, actor in enumerate(actors):
        actor.eval()
        chunks = []
        with torch.no_grad():
            for start in range(0, len(x), batch_size):
                xb = torch.as_tensor(
                    x[start:start + batch_size],
                    dtype=torch.float32, device=device)
                chunks.append(torch.sigmoid(actor(xb)).cpu().numpy())
        probabilities[:, node] = np.concatenate(chunks, axis=0)
    return probabilities


def codes_from_candidates(candidates):
    if not candidates:
        return np.empty(0, dtype=np.uint64)
    return np.unique(action_codes(np.asarray(candidates, dtype=int)))


def tcopq_sets(probability, local, score_grid, delta, rounds,
               cob_code, mtd_code):
    per_node = [generate_candidates(probability[node], delta, local[node])
                for node in range(local.shape[0])]
    support = [np.stack([item[1] for item in combination])
               for combination in itertools.product(*per_node)]
    support_codes = codes_from_candidates(support)

    current = np.stack([items[0][1] for items in per_node])
    visited = []
    best_score = None
    for _ in range(rounds):
        proposals = LDAAgent._coordinate_proposals(current, per_node)
        proposal_codes = action_codes(np.asarray(proposals, dtype=int))
        visited.extend(proposals)
        proposal_scores = score_grid[proposal_codes.astype(int)]
        best_index = int(np.nanargmin(proposal_scores))
        round_score = float(proposal_scores[best_index])
        if best_score is not None and round_score >= best_score - 1e-12:
            break
        best_score = round_score
        current = np.asarray(proposals[best_index], dtype=int)
    visited_codes = codes_from_candidates(visited)
    production_codes = np.unique(np.concatenate([
        visited_codes,
        np.asarray([cob_code, mtd_code], dtype=np.uint64),
    ]))
    return support_codes, visited_codes, production_codes


def joint_log_probabilities(probability, actions, local):
    probability = np.clip(np.asarray(probability, dtype=float), 1e-9, 1 - 1e-9)
    actions = np.asarray(actions, dtype=float)
    mask = (np.asarray(local) == 0).astype(float)
    log_p = (actions * np.log(probability)[None, ...]
             + (1.0 - actions) * np.log1p(-probability)[None, ...])
    return np.sum(log_p * mask[None, ...], axis=(1, 2))


def candidate_metrics(prefix, candidate_codes, score_grid, oracle_score,
                      oracle_codes, epsilon_limit, nonlocal_mask):
    codes = np.unique(np.asarray(candidate_codes, dtype=np.uint64))
    scores = score_grid[codes.astype(int)]
    finite = np.isfinite(scores)
    codes, scores = codes[finite], scores[finite]
    if not len(codes):
        raise ValueError(f'{prefix} contains no valid candidates')
    best = float(np.min(scores))
    gap = max(0.0, best - oracle_score)
    oracle_set = {int(code) for code in oracle_codes}
    hit = any(int(code) in oracle_set for code in codes)
    epsilon_hit = bool(np.any(scores <= epsilon_limit))

    mask_code = 0
    for index, enabled in enumerate(nonlocal_mask.reshape(-1)):
        if enabled:
            mask_code |= 1 << index
    hamming = min(
        ((int(code) ^ int(oracle)) & mask_code).bit_count()
        for code in codes for oracle in oracle_codes
    )
    return {
        f'{prefix}_count': int(len(codes)),
        f'{prefix}_hit': int(hit),
        f'{prefix}_omission': int(not hit),
        f'{prefix}_epsilon_hit': int(epsilon_hit),
        f'{prefix}_gap_abs': gap,
        f'{prefix}_gap_rel': gap / max(1.0, abs(oracle_score)),
        f'{prefix}_min_hamming': int(hamming),
        f'{prefix}_best_score': best,
    }


def audit_state(probability, local, score_grid, cob_code, mtd_code,
                top_k, delta, rounds, epsilon_rel):
    valid_codes = np.flatnonzero(np.isfinite(score_grid)).astype(np.uint64)
    valid_scores = score_grid[valid_codes.astype(int)]
    oracle_score = float(np.min(valid_scores))
    tie_tolerance = 1e-9 * max(1.0, abs(oracle_score))
    oracle_codes = valid_codes[valid_scores <= oracle_score + tie_tolerance]
    epsilon_limit = oracle_score + max(
        1e-9, epsilon_rel * max(1.0, abs(oracle_score)))
    actions = decode_codes(valid_codes, local.shape)
    log_prob = joint_log_probabilities(probability, actions, local)
    order = np.argsort(-log_prob, kind='mergesort')
    ranked_codes = valid_codes[order]
    oracle_set = {int(code) for code in oracle_codes}
    oracle_rank = next(
        index + 1 for index, code in enumerate(ranked_codes)
        if int(code) in oracle_set)

    base = np.where(local == 0, probability >= 0.5, 0).astype(int)
    support, visited, production = tcopq_sets(
        probability, local, score_grid, delta, rounds,
        cob_code, mtd_code)
    result = {
        'oracle_score': oracle_score,
        'oracle_tie_count': int(len(oracle_codes)),
        'valid_action_count': int(len(valid_codes)),
        'oracle_rank': int(oracle_rank),
        'oracle_rank_percentile': oracle_rank / len(valid_codes),
    }
    result.update(candidate_metrics(
        'base', [action_code(base)], score_grid, oracle_score,
        oracle_codes, epsilon_limit, local == 0))
    result.update(candidate_metrics(
        'support', support, score_grid, oracle_score,
        oracle_codes, epsilon_limit, local == 0))
    result.update(candidate_metrics(
        'visited', visited, score_grid, oracle_score,
        oracle_codes, epsilon_limit, local == 0))
    result.update(candidate_metrics(
        'production', production, score_grid, oracle_score,
        oracle_codes, epsilon_limit, local == 0))
    for k in top_k:
        result.update(candidate_metrics(
            f'top{k}', ranked_codes[:min(k, len(ranked_codes))],
            score_grid, oracle_score, oracle_codes,
            epsilon_limit, local == 0))
    result['joint_search_gap_abs'] = max(
        0.0, result['visited_best_score'] - result['support_best_score'])
    result['candidate_expansion_gain_abs'] = max(
        0.0, result['base_best_score'] - result['visited_best_score'])
    result['baseline_guard_gain_abs'] = max(
        0.0, result['visited_best_score'] - result['production_best_score'])
    return result


def write_csv(path, rows):
    if not rows:
        return
    fields = list(rows[0])
    with path.open('w', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def mean_numeric_rows(rows, group_fields, count_field='n_rows'):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[field] for field in group_fields)].append(row)
    output = []
    identifiers = {'frame', 'policy_seed', 'environment_seed', 'n_states',
                   'n_policy_seeds', 'n_environment_seeds', 'n_rows'}
    for key, group in sorted(groups.items()):
        record = dict(zip(group_fields, key))
        for field in group[0]:
            if field in group_fields or field in identifiers:
                continue
            values = [item[field] for item in group]
            if all(isinstance(value, (int, float, np.integer, np.floating))
                   for value in values):
                record[field] = float(np.mean(values))
        record[count_field] = len(group)
        output.append(record)
    return output


def source_files():
    sources = [Path(__file__), ROOT / 'config.py', ROOT / 'main.py']
    sources += list((ROOT / 'core').rglob('*.py'))
    sources += list((ROOT / 'utils').rglob('*.py'))
    return sorted(set(path.resolve() for path in sources))


def source_hashes(sources=None):
    sources = source_files() if sources is None else sources
    return {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sources
    }


def write_source_snapshot(directory, sources=None):
    sources = source_files() if sources is None else sources
    with zipfile.ZipFile(directory / 'source.zip', 'w',
                        zipfile.ZIP_DEFLATED) as archive:
        for path in sources:
            archive.write(path, str(path.relative_to(ROOT)))


def manifest_arguments(args):
    """Return stable experiment arguments, excluding directory controls."""
    return {
        key: value for key, value in vars(args).items()
        if key not in ('results_dir', 'resume')
    }


def git_metadata():
    commit = subprocess.run(
        ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True,
        capture_output=True, check=True).stdout.strip()
    dirty = bool(subprocess.run(
        ['git', 'status', '--porcelain'], cwd=ROOT, text=True,
        capture_output=True, check=True).stdout.strip())
    return commit, dirty


def run(args):
    device = torch.device(args.device)
    torch.set_num_threads(args.torch_threads)
    cfg = configuration(
        args.i_count, args.j_count, args.hidden_dim, args.device)
    all_seeds = list(args.train_env_seeds) + list(args.eval_env_seeds)
    if set(args.train_env_seeds) & set(args.eval_env_seeds):
        raise ValueError('training and evaluation environment seeds must differ')
    if len(set(all_seeds)) != len(all_seeds):
        raise ValueError('environment seeds must be unique')

    directory = (
        args.resume.resolve() if args.resume else
        args.results_dir.resolve() if args.results_dir else
        ROOT / 'results' / 'task_input_oracle' /
        datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    )
    sources = source_files()
    hashes = source_hashes(sources)
    expected_arguments = manifest_arguments(args)
    if args.resume:
        manifest_path = directory / 'manifest.json'
        if not manifest_path.is_file():
            raise ValueError(f'resume manifest does not exist: {manifest_path}')
        manifest = json.loads(manifest_path.read_text())
        if manifest.get('schema_version') != 2:
            raise ValueError('resume requires a schema_version=2 run')
        if manifest.get('arguments') != expected_arguments:
            raise ValueError('resume arguments differ from the original run')
        if manifest.get('input_variants') != list(INPUT_VARIANTS):
            raise ValueError('resume input variants differ from the original run')
        if manifest.get('source_hashes') != hashes:
            raise ValueError('resume source files differ from the original run')
    else:
        directory.mkdir(parents=True, exist_ok=False)
        commit, dirty = git_metadata()
        write_source_snapshot(directory, sources)
        manifest = {
            'schema_version': 2,
            'arguments': expected_arguments,
            'input_variants': list(INPUT_VARIANTS),
            'git_commit': commit,
            'git_worktree_dirty': dirty,
            'source_hashes': hashes,
            'oracle_scope': (
                'Exact joint BS/satellite bits under current coupled '
                'allocator/G1; not a continuous-control global optimum.'),
        }
        (directory / 'manifest.json').write_text(json.dumps(
            manifest, indent=2, default=str))
    print(directory, flush=True)

    banks = {}
    tasks = []
    for seed in all_seeds:
        bank_path = directory / f'state_bank_env{seed}.npz'
        if args.resume and bank_path.is_file():
            bank = load_seed_bank(bank_path)
            if int(bank['environment_seed']) != seed:
                raise ValueError(
                    f'{bank_path} contains the wrong environment seed')
            banks[seed] = bank
        else:
            tasks.append(
                (args.i_count, args.j_count, args.hidden_dim, seed, args.frames,
                 args.sample_every, args.max_oracle_bits,
                 args.torch_threads))
    print(f'Reusing {len(banks)} completed environment seeds.', flush=True)
    print(
        f'Collecting {len(tasks)} environment seeds with '
        f'{min(args.workers, len(tasks)) if tasks else 0} workers ...',
        flush=True)
    failures = []
    if tasks:
        with ProcessPoolExecutor(
                max_workers=min(args.workers, len(tasks)),
                mp_context=multiprocessing.get_context('spawn')) as pool:
            pending = {pool.submit(collect_seed_worker, task): task[3]
                       for task in tasks}
            for future in as_completed(pending):
                seed = pending[future]
                try:
                    returned_seed, bank, wall_seconds = future.result()
                    if returned_seed != seed:
                        raise RuntimeError('collector returned the wrong seed')
                    path = directory / f'state_bank_env{seed}.npz'
                    save_seed_bank(path, bank)
                    banks[seed] = bank
                    print(
                        f'  env={seed} states={len(bank["states"])} '
                        f'oracle_seconds={float(bank["oracle_seconds"]):.3f} '
                        f'wall_seconds={wall_seconds:.3f}', flush=True)
                except Exception as exc:
                    failures.append((seed, repr(exc)))
                    print(f'  env={seed} FAILED: {exc!r}', flush=True)
    if failures:
        raise RuntimeError(
            'environment collection failed: ' + ', '.join(
                f'env={seed}: {error}' for seed, error in failures))

    train_bank = concatenate_banks([banks[seed]
                                    for seed in args.train_env_seeds])
    eval_bank = concatenate_banks([banks[seed]
                                   for seed in args.eval_env_seeds])
    rows, training_summary = [], []
    for policy_seed in args.policy_seeds:
        print(f'Training matched models, policy seed {policy_seed} ...',
              flush=True)
        initial_states = matched_initial_states(cfg, policy_seed)
        for variant in INPUT_VARIANTS:
            started = time.monotonic()
            actors, losses = train_variant(
                cfg, variant, initial_states, train_bank, policy_seed,
                args.epochs, args.batch_size, device)
            probabilities = infer_probabilities(
                actors, eval_bank['states'], variant, cfg, device)
            final_losses = [
                float(np.mean(node_losses[-max(1, args.loss_tail):]))
                if node_losses else None for node_losses in losses]
            training_summary.append({
                'policy_seed': policy_seed,
                'variant': variant,
                'seconds': time.monotonic() - started,
                'updates_by_bs': [len(values) for values in losses],
                'final_loss_by_bs': final_losses,
            })
            torch.save(
                {'variant': variant, 'policy_seed': policy_seed,
                 'state_dicts': [actor.state_dict() for actor in actors]},
                directory / f'model_{variant}_policy{policy_seed}.pt')

            for index in range(len(eval_bank['states'])):
                audit = audit_state(
                    probabilities[index], eval_bank['local'][index],
                    eval_bank['score_grid'][index],
                    int(eval_bank['cob_codes'][index]),
                    int(eval_bank['mtd_codes'][index]),
                    args.top_k, args.delta, args.coordinate_rounds,
                    args.epsilon_rel)
                rows.append({
                    'variant': variant,
                    'policy_seed': policy_seed,
                    'environment_seed': int(
                        eval_bank['environment_seeds'][index]),
                    'frame': int(eval_bank['frames'][index]),
                    **audit,
                })
            write_csv(directory / 'per_state.csv', rows)

    per_policy_environment = mean_numeric_rows(
        rows, ('variant', 'policy_seed', 'environment_seed'), 'n_states')
    per_environment = mean_numeric_rows(
        per_policy_environment, ('variant', 'environment_seed'),
        'n_policy_seeds')
    aggregate = mean_numeric_rows(
        per_environment, ('variant',), 'n_environment_seeds')
    write_csv(directory / 'per_policy_environment.csv', per_policy_environment)
    write_csv(directory / 'per_environment.csv', per_environment)
    write_csv(directory / 'summary.csv', aggregate)
    (directory / 'summary.json').write_text(json.dumps({
        'training': training_summary,
        'aggregate': aggregate,
        'per_environment': per_environment,
        'interpretation': (
            'Frames are averaged within policy/environment cells; policy '
            'seeds are nested within environment seeds.'),
    }, indent=2))
    print(f'Complete: {directory}', flush=True)
    return directory


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frames', type=int, default=512)
    parser.add_argument('--sample-every', type=int, default=8)
    parser.add_argument('--train-env-seeds', nargs='+', type=int,
                        default=list(DEFAULT_TRAIN_SEEDS))
    parser.add_argument('--eval-env-seeds', nargs='+', type=int,
                        default=list(DEFAULT_EVAL_SEEDS))
    parser.add_argument('--policy-seeds', nargs='+', type=int,
                        default=list(DEFAULT_POLICY_SEEDS))
    parser.add_argument('--top-k', nargs='+', type=int,
                        default=list(DEFAULT_TOP_K))
    parser.add_argument('--i-count', type=int, default=3)
    parser.add_argument('--j-count', type=int, default=4)
    parser.add_argument('--hidden-dim', type=int, default=640)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--loss-tail', type=int, default=20)
    parser.add_argument('--delta', type=float, default=0.5)
    parser.add_argument('--coordinate-rounds', type=int, default=3)
    parser.add_argument('--epsilon-rel', type=float, default=0.01)
    parser.add_argument('--max-oracle-bits', type=int, default=12)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--torch-threads', type=int, default=1)
    parser.add_argument('--workers', type=int, default=8)
    directory_group = parser.add_mutually_exclusive_group()
    directory_group.add_argument('--results-dir', type=Path)
    directory_group.add_argument(
        '--resume', type=Path,
        help='resume a schema-v2 run with identical arguments and sources')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args(argv)
    if args.smoke:
        args.frames = 8
        args.sample_every = 2
        args.train_env_seeds = [42]
        args.eval_env_seeds = [123]
        args.policy_seeds = [42]
        args.top_k = [1, 2, 4]
        args.i_count = 1
        args.j_count = 2
        args.hidden_dim = 32
        args.epochs = 2
        args.batch_size = 4
        args.max_oracle_bits = 2
        args.workers = 2
    if args.frames < 1 or args.sample_every < 1:
        parser.error('frames and sample-every must be positive')
    if args.epochs < 1 or args.batch_size < 1 or args.workers < 1:
        parser.error('epochs, batch-size, and workers must be positive')
    if args.i_count * args.j_count > args.max_oracle_bits:
        parser.error('I*J must not exceed max-oracle-bits')
    if any(k < 1 for k in args.top_k):
        parser.error('top-k values must be positive')
    if not 0 <= args.delta <= 0.5:
        parser.error('delta must be in [0, 0.5]')
    return args


def main(argv=None):
    return run(parse_args(argv))


if __name__ == '__main__':
    main()
