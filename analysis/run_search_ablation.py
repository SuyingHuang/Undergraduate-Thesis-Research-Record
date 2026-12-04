"""CPU pilot CLI for the search-mechanism ablation (A/A0/B/C).

Outputs a manifest, per-run summaries, per-frame JSONL, per-state NPZ traces,
pretraining metadata and a CSV suitable for aggregation.  No production file or
old result directory is written.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('MPLCONFIGDIR', '/tmp/lda-search-ablation-mpl')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')

import numpy as np
import torch

from analysis.search_ablation import (
    AAgent, BAgent, CAgent, OracleScorer, array_hash, local_decisions,
    parameter_summary, pretrain_a, tcopq_cap,
)
from config import SystemConfig
from core.agents.baselines import MTDAgent
from core.env import SAGINEnvironment
from utils.reproducibility import set_seed

DEFAULT_OUTPUT = Path('/tmp/search_ablation_pilot')
METHODS = ('A', 'A0', 'B', 'C')


def json_default(value):
    return value.item() if hasattr(value, 'item') else str(value)


def load_profile(cfg, frames, seed, profile):
    rng = np.random.RandomState(seed)
    mean = np.full(frames, float(cfg.L_mean))
    if profile == 'high':
        mean *= 1.5
    elif profile == 'step':
        mean[frames // 2:] *= 1.5
    elif profile != 'default':
        raise ValueError(f'unknown load profile: {profile}')
    values = mean[:, None, None] + rng.normal(0.0, cfg.L_std, (frames, cfg.I, cfg.J))
    return np.maximum(0.0, values)


def build_config(args, budget):
    cfg = SystemConfig()
    cfg.I, cfg.J, cfg.hidden_dim = args.i, args.j, args.hidden_dim
    cfg.dnn_device = args.device
    cfg.resource_solver = 'coupled'
    cfg.old_bs_policy = 'legacy'
    cfg.include_baseline_candidates = True
    cfg.audit_baseline_candidates = True
    cfg.coordinate_search_rounds = args.rounds
    cfg.climb_max_passes = args.climb_passes
    cfg.batch_size, cfg.memory_capacity, cfg.train_interval = 4, 16, 1
    cfg.sim_frames = args.frames
    cfg.eval_budget = budget
    cfg.search_seed = args.search_seed
    cfg.progress_log_interval = cfg.agent_log_interval = args.frames + 1
    cfg.objective_log_interval = cfg.anomaly_snapshot_interval = args.frames + 1
    cfg._update_bandwidth_params()
    return cfg


def make_agent(method, cfg, pretrain_path, online_training=None):
    cfg = copy.deepcopy(cfg)
    cfg.search_pretrain_path = str(pretrain_path) if pretrain_path else None
    cfg.online_training_enabled = (method == 'A' if online_training is None
                                   else bool(online_training))
    cls = {'A': AAgent, 'A0': AAgent, 'B': BAgent, 'C': CAgent}[method]
    return cls(cfg)


def make_env(cfg, seed):
    saved = np.random.get_state()
    np.random.seed(seed)
    env = SAGINEnvironment(cfg)
    np.random.set_state(saved)
    return env


def sync(device):
    if str(device).startswith('cuda') and torch.cuda.is_available():
        torch.cuda.synchronize()


def rotate(items, index):
    """Rotate a method order without changing the configured membership."""
    items = list(items)
    if not items:
        return items
    shift = int(index) % len(items)
    return items[shift:] + items[:shift]


def hash_arrays(*arrays):
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(array_hash(np.asarray(array, dtype=np.float64)).encode())
    return digest.hexdigest()


def exogenous_hash(L_t, R_bs, R_sat, T_prop):
    return hash_arrays(L_t, R_bs, R_sat, T_prop)


def state_summary(env):
    digest = hashlib.sha256()
    fields = {
        'Q_bs': env.Q_bs, 'Q_sat': env.Q_sat, 'E_BS': env.E_BS,
        'T_BS_left_prev': env.T_BS_left_prev,
        'L_BS_left_prev_vec': env.L_BS_left_prev_vec,
        'old_bs_backlog_age': env.old_bs_backlog_age,
        'old_bs_previous_shares': env.old_bs_previous_shares,
    }
    for name, value in fields.items():
        digest.update(name.encode())
        digest.update(array_hash(np.asarray(value, dtype=np.float64)).encode())
    for index, leftover in enumerate(env.sat_ledger):
        digest.update(f'sat_ledger_{index}'.encode())
        digest.update(array_hash(np.asarray(leftover, dtype=np.float64)).encode())
    return {
        'hash': digest.hexdigest(), 'frame_count': int(env.frame_count),
        'Q_bs_mean_mbit': float(np.mean(env.Q_bs) / 1e6),
        'Q_sat_mean_mbit': float(np.mean(env.Q_sat) / 1e6),
        'E_BS_max_j': float(np.max(env.E_BS)),
    }


def build_exogenous_tape(cfg, frames, environment_seed):
    """Pre-generate the measured channel stream before any agent exists."""
    saved = np.random.get_state()
    try:
        tape_env = make_env(cfg, environment_seed)
        np.random.seed(environment_seed)
        tape = []
        for _ in range(frames):
            rng_state = copy.deepcopy(np.random.get_state())
            R_bs, R_sat, T_prop = tape_env.generate_channel_states()
            tape.append({
                'rng_state': rng_state, 'R_bs': R_bs.copy(),
                'R_sat': R_sat.copy(), 'T_prop': T_prop.copy(),
            })
    finally:
        np.random.set_state(saved)
    return tape


def replay_channel(env, tape_entry):
    """Install one pre-generated channel state, ignoring agent RNG use."""
    np.random.set_state(tape_entry['rng_state'])
    R_bs, R_sat, T_prop = env.generate_channel_states()
    for name, value in (('R_bs', R_bs), ('R_sat', R_sat),
                        ('T_prop', T_prop)):
        if not np.array_equal(value, tape_entry[name]):
            raise RuntimeError(f'pre-generated {name} stream mismatch')
    return R_bs, R_sat, T_prop


def run_one(method, args, budget, environment_seed, policy_seed, load, pretrain_path, oracle):
    cfg = build_config(args, budget)
    workloads = load_profile(cfg, args.frames, environment_seed + 7777, load)
    workload_hash = array_hash(workloads)
    tape = build_exogenous_tape(cfg, args.frames, environment_seed)
    set_seed(policy_seed, use_cuda=(args.device != 'cpu'))
    env = make_env(cfg, environment_seed)
    agent = make_agent(method, cfg, pretrain_path)
    scorer = OracleScorer(cfg) if oracle else None
    channel_hash = hashlib.sha256()
    records, actions_b, actions_l = [], [], []
    online_before = sum(len(x) for x in getattr(agent, 'loss_history_per_bs', []))
    decision_seconds, train_seconds = [], []
    if args.warmup:
        measured_rng = np.random.get_state()
        warm_cfg = build_config(args, budget)
        warm = make_agent(method, warm_cfg, pretrain_path)
        warm_env = make_env(warm_cfg, environment_seed ^ 0x9E3779B9)
        warm_L = load_profile(warm_cfg, args.warmup, environment_seed ^ 0x51ED, load)
        np.random.seed(environment_seed ^ 0x9E3779B9)
        for t in range(args.warmup):
            R_bs, R_sat, T_prop = warm_env.generate_channel_states()
            action = warm.select_action(warm_env, warm_L[t], R_bs, R_sat, T_prop, t=t)
            warm_env.step(action, warm_L[t])
        np.random.set_state(measured_rng)
    observer = None
    stem = f'{method}_{load}_b{budget}_env{environment_seed}'
    if getattr(args, 'observe_tasks', False):
        from analysis.independent_tasks import TaskObserver
        from analysis.task_audit import FrameState
        observer = TaskObserver(f'{stem}_policy{policy_seed}')
    for t in range(args.frames):
        R_bs, R_sat, T_prop = replay_channel(env, tape[t])
        for value in (R_bs, R_sat, T_prop):
            channel_hash.update(array_hash(value).encode())
        L_t = workloads[t]
        sync(args.device)
        started = time.perf_counter()
        action = agent.select_action(env, L_t, R_bs, R_sat, T_prop, t=t)
        sync(args.device)
        decision = time.perf_counter() - started
        oracle_row = None
        if scorer is not None:
            oracle_row = scorer.score(
                env, L_t, R_bs, R_sat, T_prop, local_decisions(cfg, L_t),
                max_bits=args.max_oracle_bits)
        train = 0.0
        if method == 'A':
            sync(args.device)
            before = time.perf_counter()
            agent.train(t)
            sync(args.device)
            train = time.perf_counter() - before
        before = FrameState.capture(env) if observer is not None else None
        env.step(action, L_t)
        if observer is not None:
            observer.observe(before, env, L_t, (R_bs, R_sat, T_prop), action,
                             decision_seconds=decision)
        details = action['details']
        l_mat, b_mat = np.asarray(action['l']), np.asarray(action['b'])
        e_bs = np.asarray(details['e_bs_total'])
        search = action['search_record']
        record = {
            'method': method, 'environment_seed': environment_seed,
            'policy_seed': policy_seed, 'load': load, 'budget': budget,
            'frame': t, 'workload_hash': workload_hash,
            'channel_hash': channel_hash.hexdigest(),
            'exogenous_hash': exogenous_hash(L_t, R_bs, R_sat, T_prop),
            'G1': float(action['G1']),
            'delay_penalty': float(np.mean(details['paoi'])),
            'queue_total_mbit': float(np.mean(env.Q_total) / 1e6),
            'queue_bs_mbit': float(np.mean(env.Q_bs) / 1e6),
            'queue_sat_mbit': float(np.mean(env.Q_sat) / 1e6),
            'e_bs_total_j': float(np.sum(e_bs)),
            'e_bs_max_node_j': float(np.max(e_bs)),
            'e_bs_over_budget_nodes': int(np.sum(e_bs > cfg.E_max_BS * (1 + 1e-9))),
            'e_sat_new_j': float(details['e_sat_new']),
            'e_sat_old_j': float(env.current_e_sat_old),
            'e_queue_max_j': float(np.max(env.E_BS)),
            'local_count': int(np.sum(l_mat == 1)),
            'bs_count': int(np.sum((l_mat == 0) & (b_mat == 1))),
            'sat_count': int(np.sum((l_mat == 0) & (b_mat == 0))),
            'decision_seconds': decision, 'train_seconds': train,
            'timing': search['timing_seconds'], 'search': search,
        }
        if oracle_row is not None:
            record['oracle'] = {
                'best_G1': oracle_row['best_G1'], 'actions': oracle_row['actions'],
                'seconds': oracle_row['seconds'],
                'gap': float(action['G1'] - oracle_row['best_G1']),
                'hit': bool(action['G1'] <= oracle_row['best_G1'] + 1e-9),
            }
        records.append(record)
        actions_b.append(b_mat.copy())
        actions_l.append(l_mat.copy())
        decision_seconds.append(decision)
        train_seconds.append(train)
    online_after = sum(len(x) for x in getattr(agent, 'loss_history_per_bs', []))
    run = summarize(records, cfg, method, load, budget, environment_seed,
                    policy_seed, workload_hash, channel_hash.hexdigest())
    run.update({
        'decision_seconds_total': float(np.sum(decision_seconds)),
        'decision_seconds_mean': float(np.mean(decision_seconds)),
        'decision_seconds_median': float(np.median(decision_seconds)),
        'decision_seconds_p95': float(np.percentile(decision_seconds, 95)),
        'train_seconds_total': float(np.sum(train_seconds)),
        'online_updates': int(online_after - online_before),
        'parameter_summary': getattr(agent, 'parameter_summary', None),
        'pretrain_path': str(pretrain_path) if pretrain_path else None,
        'frames': args.frames,
    })
    if observer is not None:
        observer.write(args.output / 'task-ledgers' / stem, args.frames * cfg.tau)
    run['stem'] = stem
    np.savez_compressed(
        args.output / 'runs' / f'{stem}.npz', b=np.asarray(actions_b),
        l=np.asarray(actions_l), G1=np.asarray([r['G1'] for r in records]),
        delay=np.asarray([r['delay_penalty'] for r in records]),
        decision=np.asarray(decision_seconds),
        oracle=np.asarray([r.get('oracle', {}).get('best_G1', np.nan) for r in records]))
    (args.output / 'runs' / f'{stem}.jsonl').write_text(
        '\n'.join(json.dumps(r, default=json_default) for r in records) + '\n')
    (args.output / 'runs' / f'{stem}.json').write_text(json.dumps(run, indent=2, default=json_default))
    return run


def run_fixed_group(args, budget, load, environment_seed, train_seed,
                    pretrain_path, pretrain_meta, state_offset=0):
    """Replay one independent MTD trajectory; every method sees each snapshot."""
    cfg = build_config(args, budget)
    workloads = load_profile(cfg, args.frames, environment_seed + 7777, load)
    tape = build_exogenous_tape(cfg, args.frames, environment_seed)
    env = make_env(cfg, environment_seed)
    agents, initial_params = {}, {}
    for method in args.methods:
        # A and A0 share the construction seed: A is the frozen, trained
        # actor and A0 is its untrained paired initialization.
        set_seed(args.policy_seed, use_cuda=(args.device != 'cpu'))
        path = pretrain_path if method == 'A' else None
        agents[method] = make_agent(method, cfg, path, online_training=False)
        initial_params[method] = parameter_summary(agents[method])
    behavior = MTDAgent(cfg)
    scorer = OracleScorer(cfg) if args.oracle else None
    rows, batches = [], []
    state_index = state_offset
    for t in range(args.frames):
        R_bs, R_sat, T_prop = replay_channel(env, tape[t])
        L_t = workloads[t]
        env.prepare_frame()
        snapshot = copy.deepcopy(env)
        exogenous = exogenous_hash(L_t, R_bs, R_sat, T_prop)
        state = state_summary(snapshot)
        oracle_row = None
        if scorer is not None:
            oracle_row = scorer.score(
                copy.deepcopy(snapshot), L_t, R_bs, R_sat, T_prop,
                local_decisions(cfg, L_t), max_bits=args.max_oracle_bits)
        state_index += 1
        for method in rotate(args.methods, t):
            shared = copy.deepcopy(snapshot)
            agent = agents[method]
            before = parameter_summary(agent)
            sync(args.device)
            started = time.perf_counter()
            action = agent.select_action(
                shared, L_t, R_bs, R_sat, T_prop, t=t)
            sync(args.device)
            seconds = time.perf_counter() - started
            after = parameter_summary(agent)
            if before is not None and before['hash'] != after['hash']:
                raise RuntimeError(f'{method} weights changed in frozen replay')
            search = action['search_record']
            events = search['events']
            row = {
                'method': method, 'environment_seed': environment_seed,
                'train_seed': train_seed, 'policy_seed': args.policy_seed,
                'load': load, 'budget': budget, 'frame': t,
                'state_index': state_index, 'state_hash': state['hash'],
                'state': state, 'exogenous_hash': exogenous,
                'workload_hash': array_hash(L_t),
                'channel_hash': hash_arrays(R_bs, R_sat, T_prop),
                'G1': float(action['G1']),
                'initial_G1': float(search['initial_G1']),
                'final_G1': float(action['G1']),
                'oracle_G1': (float(oracle_row['best_G1'])
                              if oracle_row is not None else None),
                'oracle_gap': (float(action['G1'] - oracle_row['best_G1'])
                               if oracle_row is not None else None),
                'oracle_actions': (int(oracle_row['actions'])
                                   if oracle_row is not None else None),
                'oracle_seconds': (float(oracle_row['seconds'])
                                   if oracle_row is not None else None),
                'used': int(search['used']),
                'search_used': int(search['search_used']),
                'fallback_used': int(search['fallback_used']),
                'climb_used': int(search['climb_used']),
                'cache_hits': int(search['cache_hits']),
                'truncated': int(search['truncated']),
                'decision_seconds': seconds,
                'timing': search['timing_seconds'],
                'timeline': events,
                'timeline_seconds': [float(e['seconds']) for e in events],
                'timeline_used': [int(e['used_after']) for e in events],
                'timeline_best_G1': [e['best_after'] for e in events],
                'initial_parameter_hash': (before['hash']
                                           if before is not None else None),
                'final_parameter_hash': (after['hash']
                                         if after is not None else None),
                'frozen': (before is None or after['hash'] == before['hash']),
                'stop_reason': search.get('stop_reason'),
                'candidate_counts': search.get('candidate_counts'),
                'candidate_caps': search.get('candidate_caps'),
                'valid_bits_per_bs': search.get('valid_bits_per_bs'),
            }
            rows.append(row)
            for event in events:
                batches.append({
                    'state_index': state_index, 'method': method,
                    'phase': event['phase'], 'scored': event['scored'],
                    'seconds': float(event['seconds']),
                    'used_after': int(event['used_after']),
                    'best_after': event['best_after'],
                })
        mtd = behavior.select_action(env, L_t, R_bs, R_sat, T_prop, t=t)
        env.step(mtd, L_t)
    paired = {}
    for row in rows:
        paired.setdefault(row['state_index'], set()).add(row['exogenous_hash'])
    mismatches = [key for key, values in paired.items() if len(values) != 1]
    oracle_values = {}
    for row in rows:
        if row['oracle_G1'] is not None:
            oracle_values.setdefault(row['state_index'], set()).add(
                round(row['oracle_G1'], 12))
    oracle_mismatches = [key for key, values in oracle_values.items()
                         if len(values) != 1]
    a0_init = initial_params.get('A0')
    paired_init = None
    if a0_init is not None and environment_seed in pretrain_meta:
        paired_init = (a0_init['hash'] ==
                       pretrain_meta[environment_seed]['initial']['hash'])
        if not paired_init:
            raise RuntimeError('A0 initialization is not paired with pretraining')
    return {
        'rows': rows, 'batches': batches, 'next_state': state_index,
        'meta': {
            'environment_seed': environment_seed, 'train_seed': train_seed,
            'load': load, 'budget': budget, 'frames': args.frames,
            'paired_exogenous_mismatches': len(mismatches),
            'oracle_reference_mismatches': len(oracle_mismatches),
            'a0_matches_pretrain_initialization': paired_init,
            'frozen': all(row['frozen'] for row in rows),
            'budget_overrun_rows': int(sum(row['used'] > budget
                                           for row in rows)),
        },
    }


def summarize_fixed(rows):
    summary = []
    for method in sorted({row['method'] for row in rows}):
        selected = [row for row in rows if row['method'] == method]
        gaps = [row['oracle_gap'] for row in selected
                if row['oracle_gap'] is not None]
        summary.append({
            'method': method, 'states': len(selected),
            'initial_G1_mean': float(np.mean([
                row['initial_G1'] for row in selected])),
            'final_G1_mean': float(np.mean([
                row['final_G1'] for row in selected])),
            'oracle_G1_mean': (float(np.mean([
                row['oracle_G1'] for row in selected
                if row['oracle_G1'] is not None])) if gaps else None),
            'oracle_gap_mean': float(np.mean(gaps)) if gaps else None,
            'used_mean': float(np.mean([row['used'] for row in selected])),
            'fallback_used_mean': float(np.mean([
                row['fallback_used'] for row in selected])),
            'decision_ms_mean': float(1000.0 * np.mean([
                row['decision_seconds'] for row in selected])),
            'frozen_all': all(row['frozen'] for row in selected),
            'budget_overrun_rows': int(sum(
                row['used'] > row['budget'] for row in selected)),
            'timeline_points': int(sum(len(row['timeline'])
                                       for row in selected)),
        })
    return summary


def save_fixed_arrays(path, rows, batches):
    def optional(values):
        return np.asarray([np.nan if value is None else value
                           for value in values], dtype=float)

    offsets = [0]
    for row in rows:
        offsets.append(offsets[-1] + len(row['timeline']))
    np.savez_compressed(
        path,
        state=np.asarray([row['state_index'] for row in rows], dtype=int),
        method=np.asarray([row['method'] for row in rows]),
        initial_G1=optional([row['initial_G1'] for row in rows]),
        final_G1=optional([row['final_G1'] for row in rows]),
        oracle_G1=optional([row['oracle_G1'] for row in rows]),
        oracle_gap=optional([row['oracle_gap'] for row in rows]),
        used=np.asarray([row['used'] for row in rows], dtype=int),
        decision_seconds=optional([row['decision_seconds'] for row in rows]),
        batch_seconds=optional([batch['seconds'] for batch in batches]),
        batch_used=np.asarray([batch['used_after'] for batch in batches],
                              dtype=int),
        batch_best=optional([batch['best_after'] for batch in batches]),
        batch_state=np.asarray([batch['state_index'] for batch in batches],
                               dtype=int),
        batch_method=np.asarray([batch['method'] for batch in batches]),
        batch_offset=np.asarray(offsets, dtype=int),
    )


def run_fixed_replay(args, pretrains, pretrain_meta):
    fixed_dir = args.output / 'fixed'
    fixed_dir.mkdir(exist_ok=False)
    rows, batches, group_meta = [], [], []
    state_offset = 0
    for environment_seed, train_seed in zip(args.seeds, args.train_seeds):
        for load in args.loads:
            for budget in args.budgets:
                path = (pretrains.get(environment_seed)
                        if 'A' in args.methods else None)
                result = run_fixed_group(
                    args, budget, load, environment_seed, train_seed, path,
                    pretrain_meta, state_offset=state_offset)
                rows.extend(result['rows'])
                batches.extend(result['batches'])
                state_offset = result['next_state']
                group_meta.append(result['meta'])
                print(f"fixed env={environment_seed} load={load} budget={budget} "
                      f"states={result['meta']['frames']}", flush=True)
    summary = summarize_fixed(rows)
    (fixed_dir / 'fixed_states.json').write_text(
        json.dumps(rows, indent=2, default=json_default))
    (fixed_dir / 'fixed_summary.json').write_text(json.dumps(
        {'groups': group_meta, 'methods': summary}, indent=2,
        default=json_default))
    write_csv(fixed_dir / 'fixed_summary.csv', summary)
    save_fixed_arrays(fixed_dir / 'fixed_traces.npz', rows, batches)
    mismatches = sum(group['paired_exogenous_mismatches']
                     for group in group_meta)
    if mismatches:
        raise RuntimeError(
            f'common-snapshot exogenous mismatch on {mismatches} states')
    return rows, group_meta, summary


def summarize(records, cfg, method, load, budget, environment_seed, policy_seed,
              workload_hash, channel_hash):
    g1 = np.asarray([r['G1'] for r in records])
    delay = np.asarray([r['delay_penalty'] for r in records])
    queue = np.asarray([r['queue_total_mbit'] for r in records])
    window = min(3, len(records))
    gaps = [r['oracle']['gap'] for r in records if 'oracle' in r]
    hits = [r['oracle']['hit'] for r in records if 'oracle' in r]
    step = len(records) // 2
    post = delay[step:]
    pre = delay[max(0, step - 3):step]
    if load != 'step':
        recovery = 'not_applicable'
    elif len(post) < 6 or len(pre) < 2:
        recovery = 'insufficient_post_window'
    else:
        recovery = ('within_5pct_last3' if np.mean(post[-3:]) <= np.mean(pre) * 1.05
                    else 'not_recovered_in_window')
    search = [r['search'] for r in records]
    fallback = [s.get('fallback') or {} for s in search]
    return {
        'method': method, 'load': load, 'budget': budget,
        'environment_seed': environment_seed, 'policy_seed': policy_seed,
        'workload_hash': workload_hash, 'channel_hash': channel_hash,
        'frame_count': len(records),
        'G1_mean': float(np.mean(g1)),
        'delay_mean': float(np.mean(delay)),
        'queue_mean_mbit': float(np.mean(queue)),
        'queue_initial_mbit': float(np.mean(queue[:window])),
        'queue_terminal_mbit': float(np.mean(queue[-window:])),
        'queue_rebound_mbit': float(np.mean(queue[-window:]) - np.mean(queue[:window])),
        'G1_initial': float(np.mean(g1[:window])),
        'G1_terminal': float(np.mean(g1[-window:])),
        'G1_rebound': float(np.mean(g1[-window:]) - np.mean(g1[:window])),
        'delay_initial': float(np.mean(delay[:window])),
        'delay_terminal': float(np.mean(delay[-window:])),
        'delay_rebound': float(np.mean(delay[-window:]) - np.mean(delay[:window])),
        'oracle_gap_mean': float(np.mean(gaps)) if gaps else None,
        'oracle_hit_rate': float(np.mean(hits)) if hits else None,
        'oracle_actions_mean': float(np.mean([
            r['oracle']['actions'] for r in records if 'oracle' in r])) if gaps else None,
        'budget_used_mean': float(np.mean([s['used'] for s in search])),
        'budget_utilization': float(np.mean([s['used'] / s['budget'] for s in search])),
        'budget_overrun_frames': int(sum(s['used'] > s['budget'] for s in search)),
        'cache_hits_total': int(sum(s['cache_hits'] for s in search)),
        'truncated_total': int(sum(s['truncated'] for s in search)),
        'fallback_evaluated_total': int(sum(s['fallback_used'] for s in search)),
        'fallback_selected_frames': int(sum(bool(f.get('baseline_selected'))
                                             for f in fallback)),
        'fallback_improvement_sum': float(sum(
            f.get('baseline_improvement') or 0.0 for f in fallback)),
        'raw_candidates_mean': float(np.mean([s.get('raw_candidates', 0) for s in search])),
        'stop_reasons': sorted({str(s.get('stop_reason')) for s in search}),
        'max_actual_bs_energy_j': float(max(r['e_bs_max_node_j'] for r in records)),
        'over_budget_node_frames': int(sum(r['e_bs_over_budget_nodes'] for r in records)),
        'max_energy_queue_j': float(max(r['e_queue_max_j'] for r in records)),
        'recovery': recovery,
    }


def write_csv(path, rows):
    keys = sorted({key for row in rows for key in row})
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in keys})


def run_closed_loop(args, pretrains, pretrain_meta):
    rows = []
    group_index = 0
    for environment_seed, train_seed in zip(args.seeds, args.train_seeds):
        for load in args.loads:
            for budget in args.budgets:
                # Rotation is by (seed, load, budget) group, not by method.
                order = rotate(args.methods, group_index)
                group_index += 1
                for method in order:
                    path = (pretrains.get(environment_seed)
                            if method == 'A' else None)
                    row = run_one(method, args, budget, environment_seed,
                                  args.policy_seed, load, path, args.oracle)
                    if method == 'A':
                        row['pretrain_seconds'] = pretrain_meta[
                            environment_seed]['seconds']
                        row['pretrain_gradient_updates'] = pretrain_meta[
                            environment_seed]['gradient_updates']
                    rows.append(row)
                    print(f"finished {row['stem']} delay={row['delay_mean']:.4f} "
                          f"used={row['budget_used_mean']:.1f}", flush=True)
    return rows


def run(args):
    if args.frames < 8 or args.warmup < 0:
        raise ValueError('frames must be >= 8 and warmup non-negative')
    if len(args.seeds) != len(args.train_seeds):
        raise ValueError('one training seed per evaluation seed is required')
    if set(args.seeds) & set(args.train_seeds):
        raise ValueError('training and evaluation seeds must be disjoint')
    if args.device != 'cpu' and not torch.cuda.is_available():
        raise RuntimeError(f'{args.device} requested but CUDA is unavailable')
    args.output = args.output.resolve()
    if args.output == ROOT or ROOT in args.output.parents:
        raise ValueError(
            'raw pilot outputs must be written outside the repository')
    if (args.output / 'manifest.json').exists():
        raise FileExistsError(f'{args.output} already contains a run; use a new --output')
    (args.output / 'runs').mkdir(parents=True, exist_ok=False)
    base_cfg = build_config(args, min(args.budgets))
    pretrains, pretrain_meta = {}, {}
    if 'A' in args.methods:
        (args.output / 'pretrain').mkdir()
        for environment_seed, train_seed in zip(args.seeds, args.train_seeds):
            result = pretrain_a(base_cfg, args.train_frames, train_seed,
                                args.policy_seed)
            path = args.output / 'pretrain' / f'train{train_seed}_policy{args.policy_seed}.pt'
            torch.save(result.pop('state_dicts'), path)
            result.update({'train_seed': train_seed, 'path': str(path),
                           'purpose': 'CPU pilot validation only'})
            (args.output / 'pretrain' / f'train{train_seed}.json').write_text(
                json.dumps(result, indent=2, default=json_default))
            pretrains[environment_seed] = path
            pretrain_meta[environment_seed] = result
            print(f"pretrain train={train_seed} updates={result['gradient_updates']} "
                  f"seconds={result['seconds']:.2f}", flush=True)
    rows = []
    if args.replay in ('closed', 'both'):
        rows = run_closed_loop(args, pretrains, pretrain_meta)
    fixed_rows, fixed_groups, fixed_summary = [], [], []
    if args.replay in ('fixed', 'both'):
        fixed_rows, fixed_groups, fixed_summary = run_fixed_replay(
            args, pretrains, pretrain_meta)
    groups = {}
    for row in rows:
        for record in map(json.loads, (args.output / 'runs' / f"{row['stem']}.jsonl")
                          .read_text().splitlines()):
            key = (record['environment_seed'], record['load'], record['budget'],
                   record['frame'])
            groups.setdefault(key, set()).add((record['workload_hash'],
                                               record['channel_hash']))
    mismatched = [key for key, value in groups.items() if len(value) != 1]
    if mismatched:
        raise RuntimeError(f'paired exogenous mismatch on {len(mismatched)} frames')
    manifest = {
        'arguments': vars(args) | {'output': str(args.output)},
        'methods': list(args.methods),
        'seed_pairs': list(zip(args.seeds, args.train_seeds)),
        'replay': args.replay,
        'source_hashes': {
            str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (ROOT / 'analysis/search_ablation.py',
                         ROOT / 'analysis/run_search_ablation.py', ROOT / 'config.py',
                         ROOT / 'core/env.py', ROOT / 'core/agents/lda_agent.py',
                         ROOT / 'core/models/tcopq.py')
        },
        'closed_loop_rows': len(rows),
        'fixed_state_rows': len(fixed_rows),
        'fixed_groups': fixed_groups,
        'fixed_method_summary': fixed_summary,
        'paired_exogenous_frames': len(groups),
        'paired_exogenous_mismatches': len(mismatched),
        'fixed_paired_exogenous_mismatches': sum(
            group['paired_exogenous_mismatches'] for group in fixed_groups),
        'fixed_oracle_reference_mismatches': sum(
            group['oracle_reference_mismatches'] for group in fixed_groups),
        'status': 'complete',
    }
    if getattr(args, 'observe_tasks', False):
        for name in ('analysis/independent_tasks.py', 'analysis/task_audit.py'):
            manifest['source_hashes'][name] = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
    (args.output / 'manifest.json').write_text(
        json.dumps(manifest, indent=2, default=json_default))
    if rows:
        write_csv(args.output / 'summary.csv', rows)
    (args.output / 'summary.json').write_text(
        json.dumps(rows, indent=2, default=json_default))
    print(f'RUN_DIR={args.output}\nclosed={len(rows)} fixed={len(fixed_rows)}',
          flush=True)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--frames', type=int, default=16)
    parser.add_argument('--warmup', type=int, default=1)
    parser.add_argument('--seeds', nargs='+', type=int, default=[101, 202])
    parser.add_argument('--train-seeds', nargs='+', type=int, default=[7101, 7202])
    parser.add_argument('--policy-seed', type=int, default=42)
    parser.add_argument('--loads', nargs='+', default=['default', 'high', 'step'])
    parser.add_argument('--budgets', nargs='+', type=int, default=[8, 16, 32])
    parser.add_argument('--methods', nargs='+', choices=METHODS,
                        default=list(METHODS))
    parser.add_argument('--replay', choices=('closed', 'fixed', 'both'),
                        default='both',
                        help='independent closed loops, common-snapshot fixed '
                             'replay, or both')
    parser.add_argument('--train-frames', type=int, default=32)
    parser.add_argument('--i', type=int, default=2)
    parser.add_argument('--j', type=int, default=3)
    parser.add_argument('--hidden-dim', type=int, default=32)
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--climb-passes', type=int, default=8)
    parser.add_argument('--search-seed', type=int, default=202405)
    parser.add_argument('--max-oracle-bits', type=int, default=8)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--observe-tasks', action='store_true',
                        help='write per-task event and accounting tables for closed-loop runs')
    parser.add_argument('--no-oracle', dest='oracle', action='store_false')
    parser.set_defaults(oracle=True)
    args = parser.parse_args(argv)
    if args.observe_tasks and args.replay == 'fixed':
        parser.error('--observe-tasks requires a closed-loop trajectory')
    run(args)


if __name__ == '__main__':
    main()
