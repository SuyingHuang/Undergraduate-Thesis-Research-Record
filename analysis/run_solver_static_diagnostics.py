"""Run the complete static solver/search diagnostic against an archived run.

The CLI replays the archived exogenous stream and MTD trajectory, scores every
legal action with the production evaluator into an isolated offline table, then
runs native A/A0/B/C decisions at independent budgets 4, 8, and 16.  It also
writes the 50/150/300 ms anytime slices and the two single-factor isolation
controls.  Any missing table, archive mismatch, or incomplete metric raises and
the manifest is marked failed, so the process exits non-zero.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('MPLCONFIGDIR', '/tmp/lda-search-ablation-mpl')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')

import numpy as np
import torch

from analysis.run_search_ablation import (
    build_config, build_exogenous_tape, exogenous_hash, hash_arrays,
    load_profile, make_agent, make_env, replay_channel, rotate, state_summary,
)
from analysis.search_ablation import (
    array_hash, canonical_b, local_decisions, parameter_summary,
)
from analysis.solver_search_diagnostics import (
    ATOL, HIT_TOL, RTOL, ControlledAgent, STRICT_TOL, build_equal_pool,
    cartesian_pool, compare_archive, exhaustive_scores, frame_metrics,
    make_recording_agent, mask_key, timing_summary,
)
from core.agents.baselines import MTDAgent
from utils.reproducibility import set_seed

METHODS = ('A', 'A0', 'B', 'C')
DEFAULT_BUDGETS = (4, 8, 16)
DEFAULT_WINDOWS_MS = (50, 150, 300)
CONTROL_BUDGET = 8
CONTROL_CANDIDATES = 4


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, default=json_default,
                                     allow_nan=False) + '\n')


def write_jsonl(path, rows):
    with Path(path).open('w') as stream:
        for row in rows:
            stream.write(json.dumps(row, default=json_default,
                                    allow_nan=False) + '\n')


def write_csv(path, rows):
    if not rows:
        Path(path).write_text('')
        return
    keys = sorted({key for row in rows for key in row})
    with Path(path).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: (json.dumps(value, default=json_default)
                      if isinstance(value, (dict, list, tuple)) else value)
                for key, value in row.items()})


def sync(device):
    if str(device).startswith('cuda') and torch.cuda.is_available():
        torch.cuda.synchronize()


def validate_reference(reference):
    """Validate archive completeness; absence is never treated as usable."""
    manifest_path = reference / 'manifest.json'
    if not manifest_path.is_file():
        raise ValueError(f'missing reference manifest: {manifest_path}')
    source = json.loads(manifest_path.read_text())
    if source.get('status') != 'complete':
        raise ValueError('reference manifest is not complete')
    for key in ('arguments', 'seed_pairs', 'source_hashes'):
        if key not in source:
            raise ValueError(f'reference manifest lacks {key!r}')
    arguments = source['arguments']
    fixed_path = reference / 'fixed' / 'fixed_states.json'
    if not fixed_path.is_file():
        raise ValueError(f'missing archived fixed states: {fixed_path}')
    rows = json.loads(fixed_path.read_text())
    if not isinstance(rows, list) or not rows:
        raise ValueError('archived fixed states are empty')
    expected = (len(source['seed_pairs']) * len(arguments['loads'])
                * int(arguments['frames']) * len(arguments['methods'])
                * len(arguments['budgets']))
    if len(rows) != expected:
        raise ValueError(
            f'archived fixed state count {len(rows)} != expected {expected}')
    required = ('environment_seed', 'train_seed', 'load', 'frame', 'method',
                'budget', 'state_hash', 'exogenous_hash', 'workload_hash',
                'channel_hash', 'final_G1', 'oracle_G1', 'oracle_actions',
                'used', 'timeline', 'candidate_counts', 'initial_parameter_hash')
    seen = {}
    for row in rows:
        missing = [key for key in required if key not in row]
        if missing:
            raise ValueError(f'archived row lacks fields {missing}')
        key = (row['environment_seed'], row['load'], row['frame'],
               row['method'], row['budget'])
        if key in seen:
            raise ValueError(f'duplicate archived row {key}')
        seen[key] = row
    archived = {key: row for key, row in seen.items() if key[4] == 8}
    paired = len(source['seed_pairs']) * len(arguments['loads']) * \
        int(arguments['frames']) * len(arguments['methods'])
    if len(archived) != paired:
        raise ValueError(
            f'budget-8 archive rows {len(archived)} != expected {paired}')
    # Every method on a common state must agree on the archived fingerprints
    # and discrete oracle value before replay is allowed to start.
    groups = {}
    for row in archived.values():
        key = (row['environment_seed'], row['load'], row['frame'])
        groups.setdefault(key, set()).add((
            row['state_hash'], row['exogenous_hash'], row['workload_hash'],
            row['channel_hash'], round(float(row['oracle_G1']), 9),
            int(row['oracle_actions'])))
    bad = [key for key, values in groups.items() if len(values) != 1]
    if bad:
        raise ValueError(f'archived common-state inconsistency: {bad[:3]}')
    for environment_seed, train_seed in source['seed_pairs']:
        weight = reference / 'pretrain' / (
            f'train{train_seed}_policy{arguments["policy_seed"]}.pt')
        if not weight.is_file():
            raise ValueError(f'missing archived weight: {weight}')
    return source, archived


def build_args(source, device):
    args = argparse.Namespace(**source['arguments'])
    args.device = device
    return args


def oracle_rows(reference, table, seed, load, frame, state_index, local):
    rows = []
    for mask in sorted(table):
        solution = table[mask]
        rows.append({
            'reference': str(reference), 'environment_seed': seed,
            'load': load, 'frame': frame, 'state_index': state_index,
            'mask': list(mask), 'b': np.asarray(solution['b'], dtype=int).tolist(),
            'l': np.asarray(solution['l'], dtype=int).tolist(),
            'f_bs': np.asarray(solution['f_bs'], dtype=float).tolist(),
            'f_sat': np.asarray(solution['f_sat'], dtype=float).tolist(),
            'G1': float(solution['G1']),
            'selected': {
                'e_bs_total': np.asarray(
                    solution['details']['e_bs_total'], dtype=float).tolist(),
                'e_sat_new': float(solution['details']['e_sat_new']),
                'l_proc_total': np.asarray(
                    solution['details']['l_proc_total'], dtype=float).tolist(),
            },
            'canonical_local': np.asarray(local, dtype=int).tolist(),
        })
    return rows


def native_row(source, cfg, budget, seed, train_seed, load, frame,
               state_index, snapshot, state, workload, r_bs, r_sat, t_prop,
               local, table, method, action, decision_seconds, before, after):
    search = action['search_record']
    events = search['events']
    station = search.get('station_candidates')
    pool_keys = None
    if method != 'C':
        if not station:
            raise RuntimeError(f'{method} did not expose station candidates')
        candidates = [[(local[i], np.asarray(vector, dtype=int))
                       for vector in station[i]]
                      for i in range(local.shape[0])]
        pool_keys = cartesian_pool(candidates, local)
    visited = set()
    truncated_only = set()
    for event in events:
        if event['phase'] in ('search', 'climb'):
            for mask in event.get('evaluated_masks', []):
                visited.add(tuple(mask))
            for mask in event.get('truncated_masks', []):
                truncated_only.add(tuple(mask))
    unscored = {tuple(mask) for mask in search.get('unscored_requests', [])}
    truncated_only |= unscored
    truncated_only -= visited
    final_key = mask_key(action['b'], local)
    fallback = search.get('fallback') or {}
    metrics = frame_metrics(
        table, pool_keys, visited, final_key,
        bool(fallback.get('baseline_selected')))
    timeline_seconds = [float(event.get('sync_seconds', event['seconds']))
                        for event in events]
    if any(seconds < 0.0 or seconds > float(decision_seconds) + 1e-9
           for seconds in timeline_seconds):
        raise RuntimeError('a batch clock lies outside the decision interval')
    if metrics['identity_residual'] is not None and \
            abs(metrics['identity_residual']) > 1e-7:
        raise RuntimeError('pool/search/final identity does not close')
    new_total = int(sum(event['new'] for event in events))
    if new_total != int(search['used']):
        raise RuntimeError(
            f'budget ledger mismatch: events={new_total} record={search["used"]}')
    if sum(int(event['cache_hits']) for event in events) != int(
            search['cache_hits']):
        raise RuntimeError('cache-hit ledger mismatch')
    if sum(int(event['truncated']) for event in events) + len(unscored) != int(
            search['truncated']):
        raise RuntimeError('truncation ledger mismatch')
    if pool_keys is not None and not visited <= pool_keys:
        raise RuntimeError('search visited a mask outside the declared pool')
    if int(search['used']) > budget:
        raise RuntimeError('budget overrun')
    if int(search['used']) != int(search['search_used']) + \
            int(search['fallback_used']) + int(search['climb_used']):
        raise RuntimeError('phase ledger does not sum to used')
    timing = search['timing_seconds']
    row = {
        'environment_seed': seed, 'train_seed': train_seed,
        'policy_seed': source['arguments']['policy_seed'], 'load': load,
        'frame': frame, 'state_index': state_index, 'method': method,
        'budget': budget, 'state_hash': state['hash'],
        'state': state, 'exogenous_hash': exogenous_hash(
            workload, r_bs, r_sat, t_prop),
        'workload_hash': array_hash(workload),
        'channel_hash': hash_arrays(r_bs, r_sat, t_prop),
        'G1': float(action['G1']), 'initial_G1': float(search['initial_G1']),
        'final_G1': float(action['G1']),
        'oracle_G1': float(metrics['oracle_G1']),
        'oracle_actions': int(metrics['table_size']),
        'oracle_gap': float(metrics['oracle_gap']),
        'oracle_hit': bool(metrics['oracle_hit']),
        'used': int(search['used']), 'search_used': int(search['search_used']),
        'fallback_used': int(search['fallback_used']),
        'climb_used': int(search['climb_used']),
        'cache_hits': int(search['cache_hits']),
        'truncated': int(search['truncated']),
        'duplicate_inputs': int(search.get('duplicate_inputs', 0)),
        'truncated_never_visited': [list(mask) for mask in sorted(truncated_only)],
        'unscored_requests': search.get('unscored_requests', []),
        'decision_seconds': float(decision_seconds),
        'timing': timing, 'timing_seconds': timing,
        'timing_ms': search['timing_ms'],
        'timeline': events,
        'timeline_seconds': timeline_seconds,
        'timeline_used': [int(event['used_after']) for event in events],
        'timeline_best_G1': [event['best_after'] for event in events],
        'station_candidates': station,
        'candidate_counts': search.get('candidate_counts'),
        'candidate_caps': search.get('candidate_caps'),
        'valid_bits_per_bs': search.get('valid_bits_per_bs'),
        'stop_reason': search.get('stop_reason'),
        'fallback': search.get('fallback'),
        'initial_parameter_hash': (before['hash'] if before else None),
        'final_parameter_hash': (after['hash'] if after else None),
        'frozen': (before is None or after['hash'] == before['hash']),
        'metrics': metrics,
        'pool_best_G1': metrics['pool_best_G1'],
        'search_best_G1': metrics['search_best_G1'],
        'pool_gap': metrics['leak_pool_oracle'],
        'search_gap': metrics['leak_search_pool'],
        'fallback_gap': metrics['leak_final_search'],
        'final_gap': metrics['leak_final_oracle'],
        'pool_hit': metrics['pool_hit'],
        'search_hit': metrics['search_hit'],
        'fallback_selected': metrics['fallback_selected'],
        'fallback_strict': metrics['fallback_strict'],
        'fallback_outside_pool': metrics['fallback_outside_pool'],
        'fallback_gain': metrics['fallback_gain'],
        'identity_residual': metrics['identity_residual'],
        'pool_size': metrics['pool_size'],
        'search_visited_count': metrics['search_visited_count'],
        'table_size': metrics['table_size'],
    }
    return row


def controlled_row(reference, group, treatment, source_method,
                   rule, seed, load, frame, state_index, budget, start_b,
                   pool_masks, k_per_station, action, decision_seconds,
                   oracle_g1, oracle_key):
    search = action['search_record']
    final_key = mask_key(action['b'], np.asarray(action['l'], dtype=int))
    final = float(action['G1'])
    timeline_seconds = [float(event.get('sync_seconds', event['seconds']))
                        for event in search['events']]
    if any(seconds < 0.0 or seconds > float(decision_seconds) + 1e-9
           for seconds in timeline_seconds):
        raise RuntimeError('a controlled batch clock lies outside the decision')
    row = {
        'reference': str(reference), 'group': group, 'treatment': treatment,
        'source_method': source_method, 'search_rule': rule,
        'environment_seed': seed, 'load': load, 'frame': frame,
        'state_index': state_index, 'budget': budget,
        'start_b': list(start_b), 'pool_masks': [list(mask) for mask in pool_masks],
        'pool_size': len(pool_masks), 'k_per_station': list(k_per_station),
        'unique_evaluations': int(search['used']),
        'search_evaluations': int(search['search_used']),
        'fallback_evaluations': int(search['fallback_used']),
        'cache_hits': int(search['cache_hits']),
        'truncated': int(search['truncated']),
        'final_G1': final, 'final_mask': list(final_key),
        'fallback': search.get('fallback'),
        'fallback_selected': bool((search.get('fallback') or {}).get(
            'baseline_selected')),
        'decision_seconds': float(decision_seconds),
        'timing_seconds': search.get('timing_seconds'),
        'decision_measurement': 'online_measured',
        'timing_measurement': 'online_measured',
        'offline_lookup_used_in_search': False,
        'offline_quality_reference': True,
        # The oracle value is reported only as a quality reference and was not
        # consulted by the controlled search or its clock.
        'offline_oracle_G1': float(oracle_g1),
        'offline_oracle_mask': list(oracle_key),
        'offline_oracle_gap': final - float(oracle_g1),
        'offline_oracle_hit': final <= float(oracle_g1) + HIT_TOL,
        'timeline': search['events'],
    }
    return row


def aggregate_native(rows):
    output = []
    for method in METHODS:
        for budget in sorted({row['budget'] for row in rows
                              if row['method'] == method}):
            selected = [row for row in rows if row['method'] == method
                        and row['budget'] == budget]
            if not selected:
                continue

            def mean(name):
                values = [row[name] for row in selected if row.get(name) is not None]
                return float(np.mean(values)) if values else None

            output.append({
                'method': method, 'budget': budget, 'states': len(selected),
                'final_G1_mean': float(np.mean([row['final_G1'] for row in selected])),
                'oracle_G1_mean': float(np.mean([row['oracle_G1'] for row in selected])),
                'oracle_gap_mean': float(np.mean([row['oracle_gap'] for row in selected])),
                'oracle_hit_rate': float(np.mean([row['oracle_hit'] for row in selected])),
                'pool_gap_mean': mean('pool_gap'),
                'search_gap_mean': mean('search_gap'),
                'fallback_gap_mean': mean('fallback_gap'),
                'pool_hit_rate': mean('pool_hit'),
                'search_hit_rate': mean('search_hit'),
                'fallback_strict_rate': mean('fallback_strict'),
                'fallback_outside_pool_rate': mean('fallback_outside_pool'),
                'fallback_gain_sum': float(sum(
                    row['fallback_gain'] or 0.0 for row in selected)),
                'used_mean': float(np.mean([row['used'] for row in selected])),
                'cache_hits_mean': float(np.mean([row['cache_hits'] for row in selected])),
                'truncated_mean': float(np.mean([row['truncated'] for row in selected])),
                'table_size_mean': float(np.mean([row['table_size'] for row in selected])),
                'decision_ms_mean': float(1000.0 * np.mean(
                    [row['decision_seconds'] for row in selected])),
            })
    return output


def anytime_rows(rows, oracle_by_state, windows):
    by_state = {}
    for row in rows:
        if row['budget'] != 16:
            continue
        key = (row['environment_seed'], row['train_seed'], row['load'],
               row['frame'])
        by_state.setdefault(key, {})[row['method']] = row
    output = []
    for key, methods in sorted(by_state.items()):
        seed, train_seed, load, frame = key
        state_index = next(iter(methods.values()))['state_index']
        oracle = float(oracle_by_state[key])
        for window in windows:
            entries = {}
            for method, row in methods.items():
                # Strict deadline: a batch at the window is available, any
                # batch later than the window is not.  No artificial epsilon.
                completed = [event for event in row['timeline']
                             if float(event.get('sync_seconds',
                                                event['seconds'])) * 1000.0
                             <= window]
                scored = [event for event in completed
                          if event.get('best_after') is not None]
                if scored:
                    best_event = min(
                        scored, key=lambda event: (float(event['best_after']),
                                                   float(event.get('sync_seconds',
                                                                  event['seconds']))))
                    best = float(best_event['best_after'])
                    best_mask = best_event.get('best_mask')
                else:
                    best, best_mask = None, None
                entries[method] = {
                    'available': best is not None,
                    'available_best_G1': best,
                    'available_best_mask': best_mask,
                    'available_gap': (best - oracle if best is not None else None),
                    'available_hit': (best <= oracle + HIT_TOL
                                      if best is not None else None),
                    'no_completed_batch': not completed,
                    'completed_batches': len(completed),
                    'timed_out': bool(row['decision_seconds'] * 1000.0 > window),
                    'decision_ms': float(1000.0 * row['decision_seconds']),
                    'used': int(row['used']),
                }
            common = all(entry['available'] for entry in entries.values())
            for method, entry in entries.items():
                output.append({
                    'environment_seed': seed, 'train_seed': train_seed,
                    'load': load, 'frame': frame, 'state_index': state_index,
                    'method': method, 'window_ms': window,
                    'denominator_states': len(by_state),
                    'denominator_methods': len(entries),
                    'common_sample': bool(common), **entry,
                    'oracle_G1': oracle,
                    'budget_cap': 16,
                })
    return output


def aggregate_anytime(rows):
    output = []
    for method in METHODS:
        for window in sorted({row['window_ms'] for row in rows}):
            selected = [row for row in rows if row['method'] == method
                        and row['window_ms'] == window]
            if not selected:
                continue
            available = [row for row in selected if row['available']]
            common = [row for row in selected if row['common_sample']]
            gaps = [row['available_gap'] for row in available
                    if row['available_gap'] is not None]
            output.append({
                'method': method, 'window_ms': window,
                'n': len(selected),
                'n_available': len(available),
                'n_no_completed_batch': int(sum(
                    row['no_completed_batch'] for row in selected)),
                'n_final_decision_timeout': int(sum(
                    row['timed_out'] for row in selected)),
                'n_common_sample': len(common),
                'common_state_count': len({
                    (row['environment_seed'], row['train_seed'], row['load'],
                     row['frame']) for row in common}),
                'available_gap_mean': float(np.mean(gaps)) if gaps else None,
                'available_hit_rate': (float(np.mean([
                    row['available_hit'] for row in available]))
                    if available else None),
                'decision_ms_mean': float(np.mean([
                    row['decision_ms'] for row in selected])),
            })
    return output


def controlled_experiment(reference, cfg, snapshot, workload, r_bs,
                          r_sat, t_prop, local, seed, load, frame,
                          state_index, rows, oracle_key, oracle_g1):
    """Run both single-factor controls on the already prepared snapshot."""
    key = lambda method: next(row for row in rows
                              if row['method'] == method and row['budget'] == 8)
    native = {method: key(method) for method in METHODS}
    sources = {method: native[method]['station_candidates']
               for method in ('A', 'A0', 'B')}
    start_b = canonical_b(np.ones(local.shape, dtype=int), local)
    start_mask = mask_key(start_b, local)
    pools = {}
    for method in ('A', 'A0', 'B'):
        candidates, station_lists, caps = build_equal_pool(
            start_b, sources[method], local, CONTROL_CANDIDATES)
        pool = cartesian_pool(candidates, local)
        pools[method] = (candidates, pool, caps)
    sizes = {method: len(pool) for method, (_, pool, _) in pools.items()}
    caps = {method: tuple(caps) for method, (_, _, caps) in pools.items()}
    if len(set(sizes.values())) != 1 or len(set(caps.values())) != 1:
        raise RuntimeError('candidate-source control is not equal-length')
    output = []
    for method in ('A', 'A0', 'B'):
        candidates, pool, cap = pools[method]
        agent = ControlledAgent(cfg)
        snapshot_copy = copy.deepcopy(snapshot)
        sync(cfg.dnn_device)
        action = agent.run(snapshot_copy, workload, r_bs, r_sat,
                           t_prop, local, candidates, rule='coordinate')
        seconds = float(action['search_record']['decision_seconds'])
        output.append(controlled_row(
            reference, 'candidate_source', method, method, 'coordinate',
            seed, load, frame, state_index, CONTROL_BUDGET, start_mask,
            sorted(pool), cap, action, seconds, oracle_g1, oracle_key))
    _, pool, cap = pools['A']
    for rule in ('coordinate', 'pool_neighborhood', 'two_station'):
        agent = ControlledAgent(cfg)
        snapshot_copy = copy.deepcopy(snapshot)
        sync(cfg.dnn_device)
        action = agent.run(snapshot_copy, workload, r_bs, r_sat,
                           t_prop, local, pools['A'][0], rule=rule)
        seconds = float(action['search_record']['decision_seconds'])
        output.append(controlled_row(
            reference, 'proposal_rule', rule, 'A', rule,
            seed, load, frame, state_index, CONTROL_BUDGET, start_mask,
            sorted(pool), cap, action, seconds, oracle_g1, oracle_key))
    # One factor at a time is checked, not merely asserted in prose.
    candidate_rows = [row for row in output
                      if row['group'] == 'candidate_source']
    for field in ('start_b', 'pool_size', 'k_per_station', 'budget',
                  'search_rule'):
        if len({json.dumps(row[field], sort_keys=True)
                for row in candidate_rows}) != 1:
            raise RuntimeError(f'candidate-source control changed {field}')
    proposal_rows = [row for row in output if row['group'] == 'proposal_rule']
    for field in ('start_b', 'pool_masks', 'pool_size', 'k_per_station',
                  'budget'):
        if len({json.dumps(row[field], sort_keys=True)
                for row in proposal_rows}) != 1:
            raise RuntimeError(f'proposal-rule control changed {field}')
    return output


def probe_effect(source, reference, cfg, snapshot, workload, r_bs, r_sat,
                 t_prop, train_seed, repetitions=3):
    weight = reference / 'pretrain' / (
        f'train{train_seed}_policy'
        f'{source["arguments"]["policy_seed"]}.pt')
    plain = make_agent('A', cfg, weight, online_training=False)
    probed = make_recording_agent('A', cfg, weight, online_training=False)
    samples = {'without_probe': [], 'with_probe': []}
    scores = []
    for repetition in range(repetitions):
        order = (('without_probe', plain), ('with_probe', probed))
        if repetition % 2:
            order = tuple(reversed(order))
        for label, agent in order:
            snapshot_copy = copy.deepcopy(snapshot)
            sync(cfg.dnn_device)
            started = time.perf_counter()
            action = agent.select_action(snapshot_copy, workload,
                                         r_bs, r_sat, t_prop, t=0)
            sync(cfg.dnn_device)
            samples[label].append(time.perf_counter() - started)
            scores.append((label, repetition, float(action['G1'])))
    values = {label: np.asarray(times, dtype=float)
              for label, times in samples.items()}
    if len({round(score, 9) for _, _, score in scores}) != 1:
        raise RuntimeError('probe changed the native decision')
    return {
        'method': 'A', 'budget': 8, 'repetitions': repetitions,
        'without_probe_seconds': float(np.mean(values['without_probe'])),
        'with_probe_seconds': float(np.mean(values['with_probe'])),
        'without_probe_samples': values['without_probe'].tolist(),
        'with_probe_samples': values['with_probe'].tolist(),
        'overhead_ms': float(1000.0 * (np.mean(values['with_probe']) -
                                       np.mean(values['without_probe']))),
        'overhead_fraction': float(np.mean(values['with_probe']) /
                                   np.mean(values['without_probe']) - 1.0),
        'order': 'alternating without/with and with/without',
        'note': 'one-state side-channel measurement; the probe is not part of '
                'the offline oracle or candidate enumeration',
    }


def run(reference, output, seed=None, load=None, frames=None, device='cpu',
        budgets=DEFAULT_BUDGETS, windows=DEFAULT_WINDOWS_MS):
    reference = Path(reference).resolve()
    output = Path(output).resolve()
    if output == reference or reference in output.parents or \
            output in reference.parents:
        raise ValueError('output and reference must be disjoint directories')
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        'status': 'running', 'reference': str(reference), 'device': device,
        'arguments': {'seed': seed, 'load': load, 'frames': frames,
                      'device': device, 'budgets': list(budgets),
                      'windows_ms': list(windows)},
        'floating_tolerance': {'rtol': RTOL, 'atol': ATOL,
                               'strict_improvement': STRICT_TOL,
                               'tie_aware_hit': HIT_TOL},
        'archive_comparison_excludes': [
            'decision_seconds', 'timing', 'oracle_seconds',
            'timeline_seconds', 'timeline[].seconds'],
        'sampling_complete': False, 'formal_240_complete': False,
        'limitations': [],
    }
    manifest_path = output / 'manifest.json'

    def write_manifest():
        write_json(manifest_path, manifest)

    write_manifest()
    try:
        if device != 'cpu' and not torch.cuda.is_available():
            raise RuntimeError(f'{device} requested but CUDA is unavailable')
        source, archived = validate_reference(reference)
        args = build_args(source, device)
        protocol_frames = int(args.frames)
        count = protocol_frames if frames is None else int(frames)
        if count < 1 or count > protocol_frames:
            raise ValueError('frames must be a nonempty prefix of the protocol')
        pairs = list(source['seed_pairs'])
        if seed is not None:
            pairs = [pair for pair in pairs if pair[0] == int(seed)]
            if not pairs:
                raise ValueError('seed absent from reference')
        loads = list(args.loads) if load is None else [load]
        if any(item not in args.loads for item in loads):
            raise ValueError('load absent from reference')
        budgets = sorted({int(value) for value in budgets})
        if not budgets or budgets[0] < 1:
            raise ValueError('budgets must be positive')
        if 8 not in budgets:
            raise ValueError('budget 8 is required for archive verification')
        if 16 not in budgets:
            raise ValueError('budget 16 is required for anytime windows')
        formal_states = len(source['seed_pairs']) * len(args.loads) * protocol_frames
        requested_states = len(pairs) * len(loads) * count
        manifest.update({
            'protocol_frames': protocol_frames, 'frames': count,
            'seed_pairs': pairs, 'loads': loads, 'budgets': budgets,
            'windows_ms': list(windows), 'protocol_states': formal_states,
            'requested_states': requested_states,
            'source_arguments': source['arguments'],
            'reference_manifest_sha256': sha(reference / 'manifest.json'),
            'reference_source_hashes': source['source_hashes'],
            'weight_sha256': {
                str(train): sha(reference / 'pretrain' / (
                    f'train{train}_policy{args.policy_seed}.pt'))
                for _, train in pairs},
        })
        tracked = [
            'analysis/search_ablation.py', 'analysis/run_search_ablation.py',
            'analysis/run_solver_static_diagnostics.py',
            'analysis/solver_search_diagnostics.py', 'config.py',
            'core/env.py', 'core/agents/lda_agent.py',
            'core/models/tcopq.py', 'core/agents/baselines.py',
        ]
        manifest['source_sha256'] = {
            name: sha(ROOT / name) for name in tracked}
        manifest['python'] = sys.version
        manifest['platform'] = platform.platform()
        manifest['torch'] = torch.__version__
        git = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT,
                             text=True, capture_output=True, check=True)
        manifest['commit'] = git.stdout.strip()
        manifest['git_status'] = subprocess.run(
            ['git', 'status', '--porcelain'], cwd=ROOT, text=True,
            capture_output=True, check=True).stdout.splitlines()
        write_manifest()

        native_rows, oracle_table_rows, batch_rows = [], [], []
        isolation_rows, archive_checks = [], []
        oracle_by_state = {}
        state_index_by_key = {}
        for row in archived.values():
            key = (row['environment_seed'], row['load'], row['frame'])
            state_index_by_key[key] = int(row['state_index'])
        probe_done = False
        for environment_seed, train_seed in pairs:
            weight = reference / 'pretrain' / (
                f'train{train_seed}_policy{args.policy_seed}.pt')
            for profile in loads:
                cfg_protocol = build_config(args, 8)
                cfg_protocol.channel_backend = 'legacy'
                workload_full = load_profile(
                    cfg_protocol, protocol_frames, environment_seed + 7777,
                    profile)
                tape_full = build_exogenous_tape(
                    cfg_protocol, protocol_frames, environment_seed)
                env = make_env(cfg_protocol, environment_seed)
                behavior = MTDAgent(cfg_protocol)
                agents = {}
                for budget in budgets:
                    cfg_budget = build_config(args, budget)
                    cfg_budget.channel_backend = 'legacy'
                    for method in METHODS:
                        set_seed(args.policy_seed,
                                 use_cuda=(device != 'cpu'))
                        path = weight if method == 'A' else None
                        agents[(budget, method)] = make_recording_agent(
                            method, cfg_budget, path, online_training=False)
                for frame in range(count):
                    r_bs, r_sat, t_prop = replay_channel(env, tape_full[frame])
                    env.prepare_frame()
                    snapshot = copy.deepcopy(env)
                    workload = workload_full[frame]
                    local = local_decisions(cfg_protocol, workload)
                    key = (environment_seed, profile, frame)
                    if key not in state_index_by_key:
                        raise ValueError(f'state absent from archive: {key}')
                    state_index = state_index_by_key[key]
                    state = state_summary(snapshot)
                    table_started = time.perf_counter()
                    table = exhaustive_scores(
                        cfg_protocol, copy.deepcopy(snapshot), workload,
                        r_bs, r_sat, t_prop, local,
                        max_bits=args.max_oracle_bits)
                    oracle_seconds = time.perf_counter() - table_started
                    if len(table) != 2 ** int(np.sum(local == 0)):
                        raise RuntimeError('offline table is not the full legal set')
                    oracle_key = min(sorted(table), key=lambda item: float(
                        table[item]['G1']))
                    oracle_g1 = float(table[oracle_key]['G1'])
                    oracle_by_state[(environment_seed, train_seed, profile,
                                     frame)] = oracle_g1
                    oracle_table_rows.extend(oracle_rows(
                        reference, table, environment_seed, profile, frame,
                        state_index, local))
                    frame_rows = []
                    for budget_index, budget in enumerate(budgets):
                        cfg_budget = build_config(args, budget)
                        cfg_budget.channel_backend = 'legacy'
                        local_budget = local_decisions(cfg_budget, workload)
                        if not np.array_equal(local, local_budget):
                            raise RuntimeError('local decisions changed by budget')
                        order = rotate(METHODS, frame + budget_index)
                        for method in order:
                            agent = agents[(budget, method)]
                            before = parameter_summary(agent)
                            snapshot_copy = copy.deepcopy(snapshot)
                            sync(device)
                            action = agent.select_action(
                                snapshot_copy, workload, r_bs, r_sat,
                                t_prop, t=frame)
                            decision = float(action['search_record'][
                                'decision_seconds'])
                            after = parameter_summary(agent)
                            row = native_row(
                                source, cfg_budget, budget,
                                environment_seed, train_seed, profile, frame,
                                state_index, snapshot, state, workload, r_bs,
                                r_sat, t_prop, local_budget, table, method,
                                action, decision, before, after)
                            row['oracle_seconds'] = oracle_seconds
                            native_rows.append(row)
                            frame_rows.append(row)
                            for event in row['timeline']:
                                batch_rows.append({
                                    'environment_seed': environment_seed,
                                    'train_seed': train_seed, 'load': profile,
                                    'frame': frame, 'state_index': state_index,
                                    'method': method, 'budget': budget,
                                    'phase': event['phase'],
                                    'requested': event['requested'],
                                    'new': event['new'],
                                    'cache_hits': event['cache_hits'],
                                    'truncated': event['truncated'],
                                    'used_after': event['used_after'],
                                    'best_after': event['best_after'],
                                    'sync_seconds': event.get(
                                        'sync_seconds', event['seconds']),
                                    'requested_masks': event.get(
                                        'requested_masks'),
                                    'evaluated_masks': event.get(
                                        'evaluated_masks'),
                                    'cache_hit_masks': event.get(
                                        'cache_hit_masks'),
                                    'truncated_masks': event.get(
                                        'truncated_masks'),
                                })
                            if budget == 8:
                                old = archived.get(
                                    (environment_seed, profile, frame, method, 8))
                                if old is None:
                                    raise ValueError(
                                        f'missing archived row for {method} '
                                        f'{(environment_seed, profile, frame)}')
                                mismatches = compare_archive(row, old)
                                archive_checks.append({
                                    'environment_seed': environment_seed,
                                    'load': profile, 'frame': frame,
                                    'method': method, 'mismatches': mismatches})
                                if mismatches:
                                    raise RuntimeError(
                                        f'budget-8 archive mismatch on '
                                        f'{(environment_seed, profile, frame, method)}: '
                                        f'{mismatches[:3]}')
                    # Single-factor controls run on every prepared snapshot.
                    isolation_rows.extend(controlled_experiment(
                        reference, build_config(args, CONTROL_BUDGET),
                        snapshot, workload, r_bs, r_sat, t_prop, local,
                        environment_seed, profile, frame, state_index,
                        frame_rows, oracle_key, oracle_g1))
                    if not probe_done and profile == loads[0] and frame == 0:
                        manifest['probe_effect'] = probe_effect(
                            source, reference, build_config(args, 8),
                            snapshot, workload, r_bs, r_sat, t_prop,
                            train_seed)
                        probe_done = True
                    mtd = behavior.select_action(
                        env, workload, r_bs, r_sat, t_prop, t=frame)
                    env.step(mtd, workload)
        if not probe_done:
            raise RuntimeError('probe bypass measurement did not run')
        # Every selected state must have 4 methods x 3 budgets native rows.
        expected_native = requested_states * len(METHODS) * len(budgets)
        if len(native_rows) != expected_native:
            raise RuntimeError(
                f'native rows {len(native_rows)} != expected {expected_native}')
        state_groups = {}
        for row in native_rows:
            key = (row['environment_seed'], row['train_seed'], row['load'],
                   row['frame'])
            state_groups.setdefault(key, set()).add(row['state_hash'])
        if any(len(values) != 1 for values in state_groups.values()):
            raise RuntimeError('state hash changed across methods or budgets')
        anytime = anytime_rows(native_rows, oracle_by_state, windows)
        anytime_summary = aggregate_anytime(anytime)
        expected_anytime = requested_states * len(METHODS) * len(windows)
        if len(anytime) != expected_anytime:
            raise RuntimeError(
                f'anytime rows {len(anytime)} != expected {expected_anytime}')
        expected_isolation = requested_states * 6
        if len(isolation_rows) != expected_isolation:
            raise RuntimeError(
                f'isolation rows {len(isolation_rows)} != '
                f'expected {expected_isolation}')
        summary = aggregate_native(native_rows)
        timings = timing_summary(native_rows)
        write_jsonl(output / 'states.jsonl', native_rows)
        write_jsonl(output / 'batches.jsonl', batch_rows)
        write_jsonl(output / 'oracle_table.jsonl', oracle_table_rows)
        write_jsonl(output / 'anytime.jsonl', anytime)
        write_json(output / 'anytime_summary.json', anytime_summary)
        write_csv(output / 'anytime_summary.csv', anytime_summary)
        write_jsonl(output / 'isolation.jsonl', isolation_rows)
        write_json(output / 'archive_compare.json', archive_checks)
        write_json(output / 'summary.json', summary)
        write_csv(output / 'summary.csv', summary)
        write_json(output / 'timing_summary.json', timings)
        write_csv(output / 'timing_summary.csv', timings)
        write_csv(output / 'timing.csv', [{
            'environment_seed': row['environment_seed'],
            'load': row['load'], 'frame': row['frame'],
            'method': row['method'], 'budget': row['budget'],
            'decision_ms': 1000.0 * row['decision_seconds'],
            **{f'{key}_ms': 1000.0 * value
               for key, value in row['timing_seconds'].items()
               if isinstance(value, (int, float))},
        } for row in native_rows])
        write_csv(output / 'metrics.csv', [{
            'environment_seed': row['environment_seed'],
            'load': row['load'], 'frame': row['frame'],
            'method': row['method'], 'budget': row['budget'],
            'final_G1': row['final_G1'], 'oracle_G1': row['oracle_G1'],
            'pool_best_G1': row['pool_best_G1'],
            'search_best_G1': row['search_best_G1'],
            'pool_gap': row['pool_gap'], 'search_gap': row['search_gap'],
            'fallback_gap': row['fallback_gap'],
            'oracle_hit': row['oracle_hit'], 'pool_hit': row['pool_hit'],
            'search_hit': row['search_hit'],
            'fallback_strict': row['fallback_strict'],
            'fallback_outside_pool': row['fallback_outside_pool'],
            'used': row['used'], 'cache_hits': row['cache_hits'],
            'truncated': row['truncated'],
            'pool_size': row['pool_size'],
            'search_visited_count': row['search_visited_count'],
            'identity_residual': row['identity_residual'],
        } for row in native_rows])
        # Required-table completeness checks are part of the exit contract.
        if not batch_rows:
            raise RuntimeError('no completed search batches were recorded')
        required_files = ['states.jsonl', 'batches.jsonl',
                          'oracle_table.jsonl', 'anytime.jsonl',
                          'anytime_summary.json', 'isolation.jsonl',
                          'archive_compare.json', 'summary.json',
                          'timing.csv', 'timing_summary.csv']
        missing = [name for name in required_files
                   if not (output / name).is_file()]
        if missing:
            raise RuntimeError(f'missing required outputs: {missing}')
        expected_archive = requested_states * len(METHODS)
        if len(archive_checks) != expected_archive:
            raise RuntimeError(
                f'archive checks {len(archive_checks)} != '
                f'expected {expected_archive}')
        formal_complete = (
            requested_states == formal_states == 240
            and count == protocol_frames
            and budgets == [4, 8, 16])
        manifest.update({
            'status': 'complete' if formal_complete else 'sampling_complete',
            'sampling_complete': True,
            'formal_240_complete': bool(formal_complete),
            'native_rows': len(native_rows),
            'oracle_rows': len(oracle_table_rows),
            'batch_rows': len(batch_rows),
            'anytime_rows': len(anytime),
            'isolation_rows': len(isolation_rows),
            'archive_checked_rows': len(archive_checks),
            'archive_mismatched_rows': sum(bool(row['mismatches'])
                                           for row in archive_checks),
            'anytime_summary_rows': len(anytime_summary),
            'thermal_condition': 'cold_start_per_budget_group',
            'expected_native_rows': expected_native,
            'expected_anytime_rows': expected_anytime,
            'expected_isolation_rows': expected_isolation,
            'controlled_groups': sorted({row['group']
                                         for row in isolation_rows}),
            'limitations': [
                'sampling_complete describes the requested prefix only; '
                'the formal 240-snapshot host run is separate',
                'the probe effect is a one-state side-channel measurement',
            ],
        })
        write_manifest()
    except Exception as exc:
        manifest.update({'status': 'failed',
                         'error': f'{type(exc).__name__}: {exc}',
                         'sampling_complete': False,
                         'formal_240_complete': False})
        write_manifest()
        raise
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--load')
    parser.add_argument('--frames', type=int)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--budgets', nargs='+', type=int,
                        default=list(DEFAULT_BUDGETS))
    parser.add_argument('--windows-ms', nargs='+', type=int,
                        default=list(DEFAULT_WINDOWS_MS))
    args = parser.parse_args(argv)
    try:
        result = run(args.reference, args.output, args.seed, args.load,
                     args.frames, args.device, args.budgets, args.windows_ms)
    except Exception as exc:
        print(json.dumps({'status': 'failed',
                          'error': f'{type(exc).__name__}: {exc}'}),
              file=sys.stderr)
        return 1
    print(json.dumps({
        'status': result['status'],
        'sampling_complete': result['sampling_complete'],
        'formal_240_complete': result['formal_240_complete'],
        'native_rows': result['native_rows'],
        'oracle_rows': result['oracle_rows'],
        'batch_rows': result['batch_rows'],
        'anytime_rows': result['anytime_rows'],
        'isolation_rows': result['isolation_rows'],
        'archive_checked_rows': result['archive_checked_rows'],
        'archive_mismatched_rows': result['archive_mismatched_rows'],
    }))
    return 0


if __name__ == '__main__':
    sys.exit(main())
