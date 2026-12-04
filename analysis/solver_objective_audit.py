"""One-step audit primitives using the production scorer and environment.

The helpers in this module deliberately keep objective values and the
continuous resource solution together.  The trajectory CLI uses them to make
the two offline oracles honest: ``Oracle_G1`` selects on the production G1
score, while ``Oracle_trueDPP`` selects on a fully evaluated one-step DPP value
computed by replaying every candidate on its own private environment copy.
"""
from __future__ import annotations

import copy
import hashlib
import json
import warnings

import numpy as np
from scipy.stats import kendalltau, spearmanr

from analysis.search_ablation import local_decisions
from analysis.solver_search_diagnostics import exhaustive_scores
from utils.lyapunov import lyapunov_drift_from_states
from utils.objective import objective_coefficients

# Timings are the only fields intentionally ignored by prefix comparisons.
# Search provenance itself (budget, visited masks, candidate counts) remains in
# the scientific record; only the wall-clock leaves are removed.
TIMING_KEYS = frozenset({
    'seconds', 'sync_seconds', 'decision_seconds', 'decision_ms',
    'verification_seconds', 'verification_ms', 'train_seconds', 'train_ms',
    'oracle_seconds', 'oracle_ms', 'wall_seconds', 'wall_ms',
    'chunk_seconds', 'chunk_ms', 'readback_seconds', 'readback_ms',
    'timing', 'timing_seconds', 'timing_ms', 'timestamp', 'timestamps',
    'started_seconds', 'finished_seconds', 'total_seconds',
})


def _canonical_mask(mask):
    return tuple(np.asarray(mask, dtype=int).ravel().tolist())


def transition(env, workload, action):
    """Execute an entire scored solution on a private copy of the state."""
    instance = copy.deepcopy(env)
    before = [np.asarray(x).copy() for x in (instance.Q_bs, instance.Q_sat,
                                              instance.E_BS)]
    sat_energies = list(instance.prepare_frame()['energies'])
    instance.step(copy.deepcopy(action), workload)
    after = [np.asarray(x).copy() for x in (instance.Q_bs, instance.Q_sat,
                                             instance.E_BS)]
    details = action['details']
    true_mode = details.get('upper_objective_mode') == 'true_dpp'
    weights = objective_coefficients(
        instance.cfg, include_paoi=(not true_mode
                                    or details.get('upper_paoi_enabled', True)))
    drift = lyapunov_drift_from_states(*before, *after,
        queue_weight=weights['queue'], energy_weight=weights['energy'])
    raw_drift = lyapunov_drift_from_states(*before, *after)
    cost_mean = float(instance.history['Cost'][-1])
    cost_sum = cost_mean * workload.size
    direct_sum = float(np.sum(details['paoi']))
    if not np.isclose(cost_sum, direct_sum, rtol=1e-12, atol=1e-12):
        raise RuntimeError('production Cost mean does not sum to task costs')
    terms = details['objective_terms']
    reconstructed = sum(float(terms[k]) for k in
                        ('queue_weighted', 'paoi_weighted', 'energy_weighted'))
    active_score = float(action['G1'])
    g1_linear = float(details['G1_linear']) if true_mode else active_score
    residual = reconstructed - g1_linear
    if not np.isclose(reconstructed, g1_linear, rtol=1e-10, atol=1e-10):
        raise RuntimeError('production G1 components do not sum to G1')
    true_dpp = drift + weights['paoi'] * cost_sum
    if not np.isfinite(true_dpp):
        raise RuntimeError('nonfinite true DPP objective')
    e_bs_total = np.asarray(details['e_bs_total'], dtype=float)
    if not all(np.all(np.isfinite(x)) for x in before + after + [e_bs_total]):
        raise RuntimeError('nonfinite before/after state or BS energy')
    if not np.isfinite(active_score):
        raise RuntimeError('nonfinite production G1 objective')
    record = {
        'G1': g1_linear, 'G1_terms': dict(terms),
        'G1_sum_residual': residual, 'weights': weights,
        'normalized_drift': drift, 'raw_drift': raw_drift,
        'normalized_quadratic_bound': float(details['normalized_drift_bound_quadratic']),
        'normalized_drift_upper_bound': float(details['normalized_lyapunov_drift_upper_bound']),
        'weighted_task_cost': weights['paoi'] * cost_sum,
        'true_dpp': true_dpp,
        'cost_sum_seconds': cost_sum, 'cost_mean_seconds': cost_mean,
        'cost_sum_residual': cost_sum - direct_sum,
        'n_tasks': int(workload.size),
        'before': dict(zip(('Q_bs_bits', 'Q_sat_bits', 'E_BS_j'),
                           (x.tolist() for x in before))),
        'after': dict(zip(('Q_bs_bits', 'Q_sat_bits', 'E_BS_j'),
                          (x.tolist() for x in after))),
        'backlog_total_mbit': float(np.sum(instance.Q_bs + instance.Q_sat) / 1e6),
        'backlog_per_user_mbit': float(np.mean(instance.Q_bs + instance.Q_sat) / 1e6),
        'backlog_mean_mbit': float(np.mean(instance.Q_bs + instance.Q_sat) / 1e6),
        'bs_node_energy_j': e_bs_total.tolist(),
        'bs_energy_sum_j': float(np.sum(e_bs_total)),
        'bs_energy_max_node_j': float(np.max(e_bs_total)),
        'bs_virtual_queue_j': np.asarray(instance.E_BS, dtype=float).tolist(),
        'bs_virtual_queue_max_j': float(np.max(instance.E_BS)),
        'sat_new_energy_j': float(details['e_sat_new']),
        'sat_total_energy_j': float(details['e_sat']),
        'sat_node_energy_j': sat_energies + ([float(details['e_sat_new'])]
            if details['e_sat_new'] > 1e-12 else []),
        'action': {k: np.asarray(action[k]).tolist()
                   for k in ('l', 'b', 'f_bs', 'f_sat')},
    }
    if true_mode:
        analytic = float(details['true_dpp'])
        if active_score != analytic or not np.isclose(
                analytic, true_dpp, rtol=1e-12, atol=1e-12):
            raise RuntimeError('production true DPP differs from replayed transition')
        record.update(upper_objective_mode='true_dpp',
                      active_score=active_score, true_dpp_analytic=analytic)
    return record


def tie_break_key(score, mask):
    """Exact lexicographic key: objective first, canonical mask second."""
    value = float(score)
    if not np.isfinite(value):
        raise ValueError('nonfinite oracle objective')
    return value, _canonical_mask(mask)


def select_oracle(rows, objective='G1', mask_field='mask'):
    """Select the exact lexicographic minimum of score and canonical mask."""
    return min(rows, key=lambda row: tie_break_key(row[objective], row[mask_field]))


def select_oracle_from_table(table, objective='G1'):
    """Select from a table keyed by canonical mask."""
    mask = min(table, key=lambda key: tie_break_key(table[key][objective], key))
    return _canonical_mask(mask), table[mask]


def true_dpp_rows(cfg, env, workload, r_bs, r_sat, propagation, table=None,
                  local=None, max_bits=12):
    """Replay every candidate on its own private copy and score true DPP.

    Returns rows sorted by canonical mask.  Exactly 64 legal masks are required
    for the official 2x3 protocol; the stronger count check is intentional so a
    truncated table can never silently change an oracle trajectory.
    """
    if table is None:
        snapshot = copy.deepcopy(env)
        snapshot.prepare_frame()
        if local is None:
            local = local_decisions(cfg, workload)
        table = exhaustive_scores(cfg, snapshot, workload, r_bs, r_sat,
                                  propagation, local, max_bits=max_bits)
    if len(table) != 64:
        raise ValueError(f'expected 64 legal actions, got {len(table)}')
    rows = []
    for mask in sorted(table):
        row = transition(env, workload, table[mask])
        row['mask'] = [int(bit) for bit in mask]
        rows.append(row)
    return rows


def true_oracle_top(rows, count=2):
    """Best rows and their true regret, using the exact oracle ordering."""
    ranked = sorted(rows, key=lambda row: tie_break_key(
        row['true_dpp'], row['mask']))
    best = float(ranked[0]['true_dpp'])
    return [{
        'rank': index + 1,
        'mask': [int(bit) for bit in row['mask']],
        'true_dpp': float(row['true_dpp']),
        'G1': float(row['G1']),
        'true_regret': float(row['true_dpp']) - best,
    } for index, row in enumerate(ranked[:count])]


def rank_summary(rows, tolerance=1e-9):
    """Report exact-rank correlations and tolerance-based best sets separately."""
    if tolerance < 0 or not rows:
        raise ValueError('nonempty rows and nonnegative tolerance required')
    g = np.array([row['G1'] for row in rows], dtype=float)
    d = np.array([row['true_dpp'] for row in rows], dtype=float)
    if not np.all(np.isfinite(g)) or not np.all(np.isfinite(d)):
        raise ValueError('nonfinite objective')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=RuntimeWarning)
        warnings.simplefilter('ignore', category=Warning)
        s = float(spearmanr(g, d).statistic)
        k = float(kendalltau(g, d, variant='b').statistic)
    gi = np.flatnonzero(g <= np.min(g) + tolerance).tolist()
    di = np.flatnonzero(d <= np.min(d) + tolerance).tolist()
    selected = int(np.argmin(g))
    return {'spearman': s if np.isfinite(s) else None,
            'kendall_tau_b': k if np.isfinite(k) else None,
            'g1_best_indices': gi, 'true_best_indices': di,
            'top1_flip': selected not in di,
            'true_loss': float(d[selected] - np.min(d)),
            'tolerance': float(tolerance),
            'g1_exact_unique': int(np.unique(g).size),
            'true_exact_unique': int(np.unique(d).size)}


def audit_state(cfg, env, workload, r_bs, r_sat, propagation, tolerance=1e-9):
    """Score and execute each legal mask separately, retaining full resources."""
    snapshot = copy.deepcopy(env)
    snapshot.prepare_frame()
    local = local_decisions(cfg, workload)
    table = exhaustive_scores(cfg, snapshot, workload, r_bs, r_sat,
                              propagation, local)
    if len(table) != 64:
        raise ValueError(f'expected 64 legal actions, got {len(table)}')
    rows = []
    for mask in sorted(table):
        row = transition(snapshot, workload, table[mask])
        row['mask'] = list(mask)
        rows.append(row)
    return {'actions': rows, 'ranking': rank_summary(rows, tolerance)}


def scientific_record(value):
    """Deep copy with wall-clock fields removed, recursively.

    Scientific fields include masks, objective terms, queues, energies, hashes
    and search provenance (including nested candidate lists).  Only timing
    leaves are dropped so an independent prefix rerun can be compared exactly.
    """
    if isinstance(value, dict):
        return {key: scientific_record(item) for key, item in value.items()
                if key not in TIMING_KEYS}
    if isinstance(value, (list, tuple)):
        return [scientific_record(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return scientific_record(value.tolist())
    return value


def canonical_json(value):
    return json.dumps(value, sort_keys=True, allow_nan=False,
                      separators=(',', ':'))


def scientific_hash(value):
    return hashlib.sha256(canonical_json(scientific_record(value)).encode()).hexdigest()


def compare_scientific(actual, expected, path=''):
    """Return exact mismatch paths between two timing-free records."""
    left = scientific_record(actual)
    right = scientific_record(expected)
    mismatches = []

    def walk(a, b, where):
        if type(a) is not type(b) and not (
                isinstance(a, (int, float)) and isinstance(b, (int, float))):
            mismatches.append({'path': where, 'actual': a, 'expected': b})
            return
        if isinstance(b, dict):
            if set(a) != set(b):
                mismatches.append({'path': where, 'actual': sorted(a),
                                   'expected': sorted(b)})
            for key in sorted(set(a) & set(b)):
                walk(a[key], b[key], f'{where}.{key}' if where else key)
            return
        if isinstance(b, list):
            if len(a) != len(b):
                mismatches.append({'path': where, 'actual': len(a),
                                   'expected': len(b)})
            for index, (x, y) in enumerate(zip(a, b)):
                walk(x, y, f'{where}[{index}]')
            return
        if a != b:
            mismatches.append({'path': where, 'actual': a, 'expected': b})

    walk(left, right, path)
    return mismatches
