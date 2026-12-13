"""Phase 1 candidate-mechanism report.

Read the sealed 80-job Phase 1 ablation, re-verify every chunk, replay the
physical ledgers with the P0 implementation, and publish a Chinese report plus
machine-readable tables.  The module is intentionally independent of
``analysis.phase1_candidate_search`` and of the two in-progress modules: the
sealed chunks are the only data source.

Run from the project root with::

    python -B -m analysis.phase1_candidate_report

The default run writes only inside
``results/v2_physical_scaling_20261205/phase1_candidate_ablation_5seed``.
Use ``--validate-only`` for a read-only inventory check and ``--self-check``
for the synthetic, in-memory assertion suite.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import io
import json
import math
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / 'results/v2_physical_scaling_20261205/phase1_candidate_ablation_5seed'
SCIENCE = OUT / 'science.json'

METHODS = ('Baseline', 'MultiScale', 'LoadAware', 'MultiScale_LoadAware')
SEEDS = (42, 123, 456, 789, 1000)
SCENARIOS = ('legacy', 'S1', 'S2', 'S3')
FRAMES = {'legacy': 512, 'S1': 512, 'S2': 512, 'S3': 128}
TOTAL_JOBS = len(METHODS) * len(SEEDS) * len(SCENARIOS)
TOTAL_FRAMES = sum(FRAMES[s] * len(METHODS) * len(SEEDS) for s in SCENARIOS)
PASS_WINDOW = (34, 108)
TAU = 5.0
ENERGY_SOFT_LIMIT_J = 180.0
SAT_MBIT_LIMIT = 100.0
SAT_ENERGY_LIMIT_J = 80.0
T4_975 = 2.7764451051977934

# S2 phases are the frozen exogenous phases (hotspots are zero-based BS indices).
PHASES = (
    (0, 128, (0,)),
    (128, 256, (1,)),
    (256, 384, (2,)),
    (384, 512, (0, 1)),
)

WINDOWS = {
    'legacy': (
        ('full512', 0, 512),
        ('cold64', 0, 64),
        ('warm', 128, 512),
        ('second_half', 256, 512),
    ),
    'S1': (
        ('full512', 0, 512),
        ('cold64', 0, 64),
        ('warm', 128, 512),
        ('second_half', 256, 512),
    ),
    'S2': (
        ('full512', 0, 512),
        ('cold64', 0, 64),
        ('warm', 128, 512),
        ('second_half', 256, 512),
        ('phase_0_BS0', 0, 128),
        ('phase_1_BS1', 128, 256),
        ('phase_2_BS2', 256, 384),
        ('phase_3_BS0_BS1', 384, 512),
    ),
    'S3': (
        ('pass_window', 34, 108),
        ('continuous_all', 0, 128),
    ),
}
MAIN_WINDOW = {'legacy': 'full512', 'S1': 'full512', 'S2': 'full512',
               'S3': 'pass_window'}

PHASE1_KEYS = ('method', 'pressure_bits', 'priority_station', 'multiscale_triggered',
               'load_proposed', 'load_unique', 'load_index', 'first_counts', 'first_kinds')

CORE_METRICS = (
    'delay_s',
    'backlog_mbit',
    'bs_energy_j',
    'same_frame_completion_rate',
    'overall_completion_rate',
    'delay_completed_p95_s',
    'delay_censored_p95_s',
    'total_tasks',
    'completed_tasks',
    'censored_tasks',
    'jain_leo_count',
    'jain_delay',
    'worst_delay_s',
    'worst_backlog_mbit',
    'sat_users_mean',
    'sat_users_total',
    'local_users_mean',
    'local_users_total',
    'total_served_mean',
    'unique_sat_users',
    'unique_served_users',
    'sat_user_coverage',
    'energy_max_station_j',
    'energy_over_180_rate',
    'energy_over_180_any_frame_rate',
    'hotspot_share',
    'hotspot_sat_users_mean',
    'offhotspot_sat_users_mean',
    'max_unique_actions',
    'budget_mean',
    'used_mean',
    'at_budget_rate',
    'online_total_updates',
    'online_updated_frames',
    'online_first_update_frame',
)

SEARCH_METRICS = (
    'predicted_optional_k',
    'actual_optional_users',
    'submitted_optional_k',
    'predicted_submitted_deviation',
    'predicted_submitted_abs_deviation',
    'multiscale_trigger_rate',
    'overlap_rate',
    'overlap_given_multiscale',
    'overlap_given_load',
    'first_round_has_3to5_rate',
    'all_candidates_have_3to5_rate',
    'unique_actions_mean',
    'load_index_defined_rate',
    'load_proposed_rate',
    'load_unique_rate',
    'load_unique_given_proposed',
    'load_first_win_rate',
    'load_first_win_given_unique',
    'load_selected_rate',
    'load_selected_given_unique',
    'load_selected_given_proposed',
    'load_priority_hotspot_share',
    'priority_hotspot_share',
    'priority_hotspot_share_given_load',
    'priority_station_share',
)

S3_METRICS = (
    's3_pass_frames',
    's3_pass_over_100_frames',
    's3_pass_over_100_rate',
    's3_pass_over_80_frames',
    's3_pass_over_80_rate',
    's3_pass_hard_violation_frames',
    's3_pass_mbit_mean',
    's3_pass_mbit_max',
    's3_pass_energy_mean_j',
    's3_pass_energy_max_j',
    's3_pass_queue_balance_max_mbit',
    's3_all_frames',
    's3_all_over_100_frames',
    's3_all_over_80_frames',
    's3_all_hard_violation_frames',
    's3_all_mbit_max',
    's3_all_energy_max_j',
)

# Metrics for which a larger value is the desirable direction.  All other
# effect metrics are lower-is-better.
CATEGORICAL_METRICS = {'worst_delay_station', 'worst_backlog_station'}

HIGHER_BETTER = {
    'same_frame_completion_rate',
    'overall_completion_rate',
    'jain_leo_count',
    'jain_delay',
    'sat_users_mean',
    'total_served_mean',
    'unique_sat_users',
    'unique_served_users',
    'sat_user_coverage',
    'hotspot_share',
    'hotspot_sat_users_mean',
    'first_round_has_3to5_rate',
    'all_candidates_have_3to5_rate',
    'priority_station_share',
}

EFFECT_METRICS = (
    'delay_s',
    'backlog_mbit',
    'bs_energy_j',
    'same_frame_completion_rate',
    'overall_completion_rate',
    'delay_completed_p95_s',
    'delay_censored_p95_s',
    'jain_leo_count',
    'jain_delay',
    'worst_delay_s',
    'worst_backlog_mbit',
    'sat_users_mean',
    'hotspot_share',
    'energy_over_180_rate',
    'predicted_submitted_deviation',
    'first_round_has_3to5_rate',
    'all_candidates_have_3to5_rate',
    'priority_station_share',
)

CONTRASTS = (
    'MultiScale - Baseline',
    'LoadAware - Baseline',
    'MultiScale_LoadAware - Baseline',
    'MultiScale_LoadAware - MultiScale',
    'MultiScale_LoadAware - LoadAware',
    'MultiScale main effect',
    'LoadAware main effect',
    'interaction (MultiScale_LoadAware - MultiScale - LoadAware + Baseline)',
)

METRIC_LABELS = {
    'delay_s': ('加权完成时延惩罚 delay_s', 's/任务'),
    'backlog_mbit': ('帧末全网 backlog_mbit', 'Mbit'),
    'bs_energy_j': ('BS 能耗 bs_energy_j', 'J/站/帧'),
    'same_frame_completion_rate': ('当帧完成率', ''),
    'overall_completion_rate': ('总完成率', ''),
    'delay_completed_p95_s': ('精确任务 P95', 's'),
    'delay_censored_p95_s': ('删失任务 P95', 's'),
    'jain_leo_count': ('上星计数 Jain', ''),
    'jain_delay': ('时延 Jain', ''),
    'worst_delay_s': ('最差站时延', 's'),
    'worst_backlog_mbit': ('最差站积压', 'Mbit'),
    'sat_users_mean': ('平均上星人数', '人/帧'),
    'hotspot_share': ('热点站上星份额', ''),
    'energy_over_180_rate': ('帧-站能耗>180J 比例', ''),
    'predicted_submitted_deviation': ('预测−提交人数偏差', '人'),
    'first_round_has_3to5_rate': ('首轮候选含 3–5 人比例', ''),
    'all_candidates_have_3to5_rate': ('全部候选含 3–5 人比例', ''),
    'priority_station_share': ('优先站上星人数份额', ''),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _sha(value):
    return isinstance(value, str) and len(value) == 64 and all(
        ch in '0123456789abcdef' for ch in value)


def _canonical(value):
    return json.loads(json.dumps(value, allow_nan=False))


def _checksum(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True,
                                     allow_nan=False).encode()).hexdigest()


def _np():
    try:
        import numpy as np
    except Exception as error:  # pragma: no cover - environment diagnostic
        raise RuntimeError('numpy is required for the physical replay and statistics') from error
    return np


_P0_MODULE = None
_P0_ERROR = None


def _p0():
    global _P0_MODULE, _P0_ERROR
    if _P0_MODULE is not None:
        return _P0_MODULE
    if _P0_ERROR is not None:
        raise RuntimeError('p0_report is unavailable') from _P0_ERROR
    try:
        from analysis import p0_report
    except Exception as error:  # pragma: no cover - environment diagnostic
        _P0_ERROR = error
        raise
    _P0_MODULE = p0_report
    return p0_report


def _exp():
    from analysis import p0_experiment as experiment
    return experiment


def _m3():
    # The Phase 1 contract names the P0 module's m3 binding explicitly.
    return _exp().m3


def _step2():
    return _exp().sc.step2


def _num(value):
    """Convert numpy scalars to JSON-safe numbers; undefined stays None."""
    if value is None:
        return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        result = float(value)
        return result if math.isfinite(result) else None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _finite(value):
    value = _num(value)
    return value is not None


def _mean(values):
    values = [float(v) for v in values if _finite(v)]
    return statistics.fmean(values) if values else None


def _stdev(values):
    values = [float(v) for v in values if _finite(v)]
    return statistics.stdev(values) if len(values) >= 2 else None


def _rate(numerator, denominator):
    return float(numerator) / float(denominator) if denominator else None


def _jain(values):
    values = [float(v) for v in values if _finite(v)]
    total = sum(values)
    if not values or total <= 0:
        return None
    squares = sum(v * v for v in values)
    return total * total / (len(values) * squares) if squares > 0 else None


def interval(values):
    """Five paired observations -> mean/sample-sd/two-sided 95% Student-t CI."""
    finite = [float(v) for v in values if _finite(v)]
    if len(finite) != 5:
        return {'n': len(finite), 'mean': _mean(finite), 'std': _stdev(finite),
                'ci95_low': None, 'ci95_high': None}
    try:
        result = dict(_p0().interval(finite))
    except Exception:
        mean = statistics.fmean(finite)
        std = statistics.stdev(finite)
        width = T4_975 * std / math.sqrt(5)
        result = {'n': 5, 'mean': mean, 'std': std,
                  'ci95_low': mean - width, 'ci95_high': mean + width}
    result.pop('seed_42', None)
    result.pop('seed_123', None)
    result.pop('seed_456', None)
    result.pop('seed_789', None)
    result.pop('seed_1000', None)
    return result


def summarize(values):
    """Summarize five seed values without imputing undefined entries."""
    ordered = list(values)
    finite = [float(v) for v in ordered if _finite(v)]
    n = len(finite)
    if n == 0:
        return {'n': 0, 'mean': None, 'std': None, 'ci95_low': None, 'ci95_high': None}
    if n == 5:
        base = interval(ordered)
    else:
        base = {'n': n, 'mean': statistics.fmean(finite),
                'std': statistics.stdev(finite) if n >= 2 else None,
                'ci95_low': None, 'ci95_high': None}
    base['values'] = ordered
    return base


def effects(a, b, c, d):
    """MultiScale main, LoadAware main, interaction for four methods.

    a=Baseline, b=MultiScale, c=LoadAware, d=MultiScale_LoadAware.
    """
    return ((b - a + d - c) / 2.0,
            (c - a + d - b) / 2.0,
            (d - c) - (b - a))


def _direction(metric):
    return 1.0 if metric in HIGHER_BETTER else -1.0


def _win_tie_loss(differences, metric):
    wins = ties = losses = 0
    direction = _direction(metric)
    for value in differences:
        if not _finite(value):
            continue
        value = float(value)
        if abs(value) <= 1e-12:
            ties += 1
        elif value * direction > 0:
            wins += 1
        else:
            losses += 1
    return wins, ties, losses


def _contrast_values(values, contrast):
    a, b, c, d = values
    m_main, l_main, interaction = effects(a, b, c, d)
    return {
        'MultiScale - Baseline': b - a,
        'LoadAware - Baseline': c - a,
        'MultiScale_LoadAware - Baseline': d - a,
        'MultiScale_LoadAware - MultiScale': d - b,
        'MultiScale_LoadAware - LoadAware': d - c,
        'MultiScale main effect': m_main,
        'LoadAware main effect': l_main,
        'interaction (MultiScale_LoadAware - MultiScale - LoadAware + Baseline)': interaction,
    }[contrast]


def _paired(values_a, values_b, metric):
    differences = []
    for x, y in zip(values_a, values_b):
        differences.append(float(x) - float(y) if _finite(x) and _finite(y) else None)
    summary = summarize(differences)
    wins, ties, losses = _win_tie_loss(differences, metric)
    summary.update(wins=wins, ties=ties, losses=losses,
                   values=differences, n=len([v for v in differences if _finite(v)]))
    return summary


def _seed_columns(values):
    return {'seed_%d' % seed: (float(values[i]) if i < len(values) and _finite(values[i]) else None)
            for i, seed in enumerate(SEEDS)}


def _fmt(value, digits=4):
    value = _num(value)
    if value is None:
        return '—'
    if abs(value) >= 1000:
        return '%.1f' % value
    return ('%.' + str(digits) + 'g') % value


def _fmt_pct(value, digits=1):
    value = _num(value)
    return '—' if value is None else ('%.' + str(digits) + 'f%%') % (100.0 * value)


def _fmt_mean_std(record):
    if not record or record.get('mean') is None:
        return '—'
    if record.get('std') is None:
        return _fmt(record['mean'])
    return '%s ± %s' % (_fmt(record['mean']), _fmt(record['std']))


def _fmt_ci(record):
    if not record or record.get('mean') is None:
        return '—'
    if record.get('ci95_low') is None or record.get('ci95_high') is None:
        return '%s [n=%d]' % (_fmt(record['mean']), record.get('n', 0))
    return '%s [%s, %s]' % (_fmt(record['mean']), _fmt(record['ci95_low']),
                            _fmt(record['ci95_high']))


def _fmt_wtl(record):
    if not record:
        return '—'
    return '%d/%d/%d' % (record.get('wins', 0), record.get('ties', 0),
                         record.get('losses', 0))


def _table(headers, rows):
    lines = ['| ' + ' | '.join(str(h) for h in headers) + ' |',
             '|' + '|'.join(['---'] * len(headers)) + '|']
    for row in rows:
        lines.append('| ' + ' | '.join(str(cell) for cell in row) + ' |')
    return '\n'.join(lines)


def _chunk_path(scenario, seed, method):
    return OUT / 'chunks' / scenario / ('seed%d' % seed) / ('%s.json' % method)


def _chunk_key(scenario, seed, method):
    return '%s/%d/%s' % (scenario, seed, method)


def expected_jobs():
    return [(scenario, seed, method) for scenario in SCENARIOS
            for seed in SEEDS for method in METHODS]


def _phase1(row):
    search = row.get('search_record')
    require(isinstance(search, dict), 'missing search_record at frame %r' % row.get('frame'))
    phase1 = search.get('phase1')
    require(isinstance(phase1, dict), 'missing search_record.phase1 at frame %r' % row.get('frame'))
    for key in PHASE1_KEYS:
        require(key in phase1, 'phase1 record misses %s at frame %r' % (key, row.get('frame')))
    require(phase1['method'] == row.get('method'),
            'phase1 method mismatch at frame %r' % row.get('frame'))
    return phase1


def _search(row):
    search = row.get('search_record')
    require(isinstance(search, dict), 'missing search_record')
    return search


def _score(item):
    require(isinstance(item, dict) and 'active_score' in item,
            'candidate misses active_score')
    return float(item['active_score'])


def _b_key(b):
    require(isinstance(b, (list, tuple)) and len(b) == 3, 'joint action is not 3x10')
    result = []
    for row in b:
        require(isinstance(row, (list, tuple)) and len(row) == 10,
                'joint action is not 3x10')
        result.extend(int(bool(value)) for value in row)
    return tuple(result)


def _selected_b(row):
    action = row.get('action')
    require(isinstance(action, dict) and 'b' in action, 'action.b missing')
    return action['b']


def _candidate_check(row):
    """Validate the charged path and the selected true-DPP optimum.

    ``G1`` is the linear reference score and is deliberately not compared with
    the candidate path.  The selected row's ``active_score`` must be the exact
    minimum over the path and must belong to the committed mask.
    """
    search = _search(row)
    phase1 = _phase1(row)
    path = search.get('candidate_path')
    if path is None:
        path = phase1.get('candidate_path')
    require(isinstance(path, list) and path, 'empty candidate_path')
    count = row.get('candidate_count')
    require(type(count) is int and 1 <= count <= 16,
            'candidate_count must be an int in [1, 16]')
    used = search.get('used')
    require(type(used) is int and used == count,
            'candidate ledger used must equal candidate_count')
    budget = search.get('budget')
    require(type(budget) is int and count <= budget <= 16,
            'candidate budget must be an int in [candidate_count, 16]')
    require(len(path) == count, 'candidate path length must equal candidate_count')
    keys = [_b_key(item['b']) for item in path]
    require(len(set(keys)) == count, 'duplicate joint actions in candidate path')
    require(count <= 16, 'more than 16 unique joint actions')
    scores = [_score(item) for item in path]
    require(all(math.isfinite(value) for value in scores), 'non-finite candidate score')
    selected = _b_key(_selected_b(row))
    require(selected in set(keys), 'selected joint action not in candidate path')
    chosen = _num(row.get('active_score'))
    require(chosen is not None, 'selected active_score missing')
    require(row.get('upper_objective_mode') == 'true_dpp',
            'upper_objective_mode is not true_dpp')
    require(chosen == min(scores), 'selected active_score is not the path minimum')
    require(any(key == selected and score == chosen
                for key, score in zip(keys, scores)),
            'selected mask/active_score pair is absent from the path')
    require(row.get('true_dpp_accepted') is True, 'true_dpp_accepted is not True')
    require(_num(row.get('G1')) is not None, 'G1 reference score missing')
    for field in ('physical_violations', 'physical_raw_excess'):
        ledger = row.get(field)
        require(isinstance(ledger, dict) and ledger, 'missing %s' % field)
        require(not any(ledger.values()), 'nonzero %s' % field)
    require(str(row.get('compute_device', '')).startswith('cuda'),
            'CPU compute_device in formal data: %r' % row.get('compute_device'))
    if 'fallback_selected' in row:
        require(row['fallback_selected'] is False, 'fallback selected')
    return len(set(keys)), count


def _first_round_values(values):
    result = []
    for value in values or ():
        if isinstance(value, (list, tuple)):
            result.extend(int(v) for v in value if isinstance(v, (int, float)))
        elif isinstance(value, (int, float)):
            result.append(int(value))
    return result


def _load_flags(row):
    """Extract load-proposal evidence without inventing a true-optimal label."""
    phase1 = _phase1(row)
    search = _search(row)
    proposed = bool(phase1.get('load_proposed'))
    unique = bool(phase1.get('load_unique')) and proposed
    if not proposed:
        return {'proposed': False, 'unique': False, 'first_win': False,
                'selected': False, 'defined': True, 'index_defined': False}
    if not unique:
        return {'proposed': True, 'unique': False, 'first_win': False,
                'selected': False, 'defined': True, 'index_defined': False}
    index = phase1.get('load_index')
    path = search.get('candidate_path') or phase1.get('candidate_path') or []
    counts = _first_round_values(phase1.get('first_counts'))
    kinds = list(phase1.get('first_kinds') or [])
    if index is None or not path:
        return {'proposed': True, 'unique': True, 'first_win': None,
                'selected': None, 'defined': False, 'index_defined': False}
    index = int(index)
    require(0 <= index < len(path), 'load_index outside candidate_path')
    selected_key = _b_key(_selected_b(row))
    path_key = _b_key(path[index]['b'])
    selected = path_key == selected_key
    first_win = None
    first_size = min(len(kinds) if kinds else len(counts), len(path))
    if first_size:
        load_position = None
        if index < first_size and (not kinds
                                   or str(kinds[index]).lower() == 'load'):
            load_position = index
        if load_position is None:
            load_position = next((position for position, kind
                                  in enumerate(kinds[:first_size])
                                  if str(kind).lower() == 'load'), None)
        if load_position is not None:
            # Exact lexicographic (active_score, row-major mask) winner; no
            # tolerance and therefore no near-tie can be counted as a win.
            load_key = (_score(path[load_position]),
                        _b_key(path[load_position]['b']))
            winner = min((_score(path[position]),
                          _b_key(path[position]['b']))
                         for position in range(first_size))
            first_win = load_key == winner
            selected = bool(selected or
                            _b_key(path[load_position]['b']) == selected_key)
    return {'proposed': True, 'unique': True, 'first_win': first_win,
            'selected': selected, 'defined': True, 'index_defined': True}


def _frame_hotspots(scenario, frame):
    """Return the hotspot stations of one absolute frame.

    S2 rotates by ``frame // 128`` and is therefore defined per frame even
    inside a window that crosses phase boundaries.  legacy and S3 have no
    designated hotspot.
    """
    if scenario == 'S1':
        return (0,)
    if scenario == 'S2':
        if isinstance(frame, int) and 0 <= frame < 512:
            return tuple(PHASES[frame // 128][2])
        return ()
    return ()


def _hotspot(scenario, frame):
    return _frame_hotspots(scenario, frame)


def _hotspots(scenario, start, stop=None):
    """Return a single hotspot only for one frame or one complete S2 phase.

    A window that crosses an S2 phase boundary has no single static hotspot;
    its reported shares are accumulated per frame by the callers.
    """
    if stop is None or stop - start == 1:
        return _frame_hotspots(scenario, start)
    if scenario == 'S1':
        return (0,)
    if scenario == 'S2' and stop - start == 128 and start % 128 == 0:
        return tuple(PHASES[start // 128][2])
    return ()


def _search_window_metrics(rows, start, stop, scenario):
    subset = rows[start:stop]
    total = len(subset)
    counters = {key: 0 for key in (
        'multiscale', 'overlap', 'first_round', 'all_candidates',
        'first_defined', 'all_defined',
        'load_proposed', 'load_unique', 'load_first_win', 'load_selected',
        'load_defined', 'load_unique_defined', 'load_first_defined',
        'load_selected_defined', 'load_index_defined', 'priority_defined',
        'priority_hot', 'priority_hot_given_load', 'load_priority_hot',
        'hot_defined',
    )}
    predicted = []
    actual = []
    submitted = []
    deviations = []
    absolute = []
    unique_actions = []
    budgets = []
    budget_used = []
    used = []
    priority_users = 0.0
    total_users = 0.0
    for offset, row in enumerate(subset):
        search = _search(row)
        phase1 = _phase1(row)
        triggered = bool(phase1.get('multiscale_triggered'))
        load = _load_flags(row)
        frame = int(row.get('frame', start + offset))
        hot = set(_frame_hotspots(scenario, frame))
        if hot:
            counters['hot_defined'] += 1
        if triggered:
            counters['multiscale'] += 1
        if triggered and load['proposed']:
            counters['overlap'] += 1
        first = _first_round_values(phase1.get('first_counts'))
        if isinstance(phase1.get('first_counts'), list):
            counters['first_defined'] += 1
            if any(3 <= k <= 5 for k in first):
                counters['first_round'] += 1
        all_cards = search.get('candidate_optional_cardinalities')
        if isinstance(all_cards, list):
            counters['all_defined'] += 1
            if any(isinstance(k, (int, float)) and 3 <= int(k) <= 5 for k in all_cards):
                counters['all_candidates'] += 1
        path = search.get('candidate_path') or phase1.get('candidate_path') or []
        if path:
            unique_actions.append(len({_b_key(item['b']) for item in path}))
        budget = _num(search.get('budget'))
        used_value = _num(search.get('used'))
        require(used_value is not None, 'search_record.used missing at frame %d' % frame)
        used.append(used_value)
        if budget is not None:
            budgets.append(budget)
            budget_used.append(used_value)
        if load['proposed']:
            counters['load_proposed'] += 1
        if load['unique']:
            counters['load_unique'] += 1
        if load['defined']:
            counters['load_defined'] += 1
        if load['unique'] and load['defined']:
            counters['load_unique_defined'] += 1
        if load['first_win'] is not None:
            counters['load_first_defined'] += 1
            if load['first_win']:
                counters['load_first_win'] += 1
        if load['selected'] is not None:
            counters['load_selected_defined'] += 1
            if load['selected']:
                counters['load_selected'] += 1
        if load['index_defined']:
            counters['load_index_defined'] += 1
        priority = phase1.get('priority_station')
        counts = row.get('leo_users_by_bs') or ()
        if isinstance(counts, (list, tuple)) and len(counts) == 3:
            total_users += float(sum(counts))
            if isinstance(priority, int) and not isinstance(priority, bool) and 0 <= priority < 3:
                priority_users += float(counts[priority])
        if (isinstance(priority, int) and not isinstance(priority, bool)
                and 0 <= priority < 3 and hot):
            counters['priority_defined'] += 1
            if priority in hot:
                counters['priority_hot'] += 1
                if load['proposed']:
                    counters['priority_hot_given_load'] += 1
        if (load['proposed'] and isinstance(priority, int)
                and 0 <= priority < 3 and priority in hot):
            counters['load_priority_hot'] += 1
        forecast_k = search.get('forecast_optional_k')
        if forecast_k is None:
            forecast_k = phase1.get('forecast_optional_k')
        actual_k = row.get('eligible_optional_users')
        submitted_k = row.get('selected_optional_k')
        if _finite(forecast_k):
            predicted.append(float(forecast_k))
        if _finite(actual_k):
            actual.append(float(actual_k))
        if _finite(submitted_k):
            submitted.append(float(submitted_k))
        if _finite(forecast_k) and _finite(submitted_k):
            difference = float(forecast_k) - float(submitted_k)
            deviations.append(difference)
            absolute.append(abs(difference))
    at_budget = sum(1 for b, u in zip(budgets, budget_used) if u >= b)
    return {
        'predicted_optional_k': _mean(predicted),
        'actual_optional_users': _mean(actual),
        'submitted_optional_k': _mean(submitted),
        'predicted_submitted_deviation': _mean(deviations),
        'predicted_submitted_abs_deviation': _mean(absolute),
        'multiscale_trigger_rate': _rate(counters['multiscale'], total),
        'overlap_rate': _rate(counters['overlap'], total),
        'overlap_given_multiscale': _rate(counters['overlap'], counters['multiscale']),
        'overlap_given_load': _rate(counters['overlap'], counters['load_proposed']),
        'first_round_has_3to5_rate': _rate(counters['first_round'],
                                             counters['first_defined']),
        'all_candidates_have_3to5_rate': _rate(counters['all_candidates'],
                                                counters['all_defined']),
        'unique_actions_mean': _mean(unique_actions),
        'budget_mean': _mean(budgets),
        'used_mean': _mean(used),
        'at_budget_rate': _rate(at_budget, len(budgets)),
        'load_index_defined_rate': _rate(counters['load_index_defined'], total),
        'load_proposed_rate': _rate(counters['load_proposed'], total),
        'load_unique_rate': _rate(counters['load_unique'], total),
        'load_unique_given_proposed': _rate(counters['load_unique'],
                                             counters['load_proposed']),
        'load_first_win_rate': _rate(counters['load_first_win'], total),
        'load_first_win_given_unique': _rate(counters['load_first_win'],
                                             counters['load_first_defined']),
        'load_selected_rate': _rate(counters['load_selected'], total),
        'load_selected_given_unique': _rate(counters['load_selected'],
                                            counters['load_selected_defined']),
        'load_selected_given_proposed': _rate(counters['load_selected'],
                                              counters['load_proposed']),
        'load_priority_hotspot_share': (_rate(counters['load_priority_hot'],
                                              counters['load_proposed'])
                                         if counters['hot_defined'] else None),
        'priority_hotspot_share': (_rate(counters['priority_hot'],
                                         counters['priority_defined'])
                                    if counters['hot_defined'] else None),
        'priority_hotspot_share_given_load': (_rate(counters['priority_hot_given_load'],
                                                    counters['load_proposed'])
                                              if counters['hot_defined'] else None),
        'priority_station_share': _rate(priority_users, total_users),
    }

def _window_search_rows(rows, start, stop, scenario):
    return _search_window_metrics(rows, start, stop, scenario)


def _load_inputs(document):
    """Read the sealed inputs manifest and bind it to science['identity']."""
    m3 = _m3()
    binding = document.get('inputs')
    require(isinstance(binding, dict), 'science.json has no inputs receipt')
    path = OUT / binding['path']
    _step2().check_receipt(OUT, binding, path)
    inputs = m3.read_sealed(path)
    require(_checksum(inputs) == document.get('identity'),
            'science identity is not the inputs manifest checksum')
    records = inputs.get('inputs')
    require(isinstance(records, dict), 'inputs manifest has no inputs mapping')
    for scenario in SCENARIOS:
        for seed in SEEDS:
            key = '%s/%d' % (scenario, seed)
            record = records.get(key)
            require(isinstance(record, dict), 'inputs manifest misses %s' % key)
            hashes = record.get('hashes')
            require(isinstance(hashes, list) and len(hashes) == FRAMES[scenario]
                    and all(_sha(value) for value in hashes),
                    'inputs hashes differ for %s' % key)
            require(record.get('reference_sha256') == _checksum(hashes),
                    'inputs reference checksum differs for %s' % key)
            if scenario == 'S3':
                require(record.get('pass_window') == list(PASS_WINDOW),
                        'inputs S3 pass window differs for %s' % key)
    return inputs


def load_science():
    require(SCIENCE.is_file(), 'missing sealed inventory: %s' % SCIENCE)
    m3 = _m3()
    document = m3.read_sealed(SCIENCE)
    chunks = document.get('chunks')
    require(isinstance(chunks, dict), 'science.json has no chunks mapping')
    require(_sha(document.get('identity')), 'science.json identity is not a sha256')
    expected = {_chunk_key(*job) for job in expected_jobs()}
    require(set(chunks) == expected,
            'science.json job product differs: missing=%r extra=%r' % (
                sorted(expected - set(chunks))[:5], sorted(set(chunks) - expected)[:5]))
    _load_inputs(document)
    for job in expected_jobs():
        key = _chunk_key(*job)
        binding = chunks[key]
        require(isinstance(binding, dict), 'chunk receipt is not a mapping: %s' % key)
        path = _chunk_path(*job)
        require(binding.get('path') == path.relative_to(OUT).as_posix(),
                'receipt path differs: %s' % key)
        _step2().check_receipt(OUT, binding, path)
    return document


def read_chunk(job, binding, inputs=None, identity=None):
    scenario, seed, method = job
    path = _chunk_path(*job)
    _step2().check_receipt(OUT, binding, path)
    document = _m3().read_sealed(path)
    for field in ('job', 'records', 'identity', 'weight', 'gate'):
        require(field in document, 'chunk misses %s: %s' % (field, path))
    require(document['job'] == [scenario, seed, method], 'chunk job differs: %s' % path)
    require(isinstance(document['records'], list), 'chunk records are not a list: %s' % path)
    require(len(document['records']) == FRAMES[scenario],
            'chunk frame count differs: %s' % path)
    require(_sha(document['identity']), 'identity is not a sha256: %s' % path)
    if identity is not None:
        require(document['identity'] == identity,
                'chunk identity differs from inputs checksum: %s' % path)
    require(document['gate'] not in (None, '', {}, []), 'missing gate credential: %s' % path)
    _m3().verify_gate(OUT, OUT, document['gate'])
    require(document['weight'] is None or isinstance(document['weight'], dict),
            'weight binding is not null or a mapping: %s' % path)
    if inputs is not None:
        key = '%s/%d' % (scenario, seed)
        record = inputs['inputs'][key]
        hashes = [row.get('exogenous_hash') for row in document['records']]
        require(hashes == record['hashes'],
                'chunk exogenous hashes differ from inputs: %s' % path)
        if scenario == 'S3':
            require([row.get('satellite_id') for row in document['records']]
                    == ['ISS_25544'] * FRAMES['S3'],
                    'S3 is not the single-satellite ledger: %s' % path)
    return document

def validate_rows(rows, job):
    scenario, seed, method = job
    require(len(rows) == FRAMES[scenario], 'row count differs for %r' % (job,))
    max_unique = 0
    max_candidates = 0
    devices = set()
    true_dpp = 0
    hard = 0
    updates = 0
    updated_frames = 0
    first_update = None
    for frame, row in enumerate(rows):
        require(isinstance(row, dict), 'row is not a mapping: %r %d' % (job, frame))
        require((row.get('scenario'), row.get('seed'), row.get('method'), row.get('frame'))
                == (scenario, seed, method, frame), 'row identity differs: %r %d' % (job, frame))
        require(_sha(row.get('exogenous_hash')), 'exogenous_hash is not a sha256: %r %d'
                % (job, frame))
        for field in ('workload_bits', 'channels', 'action', 'after', 'search_record',
                      'task_delay_exact_s', 'task_delay_lower_s', 'task_delay_upper_s',
                      'task_delay_resolutions', 'task_delay_penalty_s',
                      'task_transmission_s', 'task_computation_s',
                      'task_raw_residual_bits', 'task_immediate_complete',
                      'task_zeroed_events', 'cost_mean_seconds',
                      'backlog_total_mbit', 'bs_node_energy_j', 'leo_users_by_bs',
                      'local_users', 'leo_users', 'G1', 'candidate_count'):
            require(field in row, 'row misses %s: %r %d' % (field, job, frame))
        if scenario == 'S3':
            for field in ('sat_node_energy_j', 'sat_single_processed_mbit',
                          'sat_occupied', 'satellite_id'):
                require(field in row, 'S3 row misses %s: %r %d' % (field, job, frame))
            require(row.get('satellite_id') == 'ISS_25544',
                    'S3 is not the single-satellite ledger: %r %d' % (job, frame))
        phase1 = _phase1(row)
        require(isinstance(phase1.get('pressure_bits'), list)
                and all(_finite(value) for value in phase1['pressure_bits']),
                'pressure_bits differs: %r %d' % (job, frame))
        priority = phase1.get('priority_station')
        require(isinstance(priority, int) and not isinstance(priority, bool)
                and -1 <= priority < 3, 'priority_station differs: %r %d' % (job, frame))
        for key in ('multiscale_triggered', 'load_proposed', 'load_unique'):
            require(isinstance(phase1.get(key), bool), '%s is not bool: %r %d'
                    % (key, job, frame))
        require(not phase1['load_unique'] or phase1['load_proposed'],
                'load_unique without load_proposed: %r %d' % (job, frame))
        require(isinstance(phase1.get('first_counts'), list),
                'first_counts is not a list: %r %d' % (job, frame))
        require(isinstance(phase1.get('first_kinds'), list)
                and all(str(kind).lower() in ('prefix', 'load')
                        for kind in phase1['first_kinds']),
                'first_kinds differs: %r %d' % (job, frame))
        index = phase1.get('load_index')
        require(index is None or (isinstance(index, int) and not isinstance(index, bool)),
                'load_index type differs: %r %d' % (job, frame))
        unique, candidates = _candidate_check(row)
        max_unique = max(max_unique, unique)
        max_candidates = max(max_candidates, candidates)
        devices.add(str(row.get('compute_device')))
        true_dpp += 1
        for field in ('physical_violations', 'physical_raw_excess'):
            hard += sum(1 for value in row[field].values() if value)
        if frame:
            require(rows[frame - 1].get('after_state_hash') == row.get('state_hash'),
                    'broken state chain: %r %d' % (job, frame))
        update_count = int(row.get('online_updates', 0) or 0)
        if scenario == 'S3' and (update_count or row.get('online_update_frame')):
            require(PASS_WINDOW[0] <= frame < PASS_WINDOW[1],
                    'fastSD update outside the pass window: %r %d' % (job, frame))
        updates += update_count
        if update_count or row.get('online_update_frame'):
            updated_frames += 1
            if first_update is None:
                first_update = frame
    return {'frames': len(rows), 'max_unique_actions': max_unique,
            'max_candidates': max_candidates, 'devices': sorted(devices),
            'true_dpp_frames': true_dpp, 'hard_violation_entries': hard,
            'total_updates': updates, 'updated_frames': updated_frames,
            'first_update_frame': first_update}


def _weight_token(weight, seed):
    if weight is None:
        return ('none',)
    if not isinstance(weight, dict):
        return ('raw', str(weight))
    if 'seed' in weight:
        require(weight['seed'] == seed, 'weight seed differs')
    if _sha(weight.get('tensor_sha256')):
        return ('tensor', weight['tensor_sha256'])
    return ('mapping', _checksum(weight))


def verify_cross_method(hashes, identities, weights, initials, global_identity=None):
    """One exogenous tape, one global inputs identity and one weight per group."""
    groups = [(scenario, seed) for scenario in SCENARIOS for seed in SEEDS]
    details = {'groups': len(groups), 'hash_mismatches': 0,
               'identity_mismatches': 0, 'weight_mismatches': 0,
               'initial_mismatches': 0,
               'weight_tokens': sorted({str(_weight_token(weights[(s, seed, m)], seed))
                                        for s, seed in groups for m in METHODS})}
    for scenario, seed in groups:
        reference = hashes[(scenario, seed, METHODS[0])]
        for method in METHODS[1:]:
            candidate = hashes[(scenario, seed, method)]
            if candidate != reference:
                details['hash_mismatches'] += 1
                frame = next((index for index, (left, right) in
                              enumerate(zip(reference, candidate)) if left != right), None)
                raise ValueError('exogenous_hash differs across methods: %r frame %r' % (
                    (scenario, seed, method), frame))
        identity = identities[(scenario, seed, METHODS[0])]
        for method in METHODS[1:]:
            if identities[(scenario, seed, method)] != identity:
                details['identity_mismatches'] += 1
                raise ValueError('identity differs across methods: %r' % (
                    (scenario, seed, method),))
        if global_identity is not None:
            for method in METHODS:
                if identities[(scenario, seed, method)] != global_identity:
                    details['identity_mismatches'] += 1
                    raise ValueError('identity differs from inputs checksum: %r' % (
                        (scenario, seed, method),))
        tokens = [_weight_token(weights[(scenario, seed, method)], seed)
                  for method in METHODS]
        if len(set(tokens)) != 1:
            details['weight_mismatches'] += 1
            raise ValueError('weight binding differs across methods: %r' % ((scenario, seed),))
        present = [value for value in initials[(scenario, seed)].values() if value]
        if present:
            if len(present) != len(METHODS) or len(set(present)) != 1:
                details['initial_mismatches'] += 1
                raise ValueError('initial weight differs across methods: %r' %
                                 ((scenario, seed),))
        tensor = tokens[0][1] if tokens[0][0] == 'tensor' else None
        if tensor is not None:
            if not present or any(value != tensor for value in present):
                details['initial_mismatches'] += 1
                raise ValueError('initial checkpoint does not match binding: %r' %
                                 ((scenario, seed),))
    return details


P0_METRIC_KEYS = (
    'delay_s', 'backlog_mbit', 'bs_energy_j',
    'same_frame_completion_rate', 'overall_completion_rate',
    'delay_completed_p95_s', 'delay_censored_p95_s',
    'delay_completed_mean_s', 'delay_censored_mean_s',
    'total_tasks', 'completed_tasks', 'censored_tasks',
    'same_frame_completed_tasks', 'raw_strict_same_rate',
    'timeout_rate_1frame', 'timeout_rate_2frame', 'timeout_rate_3frame',
)


def _update_info(rows):
    total = 0
    updated_frames = 0
    first = None
    for row in rows:
        count = int(row.get('online_updates', 0) or 0)
        total += count
        if count or row.get('online_update_frame'):
            updated_frames += 1
            if first is None:
                first = int(row['frame'])
    return {
        'online_total_updates': total,
        'online_updated_frames': updated_frames,
        'online_first_update_frame': first,
    }


def _s3_audit_metrics(audit, start, stop, prefix):
    entries = [entry for entry in audit if start <= int(entry['frame']) < stop]
    result = {
        prefix + 'frames': len(entries),
        prefix + 'over_100_frames': None,
        prefix + 'over_100_rate': None,
        prefix + 'over_80_frames': None,
        prefix + 'over_80_rate': None,
        prefix + 'hard_violation_frames': None,
        prefix + 'mbit_mean': None,
        prefix + 'mbit_max': None,
        prefix + 'energy_mean_j': None,
        prefix + 'energy_max_j': None,
        prefix + 'queue_balance_max_mbit': None,
    }
    if not entries:
        return result
    total = len(entries)
    over100 = sum(int(entry.get('over_100', 0)) for entry in entries)
    over80 = sum(int(entry.get('over_80', 0)) for entry in entries)
    hard = sum(1 for entry in entries if int(entry.get('physical_violations', 0)))
    result.update({
        prefix + 'over_100_frames': over100,
        prefix + 'over_100_rate': _rate(over100, total),
        prefix + 'over_80_frames': over80,
        prefix + 'over_80_rate': _rate(over80, total),
        prefix + 'hard_violation_frames': hard,
        prefix + 'mbit_mean': _mean([entry.get('total_mbit') for entry in entries]),
        prefix + 'mbit_max': max(float(entry.get('total_mbit', 0.)) for entry in entries),
        prefix + 'energy_mean_j': _mean([entry.get('total_energy_j') for entry in entries]),
        prefix + 'energy_max_j': max(float(entry.get('total_energy_j', 0.)) for entry in entries),
        prefix + 'queue_balance_max_mbit': max(
            abs(float(entry.get('queue_balance_mbit', 0.))) for entry in entries),
    })
    return result


def _station_metrics(rows, exact, start, stop, hot=(), scenario=None):
    np = _np()
    subset = rows[start:stop]
    total_frames = len(subset)
    if not total_frames:
        return {}, []
    scenario = scenario or subset[0].get('scenario')
    work = np.asarray([row['workload_bits'] for row in subset], dtype=float)
    leo = np.asarray([row['leo_users_by_bs'] for row in subset], dtype=float)
    local = np.asarray([float(row['local_users']) for row in subset], dtype=float)
    b = np.asarray([row['action']['b'] for row in subset], dtype=float)
    l = np.asarray([row['action']['l'] for row in subset], dtype=float)
    qbs = np.asarray([row['after']['Q_bs_bits'] for row in subset], dtype=float)
    qsat = np.asarray([row['after']['Q_sat_bits'] for row in subset], dtype=float)
    queue = qbs + qsat
    energy = np.asarray([row['bs_node_energy_j'] for row in subset], dtype=float)
    penalty = np.asarray([row['task_delay_penalty_s'] for row in subset], dtype=float)
    delay = np.array(exact[start:stop], dtype=float)
    elapsed = (stop - np.arange(start, stop, dtype=float))[:, None, None] * TAU
    delay[delay > elapsed + 1e-9] = np.nan
    valid = work > 0
    capped = np.where(np.isfinite(delay), delay, elapsed)

    counts_mean = leo.mean(axis=0)
    total_counts = float(counts_mean.sum())
    shares = counts_mean / total_counts if total_counts > 0 else np.full(3, np.nan)
    backlog_mean = (queue.sum(axis=2) / 1e6).mean(axis=0)
    energy_mean = energy.mean(axis=0)
    energy_over = (energy > ENERGY_SOFT_LIMIT_J).mean(axis=0)
    delay_mean = []
    penalty_mean = []
    completed = []
    tasks = []
    for station in range(3):
        station_valid = valid[:, station, :]
        values = capped[:, station, :][station_valid]
        delay_mean.append(float(values.mean()) if values.size else np.nan)
        penalties = penalty[:, station, :][station_valid]
        penalty_mean.append(float(penalties.mean()) if penalties.size else np.nan)
        completed.append(int(np.count_nonzero(np.isfinite(delay[:, station, :]) & station_valid)))
        tasks.append(int(station_valid.sum()))
    delay_mean = np.asarray(delay_mean, dtype=float)
    penalty_mean = np.asarray(penalty_mean, dtype=float)

    nonlocal_tasks = (l == 0) & valid
    satellite = nonlocal_tasks & (b == 0)
    served = nonlocal_tasks
    unique_sat = int(np.count_nonzero(np.any(satellite, axis=0)))
    unique_served = int(np.count_nonzero(np.any(served, axis=0)))
    if scenario is None:
        fixed = set(hot or ())
        hot_frames = [set(fixed) for _ in subset]
    else:
        hot_frames = [set(_frame_hotspots(scenario, int(row.get('frame', start + offset))))
                      for offset, row in enumerate(subset)]
    hot_defined = [index for index, values in enumerate(hot_frames) if values]
    if hot_defined:
        numerator = sum(float(leo[index, list(hot_frames[index])].sum())
                        for index in hot_defined)
        denominator = float(leo.sum())
        hotspot_share = numerator / denominator if denominator > 0 else None
        hotspot_users = float(np.mean([leo[index, list(hot_frames[index])].sum()
                                       for index in hot_defined]))
    else:
        hotspot_share = hotspot_users = None
    off_users = (total_counts - hotspot_users) if hotspot_users is not None else None
    priority_users = 0.0
    priority_total = 0.0
    for offset, row in enumerate(subset):
        priority = (_phase1(row).get('priority_station'))
        if isinstance(priority, int) and not isinstance(priority, bool) and 0 <= priority < 3:
            priority_users += float(leo[offset, priority])
            priority_total += float(leo[offset].sum())

    jain_count = _jain(counts_mean)
    jain_delay = _jain(penalty_mean) if np.isfinite(penalty_mean).all() else None
    worst_delay = int(np.nanargmax(penalty_mean)) if np.isfinite(penalty_mean).all() else None
    worst_backlog = int(np.argmax(backlog_mean))
    aggregate = {
        'jain_leo_count': jain_count,
        'jain_delay': jain_delay,
        'worst_delay_station': worst_delay,
        'worst_delay_s': _num(penalty_mean[worst_delay]) if worst_delay is not None else None,
        'worst_backlog_station': worst_backlog,
        'worst_backlog_mbit': _num(backlog_mean[worst_backlog]),
        'sat_users_mean': float(total_counts),
        'sat_users_total': int(leo.sum()),
        'local_users_mean': float(local.mean()),
        'local_users_total': int(local.sum()),
        'total_served_mean': float(total_counts + local.mean()),
        'unique_sat_users': unique_sat,
        'unique_served_users': unique_served,
        'sat_user_coverage': _rate(unique_sat, 30),
        'energy_max_station_j': _num(energy.max()),
        'energy_over_180_rate': _num((energy > ENERGY_SOFT_LIMIT_J).mean()),
        'energy_over_180_any_frame_rate': _num(
            (energy > ENERGY_SOFT_LIMIT_J).any(axis=1).mean()),
        'hotspot_share': hotspot_share,
        'hotspot_sat_users_mean': hotspot_users,
        'offhotspot_sat_users_mean': off_users,
        'priority_station_share': _rate(priority_users, priority_total),
    }
    station_rows = []
    for station in range(3):
        station_rows.append({
            'station': 'BS%d' % station,
            'sat_users_mean': _num(counts_mean[station]),
            'sat_users_total': int(leo[:, station].sum()),
            'share': _num(shares[station]) if total_counts > 0 else None,
            'backlog_mbit': _num(backlog_mean[station]),
            'penalty_s': _num(penalty_mean[station]),
            'energy_j': _num(energy_mean[station]),
            'energy_over_180_rate': _num(energy_over[station]),
            'delay_mean_s': _num(delay_mean[station]),
            'completed_tasks': completed[station],
            'total_tasks': tasks[station],
            'frames': total_frames,
        })
    return aggregate, station_rows


def job_metrics(rows, job):
    scenario, seed, method = job
    exact, raw_residual, audit = _p0().reconstruct(rows, fixed=True,
                                                   rf=(scenario == 'S3'))
    result = {}
    station_rows = []
    for name, start, stop in WINDOWS[scenario]:
        subset = rows[start:stop]
        max_unique = max(len({_b_key(item['b']) for item in
                              (_search(row).get('candidate_path') or
                               _phase1(row).get('candidate_path') or [])})
                         for row in subset)
        measures = _p0().measures(rows, exact, raw_residual, start, stop, True)
        metrics = {key: _num(measures.get(key)) for key in P0_METRIC_KEYS}
        metrics.update(_update_info(subset))
        metrics['max_unique_actions'] = max_unique
        aggregate, stations = _station_metrics(rows, exact, start, stop,
                                               scenario=scenario)
        metrics.update(aggregate)
        metrics.update(_search_window_metrics(rows, start, stop, scenario))
        for key in S3_METRICS:
            metrics[key] = None
        if scenario == 'S3':
            if name == 'pass_window':
                metrics.update(_s3_audit_metrics(audit, start, stop, 's3_pass_'))
            else:
                metrics.update(_s3_audit_metrics(audit, start, stop, 's3_all_'))
        result[name] = metrics
        for station in stations:
            station_rows.append({'scenario': scenario, 'seed': seed,
                                 'method': method, 'window': name, **station})
    s3_rows = []
    if scenario == 'S3':
        pass_metrics = result['pass_window']
        all_metrics = result['continuous_all']
        s3_rows.append({
            'scenario': scenario, 'seed': seed, 'method': method,
            'pass_frames': pass_metrics.get('s3_pass_frames'),
            'over_100_frames': pass_metrics.get('s3_pass_over_100_frames'),
            'over_100_rate': pass_metrics.get('s3_pass_over_100_rate'),
            'over_80_frames': pass_metrics.get('s3_pass_over_80_frames'),
            'over_80_rate': pass_metrics.get('s3_pass_over_80_rate'),
            'hard_violation_frames': pass_metrics.get('s3_pass_hard_violation_frames'),
            'mbit_mean': pass_metrics.get('s3_pass_mbit_mean'),
            'mbit_max': pass_metrics.get('s3_pass_mbit_max'),
            'energy_mean_j': pass_metrics.get('s3_pass_energy_mean_j'),
            'energy_max_j': pass_metrics.get('s3_pass_energy_max_j'),
            'all_frames': all_metrics.get('s3_all_frames'),
            'all_over_100_frames': all_metrics.get('s3_all_over_100_frames'),
            'all_over_80_frames': all_metrics.get('s3_all_over_80_frames'),
            'all_hard_violation_frames': all_metrics.get('s3_all_hard_violation_frames'),
            'all_mbit_max': all_metrics.get('s3_all_mbit_max'),
            'all_energy_max_j': all_metrics.get('s3_all_energy_max_j'),
        })
    return result, station_rows, s3_rows, audit

def _all_metric_names(metrics):
    preferred = tuple(dict.fromkeys(CORE_METRICS + SEARCH_METRICS + S3_METRICS +
                                    P0_METRIC_KEYS +
                                    ('worst_delay_station', 'worst_backlog_station')))
    seen = set(preferred)
    extra = set()
    for record in metrics.values():
        extra.update(record)
    return preferred + tuple(sorted(extra - seen))


def build_statistics(metrics, metric_names):
    summary = {}
    for scenario in SCENARIOS:
        for window, _, _ in WINDOWS[scenario]:
            for method in METHODS:
                for metric in metric_names:
                    values = [metrics.get((scenario, seed, method, window), {}).get(metric)
                              for seed in SEEDS]
                    summary[(scenario, window, method, metric)] = summarize(values)
    paired = {}
    for scenario in SCENARIOS:
        for window, _, _ in WINDOWS[scenario]:
            for metric in EFFECT_METRICS:
                columns = {
                    method: [metrics.get((scenario, seed, method, window), {}).get(metric)
                             for seed in SEEDS]
                    for method in METHODS
                }
                for contrast in CONTRASTS:
                    differences = []
                    for index in range(len(SEEDS)):
                        values = [columns[method][index] for method in METHODS]
                        if not all(_finite(value) for value in values):
                            differences.append(None)
                            continue
                        differences.append(_contrast_values(
                            [float(value) for value in values], contrast))
                    record = summarize(differences)
                    wins, ties, losses = _win_tie_loss(differences, metric)
                    record.update(wins=wins, ties=ties, losses=losses,
                                  values=differences,
                                  formula=contrast)
                    paired[(scenario, window, metric, contrast)] = record
    return summary, paired


def _scalar_text(value):
    value = _num(value)
    return '' if value is None else repr(value)


def _csv_value(value):
    if value is None:
        return ''
    if isinstance(value, bool):
        return 'True' if value else 'False'
    if isinstance(value, float):
        return '' if not math.isfinite(value) else repr(float(value))
    if isinstance(value, (int, str)):
        return str(value)
    return json.dumps(value, sort_keys=True, allow_nan=False)


def _write_bytes(path, payload):
    require(OUT == PROJECT / 'results/v2_physical_scaling_20261205/phase1_candidate_ablation_5seed',
            'unexpected output root')
    _m3().write_atomic(OUT, path, payload)


def _write_csv(path, fieldnames, rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(fieldnames), lineterminator='\n',
                            extrasaction='ignore')
    writer.writeheader()
    for row in rows:
        writer.writerow({key: _csv_value(row.get(key)) for key in fieldnames})
    _write_bytes(path, stream.getvalue().encode('utf-8'))


def _summary_record(summary, scenario, window, method, metric):
    return summary.get((scenario, window, method, metric), {})


def _paired_record(paired, scenario, window, metric, contrast):
    return paired.get((scenario, window, metric, contrast), {})


def _cell(summary, scenario, window, method, metric, percent=False):
    record = _summary_record(summary, scenario, window, method, metric)
    if not percent:
        return _fmt_mean_std(record)
    digits = 4 if metric in ('overall_completion_rate', 'same_frame_completion_rate') else 1
    if record.get('mean') is None:
        return '—'
    if record.get('std') is None:
        return _fmt_pct(record['mean'], digits)
    return '%s ± %s' % (_fmt_pct(record['mean'], digits), _fmt_pct(record['std'], digits))


def _ci_cell(paired, scenario, window, metric, contrast):
    record = _paired_record(paired, scenario, window, metric, contrast)
    return '%s %s' % (_fmt_ci(record), _fmt_wtl(record))


def _statement(paired, scenario, window, metric, contrast):
    record = _paired_record(paired, scenario, window, metric, contrast)
    if not record or record.get('mean') is None:
        return '无有效配对值'
    mean = record['mean']
    low, high = record.get('ci95_low'), record.get('ci95_high')
    label = METRIC_LABELS.get(metric, (metric, ''))[0]
    text = '%s 均值差 %s' % (label, _fmt(mean))
    if low is None or high is None:
        return text + '（有效种子不足，未给区间）'
    text += '，95%% 区间 [%s, %s]' % (_fmt(low), _fmt(high))
    if low <= 0 <= high:
        return text + '；区间跨零，不能判为等效'
    if mean < 0:
        return text + '；区间不跨零，方向为下降'
    return text + '；区间不跨零，方向为上升'


def _station_names():
    return ('BS0', 'BS1', 'BS2')


def build_report(metrics, summary, paired, validation, job_rows, s3_rows,
                 station_rows, science_receipt):
    lines = []
    add = lines.append
    interaction = ('interaction (MultiScale_LoadAware - MultiScale - '
                   'LoadAware + Baseline)')
    add('# 第一阶段候选机制消融报告（5 种子）')
    add('')
    add('本报告覆盖 `Baseline`、`MultiScale`、`LoadAware`、`MultiScale_LoadAware` '
        '四组完整方法名、5 个种子（42、123、456、789、1000）、80 个闭环任务与 33280 帧。'
        '指标先在每个种子内按窗口汇总，再对 5 个种子报告均值与双侧 95% Student-t 区间；'
        '未定义值留空，不按 0 或“更低”处理。')
    add('')
    add('## 1. 数据与校验')
    add('')
    checks = [
        ['封存任务数', validation.get('chunks'), '80'],
        ['总帧数', validation.get('frames'), '33280'],
        ['候选路径最大唯一动作数', validation.get('max_unique_actions'), '≤16'],
        ['选中 active_score 为路径最小值的帧', validation.get('optimal_frames'), '全部'],
        ['true_dpp_accepted 且 upper_objective_mode=true_dpp 的帧', validation.get('true_dpp_frames'), '全部'],
        ['物理硬违约条目', validation.get('hard_violation_entries'), '0'],
        ['CPU 替代帧', validation.get('cpu_frames'), '0'],
        ['共同输入清单组', validation.get('hash_groups'), '20'],
        ['共同初始权重组', validation.get('weight_groups'), '20'],
    ]
    add(_table(('检查项', '观测', '要求'), checks))
    add('')
    add('`science.json` 的 `identity` 是输入清单 `inputs.json` 的全局 sha256，不是单条轨迹编号；'
        '已用 `m3.read_sealed`、`step2.check_receipt` 和 `m3.verify_gate` 逐项复核，'
        '每个 chunk 的 `identity` 与输入清单 checksum 一致，逐帧 `exogenous_hash` 与 '
        '`inputs["场景/种子"]["hashes"]` 一致。')
    add('')
    add('## 2. 问题一：冷启动覆盖与主窗总体表现')
    add('')
    add('主窗：`legacy`、`S1`、`S2` 为全程 512 帧，`S3` 为过境窗 [34,108)。'
        '时延为秒/任务，积压为兆比特，能耗为焦耳/基站/帧；完成率为百分比。')
    add('')
    rows = []
    for scenario in SCENARIOS:
        window = MAIN_WINDOW[scenario]
        for method in METHODS:
            rows.append([scenario, method,
                         _cell(summary, scenario, window, method, 'delay_s'),
                         _cell(summary, scenario, window, method, 'backlog_mbit'),
                         _cell(summary, scenario, window, method, 'bs_energy_j'),
                         _cell(summary, scenario, window, method, 'overall_completion_rate', True),
                         _cell(summary, scenario, window, method, 'jain_delay'),
                         _cell(summary, scenario, window, method, 'worst_delay_s')])
    add(_table(('场景', '方法', '时延（秒/任务）', '积压（兆比特）', '能耗（焦耳/基站/帧）',
                '总完成率', '时延 Jain', '最差站平均时延罚值（秒/任务）'), rows))
    add('')
    add('冷启动窗为 [0,64)。预测偏差定义为 `forecast_optional_k` 减 `selected_optional_k`，'
        '单位为人；它是预测与提交人数之差，不是最优人数标签。')
    add('')
    rows = []
    for scenario in ('legacy', 'S1', 'S2'):
        for method in ('Baseline', 'MultiScale'):
            rows.append([scenario, method,
                         _cell(summary, scenario, 'cold64', method,
                               'predicted_submitted_deviation'),
                         _cell(summary, scenario, 'cold64', method,
                               'first_round_has_3to5_rate', True),
                         _cell(summary, scenario, 'cold64', method,
                               'all_candidates_have_3to5_rate', True),
                         _cell(summary, scenario, 'cold64', method, 'delay_s')])
    add(_table(('场景', '方法', '预测−提交（人）', '首轮候选含 3–5 人比例',
                '全部候选含 3–5 人比例', '时延罚值（秒/任务）'), rows))
    add('')
    for scenario in ('legacy', 'S1', 'S2'):
        add('- **%s 冷启动（MultiScale − Baseline）**：%s；%s；%s；%s。' % (
            scenario,
            _statement(paired, scenario, 'cold64', 'predicted_submitted_deviation',
                       'MultiScale - Baseline'),
            _statement(paired, scenario, 'cold64', 'first_round_has_3to5_rate',
                       'MultiScale - Baseline'),
            _statement(paired, scenario, 'cold64', 'all_candidates_have_3to5_rate',
                       'MultiScale - Baseline'),
            _statement(paired, scenario, 'cold64', 'delay_s', 'MultiScale - Baseline')))
    add('')
    add('## 3. 问题二：S1/S2 热点份额与跨站迁移')
    add('')
    add('S1 的热点始终为基站 0。S2 按绝对帧号 `frame // 128` 逐帧取热点：'
        '[0,128) 为基站 0，[128,256) 为基站 1，[256,384) 为基站 2，'
        '[384,512) 为基站 0 与基站 1；跨相窗口也逐帧取当时热点。'
        '热点份额 = 窗口内各帧热点站上星人数之和 ÷ 窗口内全部上星人数之和，'
        '不是逐帧比值求平均。')
    add('')
    rows = []
    for method in METHODS:
        rows.append([
            method,
            _fmt_pct(_summary_record(summary, 'S1', 'full512', method, 'hotspot_share').get('mean')),
            _fmt_pct(_summary_record(summary, 'S2', 'full512', method, 'hotspot_share').get('mean')),
            _fmt_pct(_summary_record(summary, 'S2', 'phase_0_BS0', method, 'hotspot_share').get('mean')),
            _fmt_pct(_summary_record(summary, 'S2', 'phase_1_BS1', method, 'hotspot_share').get('mean')),
            _fmt_pct(_summary_record(summary, 'S2', 'phase_2_BS2', method, 'hotspot_share').get('mean')),
            _fmt_pct(_summary_record(summary, 'S2', 'phase_3_BS0_BS1', method, 'hotspot_share').get('mean')),
            _fmt_pct(_summary_record(summary, 'S1', 'full512', method, 'priority_station_share').get('mean')),
            _fmt_pct(_summary_record(summary, 'S2', 'full512', method, 'priority_station_share').get('mean')),
        ])
    add(_table(('方法', 'S1 全程 基站0', 'S2 全程逐帧热点', 'S2 相0 基站0',
                'S2 相1 基站1', 'S2 相2 基站2', 'S2 相3 基站0+1',
                'S1 优先站上星份额', 'S2 优先站上星份额'), rows))
    add('')
    for scenario in ('S1', 'S2'):
        add('- **%s（LoadAware − Baseline）**：%s；%s。' % (
            scenario,
            _statement(paired, scenario, 'full512', 'hotspot_share', 'LoadAware - Baseline'),
            _statement(paired, scenario, 'full512', 'delay_s', 'LoadAware - Baseline')))
    add('- **S2 各阶段（LoadAware − Baseline，热点份额）**：相0 %s；相1 %s；相2 %s；相3 %s。' % (
        _ci_cell(paired, 'S2', 'phase_0_BS0', 'hotspot_share', 'LoadAware - Baseline'),
        _ci_cell(paired, 'S2', 'phase_1_BS1', 'hotspot_share', 'LoadAware - Baseline'),
        _ci_cell(paired, 'S2', 'phase_2_BS2', 'hotspot_share', 'LoadAware - Baseline'),
        _ci_cell(paired, 'S2', 'phase_3_BS0_BS1', 'hotspot_share', 'LoadAware - Baseline')))
    add('- **S2 各阶段（LoadAware − Baseline，时延罚值）**：相0 %s；相1 %s；相2 %s；相3 %s。' % (
        _ci_cell(paired, 'S2', 'phase_0_BS0', 'delay_s', 'LoadAware - Baseline'),
        _ci_cell(paired, 'S2', 'phase_1_BS1', 'delay_s', 'LoadAware - Baseline'),
        _ci_cell(paired, 'S2', 'phase_2_BS2', 'delay_s', 'LoadAware - Baseline'),
        _ci_cell(paired, 'S2', 'phase_3_BS0_BS1', 'delay_s', 'LoadAware - Baseline')))
    add('- 站点份额单独列为该站上星人数 ÷ 全部上星人数；积压采用 `Q_bs_bits + Q_sat_bits`；'
        '时延 Jain 与最差站都按三站平均 `task_delay_penalty_s` 计算，未对站号求平均。')
    add('- 热点份额相近只能说明份额接近，不能单独证明“未跟随”；本报告不据此推断跟随机制。')
    add('')
    add('## 4. 问题三：交互、主效应与组合相对单机制')
    add('')
    add('交互项为 `MultiScale_LoadAware - MultiScale - LoadAware + Baseline`。'
        '对越低越好的指标，负值表示额外降低，正值表示抵消；区间跨零只说明未检出方向，不判等效。')
    add('')
    rows = []
    for scenario in ('legacy', 'S1', 'S2'):
        window = MAIN_WINDOW[scenario]
        for metric in ('delay_s', 'overall_completion_rate'):
            rows.append([scenario, METRIC_LABELS.get(metric, (metric, ''))[0],
                         _ci_cell(paired, scenario, window, metric, interaction),
                         _ci_cell(paired, scenario, window, metric, 'MultiScale main effect'),
                         _ci_cell(paired, scenario, window, metric, 'LoadAware main effect'),
                         _ci_cell(paired, scenario, window, metric,
                                  'MultiScale_LoadAware - MultiScale'),
                         _ci_cell(paired, scenario, window, metric,
                                  'MultiScale_LoadAware - LoadAware')])
    add(_table(('场景', '指标', '交互项 [95% 区间] 胜/平/负', 'MultiScale 主效应',
                'LoadAware 主效应', '组合 − MultiScale', '组合 − LoadAware'), rows))
    add('')
    add('积压与能耗的交互项、两个主效应及组合相对单机制的区间在 `paired.csv` 与 `effects.csv` 中'
        '逐项给出；未用单步探索作为进入下一阶段的阈值。')
    add('')
    add('## 5. 问题四：legacy 的能耗与公平代价')
    add('')
    add('百分比为超过 180 焦耳/基站/帧的帧-站比例；最差站罚值为三站平均 '
        '`task_delay_penalty_s` 的最大值。')
    add('')
    rows = []
    for method in METHODS:
        worst_record = _summary_record(summary, 'legacy', 'full512', method, 'worst_delay_station')
        worst_values = [int(value) for value in (worst_record.get('values') or []) if _finite(value)]
        worst_label = ('—' if not worst_values else
                       ('基站%d' % worst_values[0] if len(set(worst_values)) == 1 else '多种'))
        rows.append([method,
                     _cell(summary, 'legacy', 'full512', method, 'bs_energy_j'),
                     _cell(summary, 'legacy', 'full512', method, 'energy_over_180_rate', True),
                     _cell(summary, 'legacy', 'full512', method, 'jain_leo_count'),
                     _cell(summary, 'legacy', 'full512', method, 'jain_delay'),
                     worst_label,
                     _cell(summary, 'legacy', 'full512', method, 'worst_delay_s')])
    add(_table(('方法', '能耗（焦耳/基站/帧）', '能耗>180 焦耳比例', '上星计数 Jain',
                '时延 Jain', '最差站', '最差站罚值（秒/任务）'), rows))
    add('')
    add('- **legacy（MultiScale_LoadAware − Baseline）**：%s；%s；%s。' % (
        _statement(paired, 'legacy', 'full512', 'bs_energy_j',
                   'MultiScale_LoadAware - Baseline'),
        _statement(paired, 'legacy', 'full512', 'jain_delay',
                   'MultiScale_LoadAware - Baseline'),
        _statement(paired, 'legacy', 'full512', 'worst_delay_s',
                   'MultiScale_LoadAware - Baseline')))
    add('')
    add('## 6. 问题五：S3 单星账本与硬违约')
    add('')
    add('S3 全部 128 帧使用单星共享账本；RF 过境窗为 [34,108)，只有该窗口内的 fastSD '
        '过境更新。过境统计分母为每方法 5 个种子 × 74 帧 = 370 帧，'
        '全程统计分母为 5 × 128 = 640 帧；两者不混用。')
    add('')
    rows = []
    for method in METHODS:
        selected = [row for row in s3_rows if row['method'] == method]
        frames = sum(int(row.get('pass_frames') or 0) for row in selected)
        over100 = sum(int(row.get('over_100_frames') or 0) for row in selected)
        over80 = sum(int(row.get('over_80_frames') or 0) for row in selected)
        hard = sum(int(row.get('hard_violation_frames') or 0) for row in selected)
        all_frames = sum(int(row.get('all_frames') or 0) for row in selected)
        all_over100 = sum(int(row.get('all_over_100_frames') or 0) for row in selected)
        all_over80 = sum(int(row.get('all_over_80_frames') or 0) for row in selected)
        all_hard = sum(int(row.get('all_hard_violation_frames') or 0) for row in selected)
        rows.append([method, frames, hard, over100, _fmt_pct(_rate(over100, frames)),
                     over80, _fmt_pct(_rate(over80, frames)),
                     _cell(summary, 'S3', 'pass_window', method, 's3_pass_mbit_max'),
                     _cell(summary, 'S3', 'pass_window', method, 's3_pass_energy_max_j'),
                     all_frames, all_over100, all_over80, all_hard])
    add(_table(('方法', '过境帧', '过境硬违约帧', '>100 兆比特帧', '>100 比例',
                '>80 焦耳帧', '>80 比例', '过境单星峰值均值（兆比特）',
                '过境单星峰值均值（焦耳）', '全程帧', '全程>100 帧',
                '全程>80 帧', '全程硬违约帧'), rows))
    add('')
    add('- **S3（MultiScale_LoadAware − Baseline）**：%s；%s；%s。' % (
        _statement(paired, 'S3', 'pass_window', 'delay_s',
                   'MultiScale_LoadAware - Baseline'),
        _statement(paired, 'S3', 'pass_window', 'backlog_mbit',
                   'MultiScale_LoadAware - Baseline'),
        _statement(paired, 'S3', 'pass_window', 'bs_energy_j',
                   'MultiScale_LoadAware - Baseline')))
    add('- 空白表示该窗口未定义或没有观测，不当作 0，也不据此判为低违约或低时延。')
    add('')
    add('## 7. 输出与方法')
    add('')
    add('- `per_seed.csv`、`summary.csv`、`paired.csv`、`effects.csv`、`diagnostics.csv`、'
        '`stations.csv`、`jobs.csv`、`s3_single_sat.csv`、`validation.csv` 覆盖全部四组、'
        '全部种子与全部窗口，未做选择性筛选。')
    add('- 输出只写入结果目录；单方法区间为 5 个种子上的均值置信区间，差值和交互为 5 个种子的配对区间，'
        '均为双侧 95% Student-t(df=4)，未做多重校正。时延 Jain 按各站正工作量任务的平均加权完成时延惩罚计算。'
        '正文只涉及第一阶段。')
    add('')
    add('science.json 收据：`%s`（%d 字节）。' % (
        science_receipt.get('path'), science_receipt.get('bytes', 0)))
    return '\n'.join(lines)


def collect(measure=True):
    science = load_science()
    inputs = _load_inputs(science)
    receipts = science['chunks']
    metrics = {}
    station_rows = []
    job_rows = []
    s3_rows = []
    hashes = {}
    identities = {}
    weights = {}
    initial_values = {}
    total_frames = 0
    max_unique = 0
    max_candidates = 0
    true_dpp_frames = 0
    hard_entries = 0
    for job in expected_jobs():
        scenario, seed, method = job
        key = _chunk_key(*job)
        document = read_chunk(job, receipts[key], inputs, science['identity'])
        rows = document['records']
        info = validate_rows(rows, job)
        total_frames += info['frames']
        max_unique = max(max_unique, info['max_unique_actions'])
        max_candidates = max(max_candidates, info['max_candidates'])
        true_dpp_frames += info['true_dpp_frames']
        hard_entries += info['hard_violation_entries']
        hashes[job] = [row['exogenous_hash'] for row in rows]
        identities[job] = document['identity']
        weights[job] = document['weight']
        initial_values[job] = rows[0].get('initial_parameter_sha256')
        job_rows.append({
            'scenario': scenario, 'seed': seed, 'method': method,
            'frames': info['frames'], 'identity': document['identity'],
            'weight_present': int(document['weight'] is not None),
            'initial_parameter_sha256': rows[0].get('initial_parameter_sha256'),
            'devices': ','.join(info['devices']),
            'max_unique_actions': info['max_unique_actions'],
            'max_candidates': info['max_candidates'],
            'true_dpp_frames': info['true_dpp_frames'],
            'hard_violation_entries': info['hard_violation_entries'],
            'total_updates': info['total_updates'],
            'updated_frames': info['updated_frames'],
            'first_update_frame': info['first_update_frame'],
            'updated': int(bool(info['total_updates'] or info['updated_frames'])),
        })
        if measure:
            result, stations, single_sat, _audit = job_metrics(rows, job)
            for window, record in result.items():
                metrics[(scenario, seed, method, window)] = record
            station_rows.extend(stations)
            s3_rows.extend(single_sat)
        del rows, document
    initial_groups = {group: {method: initial_values[(group[0], group[1], method)]
                              for method in METHODS}
                      for group in [(scenario, seed) for scenario in SCENARIOS
                                    for seed in SEEDS]}
    cross = verify_cross_method(hashes, identities, weights, initial_groups,
                                science['identity'])
    validation = {
        'chunks': len(receipts),
        'frames': total_frames,
        'max_unique_actions': max_unique,
        'max_candidates': max_candidates,
        'optimal_frames': total_frames,
        'true_dpp_frames': true_dpp_frames,
        'hard_violation_entries': hard_entries,
        'cpu_frames': 0,
        'hash_groups': cross['groups'],
        'weight_groups': cross['groups'],
        'hash_mismatches': cross['hash_mismatches'],
        'identity_mismatches': cross['identity_mismatches'],
        'weight_mismatches': cross['weight_mismatches'],
        'initial_mismatches': cross['initial_mismatches'],
        'identity': science['identity'],
        'inputs_receipt': science['inputs'],
        'frames_by_scenario': {scenario: FRAMES[scenario] for scenario in SCENARIOS},
    }
    return {'science': science, 'metrics': metrics, 'stations': station_rows,
            'jobs': job_rows, 's3': s3_rows, 'validation': validation}


def _record_seed_columns(record):
    values = record.get('values') or []
    return _seed_columns(values)


def _summary_rows(summary, metric_names):
    rows = []
    for scenario in SCENARIOS:
        for window, _, _ in WINDOWS[scenario]:
            for method in METHODS:
                for metric in metric_names:
                    record = _summary_record(summary, scenario, window, method, metric)
                    categorical = metric in CATEGORICAL_METRICS
                    row = {
                        'scenario': scenario, 'window': window, 'method': method,
                        'metric': metric,
                        'unit': METRIC_LABELS.get(metric, ('', ''))[1],
                        'higher_better': int(metric in HIGHER_BETTER),
                        'n': record.get('n'),
                        'mean': None if categorical else record.get('mean'),
                        'std': None if categorical else record.get('std'),
                        'ci95_low': None if categorical else record.get('ci95_low'),
                        'ci95_high': None if categorical else record.get('ci95_high'),
                    }
                    row.update(_record_seed_columns(record))
                    rows.append(row)
    return rows


def _per_seed_rows(metrics, metric_names):
    rows = []
    for scenario in SCENARIOS:
        for window, _, _ in WINDOWS[scenario]:
            for method in METHODS:
                for seed in SEEDS:
                    record = metrics.get((scenario, seed, method, window), {})
                    for metric in metric_names:
                        rows.append({
                            'scenario': scenario, 'seed': seed, 'method': method,
                            'window': window, 'metric': metric,
                            'unit': METRIC_LABELS.get(metric, ('', ''))[1],
                            'higher_better': int(metric in HIGHER_BETTER),
                            'value': record.get(metric),
                        })
    return rows


def _paired_rows(paired, only_composite=False):
    composite = {
        'MultiScale main effect',
        'LoadAware main effect',
        'interaction (MultiScale_LoadAware - MultiScale - LoadAware + Baseline)',
    }
    rows = []
    for scenario in SCENARIOS:
        for window, _, _ in WINDOWS[scenario]:
            for metric in EFFECT_METRICS:
                for contrast in CONTRASTS:
                    if only_composite and contrast not in composite:
                        continue
                    record = _paired_record(paired, scenario, window, metric, contrast)
                    if not record:
                        continue
                    row = {
                        'scenario': scenario, 'window': window, 'metric': metric,
                        'contrast': contrast, 'formula': contrast,
                        'unit': METRIC_LABELS.get(metric, ('', ''))[1],
                        'higher_better': int(metric in HIGHER_BETTER),
                        'n': record.get('n'), 'mean': record.get('mean'),
                        'std': record.get('std'), 'ci95_low': record.get('ci95_low'),
                        'ci95_high': record.get('ci95_high'),
                        'wins': record.get('wins'), 'ties': record.get('ties'),
                        'losses': record.get('losses'),
                    }
                    row.update(_record_seed_columns(record))
                    rows.append(row)
    return rows


def _diagnostic_rows(summary):
    names = SEARCH_METRICS + ('online_total_updates', 'online_updated_frames',
                              'online_first_update_frame')
    rows = []
    for scenario in SCENARIOS:
        for window, _, _ in WINDOWS[scenario]:
            for method in METHODS:
                for metric in names:
                    record = _summary_record(summary, scenario, window, method, metric)
                    row = {
                        'scenario': scenario, 'window': window, 'method': method,
                        'metric': metric, 'n': record.get('n'),
                        'mean': record.get('mean'), 'std': record.get('std'),
                        'ci95_low': record.get('ci95_low'),
                        'ci95_high': record.get('ci95_high'),
                    }
                    row.update(_record_seed_columns(record))
                    rows.append(row)
    return rows


def _validation_rows(validation):
    return [
        {'check': 'sealed_chunks', 'observed': validation['chunks'], 'required': 80,
         'status': 'pass' if validation['chunks'] == 80 else 'fail'},
        {'check': 'frames', 'observed': validation['frames'], 'required': 33280,
         'status': 'pass' if validation['frames'] == 33280 else 'fail'},
        {'check': 'max_unique_actions', 'observed': validation['max_unique_actions'],
         'required': '<=16', 'status': 'pass' if validation['max_unique_actions'] <= 16 else 'fail'},
        {'check': 'max_candidates', 'observed': validation['max_candidates'],
         'required': 'reported (unique actions are capped at 16)', 'status': 'pass'},
        {'check': 'optimal_frames', 'observed': validation['optimal_frames'],
         'required': validation['frames'],
         'status': 'pass' if validation['optimal_frames'] == validation['frames'] else 'fail'},
        {'check': 'true_dpp_frames', 'observed': validation['true_dpp_frames'],
         'required': validation['frames'],
         'status': 'pass' if validation['true_dpp_frames'] == validation['frames'] else 'fail'},
        {'check': 'hard_violation_entries', 'observed': validation['hard_violation_entries'],
         'required': 0, 'status': 'pass' if not validation['hard_violation_entries'] else 'fail'},
        {'check': 'cpu_frames', 'observed': validation['cpu_frames'], 'required': 0,
         'status': 'pass' if not validation['cpu_frames'] else 'fail'},
        {'check': 'hash_groups', 'observed': validation['hash_groups'], 'required': 20,
         'status': 'pass' if validation['hash_groups'] == 20 else 'fail'},
        {'check': 'weight_groups', 'observed': validation['weight_groups'], 'required': 20,
         'status': 'pass' if validation['weight_groups'] == 20 else 'fail'},
        {'check': 'science_identity', 'observed': validation.get('identity'),
         'required': 'sha256(inputs manifest)',
         'status': 'pass' if _sha(validation.get('identity')) else 'fail'},
    ]


def write_outputs(data):
    metrics = data['metrics']
    metric_names = _all_metric_names(metrics)
    summary, paired = build_statistics(metrics, metric_names)
    science_receipt = _m3().receipt(OUT, SCIENCE)
    report = build_report(metrics, summary, paired, data['validation'],
                          data['jobs'], data['s3'], data['stations'],
                          science_receipt)
    _write_bytes(OUT / 'report.md', report.encode('utf-8'))

    _write_csv(OUT / 'per_seed.csv',
               ('scenario', 'seed', 'method', 'window', 'metric', 'unit',
                'higher_better', 'value'),
               _per_seed_rows(metrics, metric_names))
    summary_fields = ('scenario', 'window', 'method', 'metric', 'unit',
                      'higher_better', 'n', 'mean', 'std', 'ci95_low', 'ci95_high',
                      'seed_42', 'seed_123', 'seed_456', 'seed_789', 'seed_1000')
    _write_csv(OUT / 'summary.csv', summary_fields,
               _summary_rows(summary, metric_names))
    paired_fields = ('scenario', 'window', 'metric', 'contrast', 'formula', 'unit',
                     'higher_better', 'n', 'mean', 'std', 'ci95_low', 'ci95_high',
                     'wins', 'ties', 'losses', 'seed_42', 'seed_123', 'seed_456',
                     'seed_789', 'seed_1000')
    _write_csv(OUT / 'paired.csv', paired_fields, _paired_rows(paired))
    _write_csv(OUT / 'effects.csv', paired_fields, _paired_rows(paired, only_composite=True))
    _write_csv(OUT / 'diagnostics.csv',
               ('scenario', 'window', 'method', 'metric', 'n', 'mean', 'std',
                'ci95_low', 'ci95_high', 'seed_42', 'seed_123', 'seed_456',
                'seed_789', 'seed_1000'),
               _diagnostic_rows(summary))
    station_fields = ('scenario', 'window', 'method', 'station', 'frames',
                      'sat_users_mean', 'sat_users_total', 'share', 'backlog_mbit', 'penalty_s',
                      'energy_j', 'energy_over_180_rate', 'delay_mean_s',
                      'completed_tasks', 'total_tasks')
    _write_csv(OUT / 'stations.csv', station_fields, data['stations'])
    job_fields = ('scenario', 'seed', 'method', 'frames', 'identity', 'weight_present',
                  'initial_parameter_sha256', 'devices', 'max_unique_actions',
                  'max_candidates', 'true_dpp_frames', 'hard_violation_entries',
                  'total_updates', 'updated_frames', 'first_update_frame', 'updated')
    _write_csv(OUT / 'jobs.csv', job_fields, data['jobs'])
    s3_fields = ('scenario', 'seed', 'method', 'pass_frames', 'over_100_frames',
                 'over_100_rate', 'over_80_frames', 'over_80_rate',
                 'hard_violation_frames', 'mbit_mean', 'mbit_max', 'energy_mean_j',
                 'energy_max_j', 'all_frames', 'all_over_100_frames',
                 'all_over_80_frames', 'all_hard_violation_frames',
                 'all_mbit_max', 'all_energy_max_j')
    _write_csv(OUT / 's3_single_sat.csv', s3_fields, data['s3'])
    _write_csv(OUT / 'validation.csv',
               ('check', 'observed', 'required', 'status'),
               _validation_rows(data['validation']))

    outputs = [OUT / 'report.md', OUT / 'per_seed.csv', OUT / 'summary.csv',
               OUT / 'paired.csv', OUT / 'effects.csv', OUT / 'diagnostics.csv',
               OUT / 'stations.csv', OUT / 'jobs.csv', OUT / 's3_single_sat.csv',
               OUT / 'validation.csv']
    manifest = {
        'schema': 'phase1-candidate-report-v1',
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'out': str(OUT),
        'science': science_receipt,
        'validation': data['validation'],
        'files': {path.name: _m3().receipt(OUT, path) for path in outputs},
    }
    _write_bytes(OUT / 'manifest.json',
                 (json.dumps(manifest, sort_keys=True, indent=2,
                             allow_nan=False) + '\n').encode('utf-8'))
    return summary, paired, manifest


def self_check():
    """Small in-memory assertions for the protocol-critical helpers."""
    assert METHODS == ('Baseline', 'MultiScale', 'LoadAware', 'MultiScale_LoadAware')
    assert SEEDS == (42, 123, 456, 789, 1000)
    assert len(expected_jobs()) == 80
    assert sum(FRAMES[s] * len(METHODS) * len(SEEDS) for s in SCENARIOS) == 33280
    assert TOTAL_JOBS == 80 and TOTAL_FRAMES == 33280
    assert _checksum([1, 2]) == _checksum([1, 2])
    assert _num(float('nan')) is None
    assert _num(float('inf')) is None
    assert _rate(1, 0) is None
    assert _jain([1, 1, 1]) == 1.0
    m_main, l_main, interaction = effects(1.0, 3.0, 2.0, 6.0)
    assert abs(m_main - 3.0) < 1e-12
    assert abs(l_main - 2.0) < 1e-12
    assert abs(interaction - 2.0) < 1e-12
    record = summarize([1.0, 2.0, 3.0, 4.0, 5.0])
    assert record['n'] == 5 and abs(record['mean'] - 3.0) < 1e-12
    assert abs(record['std'] - 1.5811388300841898) < 1e-12
    assert record['ci95_low'] is not None
    assert _win_tie_loss([-1.0, 1.0, 0.0], 'delay_s') == (1, 1, 1)
    assert _win_tie_loss([1.0, -1.0], 'overall_completion_rate') == (1, 0, 1)

    # S2 rotates the hotspot per absolute frame, including cross-phase windows.
    expected_hotspots = {
        0: (0,), 127: (0,), 128: (1,), 255: (1,), 256: (2,),
        383: (2,), 384: (0, 1), 511: (0, 1),
    }
    for frame, expected in expected_hotspots.items():
        assert _frame_hotspots('S2', frame) == expected
        assert _hotspots('S2', frame) == expected
    assert _hotspots('S2', 0, 512) == ()
    assert _frame_hotspots('S1', 300) == (0,)
    assert _frame_hotspots('legacy', 0) == ()
    assert _frame_hotspots('S3', 34) == ()
    assert _first_round_values([[3, 4], 5, ('x',)]) == [3, 4, 5]

    # The selected true-DPP score is active_score, not the linear G1 reference.
    selected = [[0, 1] + [0] * 8 for _ in range(3)]
    prefix = [[0] * 10 for _ in range(3)]
    other = [[1] + [0] * 9 for _ in range(3)]
    path = [{'b': selected, 'active_score': 0.8012462},
            {'b': prefix, 'active_score': 0.9},
            {'b': other, 'active_score': 1.2}]
    row = {
        'method': 'MultiScale_LoadAware', 'scenario': 'S1', 'frame': 0,
        'G1': 0.5685586, 'active_score': 0.8012462,
        'upper_objective_mode': 'true_dpp', 'true_dpp_accepted': True,
        'action': {'b': selected, 'l': [[1] * 10 for _ in range(3)]},
        'physical_violations': {'x': False}, 'physical_raw_excess': {'x': False},
        'compute_device': 'cuda:0', 'candidate_count': 3,
        'leo_users_by_bs': [5, 3, 2],
        'search_record': {
            'used': 3, 'budget': 16, 'candidate_path': path,
            'candidate_optional_cardinalities': [4, 5, 6],
            'forecast_optional_k': 4,
            'phase1': {'method': 'MultiScale_LoadAware',
                       'pressure_bits': [1., 2., 3.],
                       'priority_station': 0,
                       'multiscale_triggered': True,
                       'load_proposed': True, 'load_unique': True,
                       'load_index': 0, 'first_counts': [5, 4, 3],
                       'first_kinds': ['load', 'prefix', 'prefix'],
                       'predicted_optional_k': 9}},
        'eligible_optional_users': 5, 'selected_optional_k': 3,
    }
    unique, candidates = _candidate_check(row)
    assert (unique, candidates) == (3, 3)
    assert row['active_score'] != row['G1']
    flags = _load_flags(row)
    assert flags == {'proposed': True, 'unique': True, 'first_win': True,
                     'selected': True, 'defined': True, 'index_defined': True}
    metrics = _search_window_metrics([row], 0, 1, 'S1')
    assert metrics['multiscale_trigger_rate'] == 1.0
    assert metrics['load_proposed_rate'] == 1.0
    assert metrics['load_unique_given_proposed'] == 1.0
    assert metrics['load_first_win_given_unique'] == 1.0
    assert metrics['load_selected_given_unique'] == 1.0
    assert metrics['priority_hotspot_share'] == 1.0
    assert metrics['priority_station_share'] == 0.5
    assert metrics['predicted_submitted_deviation'] == 1.0

    # A score tie is broken by the row-major mask, never by a tolerance.
    tied = copy.deepcopy(row)
    tied['search_record']['candidate_path'][1]['active_score'] = 0.8012462
    tied['search_record']['phase1']['first_counts'] = [4, 5, 3]
    assert _load_flags(tied)['first_win'] is False

    # S2 frame 128 has hotspot BS1; priority BS0 is defined but not hot.
    shifted = copy.deepcopy(row)
    shifted['scenario'] = 'S2'
    shifted['frame'] = 128
    shifted['search_record']['phase1']['priority_station'] = 0
    assert _search_window_metrics([shifted], 0, 1, 'S2')['priority_hotspot_share'] == 0.0
    shifted['search_record']['phase1']['priority_station'] = 1
    assert _search_window_metrics([shifted], 0, 1, 'S2')['priority_hotspot_share'] == 1.0
    assert _search_window_metrics([row], 0, 1, 'legacy')['priority_hotspot_share'] is None

    bad = copy.deepcopy(row)
    bad['active_score'] = 0.9
    try:
        _candidate_check(bad)
    except ValueError:
        pass
    else:
        raise AssertionError('active_score mismatch was accepted')
    bad = copy.deepcopy(row)
    bad['upper_objective_mode'] = 'linear'
    try:
        _candidate_check(bad)
    except ValueError:
        pass
    else:
        raise AssertionError('linear objective was accepted')
    bad = copy.deepcopy(row)
    bad['search_record']['candidate_path'][1]['b'] = selected
    try:
        _candidate_check(bad)
    except ValueError:
        pass
    else:
        raise AssertionError('duplicate candidate mask was accepted')
    bad = copy.deepcopy(row)
    bad['search_record']['used'] = 2
    try:
        _candidate_check(bad)
    except ValueError:
        pass
    else:
        raise AssertionError('used/path mismatch was accepted')

    validation = {
        'chunks': 80, 'frames': 33280, 'max_unique_actions': 16,
        'max_candidates': 16, 'optimal_frames': 33280, 'true_dpp_frames': 33280,
        'hard_violation_entries': 0, 'cpu_frames': 0, 'hash_groups': 20,
        'weight_groups': 20, 'identity': 'a' * 64,
    }
    checks = _validation_rows(validation)
    assert not any(item['check'] == 'identity_recomputed' for item in checks)
    assert any(item['check'] == 'science_identity' for item in checks)
    s3 = _s3_audit_metrics([
        {'frame': 34, 'over_100': 0, 'over_80': 0, 'physical_violations': 0,
         'total_mbit': 1.0, 'total_energy_j': 1.0, 'queue_balance_mbit': 0.0},
        {'frame': 35, 'over_100': 1, 'over_80': 1, 'physical_violations': 2,
         'total_mbit': 2.0, 'total_energy_j': 2.0, 'queue_balance_mbit': 0.0},
    ], 34, 108, 's3_pass_')
    assert s3['s3_pass_frames'] == 2 and s3['s3_pass_hard_violation_frames'] == 1
    assert _s3_audit_metrics([], 34, 108, 's3_pass_')['s3_pass_frames'] == 0
    assert _s3_audit_metrics([], 34, 108, 's3_pass_')['s3_pass_mbit_max'] is None
    print('self-check: all in-memory assertions passed')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-check', action='store_true',
                        help='run in-memory synthetic assertions, write nothing')
    parser.add_argument('--validate-only', action='store_true',
                        help='verify seals, receipts, jobs and frames, write nothing')
    args = parser.parse_args(argv)
    if args.self_check:
        self_check()
        return 0
    try:
        data = collect(measure=not args.validate_only)
    except ValueError as error:
        print('ERROR: %s' % error, file=sys.stderr)
        return 2
    if args.validate_only:
        print(json.dumps(data['validation'], sort_keys=True, indent=2))
        return 0
    summary, paired, manifest = write_outputs(data)
    print(json.dumps({'jobs': len(data['jobs']), 'frames': data['validation']['frames'],
                      'files': sorted(manifest['files']),
                      'summary_rows': len(summary), 'paired_rows': len(paired)},
                     sort_keys=True, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
