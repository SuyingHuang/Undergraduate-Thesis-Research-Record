"""Cross-site closed-loop and counterfactual ranking report.

The module consumes only validated raw artifacts written by the runner.  Every
``out/raw/{scenario}_{seed}_{name}.json`` file contains the replay rows from
``analysis.v2_milestone3_policy._play`` (``rows``) and, for the two mother
trajectories, counterfactual scores (``cf``).  No environment, policy, model or
GPU is constructed here; :func:`run` is a pure reporting step.

The four confirmatory layers are

    P1 LocalEquiv_K   - LocalEquiv
    P2 CrossPool_K    - LocalEquiv_K
    P3 HierAttn       - CrossPool_K
    P4 HierAttn       - PressureRule_K4

Only the four equal-weight S1/S2 full512 contrasts enter Holm's alpha=.05
correction. Contrasts use same-seed left-minus-right differences and two-sided
Student-t 95% intervals. Negative primary and counterfactual contrasts favor
the left method.
"""
from __future__ import annotations

from collections import defaultdict
import csv
from itertools import combinations, product
import json
import math
from pathlib import Path
from statistics import fmean, stdev

import numpy as np
from scipy import stats as scipy_stats


PRIMARY_SCENARIOS = ('S1', 'S2')
SCENARIOS = ('legacy', *PRIMARY_SCENARIOS)
SEEDS = (42, 123, 456, 789, 1000)
METHODS = ('LocalEquiv', 'LocalEquiv_K', 'CrossPool_K', 'HierAttn', 'PressureRule_K4')
RANKERS = ('LocalEquiv_K', 'CrossPool_K', 'HierAttn', 'PressureRule', 'SatDelay')
SNAPSHOTS = ('online', 'frozen')
CF_METRICS = ('phase_a', 'final')
CF_MOTHERS = ('LocalEquiv_K', 'HierAttn')
HORIZONS = {'legacy': 512, 'S1': 512, 'S2': 512}
SECOND_HALF_START = 256
CF_FRAMES = range(SECOND_HALF_START, 512, 8)
TIE_TOLERANCE = 1e-12
ALPHA = 0.05

# P1..P4 are the four nested research layers.  The identifiers are stable in
# every table and in the five-line opening of the report.
PRIMARY_CONTRASTS = (
    ('P1', 'LocalEquiv_K', 'LocalEquiv'),
    ('P2', 'CrossPool_K', 'LocalEquiv_K'),
    ('P3', 'HierAttn', 'CrossPool_K'),
    ('P4', 'HierAttn', 'PressureRule_K4'),
)
EXPLORATORY_CONTRASTS = (
    ('E1', 'CrossPool_K', 'PressureRule_K4'),
    ('E2', 'LocalEquiv_K', 'PressureRule_K4'),
)
PRIMARY_METRIC = 'delay_penalty_s'

PHASES = (
    ('phase_A', 0, 128, (0,), 'BS0'),
    ('phase_B', 128, 256, (1,), 'BS1'),
    ('phase_C', 256, 384, (2,), 'BS2'),
    ('phase_D', 384, 512, (0, 1), 'BS0+BS1'),
)
WINDOWS = (('full512', 0, 512), ('second_half', SECOND_HALF_START, 512))

SUMMARY_CSV = 'closed_loop_summary.csv'
PER_SEED_CSV = 'closed_loop_per_seed.csv'
PRIMARY_CSV = 'primary_holm_comparisons.csv'
S2_PHASES_CSV = 's2_phases.csv'
CF_CSV = 'cf_fixed_k_summary.csv'
REPORT = 'report.md'
ARTIFACTS = (SUMMARY_CSV, PER_SEED_CSV, PRIMARY_CSV, S2_PHASES_CSV, CF_CSV, REPORT)

MAIN_METRICS = (
    ('delay_penalty_s', '加权完成时延惩罚 (s/任务)'),
    ('final_backlog_mbit', '帧末总积压 (Mbit)'),
    ('bs_energy_j_per_bs_frame', 'BS 能耗 (J/站/帧)'),
    ('leo_jain', '上星人数 Jain'),
    ('worst_mean_station_delay_s', '最差站时延惩罚 (s/任务)'),
    ('task_delay_completed_p95_s', '已完成任务 P95 (s)'),
    ('task_delay_completed_p99_s', '已完成任务 P99 (s)'),
    ('same_frame_completion_rate', '当帧完成率'),
)
METRICS = tuple(metric for metric, _ in MAIN_METRICS)
WINDOW_FIELDS = ('scenario', 'window', 'frame_start', 'frame_stop_exclusive', 'frames')
INTERVAL_FIELDS = ('n', 'mean', 'std', 'ci95_low', 'ci95_high', 'half_width', 't_critical')
PER_SEED_FIELDS = ('scenario', 'seed', 'window', 'method', 'frame_start',
                   'frame_stop_exclusive', 'frames', *METRICS)
SUMMARY_FIELDS = (*WINDOW_FIELDS, 'method', 'metric', *INTERVAL_FIELDS,
                  *(f'seed_{seed}' for seed in SEEDS))
PRIMARY_FIELDS = ('kind', 'comparison', 'scenario', 'window', 'metric', 'method_a', 'method_b',
                  *INTERVAL_FIELDS, 't_stat', 'df', 'p_value', 'p_holm', 'alpha',
                  'reject_holm', 'wins', 'ties', 'losses',
                  'undefined_pairs', 'holm_family', *(f'seed_{seed}' for seed in SEEDS))
PHASE_FIELDS = (*WINDOW_FIELDS, 'hotspot_stations', 'method', 'metric', *INTERVAL_FIELDS,
                *(f'seed_{seed}' for seed in SEEDS))
CF_FIELDS = ('scenario', 'mother', 'snapshot', 'metric', 'ranker_a', 'ranker_b',
             'n_seeds', 'frames_per_seed', 'n_frames', 'mean', 'std', 'ci95_low', 'ci95_high',
             'wins', 'ties', 'losses', 'tolerance',
             *(f'seed_{seed}' for seed in SEEDS))


# ---------------------------------------------------------------------------
# Small numerical helpers
# ---------------------------------------------------------------------------
def _finite(value):
    return value is not None and isinstance(value, (int, float, np.integer, np.floating)) \
        and math.isfinite(float(value))


def _clean(value):
    """Convert numpy scalars to JSON/CSV friendly values and nonfinite to None."""
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def interval(values, seeds=SEEDS):
    """Mean and paired-seed 95% Student-t interval for a seed-indexed mapping."""
    sample = [float(values[seed]) for seed in seeds
              if values.get(seed) is not None and _finite(values.get(seed))]
    n = len(sample)
    mean = fmean(sample) if sample else None
    std = stdev(sample) if n > 1 else None
    critical = float(scipy_stats.t.ppf(0.975, n - 1)) if n > 1 else None
    half = critical * std / math.sqrt(n) if n > 1 else None
    out = {'n': n, 'mean': mean, 'std': std,
           'ci95_low': mean - half if half is not None else None,
           'ci95_high': mean + half if half is not None else None,
           'half_width': half, 't_critical': critical}
    for seed in seeds:
        value = values.get(seed)
        out[f'seed_{seed}'] = _clean(value) if value is not None else None
    return out


def _seed_differences(left, right, seeds=SEEDS):
    return {seed: float(left[seed]) - float(right[seed]) for seed in seeds
            if _finite(left.get(seed)) and _finite(right.get(seed))}


def paired_difference(left, right, seeds=SEEDS, tie_tolerance=0.0):
    """Same-seed left-minus-right differences, t interval, p value and wins."""
    differences = _seed_differences(left, right, seeds)
    stats = interval(differences, seeds)
    n = stats['n']
    df = n - 1 if n > 1 else None
    t_stat = p_value = None
    if df is not None:
        mean = stats['mean']
        if stats['std'] == 0.0:
            # SciPy leaves the all-zero sample undefined. Exact equality gives p=1.
            t_stat, p_value = (0.0, 1.0) if mean == 0.0 else (math.copysign(math.inf, mean), 0.0)
        else:
            test = scipy_stats.ttest_1samp(list(differences.values()), 0.0, alternative='two-sided')
            t_stat, p_value = float(test.statistic), float(test.pvalue)
    wins = sum(value < -tie_tolerance for value in differences.values())
    ties = sum(abs(value) <= tie_tolerance for value in differences.values())
    losses = len(differences) - wins - ties
    return {**stats, 't_stat': t_stat, 'df': df, 'p_value': p_value,
            'wins': wins, 'ties': ties, 'losses': losses,
            'undefined_pairs': len(seeds) - len(differences)}


def holm(p_values, alpha=ALPHA):
    """Holm step-down adjusted p values and rejections, preserving input order."""
    indexed = [(i, float(p)) for i, p in enumerate(p_values) if p is not None and _finite(p)]
    adjusted = [None] * len(p_values)
    rejected = [False] * len(p_values)
    ordered = sorted(indexed, key=lambda item: (item[1], item[0]))
    m = len(p_values)
    running = 0.0
    for rank, (index, p_value) in enumerate(ordered):
        candidate = (m - rank) * p_value
        running = max(running, min(1.0, candidate))
        adjusted[index] = running
        rejected[index] = running <= alpha
    return adjusted, rejected


# ---------------------------------------------------------------------------
# Raw artifact loading and metric extraction
# ---------------------------------------------------------------------------
def _read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f'cannot read raw artifact {path}: {error}') from error


def _payload_rows(payload, path):
    if isinstance(payload, list):
        return payload, []
    if not isinstance(payload, dict):
        raise ValueError(f'{path}: expected an object or a row list')
    rows = payload.get('rows', payload.get('records'))
    if not isinstance(rows, list) or not rows:
        raise ValueError(f'{path}: missing nonempty rows')
    cf = payload.get('cf') or []
    if not isinstance(cf, list):
        raise ValueError(f'{path}: cf must be a list')
    return rows, cf


def load_raw(out):
    """Read every available ``raw/{scenario}_{seed}_{name}.json`` under ``out``."""
    out = Path(out)
    raw = out / 'raw'
    if not raw.is_dir():
        raise ValueError(f'missing raw directory: {raw}')
    bundles = {}
    for scenario in SCENARIOS:
        for seed in SEEDS:
            for name in METHODS:
                path = raw / f'{scenario}_{seed}_{name}.json'
                if not path.is_file():
                    continue
                payload = _read_json(path)
                rows, cf = _payload_rows(payload, path)
                if len(rows) < HORIZONS[scenario]:
                    raise ValueError(f'{path}: full512 requires at least {HORIZONS[scenario]} frames')
                bundles[(scenario, seed, name)] = {'rows': rows, 'cf': cf, 'path': path}
    if not bundles:
        raise ValueError(f'no raw artifacts found in {raw}')
    return bundles


def _task_shape(rows):
    for row in rows:
        workload = row.get('workload_bits')
        if workload is not None:
            array = np.asarray(workload)
            if array.ndim == 2:
                return tuple(array.shape)
    for row in rows:
        penalty = row.get('task_delay_penalty_s')
        if penalty is not None:
            array = np.asarray(penalty)
            if array.ndim == 2:
                return tuple(array.shape)
    return (3, 10)


def _array_from_row(row, key, shape, default=0.0):
    value = row.get(key)
    if value is None:
        return None
    array = np.asarray(value, dtype=float)
    if array.shape != shape:
        raise ValueError(f'{key}: expected shape {shape}, got {array.shape}')
    if not np.isfinite(array).all() or np.any(array < 0):
        raise ValueError(f'{key}: expected finite nonnegative values')
    return array


def _nullable_matrix(row, key, shape):
    value = row.get(key)
    if value is None:
        return None
    object_array = np.asarray(value, dtype=object)
    if object_array.shape != shape:
        raise ValueError(f'{key}: expected shape {shape}, got {object_array.shape}')
    result = np.full(shape, np.nan)
    for index in np.ndindex(shape):
        item = object_array[index]
        if item is None:
            continue
        number = float(item)
        if not math.isfinite(number) or number < 0:
            raise ValueError(f'{key}: entries must be finite nonnegative seconds or null')
        result[index] = number
    return result


def _penalty_matrix(rows, start, stop, shape):
    values = []
    for row in rows[start:stop]:
        array = _array_from_row(row, 'task_delay_penalty_s', shape)
        if array is None:
            cost = row.get('cost_mean_seconds')
            if cost is None:
                raise ValueError('rows lack task_delay_penalty_s and cost_mean_seconds')
            array = np.full(shape, float(cost))
        values.append(array)
    return np.asarray(values, dtype=float)


def _workload_matrix(rows, start, stop, shape):
    values = []
    for row in rows[start:stop]:
        array = _array_from_row(row, 'workload_bits', shape)
        if array is None:
            array = np.ones(shape)
        values.append(array)
    return np.asarray(values, dtype=float)


def _completion_summary(rows, start, stop, shape):
    """Exact completion P95/P99 and flagged same-frame rate for window births."""
    births = _workload_matrix(rows, start, stop, shape) > 0
    total = int(np.count_nonzero(births))
    exact = np.full(births.shape, np.nan)
    same = 0
    has_immediate = True
    for frame in range(start, stop):
        row = rows[frame]
        offset = frame - start
        values = _nullable_matrix(row, 'task_delay_exact_s', shape)
        if values is not None:
            exact[offset] = values
        immediate = row.get('task_immediate_complete')
        if immediate is None:
            has_immediate &= not births[offset].any()
        else:
            flags = np.asarray(immediate, dtype=bool)
            if flags.shape != shape:
                raise ValueError(f'frame {frame}: task_immediate_complete expected shape {shape}')
            same += int(np.count_nonzero(births[offset] & flags))

        for event in row.get('task_delay_resolutions') or []:
            if not isinstance(event, dict):
                raise ValueError(f'frame {frame}: task_delay_resolutions entries must be objects')
            if event.get('exact_s') is None:
                continue
            source = event.get('task_source_frame')
            station = event.get('station')
            user = event.get('user')
            if (not isinstance(source, int) or not isinstance(station, int)
                    or not isinstance(user, int)
                    or not (0 <= source < frame and 0 <= station < shape[0]
                            and 0 <= user < shape[1])):
                raise ValueError(f'frame {frame}: invalid task-delay resolution indices')
            if source >= start:
                value = float(event['exact_s'])
                if not math.isfinite(value) or value < 0:
                    raise ValueError(f'frame {frame}: invalid exact completion time')
                exact[source - start, station, user] = value

    completed_values = exact[births & np.isfinite(exact)]
    if completed_values.size:
        p95, p99 = (float(value) for value in np.quantile(completed_values, [0.95, 0.99]))
    else:
        p95 = p99 = None
    return {
        'same_frame_completion_rate': same / total if total and has_immediate else None,
        'task_delay_completed_p95_s': p95,
        'task_delay_completed_p99_s': p99,
    }

def _backlog(row):
    value = row.get('backlog_total_mbit')
    if value is not None:
        return float(value)
    after = row.get('after') or {}
    if 'Q_bs_bits' in after and 'Q_sat_bits' in after:
        return float((np.asarray(after['Q_bs_bits'], dtype=float).sum()
                      + np.asarray(after['Q_sat_bits'], dtype=float).sum()) / 1e6)
    raise ValueError('row lacks backlog_total_mbit and after queues')


def _energy(row):
    value = row.get('bs_node_energy_j')
    if value is not None:
        array = np.asarray(value, dtype=float)
        if array.ndim != 1 or not np.isfinite(array).all() or np.any(array < 0):
            raise ValueError('bs_node_energy_j must be a finite nonnegative vector')
        return array
    raise ValueError('row lacks bs_node_energy_j')


def _leo_by_bs(row):
    value = row.get('leo_users_by_bs')
    if value is not None:
        array = np.asarray(value, dtype=float)
        if array.ndim != 1 or not np.isfinite(array).all() or np.any(array < 0):
            raise ValueError('leo_users_by_bs must be a finite nonnegative vector')
        return array
    action = row.get('action') or {}
    local = np.asarray(action.get('l'), dtype=float)
    bs = np.asarray(action.get('b'), dtype=float)
    if local.ndim == 2 and bs.shape == local.shape:
        return ((local == 0) & (bs == 0)).sum(axis=1).astype(float)
    raise ValueError('row lacks leo_users_by_bs and routable action')


def window_metrics(rows, start, stop):
    """Compute all closed-loop metrics for births in ``[start, stop)``.

    Completion uses observations through the end of the window. Queue, energy
    and LEO statistics use only frames in the reporting window.
    """
    if not 0 <= start < stop <= len(rows):
        raise ValueError('window must be nonempty and inside the trajectory')
    shape = _task_shape(rows)
    selected = rows[start:stop]
    penalty = _penalty_matrix(rows, start, stop, shape)
    station_delay = penalty.mean(axis=(0, 2))
    energy = np.asarray([_energy(row) for row in selected], dtype=float)
    leo = np.asarray([_leo_by_bs(row) for row in selected], dtype=float)
    counts = leo.sum(axis=0)
    if np.any(counts):
        leo_jain = float(counts.sum() ** 2 / (len(counts) * np.dot(counts, counts)))
    else:
        leo_jain = None
    return {
        'delay_penalty_s': float(penalty.mean()),
        'final_backlog_mbit': _backlog(selected[-1]),
        'bs_energy_j_per_bs_frame': float(energy.mean()),
        'leo_jain': leo_jain,
        'worst_mean_station_delay_s': float(station_delay.max()),
        **_completion_summary(rows, start, stop, shape),
    }


def _windows_for(scenario, length):
    horizon = min(length, HORIZONS[scenario])
    full = ('full512', 0, horizon)
    second = ('second_half', min(SECOND_HALF_START, horizon // 2), horizon)
    result = [full, second]
    if scenario == 'S2':
        result.extend((name, start, stop, hotspots, label)
                      for name, start, stop, hotspots, label in PHASES if stop <= horizon)
    return result


def build_per_seed(bundles):
    """One row per scenario/seed/window/method, the unit of paired analysis."""
    records = []
    for (scenario, seed, name), bundle in sorted(bundles.items()):
        rows = bundle['rows']
        for window in _windows_for(scenario, len(rows)):
            if len(window) == 3:
                window, start, stop = window
                hotspots = None
            else:
                window, start, stop, _, _ = window
                hotspots = None
            metrics = window_metrics(rows, start, stop)
            records.append({'scenario': scenario, 'seed': seed, 'window': window,
                            'method': name, 'frame_start': start,
                            'frame_stop_exclusive': stop, 'frames': stop - start,
                            **metrics, '_hotspots': hotspots})
    return records


def _groups(records):
    grouped = defaultdict(dict)
    for row in records:
        grouped[(row['scenario'], row['window'], row['method'])][row['seed']] = row
    return grouped


def build_summary(records):
    grouped = _groups(records)
    window_order = {name: index for index, (name, _start, _stop) in enumerate(WINDOWS)}
    rows = []
    for (scenario, window, method), by_seed in sorted(
            grouped.items(), key=lambda item: (SCENARIOS.index(item[0][0]),
                                               window_order.get(item[0][1], 99),
                                               METHODS.index(item[0][2]))):
        if window not in window_order:
            continue
        example = next(iter(by_seed.values()))
        for metric in METRICS:
            values = {seed: row.get(metric) for seed, row in by_seed.items()}
            stats = interval(values)
            rows.append({'scenario': scenario, 'window': window,
                         'frame_start': example['frame_start'],
                         'frame_stop_exclusive': example['frame_stop_exclusive'],
                         'frames': example['frames'], 'method': method,
                         'metric': metric, **stats})
    return rows


def build_phases(records):
    grouped = _groups(records)
    labels = {name: label for name, _, _, _, label in PHASES}
    rows = []
    for (scenario, window, method), by_seed in sorted(grouped.items()):
        if scenario != 'S2' or window not in labels:
            continue
        example = next(iter(by_seed.values()))
        for metric in METRICS:
            values = {seed: row.get(metric) for seed, row in by_seed.items()}
            stats = interval(values)
            rows.append({'scenario': scenario, 'window': window,
                         'frame_start': example['frame_start'],
                         'frame_stop_exclusive': example['frame_stop_exclusive'],
                         'frames': example['frames'], 'hotspot_stations': labels[window],
                         'method': method, 'metric': metric, **stats})
    order = {name: i for i, (name, *_rest) in enumerate(PHASES)}
    rows.sort(key=lambda row: (order[row['window']], METHODS.index(row['method']),
                               METRICS.index(row['metric'])))
    return rows


def _seed_values(per_seed, scenario, window, method, metric):
    values = {}
    for row in per_seed:
        if (row['scenario'] == scenario and row['window'] == window
                and row['method'] == method):
            values[row['seed']] = row.get(metric)
    return values


def build_primary(per_seed):
    values = {(scenario, method): _seed_values(per_seed, scenario, 'full512', method,
                                               PRIMARY_METRIC)
              for scenario in SCENARIOS for method in METHODS}
    combined = {}
    for method in METHODS:
        s1, s2 = (values[scenario, method] for scenario in PRIMARY_SCENARIOS)
        for seed in SEEDS:
            if not (_finite(s1.get(seed)) and _finite(s2.get(seed))):
                raise ValueError(f'{method}, seed {seed}: primary tests require both S1 and S2 full512')
        combined[method] = {seed: fmean((s1[seed], s2[seed])) for seed in SEEDS}

    primary = []
    for label, left, right in PRIMARY_CONTRASTS:
        primary.append({'kind': 'primary', 'comparison': label,
                        'scenario': 'S1+S2', 'window': 'full512',
                        'metric': PRIMARY_METRIC, 'method_a': left, 'method_b': right,
                        **paired_difference(combined[left], combined[right])})
    adjusted, rejected = holm([row['p_value'] for row in primary])
    for row, padj, reject in zip(primary, adjusted, rejected):
        row.update(p_holm=padj, reject_holm=reject, alpha=ALPHA,
                   holm_family='S1+S2 equal-weight P1-P4 (4 tests)')

    descriptive = []
    for scenario in SCENARIOS:
        for kind, contrasts in (('scenario', PRIMARY_CONTRASTS),
                                ('exploratory', EXPLORATORY_CONTRASTS)):
            for label, left, right in contrasts:
                differences = _seed_differences(values[scenario, left], values[scenario, right])
                descriptive.append({'kind': kind, 'comparison': label,
                                    'scenario': scenario, 'window': 'full512',
                                    'metric': PRIMARY_METRIC, 'method_a': left, 'method_b': right,
                                    **interval(differences)})
    return primary, descriptive


# ---------------------------------------------------------------------------
# Counterfactual fixed-K comparisons
# ---------------------------------------------------------------------------
def load_cf(bundles):
    """Index shared-frame counterfactual scores by the mother trajectory name."""
    indexed = {}
    anchors = {}
    for (scenario, seed, name), bundle in bundles.items():
        if bundle['cf'] and (scenario not in PRIMARY_SCENARIOS or name not in CF_MOTHERS):
            raise ValueError(f'{bundle["path"]}: unexpected counterfactual mother trajectory')
        for item in bundle['cf']:
            if not isinstance(item, dict):
                raise ValueError(f'{bundle["path"]}: cf entries must be objects')
            missing = {'frame', 'anchor', 'snapshot', 'ranker', 'phase_a', 'final'} - set(item)
            if missing:
                raise ValueError(f'{bundle["path"]}: cf entry missing {sorted(missing)}')
            snapshot = item['snapshot']
            ranker = item['ranker']
            if snapshot not in SNAPSHOTS:
                raise ValueError(f'{bundle["path"]}: unknown cf snapshot {snapshot!r}')
            if ranker not in RANKERS:
                raise ValueError(f'{bundle["path"]}: unknown cf ranker {ranker!r}')
            frame = item['frame']
            if type(frame) is not int or frame not in CF_FRAMES:
                raise ValueError(f'{bundle["path"]}: cf frame must be in 256:512:8')
            anchor = item['anchor']
            if isinstance(anchor, bool) or not _finite(anchor) or anchor < 0:
                raise ValueError(f'{bundle["path"]}: cf anchor must be a nonnegative count')
            frame_key = (scenario, seed, name, frame)
            if anchors.setdefault(frame_key, anchor) != anchor:
                raise ValueError(f'{bundle["path"]}: inconsistent cf anchor at frame {frame}')
            value = (float(item['phase_a']), float(item['final']))
            if not all(math.isfinite(score) for score in value):
                raise ValueError(f'{bundle["path"]}: cf scores must be finite')
            key = (scenario, name, snapshot, ranker, frame, seed)
            if key in indexed and indexed[key] != value:
                raise ValueError(f'conflicting counterfactual scores for {key}')
            indexed[key] = value
    for key in product(PRIMARY_SCENARIOS, CF_MOTHERS, SNAPSHOTS, RANKERS, CF_FRAMES, SEEDS):
        if key not in indexed:
            raise ValueError(f'missing counterfactual scores for {key}')
    return indexed


def build_cf_summary(indexed):
    rows = []
    for scenario, mother, snapshot in product(PRIMARY_SCENARIOS, CF_MOTHERS, SNAPSHOTS):
        for metric_index, metric in enumerate(CF_METRICS):
            for ranker_a, ranker_b in combinations(RANKERS, 2):
                seed_means = {}
                wins = ties = losses = 0
                for seed in SEEDS:
                    differences = [
                        indexed[scenario, mother, snapshot, ranker_a, frame, seed][metric_index]
                        - indexed[scenario, mother, snapshot, ranker_b, frame, seed][metric_index]
                        for frame in CF_FRAMES
                    ]
                    seed_means[seed] = fmean(differences)
                    wins += sum(delta < -TIE_TOLERANCE for delta in differences)
                    ties += sum(abs(delta) <= TIE_TOLERANCE for delta in differences)
                    losses += sum(delta > TIE_TOLERANCE for delta in differences)
                stats = interval(seed_means)
                rows.append({
                    'scenario': scenario, 'mother': mother, 'snapshot': snapshot,
                    'metric': metric, 'ranker_a': ranker_a, 'ranker_b': ranker_b,
                    'n_seeds': stats['n'], 'frames_per_seed': len(CF_FRAMES),
                    'n_frames': len(CF_FRAMES) * stats['n'], **stats,
                    'wins': wins, 'ties': ties, 'losses': losses, 'tolerance': TIE_TOLERANCE,
                })
    return rows


# ---------------------------------------------------------------------------
# Offline table and publication
# ---------------------------------------------------------------------------
def _find_offline(out):
    candidates = (Path(out) / 'offline_summary.csv',
                  Path(out) / 'offline' / 'offline_summary.csv',
                  Path(out) / 'raw' / 'offline_summary.csv')
    for path in candidates:
        if path.is_file():
            return path
    for path in sorted(Path(out).rglob('offline_summary.csv')):
        if path.is_file():
            return path
    return None


def load_offline(out):
    path = _find_offline(out)
    if path is None:
        return [], None
    with path.open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    return rows, path


def _write_csv(path, rows, fields):
    path = Path(path)
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fields, extrasaction='ignore', lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _clean(row.get(key)) for key in fields})


def _fmt(value, digits=5):
    if value is None or not _finite(value):
        return '—'
    return f'{float(value):.{digits}g}'


def _pct(value):
    if value is None or not _finite(value):
        return '—'
    return f'{100 * float(value):.2f}%'


def _interval_text(row, format_value=_fmt):
    mean = format_value(row.get('mean'))
    if row.get('ci95_low') is None:
        return f'{mean} (n={row.get("n", 0)})'
    return (f'{mean} [{format_value(row["ci95_low"])}, {format_value(row["ci95_high"])}] '
            f'(n={row.get("n", 0)})')


def _table(headers, rows):
    lines = ['| ' + ' | '.join(headers) + ' |',
             '| ' + ' | '.join('---' for _ in headers) + ' |']
    lines.extend('| ' + ' | '.join(str(value) for value in row) + ' |' for row in rows)
    return '\n'.join(lines)


def _conclusion_lines(primary):
    lines = []
    for row in primary:
        verdict = '通过 Holm' if row['reject_holm'] else '未通过 Holm'
        lines.append(f'> **结论 {row["comparison"]}（{row["method_a"]} − {row["method_b"]}）** '
                     f'S1/S2 等权合并差 {row["mean"]:+.5g} s/任务，'
                     f'95% CI [{_fmt(row["ci95_low"])}, {_fmt(row["ci95_high"])}]，'
                     f'p_holm={_fmt(row["p_holm"])}，{verdict}。  ')
    passed = [row['comparison'] for row in primary if row['reject_holm']]
    passed_text = '（' + '、'.join(passed) + '）' if passed else ''
    lines.append(f'> **结论 5/5（Holm 总览）** 4 项主检验通过 {len(passed)} 项{passed_text}。'
                 '时延惩罚差为负表示左侧方法更好。')
    return lines


def _summary_section(summary):
    index = {(row['scenario'], row['window'], row['method'], row['metric']): row
             for row in summary}
    body = []
    for scenario in SCENARIOS:
        for window, _, _ in WINDOWS:
            for method in METHODS:
                display = []
                for metric, _label in MAIN_METRICS:
                    row = index.get((scenario, window, method, metric))
                    if row is None:
                        display.append('—')
                    else:
                        formatter = _pct if metric == 'same_frame_completion_rate' else _fmt
                        display.append(_interval_text(row, formatter))
                body.append([scenario, window, method, *display])
    return _table(('场景', '窗口', '方法', *(label for _, label in MAIN_METRICS)), body)


def _per_seed_section(per_seed):
    index = {(row['scenario'], row['window'], row['seed'], row['method']): row
             for row in per_seed}
    body = []
    for scenario in SCENARIOS:
        for window, _start, _stop in WINDOWS:
            for seed in SEEDS:
                for method in METHODS:
                    row = index.get((scenario, window, seed, method))
                    if row is None:
                        body.append([scenario, window, seed, method, '—', '—', '—', '—',
                                     '—', '—', '—', '—'])
                        continue
                    body.append([scenario, window, seed, method,
                                 _fmt(row.get('delay_penalty_s')),
                                 _fmt(row.get('final_backlog_mbit')),
                                 _fmt(row.get('bs_energy_j_per_bs_frame')),
                                 _fmt(row.get('leo_jain')),
                                 _fmt(row.get('worst_mean_station_delay_s')),
                                 _fmt(row.get('task_delay_completed_p95_s')),
                                 _fmt(row.get('task_delay_completed_p99_s')),
                                 _pct(row.get('same_frame_completion_rate'))])
    return _table(('场景', '窗口', '种子', '方法', '加权时延 s/任务', '帧末积压 Mbit',
                   'BS 能耗 J/站/帧', '上星 Jain', '最差站时延', '完成 P95', '完成 P99',
                   '当帧完成率'), body)


def _primary_section(primary):
    body = []
    for row in primary:
        body.append([row['comparison'], row['scenario'], f'{row["method_a"]} − {row["method_b"]}',
                     _fmt(row['mean']), f'[{_fmt(row["ci95_low"])}, {_fmt(row["ci95_high"])}]',
                     _fmt(row['p_value']), _fmt(row['p_holm']),
                     '是' if row['reject_holm'] else '否',
                     f'{row["wins"]}/{row["ties"]}/{row["losses"]}'])
    return _table(('层', '场景', '对比', 'Δ s/任务', '95% CI', 'p', 'p_Holm', 'Holm 通过',
                   '胜/平/负'), body)


def _descriptive_section(comparisons):
    body = []
    for row in comparisons:
        body.append([row['comparison'], row['scenario'], f'{row["method_a"]} − {row["method_b"]}',
                     _fmt(row['mean']), f'[{_fmt(row["ci95_low"])}, {_fmt(row["ci95_high"])}]',
                     row['n']])
    return _table(('比较', '场景', '对比', 'Δ s/任务', '95% CI', '配对种子数'), body)


def _means_section(summary):
    index = {(row['scenario'], row['window'], row['method'], row['metric']): row
             for row in summary}
    body = []
    for method in METHODS:
        row = [method]
        for scenario in SCENARIOS:
            cell = index.get((scenario, 'full512', method, PRIMARY_METRIC))
            row.append(_interval_text(cell) if cell else '—')
        body.append(row)
    return _table(('方法', 'legacy full512 主指标', 'S1 full512 主指标', 'S2 full512 主指标'), body)


def _phase_section(phases):
    index = {(row['window'], row['method'], row['metric']): row for row in phases}
    body = []
    for name, _start, _stop, _hotspots, label in PHASES:
        for method in METHODS:
            display = []
            for metric, _label in MAIN_METRICS:
                row = index.get((name, method, metric))
                if row is None:
                    display.append('—')
                else:
                    formatter = _pct if metric == 'same_frame_completion_rate' else _fmt
                    display.append(_interval_text(row, formatter))
            body.append([name, label, method, *display])
    return _table(('分相', '热点站', '方法', *(label for _, label in MAIN_METRICS)), body)


def _cf_section(cf_rows):
    if not cf_rows:
        return '未找到反事实 ``cf`` 记录。'
    # Every ranker pair is shown for both recorded scores.  The CSV additionally
    # carries the seed-level differences behind each CI.
    text = []
    for metric, label in (('phase_a', 'phase_a 真分'), ('final', 'final 真分')):
        body = []
        for row in cf_rows:
            if row['metric'] != metric:
                continue
            body.append([row['scenario'], row['mother'], row['snapshot'],
                         f'{row["ranker_a"]} − {row["ranker_b"]}', _fmt(row['mean']),
                         f'[{_fmt(row["ci95_low"])}, {_fmt(row["ci95_high"])}]',
                         f'{row["wins"]}/{row["ties"]}/{row["losses"]}',
                         f'{row["frames_per_seed"]}×{row["n_seeds"]}'])
        text.extend([f'### {label}', '',
                     _table(('场景', '母轨迹', '快照', '对比', 'Δ G1', '95% 种子 CI',
                             '帧胜/平/负', '每种子帧数×种子'), body), ''])
    return '\n'.join(text)


def _offline_section(offline, path):
    if not offline:
        return '未找到 `offline_summary.csv`。'
    preferred = ('name', 'seed', 'params', 'ap', 'top5', 'mae', 'mean_ms', 'p95_ms')
    columns = [column for column in preferred if column in offline[0]]
    columns.extend(column for column in offline[0] if column not in columns)
    body = [[row.get(column, '') for column in columns] for row in offline]
    text = [f'来源：`{path.name}`。', '', _table(columns, body)]
    # A compact equal-seed aggregate by name/params makes the table a summary
    # even when the source contains one row per seed.
    if {'name', 'params'} <= set(columns):
        grouped = defaultdict(lambda: defaultdict(list))
        for row in offline:
            key = (row.get('name', ''), row.get('params', ''))
            for metric in ('ap', 'top5', 'mae', 'mean_ms', 'p95_ms'):
                value = row.get(metric)
                if value not in (None, ''):
                    try:
                        grouped[key][metric].append(float(value))
                    except ValueError:
                        pass
        if grouped:
            aggregate = []
            for (name, params), values in sorted(grouped.items()):
                aggregate.append([name, params, *(f'{fmean(values[m]):.6g}' if values.get(m) else '—'
                                                  for m in ('ap', 'top5', 'mae', 'mean_ms', 'p95_ms'))])
            text.extend(['', '按 `name, params` 的等种子汇总：', '',
                         _table(('name', 'params', 'ap', 'top5', 'mae', 'mean_ms', 'p95_ms'),
                                aggregate)])
    return '\n'.join(text)


def render_report(summary, per_seed, primary, descriptive, phases, cf_rows, offline,
                  offline_path):
    text = list(_conclusion_lines(primary))
    text.extend(['', '# 跨站四层闭环与反事实排序报告', '',
                 '## 1. 离线排序汇总（offline_summary.csv）', '',
                 _offline_section(offline, offline_path), '',
                 f'配对使用五个种子（{", ".join(map(str, SEEDS))}）。'
                 f'三场景窗口为 full512 和 second_half（第 {SECOND_HALF_START}–511 帧）。'
                 '主检验在每个种子内先对每种方法的 S1、S2 full512 指标等权平均，'
                 '再以左侧方法减右侧方法。对五个差值执行双侧配对 t 检验并给出 95% CI。'
                 'Holm 校正以 α=0.05 应用于合并 P1–P4 共四项检验。', '',
                 '已完成任务 P95/P99 对窗口内产生的任务使用截至窗口末的精确完成时延'
                 '（`task_delay_exact_s` 和 `task_delay_resolutions[].exact_s`）。'
                 '当帧完成率采用 `task_immediate_complete`。',
                 '', '## 2. 主指标（均值与 95% 种子 CI）', '',
                 _summary_section(summary), '',
                 '## 3. 逐种子主指标（full512 / second_half）', '',
                 _per_seed_section(per_seed), '',
                 '## 4. 主检验与 Holm', '',
                 _primary_section(primary), '',
                 '## 5. 三场景分列的 P1–P4 与探索比较', '',
                 _descriptive_section(descriptive), '',
                 '## 6. 三场景（legacy/S1/S2）各方法的主指标均值', '',
                 _means_section(summary), '',
                 '## 7. S2 四段分相', '',
                 _phase_section(phases), '',
                 '## 8. 反事实固定 K 排序（真分差，负值表示 A 更好）', '',
                 'PressureRule 的用户压力为 '
                 '`(sum Q_bs + 非本地负荷) / Q_ref_phys / (1 + (负荷 / R_sat + prop) / tau)`。'
                 '稳态取 `256:512:8` 的 32 帧。`online` 使用各自母轨迹同一帧决策前的快照。'
                 '同一母轨迹、种子和帧的各快照及排序器共享决策锚点人数。', '',
                 _cf_section(cf_rows), '',
                 '帧胜/平/负容差为 1e-12。完整 phase_a/final、逐种子差值与区间见 '
                 f'[`{CF_CSV}`]({CF_CSV})。', '',
                 '## 9. 产物', '',
                 *(f'- [`{name}`]({name})' for name in ARTIFACTS), ''])
    return '\n'.join(text)


def run(out):
    """Read ``out/raw`` and publish all six report artifacts into ``out``.

    The function is CPU-only and performs no experiment, replay or model
    construction.  It returns a mapping from artifact name to its absolute path.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    bundles = load_raw(out)
    per_seed = build_per_seed(bundles)
    summary = build_summary(per_seed)
    phases = build_phases(per_seed)
    primary, descriptive = build_primary(per_seed)
    cf_rows = build_cf_summary(load_cf(bundles))
    offline, offline_path = load_offline(out)

    paths = {name: out / name for name in ARTIFACTS}
    _write_csv(paths[SUMMARY_CSV], summary, SUMMARY_FIELDS)
    _write_csv(paths[PER_SEED_CSV], per_seed, PER_SEED_FIELDS)
    _write_csv(paths[PRIMARY_CSV], [*primary, *descriptive], PRIMARY_FIELDS)
    _write_csv(paths[S2_PHASES_CSV], phases, PHASE_FIELDS)
    _write_csv(paths[CF_CSV], cf_rows, CF_FIELDS)
    paths[REPORT].write_text(
        render_report(summary, per_seed, primary, descriptive, phases, cf_rows,
                      offline, offline_path), encoding='utf-8')
    return {name: path.resolve() for name, path in paths.items()}
