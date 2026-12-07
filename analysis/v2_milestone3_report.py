"""Milestone 3 statistics and publication from validated closed-loop rows."""
from __future__ import annotations

from collections.abc import Mapping
import csv
from functools import lru_cache
import hashlib
from importlib import import_module
from io import BytesIO, StringIO
from itertools import combinations
import json
from math import ceil, floor, isfinite, sqrt
from numbers import Integral, Real
from pathlib import Path
from statistics import fmean, stdev

import numpy as np

PROFILE_WINDOW = (64, 96)
PROFILE_METHODS = ('LocalEquiv_hybrid_b16_onlineSD', 'HierAttn_hybrid_b16_onlineSD',
                   'ResMLP_hybrid_b16', 'C_trueDPP_b16', 'LDA_trueDPP')
TRACKING_METHODS = ('MTD', 'C_trueDPP_b16', 'LocalEquiv_hybrid_b16_onlineSD',
                    'HierAttn_hybrid_b16_onlineSD', 'LDA_trueDPP')
LATENCY_LIMIT_MS = 150
TRACKING_FRAMES = 16
TASK_SHAPE = (3, 10)
FIGURES = ('s1_asymmetric_comparison', 's2_tidal_tracking', 's2_tidal_phase_bars',
           's3_rf_fastsd_comparison')
S1_SUMMARY_CSV = 's1_asymmetric_summary.csv'
S1_PAIRED_CSV = 's1_pair_differences.csv'
S2_SUMMARY_CSV = 's2_tidal_summary.csv'
S2_PHASES_CSV = 's2_tidal_phases.csv'
S3_SUMMARY_CSV = 's3_rf_fastsd_summary.csv'
S1_LATENCY_CSV = 's1_serial_latency.csv'
TABLES = (S1_SUMMARY_CSV, S1_PAIRED_CSV, S2_SUMMARY_CSV, S2_PHASES_CSV, S3_SUMMARY_CSV,
          S1_LATENCY_CSV)
ARTIFACTS = ('report.md', *TABLES, *(f'{name}.{ext}' for name in FIGURES for ext in ('png', 'pdf')))
METRICS = {
    'delay_penalty_s': 'Mean task PAoI penalty (s/task)',
    'pooled_task_penalty_p95_s': 'Pooled task penalty P95 (s)',
    'task_delay_p95_lower_s': 'Accumulated task delay P95 lower bound (s)',
    'task_delay_p95_upper_s': 'Accumulated task delay P95 upper bound (s)',
    'delay_jain': 'Jain index of station mean penalties',
    'worst_mean_station_delay_s': 'Worst station mean penalty (s/task)',
    'worst_mean_station_backlog_mbit': 'Worst station mean backlog (Mbit)',
    'mean_backlog_mbit': 'Mean network backlog (Mbit)',
    'bs_energy_j_per_bs_frame': 'Mean BS energy (J/station/frame)',
    'bs_virtual_mean_j': 'Mean BS virtual-energy queue (J)',
    'hotspot_leo_share': 'Hotspot share of LEO assignments',
    'uplink_mean_transmission_s': 'Selected uplink mean transmission (s)',
    'uplink_mean_computation_s': 'Selected uplink mean current-task service (s)',
    'uplink_transmission_share': 'Transmission share of measured components',
}
S1_PLOT_METRICS = ('delay_penalty_s', 'mean_backlog_mbit', 'worst_mean_station_backlog_mbit',
                   'delay_jain', 'bs_energy_j_per_bs_frame', 'hotspot_leo_share')
S2_PHASE_METRICS = ('hotspot_leo_share', 'delay_penalty_s', 'mean_backlog_mbit',
                    'worst_mean_station_delay_s')
S3_METRIC_LABELS = {
    'delay_penalty_s': METRICS['delay_penalty_s'],
    'mean_backlog_mbit': METRICS['mean_backlog_mbit'],
    'pooled_task_penalty_p95_s': METRICS['pooled_task_penalty_p95_s'],
    'bs_energy_j_per_bs_frame': METRICS['bs_energy_j_per_bs_frame'],
    'decision_mean_ms': 'Mean decision time (ms/frame)',
    'frame_elapsed_mean_ms': 'Mean end-to-end time (ms/frame)',
}
PAIR_METRICS = tuple(metric for metric in METRICS if metric not in
                     ('task_delay_p95_lower_s', 'task_delay_p95_upper_s', 'uplink_transmission_share'))
RF_PAIR_METRICS = (*PAIR_METRICS, 'decision_mean_ms', 'frame_elapsed_mean_ms')
TIMING_FIELDS = {'decision': 'decision_ms', 'frame_elapsed': 'frame_elapsed_ms',
                 'training': 'training_ms', 'dnn_forward': 'dnn_forward_ms'}
OPTIONAL_TIMING = ('frame_elapsed_ms', 'dnn_forward_ms')
TIMING_METRICS = ('mean_ms', 'p95_ms', 'le_150_ms_rate')
STATION_METRICS = tuple(f'bs{bs}_{field}' for bs in range(3) for field in
                        ('delay_penalty_s', 'mean_backlog_mbit', 'leo_assignments'))
AUX_METRICS = (*STATION_METRICS, 'leo_assignments', 'hotspot_leo_assignments', 'uplink_tasks',
               'uplink_transmission_sum_s', 'uplink_computation_sum_s', 'task_delay_tasks',
               'task_delay_supplied_bounds', 'task_delay_finite_upper_tasks',
               'task_delay_open_upper_tasks', 'task_delay_exact_tasks',
               'mean_candidate_count', 'max_candidate_count', 'online_updates',
               'online_optimizer_steps', 'online_update_frames', 'training_total_ms',
               'training_ms_per_window_frame',
               *(f'{prefix}_{metric}' for prefix in TIMING_FIELDS for metric in TIMING_METRICS))
WINDOW_FIELDS = ('scenario', 'window', 'frame_start', 'frame_stop_exclusive', 'frames')
STATS_FIELDS = ('n', 'mean', 'std', 'ci95_low', 'ci95_high', 'half_width', 't_critical')
PAIR_FIELDS = ('method_a', 'method_b', 'preferred_direction', 'wins', 'ties', 'losses',
               'undefined_pairs')
RF_TIMING_FIELDS = ('archive_timing', 'online_updates', 'online_optimizer_steps',
                    'online_update_frames', 'pass_online_updates', 'pass_online_optimizer_steps',
                    'pass_online_update_frames', 'first_update_frame',
                    'first_eligible_changed_decision_frame', 'first_changed_route_frame',
                    'training_total_ms', 'pass_training_total_ms', 'training_ms_per_pass_frame',
                    'training_ms_per_whole_frame', 'pass_training_ms_per_whole_frame')


def _scenarios():
    return import_module('analysis.v2_milestone3_scenarios')


def _phases(spec):
    """Return (phase name, start, stop, base stations), in chronological order."""
    names = ('phase_A', 'phase_B', 'phase_C', 'phase_D')
    expected = tuple((i * 128, (i + 1) * 128, hotspot)
                     for i, hotspot in enumerate(((0,), (1,), (2,), (0, 1))))
    source = spec.PHASES
    entries = source.items() if isinstance(source, Mapping) else enumerate(source)
    normalized = []
    for key, entry in entries:
        if isinstance(entry, Mapping):
            start = entry.get('start', entry.get('frame_start'))
            stop = entry.get('stop', entry.get('frame_stop_exclusive'))
            hotspot = entry.get('hotspots', entry.get('hotspot'))
        elif isinstance(key, tuple) and len(key) == 2:
            start, stop = key
            hotspot = entry
        elif len(entry) == 2:
            (start, stop), hotspot = entry
        elif len(entry) == 3 and isinstance(entry[1], (tuple, list)):
            _, (start, stop), hotspot = entry
        else:
            start, stop, hotspot = entry[-3:]
        normalized.append((start, stop, tuple(hotspot)))
    if tuple(sorted(normalized)) != expected:
        raise ValueError('S2 phase table does not match the four bound windows and hotspots')
    return tuple((name, *phase) for name, phase in zip(names, expected, strict=True))


def windows(scenario, frames, *, smoke=False):
    """Complete official windows with explicit labels for shorter smoke windows."""
    spec = _scenarios()
    horizon = spec.HORIZONS[scenario]
    if not 0 < frames <= horizon or (frames != horizon and not smoke):
        raise ValueError(f'{scenario}: invalid {frames}-frame horizon')
    if scenario == spec.S3:
        start, stop = spec.PASS_WINDOW
        if (horizon, start, stop) != (128, 34, 108):
            raise ValueError('S3 requires the bound 128-frame RF protocol with pass [34,108)')
        bounds = {'continuous_all' if frames == horizon else 'smoke_prefix': (0, frames)}
        if frames >= start:
            bounds['pre_pass'] = (0, start)
        if frames >= stop:
            bounds['pass_window'] = (start, stop)
        if frames == horizon:
            bounds['post_pass'] = (stop, horizon)
        return bounds
    if frames < horizon:
        bounds = {'smoke_prefix': (0, frames)}
        if frames > 1:
            bounds['smoke_prefix_second_half'] = (frames // 2, frames)
    else:
        bounds = {'full512': (0, horizon), 'second_half': (horizon // 2, horizon)}
    if scenario == spec.S2:
        bounds.update((name, (start, stop)) for name, start, stop, _ in _phases(spec)
                      if stop <= frames)
    return bounds


def _array(value, shape, label):
    result = np.asarray(value, dtype=float)
    if result.shape != shape or not np.isfinite(result).all() or np.any(result < 0):
        raise ValueError(f'{label}: expected finite nonnegative values with shape {shape}')
    return result


def _counts(values, shape, label):
    result = _array(values, shape, label)
    if np.any(result != np.floor(result)):
        raise ValueError(f'{label}: expected integer-valued counts')
    return result.astype(np.int64)


def _ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def _timing(values):
    return {'mean_ms': float(values.mean()), 'p95_ms': float(np.percentile(values, 95)),
            'le_150_ms_rate': float(np.mean(values <= LATENCY_LIMIT_MS))}


def _window_timing(rows, field):
    if field not in OPTIONAL_TIMING:
        return _timing(_array([row[field] for row in rows], (len(rows),), field))
    supplied = [row[field] for row in rows if row.get(field) is not None]
    values = _array(supplied, (len(supplied),), field)
    if len(values) != len(rows):
        return dict.fromkeys(TIMING_METRICS)
    return _timing(values)


def _update_counts(rows):
    length = len(rows)
    updates = _counts([row['online_updates'] for row in rows], (length,), 'online_updates')
    # Accepted native rows count one successful optimizer.step per BS update.
    # An explicit counter records multi-step updates in newer policies.
    steps = _counts([row.get('online_optimizer_steps', row.get('optimizer_steps', count))
                     for row, count in zip(rows, updates, strict=True)], (length,),
                    'optimizer steps')
    flags = np.array([row.get('online_update_frame', bool(count))
                      for row, count in zip(rows, updates, strict=True)])
    if np.any(flags != (updates > 0)) or np.any((steps > 0) != (updates > 0)):
        raise ValueError('online update and optimizer-step evidence disagree')
    return updates, steps


def _task_delay_bounds(rows, workload, start):
    """Resolve delay evidence in the observed prefix and summarize the selected births."""
    lower = np.zeros(workload.shape)
    upper = np.full(workload.shape, np.inf)
    supplied = np.zeros(workload.shape, dtype=bool)
    for frame, row in enumerate(rows):
        if row['frame'] != frame:
            raise ValueError(f'task-delay evidence requires a contiguous prefix at frame {frame}')
        for key, target, default in (('task_delay_lower_s', lower, 0.),
                                     ('task_delay_upper_s', upper, np.inf)):
            if row.get(key) is None:
                continue
            values = np.asarray(row[key], dtype=object)
            if values.shape != TASK_SHAPE:
                raise ValueError(f'{key}: expected a {TASK_SHAPE} matrix')
            present = np.not_equal(values, None)
            filled = np.where(present, values, default).astype(float)
            if np.any(present & (~np.isfinite(filled) | (filled < 0))):
                raise ValueError(f'{key}: endpoints must be finite nonnegative seconds or null')
            target[frame] = filled
            supplied[frame] |= present
        if np.any(lower[frame] > upper[frame]):
            raise ValueError(f'frame {frame}: task-delay lower bound exceeds the upper bound')

        resolutions = row.get('task_delay_resolutions')
        if resolutions is None:
            continue
        if not isinstance(resolutions, (list, tuple)):
            raise ValueError(f'frame {frame}: task_delay_resolutions must be a sequence')
        for resolution in resolutions:
            label = f'frame {frame} task-delay resolution'
            if not isinstance(resolution, Mapping):
                raise ValueError(f'{label}: expected a mapping')
            birth, station, user = (resolution.get(key) for key in ('task_source_frame', 'station', 'user'))
            if (any(isinstance(index, bool) or not isinstance(index, Integral)
                    for index in (birth, station, user))
                    or not (0 <= birth < frame and 0 <= station < TASK_SHAPE[0] and 0 <= user < TASK_SHAPE[1])):
                raise ValueError(f'{label}: expected valid station and user indices in a strictly earlier source frame')
            task = birth, station, user
            if workload[task] <= 0:
                raise ValueError(f'{label}: source task has no positive workload')
            bound, basis = resolution.get('upper_s'), resolution.get('basis')
            if (isinstance(bound, bool) or not isinstance(bound, Real) or not isfinite(bound)
                    or bound < lower[task]):
                raise ValueError(f'{label}: upper_s must be finite and at least the source lower bound')
            if not isinstance(basis, str) or not basis.strip():
                raise ValueError(f'{label}: missing resolution basis')
            # Independent valid upper bounds can only tighten the observed interval.
            upper[task] = min(upper[task], bound)
            supplied[task] = True

    cohort = workload[start:] > 0
    lower, upper, supplied = lower[start:][cohort], upper[start:][cohort], supplied[start:][cohort]
    finite = np.isfinite(upper)
    # Linear interpolation returns +inf when a positive weight falls on an
    # unbounded endpoint. Avoid NumPy's inf - inf arithmetic in that case.
    upper_p95 = None
    rank = .95 * (len(upper) - 1)
    if len(upper) and ceil(rank) < finite.sum():
        ordered = np.sort(upper)
        i, j = floor(rank), ceil(rank)
        upper_p95 = float(ordered[i] + (rank - i) * (ordered[j] - ordered[i]))
    return {'task_delay_tasks': len(lower), 'task_delay_supplied_bounds': int(supplied.sum()),
            'task_delay_finite_upper_tasks': int(finite.sum()),
            'task_delay_open_upper_tasks': int((~finite).sum()),
            'task_delay_exact_tasks': int((lower == upper).sum()),
            'task_delay_p95_lower_s': float(np.percentile(lower, 95)) if supplied.any() else None,
            'task_delay_p95_upper_s': upper_p95}


def measure_window(scenario, rows, *, start=0, stop=None):
    """Summarize births in [start, stop) using only observations from [0, stop)."""
    spec = _scenarios()
    stop = len(rows) if stop is None else stop
    if not 0 <= start < stop <= len(rows):
        raise ValueError('window must be nonempty and within the trajectory')
    observed = rows[:stop]
    prefix_workload = _array([row['workload_bits'] for row in observed], (stop, *TASK_SHAPE), 'workload_bits')
    task_delay = _task_delay_bounds(observed, prefix_workload, start)
    rows = observed[start:]
    workload = prefix_workload[start:]
    count = stop - start
    shape = (count, *TASK_SHAPE)
    stations = (count, TASK_SHAPE[0])
    penalty, tx, cpu = (_array([row[key] for row in rows], shape, key) for key in
                       ('task_delay_penalty_s', 'task_transmission_s', 'task_computation_s'))
    local, bs_route = (_counts([row['action'][key] for row in rows], shape, key) for key in ('l', 'b'))
    if np.any(local > 1) or np.any(bs_route > 1) or np.any(tx[local == 1]):
        raise ValueError('binary routes or zero local transmission failed')
    uplink = (local == 0) & (workload > 0)
    leo = _counts([row['leo_users_by_bs'] for row in rows], stations, 'LEO users by station')
    if not np.array_equal(leo, ((local == 0) & (bs_route == 0)).sum(axis=2)):
        raise ValueError('LEO counts differ from committed routes')
    bs_q, sat_q = (_array([row['after'][key] for row in rows], shape, key)
                  for key in ('Q_bs_bits', 'Q_sat_bits'))
    station_backlog = (bs_q + sat_q).sum(axis=2) / 1e6
    backlog = _array([row['backlog_total_mbit'] for row in rows], (count,), 'network backlog')
    cost = _array([row['cost_mean_seconds'] for row in rows], (count,), 'mean cost')
    energy = _array([row['bs_node_energy_j'] for row in rows], stations, 'BS energy')
    virtual = _array([row['bs_virtual_queue_j'] for row in rows], stations, 'BS virtual queue')
    if (not np.allclose(backlog, station_backlog.sum(axis=1), rtol=1e-10, atol=1e-9)
            or not np.allclose(cost, penalty.mean(axis=(1, 2)), rtol=1e-10, atol=1e-9)):
        raise ValueError('raw network totals disagree with station queues or task penalties')
    station_delay = penalty.mean(axis=(0, 2))
    station_backlog = station_backlog.mean(axis=0)
    tx_sum, cpu_sum = float(tx[uplink].sum()), float(cpu[uplink].sum())
    uplink_n = int(uplink.sum())
    leo_n = int(leo.sum())
    hotspot_n = None
    if scenario == spec.S1:
        hotspot_n = int(leo[:, 0].sum())
    elif scenario == spec.S2:
        frames = np.asarray([row['frame'] for row in rows])
        hotspot_n = sum(int(leo[(frames >= start) & (frames < stop)][:, group].sum())
                        for _, start, stop, group in _phases(spec))
    updates, steps = _update_counts(rows)
    candidates = _counts([row['candidate_count'] for row in rows], (count,), 'candidate_count')
    result = {
        'delay_penalty_s': float(penalty.mean()),
        'pooled_task_penalty_p95_s': float(np.percentile(penalty, 95)),
        'delay_jain': _ratio(station_delay.sum() ** 2, len(station_delay) * station_delay.dot(station_delay)),
        'worst_mean_station_delay_s': float(station_delay.max()),
        'worst_mean_station_backlog_mbit': float(station_backlog.max()),
        'mean_backlog_mbit': float(backlog.mean()),
        'bs_energy_j_per_bs_frame': float(energy.mean()), 'bs_virtual_mean_j': float(virtual.mean()),
        'hotspot_leo_share': _ratio(hotspot_n, leo_n) if hotspot_n is not None else None,
        'leo_assignments': leo_n, 'hotspot_leo_assignments': hotspot_n,
        'uplink_tasks': uplink_n, 'uplink_transmission_sum_s': tx_sum, 'uplink_computation_sum_s': cpu_sum,
        'uplink_mean_transmission_s': _ratio(tx_sum, uplink_n),
        'uplink_mean_computation_s': _ratio(cpu_sum, uplink_n),
        'uplink_transmission_share': _ratio(tx_sum, tx_sum + cpu_sum),
        'mean_candidate_count': float(candidates.mean()), 'max_candidate_count': int(candidates.max()),
        'online_updates': int(updates.sum()), 'online_optimizer_steps': int(steps.sum()),
        'online_update_frames': int(np.count_nonzero(updates)),
        **task_delay,
    }
    for bs in range(TASK_SHAPE[0]):
        result.update({f'bs{bs}_delay_penalty_s': float(station_delay[bs]),
                       f'bs{bs}_mean_backlog_mbit': float(station_backlog[bs]),
                       f'bs{bs}_leo_assignments': int(leo[:, bs].sum())})
    for prefix, name in TIMING_FIELDS.items():
        timing = _window_timing(rows, name)
        result.update({f'{prefix}_{key}': value for key, value in timing.items()})
    result['training_total_ms'] = float(np.sum([row['training_ms'] for row in rows]))
    result['training_ms_per_window_frame'] = result['training_mean_ms']
    return result


@lru_cache(maxsize=4)
def _critical95(df):
    from scipy.stats import t

    return float(t.ppf(.975, df))


def _interval(values, seeds):
    sample = [values[seed] for seed in seeds if values.get(seed) is not None]
    if any(not isfinite(x) for x in sample):
        raise ValueError('nonfinite seed statistic')
    n = len(sample)
    mean = fmean(sample) if sample else None
    std = stdev(sample) if n > 1 else None
    critical = _critical95(n - 1) if n > 1 else None
    half = critical * std / sqrt(n) if n > 1 else None
    return {'n': n, 'mean': mean, 'std': std, 'ci95_low': mean - half if n > 1 else None,
            'ci95_high': mean + half if n > 1 else None, 'half_width': half, 't_critical': critical,
            **{f'seed_{seed}': values.get(seed) for seed in seeds}}


def paired_interval(left, right, seeds, *, higher_better=False):
    """Student t interval and win counts for same-seed A minus B differences."""
    differences = {seed: left[seed] - right[seed] for seed in seeds
                   if left.get(seed) is not None and right.get(seed) is not None}
    wins = sum(value > 0 if higher_better else value < 0 for value in differences.values())
    ties = sum(value == 0 for value in differences.values())
    return {**_interval(differences, seeds), 'preferred_direction': 'higher' if higher_better else 'lower',
            'wins': wins, 'ties': ties, 'losses': len(differences) - wins - ties,
            'undefined_pairs': len(seeds) - len(differences)}


def _prefix(job, rows):
    scenario, seed, method = job
    spec = _scenarios()
    if not rows:
        raise ValueError(f'{job}: empty trajectory')
    source_method = method
    if scenario == spec.S3 and method == 'HierAttn_hybrid_b16' and method in spec.RF_ARCHIVED_METHODS:
        source_method = 'Arch4_HierAttn_hybrid_b16'
    for frame, row in enumerate(rows):
        if (row['frame'] != frame or row.get('scenario', scenario) != scenario
                or row['seed'] != seed or row['method'] not in (method, source_method)):
            raise ValueError(f'{job}: wrong identity or non-contiguous prefix at frame {frame}')
        if scenario == spec.S3 and 'pass_available' in row:
            start, stop = spec.PASS_WINDOW
            if row['pass_available'] != (start <= frame < stop):
                raise ValueError(f'{job}: RF pass mask mismatch at frame {frame}')


def profile_rows(job, rows):
    """Measure only [64,96) from a full seed-42 S1 warmup/prefix."""
    _prefix(job, rows)
    scenario, seed, method = job
    start, stop = PROFILE_WINDOW
    if scenario != _scenarios().S1 or seed != 42 or len(rows) != stop:
        raise ValueError('serial profile requires the complete S1 seed-42 [0,96) prefix')
    selected = rows[start:stop]
    warmup_updates, warmup_steps = _update_counts(rows[:start])
    updates, steps = _update_counts(selected)
    result = {'scenario': scenario, 'seed': seed, 'method': method, 'warmup_frames': start,
              'frame_start': start, 'frame_stop_exclusive': stop, 'frames': len(selected),
              'warmup_online_updates': int(warmup_updates.sum()),
              'warmup_optimizer_steps': int(warmup_steps.sum()), 'online_updates': int(updates.sum()),
              'online_optimizer_steps': int(steps.sum()), 'online_update_frames': int(np.count_nonzero(updates))}
    for prefix, key in TIMING_FIELDS.items():
        result.update({f'{prefix}_{stat}': value for stat, value in _window_timing(selected, key).items()})
    return result


def _is_fast_sd(method):
    return 'fastsd' in method.casefold().split('_')


def _rf_search_key(method):
    return tuple(part for part in method.casefold().split('_')
                 if part not in {'arch1', 'arch2', 'arch4', 'fastsd', 'frozen'})


def _comparison_order(methods):
    """Return (adapted, frozen) for the three RF architecture/search pairs."""
    pairs = []
    for adapted in methods:
        if not _is_fast_sd(adapted):
            continue
        controls = [method for method in methods if not _is_fast_sd(method)
                    and _rf_search_key(method) == _rf_search_key(adapted)]
        if len(controls) != 1:
            raise ValueError(f'{adapted}: expected exactly one frozen RF search control')
        pairs.append((adapted, controls[0]))
    if len(pairs) != 3 or len({control for _, control in pairs}) != 3:
        raise ValueError('S3 requires three paired RF adaptation contrasts')
    return tuple(pairs)


def _compare_rf_prefix(adapted, frozen):
    if len(adapted) != len(frozen):
        raise ValueError('RF treatments must share identical horizons')
    updates, _ = _update_counts(adapted)
    if _update_counts(frozen)[0].any():
        raise ValueError('RF frozen trajectory contains online updates')
    first_update = next((i for i, count in enumerate(updates) if count), None)
    first_changed = None
    for frame, (left, right) in enumerate(zip(adapted, frozen, strict=True)):
        if left['exogenous_hash'] != right['exogenous_hash']:
            raise ValueError(f'RF frozen/fastSD exogenous mismatch at frame {frame}')
        change = any(not np.array_equal(left['action'][key], right['action'][key]) for key in ('l', 'b'))
        if first_update is None or frame <= first_update:
            allocation_changed = any(not np.array_equal(left['action'].get(key), right['action'].get(key))
                                     for key in ('f_bs', 'f_sat'))
            if change or allocation_changed:
                raise ValueError(f'RF fastSD decision changed before a prior update at frame {frame}')
        if change and first_changed is None:
            first_changed = frame
    return first_update, first_changed


def _rf_timing_rows(spec, rows_by_job, seeds, methods, smoke):
    archived = set(spec.RF_ARCHIVED_METHODS)
    pairs = dict(_comparison_order(methods))
    result = []
    for seed in seeds:
        for method in methods:
            rows = rows_by_job[spec.S3, seed, method]
            frames = len(rows)
            pass_bounds = windows(spec.S3, frames, smoke=smoke).get('pass_window')
            update_frame = changed_frame = None
            updates, steps = _update_counts(rows)
            if method in pairs:
                update_frame, changed_frame = _compare_rf_prefix(rows, rows_by_job[spec.S3, seed, pairs[method]])
            elif updates.any():
                raise ValueError(f'S3 frozen or archived method recorded updates: {method}')
            timer = _array([row['training_ms'] for row in rows], (frames,), 'training_ms')
            active = slice(*pass_bounds) if pass_bounds else None
            pass_time = float(timer[active].sum()) if active else None
            result.append({
                'scenario': spec.S3, 'seed': seed, 'method': method, 'frames': frames,
                'pass_frame_start': pass_bounds[0] if active else None,
                'pass_frame_stop_exclusive': pass_bounds[1] if active else None,
                'archive_timing': method in archived, 'online_updates': int(updates.sum()),
                'online_optimizer_steps': int(steps.sum()), 'online_update_frames': int(np.count_nonzero(updates)),
                'pass_online_updates': int(updates[active].sum()) if active else None,
                'pass_online_optimizer_steps': int(steps[active].sum()) if active else None,
                'pass_online_update_frames': int(np.count_nonzero(updates[active])) if active else None,
                'first_update_frame': update_frame,
                'first_eligible_changed_decision_frame': (update_frame + 1
                    if update_frame is not None and update_frame + 1 < frames else None),
                'first_changed_route_frame': changed_frame, 'training_total_ms': float(timer.sum()),
                'pass_training_total_ms': pass_time,
                'training_ms_per_pass_frame': pass_time / (active.stop - active.start) if active else None,
                'training_ms_per_whole_frame': float(timer.mean()),
                'pass_training_ms_per_whole_frame': pass_time / frames if active else None,
            })
    return result


def _products(spec, rows_by_job, profiles, stage):
    seeds = tuple(spec.SEEDS)
    if seeds != (42, 123, 456, 789, 1000):
        raise ValueError('Milestone 3 requires the five registered seeds')
    active_seeds = (42,) if stage == 'smoke' else seeds
    by_scenario = {spec.S1: tuple(spec.LEGACY_METHODS), spec.S2: tuple(spec.LEGACY_METHODS),
                   spec.S3: (*spec.RF_ARCHIVED_METHODS, *spec.RF_METHODS)}
    if len(by_scenario[spec.S3]) != 10 or len(set(by_scenario[spec.S3])) != 10:
        raise ValueError('S3 requires ten distinct methods')
    if len(by_scenario[spec.S1]) != 9 or len(set(by_scenario[spec.S1])) != 9:
        raise ValueError('S1 and S2 require nine distinct methods')
    if not set(TRACKING_METHODS) <= set(by_scenario[spec.S2]):
        raise ValueError('S2 requires all five tracking methods')
    expected = {(scenario, seed, method) for scenario, methods in by_scenario.items()
                for seed in active_seeds for method in methods}
    if set(rows_by_job) != expected:
        raise ValueError(f'wrong trajectory product; missing={expected - set(rows_by_job)}, '
                         f'extra={set(rows_by_job) - expected}')
    if set(profiles) != set(PROFILE_METHODS):
        raise ValueError('serial profile requires the five specified methods')
    for scenario, methods in by_scenario.items():
        sizes = set()
        for seed in active_seeds:
            reference = None
            for method in methods:
                job = scenario, seed, method
                rows = rows_by_job[job]
                _prefix(job, rows)
                sizes.add(len(rows))
                hashes = [row['exogenous_hash'] for row in rows]
                if reference is None:
                    reference = hashes
                elif hashes != reference:
                    raise ValueError(f'{job}: treatments do not share exogenous-frame hashes')
        if len(sizes) != 1:
            raise ValueError(f'{scenario}: inconsistent horizons across methods or seeds')
    return seeds, active_seeds, by_scenario


def _observations(rows_by_job, methods_by_scenario, seeds, smoke):
    groups = {}
    for scenario, methods in methods_by_scenario.items():
        frames = len(rows_by_job[scenario, seeds[0], methods[0]])
        for window, (start, stop) in windows(scenario, frames, smoke=smoke).items():
            group = dict(zip(WINDOW_FIELDS, (scenario, window, start, stop, stop - start), strict=True))
            values = {(method, seed): measure_window(scenario, rows_by_job[scenario, seed, method],
                                                     start=start, stop=stop)
                      for method in methods for seed in seeds}
            groups[scenario, window] = group, values
    return groups


def _statistics(spec, groups, methods_by_scenario, seeds):
    summary, s1_contrasts, rf_contrasts = [], [], []
    for (scenario, _), (group, metrics) in groups.items():
        methods = methods_by_scenario[scenario]
        for metric in (*METRICS, *AUX_METRICS):
            for method in methods:
                values = {seed: metrics[method, seed][metric] for m, seed in metrics if m == method}
                summary.append({**group, 'method': method, 'metric': metric, **_interval(values, seeds)})
        if scenario == spec.S2:
            continue
        pairs = _comparison_order(methods) if scenario == spec.S3 else combinations(methods, 2)
        output = rf_contrasts if scenario == spec.S3 else s1_contrasts
        pair_metrics = RF_PAIR_METRICS if scenario == spec.S3 else PAIR_METRICS
        for a, b in pairs:
            for metric in pair_metrics:
                left = {seed: metrics[a, seed][metric] for m, seed in metrics if m == a}
                right = {seed: metrics[b, seed][metric] for m, seed in metrics if m == b}
                output.append({**group, 'method_a': a, 'method_b': b, 'metric': metric,
                               **paired_interval(left, right, seeds,
                                                 higher_better=metric in ('delay_jain', 'hotspot_leo_share'))})
    return summary, s1_contrasts, rf_contrasts


def tidal_tracking(rows_by_job, methods, seeds):
    """Return seed means after summing station counts over a trailing phase-local window."""
    spec = _scenarios()
    frames = len(rows_by_job[spec.S2, seeds[0], methods[0]])
    for method in methods:
        leo = np.array([[row['leo_users_by_bs'] for row in rows_by_job[spec.S2, seed, method]]
                        for seed in seeds], dtype=int)
        backlog = np.array([[row['backlog_total_mbit'] for row in rows_by_job[spec.S2, seed, method]]
                            for seed in seeds])
        for name, start, stop, hotspot in _phases(spec):
            for frame in range(start, min(stop, frames)):
                lo = max(start, frame - TRACKING_FRAMES + 1)
                counts = leo[:, lo:frame + 1].sum(axis=1)
                totals = counts.sum(axis=1)
                defined = totals > 0
                share = counts[defined] / totals[defined, None]
                yield {'scenario': spec.S2, 'method': method, 'phase': name, 'frame': frame,
                       'trailing_frame_start': lo, 'trailing_frames': frame - lo + 1,
                       'leo_share_seeds': int(defined.sum()), 'backlog_seeds': len(seeds),
                       **{f'bs{bs}_leo_share': float(share[:, bs].mean()) if len(share) else None
                          for bs in range(TASK_SHAPE[0])},
                       'hotspot_leo_share': float(share[:, hotspot].sum(axis=1).mean()) if len(share) else None,
                       'mean_backlog_mbit': float(backlog[:, lo:frame + 1].mean())}


_COLORS = ('#1b5c87', '#ab4d16', '#0b7566', '#80548f', '#815d22', '#3d8394', '#893e5d',
           '#52652b', '#535b62')
_DASHES = ('-', '--', '-.', ':', (0, (5, 2, 1, 2, 1, 2)))


def _label(method):
    name = method.replace('Arch1_', '').replace('Arch2_', '').replace('Arch4_', '')
    return name.replace('_', ' ').replace('A equiv pooled', 'DeepSets')


def _phase_label(name, hotspots):
    return f'{name[-1]} · ' + '+'.join(f'BS{bs}' for bs in hotspots)


def _point(ax, row, position, color):
    if row['mean'] is None:
        ax.text(.02, position, '—', transform=ax.get_yaxis_transform(), color='#697477', va='center')
    else:
        ax.errorbar(row['mean'], position, xerr=row['half_width'], fmt='o', color=color,
                    capsize=3, markersize=4, linewidth=1.2)


def _figure_payloads(spec, summary, rf_contrasts, tracking, methods, smoke):
    from matplotlib import rc_context
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import PercentFormatter

    summaries = {(row['scenario'], row['window'], row['metric'], row['method']): row for row in summary}
    prefix = 'Smoke prefix · ' if smoke else ''
    figures = {}

    def figure(name, size, grid, **kwargs):
        canvas = Figure(figsize=size, layout='constrained')
        FigureCanvasAgg(canvas)
        figures[name] = canvas
        return canvas, canvas.subplots(*grid, squeeze=False, **kwargs)

    def metric_panel(ax, metric):
        ax.set_xlabel(METRICS[metric])
        ax.grid(axis='x', alpha=.25)

    def legend(canvas, displayed):
        handles = [Line2D([0], [0], color=_COLORS[i], linestyle=_DASHES[i], label=_label(method))
                   for i, method in enumerate(displayed)]
        canvas.legend(handles=handles, loc='outside lower center', ncols=3, frameon=False, fontsize=9)

    with rc_context({'pdf.fonttype': 42, 'font.size': 10, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.axisbelow': True}):
        s1_window = 'full512' if (spec.S1, 'full512', 'delay_penalty_s', methods[spec.S1][0]) in summaries else 'smoke_prefix'
        s1, panels = figure(FIGURES[0], (17, 8), (2, 3))
        span = ' · frames [0,512)' if s1_window == 'full512' else ''
        s1.suptitle(f'{prefix}S1 asymmetric workload{span}')
        for ax, metric in zip(panels.flat, S1_PLOT_METRICS, strict=True):
            for i, method in enumerate(methods[spec.S1]):
                row = summaries[spec.S1, s1_window, metric, method]
                _point(ax, row, i, _COLORS[i])
            ax.set_yticks(range(len(methods[spec.S1])), [_label(m) for m in methods[spec.S1]])
            ax.invert_yaxis()
            metric_panel(ax, metric)
            if metric == 'hotspot_leo_share':
                ax.set_xlabel('BS0 hotspot share of LEO assignments')
                left, right = ax.get_xlim()
                ax.set_xlim(min(0, left), max(1, right) if not smoke else 1.02)
                ax.set_xticks(np.linspace(0, 1, 6))
                ax.xaxis.set_major_formatter(PercentFormatter(1))

        s2, axes = figure(FIGURES[1], (13, 9), (3, 2))
        s2.suptitle(f'{prefix}S2 tidal tracking · trailing {TRACKING_FRAMES} frames within each phase')
        labels = {**{f'bs{bs}_leo_share': f'BS{bs} share of LEO assignments' for bs in range(3)},
                  'hotspot_leo_share': 'Current hotspot share of LEO assignments',
                  'mean_backlog_mbit': 'Network backlog (Mbit)'}
        phase_items = _phases(spec)
        last = max(row['frame'] for row in tracking) + 1
        for ax, (metric, label) in zip(axes.flat, labels.items()):
            for index, (name, start, stop, hotspot) in enumerate(phase_items):
                if start >= last:
                    continue
                ax.axvspan(start - .5, min(stop, last) - .5, color=_COLORS[index], alpha=.07, linewidth=0)
                ax.text((start + min(stop, last) - 1) / 2, .98, _phase_label(name, hotspot),
                        transform=ax.get_xaxis_transform(), ha='center', va='top', fontsize=9)
                for i, method in enumerate(TRACKING_METHODS):
                    trace = [row for row in tracking if row['method'] == method and row['phase'] == name]
                    ax.plot([row['frame'] for row in trace], [row[metric] for row in trace],
                            color=_COLORS[i], linestyle=_DASHES[i], linewidth=1.35, label=method)
            ax.set(xlim=(-.5, last - .5), title=label, xlabel='Frame')
            ax.grid(axis='y', alpha=.22)
            if metric.endswith('_share'):
                ax.set_ylim(-.025, 1.12)
                ax.yaxis.set_major_formatter(PercentFormatter(1))
            else:
                ax.margins(y=.13)
        axes.flat[-1].set_axis_off()
        legend(s2, TRACKING_METHODS)

        phases, axes = figure(FIGURES[2], (15, 9.2), (2, 2))
        phases.suptitle(f'{prefix}S2 complete phase means and 95% intervals')
        phase_methods = methods[spec.S2]
        width = .86 / len(phase_methods)
        for ax, metric in zip(axes.flat, S2_PHASE_METRICS, strict=True):
            for i, method in enumerate(phase_methods):
                for k, (name, _, _, _) in enumerate(phase_items):
                    row = summaries.get((spec.S2, name, metric, method))
                    if row is None or row['mean'] is None:
                        continue
                    position = k + (i - (len(phase_methods) - 1) / 2) * width
                    ax.bar(position, row['mean'], yerr=row['half_width'], width=width * .91,
                           color=_COLORS[i], capsize=2, error_kw={'elinewidth': .85}, label=method)
            ax.set_xticks(range(len(phase_items)), [_phase_label(name, hotspot)
                                                  for name, _, _, hotspot in phase_items])
            ax.set(xlim=(-.5, len(phase_items) - .5), xlabel='Phase and current hotspot')
            ax.set_ylabel(METRICS[metric])
            ax.grid(axis='y', alpha=.22)
            if metric == 'hotspot_leo_share':
                ax.yaxis.set_major_formatter(PercentFormatter(1))
            if not any((spec.S2, name, metric, phase_methods[0]) in summaries for name, *_ in phase_items):
                ax.text(.5, .5, 'No complete phase in smoke prefix', ha='center', transform=ax.transAxes)
        phases.legend(handles=[Patch(color=color, label=_label(method))
                               for color, method in zip(_COLORS, phase_methods, strict=True)],
                      loc='outside lower center', ncols=3, frameon=False, fontsize=9)

        rf, axes = figure(FIGURES[3], (17, 12), (3, 4), width_ratios=(2.3, 1, 2.3, 1))
        rf.suptitle(f'{prefix}S3 RF pass [34,108) · observed means and same-seed adaptation deltas (95% CI)')
        pairs = _comparison_order(methods[spec.S3])
        paired_methods = tuple(method for adapted, control in pairs for method in (control, adapted))
        baselines = tuple(method for method in spec.RF_ARCHIVED_METHODS if method not in paired_methods)
        rf_methods = (*paired_methods, *baselines)
        rf_labels = [f'{_label(method)} (frozen)' if i < len(paired_methods) and i % 2 == 0
                     else _label(method) for i, method in enumerate(rf_methods)]
        pass_deltas = {(row['metric'], row['method_a'], row['method_b']): row
                       for row in rf_contrasts if row['window'] == 'pass_window'}
        for (absolute, delta), (metric, label) in zip(axes.reshape(-1, 2), S3_METRIC_LABELS.items(), strict=True):
            absolute.set_yticks(range(len(rf_methods)), rf_labels)
            delta.set_yticks([])
            delta.axvline(0, linewidth=1, color='#697477', linestyle='--')
            for ax, axis_label in ((absolute, label), (delta, 'fastSD − frozen')):
                ax.set(ylim=(len(rf_methods) - .5, -.5), xlabel=axis_label)
                ax.grid(axis='x', alpha=.25)
            for i, (adapted, control) in enumerate(pairs):
                for ax in (absolute, delta):
                    ax.axhspan(2 * i - .45, 2 * i + 1.45, color=_COLORS[i], alpha=.08, linewidth=0)
                row = pass_deltas.get((metric, adapted, control))
                if row is not None:
                    _point(delta, row, 2 * i + .5, _COLORS[i])
            for i, method in enumerate(rf_methods):
                row = summaries.get((spec.S3, 'pass_window', metric, method))
                if row is not None:
                    color = _COLORS[i // 2] if i < len(paired_methods) else '#535b62'
                    _point(absolute, row, i, color)
            if not pass_deltas:
                absolute.text(.5, .5, 'RF pass unavailable in smoke prefix',
                              ha='center', transform=absolute.transAxes)
        payloads = {}
        for name, canvas in figures.items():
            for ext in ('png', 'pdf'):
                with BytesIO() as buffer:
                    options = {'dpi': 165} if ext == 'png' else {'metadata': {'CreationDate': None,
                                                                               'ModDate': None}}
                    canvas.savefig(buffer, format=ext, **options)
                    payloads[f'{name}.{ext}'] = buffer.getvalue()
    return payloads


def _fmt(value):
    return '—' if value is None else f'{value:.5g}'


def _format_interval(row):
    mean = _fmt(row['mean'])
    if row['ci95_low'] is None:
        return f'{mean} (n={row["n"]})'
    return f'{mean} [{_fmt(row["ci95_low"])}, {_fmt(row["ci95_high"])}] (n={row["n"]})'


def _paired_cell(left, right, seeds, *, higher_better=False):
    a, b = ({seed: row[f'seed_{seed}'] for seed in seeds} for row in (left, right))
    result = paired_interval(a, b, seeds, higher_better=higher_better)
    return f'{_format_interval(result)} · {result["wins"]}/{result["ties"]}/{result["losses"]}'


def _report(spec, summary, contrasts, tracking, profiles, rf_timing, metadata, stage):
    seeds = spec.SEEDS
    text = [
        '# Path B Milestone 3 · Realistic workload and RF adaptation', '',
        ('**Smoke publication.** Seed 42 only. Truncated windows are labeled as prefixes. '
         'Intervals require at least two defined seeds.' if stage == 'smoke' else
         '**Formal protocol.** Seeds 42, 123, 456, 789, and 1000.'), '',
        '## Scenarios and evidence', '',
        '- S1 uses the asymmetric workload with BS0 as the hotspot. S1 and S2 use `[0,512)` and '
        '`[256,512)` when complete.',
        '- S2 rotates the hotspots through BS0, BS1, BS2, then BS0+BS1 over `[0,128)`, `[128,256)`, '
        '`[256,384)`, and `[384,512)`. Phase statistics require full phase coverage.',
        '- S3 uses the exact accepted Step 2/Milestone 2 RF sequence and archival allocations. '
        'The full horizon is `[0,128)`. The RF pass is `[34,108)`, with pre-pass `[0,34)` '
        'and post-pass `[108,128)`. A prefix contributes a pass statistic only if it covers all 74 pass frames.',
        '- New neural treatments start from the matched-seed frozen Milestone 2 checkpoint. '
        'RF frozen-versus-fastSD contrasts isolate online adaptation within an architecture and search policy. '
        'The HierAttn frozen comparison uses the accepted archived control. Archive replay preserves original '
        'actions, allocations, and timing fields.',
        '- The two legacy LDA anchors preserve native online training under the b≤16 budget. '
        'The S1/S2 policy protocol uses no heuristic fallback.', '',
        '## Measurement and uncertainty', '',
        '- Mean task PAoI is the mean of the exact 3×10 delay-penalty matrix per frame and then across '
        'frames. Pooled task penalty P95 pools those task entries inside each seed/window. Its seed mean '
        'summarizes five seed-level percentiles.',
        '- Accumulated task delay P95 bounds describe completion of positive-size tasks born in the '
        'window. The per-task lower and upper endpoints come from `task_delay_lower_s` and '
        '`task_delay_upper_s`. Later `task_delay_resolutions` supply upper bounds for earlier tasks '
        'through the last observed frame of the window. Quantiles of those endpoint populations bound '
        'the task completion quantile. Missing upper endpoints remain open. Missing lower endpoints '
        'use zero when the cohort has some evidence. A blank per-seed upper-bound cell with supplied '
        'bounds indicates an open quantile bound. Exact and finite-bound counts describe coverage. '
        'A window with no supplied endpoints has no reported estimate.',
        '- Delay Jain uses the three station mean PAoI penalties. Worst station backlog and delay use '
        'the maximum after computing each station mean within the window. Network backlog sums the '
        'post-frame BS and satellite queues in Mbit. BS energy is the realized station/frame mean and '
        'BS virtual queue is the post-frame station/frame mean.',
        '- Hotspot LEO share divides assignments to current hotspot stations by all LEO assignments in '
        'the window, with a blank value when the denominator is zero. S2 tracking sums counts over a '
        'trailing 16-frame span within the current phase, then averages each seed’s defined ratio. '
        'Station shares use the same denominator. Backlog tracking averages the same trailing frames.',
        '- Uplink component means use the same cohort of positive-size, selected offloaded tasks. '
        'Transmission includes propagation. Local transmission is zero. Computation measures actual '
        'current-task service as cycles per bit times processed bits divided by assigned frequency '
        '(UE frequency cap for local service). Component fields exclude queue waits and future portions. '
        'Transmission share uses total transmission divided by total transmission plus computation.',
        '- The seed is the unit of inference. Intervals are unadjusted two-sided 95% Student t intervals, '
        'with four degrees of freedom when all five seeds are defined. Paired '
        'deltas subtract B from A within each seed. Undefined observations are blank and omitted pairwise. '
        'The tables give the number of defined seeds, per-seed values or deltas, and win/tie/loss counts. '
        'An em dash marks an undefined value in the report or a missing point on an axis. '
        'Phase bars are drawn for defined means.', '',
        '## S1 and S2 comparisons', '',
        'The S1 pairing CSV gives same-seed deltas for every S1 method pair in each available aggregate window. '
        'S2 has separate aggregate and phase summaries. Figure whiskers show seed-level 95% intervals '
        'where defined.', '',
    ]
    index = {(row['scenario'], row['window'], row['method'], row['metric']): row for row in summary}
    s1_window = ('full512' if (spec.S1, 'full512', spec.LEGACY_METHODS[0], 'delay_penalty_s') in index
                 else 'smoke_prefix')
    text.extend([f'S1 seed means for `{s1_window}`.', '',
                 '| Method | PAoI penalty (s/task) | Backlog (Mbit) | Worst station backlog (Mbit) | '
                 'Delay Jain | BS energy (J/station/frame) | BS0 LEO share |',
                 '|---|---:|---:|---:|---:|---:|---:|'])
    for method in spec.LEGACY_METHODS:
        cells = [_fmt(index[spec.S1, s1_window, method, metric]['mean']) for metric in S1_PLOT_METRICS]
        text.append('| ' + ' | '.join((method, *cells)) + ' |')

    text.extend(['', '### S1 paired improvements', '',
                 'Each cell gives onlineSD minus the reference, its 95% CI where defined, '
                 'and the seed counts for wins/ties/losses. Lower PAoI and backlog and higher '
                 'Jain and BS0 share count as wins for their respective metrics.', '',
                 '| Window | onlineSD | Reference | Δ PAoI (s/task) | Δ Backlog (Mbit) | '
                 'Δ Delay Jain | Δ BS0 LEO share |',
                 '|---|---|---|---:|---:|---:|---:|'])
    anchors = ('LDA_G1', 'C_trueDPP_b16', 'LDA_trueDPP')
    primary = ('delay_penalty_s', 'mean_backlog_mbit', 'delay_jain', 'hotspot_leo_share')
    s1_windows = dict.fromkeys(row['window'] for row in summary if row['scenario'] == spec.S1)
    for window in s1_windows:
        for method in (method for method in spec.LEGACY_METHODS if method.endswith('_onlineSD')):
            frozen = method.removesuffix('_onlineSD')
            for reference in (frozen, *anchors):
                cells = [_paired_cell(index[spec.S1, window, method, metric],
                                      index[spec.S1, window, reference, metric], seeds,
                                      higher_better=metric in ('delay_jain', 'hotspot_leo_share'))
                         for metric in primary]
                text.append('| ' + ' | '.join((window, method, reference, *cells)) + ' |')

    text.extend(['', f'### S1 station and uplink diagnostics for `{s1_window}`', '',
                 'Worst station metrics take the maximum within each seed. The worst station may differ '
                 'across metrics and seeds. Uplink transmission and current-task computation times are '
                 'averaged over the same selected tasks. The last column describes the relative size '
                 'of those measured components.', '',
                 '| Method | Worst station PAoI (s/task) | Worst station backlog (Mbit) | '
                 'BS energy (J/station/frame) | Transmission (s) | Computation (s) | Transmission share |',
                 '|---|---:|---:|---:|---:|---:|---:|'])
    diagnostics = ('worst_mean_station_delay_s', 'worst_mean_station_backlog_mbit', 'bs_energy_j_per_bs_frame',
                   'uplink_mean_transmission_s', 'uplink_mean_computation_s', 'uplink_transmission_share')
    for method in spec.LEGACY_METHODS:
        cells = [_format_interval(index[spec.S1, s1_window, method, metric]) for metric in diagnostics]
        text.append('| ' + ' | '.join((method, *cells)) + ' |')

    phase_items = _phases(spec)
    complete = [(name, start, stop, hotspots) for name, start, stop, hotspots in phase_items
                if (spec.S2, name, spec.LEGACY_METHODS[0], 'delay_penalty_s') in index]
    text.extend(['', 'S2 seed means of the hotspot LEO share by complete phase.', '',
                 '| Method | A · BS0 | B · BS1 | C · BS2 | D · BS0+BS1 |',
                 '|---|---:|---:|---:|---:|'])
    for method in spec.LEGACY_METHODS:
        cells = [_fmt(index.get((spec.S2, name, method, 'hotspot_leo_share'), {}).get('mean'))
                 for name, *_ in phase_items]
        text.append('| ' + ' | '.join((method, *cells)) + ' |')
    text.extend(['', '### S2 phase behavior', ''])
    if complete:
        text.extend(['Each phase row gives the lowest observed means across the nine methods '
                     'and the corresponding LDA_trueDPP values. Rankings use point estimates.', '',
                     '| Phase and hotspot | Lowest PAoI (s/task) | LDA_trueDPP PAoI | '
                     'Lowest backlog (Mbit) | LDA_trueDPP backlog |',
                     '|---|---|---:|---|---:|'])
    else:
        text.extend(['No complete phase is available in this prefix.', ''])
    for name, _, _, hotspots in complete:
        cells = []
        for metric in ('delay_penalty_s', 'mean_backlog_mbit'):
            rows = [index[spec.S2, name, method, metric] for method in spec.LEGACY_METHODS]
            best = min(rows, key=lambda row: row['mean'])
            tied = [row['method'] for row in rows if row['mean'] == best['mean']]
            leader = tied[0] if len(tied) == 1 else f'{len(tied)} methods tied'
            cells.extend((f'{leader} · {_format_interval(best)}',
                          _format_interval(index[spec.S2, name, 'LDA_trueDPP', metric])))
        text.append('| ' + ' | '.join((_phase_label(name, hotspots), *cells)) + ' |')
    if complete:
        text.extend(['', 'The tracking values below compare the first and last 16 frames of each phase. '
                     'Each cell gives the current hotspot’s LEO share at the end of those two spans, '
                     'with the number of seeds that assigned any tasks to LEO.', '',
                     '| Tracking method | A · BS0 | B · BS1 | C · BS2 | D · BS0+BS1 |',
                     '|---|---:|---:|---:|---:|'])
        traces = {(row['method'], row['frame']): row for row in tracking}
        for method in TRACKING_METHODS:
            cells = []
            for _, start, stop, _ in phase_items:
                if (method, stop - 1) not in traces:
                    cells.append('—')
                    continue
                spans = [traces[method, frame] for frame in (start + TRACKING_FRAMES - 1, stop - 1)]
                cells.append(' → '.join(f'{_fmt(row["hotspot_leo_share"])} (n={row["leo_share_seeds"]})'
                                        for row in spans))
            text.append('| ' + ' | '.join((method, *cells)) + ' |')
    text.extend(['', '## S1 serial latency', '',
        'Seed 42 supplies the full `[0,96)` profile prefix for all five methods. Only the 32 frames '
        'in `[64,96)` contribute measured latency. Decision timing measures action selection. '
        'Endpoint timing measures the complete frame including online training. The rate is the '
        'fraction of measured frames at or below 150 ms. Omitted native endpoint or raw DNN timing '
        'leaves the corresponding window statistic undefined.', '',
        '| Method | Decision mean / P95 (ms) | Decision ≤150 ms | Endpoint mean / P95 (ms) | '
        'Endpoint ≤150 ms | DNN forward mean / P95 (ms) |',
        '|---|---:|---:|---:|---:|---:|',
    ])
    for row in profiles:
        decision = ' / '.join(_fmt(row[f'decision_{field}']) for field in ('mean_ms', 'p95_ms'))
        endpoint = ' / '.join(_fmt(row[f'frame_elapsed_{field}']) for field in ('mean_ms', 'p95_ms'))
        dnn = ' / '.join(_fmt(row[f'dnn_forward_{field}']) for field in ('mean_ms', 'p95_ms'))
        endpoint_rate = row['frame_elapsed_le_150_ms_rate']
        rate = '—' if endpoint_rate is None else f'{endpoint_rate:.1%}'
        text.append(f'| {row["method"]} | {decision} | {row["decision_le_150_ms_rate"]:.1%} | '
                    f'{endpoint} | {rate} | {dnn} |')
    text.extend(['', '## S3 adaptation during the RF pass', '',
                 'The first decision that can reflect adaptation is the decision after the first '
                 'completed online update. The timing rows give the first observed route change, '
                 'update events, optimizer steps, and training milliseconds amortized over the pass '
                 'or whole run. Archived native timing stays on its original measurement scale.', ''])
    pass_methods = tuple(dict.fromkeys(row['method'] for row in summary
                                       if row['scenario'] == spec.S3 and row['window'] == 'pass_window'))
    if pass_methods:
        text.extend(['RF pass seed means and intervals for all methods.', '',
                     '| Method | PAoI penalty (s/task) | Backlog (Mbit) | '
                     'Decision (ms/frame) | End-to-end (ms/frame) |',
                     '|---|---:|---:|---:|---:|'])
        for method in pass_methods:
            cells = [_format_interval(index[spec.S3, 'pass_window', method, metric])
                     for metric in ('delay_penalty_s', 'mean_backlog_mbit', 'decision_mean_ms',
                                    'frame_elapsed_mean_ms')]
            text.append('| ' + ' | '.join((method, *cells)) + ' |')
        text.extend(['', 'The paired gaps below subtract LDA_trueDPP from each architecture’s frozen '
                     'and fastSD results on the same seeds. Negative gaps favor the architecture on '
                     'the displayed metrics. Cells include wins/ties/losses.', '',
                     '| Architecture treatment | Δ PAoI vs LDA_trueDPP (s/task) | '
                     'Δ Backlog vs LDA_trueDPP (Mbit) |',
                     '|---|---:|---:|'])
        for adapted, control in _comparison_order(pass_methods):
            for method in (control, adapted):
                cells = [_paired_cell(index[spec.S3, 'pass_window', method, metric],
                                      index[spec.S3, 'pass_window', 'LDA_trueDPP', metric], seeds)
                         for metric in ('delay_penalty_s', 'mean_backlog_mbit')]
                text.append('| ' + ' | '.join((method, *cells)) + ' |')
        text.append('')
    text.extend([
                 '| fastSD | Frozen control | Metric | Paired delta [95% CI] | Wins / ties / losses |',
                 '|---|---|---|---:|---:|'])
    pass_rows = [row for row in contrasts if row['window'] == 'pass_window' and row['metric'] in S3_METRIC_LABELS]
    for row in pass_rows:
        text.append(f'| {row["method_a"]} | {row["method_b"]} | {S3_METRIC_LABELS[row["metric"]]} | '
                    f'{_format_interval(row)} | {row["wins"]} / {row["ties"]} / {row["losses"]} |')
    if not pass_rows:
        text.append('| — | — | RF pass unavailable in this prefix | — | — |')
    timing = [row for row in rf_timing if row['first_update_frame'] is not None]
    if timing:
        text.extend(['', '| fastSD | Seed | Updates / steps | Training ms per pass / whole frame |',
                     '|---|---:|---:|---:|'])
        for row in timing:
            text.append(f'| {row["method"]} | {row["seed"]} | {row["online_updates"]} / '
                        f'{row["online_optimizer_steps"]} | {_fmt(row["training_ms_per_pass_frame"])} / '
                        f'{_fmt(row["training_ms_per_whole_frame"])} |')
    text.extend(['', '## Provenance', '',
                 'The run manifest provides the archived source receipts, matched-seed checkpoints, '
                 'and input evidence. The reporting layer checks common frame hashes for every scenario/seed.'])
    for key in ('identity_sha256', 'source_head', 'origin_session', 'origin_thread', 'archive_manifests',
                'archives', 'rf_frozen_protocol', 'reference_evidence'):
        if key in metadata:
            item = metadata[key]
            if isinstance(item, Mapping):
                item = {k: v for k, v in item.items()
                        if isinstance(k, str) and (k.endswith('sha256') or
                        (isinstance(v, Mapping) and 'sha256' in v))}
            if item:
                text.append(f'- `{key}` · `{json.dumps(item, sort_keys=True, default=str)}`')
    text.extend(['', '## Direct artifacts', ''])
    text.extend(f'- [{name}]({name})' for name in TABLES)
    text.extend(f'- [{name} PNG]({name}.png) · [{name} PDF]({name}.pdf)' for name in FIGURES)
    return '\n'.join((*text, ''))


def _csv_bytes(rows, fields):
    with StringIO(newline='') as buffer:
        writer = csv.DictWriter(buffer, fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
        return buffer.getvalue().encode('utf-8')


def publish(root, rows_by_job, profile_rows_by_method, metadata):
    """Write publication artifacts for prevalidated rows and return Step 2 file receipts.

    ``metadata['stage']`` names ``run`` or ``smoke``. Raw arrays remain unmodified
    and archive validation belongs to the runner.
    """
    spec = _scenarios()
    root = Path(root)
    stage = metadata['stage']
    if stage not in ('run', 'smoke'):
        raise ValueError(f'unknown publication stage: {stage!r}')
    smoke = stage == 'smoke'
    relative = spec.OUTPUT_RELATIVE / 'smoke' if smoke else spec.OUTPUT_RELATIVE
    if not root.is_absolute() or root.resolve() != root or root.parts[-len(relative.parts):] != relative.parts:
        raise ValueError(f'publication requires the canonical Milestone 3 {stage} path ending in {relative}')
    seeds, active_seeds, methods = _products(spec, rows_by_job, profile_rows_by_method, stage)
    groups = _observations(rows_by_job, methods, active_seeds, smoke)
    summary, s1_paired, rf_paired = _statistics(spec, groups, methods, seeds)
    profiles = [profile_rows((spec.S1, 42, method), profile_rows_by_method[method])
                for method in PROFILE_METHODS]
    reference = [row['exogenous_hash'] for row in rows_by_job[spec.S1, 42, methods[spec.S1][0]]]
    profile_reference = [row['exogenous_hash'] for row in profile_rows_by_method[PROFILE_METHODS[0]]]
    overlap = min(len(reference), len(profile_reference))
    if (reference[:overlap] != profile_reference[:overlap]
            or any([row['exogenous_hash'] for row in rows] != profile_reference
                   for rows in profile_rows_by_method.values())):
        raise ValueError('S1 serial profiles require the common seed-42 exogenous prefix')
    tracking = list(tidal_tracking(rows_by_job, TRACKING_METHODS, active_seeds))
    rf_timing = _rf_timing_rows(spec, rows_by_job, active_seeds, methods[spec.S3], smoke)
    interval_fields = (*STATS_FIELDS, *(f'seed_{seed}' for seed in seeds))
    summary_fields = (*WINDOW_FIELDS, 'method', 'metric', *interval_fields)
    paired_fields = (*WINDOW_FIELDS, 'metric', *PAIR_FIELDS, *interval_fields)
    timing_fields = ('scenario', 'seed', 'method', 'frames', 'pass_frame_start',
                     'pass_frame_stop_exclusive', *RF_TIMING_FIELDS)
    profile_fields = ('scenario', 'seed', 'method', 'warmup_frames', 'frame_start',
                      'frame_stop_exclusive', 'frames', 'warmup_online_updates', 'warmup_optimizer_steps',
                      'online_updates', 'online_optimizer_steps', 'online_update_frames',
                      *(f'{prefix}_{field}' for prefix in TIMING_FIELDS for field in TIMING_METRICS))
    hotspots = {name: '+'.join(f'BS{station}' for station in stations)
                for name, _, _, stations in _phases(spec)}
    s2 = [row for row in summary if row['scenario'] == spec.S2]
    s3 = [{'kind': 'method_summary', **row} for row in summary if row['scenario'] == spec.S3]
    s3.extend({'kind': 'paired_difference', **row} for row in rf_paired)
    s3.extend({'kind': 'seed_timing', **row} for row in rf_timing)
    payloads = {
        S1_SUMMARY_CSV: _csv_bytes((row for row in summary if row['scenario'] == spec.S1), summary_fields),
        S1_PAIRED_CSV: _csv_bytes(s1_paired, paired_fields),
        S2_SUMMARY_CSV: _csv_bytes((row for row in s2 if row['window'] not in hotspots), summary_fields),
        S2_PHASES_CSV: _csv_bytes(({**row, 'hotspot_stations': hotspots[row['window']]}
                                  for row in s2 if row['window'] in hotspots),
                                 (*summary_fields, 'hotspot_stations')),
        S3_SUMMARY_CSV: _csv_bytes(s3, tuple(dict.fromkeys(('kind', *summary_fields,
                                                         *paired_fields, *timing_fields)))),
        S1_LATENCY_CSV: _csv_bytes(profiles, profile_fields),
    }
    payloads['report.md'] = _report(spec, summary, rf_paired, tracking, profiles, rf_timing,
                                   metadata, stage).encode('utf-8')
    payloads.update(_figure_payloads(spec, summary, rf_paired, tracking, methods, smoke))

    step2 = import_module('analysis.run_v2_physical_step2_benchmark')
    atomic_bytes = import_module('analysis.run_solver_objective_audit').atomic_bytes

    targets = {name: step2.target(root, root / name) for name in payloads}
    for name, path in targets.items():
        if path.exists() and path.read_bytes() != payloads[name]:
            raise ValueError(f'publication would replace an existing artifact: {path}')
    receipts = {}
    for name, data in payloads.items():
        path = targets[name]
        if not path.exists():
            atomic_bytes(path, data)
        receipts[name] = step2.file_receipt(root, path)
        if (receipts[name]['sha256'], receipts[name]['bytes']) != (hashlib.sha256(data).hexdigest(), len(data)):
            raise ValueError(f'publication bytes changed: {path}')
    return receipts


def verify_artifacts(root, receipts):
    """Recheck the direct publication artifact receipts."""
    step2 = import_module('analysis.run_v2_physical_step2_benchmark')
    root = Path(root)
    if set(receipts) != set(ARTIFACTS):
        raise ValueError('Milestone 3 receipts must match the exact publication artifact set')
    for name, receipt in receipts.items():
        step2.check_receipt(root, receipt, root / name)
