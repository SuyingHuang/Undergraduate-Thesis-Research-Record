"""Per-frame and per-window diagnostics for the Phase-2 gating/load controls.

The module is deliberately a pure, read-only helper: ``analyze`` only reads the
caller's raw records and returns JSON-friendly dictionaries.  It never writes a
file, never re-runs a policy, and never looks beyond the current row except for
the explicitly requested rolling demand, prediction-error histories and the
previous frame's ``after.Q_bs_bits`` used only when a row omits pressure.

Entry point::

    frames, windows = analyze(rows, scenario, seed, method)

``rows`` are the un-renamed original records (their ``method`` field still
names the archived source arm).  ``method`` is one of the nine display names in
``METHODS``.  The six ``WINDOWS`` definitions are imported from
:mod:`analysis.phase11_metrics` rather than copied here.
"""
from __future__ import annotations

import math
import statistics

import numpy as np

from analysis.phase11_metrics import WINDOWS


METHODS = (
    'Always_Restore',
    'Always_DropDuplicate',
    'Always_AdaptiveBudget',
    'Gated_Restore',
    'Gated_DropDuplicate',
    'Gated_AdaptiveBudget',
)
NEW_METHODS = METHODS[2:]
EXTERNAL_METHODS = ('Baseline', 'MultiScale', 'LoadAware')
ALL_METHODS = EXTERNAL_METHODS + METHODS

GATE_THRESHOLD = 1.5
DEMAND_WINDOW = 8
ERROR_WINDOW = 8
FIRST_BATCH_LIMIT = 5
FRAME_LIMIT = 16


# ---------------------------------------------------------------------------
# small, dependency-free helpers

_GATE_OFF_REASONS = frozenset(('gate_off', 'warmup', 'no_demand', 'flat_demand'))


def _num(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    if not math.isfinite(value):
        return None
    return value


def _int(value):
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _bool(value):
    if isinstance(value, bool):
        return value
    return None


def _list(value):
    return value if isinstance(value, (list, tuple)) else []


def _mean(values):
    values = [value for value in values if value is not None]
    if not values:
        return None
    return float(sum(values) / len(values))


def _rate(numerator, denominator):
    if not denominator:
        return None
    return float(numerator) / float(denominator)


def _median(values):
    values = [float(value) for value in values if value is not None]
    if not values:
        return None
    return float(statistics.median(values))


def _vector(value):
    if not isinstance(value, (list, tuple)):
        return None
    return [float(_num(item) or 0.0) for item in value]


def _matrix(value):
    if not isinstance(value, (list, tuple)) or not value:
        return None
    if any(not isinstance(row, (list, tuple)) for row in value):
        return None
    return value


def _phase(row):
    search = row.get('search_record')
    if not isinstance(search, dict):
        search = {}
    phase = search.get('phase1')
    if not isinstance(phase, dict):
        phase = row.get('phase1')
    if not isinstance(phase, dict):
        phase = {}
    return search, phase


def _row_frame(row, fallback):
    value = row.get('frame')
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return fallback


def _action(row):
    value = row.get('action')
    return value if isinstance(value, dict) else {}


def _local_decisions(row, action):
    value = action.get('l')
    if value is None:
        value = row.get('l')
    if value is None:
        value = row.get('local')
    return value


def _demand_workload(row, action):
    """Exact demand and workload vectors; demand uses only non-local work."""
    workload = _matrix(row.get('workload_bits'))
    local = _local_decisions(row, action)
    if workload is not None and isinstance(local, (list, tuple)):
        work = np.asarray(workload, dtype=float)
        local = np.asarray(local)
        if work.ndim == 2 and local.shape == work.shape:
            demand = np.where((local == 0) & (work > 0), work, 0.0).sum(axis=1)
            station_workload = work.sum(axis=1)
            return ([float(value) for value in demand],
                    [float(value) for value in station_workload])
    demand = _vector(row.get('station_demand_bits')) or []
    station_workload = _vector(row.get('station_workload_bits')) or []
    return demand, station_workload


def _after_queue(row):
    """The raw ``after.Q_bs_bits`` matrix, used as the next frame's queue."""
    after = row.get('after')
    value = after.get('Q_bs_bits') if isinstance(after, dict) else None
    if not isinstance(value, (list, tuple)):
        for key in ('Q_bs_after', 'bs_queue_after'):
            value = row.get(key)
            if isinstance(value, (list, tuple)):
                break
    if not isinstance(value, (list, tuple)):
        return None
    return np.asarray(value, dtype=float)


def _pressure_and_priority(row, phase, demand, previous_after):
    """Use the published pressure/priority, rebuilding only when absent."""
    pressure = _vector(phase.get('pressure_bits')) or None
    if pressure is None:
        pressure = _vector(row.get('pressure_bits')) or None
    priority = _int(phase.get('priority_station'))
    if priority is None:
        priority = _int(row.get('priority_station'))
    if pressure is None:
        queue = np.zeros(len(demand), dtype=float)
        if previous_after is not None:
            value = np.asarray(previous_after, dtype=float)
            if value.ndim == 2:
                value = value.sum(axis=1)
            elif value.ndim > 2:
                value = value.reshape(value.shape[0], -1).sum(axis=1)
            else:
                value = value.reshape(-1)
            if value.size == len(demand):
                queue = value
        pressure = [float(value) for value in np.asarray(demand) + queue]
    if priority is None and pressure:
        priority = max(range(len(pressure)), key=lambda index: pressure[index])
    return pressure, priority


def _forecast_k(row, search, phase):
    for source in (phase, search, row):
        value = _int(source.get('forecast_optional_k'))
        if value is not None:
            return max(0, value)
    mandatory = _mandatory(row, phase)
    available = _available(row, search, phase)
    raw = search.get('forecast_total_leo')
    if raw is None:
        raw = row.get('forecast_total_leo')
    number = _num(raw)
    if number is None:
        return 0
    return min(available, max(0, int(round(number)) - mandatory))


def _mandatory(row, phase):
    for source in (phase, row):
        for key in ('mandatory', 'forced_sat_users_count'):
            value = _int(source.get(key)) if isinstance(source, dict) else None
            if value is not None:
                return max(0, value)
    return 0


def _available(row, search, phase):
    for source in (phase, search, row):
        for key in ('available_optional_users', 'eligible_optional_users'):
            value = _int(source.get(key)) if isinstance(source, dict) else None
            if value is not None:
                return max(0, value)
    return 0


def _load_flags(row):
    try:
        from analysis.phase1_candidate_report import _load_flags as flags
        result = flags(row)
        return result if isinstance(result, dict) else None
    except Exception:
        return None


def _gate_history(seen, demand_max, demand_min):
    if seen < 4:
        return False, 'warmup'
    if demand_max <= 0:
        return False, 'no_demand'
    if demand_max < GATE_THRESHOLD * demand_min:
        return False, 'flat_demand'
    return True, 'varying_demand'


def _gate(method, phase, seen, demand_max, demand_min):
    if method in ('Baseline', 'MultiScale'):
        return False, 'external_gate_off'
    if method == 'LoadAware':
        return True, 'external_loadaware'
    if method in ('Always_Restore', 'Always_DropDuplicate'):
        return True, 'always_on'
    # The four new arms publish their real gate decision in phase1.
    reason = phase.get('gate_reason')
    reason = reason if isinstance(reason, str) else None
    enabled = _bool(phase.get('gate_enabled'))
    if enabled is None:
        if reason is not None:
            enabled = reason not in _GATE_OFF_REASONS
        elif method.startswith('Always_'):
            enabled = True
        else:
            enabled, fallback_reason = _gate_history(seen, demand_max, demand_min)
            reason = fallback_reason
    if reason is None:
        reason = 'always_on' if method.startswith('Always_') else (
            'varying_demand' if enabled else 'gate_off')
    return bool(enabled), reason


def _multiscale(method, phase, k, gate_enabled):
    if method in ('Baseline', 'LoadAware'):
        return False
    value = _bool(phase.get('multiscale_triggered'))
    if value is not None:
        return value
    if method == 'MultiScale':
        return int(k) >= 7
    return bool(gate_enabled and int(k) >= 7)


def _restore_k(method, k, available, multiscale=None, gate_enabled=True):
    """Pending restoration cardinality r from the real gate/multiscale state."""
    if not gate_enabled:
        return None
    if multiscale is None:
        multiscale = int(k) >= 7
    if method == 'LoadAware':
        raw = int(k) + 2
    else:
        raw = 6 if (int(k) >= 7 and bool(multiscale)) else int(k) + 2
    return min(int(available), max(0, int(raw)))


def _raw_restore_k(method, k, multiscale):
    if method == 'LoadAware':
        return int(k) + 2
    return 6 if (int(k) >= 7 and bool(multiscale)) else int(k) + 2


def _budget_fields(method, phase, gate_enabled, load_proposed, duplicate,
                   attempted, performed):
    if method in EXTERNAL_METHODS:
        return 'external_control', 'external_control'
    if method == 'Always_Restore':
        return 'fixed_restore', 'fixed_restore'
    if method == 'Always_DropDuplicate':
        return 'fixed_drop', 'fixed_drop'
    policy = phase.get('budget_policy')
    policy = policy if isinstance(policy, str) else None
    if policy is None:
        if method.endswith('AdaptiveBudget'):
            policy = 'adaptive_budget'
        elif method.endswith('Restore'):
            policy = 'fixed_restore'
        else:
            policy = 'fixed_drop'
    reason = phase.get('budget_decision_reason')
    if not isinstance(reason, str):
        reason = phase.get('decision_reason')
    if not isinstance(reason, str):
        reason = ('restore_performed' if performed
                  else 'fixed_drop' if method.endswith('DropDuplicate')
                  else 'load_unique' if not duplicate
                  else 'coverage_not_improved')
    return policy, reason


def _valid_error(row, available, selected, forecast):
    if available is None or available <= 0:
        return False
    if selected is None or forecast is None:
        return False
    return row.get('true_dpp_accepted') is True


def _online_update(row):
    value = row.get('online_update_frame')
    if isinstance(value, bool):
        return value
    updates = row.get('online_updates')
    if isinstance(updates, int) and not isinstance(updates, bool):
        return updates > 0
    value = row.get('online_update')
    if isinstance(value, dict):
        return True
    return bool(value) if isinstance(value, bool) else False


def _online_replay_batch(row):
    update = row.get('online_update')
    if not isinstance(update, dict):
        return []
    return list(update.get('batch_frames') or [])


def _neighborhood(search, first_total):
    value = _int(search.get('climb_used'))
    if value is not None:
        return value
    used = _int(search.get('used'))
    if used is not None and first_total is not None:
        return max(0, used - first_total)
    return None


def _counts_without_restored(counts, kinds, pending, original, index=None):
    """Remove one back-filled slot, using the published restore index first."""
    counts = list(counts or ())
    if not original or pending is None:
        return counts
    kinds = list(kinds or ())
    if (isinstance(index, int) and not isinstance(index, bool)
            and 0 <= index < len(counts) and counts[index] == pending):
        del counts[index]
        return counts
    for position in range(len(counts) - 1, -1, -1):
        if counts[position] != pending:
            continue
        if not kinds or (position < len(kinds) and kinds[position] == 'prefix'):
            del counts[position]
            return counts
    for position in range(len(counts) - 1, -1, -1):
        if counts[position] == pending:
            del counts[position]
            break
    return counts


def _adaptive_addable(frame):
    """True only when the pending r can add a candidate on this frame."""
    if not frame.get('load_duplicate'):
        return False
    pending = frame.get('restoration_candidate_k')
    available = frame.get('available_optional_users')
    if pending is None or available is None or available <= 0:
        return False
    counts = list(frame.get('first_counts') or ())
    kinds = list(frame.get('first_kinds') or ())
    if not kinds:
        kinds = ['prefix'] * len(counts)
    pairs = [(kind, count) for kind, count in zip(kinds, counts)
             if kind != 'load']
    counts = _counts_without_restored(
        [count for _, count in pairs], [kind for kind, _ in pairs], pending,
        frame.get('original_candidate_restored'))
    return pending not in counts


# ---------------------------------------------------------------------------
# frame construction


def analyze(rows, scenario, seed, method):
    """Return ``(frames, windows)`` for one scenario/seed/display method."""
    if not isinstance(method, str) or method not in ALL_METHODS:
        raise ValueError('unknown Phase-2 method: {!r}'.format(method))
    if not isinstance(rows, (list, tuple)):
        raise TypeError('rows must be a sequence of mappings')

    ordered = []
    for position, row in enumerate(rows):
        if not isinstance(row, dict):
            raise TypeError('row {} is not a mapping'.format(position))
        ordered.append((_row_frame(row, position), position, row))
    ordered.sort(key=lambda item: (item[0], item[1]))

    frames = []
    demand_history = []
    error_history = []
    previous_after = None

    for frame, _, row in ordered:
        search, phase = _phase(row)
        action = _action(row)

        demand, station_workload = _demand_workload(row, action)
        pressure, priority = _pressure_and_priority(
            row, phase, demand, previous_after)

        demand_history.append(demand)
        recent_demand = demand_history[-DEMAND_WINDOW:]
        if recent_demand:
            rolling = [float(value) for value in
                       np.mean(np.asarray(recent_demand, dtype=float), axis=0)]
        else:
            rolling = []
        demand_history_length = min(DEMAND_WINDOW, len(demand_history))
        demand_max = max(rolling) if rolling else 0.0
        demand_min = min(rolling) if rolling else 0.0

        gate_enabled, gate_reason = _gate(
            method, phase, len(demand_history), demand_max, demand_min)

        k = _forecast_k(row, search, phase)
        available = _available(row, search, phase)
        mandatory = _mandatory(row, phase)
        multiscale = _multiscale(method, phase, k, gate_enabled)

        first_counts = [value for value in _list(phase.get('first_counts'))
                        if isinstance(value, int) and not isinstance(value, bool)]
        first_kinds = [str(value) for value in _list(phase.get('first_kinds'))]
        load_proposed = _bool(phase.get('load_proposed'))
        if load_proposed is None:
            load_proposed = bool(any(kind == 'load' for kind in first_kinds))
        load_unique = _bool(phase.get('load_unique'))
        if load_unique is None:
            load_unique = bool(load_proposed and
                               any(kind == 'load' for kind in first_kinds))
        load_duplicate = _bool(phase.get('load_duplicate'))
        if load_duplicate is None:
            load_duplicate = bool(load_proposed and not load_unique)
        load_index = _int(phase.get('load_index'))
        if load_index is None and load_unique:
            load_index = next((index for index, kind in enumerate(first_kinds)
                               if kind == 'load'), None)

        first_total = _int(phase.get('first_total'))
        if first_total is None:
            first_total = len(first_counts)
        first_batch_unique_count = _int(phase.get('first_batch_unique_count'))
        if first_batch_unique_count is None:
            first_batch_unique_count = len(first_counts)
        load_station = _int(phase.get('load_station'))
        if load_station is None and load_proposed:
            load_station = priority

        original_candidate_restored = bool(
            _bool(phase.get('original_candidate_restored')) or False)
        attempted = _bool(phase.get('restoration_attempted'))
        if attempted is None:
            attempted = _bool(phase.get('restore_attempted'))
        if attempted is None:
            if method == 'Always_DropDuplicate':
                attempted = False
            elif method in ('Always_Restore', 'LoadAware'):
                attempted = bool(load_duplicate)
            elif method.endswith(('Restore', 'AdaptiveBudget')):
                attempted = bool(load_duplicate)
            else:
                attempted = False
        performed = _bool(phase.get('restoration_performed'))
        if performed is None:
            performed = original_candidate_restored

        # The historical Always_DropDuplicate label is a drop control: it never
        # attempts or performs a restoration, and the published
        # original_candidate_restored flag stays false.  The source evidence is
        # kept separately because the coverage distances still describe the
        # raw first batch; pending r is reconstructed for every method.
        history_original_candidate_restored = original_candidate_restored
        drop_control = method == 'Always_DropDuplicate'
        if drop_control:
            original_candidate_restored = False
            performed = False
            attempted = False
        pending = _restore_k(method, k, available, multiscale=multiscale,
                             gate_enabled=bool(gate_enabled and load_duplicate))
        restoration_candidate_k = _int(phase.get('restoration_candidate_k'))
        if restoration_candidate_k is None:
            restoration_candidate_k = _int(phase.get('restored_candidate_k'))
        if restoration_candidate_k is None:
            restoration_candidate_k = pending
        raw_restore_k = _int(phase.get('raw_restore_k'))
        if raw_restore_k is None and pending is not None:
            raw_restore_k = _raw_restore_k(method, k, multiscale)

        previous_errors = list(error_history[-ERROR_WINDOW:])
        bias = _median(previous_errors)
        estimated = None
        if bias is not None:
            estimated = min(float(available), max(0.0, float(k) + float(bias)))

        coverage_before = None
        coverage_after = None
        adaptive_decision = None
        if method.endswith('AdaptiveBudget') and load_duplicate:
            for key in ('adaptive_restore_decision', 'adaptive_decision',
                        'restore_decision'):
                adaptive_decision = _bool(phase.get(key))
                if adaptive_decision is not None:
                    break
            if adaptive_decision is None:
                adaptive_decision = bool(performed or original_candidate_restored)
        if load_duplicate and bias is not None and restoration_candidate_k is not None:
            counts = list(first_counts)
            if history_original_candidate_restored:
                counts.remove(restoration_candidate_k)
            coverage_before = min(abs(c - estimated) for c in counts)
            coverage_after = min(coverage_before, abs(restoration_candidate_k - estimated))

        budget_policy, decision_reason = _budget_fields(
            method, phase, gate_enabled, load_proposed, load_duplicate,
            attempted, performed)

        selected_optional_k = _num(row.get('selected_optional_k'))
        if selected_optional_k is None:
            selected_optional_k = _num(phase.get('selected_optional_k'))

        flags = _load_flags(row) or {}
        load_first_win = flags.get('first_win')
        load_selected = flags.get('selected')

        successful_moves = _int(search.get('successful_moves'))
        if successful_moves is None:
            successful_moves = _int(phase.get('successful_moves'))
        successful_moves = successful_moves or 0
        corrected = bool(successful_moves > 0)
        first_best = _num(search.get('initial_G1'))
        if first_best is None:
            first_best = _num(phase.get('first_batch_best_score'))
        final_score = _num(row.get('active_score'))
        if final_score is None:
            final_score = _num(search.get('final_G1'))

        record = {
            'scenario': scenario,
            'seed': seed,
            'method': method,
            'frame': frame,
            'source_method': row.get('method'),
            'source_phase1_method': phase.get('method'),
            # Phase-1 record fields, restored with this display method's name.
            'pressure_bits': [float(value) for value in pressure],
            'priority_station': priority,
            'multiscale_triggered': bool(multiscale),
            'load_proposed': bool(load_proposed),
            'load_unique': bool(load_unique),
            'load_index': load_index,
            'first_counts': first_counts,
            'first_kinds': first_kinds,
            'forecast_optional_k': int(k),
            'mandatory': mandatory,
            'available_optional_users': available,
            'budget': phase.get('budget'),
            'first_total': first_total,
            'load_station': load_station,
            # Phase-2 additions.
            'station_demand_bits': [float(value) for value in demand],
            'station_workload_bits': [float(value) for value in station_workload],
            'rolling_station_demand_bits': rolling,
            'demand_history_length': demand_history_length,
            'demand_max': float(demand_max),
            'demand_min': float(demand_min),
            'gate_threshold': GATE_THRESHOLD,
            'gate_enabled': bool(gate_enabled),
            'gate_reason': gate_reason,
            'load_duplicate': bool(load_duplicate),
            'previous_prediction_errors': previous_errors,
            'error_history_length': len(previous_errors),
            'historical_median_bias': bias,
            'estimated_optional_k': estimated,
            'restoration_candidate_k': restoration_candidate_k,
            'coverage_distance_before': coverage_before,
            'coverage_distance_after': coverage_after,
            'restoration_attempted': bool(attempted),
            'restoration_performed': bool(performed),
            'original_candidate_restored': original_candidate_restored,
            'budget_policy': budget_policy,
            'budget_decision_reason': decision_reason,
            'first_batch_unique_count': first_batch_unique_count,
            'restored_candidate_k': restoration_candidate_k,
            'restored_candidate_index': _int(phase.get('restored_candidate_index')),
            'raw_restore_k': raw_restore_k,
            'restore_attempted': bool(attempted),
            # Causal search / commit diagnostics.
            'load_selected': load_selected,
            'load_first_win': load_first_win,
            'adaptive_restore_decision': adaptive_decision,
            'first_batch_best_score': first_best,
            'final_best_score': final_score,
            'successful_moves': successful_moves,
            'corrected': corrected,
            'online_update': _online_update(row),
            'online_replay_batch': _online_replay_batch(row),
            'parameter_sha256_before': row.get('parameter_sha256_before'),
            'parameter_sha256_after': row.get('parameter_sha256_after'),
            'leo_users_by_bs': list(_list(row.get('leo_users_by_bs'))),
            'selected_optional_k': selected_optional_k,
            'true_dpp_accepted': bool(row.get('true_dpp_accepted')),
            'online_adaptation_enabled': bool(row.get('online_adaptation_enabled')),
            'candidate_count': row.get('candidate_count'),
            'search_used': search.get('used'),
            'search_budget': search.get('budget'),
            'neighborhood_evaluations': _neighborhood(search, first_total),
            'load_station_priority': priority,
            'goodput': _num(row.get('goodput')),
        }
        # Keep the original phase-1 evidence traceable without replacing it.
        record['source_load_proposed'] = phase.get('load_proposed')
        record['source_load_unique'] = phase.get('load_unique')
        record['source_original_candidate_restored'] = phase.get('original_candidate_restored')
        record['source_selected_optional_k'] = row.get('selected_optional_k')
        frames.append(record)

        if _valid_error(row, available, selected_optional_k, int(k)):
            error_history.append(float(selected_optional_k) - float(k))
        previous_after = _after_queue(row)

    windows = _windows(frames, scenario)
    return frames, windows


# ---------------------------------------------------------------------------
# windows


def _windows(frames, scenario):
    definitions = WINDOWS.get(scenario)
    if definitions is None:
        definitions = WINDOWS.get('legacy', ())
    result = {}
    for name, start, stop in definitions:
        selected = [frame for frame in frames
                    if isinstance(frame.get('frame'), int)
                    and start <= frame['frame'] < stop]
        result[name] = _window_metrics(selected, start, stop)
    return result


def _runs(selected, key):
    runs = []
    current = None
    length = 0
    for frame in selected:
        value = bool(frame.get(key))
        if current is None or value == current:
            current = value
            length += 1
        else:
            runs.append((current, length))
            current = value
            length = 1
    if current is not None:
        runs.append((current, length))
    return runs


def _window_metrics(selected, start, stop):
    total = len(selected)
    on_flags = [bool(frame.get('gate_enabled')) for frame in selected]
    on_count = sum(1 for value in on_flags if value)
    switches = sum(1 for index in range(1, total)
                   if on_flags[index] != on_flags[index - 1])
    runs = _runs(selected, 'gate_enabled')
    on_runs = [length for state, length in runs if state]
    off_runs = [length for state, length in runs if not state]

    first_on = next((frame['frame'] for frame in selected
                     if frame.get('gate_enabled')), None)
    first_on_offset = None if first_on is None else int(first_on) - int(start)

    load_proposed = [frame for frame in selected if frame.get('load_proposed')]
    load_unique = [frame for frame in selected
                   if frame.get('load_unique') and frame.get('gate_enabled')]
    gate_on = [frame for frame in selected if frame.get('gate_enabled')]
    gate_on_unique = [frame for frame in gate_on if frame.get('load_unique')]
    first_defined = [frame for frame in gate_on_unique
                     if frame.get('load_first_win') is not None]
    selected_defined = [frame for frame in gate_on_unique
                        if frame.get('load_selected') is not None]
    duplicates = [frame for frame in selected if frame.get('load_duplicate')]
    attempted = [frame for frame in selected if frame.get('restoration_attempted')]
    performed = [frame for frame in selected if frame.get('restoration_performed')]
    original = [frame for frame in selected if frame.get('original_candidate_restored')]

    adaptive_valid = [frame for frame in selected
                      if _adaptive_addable(frame)
                      and frame.get('adaptive_restore_decision') is not None]
    adaptive_restore = [frame for frame in adaptive_valid
                        if frame.get('adaptive_restore_decision')]
    diff_restore = len(adaptive_valid) - len(adaptive_restore)
    diff_drop = len(adaptive_restore)

    result = {
        'window_start': int(start),
        'window_stop': int(stop),
        'total_frames': total,
        'gate_frames': total,
        'gate_enabled_count': on_count,
        'gate_enabled_numerator': on_count,
        'gate_enabled_denominator': total,
        'gate_enabled_rate': _rate(on_count, total),
        'gate_on_rate': _rate(on_count, total),
        'gate_switches': switches,
        'gate_on_switch_count': switches,
        'gate_on_run_count': len(on_runs),
        'gate_off_run_count': len(off_runs),
        'gate_on_duration_mean': _mean(on_runs),
        'gate_on_duration_max': max(on_runs) if on_runs else None,
        'gate_off_duration_mean': _mean(off_runs),
        'gate_off_duration_max': max(off_runs) if off_runs else None,
        'continuous_on_mean': _mean(on_runs),
        'continuous_on_max': max(on_runs) if on_runs else None,
        'continuous_off_mean': _mean(off_runs),
        'continuous_off_max': max(off_runs) if off_runs else None,
        'first_on_offset': first_on_offset,
        'first_gate_on_offset': first_on_offset,
        'gate_first_on_offset': first_on_offset,
        'first_on_frame': first_on,
        'first_gate_on_frame': first_on,
        'gate_on_load_proposed_count': len(gate_on),
        'gate_on_load_unique_count': len(gate_on_unique),
        'load_first_win_count_gate_on': sum(1 for frame in first_defined
                                            if frame.get('load_first_win')),
        'load_first_win_numerator_gate_on': sum(1 for frame in first_defined
                                                if frame.get('load_first_win')),
        'load_first_win_denominator_gate_on': len(first_defined),
        'load_first_win_rate_gate_on': _rate(
            sum(1 for frame in first_defined if frame.get('load_first_win')),
            len(first_defined)),
        'load_final_selected_count_gate_on': sum(1 for frame in selected_defined
                                                 if frame.get('load_selected')),
        'load_final_selected_numerator_gate_on': sum(1 for frame in selected_defined
                                                     if frame.get('load_selected')),
        'load_final_selected_denominator_gate_on': len(selected_defined),
        'load_final_selected_rate_gate_on': _rate(
            sum(1 for frame in selected_defined if frame.get('load_selected')),
            len(selected_defined)),
        'gate_on_load_first_win_rate': _rate(
            sum(1 for frame in first_defined if frame.get('load_first_win')),
            len(first_defined)),
        'gate_on_load_final_win_rate': _rate(
            sum(1 for frame in selected_defined if frame.get('load_selected')),
            len(selected_defined)),
        'load_proposed_count': len(load_proposed),
        'load_unique_count': len(load_unique),
        'independent_retained_count': len(load_unique),
        'independent_retention_denominator': len(load_proposed),
        'independent_retention_rate': _rate(len(load_unique), len(load_proposed)),
        'load_unique_given_proposed_rate': _rate(len(load_unique), len(load_proposed)),
        'load_duplicate_count': len(duplicates),
        'restoration_attempted_count': len(attempted),
        'restoration_performed_count': len(performed),
        'restored_given_duplicate_numerator': len(performed),
        'restored_given_duplicate_denominator': len(duplicates),
        'original_candidate_restored_count': len(original),
        'restored_given_duplicate': _rate(len(performed), len(duplicates)),
        'restoration_rate_given_duplicate': _rate(len(performed), len(duplicates)),
        'restored_rate_given_duplicate': _rate(len(performed), len(duplicates)),
        'adaptive_valid_frame_count': len(adaptive_valid),
        'adaptive_restore_count': len(adaptive_restore),
        'adaptive_drop_count': len(adaptive_valid) - len(adaptive_restore),
        'adaptive_vs_restore_diff_count': diff_restore,
        'adaptive_vs_restore_numerator': diff_restore,
        'adaptive_vs_restore_denominator': len(adaptive_valid),
        'adaptive_vs_restore_diff_rate': _rate(diff_restore, len(adaptive_valid)),
        'adaptive_diff_vs_restore_rate': _rate(diff_restore, len(adaptive_valid)),
        'adaptive_vs_drop_diff_count': diff_drop,
        'adaptive_vs_drop_numerator': diff_drop,
        'adaptive_vs_drop_denominator': len(adaptive_valid),
        'adaptive_vs_drop_diff_rate': _rate(diff_drop, len(adaptive_valid)),
        'adaptive_diff_vs_drop_rate': _rate(diff_drop, len(adaptive_valid)),
    }

    station_count = max((len(frame.get('station_demand_bits') or ())
                         for frame in selected), default=0)
    demand_means, workload_means = [], []
    for station in range(station_count):
        demand_values = [frame['station_demand_bits'][station]
                         for frame in selected
                         if len(frame.get('station_demand_bits') or ()) > station]
        workload_values = [frame['station_workload_bits'][station]
                           for frame in selected
                           if len(frame.get('station_workload_bits') or ()) > station]
        demand = _mean(demand_values)
        workload = _mean(workload_values)
        demand_means.append(demand)
        workload_means.append(workload)
        result['BS{}_demand_mbit'.format(station)] = (
            None if demand is None else float(demand) / 1e6)
        result['BS{}_workload_mbit'.format(station)] = (
            None if workload is None else float(workload) / 1e6)
    result['total_demand_mbit'] = (
        None if not demand_means or any(v is None for v in demand_means)
        else float(sum(demand_means)) / 1e6)
    result['total_workload_mbit'] = (
        None if not workload_means or any(v is None for v in workload_means)
        else float(sum(workload_means)) / 1e6)
    # Every value in a window mapping is a scalar or None.
    return result


__all__ = ['METHODS', 'NEW_METHODS', 'EXTERNAL_METHODS', 'analyze']
