"""Phase 2 adaptive-candidate metrics.

Read the sealed Phase 2 inventory (``OUT/science.json``), stream the nine
method groups one scenario/seed at a time, verify every receipt, identity,
gate credential and exogenous tape, and publish the machine-readable tables
requested by the Phase 2 work order.

The six formal candidate methods are kept in their frozen order.  The three
historical controls (``Baseline``, ``MultiScale``, ``LoadAware``) come from the
same sealed Phase 1.1 chunks.  Five historical display names are rebound to
their original Phase 1.1/Phase 1 method names; the original receipt, identity
and ``source_method`` are always preserved.

The Phase 2 per-frame/per-window diagnostics are implemented by a separate
author in ``analysis.phase2_diagnostics``.  It is imported lazily, inside the
run, so importing this metrics module never creates or requires that file.

Run from the project root with::

    python -B -m analysis.phase2_metrics
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import numbers
import re
from pathlib import Path
from unittest.mock import patch

from analysis import phase11_metrics as z


PROJECT = Path(__file__).resolve().parents[1]
BASE = PROJECT / 'results/v2_physical_scaling_20261205'
OUT = BASE / 'phase2_adaptive_candidate_5seed'
P11 = BASE / 'phase1_candidate_ablation_v2_5seed'
OLD = BASE / 'phase1_candidate_ablation_5seed'

# Frozen public inventory hashes.  P11/science.json and P11/manifest.json are
# the exact historical inputs copied into OUT/science.json.
P11_SCIENCE_SHA256 = (
    '5b2d65880617340ea8136c8786180a0704abb4bcef03f0b39f8ace6dc2eee0a1')
P11_MANIFEST_SHA256 = (
    '76a59d79503aa322e07516303481f9f0592f847e75659136b7ac2982926bc15f')
OLD_SCIENCE_SHA256 = z.OLD_SHA256

# Frozen six-method candidate matrix.  NEW is exactly METHODS[2:].
METHODS = (
    'Always_Restore',
    'Always_DropDuplicate',
    'Always_AdaptiveBudget',
    'Gated_Restore',
    'Gated_DropDuplicate',
    'Gated_AdaptiveBudget',
)
NEW = METHODS[2:]
CONTROLS = ('Baseline', 'MultiScale', 'LoadAware')
ALL_METHODS = METHODS + CONTROLS

# The five historical display names and their original sealed method names.
HISTORICAL_SOURCE = {
    'Baseline': 'Baseline',
    'MultiScale': 'MultiScale',
    'LoadAware': 'LoadAware',
    'Always_Restore': 'MultiScale_LoadAware',
    'Always_DropDuplicate': 'MultiScale_LoadAware_DropDuplicate',
}

# The original sealed method name carried by each P11 chunk.  Note that the
# P11 binding for 'Always_DropDuplicate' is indexed by
# 'MultiScale_LoadAware_DropDuplicate' but its source_method remains
# 'MultiScale_LoadAware'.
HISTORICAL_SOURCE_METHOD = {
    'Baseline': 'Baseline',
    'MultiScale': 'MultiScale',
    'LoadAware': 'LoadAware',
    'Always_Restore': 'MultiScale_LoadAware',
    'Always_DropDuplicate': 'MultiScale_LoadAware',
}

EFFECTS = (
    'Gate',
    'DropDuplicate',
    'AdaptiveBudget',
    'Gate_x_DropDuplicate',
    'Gate_x_AdaptiveBudget',
)

FRAME_BASE = (
    'scenario', 'seed', 'method', 'frame',
    'gate_enabled', 'station_demand_bits', 'rolling_station_demand_bits',
    'demand_max', 'demand_min', 'load_duplicate', 'restoration_performed',
    'historical_median_bias', 'forecast_optional_k', 'selected_optional_k',
    'first_batch_unique_count', 'neighborhood_evaluations', 'leo_users_by_bs',
)

GATING_CORE = ('gate_enabled_rate', 'gate_switches',
               'restored_given_duplicate')
BUDGET_CORE = (
    'forecast_optional_k', 'selected_optional_k', 'historical_median_bias',
    'demand_max', 'demand_min', 'budget_mean', 'used_mean', 'at_budget_rate',
)
# The independent adaptive-budget table also carries the mechanism counts and
# the candidate/neighborhood/prediction diagnostics, including the metrics
# whose names start with these tokens.
BUDGET_PREFIXES = ('restor', 'duplicate', 'neighbor', 'first_batch')
BUDGET_EXTRA_TOKENS = (
    'candidate', 'unique_actions', 'unique_count',
    'prediction', 'predicted', 'deviation', 'error',
)

PAIR_FIELDS = (
    'scenario', 'seed', 'lhs', 'rhs', 'frames',
    'first_b_frame', 'b_divergences',
    'first_state_hash_frame', 'state_hash_divergences',
    'first_parameter_sha256_after_frame',
    'parameter_sha256_after_divergences',
    'first_batch_frames_frame', 'batch_frames_divergences',
    'first_corrected_frame', 'corrected_divergences',
    'first_divergence_frame',
)


def _m3():
    return z._m3()


def _diagnostics_module():
    # Deliberately lazy: this module is authored separately and must not be
    # created by the metrics integration.
    from analysis import phase2_diagnostics as module
    return module


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'),
                      allow_nan=False)


def _input_row_hashes(rows):
    return [row.get('exogenous_hash') for row in rows]


def _expected_keys():
    return {(scenario, seed, method)
            for scenario in z.SCENARIOS
            for seed in z.SEEDS
            for method in ALL_METHODS}


def _source_root(source):
    if source == 'phase2':
        return OUT
    if source == 'phase11':
        return P11
    if source == 'phase1':
        return OLD
    raise ValueError('unknown chunk source: %r' % (source,))


def _context():
    """Load and cross-check the three sealed inventories and their inputs."""
    _require(OUT.is_dir(), 'missing Phase 2 directory: %s' % OUT)
    _require((OUT / 'science.json').is_file(),
             'missing Phase 2 science.json: %s' % (OUT / 'science.json'))
    _require((P11 / 'science.json').is_file(),
             'missing Phase 1.1 science.json: %s' % (P11 / 'science.json'))
    _require((OLD / 'science.json').is_file(),
             'missing historical science.json: %s' % (OLD / 'science.json'))

    _require(z._file_sha256(P11 / 'science.json') == P11_SCIENCE_SHA256,
             'Phase 1.1 science.json SHA-256 changed')
    manifest = P11 / 'manifest.json'
    z.require(manifest.is_file(),
              'missing Phase 1.1 manifest.json: %s' % manifest)
    _require(z._file_sha256(manifest) == P11_MANIFEST_SHA256,
             'Phase 1.1 manifest.json SHA-256 changed')
    _require(z._file_sha256(OLD / 'science.json') == OLD_SCIENCE_SHA256,
             'historical science.json SHA-256 changed')

    science = _m3().read_sealed(OUT / 'science.json')
    p11 = _m3().read_sealed(P11 / 'science.json')
    old = _m3().read_sealed(OLD / 'science.json')

    for name, document in (('Phase 2', science), ('Phase 1.1', p11),
                           ('historical', old)):
        z.require(z._sha(document.get('identity')),
                  '%s science identity is not a sha256' % name)

    new_inputs = z._read_inputs(OUT, science)
    p11_inputs = z._read_inputs(P11, p11)
    old_inputs = z._read_inputs(OLD, old)
    for name, inputs, document in (
            ('Phase 2', new_inputs, science),
            ('Phase 1.1', p11_inputs, p11),
            ('historical', old_inputs, old)):
        z.require(inputs is not None, '%s inputs manifest is missing' % name)
        z.require(_m3().checksum(inputs) == document['identity'],
                  '%s identity is not the inputs manifest checksum' % name)

    gate = science.get('gate')
    z.require(isinstance(gate, dict) and gate,
              'Phase 2 science gate is missing')
    _m3().verify_gate(OUT, OUT, gate)

    chunks = science.get('chunks')
    z.require(isinstance(chunks, dict), 'Phase 2 science.json has no chunks')
    expected = _expected_keys()
    expected_keys = {'%s/%d/%s' % key for key in expected}
    actual = set(chunks)
    z.require(actual == expected_keys,
              'Phase 2 chunk product differs: missing=%r extra=%r'
              % (sorted(expected_keys - actual)[:5],
                 sorted(actual - expected_keys)[:5]))

    p11_chunks = p11.get('chunks')
    z.require(isinstance(p11_chunks, dict),
              'Phase 1.1 science.json has no chunks')

    sources = {}
    for scenario, seed, method in sorted(expected):
        key = '%s/%d/%s' % (scenario, seed, method)
        binding = chunks[key]
        z.require(isinstance(binding, dict),
                  'chunk binding is not a mapping: %s' % key)
        for field in ('source', 'source_method', 'chunk', 'identity'):
            z.require(field in binding,
                      'chunk binding misses %s: %s' % (field, key))
        source = binding['source']
        z.require(source in ('phase2', 'phase11', 'phase1'),
                  'unknown chunk source: %s' % key)
        z.require(z._sha(binding['identity']),
                  'chunk identity is not a sha256: %s' % key)
        if method in NEW:
            z.require(source == 'phase2',
                      'new method is not sourced from Phase 2: %s' % key)
            z.require(binding['source_method'] == method,
                      'new chunk source_method differs: %s' % key)
        else:
            z.require(source in ('phase11', 'phase1'),
                      'historical chunk is not sourced from history: %s' % key)
            z.require(method in HISTORICAL_SOURCE,
                      'historical method is not mapped: %s' % method)
            p11_key = '%s/%d/%s' % (
                scenario, seed, HISTORICAL_SOURCE[method])
            z.require(p11_key in p11_chunks,
                      'Phase 1.1 binding is missing: %s' % p11_key)
            prior = p11_chunks[p11_key]
            for field in ('source', 'source_method', 'chunk', 'identity'):
                z.require(binding[field] == prior.get(field),
                          'historical binding changed %s: %s' % (field, key))
            z.require(binding['source_method']
                      == HISTORICAL_SOURCE_METHOD[method],
                      'historical source_method differs: %s' % key)
        sources.setdefault(source, 0)
        sources[source] += 1

    z.require(sources.get('phase2') == len(NEW) * len(z.SCENARIOS) * len(z.SEEDS),
              'Phase 2 chunk count differs')
    z.require(sources.get('phase11', 0) + sources.get('phase1', 0)
              == len(HISTORICAL_SOURCE) * len(z.SCENARIOS) * len(z.SEEDS),
              'historical chunk count differs')

    return {
        'science': science,
        'p11': p11,
        'old': old,
        'inputs': {
            'phase2': new_inputs,
            'phase11': p11_inputs,
            'phase1': old_inputs,
        },
        'identity': {
            'phase2': science['identity'],
            'phase11': p11['identity'],
            'phase1': old['identity'],
        },
        'chunks': chunks,
    }


def _read_chunk(context, scenario, seed, method):
    key = '%s/%d/%s' % (scenario, seed, method)
    binding = context['chunks'][key]
    source = binding['source']
    source_method = binding['source_method']
    root = _source_root(source)
    identity = context['identity'][source]
    inputs = context['inputs'][source]

    z.require(binding['identity'] == identity,
              'chunk binding identity differs from its source science: %s' % key)
    receipt = binding['chunk']
    z.require(isinstance(receipt, dict), 'chunk receipt is not a mapping: %s' % key)
    path = root / receipt['path']
    z.require(path.resolve() == path and root in path.parents,
              'chunk receipt escapes its root: %s' % path)
    _m3().check_receipt(root, receipt, path)
    document = _m3().read_sealed(path)

    z.require(document.get('job') == [scenario, seed, source_method],
              'chunk job differs: %s' % path)
    z.require(document.get('identity') == identity,
              'chunk document identity differs: %s' % path)
    gate = document.get('gate')
    z.require(isinstance(gate, dict) and gate,
              'chunk gate credential is missing: %s' % path)
    _m3().verify_gate(root, root, gate)

    rows = document.get('records')
    z.require(isinstance(rows, list), 'chunk records are not a list: %s' % path)
    info = z._validate_rows(rows, scenario, seed, source_method)

    config = document.get('config')
    if not isinstance(config, dict):
        config = {}
    z.require(config.get('completion_accounting_mode') == 'unified',
              'chunk is not unified: %s' % path)
    tolerance = z._num(config.get('completion_tolerance_bits'))
    z.require(tolerance is not None and abs(tolerance - 1e-6) <= 1e-12,
              'chunk completion tolerance is not 1e-6: %s' % path)
    expected_sat = ('single_sat_shared' if scenario == 'S3'
                    else 'multi_sat_ledger')
    z.require(config.get('sat_resource_model') == expected_sat,
              'chunk satellite model differs: %s' % path)

    expected_hashes = z._input_hashes(inputs, scenario, seed)
    row_hashes = _input_row_hashes(rows)
    z.require(expected_hashes is not None,
              'inputs manifest has no tape for %s/%d' % (scenario, seed))
    z.require(row_hashes == expected_hashes,
              'exogenous hashes differ from the inputs manifest: %s' % path)

    budget = z._budget_fields(config, rows, scenario, method)
    config_sha256 = hashlib.sha256(
        json.dumps(config, sort_keys=True, separators=(',', ':')).encode()
    ).hexdigest()
    validation = {
        'source': source,
        'source_root': root.name,
        'scenario': scenario,
        'seed': seed,
        'method': method,
        'source_method': source_method,
        'chunk_key': key,
        'path': receipt['path'],
        'bytes': receipt.get('bytes'),
        'sha256': receipt['sha256'],
        'identity': binding['identity'],
        'source_identity': identity,
        'config_sha256': config_sha256,
        'config': json.dumps(config, sort_keys=True, separators=(',', ':')),
        'receipt': _canonical(receipt),
        'frames': len(rows),
        'status': 'verified',
        'gate_verified': True,
        'input_sha256': hashlib.sha256(
            json.dumps(row_hashes, sort_keys=True,
                       separators=(',', ':')).encode()).hexdigest(),
        'exogenous_verified': True,
        'input_matches_baseline': None,
        'true_dpp_frames': info.get('true_dpp_frames'),
        'unified_frames': len(rows),
        'single_sat_frames': (
            sum(1 for row in rows if row.get('satellite_id') == 'ISS_25544')
            if scenario == 'S3' else 0),
        **budget,
        'physical_hard_violations': info.get('hard_violation_entries'),
    }
    return rows, validation, row_hashes


def _clean_window_values(windows, scenario):
    names = [name for name, _, _ in z.WINDOWS[scenario]]
    z.require(isinstance(windows, dict),
              'diagnostic windows are not a mapping')
    z.require(set(windows) == set(names),
              'diagnostic windows differ for %s: %r'
              % (scenario, sorted(set(windows) ^ set(names))))
    result = {}
    for name in names:
        record = windows[name]
        z.require(isinstance(record, dict),
                  'diagnostic window is not a mapping: %s' % name)
        clean = {}
        for metric, value in record.items():
            if value is None:
                clean[metric] = None
                continue
            if isinstance(value, bool):
                clean[metric] = int(value)
                continue
            if isinstance(value, numbers.Real):
                number = z._num(value)
                if number is not None:
                    clean[metric] = number
                continue
            number = z._num(value)
            if number is not None:
                clean[metric] = number
        result[name] = clean
    return result


def _station_index(station):
    match = re.search(r'(\d+)\s*$', str(station))
    return int(match.group(1)) if match else None


def _item(value, index):
    if isinstance(value, (list, tuple)) and 0 <= index < len(value):
        return value[index]
    return None


def _sum_item(value, index):
    item = _item(value, index)
    if isinstance(item, (list, tuple)):
        return sum(number for number in (z._num(part) for part in item)
                   if number is not None)
    return z._num(item)


def _series_stats(values):
    finite = [number for number in (z._num(value) for value in values)
              if number is not None]
    if not finite:
        return {'mean': None, 'sum': None, 'max': None}
    return {'mean': z._mean(finite), 'sum': sum(finite), 'max': max(finite)}


def _station_extra(rows, frames, start, stop, station):
    """Per-station demand (from diagnostics) and workload (from raw rows)."""
    index = _station_index(station)
    if index is None:
        return {}
    demand, rolling, workload, users = [], [], [], []
    for frame, row in zip(frames[start:stop], rows[start:stop]):
        demand.append(_sum_item(frame.get('station_demand_bits'), index))
        rolling.append(_sum_item(frame.get('rolling_station_demand_bits'), index))
        value = _sum_item(row.get('workload_bits'), index)
        if value is None:
            value = _sum_item(frame.get('workload_bits'), index)
        workload.append(value)
        value = _sum_item(row.get('leo_users_by_bs'), index)
        if value is None:
            value = _sum_item(frame.get('leo_users_by_bs'), index)
        users.append(value)
    demand_stats = _series_stats(demand)
    rolling_stats = _series_stats(rolling)
    workload_stats = _series_stats(workload)
    user_stats = _series_stats(users)
    return {
        'demand_bits_mean': demand_stats['mean'],
        'demand_bits_sum': demand_stats['sum'],
        'demand_bits_max': demand_stats['max'],
        'rolling_demand_bits_mean': rolling_stats['mean'],
        'rolling_demand_bits_sum': rolling_stats['sum'],
        'rolling_demand_bits_max': rolling_stats['max'],
        'workload_bits_mean': workload_stats['mean'],
        'workload_bits_sum': workload_stats['sum'],
        'workload_bits_max': workload_stats['max'],
        'leo_users_mean': user_stats['mean'],
        'leo_users_sum': user_stats['sum'],
    }


def _frame_fields(records):
    fields = list(FRAME_BASE)
    seen = set(fields)
    for record in records:
        for key in record:
            if key not in seen:
                fields.append(key)
                seen.add(key)
    return fields


def _frame_value(value):
    if value is None:
        return ''
    if isinstance(value, bool) or type(value).__name__ == 'bool_':
        return '1' if bool(value) else '0'
    if hasattr(value, 'tolist') and not isinstance(value, (str, bytes)):
        value = value.tolist()
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(value, sort_keys=True, separators=(',', ':'),
                          default=str)
    if isinstance(value, numbers.Integral):
        return str(int(value))
    if isinstance(value, numbers.Real):
        number = float(value)
        return '' if not math.isfinite(number) else repr(number)
    return str(value)


def _write_frame_rows(writer, records):
    for record in records:
        writer.writerow({key: _frame_value(record.get(key))
                         for key in writer.fieldnames})


def _row_b(row):
    action = row.get('action')
    if not isinstance(action, dict):
        return None
    return action.get('b')


def _row_batch(row):
    update = row.get('online_update') or {}
    if not isinstance(update, dict):
        return []
    return update.get('batch_frames', [])


def _row_corrected(row):
    # Per-frame corrected label: the search accepted at least one move.
    # online_update.corrected_batch_count is a batch-level counter and is not
    # this label.
    return int(row['search_record']['successful_moves'] > 0)


def _sequence(value):
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _batch_array(value):
    """Return a plain list so the CSV writer emits a JSON array."""
    if value is None:
        return []
    if hasattr(value, 'tolist') and not isinstance(value, (str, bytes)):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _projection(rows):
    """Only the small fields needed to locate pair divergences."""
    result = []
    for row in rows:
        result.append({
            'b': _canonical(_row_b(row)),
            'state_hash': row.get('state_hash'),
            'parameter_sha256_after': row.get('parameter_sha256_after'),
            'batch_frames': _sequence(_row_batch(row)),
            'corrected': _row_corrected(row),
        })
    return result


def _divergence(scenario, seed, lhs, rhs, left_rows, right_rows):
    left = _projection(left_rows)
    right = _projection(right_rows)
    total = min(len(left), len(right))
    first = {}

    def compare(field):
        flags = [left[index][field] != right[index][field]
                 for index in range(total)]
        first[field] = next((index for index, flag in enumerate(flags) if flag),
                            None)
        return first[field], sum(1 for flag in flags if flag), flags

    first_b, b_count, _ = compare('b')
    first_state, state_count, _ = compare('state_hash')
    first_param, param_count, _ = compare('parameter_sha256_after')
    first_batch, batch_count, _ = compare('batch_frames')
    first_corrected, corrected_count, _ = compare('corrected')
    firsts = [value for value in (first_b, first_state, first_param,
                                  first_batch, first_corrected)
              if value is not None]
    return {
        'scenario': scenario,
        'seed': seed,
        'lhs': lhs,
        'rhs': rhs,
        'frames': total,
        'first_b_frame': first_b,
        'b_divergences': b_count,
        'first_state_hash_frame': first_state,
        'state_hash_divergences': state_count,
        'first_parameter_sha256_after_frame': first_param,
        'parameter_sha256_after_divergences': param_count,
        'first_batch_frames_frame': first_batch,
        'batch_frames_divergences': batch_count,
        'first_corrected_frame': first_corrected,
        'corrected_divergences': corrected_count,
        'first_divergence_frame': min(firsts) if firsts else None,
    }


def _build_paired(metrics, p0_metrics, metric_names):
    paired = []
    for scenario in z.SCENARIOS:
        p0_methods = {key[2] for key in p0_metrics if key[0] == scenario}
        for window, _, _ in z.WINDOWS[scenario]:
            for metric in metric_names:
                if metric in z.CATEGORICAL_METRICS:
                    continue
                pairs = []
                for i in range(len(METHODS)):
                    for j in range(i + 1, len(METHODS)):
                        pairs.append((METHODS[j], METHODS[i]))
                for lhs in METHODS:
                    for rhs in CONTROLS:
                        pairs.append((lhs, rhs))
                if scenario in z.P0_MATCH:
                    for lhs in METHODS:
                        for rhs in z.P0_MATCH[scenario]:
                            pairs.append((lhs, rhs))
                seen = set()
                for lhs, rhs in pairs:
                    if (lhs, rhs) in seen:
                        continue
                    seen.add((lhs, rhs))
                    left = [metrics.get(
                        (scenario, seed, lhs, window), {}).get(metric)
                        for seed in z.SEEDS]
                    if rhs in p0_methods:
                        right = [p0_metrics.get(
                            (scenario, seed, rhs, window), {}).get(metric)
                            for seed in z.SEEDS]
                    else:
                        right = [metrics.get(
                            (scenario, seed, rhs, window), {}).get(metric)
                            for seed in z.SEEDS]
                    record = z._paired_record(left, right, metric)
                    if record['n'] == 0:
                        continue
                    paired.append({'scenario': scenario, 'window': window,
                                   'lhs': lhs, 'rhs': rhs, 'metric': metric,
                                   **record})
    return paired


def _build_effects(metrics, metric_names):
    effects = []
    for scenario in z.SCENARIOS:
        for window, _, _ in z.WINDOWS[scenario]:
            for metric in metric_names:
                if metric in z.CATEGORICAL_METRICS:
                    continue
                columns = {
                    method: [metrics.get(
                        (scenario, seed, method, window), {}).get(metric)
                        for seed in z.SEEDS]
                    for method in METHODS
                }
                values = {effect: [] for effect in EFFECTS}
                for index in range(len(z.SEEDS)):
                    a, b, c, d, e, f = [
                        columns[method][index] for method in METHODS]
                    if not all(z._finite(value)
                               for value in (a, b, c, d, e, f)):
                        for effect in EFFECTS:
                            values[effect].append(None)
                        continue
                    a, b, c, d, e, f = [float(value) for value in
                                        (a, b, c, d, e, f)]
                    values['Gate'].append(
                        ((d - a) + (e - b) + (f - c)) / 3.0)
                    values['DropDuplicate'].append(
                        ((b - a) + (e - d)) / 2.0)
                    values['AdaptiveBudget'].append(
                        ((c - a) + (f - d)) / 2.0)
                    values['Gate_x_DropDuplicate'].append(
                        (e - d) - (b - a))
                    values['Gate_x_AdaptiveBudget'].append(
                        (f - d) - (c - a))
                for effect in EFFECTS:
                    record = z._stats(values[effect])
                    if record['n'] == 0:
                        continue
                    sign = None if record['mean'] is None else (
                        '+' if record['mean'] > 0
                        else '-' if record['mean'] < 0 else '0')
                    effects.append({
                        'scenario': scenario, 'window': window,
                        'effect': effect, 'metric': metric,
                        'sign': sign, 'values': values[effect], **record,
                    })
    return effects


def _select_keys(keys, tokens, prefixes=()):
    selected = []
    for key in sorted(keys):
        lowered = key.lower()
        if (any(token in lowered for token in tokens)
                or any(lowered.startswith(prefix) for prefix in prefixes)):
            selected.append(key)
    return tuple(selected)


def _gating_fields(phase2_keys):
    fields = ['scenario', 'seed', 'method', 'window']
    for key in GATING_CORE:
        if key in phase2_keys and key not in fields:
            fields.append(key)
    for key in _select_keys(phase2_keys,
                            ('gate', 'restor', 'duplicate', 'load')):
        if key not in fields:
            fields.append(key)
    return fields


def _budget_fields(phase2_keys):
    fields = ['scenario', 'seed', 'method', 'window']
    for key in BUDGET_CORE:
        if key in phase2_keys and key not in fields:
            fields.append(key)
    for key in _select_keys(
            phase2_keys,
            ('budget', 'optional', 'forecast', 'demand', 'adaptive',
             'median_bias', 'selected_k') + BUDGET_EXTRA_TOKENS,
            prefixes=BUDGET_PREFIXES):
        if key not in fields:
            fields.append(key)
    return fields


def _window_rows(metrics, fields):
    rows = []
    for scenario in z.SCENARIOS:
        for seed in z.SEEDS:
            for method in ALL_METHODS:
                for window, _, _ in z.WINDOWS[scenario]:
                    base = metrics.get(
                        (scenario, seed, method, window), {})
                    row = {'scenario': scenario, 'seed': seed,
                           'method': method, 'window': window}
                    for field in fields[4:]:
                        row[field] = base.get(field)
                    rows.append(row)
    return rows


def main(argv=None):
    del argv
    context = _context()
    diagnostics = _diagnostics_module()

    metrics = {}
    station_rows = []
    s3_rows = []
    validation = []
    learning = []
    baseline_hashes = {}
    phase2_keys = set()

    formal_pairs = [(METHODS[j], METHODS[i])
                    for i in range(len(METHODS))
                    for j in range(i + 1, len(METHODS))]
    learning_pairs = formal_pairs + [
        ('Gated_AdaptiveBudget', 'Baseline'),
        ('Gated_AdaptiveBudget', 'MultiScale'),
    ]

    frame_path = OUT / 'frame_diagnostics.csv'
    first_frames = []
    writer = None
    frame_count = 0

    with frame_path.open('w', newline='') as stream:
        for scenario in z.SCENARIOS:
            for seed in z.SEEDS:
                group = {}
                hashes = {}
                for method in ALL_METHODS:
                    rows, record, row_hashes = _read_chunk(
                        context, scenario, seed, method)
                    group[method] = rows
                    hashes[method] = row_hashes
                    validation.append(record)

                reference = hashes[ALL_METHODS[0]]
                for method in ALL_METHODS[1:]:
                    z.require(hashes[method] == reference,
                              'exogenous tape differs across methods: %s/%d/%s'
                              % (scenario, seed, method))
                baseline_hashes[(scenario, seed)] = hashes['Baseline']

                for method in ALL_METHODS:
                    rows = group[method]
                    result, stations, s3 = z.job_metrics(
                        rows, (scenario, seed, method))
                    frames, windows = diagnostics.analyze(
                        rows, scenario, seed, method)
                    z.require(isinstance(frames, list),
                              'diagnostic frames are not a list: %s/%d/%s'
                              % (scenario, seed, method))
                    z.require(len(frames) == len(rows),
                              'diagnostic frame count differs: %s/%d/%s'
                              % (scenario, seed, method))
                    for index, frame in enumerate(frames):
                        z.require(isinstance(frame, dict),
                                  'diagnostic frame is not a mapping')
                        frame['scenario'] = scenario
                        frame['seed'] = seed
                        frame['method'] = method
                        frame['frame'] = index
                        batch = frame.get('online_replay_batch')
                        if batch is None:
                            batch = _row_batch(rows[index])
                        frame['online_replay_batch'] = _batch_array(batch)

                    clean = _clean_window_values(windows, scenario)
                    for window, values in clean.items():
                        result[window].update(values)
                        phase2_keys.update(values)
                    for values in result.values():
                        for key in GATING_CORE:
                            values.setdefault(key, None)
                            phase2_keys.add(key)
                    for window, values in result.items():
                        metrics[(scenario, seed, method, window)] = values

                    station_windows = list(z.WINDOWS[scenario])
                    per_window = (len(stations) // len(station_windows)
                                  if stations else 0)
                    for index, (window, start, stop) in enumerate(
                            station_windows):
                        for station in stations[
                                index * per_window:(index + 1) * per_window]:
                            station.update(_station_extra(
                                rows, frames, start, stop,
                                station['station']))
                            station_rows.append({
                                'scenario': scenario, 'seed': seed,
                                'method': method, 'window': window,
                                **station,
                            })
                    s3_rows.extend(s3)

                    frame_count += len(frames)
                    if writer is None:
                        first_frames.extend(frames)
                    else:
                        _write_frame_rows(writer, frames)

                for lhs, rhs in learning_pairs:
                    learning.append(_divergence(
                        scenario, seed, lhs, rhs,
                        group[lhs], group[rhs]))

                if writer is None:
                    fields = _frame_fields(first_frames)
                    writer = csv.DictWriter(
                        stream, fieldnames=fields, extrasaction='ignore',
                        lineterminator='\n')
                    writer.writeheader()
                    _write_frame_rows(writer, first_frames)
                    first_frames = []
                del group

    z.require(len(validation) == len(ALL_METHODS) * len(z.SCENARIOS) * len(z.SEEDS),
              'experiment validation product differs')

    p0_metrics, p0_validation = z._load_p0(baseline_hashes)

    metric_names = z._metric_names(metrics)
    p0_metric_names = z._p0_metric_names(p0_metrics)
    all_metric_names = tuple(dict.fromkeys(metric_names + p0_metric_names))

    with patch.object(z, 'METHODS', ALL_METHODS):
        summary = z.build_summary(metrics, all_metric_names, p0_metrics)
        summary_csv = z._summary_rows(summary, all_metric_names)
        per_seed_csv = z._per_seed_rows(metrics, all_metric_names, p0_metrics)
        diagnostics_csv = z._diagnostics(metrics)
        paired = _build_paired(metrics, p0_metrics, all_metric_names)
        paired_csv = z._paired_rows(paired)
        effects = _build_effects(metrics, metric_names)
        effects_csv = z._effect_rows(effects)

    extra_keys = tuple(sorted(phase2_keys - set(z.DIAGNOSTIC_METRICS)))
    for row in diagnostics_csv:
        base = metrics.get(
            (row['scenario'], row['seed'], row['method'], row['window']), {})
        for key in extra_keys:
            row[key] = base.get(key)
    diagnostics_fields = list(dict.fromkeys(
        ['scenario', 'seed', 'method', 'window'] +
        list(z.DIAGNOSTIC_METRICS) + list(extra_keys)))

    station_fields = list(dict.fromkeys(
        ['scenario', 'seed', 'method', 'window', 'station'] +
        [key for row in station_rows for key in row
         if key not in ('scenario', 'seed', 'method', 'window', 'station')]))

    s3_fields = list(dict.fromkeys(key for row in s3_rows for key in row))
    if not s3_fields:
        s3_fields = ['scenario', 'seed', 'method']

    validation = z._augment_budget_aliases(validation + p0_validation)
    validation_fields = z._validation_fields(validation)

    OUT.mkdir(parents=True, exist_ok=True)
    z._write_csv(OUT / 'per_seed.csv',
                 ['scenario', 'seed', 'method', 'window'] +
                 list(all_metric_names), per_seed_csv)
    z._write_csv(OUT / 'stations.csv', station_fields, station_rows)
    z._write_csv(OUT / 'diagnostics.csv', diagnostics_fields,
                 diagnostics_csv)
    z._write_csv(OUT / 's3_single_sat.csv', s3_fields, s3_rows)
    z._write_csv(OUT / 'validation.csv', validation_fields, validation)
    z._write_csv(OUT / 'summary.csv', z._summary_fields(), summary_csv)
    z._write_csv(OUT / 'paired.csv', z._paired_fields(), paired_csv)
    z._write_csv(OUT / 'effects.csv', z._effect_fields(), effects_csv)
    z._write_csv(OUT / 'learning_divergence.csv',
                 list(PAIR_FIELDS), learning)

    analysis_keys = set(phase2_keys)
    for values in metrics.values():
        analysis_keys.update(values)

    gating_fields = _gating_fields(analysis_keys)
    z._write_csv(OUT / 'gating_analysis.csv', gating_fields,
                 _window_rows(metrics, gating_fields))
    budget_fields = _budget_fields(analysis_keys)
    z._write_csv(OUT / 'adaptive_budget_analysis.csv', budget_fields,
                 _window_rows(metrics, budget_fields))

    print('phase2_metrics: verified %d chunks and %d P0 chunks'
          % (len(validation) - len(p0_validation), len(p0_validation)))
    print('wrote frame/gating/adaptive/diagnostics/learning/validation/'
          's3/stations/per_seed/summary/paired/effects to %s' % OUT)
    print('summary=%d paired=%d effects=%d stations=%d frames=%d'
          % (len(summary_csv), len(paired_csv), len(effects_csv),
             len(station_rows), frame_count))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
