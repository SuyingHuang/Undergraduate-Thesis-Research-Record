"""Summarize historical S1 Phase 3B observations from per_replicate.csv.

Run with ``python -B -m analysis.phase3b_statistics``. The ``rep_*`` columns
hold environment-level observations or contrasts. Each ``model_*`` column
averages the two environments bound to that seed, when both are available.
The paired percentage divides the mean difference by the absolute RHS mean
over the same complete model groups. The dynamic group averages B0, B1 and
B2 full512 within each environment. Primary tests require all five models.
"""

import csv
import math
import re
from contextlib import ExitStack
from itertools import combinations
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

from scipy import stats as scipy_stats

from analysis import phase11_metrics as prior
from analysis import phase3a_statistics as phase3a
from analysis.phase3b_inputs import METHODS, OUT, SCENARIOS, binding, windows


BINDINGS = tuple(binding(rep) for rep in phase3a.REPLICATES)
MODELS = tuple(dict.fromkeys(identity['model_seed'] for identity in BINDINGS))
MODEL_GROUPS = tuple(tuple(identity['replicate_id'] for identity in BINDINGS
                           if identity['model_seed'] == seed) for seed in MODELS)
REQUIRED_KEYS = phase3a.REQUIRED_KEYS
IDENTITY_FIELDS = REQUIRED_KEYS | BINDINGS[0].keys() | {
    'protocol_scenario', 'protocol', 'backend', 'rep', 'replicate', 'run', 'trial',
    'station', 'frame', 'frames', 'sample_frames', 'sampled_frames', 'event',
    'start', 'stop', 'end', 'index', 'idx', 'cycle', 'segment',
}
IDENTITY_TOKEN = re.compile(r'(?:^|_)(?:seeds?|ids?|uuids?|hash(?:es)?|sha\d*|checksum|digest)(?:_|$)')
INDEX_SUFFIX = re.compile(
    r'_(?:scenario|station|frame|event|start|stop)$|'
    r'(?:^|_)(?:window|station|frame|event|sample|cycle|migration|burst|candidate|action)_'
    r'(?:index|idx|indices|indexes|number|num|no|ordinal|offset|seq|sequence|label|name|end)$'
)

DYNAMIC = ('dynamic', 'full512')
FACTOR_METHODS = ('MultiScale', 'Global_QSum', 'Station_K0', 'Station_QSum')
EFFECTS = ('total', 'station', 'interaction')
PRIMARY_COMPARISONS = {
    ('Station_QSum', 'Global_QSum'): 'P1',
    ('Global_QSum', 'MultiScale'): 'P2',
    ('Station_QSum', 'Gated_DropDuplicate'): 'P3',
}
PAIRS = tuple((rhs, lhs) if rhs == 'Station_QSum' or
              (lhs == 'MultiScale' and rhs in ('Global_QSum', 'Station_K0')) else (lhs, rhs)
              for lhs, rhs in combinations(METHODS, 2))
VALUE_COLUMNS = ('direction', *phase3a.REP_COLUMNS, *(f'model_{seed}' for seed in MODELS),
                 *phase3a.STAT_COLUMNS)
SUMMARY_COLUMNS = ('scenario', 'window', 'method', 'metric', *VALUE_COLUMNS)
PAIRED_COLUMNS = ('scenario', 'window', 'lhs', 'rhs', 'metric', *VALUE_COLUMNS,
                  'wins', 'ties', 'losses', 'relative_pct')


def _is_metric(field):
    name = field.strip().lower()
    return (name not in IDENTITY_FIELDS and not IDENTITY_TOKEN.search(name)
            and not INDEX_SUFFIX.search(name))


def _read_replicates(path, spans):
    expected = {(scenario, window, method, rep)
                for scenario, window in spans for method in METHODS for rep in phase3a.REPLICATES}
    if len(expected) != 6720:
        raise ValueError(f'Expected 6720 Phase 3B keys, got {len(expected)}')
    rows, text_fields = {}, set()
    with path.open(newline='', encoding='utf-8-sig') as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        missing = (REQUIRED_KEYS | set(phase3a.PRIMARY)).difference(fields)
        if missing or len(set(fields)) != len(fields) or '' in fields:
            raise ValueError(f'{path}: invalid header, missing fields: {sorted(missing)}')
        seed_fields = (BINDINGS[0].keys() & set(fields)) - {'replicate_id'}
        candidates = [field for field in fields if _is_metric(field)]
        for row in reader:
            where = f'{path}:{reader.line_num}'
            if None in row or None in row.values():
                raise ValueError(f'{where}: row width differs from the header')
            try:
                rep = int(row['replicate_id'])
                seeds = {field: int(row[field]) for field in seed_fields}
            except ValueError as exc:
                raise ValueError(f'{where}: invalid replicate or seed identity') from exc
            key = (row['scenario'], row['window'], row['method'], rep)
            if key not in expected or key in rows:
                raise ValueError(f'{where}: unexpected or duplicate key {key}')
            if (any(value != BINDINGS[rep][field] for field, value in seeds.items())
                    or row.get('protocol_scenario', 'S1') != 'S1'):
                raise ValueError(f'{where}: identity differs from binding for {key}')

            numeric = {}
            for field in candidates:
                raw = row[field].strip()
                if raw.lower() in ('', 'na', 'n/a', 'null', 'none'):
                    continue
                try:
                    value = float(raw)
                except ValueError as exc:
                    if field in phase3a.PRIMARY:
                        raise ValueError(f'{where}: {field} is not numeric: {raw!r}') from exc
                    text_fields.add(field)
                    continue
                if math.isfinite(value):
                    numeric[field] = value
            rows[key] = numeric

    if missing_keys := expected.difference(rows):
        raise ValueError(f'{path}: got {len(rows)} of 6720 rows, '
                         f'first missing key: {min(missing_keys)}')
    metrics = (*phase3a.PRIMARY, *(field for field in candidates
                                  if field not in text_fields and field not in phase3a.PRIMARY))
    return rows, metrics


def _model_means(replicates):
    return tuple(phase3a._complete_mean(replicates[rep] for rep in group) for group in MODEL_GROUPS)


def _observations(rows, sources, method, metrics):
    by_replicate = (tuple(rows[(*source, method, rep)] for source in sources)
                    for rep in phase3a.REPLICATES)
    values = (tuple(phase3a._complete_mean(record.get(metric) for record in records)
                    for metric in metrics) for records in by_replicate)
    return tuple(zip(*values))


def _factorial(a, b, c, d):
    if None in (a, b, c, d):
        return (None,) * len(EFFECTS)
    station_k0 = c - a
    station_qsum = d - b
    return (((b - a) + (d - c)) / 2,
            (station_k0 + station_qsum) / 2,
            station_qsum - station_k0)


def _paired_p_value(models):
    if None in models:
        return None
    if all(value == models[0] for value in models):
        return 1.0 if models[0] == 0.0 else 0.0
    return float(scipy_stats.ttest_1samp(models, 0.0, alternative='two-sided').pvalue)


def _write_primary(writer, results):
    ordered = sorted((p, pair) for pair, (_, p) in results.items() if p is not None)
    adjusted = {}
    maximum = 0.0
    # Keep all three prespecified comparisons in the Holm family.
    for rank, (p, pair) in enumerate(ordered):
        maximum = max(maximum, min(1.0, (len(PRIMARY_COMPARISONS) - rank) * p))
        adjusted[pair] = maximum
    for pair, label in PRIMARY_COMPARISONS.items():
        row, p = results[pair]
        writer.writerow((*row[:2], label, *row[2:], p, adjusted.get(pair)))


def _write_group(writers, group, sources, rows, metrics):
    series = {method: _observations(rows, sources, method, metrics) for method in METHODS}
    directions = tuple(phase3a._direction_metric(metric) for metric in metrics)
    labels = tuple(prior._direction_label(metric) for metric in directions)

    for method, replicate_series in series.items():
        model_series = tuple(_model_means(replicates) for replicates in replicate_series)
        for seed, values in zip(MODELS, zip(*model_series)):
            writers['per_model_seed'].writerow((*group, method, seed, *values))
        for metric, replicates, models, label in zip(metrics, replicate_series, model_series, labels):
            row = (*group, method, metric, *phase3a._values(replicates, models, label, prior._stats(models)))
            writers['summary'].writerow(row)
            if group == DYNAMIC:
                writers['dynamic_summary'].writerow(row)

    primary = {}
    for lhs, rhs in PAIRS:
        for metric, left, right, direction, label in zip(metrics, series[lhs], series[rhs], directions, labels):
            diffs = tuple(a - b if a is not None and b is not None else None for a, b in zip(left, right))
            models = _model_means(diffs)
            stats = prior._stats(models)
            counts = prior._win_tie_loss(models, direction)
            reference = [fmean(right[rep] for rep in model_group)
                         for model_group, diff in zip(MODEL_GROUPS, models) if diff is not None]
            rhs_mean = fmean(reference) if reference else None
            relative = 100 * (stats['mean'] / abs(rhs_mean)) if rhs_mean else None
            row = (*group, lhs, rhs, metric, *phase3a._values(diffs, models, label, stats), *counts, relative)
            writers['paired'].writerow(row)
            if group == DYNAMIC and metric == 'delay_s' and (lhs, rhs) in PRIMARY_COMPARISONS:
                primary[lhs, rhs] = row, _paired_p_value(models)

    cells_by_metric = zip(*(series[method] for method in FACTOR_METHODS))
    for metric, label, cells in zip(metrics, labels, cells_by_metric):
        environment_effects = (_factorial(*values) for values in zip(*cells))
        for effect, replicates in zip(EFFECTS, zip(*environment_effects)):
            models = _model_means(replicates)
            values = phase3a._values(replicates, models, label, prior._stats(models))
            writers['factorial_effects'].writerow((*group, effect, metric, *values))

    if group == DYNAMIC:
        _write_primary(writers['primary_comparisons'], primary)


def main():
    spans = {(scenario, name): (start, stop)
             for scenario in SCENARIOS for name, start, stop in windows(scenario)}
    rows, metrics = _read_replicates(OUT / 'per_replicate.csv', spans)
    groups = {key: (key,) for key in spans}
    groups.update(phase3a._aggregate_windows(spans))
    headers = {
        'per_model_seed': ('scenario', 'window', 'method', 'model_seed', *metrics),
        'summary': SUMMARY_COLUMNS,
        'paired': PAIRED_COLUMNS,
        'factorial_effects': ('scenario', 'window', 'effect', 'metric', *VALUE_COLUMNS),
        'dynamic_summary': SUMMARY_COLUMNS,
        'primary_comparisons': (*PAIRED_COLUMNS[:2], 'comparison', *PAIRED_COLUMNS[2:], 'p_raw', 'p_holm'),
    }
    with TemporaryDirectory(prefix='.statistics-', dir=OUT) as directory:
        staged = {name: Path(directory) / f'{name}.csv' for name in headers}
        with ExitStack() as stack:
            writers = {}
            for name, header in headers.items():
                stream = stack.enter_context(staged[name].open('w', newline='', encoding='utf-8'))
                writers[name] = csv.writer(stream, lineterminator='\n')
                writers[name].writerow(header)
            for group, sources in groups.items():
                _write_group(writers, group, sources, rows, metrics)
        for path in staged.values():
            path.replace(OUT / path.name)


if __name__ == '__main__':
    main()
