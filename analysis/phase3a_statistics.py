"""Aggregate Phase 3A observations with model seed as the statistical unit.

Run with ``python -B -m analysis.phase3a_statistics``. The ``rep_*`` columns
contain environment observations in summary and lhs-minus-rhs differences in
paired. ``n`` and the paired sign counts refer to complete model groups,
while ``n_replicates`` counts available environment observations or pairs.
Within-environment aggregates and model means require every constituent.
"""

import csv
import math
import re
from contextlib import ExitStack
from itertools import combinations
from statistics import fmean

from analysis import phase11_metrics as prior
from analysis.phase3a_inputs import METHODS, OUT, SCENARIOS, binding, windows


REPLICATES = range(10)
BINDINGS = tuple(binding(rep) for rep in REPLICATES)
MODELS = tuple(dict.fromkeys(identity['model_seed'] for identity in BINDINGS))
MODEL_GROUPS = tuple(tuple(identity['replicate_id'] for identity in BINDINGS
                           if identity['model_seed'] == seed) for seed in MODELS)
REQUIRED_KEYS = {'scenario', 'window', 'method', 'replicate_id', 'model_seed'}
IDENTITY_FIELDS = REQUIRED_KEYS | BINDINGS[0].keys() | {'protocol_scenario'}
PRIMARY = ('delay_s', 'backlog_mbit', 'bs_energy_j')
GATED = 'Gated_DropDuplicate'
PAIRS = tuple(combinations((GATED, *(m for m in METHODS if m != GATED)), 2))
REP_COLUMNS = tuple(f'rep_{rep}' for rep in REPLICATES)
MODEL_COLUMNS = tuple(f'model_{seed}' for seed in MODELS)
STAT_COLUMNS = ('n_replicates', 'n', 'mean', 'std', 'ci95_low', 'ci95_high')
VALUE_COLUMNS = ('direction', *REP_COLUMNS, *MODEL_COLUMNS, *STAT_COLUMNS)


def _read_replicates(path, spans):
    expected = {(scenario, window, method, rep)
                for scenario, window in spans for method in METHODS for rep in REPLICATES}
    if len(expected) != 5760:
        raise ValueError(f'Expected 5760 Phase 3A keys, got {len(expected)}')
    rows, text_fields = {}, set()
    with path.open(newline='', encoding='utf-8-sig') as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        missing = (REQUIRED_KEYS | set(PRIMARY)).difference(fields)
        if missing or len(set(fields)) != len(fields) or '' in fields:
            raise ValueError(f'{path}: invalid header, missing fields: {sorted(missing)}')
        identity_fields = (BINDINGS[0].keys() & set(fields)) - {'replicate_id'}
        candidates = [field for field in fields if field not in IDENTITY_FIELDS]
        for row in reader:
            where = f'{path}:{reader.line_num}'
            if None in row or None in row.values():
                raise ValueError(f'{where}: row width differs from the header')
            try:
                rep = int(row['replicate_id'])
                seeds = {field: int(row[field]) for field in identity_fields}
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
                    if field in PRIMARY:
                        raise ValueError(f'{where}: {field} is not numeric: {raw!r}') from exc
                    text_fields.add(field)
                    continue
                if math.isfinite(value):
                    numeric[field] = value
            rows[key] = numeric

    if missing_keys := expected.difference(rows):
        raise ValueError(f'{path}: got {len(rows)} of 5760 rows, '
                         f'first missing key: {min(missing_keys)}')
    # An entirely missing column has no textual evidence and is retained.
    metrics = (*PRIMARY, *(field for field in candidates
                          if field not in text_fields and field not in PRIMARY))
    return rows, metrics


def _complete_mean(values):
    values = tuple(values)
    return None if None in values else fmean(values)


def _model_means(values):
    return tuple(_complete_mean(values[rep] for rep in group) for group in MODEL_GROUPS)


def _aggregate_windows(spans):
    aggregates = {('dynamic', 'full512'): tuple((s, 'full512') for s in ('B0', 'B1', 'B2'))}
    bursts = {}
    for (scenario, window), (start, stop) in spans.items():
        if scenario == 'B2' and re.fullmatch(r'burst\d+', window):
            bursts.setdefault(stop - start, []).append(window)
    if set(bursts) != {4, 8, 16, 32} or any(len(names) != 2 for names in bursts.values()):
        raise ValueError('Expected two B2 burst windows per duration (4, 8, 16, 32)')
    for duration, names in sorted(bursts.items()):
        for suffix in ('_pre8', '', '_post8', '_post16'):
            aggregates['B2', f'duration{duration}{suffix}'] = tuple(
                ('B2', name + suffix) for name in names)
    if any(source not in spans for sources in aggregates.values() for source in sources):
        raise ValueError('Missing source window for a Phase 3A aggregate')
    return aggregates


def _direction_metric(metric):
    # Match Phase 3A's lowercase station prefix to the existing metric names.
    station = re.fullmatch(r'(bs[0-2])_(.+)', metric, re.IGNORECASE)
    if station:
        metric = station[2]
    if metric.startswith(('raw_rate_', 'ledger_rate_')):
        return 'raw_strict_same_rate'
    return metric


def _values(replicates, models, direction, stats):
    return (direction, *replicates, *models, sum(v is not None for v in replicates),
            *(stats[field] for field in STAT_COLUMNS[1:]))


def _write_group(wide, summary, paired, group, sources, rows, metrics):
    observations = {}
    for method in METHODS:
        by_replicate = (tuple(rows[(*source, method, rep)] for source in sources)
                        for rep in REPLICATES)
        observations[method] = tuple(
            tuple(_complete_mean(record.get(metric) for record in records) for metric in metrics)
            for records in by_replicate)
    series = {method: tuple(zip(*records)) for method, records in observations.items()}
    directions = tuple(_direction_metric(metric) for metric in metrics)
    labels = tuple(prior._direction_label(metric) for metric in directions)

    for method, replicate_series in series.items():
        model_series = tuple(_model_means(replicates) for replicates in replicate_series)
        for seed, values in zip(MODELS, zip(*model_series)):
            wide.writerow((*group, method, seed, *values))
        for metric, replicates, models, label in zip(metrics, replicate_series, model_series, labels):
            summary.writerow((*group, method, metric, *_values(replicates, models, label, prior._stats(models))))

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
            paired.writerow((*group, lhs, rhs, metric, *_values(diffs, models, label, stats), *counts, relative))


def main():
    spans = {(scenario, name): (start, stop)
             for scenario in SCENARIOS for name, start, stop in windows(scenario)}
    rows, metrics = _read_replicates(OUT / 'per_replicate.csv', spans)
    groups = {key: (key,) for key in spans}
    groups.update(_aggregate_windows(spans))
    with ExitStack() as stack:
        wide, summary, paired = (csv.writer(stack.enter_context(
            (OUT / filename).open('w', newline='', encoding='utf-8')), lineterminator='\n')
            for filename in ('per_model_seed.csv', 'summary.csv', 'paired.csv'))
        wide.writerow(('scenario', 'window', 'method', 'model_seed', *metrics))
        summary.writerow(('scenario', 'window', 'method', 'metric', *VALUE_COLUMNS))
        paired.writerow(('scenario', 'window', 'lhs', 'rhs', 'metric', *VALUE_COLUMNS,
                         'wins', 'ties', 'losses', 'relative_pct'))
        for group, sources in groups.items():
            _write_group(wide, summary, paired, group, sources, rows, metrics)


if __name__ == '__main__':
    main()
