"""Summarize Phase 3C per_replicate.csv with model seed as the statistical unit.

Run with ``python -m analysis.phase3c_statistics``. The temporal summary covers
the common subwindows, including the block and curve windows. The interaction
table contains AB, AC, BC and ABC from the full factorial table.
"""

import csv
import math
import re
from contextlib import ExitStack
from itertools import combinations
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

import numpy as np
from scipy.special import stdtr

from analysis import phase11_metrics as prior
from analysis import phase3a_statistics as phase3a
from analysis import phase3b_statistics as phase3b
from analysis.phase3c_inputs import FACTOR, METHODS, OUT, SCENARIOS, binding, windows


REPLICATES = phase3a.REPLICATES
BINDINGS = tuple(binding(rep) for rep in REPLICATES)
MODELS = tuple(dict.fromkeys(identity['model_seed'] for identity in BINDINGS))
MODEL_GROUPS = tuple(tuple(identity['replicate_id'] for identity in BINDINGS
                           if identity['model_seed'] == seed) for seed in MODELS)
METHOD_INDEX = {method: i for i, method in enumerate(METHODS)}
DYNAMIC_SCENARIOS = ('B0', 'B1', 'B2')
PRIMARY_GROUP = ('dynamic', 'warm')
PRIMARY_COMPARISONS = {
    (METHODS[lhs], METHODS[rhs]): f'P{i}'
    for i, (lhs, rhs) in enumerate(((9, 8), (10, 8), (9, 7), (9, 3), (14, 12)), 1)
}
EXPLORATORY_DIRECTIONS = tuple((METHODS[lhs], METHODS[rhs]) for lhs, rhs in (
    (8, 7), (6, 5), (12, 6), (2, 5), (9, 11), (13, 12), (11, 10), (11, 3),
))
REVERSED_PAIRS = {(rhs, lhs) for lhs, rhs in (*PRIMARY_COMPARISONS, *EXPLORATORY_DIRECTIONS)}
PAIRS = tuple((rhs, lhs) if (lhs, rhs) in REVERSED_PAIRS else (lhs, rhs)
              for lhs, rhs in combinations(METHODS, 2))
EFFECTS = ('A', 'B', 'C', 'AB', 'AC', 'BC', 'ABC')
TEMPORAL_WINDOWS = {'cold64', 'transition64', 'warm', 'second_half'}
VALUE_COLUMNS = ('direction', *phase3a.REP_COLUMNS, *(f'model_{seed}' for seed in MODELS),
                 *phase3a.STAT_COLUMNS)
SUMMARY_COLUMNS = ('scenario', 'window', 'method', 'metric', *VALUE_COLUMNS)
EFFECT_COLUMNS = ('scenario', 'window', 'effect', 'metric', *VALUE_COLUMNS)
PAIRED_COLUMNS = ('scenario', 'window', 'lhs', 'rhs', 'metric', *VALUE_COLUMNS,
                  'wins', 'ties', 'losses', 'relative_pct', 'p_raw', 'p_signflip')
PRIMARY_COLUMNS = (*PAIRED_COLUMNS[:2], 'comparison', *PAIRED_COLUMNS[2:-1], 'p_holm', 'p_signflip')
POSITION_FIELD = re.compile(
    r'(?:^|_)(?:index|indices|idx|indexes)(?:_|$)|'
    r'(?:^|_)(?:station|event|frame|step|sample|window)_(?:position|pos|start|stop|end|no|num|number)$'
)
SIGN_SPLITS = tuple((subset, tuple(i for i in range(5) if i not in subset))
                    for size in (1, 2) for subset in combinations(range(5), size))


def effects(values):
    """Return high-minus-low contrasts for cells ordered 000 through 111."""
    values = tuple(values)
    if len(values) != 8:
        raise ValueError('Expected eight factorial cells')
    if any(value is None or not math.isfinite(value) for value in values):
        return dict.fromkeys(EFFECTS)

    v000, v001, v010, v011, v100, v101, v110, v111 = values
    a = (v100 - v000, v101 - v001, v110 - v010, v111 - v011)
    b = (v010 - v000, v011 - v001, v110 - v100, v111 - v101)
    c = (v001 - v000, v011 - v010, v101 - v100, v111 - v110)
    ab_low, ab_high = a[2] - a[0], a[3] - a[1]
    return dict(A=fmean(a), B=fmean(b), C=fmean(c), AB=fmean((ab_low, ab_high)),
                AC=fmean((a[1] - a[0], a[3] - a[2])), BC=fmean((b[1] - b[0], b[3] - b[2])),
                ABC=ab_high - ab_low)


def holm(values):
    """Adjust the prespecified family and return p-values in input order."""
    values = tuple(values)
    ordered = sorted((p, i) for i, p in enumerate(values) if p is not None and math.isfinite(p))
    adjusted = [None] * len(values)
    maximum = 0.0
    for rank, (p, index) in enumerate(ordered):
        maximum = max(maximum, min(1.0, (len(values) - rank) * p))
        adjusted[index] = maximum
    return adjusted


def signflip(values):
    """Return the two-sided exact sign-flip p-value for five complete pairs."""
    values = tuple(values)
    if len(values) != 5:
        raise ValueError('Expected five model-seed differences')
    if any(value is None or not math.isfinite(value) for value in values):
        return None

    positive = sum(value > 0 for value in values)
    negative = sum(value < 0 for value in values)
    if not (positive and negative):
        return 2.0 ** (1 - max(1, positive + negative))

    # Complementary flips have the same absolute sum. For split sums a and b,
    # |b - a| >= |b + a| exactly when a and b have opposite signs or a zero.
    extreme = 1  # The empty subset and its complement always qualify.
    for subset, complement in SIGN_SPLITS:
        a = math.fsum(values[i] for i in subset)
        b = math.fsum(values[i] for i in complement)
        extreme += a <= 0 <= b or b <= 0 <= a
    return extreme / 16


def _read_replicates(path, spans):
    seen, text_fields, numeric_fields = set(), set(), set()
    with path.open(newline='', encoding='utf-8-sig') as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        missing = (phase3a.REQUIRED_KEYS | {'delay_s'}).difference(fields)
        if missing or len(set(fields)) != len(fields) or '' in fields:
            raise ValueError(f'{path}: invalid header, missing fields: {sorted(missing)}')
        seed_fields = (BINDINGS[0].keys() & set(fields)) - {'replicate_id'}
        candidates = [field for field in fields if phase3b._is_metric(field)
                      and not POSITION_FIELD.search(field.strip().lower())]
        shape = (len(METHODS), len(REPLICATES), len(candidates))
        rows = {group: np.full(shape, np.nan) for group in spans}
        for row in reader:
            where = f'{path}:{reader.line_num}'
            if None in row or None in row.values():
                raise ValueError(f'{where}: row width differs from the header')
            try:
                rep = int(row['replicate_id'])
                seeds = {field: int(row[field]) for field in seed_fields}
            except ValueError as exc:
                raise ValueError(f'{where}: invalid replicate or seed identity') from exc
            group, method = (row['scenario'], row['window']), row['method']
            key = (*group, method, rep)
            if group not in rows or method not in METHOD_INDEX or rep not in REPLICATES or key in seen:
                raise ValueError(f'{where}: unexpected or duplicate key {key}')
            if (any(value != BINDINGS[rep][field] for field, value in seeds.items())
                    or row.get('protocol_scenario', 'S1') != 'S1'):
                raise ValueError(f'{where}: identity differs from binding for {key}')
            seen.add(key)

            values = [math.nan] * len(candidates)
            for i, field in enumerate(candidates):
                raw = row[field].strip()
                if raw.lower() in ('', 'na', 'n/a', 'null', 'none'):
                    continue
                try:
                    value = float(raw)
                except ValueError:
                    text_fields.add(field)
                    continue
                numeric_fields.add(field)
                if math.isfinite(value):
                    values[i] = value
            rows[group][METHOD_INDEX[method], rep] = values

    expected = len(spans) * len(METHODS) * len(REPLICATES)
    if len(seen) != expected:
        raise ValueError(f'{path}: got {len(seen)} of {expected} replicate rows')
    indices = {field: i for i, field in enumerate(candidates)}
    metrics = (*(field for field in phase3a.PRIMARY if field in indices),
               *(field for field in candidates if field not in phase3a.PRIMARY
                 and (field in numeric_fields or field not in text_fields)))
    return rows, metrics, tuple(indices[metric] for metric in metrics)


def _model_means(replicates):
    return tuple(phase3a._complete_mean(replicates[rep] for rep in group) for group in MODEL_GROUPS)


def _observations(rows, sources, columns):
    terms = [rows[source][..., columns].transpose(0, 2, 1) for source in sources]
    if len(terms) == 1:
        return {method: tuple(tuple(value if math.isfinite(value) else None for value in replicates)
                              for replicates in values)
                for method, values in zip(METHODS, terms[0].tolist())}
    return {method: tuple(tuple(fmean(values) if all(map(math.isfinite, values)) else None
                                for values in replicates) for replicates in metrics)
            for method, metrics in zip(METHODS, np.stack(terms, axis=-1).tolist())}


def _paired_p_value(stats):
    if stats['n'] != 5:
        return None
    mean, std = stats['mean'], stats['std']
    if std == 0:
        return 1.0 if mean == 0 else 0.0
    return float(2 * stdtr(4, -abs(mean) / std * math.sqrt(5)))


def _write_pairs(writers, group, series, metrics, directions, labels):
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
            values = phase3a._values(diffs, models, label, stats)
            row = (*group, lhs, rhs, metric, *values, *counts, relative, _paired_p_value(stats), signflip(models))
            writers['paired'].writerow(row)
            if group == PRIMARY_GROUP and metric == 'delay_s' and (lhs, rhs) in PRIMARY_COMPARISONS:
                primary[lhs, rhs] = row

    if group == PRIMARY_GROUP:
        ordered = [primary[pair] for pair in PRIMARY_COMPARISONS]
        for row, label, adjusted in zip(ordered, PRIMARY_COMPARISONS.values(), holm(row[-2] for row in ordered)):
            writers['primary_comparisons'].writerow((*row[:2], label, *row[2:-1], adjusted, row[-1]))


def _write_group(writers, group, series, metrics, directions, labels):
    scenario, window = group
    temporal = window in TEMPORAL_WINDOWS or window.startswith(('block', 'curve'))
    for method, replicate_series in series.items():
        model_series = tuple(_model_means(replicates) for replicates in replicate_series)
        for seed, values in zip(MODELS, zip(*model_series)):
            writers['per_model_seed'].writerow((*group, method, seed, *values))
        for metric, replicates, models, label in zip(metrics, replicate_series, model_series, labels):
            row = (*group, method, metric, *phase3a._values(replicates, models, label, prior._stats(models)))
            writers['summary'].writerow(row)
            if temporal:
                writers['temporal_summary'].writerow(row)
            if scenario == 'dynamic':
                writers['dynamic_summary'].writerow(row)

    cells_by_metric = zip(*(series[method] for method in FACTOR))
    for metric, label, cells in zip(metrics, labels, cells_by_metric):
        environment_effects = (effects(values).values() for values in zip(*cells))
        for effect, replicates in zip(EFFECTS, zip(*environment_effects)):
            models = _model_means(replicates)
            values = phase3a._values(replicates, models, label, prior._stats(models))
            row = (*group, effect, metric, *values)
            writers['factorial_effects'].writerow(row)
            if len(effect) > 1:
                writers['interaction_effects'].writerow(row)

    _write_pairs(writers, group, series, metrics, directions, labels)


def main():
    spans = {(scenario, name): (start, stop)
             for scenario in SCENARIOS for name, start, stop in windows(scenario)}
    if len(spans) != 184 or any(spans.get((s, 'warm')) != (128, 512) for s in DYNAMIC_SCENARIOS):
        raise ValueError('Invalid Phase 3C window inventory')
    groups = {key: (key,) for key in spans}
    groups.update(phase3a._aggregate_windows(spans))
    for scenario, window in spans:
        if scenario == DYNAMIC_SCENARIOS[0]:
            sources = tuple((s, window) for s in DYNAMIC_SCENARIOS)
            if all(source in spans for source in sources):
                groups['dynamic', window] = sources

    rows, metrics, columns = _read_replicates(OUT / 'per_replicate.csv', spans)
    directions = tuple(phase3a._direction_metric(metric) for metric in metrics)
    labels = tuple(prior._direction_label(direction) for direction in directions)
    headers = {
        'per_model_seed': ('scenario', 'window', 'method', 'model_seed', *metrics),
        'summary': SUMMARY_COLUMNS,
        'paired': PAIRED_COLUMNS,
        'primary_comparisons': PRIMARY_COLUMNS,
        'factorial_effects': EFFECT_COLUMNS,
        'interaction_effects': EFFECT_COLUMNS,
        'temporal_summary': SUMMARY_COLUMNS,
        'dynamic_summary': SUMMARY_COLUMNS,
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
                series = _observations(rows, sources, columns)
                _write_group(writers, group, series, metrics, directions, labels)
        for path in staged.values():
            path.replace(OUT / path.name)


if __name__ == '__main__':
    main()
