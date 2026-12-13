"""Summarize Phase 3D per_replicate.csv with ``python -m analysis.phase3d_statistics``.

Pure teacher estimates use ten environment replicates. Their five model-group
means and sensitivity statistics use the same grouping as neural estimates.
Within-environment aggregates and model-group means require every constituent.
The five primary t-test p-values form the Holm family. Other contrasts are exploratory.
"""

import csv
import math
from contextlib import ExitStack
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.special import stdtr, stdtrit

from analysis import phase11_metrics as prior
from analysis import phase3a_statistics as phase3a
from analysis import phase3b_statistics as phase3b
from analysis import phase3c_statistics as phase3c
from analysis.phase3c_statistics import holm
from analysis.phase3d_inputs import C, FACTOR, METHODS, N, OUT, SCENARIOS, binding, windows


REPLICATES = phase3a.REPLICATES
BINDINGS = tuple(binding(rep) for rep in REPLICATES)
MODELS = tuple(identity['model_seed'] for identity in BINDINGS[:5])
METHOD_INDEX = {method: index for index, method in enumerate(METHODS)}
PRIMARY = (
    ('A0', 'warm', C[3], C[0], 'exposure_gap'),
    ('dynamic', 'warm', C[3], C[0], 'delay_s'),
    ('dynamic', 'warm', N[9], N[7], 'delay_s'),
    ('dynamic', 'warm', N[9], N[8], 'delay_s'),
    ('dynamic', 'warm', N[9], N[6], 'delay_s'),
)
PRIMARY_GROUPS = {case[:2] for case in PRIMARY}
EXPLORATORY_DIRECTIONS = (
    (N[9], N[5]), (N[7], N[3]), (N[8], N[4]), (N[6], N[2]), (N[5], N[3]),
    (N[5], N[4]), (N[9], N[1]), (N[5], N[1]), (N[9], C[0]), (N[9], C[3]),
    (N[5], C[3]), (C[3], C[1]), (C[3], C[2]), (C[4], C[3]),
)
REVERSED_PAIRS = {(rhs, lhs) for _, _, lhs, rhs, _ in PRIMARY} | {
    (rhs, lhs) for lhs, rhs in EXPLORATORY_DIRECTIONS
}
PAIRS = tuple((rhs, lhs) if (lhs, rhs) in REVERSED_PAIRS else (lhs, rhs)
              for lhs, rhs in combinations(METHODS, 2))
TEACHER_PAIRS = tuple(pair for pair in PAIRS if all(method in C for method in pair))
MODEL_PAIRS = tuple(pair for pair in PAIRS if pair not in TEACHER_PAIRS)

VALUE_COLUMNS = ('direction', *phase3a.REP_COLUMNS, *(f'model_{seed}' for seed in MODELS),
                 *phase3a.STAT_COLUMNS)
SENSITIVITY_COLUMNS = tuple(f'sensitivity_{field}' for field in phase3a.STAT_COLUMNS[1:])
SENSITIVITY_TESTS = (*SENSITIVITY_COLUMNS, 'sensitivity_p_raw', 'sensitivity_p_signflip')
SUMMARY_COLUMNS = ('scenario', 'window', 'method', 'metric', *VALUE_COLUMNS, *SENSITIVITY_COLUMNS)
EFFECT_COLUMNS = ('scenario', 'window', 'effect', 'metric', *VALUE_COLUMNS)
PAIR_COLUMNS = ('scenario', 'window', 'lhs', 'rhs', 'metric', *VALUE_COLUMNS,
                'wins', 'ties', 'losses', 'relative_pct', 'p_raw', 'p_signflip')
PAIRED_COLUMNS = (*PAIR_COLUMNS, *SENSITIVITY_TESTS)
PRIMARY_COLUMNS = (*PAIR_COLUMNS[:2], 'comparison', *PAIR_COLUMNS[2:-1],
                   'p_holm', PAIR_COLUMNS[-1], *SENSITIVITY_TESTS, 'reject_holm')
TEACHER_DIRECTIONS = {
    'exposure_gap': 'lower_better',
    **dict.fromkeys(('visit_jain', 'accept_jain', 'acceptance_rate',
                     'coverage0', 'coverage1', 'coverage2'), 'higher_better'),
}
T_CRITICAL = {size: float(stdtrit(size - 1, 0.975)) for size in (5, 10)}
ALPHA = 0.05


def _teacher_contrasts(cells):
    c0, c1, c2, c3 = cells
    interleave, interleave_rotate = c2 - c0, c3 - c1
    return dict(interleave=(interleave + interleave_rotate) / 2,
                rotate=((c1 - c0) + (c3 - c2)) / 2,
                interaction=interleave_rotate - interleave)


def _neural_contrasts(cells):
    g0, u0, p0, s0, g4, u4, p4, s4 = cells
    allocation = {
        'uniform_global': (u0 - g0, u4 - g4),
        'pressure_global': (p0 - g0, p4 - g4),
        'station_global': (s0 - g0, s4 - g4),
        'station_uniform': (s0 - u0, s4 - u4),
        'station_pressure': (s0 - p0, s4 - p4),
    }
    return {
        'k4': ((g4 - g0) + (u4 - u0) + (p4 - p0) + (s4 - s0)) / 4,
        **{name: (high + low) / 2 for name, (low, high) in allocation.items()},
        **{f'k4_{name}': high - low for name, (low, high) in allocation.items()},
    }


def _scalar_effects(contrasts, values):
    cells = (value if value is not None and math.isfinite(value) else math.nan for value in values)
    return {name: value if math.isfinite(value) else None for name, value in contrasts(cells).items()}


def teacher_effects(values):
    """Return equal-weight main effects and their interaction from C0 through C3."""
    return _scalar_effects(_teacher_contrasts, values)


def neural_effects(values):
    """Return K4, allocation and interaction contrasts from N2 through N9."""
    return _scalar_effects(_neural_contrasts, values)


def signflip(values):
    """Return the exact two-sided sign-flip p-value for five or ten complete differences."""
    values = tuple(values)
    if len(values) not in (5, 10):
        raise ValueError('Expected five or ten paired differences')
    if any(value is None or not math.isfinite(value) for value in values):
        return None

    # Scale the represented floats to exact integers, including cancellation ties.
    ratios = [float(value).as_integer_ratio() for value in values]
    scale = max(denominator for _, denominator in ratios)
    integers = [numerator * (scale // denominator) for numerator, denominator in ratios]
    total = sum(integers)
    subset_sums = [0]
    for value in integers[1:]:
        subset_sums += [subtotal + value for subtotal in subset_sums]
    # A subset and its complement give the same absolute flipped sum.
    return sum(abs(total - 2 * subtotal) >= abs(total) for subtotal in subset_sums) / len(subset_sums)


def _signflip_rows(samples):
    flat = samples.reshape(-1, samples.shape[-1])
    p = np.full(len(flat), np.nan)
    complete = np.isfinite(flat).all(axis=1)
    mixed = (flat > 0).any(axis=1) & (flat < 0).any(axis=1)
    same_sign = complete & ~mixed
    p[same_sign] = np.exp2(1 - np.maximum(1, np.count_nonzero(flat[same_sign], axis=1)))
    indices = np.flatnonzero(complete & mixed)
    for start in range(0, len(indices), 512):
        block = indices[start:start + 512]
        values = flat[block].astype(np.longdouble)
        subsets = np.zeros((len(block), 1), dtype=values.dtype)
        for value in values[:, 1:].T:
            subsets = np.concatenate((subsets, subsets + value[:, None]), axis=1)
        complements = subsets[:, ::-1] + values[:, :1]
        # |sum(A) - sum(B)| >= |sum(A) + sum(B)| iff the signs differ or a sum is zero.
        extreme = ((subsets <= 0) & (complements >= 0)) | ((complements <= 0) & (subsets >= 0))
        p[block] = extreme.mean(axis=1)

        # Sums on this spacing grid are exact. Resolve possible near-zero
        # cancellation for rows off the grid using the integer calculation.
        spacing = np.spacing(np.abs(values).sum(axis=1))
        off_grid = np.flatnonzero(np.any(np.fmod(values, spacing[:, None]) != 0, axis=1))
        tolerance = spacing[off_grid, None] * values.shape[1]
        ambiguous = ((np.abs(subsets[off_grid, 1:]) <= tolerance).any(axis=1)
                     | (np.abs(complements[off_grid]) <= tolerance).any(axis=1))
        for index in block[off_grid[ambiguous]]:
            p[index] = signflip(flat[index])
    return p.reshape(samples.shape[:-1])


def _read_replicates(path, spans):
    seen, text_fields, numeric_fields = set(), set(), set()
    with path.open(newline='', encoding='utf-8-sig') as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        endpoints = {case[-1] for case in PRIMARY}
        missing = (phase3a.REQUIRED_KEYS | endpoints).difference(fields)
        if missing or len(set(fields)) != len(fields) or '' in fields:
            raise ValueError(f'{path}: invalid header, missing fields: {sorted(missing)}')
        seed_fields = (BINDINGS[0].keys() & set(fields)) - {'replicate_id'}
        candidates = [field for field in fields if phase3b._is_metric(field)
                      and not phase3c.POSITION_FIELD.search(field.strip().lower())]
        shape = (len(METHODS), len(candidates), len(REPLICATES))
        rows = {key: np.full(shape, np.nan) for key in spans}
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
                except ValueError as exc:
                    if field in endpoints:
                        raise ValueError(f'{where}: {field} is not numeric: {raw!r}') from exc
                    text_fields.add(field)
                    continue
                numeric_fields.add(field)
                if math.isfinite(value):
                    values[i] = value
            rows[group][METHOD_INDEX[method], :, rep] = values

    expected = len(spans) * len(METHODS) * len(REPLICATES)
    if len(seen) != expected:
        raise ValueError(f'{path}: got {len(seen)} of {expected} replicate rows')
    indices = {field: i for i, field in enumerate(candidates)}
    metrics = (*(field for field in phase3a.PRIMARY if field in indices),
               *(field for field in candidates if field not in phase3a.PRIMARY
                 and (field in numeric_fields or field not in text_fields)))
    columns = [indices[metric] for metric in metrics]
    return {key: values[:, columns, :] for key, values in rows.items()}, metrics


def _model_means(replicates):
    return (replicates[..., :5] + replicates[..., 5:]) / 2


def _divide(numerator, denominator, valid):
    return np.divide(numerator, denominator, out=np.full(np.shape(valid), np.nan), where=valid)


def _observed_mean(values, valid, count):
    return _divide(np.where(valid, values, 0).sum(axis=-1), count, count > 0)


def _stats(samples):
    size = samples.shape[-1]
    valid = np.isfinite(samples)
    count = valid.sum(axis=-1)
    mean = _observed_mean(samples, valid, count)
    deviations = np.where(valid, samples - mean[..., None], 0)
    std = np.sqrt(_divide(np.square(deviations).sum(axis=-1), count - 1, count >= 2))
    first = np.take_along_axis(samples, valid.argmax(axis=-1, keepdims=True), axis=-1)
    constant = (count >= 2) & np.all(~valid | (samples == first), axis=-1)
    std[constant] = 0
    mean[constant] = first[..., 0][constant]
    width = np.where(count == size, std * (T_CRITICAL[size] / math.sqrt(size)), np.nan)
    return count, mean, std, mean - width, mean + width


def _p_values(samples, stats):
    count, mean, std, *_ = stats
    size = samples.shape[-1]
    complete = count == size
    t = _divide(-math.sqrt(size) * np.abs(mean), std, complete & (std > 0))
    p = 2 * stdtr(size - 1, t)
    p = np.where(complete & (std == 0), mean == 0, p)
    return p, _signflip_rows(samples)


def _csv_values(*columns):
    converted = []
    for column in columns:
        cells = column.ravel().astype(object)
        cells[~np.isfinite(column.ravel())] = None
        converted.append(cells.tolist())
    return zip(*converted, strict=True)


def _value_arrays(replicates, models, stats):
    return (*np.moveaxis(replicates, -1, 0), *np.moveaxis(models, -1, 0),
            np.isfinite(replicates).sum(axis=-1), *stats)


def _write_group(writers, group, sources, metrics, labels):
    observations = sources.mean(axis=0)
    models = _model_means(observations)
    scenario, window = group
    temporal = window in phase3c.TEMPORAL_WINDOWS or window.startswith(('block', 'curve'))
    for i, method in enumerate(METHODS):
        replicates = observations[i]
        seed_means = models[i]
        model_stats = _stats(seed_means)
        teacher = method in C
        stats = _stats(replicates) if teacher else model_stats
        sensitivity = model_stats if teacher else np.full((len(SENSITIVITY_COLUMNS), len(metrics)), np.nan)
        writers['per_model_seed'].writerows((*group, method, seed, *values)
                                           for seed, values in zip(MODELS, _csv_values(*seed_means)))
        for metric, label, values in zip(metrics, labels, _csv_values(
                *_value_arrays(replicates, seed_means, stats), *sensitivity)):
            row = (*group, method, metric, label, *values)
            writers['summary'].writerow(row)
            if scenario == 'dynamic':
                writers['dynamic_summary'].writerow(row)
            if temporal:
                writers['temporal_summary'].writerow(row)

    for name, methods, contrasts in (
        ('teacher', C[:4], _teacher_contrasts), ('neural', FACTOR, _neural_contrasts),
    ):
        cells = np.moveaxis(sources[:, [METHOD_INDEX[method] for method in methods]], 1, 0)
        writer = writers[f'{name}_factorial_effects']
        for effect, source_values in contrasts(cells).items():
            replicates = source_values.mean(axis=0)
            seed_means = _model_means(replicates)
            if name == 'teacher':
                stats, sensitivity = _stats(replicates), _stats(seed_means)
            else:
                stats, sensitivity = _stats(seed_means), ()
            values = _csv_values(*_value_arrays(replicates, seed_means, stats), *sensitivity)
            writer.writerows((*group, effect, metric, label, *row_values)
                             for metric, label, row_values in zip(metrics, labels, values))


def _write_pairs(writer, group, sources, metrics, labels, primary):
    signs = np.array([-1 if label == 'lower_better' else 1 for label in labels])[None, :, None]
    capture_primary = group in PRIMARY_GROUPS
    for pairs, teacher in ((TEACHER_PAIRS, True), (MODEL_PAIRS, False)):
        lhs, rhs = ([METHOD_INDEX[method] for method in side] for side in zip(*pairs))
        references = sources[:, rhs]
        # Subtract within each original window before weighting its scenario or burst.
        replicates = (sources[:, lhs] - references).mean(axis=0)
        models = _model_means(replicates)
        reference = references.mean(axis=0)
        samples = replicates if teacher else models
        if not teacher:
            reference = _model_means(reference)
        stats = _stats(samples)
        valid = np.isfinite(samples)
        rhs_mean = _observed_mean(reference, valid, stats[0])
        relative = _divide(100 * stats[1], np.abs(rhs_mean), np.isfinite(rhs_mean) & (rhs_mean != 0))
        better = samples * signs
        wins = (better > 1e-12).sum(axis=-1)
        ties = (np.abs(better) <= 1e-12).sum(axis=-1)
        losses = (better < -1e-12).sum(axis=-1)
        p_raw, p_signflip = _p_values(samples, stats)
        if teacher:
            model_stats = _stats(models)
            sensitivity = (*model_stats, *_p_values(models, model_stats))
        else:
            sensitivity = np.full((len(SENSITIVITY_TESTS), *stats[0].shape), np.nan)
        values = _csv_values(*_value_arrays(replicates, models, stats), wins, ties, losses,
                             relative, p_raw, p_signflip, *sensitivity)

        def records():
            for pair in pairs:
                for metric, label in zip(metrics, labels):
                    key = (*group, *pair, metric)
                    row = (*key, label, *next(values))
                    if capture_primary and key in PRIMARY:
                        primary[key] = row
                    yield row

        writer.writerows(records())


def main():
    spans = {(scenario, name): (start, stop)
             for scenario in SCENARIOS for name, start, stop in windows(scenario)}
    dynamic = phase3c.DYNAMIC_SCENARIOS
    if len(spans) != 184 or any(spans.get((s, 'warm')) != (128, 512) for s in dynamic):
        raise ValueError('Invalid Phase 3D window inventory')
    groups = {key: (key,) for key in spans}
    groups.update(phase3a._aggregate_windows(spans))
    groups.update({('dynamic', name): tuple((s, name) for s in dynamic)
                   for scenario, name in spans if scenario == dynamic[0]
                   and all((s, name) in spans for s in dynamic)})
    if len(groups) != 216 or sum(s == 'dynamic' for s, _ in groups) != 16:
        raise ValueError('Invalid Phase 3D aggregate windows')

    rows, metrics = _read_replicates(OUT / 'per_replicate.csv', spans)
    labels = tuple(TEACHER_DIRECTIONS.get(metric, prior._direction_label(phase3a._direction_metric(metric)))
                   for metric in metrics)
    headers = {
        'per_model_seed': ('scenario', 'window', 'method', 'model_seed', *metrics),
        'summary': SUMMARY_COLUMNS,
        'paired': PAIRED_COLUMNS,
        'primary_comparisons': PRIMARY_COLUMNS,
        'teacher_factorial_effects': (*EFFECT_COLUMNS, *SENSITIVITY_COLUMNS),
        'neural_factorial_effects': EFFECT_COLUMNS,
        'temporal_summary': SUMMARY_COLUMNS,
        'dynamic_summary': SUMMARY_COLUMNS,
    }
    primary = {}
    with TemporaryDirectory(prefix='.statistics-', dir=OUT) as directory:
        staged = {name: Path(directory) / f'{name}.csv' for name in headers}
        with ExitStack() as stack:
            writers = {}
            for name, header in headers.items():
                stream = stack.enter_context(staged[name].open('w', newline='', encoding='utf-8'))
                writers[name] = csv.writer(stream, lineterminator='\n')
                writers[name].writerow(header)
            for group, sources in groups.items():
                values = np.stack([rows[source] for source in sources])
                _write_group(writers, group, values, metrics, labels)
                _write_pairs(writers['paired'], group, values, metrics, labels, primary)

            ordered = [primary[comparison] for comparison in PRIMARY]
            adjusted = holm(row[PAIRED_COLUMNS.index('p_raw')] for row in ordered)
            signflip_column = PAIRED_COLUMNS.index('p_signflip')
            for i, (row, p) in enumerate(zip(ordered, adjusted), 1):
                rejected = int(p <= ALPHA) if p is not None else None
                writers['primary_comparisons'].writerow(
                    (*row[:2], f'P{i}', *row[2:signflip_column], p, *row[signflip_column:], rejected))
        for path in staged.values():
            path.replace(OUT / path.name)


if __name__ == '__main__':
    main()
