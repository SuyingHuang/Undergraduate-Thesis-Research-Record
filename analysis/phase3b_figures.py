"""Render the formal Phase 3B CSVs with python -B -m analysis.phase3b_figures."""
from __future__ import annotations

import csv
import json
import os
import re
from collections import defaultdict
from itertools import product
from tempfile import TemporaryDirectory
from textwrap import fill

import numpy as np

from analysis.phase3a_figures import (
    INTERVAL, METRICS, STATIONS, _caption, _figure, _index, _interval, _legend, _number, _save,
)
from analysis.phase3b_inputs import METHODS, OUT, SCENARIOS, binding, means, sample_frames, windows


STAT = ('mean', 'ci95_low', 'ci95_high', 'n')
REPS = tuple(range(10))
BINDINGS = tuple(binding(r) for r in REPS)
SEEDS = tuple(dict.fromkeys(identity['model_seed'] for identity in BINDINGS))
MODEL_FIELDS = tuple(f'model_{seed}' for seed in SEEDS)
FRAMES = 512
PROFILE = ('A0', 'A2', 'A4')
TIMED = slice(64, 96)
QUOTA = 'Station_QSum'
GLOBAL = 'Global_QSum'
GATED = 'Gated_DropDuplicate'
CONTROL = 'C_trueDPP_b16'
COLORS = dict(zip(METHODS, ('#424956', '#0072b2', '#b94800', '#8653a3',
                            '#00865f', '#9a6900', '#a33762'), strict=True))
MARKERS = dict(zip(METHODS, ('o', 's', '^', 'v', 'D', 'X', 'P'), strict=True))
DURATIONS = (4, 8, 16, 32)
PRIMARY = ((QUOTA, GLOBAL), (GLOBAL, 'MultiScale'), (QUOTA, GATED))
PREDICTORS = ('k0_global_quota', 'station_argmax')


def _rows(name, fields):
    with (OUT / name).open(encoding='utf-8-sig', newline='') as source:
        reader = csv.DictReader(source)
        header = reader.fieldnames or []
        missing = set(fields).difference(header)
        if missing or len(set(header)) != len(header) or '' in header:
            raise ValueError(f'{name}: invalid header, missing columns {sorted(missing)}')
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f'{name}:{reader.line_num}: row width differs from header')
            yield row


def _table(name, keys, fields, keep=lambda row: True):
    return _index(name, keys, (row for row in _rows(name, (*keys, *fields)) if keep(row)))


def _methods(fig):
    from matplotlib.lines import Line2D

    handles = [Line2D([], [], color=COLORS[m], marker=MARKERS[m], markersize=4)
               for m in METHODS]
    _legend(fig, handles, METHODS, 4, y=.935)


def _axis_legend(fig, ax, cols):
    _legend(fig, *ax.get_legend_handles_labels(), cols, y=.935)


def _line(ax, x, y, method, **kwargs):
    return ax.plot(x, y, color=COLORS[method], marker=MARKERS[method], markersize=4,
                   linewidth=1.15, **kwargs)


def _estimate(ax, pos, row, color, marker, horizontal=False):
    mean, low, high, n = (_number(row[key]) for key in STAT)
    if not np.isfinite(mean):
        return
    _interval(ax, pos, low, high, color, horizontal=horizontal)
    xy = (mean, pos) if horizontal else (pos, mean)
    ax.plot(*xy, color=color, marker=marker, markersize=5)
    if n != len(SEEDS):
        ax.annotate(f'n={n:g}', xy, xytext=(3, 4), textcoords='offset points',
                    fontsize=7, color=color)


def _architecture():
    from matplotlib.figure import Figure
    from matplotlib.patches import FancyBboxPatch

    rows = list(_rows('architecture.csv', ('stage', 'description')))
    stages = ('Input', 'Backbone', 'Heads', 'Mask', 'Total', 'Allocate', 'Search')
    if tuple(row['stage'].strip() for row in rows) != stages:
        raise ValueError(f'architecture.csv must list the seven stages in order: {stages}')
    descriptions = [fill(row['description'].strip(), width=92) for row in rows]
    if not all(descriptions):
        raise ValueError('architecture.csv contains an empty description')
    heights = [.43 + .19 * (line.count('\n') + 1) for line in descriptions]
    height = sum(heights) + .19 * (len(stages) - 1) + .95
    fig = Figure(figsize=(10.5, height))
    fig.suptitle('Network architecture and first-round candidate generation',
                 y=1 - .15 / height, fontsize=15, weight='semibold')
    ax = fig.add_axes((.055, 0, .89, 1))
    ax.set(xlim=(0, 1), ylim=(0, height))
    ax.set_axis_off()

    top = height - .64
    for index, (stage, description, box_height) in enumerate(zip(stages, descriptions, heights)):
        bottom = top - box_height
        ax.add_patch(FancyBboxPatch((.015, bottom), .970, box_height, boxstyle='round,pad=.01',
                                    facecolor='#edf4f8', edgecolor='#8ba7b9', linewidth=.8))
        ax.text(.04, (top + bottom) / 2, stage, va='center', weight='semibold', fontsize=10)
        ax.text(.18, (top + bottom) / 2, description, va='center', fontsize=9)
        if index < len(stages) - 1:
            ax.annotate('', xy=(.5, bottom - .18), xytext=(.5, bottom),
                        arrowprops={'arrowstyle': '-|>', 'color': '#627986', 'lw': .8,
                                    'shrinkA': 0, 'shrinkB': 0})
        top = bottom - .19
    return fig


def _training():
    histories = defaultdict(dict)
    fields = ('seed', 'epoch', 'train_ce', 'validation_ce')
    for row in _rows('training_history.csv', fields):
        seed, epoch = int(row['seed']), int(row['epoch'])
        values = tuple(_number(row[key]) for key in fields[2:])
        if (seed not in SEEDS or epoch < 1 or epoch in histories[seed]
                or not all(np.isfinite(value) and value >= 0 for value in values)):
            raise ValueError(f'training_history.csv: invalid or duplicate key {(seed, epoch)}')
        histories[seed][epoch] = values

    fig, axes = _figure('Quota-head training and validation cross-entropy', 1, 2,
                        (10.7, 4.5), top=.83, bottom=.20)
    for color, seed in zip(COLORS.values(), SEEDS):
        epochs = sorted(histories[seed])
        if not epochs or epochs != list(range(1, len(epochs) + 1)):
            raise ValueError(f'training_history.csv: missing epochs for model seed {seed}')
        curves = np.asarray([histories[seed][epoch] for epoch in epochs]).T
        for ax, values, title in zip(axes[0], curves, ('Training', 'Validation')):
            ax.plot(epochs, values, color=color, label=f'Seed {seed}', linewidth=1.25)
            ax.set(title=title, xlabel='Epoch', ylabel='Cross-entropy (nats per sample)')
    _axis_legend(fig, axes[0, 0], len(SEEDS))
    _caption(fig, f'n = {len(SEEDS)} models. Each line follows one model seed across logged epochs.')
    return fig


def _prediction():
    metrics = tuple(f'{head}_{field}' for head in ('k0', 'kq')
                    for field in ('mae', 'rmse', 'exact', 'within1'))
    scope = ('model_seed', 'scenario', 'load_bin')
    data = _table('prediction_metrics.csv', ('split', 'window'), (*scope, 'n_samples', *metrics),
                  lambda row: all(row[k] == 'all' for k in scope))
    splits = ('train', 'validation', 'test')
    selected = []
    for split in splits:
        key = (split, 'full512') if (split, 'full512') in data else (split, 'all')
        if key not in data or int(data[key]['n_samples']) <= 0:
            raise ValueError(f'prediction_metrics.csv: missing pooled {split} observations')
        selected.append(data[key])
    fig, axes = _figure('Total-count prediction on historical and formal teacher decisions',
                        2, 2, (10.6, 7.4), top=.84, bottom=.13, hspace=.52)
    x = np.arange(len(splits))
    for ax, field, title in zip(axes.flat, ('mae', 'rmse', 'exact', 'within1'),
                                ('Mean absolute error', 'Root mean squared error',
                                 'Exact total count', 'Within one user')):
        rate = field in ('exact', 'within1')
        for offset, head, label, color in (
            (-.18, 'k0', 'Original total prediction (K0)', COLORS['MultiScale']),
            (.18, 'kq', 'Quota-head total prediction (KQ)', COLORS[QUOTA]),
        ):
            values = np.array([_number(row[f'{head}_{field}']) for row in selected])
            if not np.isfinite(values).all() or (values < 0).any() or (rate and (values > 1).any()):
                raise ValueError(f'prediction_metrics.csv: invalid {head}_{field}')
            ax.bar(x + offset, values * (100 if rate else 1), .34, label=label, color=color)
        ax.set_title(title)
        ax.set_xticks(x, [f'{s.title()}\nn={int(row["n_samples"]):,}' for s, row in zip(splits, selected)])
        ax.set_ylabel('Teacher decisions (%)' if rate else 'Users per decision')
        if rate:
            ax.set_ylim(0, 104)
    _axis_legend(fig, axes[0, 0], 2)
    _caption(fig, 'n counts pooled teacher decisions. The formal test uses C_trueDPP_b16 states.')
    return fig


def _station_counts(counts):
    if (len(counts) != 3
            or any(not np.isfinite(value) or int(value) != value or not 0 <= value <= 10
                   for value in counts)):
        raise ValueError(f'Expected three integer station counts in [0, 10], found {counts!r}')
    return tuple(map(int, counts))


def _confusion_from_frames():
    name = 'prediction_frames.csv'
    matrices = np.zeros((len(PREDICTORS), 3, 11, 11), dtype=np.int64)
    fields = ('true_quota', *PREDICTORS)
    frame_key = ('scenario', 'replicate_id', 'frame')
    seen = set()
    for row in _rows(name, fields):
        if all(key in row for key in frame_key):
            key = (row['scenario'], int(row['replicate_id']), int(row['frame']))
            scenario, r, f = key
            if (scenario not in SCENARIOS or r not in REPS or not 0 <= f < FRAMES or key in seen
                    or ('model_seed' in row and int(row['model_seed']) != BINDINGS[r]['model_seed'])):
                raise ValueError(f'{name}: invalid or duplicate key {key}')
            seen.add(key)
        truth, *predictions = [_station_counts(json.loads(row[key])) for key in fields]
        for head, estimates in enumerate(predictions):
            for station, (actual, estimate) in enumerate(zip(truth, estimates)):
                matrices[head, station, actual, estimate] += 1
    return matrices


def _confusion_from_table():
    name = 'quota_confusion.csv'
    fields = ('predictor', 'station', 'true_quota', 'predicted_quota', 'count')
    strata = defaultdict(lambda: np.zeros((3, 11, 11), dtype=np.int64))
    seen = set()
    for row in _rows(name, fields):
        predictor = row['predictor']
        window = row.get('window', 'full512')
        if (predictor not in PREDICTORS or row.get('split', 'test') != 'test'
                or row.get('load_bin', 'all') != 'all' or window not in ('full512', 'all')):
            continue
        seed, scenario = row.get('model_seed', 'all'), row.get('scenario', 'all')
        match = re.fullmatch(r'(?:bs)?([0-2])', row['station'].strip(), flags=re.IGNORECASE)
        actual, estimate, count = (int(row[k]) for k in fields[2:])
        if match is None or not (0 <= actual <= 10 and 0 <= estimate <= 10 and count >= 0):
            raise ValueError(f'{name}: invalid confusion cell {row}')
        station = int(match[1])
        key = (predictor, window, seed, scenario, station, actual, estimate)
        if key in seen:
            raise ValueError(f'{name}: duplicate confusion cell {key}')
        seen.add(key)
        scope = (window == 'full512', seed == 'all', scenario == 'all')
        strata[predictor, scope][station, actual, estimate] += count

    matrices = []
    for predictor in PREDICTORS:
        scopes = [scope for head, scope in strata if head == predictor]
        if not scopes:
            raise ValueError(f'{name}: no test counts for {predictor}')
        matrices.append(strata[predictor, max(scopes)])
    return np.stack(matrices)


def _station_data():
    matrices = (_confusion_from_frames() if (OUT / 'prediction_frames.csv').exists()
                else _confusion_from_table())
    counts_per_panel = matrices.sum(axis=(2, 3))
    if counts_per_panel[0, 0] <= 0 or not (counts_per_panel == counts_per_panel[0, 0]).all():
        raise ValueError('Station confusion requires equal positive totals across both predictors and all stations')
    truth = matrices.sum(axis=3)
    if not np.array_equal(truth[0], truth[1]):
        raise ValueError('Station confusion predictors have different teacher count distributions')
    return matrices


def _confusion():
    matrices = _station_data()
    counts_per_panel = matrices.sum(axis=(2, 3))
    fig, axes = _figure('Formal test station-count confusion and error', 2, 3,
                        (12.6, 8.8), top=.87, bottom=.13, right=.87, wspace=.34, hspace=.63)
    distance = np.abs(np.arange(11)[:, None] - np.arange(11))
    labels = ('Original K0 global prefix', 'Quota-head station argmax')
    for head, panels in enumerate(axes):
        for i, ax in enumerate(panels):
            counts = matrices[head, i]
            n = counts_per_panel[head, i]
            totals = counts.sum(axis=1, keepdims=True)
            rates = np.divide(100. * counts, totals, out=np.full((11, 11), np.nan), where=totals > 0)
            image = ax.imshow(rates, origin='lower', cmap='Blues', vmin=0, vmax=100, aspect='equal')
            detail = f'MAE {np.sum(counts * distance) / n:.2f} users · Exact {100 * np.trace(counts) / n:.1f}%'
            ax.set_title(f'{labels[head]} · BS{i}\nn={n:,} · {detail}', fontsize=8.5)
            ax.set(xlabel='Predicted users', ylabel='Teacher users', xticks=range(0, 11, 2),
                   yticks=range(0, 11, 2))
            ax.grid(False)
    cax = fig.add_axes((.904, .26, .012, .48))
    fig.colorbar(image, cax=cax, label='Decisions at each teacher count (%)')
    _caption(fig, 'n counts formal teacher decisions per station. MAE and exact rates use all observations for that station.')
    return fig


def _factorial(effects):
    fig, axes = _figure('Dynamic 2 × 2 effects on system performance', 1, 3,
                        (13.6, 5.6), top=.83, bottom=.32, left=.16, wspace=.39)
    labels = ('Total-count head', 'Station routing', 'Interaction')
    for ax, (metric, (label, unit)) in zip(axes[0], METRICS.items()):
        ax.axvline(0, color='#717782', linewidth=.8)
        for y, effect in enumerate(('total', 'station', 'interaction')):
            _estimate(ax, y, effects['dynamic', 'full512', effect, metric], STATIONS[y],
                      'o', horizontal=True)
        ax.set(yticks=range(3), yticklabels=labels if ax is axes[0, 0] else [''] * 3,
               ylim=(2.55, -.55), title=label, xlabel=f'Effect ({unit})')
    _caption(fig, 'Total count changes from K0 to KQ. Station routing changes from global to per-station.',
             f'The four methods are MultiScale, {GLOBAL}, Station_K0 and {QUOTA}.',
             'Full-run B0–B2 effects receive equal weight within each environment.', INTERVAL)
    return fig


def _static(summary):
    static = SCENARIOS[:5]
    fig, axes = _figure('Delay penalty, backlog and BS energy across A0–A4',
                        1, 3, (13, 5), top=.79, bottom=.21, wspace=.34)
    x = np.arange(len(static))
    nominal = [means(s, 0)[0] for s in static]
    ticks = [f'{s}\n{work.max() / work.min():g}' for s, work in zip(static, nominal)]
    for ax, (metric, (label, unit)) in zip(axes[0], METRICS.items()):
        for i, method in enumerate(METHODS):
            rows = [summary[s, 'full512', method, metric] for s in static]
            shifted = x + .084 * (i - 3)
            _line(ax, shifted, [_number(row['mean']) for row in rows], method)
            for pos, row in zip(shifted, rows):
                _estimate(ax, pos, row, COLORS[method], MARKERS[method])
        ax.set(title=label, ylabel=unit, xticks=x, xticklabels=ticks,
               xlabel='Scenario and nominal workload ratio')
    _methods(fig)
    _caption(fig, INTERVAL)
    return fig


def _frame_key(row, name, seen):
    scenario, method = row['scenario'], row['method']
    r, f = int(row['replicate_id']), int(row['frame'])
    s, m = SCENARIOS.index(scenario), METHODS.index(method)
    if (r not in REPS or not 0 <= f < FRAMES or seen[s, m, r, f]
            or any(int(row[key]) != value for key, value in BINDINGS[r].items() if key in row)):
        raise ValueError(f'{name}: invalid or duplicate key {(scenario, method, r, f)}')
    seen[s, m, r, f] = True
    return scenario, method, m, r, f


def _frame_mask():
    return np.zeros((len(SCENARIOS), len(METHODS), len(REPS), FRAMES), dtype=bool)


def _frame_data():
    name = 'frame_metrics.csv'
    station_fields = tuple(f'bs{i}_{field}' for i in range(3) for field in ('workload_mbit', 'share'))
    requested = {
        'B0': ('rolling_ratio',), 'B1': station_fields, 'B2': ('backlog_mbit',),
        **dict.fromkeys(PROFILE, tuple(METRICS)),
    }
    data = {s: {name: np.full((len(METHODS), len(REPS), FRAMES), np.nan) for name in fields}
            for s, fields in requested.items()}
    seen = _frame_mask()
    fields = ('scenario', 'method', 'replicate_id', 'frame', 'model_seed',
              'rolling_ratio', *METRICS, *station_fields)
    for row in _rows(name, fields):
        scenario, _, m, r, f = _frame_key(row, name, seen)
        if scenario not in PROFILE or (r == 0 and TIMED.start <= f < TIMED.stop):
            for field, values in data.get(scenario, {}).items():
                values[m, r, f] = _number(row[field])
    if not seen.all():
        raise ValueError(f'{name}: {seen.sum():,} of {seen.size:,} expected frames')
    return data


def _mean_trace(ax, samples, color, label, style='-', band=False):
    present = np.isfinite(samples).any(axis=0)
    x = np.arange(samples.shape[-1])
    mean = np.full(x.shape, np.nan, dtype=float)
    mean[present] = np.nanmean(samples[:, present], axis=0)
    ax.plot(x, mean, style, color=color, label=label, linewidth=1.1)
    if band:
        lo, hi = mean.copy(), mean.copy()
        lo[present] = np.nanmin(samples[:, present], axis=0)
        hi[present] = np.nanmax(samples[:, present], axis=0)
        ax.fill_between(x, lo, hi, color=color, alpha=.13, linewidth=0)
    ax.set_xlim(0, FRAMES - 1)


def _candidate_data():
    name = 'candidate_diagnostics.csv'
    counts = np.full((2, 3, len(REPS), FRAMES), np.nan)
    scores = defaultdict(list)
    seen = _frame_mask()
    mu_fields = ('mu0', 'mu1', 'mu2')
    submitted_fields = ('submitted0', 'submitted1', 'submitted2')
    fields = ('scenario', 'method', 'replicate_id', 'frame', 'first_score', 'final_score',
              *mu_fields, *submitted_fields)
    for row in _rows(name, fields):
        s, method, _, r, f = _frame_key(row, name, seen)
        first, final = (_number(row[key]) for key in ('first_score', 'final_score'))
        if np.isfinite([first, final]).all():
            flag = _number(row.get('first_retained', row.get('first_best_retained', '')))
            if np.isfinite(flag) and flag not in (0, 1):
                raise ValueError(f'{name}: invalid retention flag for {(s, method, r, f)}')
            scores[s, method].append((first - final, flag))
        if s == 'B0' and method == QUOTA:
            counts[0, :, r, f] = [_number(row[key]) for key in mu_fields]
            counts[1, :, r, f] = _station_counts([_number(row[key]) for key in submitted_fields])
    if not seen.all() or not np.isfinite(counts).all():
        raise ValueError(f'{name}: {seen.sum():,} of {seen.size:,} frames or missing B0 station traces')
    return counts, scores


def _b0(traces, quota_counts):
    fig, axes = _figure(f'B0 rolling demand and {QUOTA} station submissions',
                        4, 1, (11.8, 9.4), top=.85, bottom=.115, hspace=.34)
    demand, *panels = axes[:, 0]
    _mean_trace(demand, traces['rolling_ratio'][METHODS.index(QUOTA)], '#494f59',
                'Rolling demand ratio', band=True)
    demand.set_ylabel('Demand ratio\n(highest / lowest BS)')
    for i, ax in enumerate(panels):
        color = STATIONS[i]
        _mean_trace(ax, quota_counts[0, i], color, 'Predicted mean (μ)', '--')
        _mean_trace(ax, quota_counts[1, i], color, 'Final submitted users', band=True)
        ax.set_ylabel(f'BS{i}\nOptional users')
    for ax in axes[:, 0]:
        for name, start, _ in windows('B0'):
            if start and re.fullmatch(r'cycle\d+', name):
                ax.axvline(start - .5, color='#a9b0b8', linewidth=.7)
    panels[-1].set_xlabel('Frame (zero-based)')
    _axis_legend(fig, panels[0], 2)
    _caption(fig, 'Each frame uses up to 10 environments. Shading shows the observed range.',
             'Demand uses a trailing window of up to 8 frames. Counts are for optional LEO users at physical stations.')
    return fig


def _b1(traces):
    fig, axes = _figure('B1 hotspot migration and station shares of LEO submissions',
                        4, 2, (12.8, 10.6), top=.86, bottom=.12, hspace=.56)
    transitions = [(start, stop) for name, start, stop in windows('B1')
                   if re.fullmatch(r'migration\d+', name)]
    names = ('Aligned BS0', 'Aligned BS1', 'Aligned BS2')
    for index, (ax, label) in enumerate(zip(axes.flat, ('Offered workload', *METHODS))):
        field = 'share' if index else 'workload_mbit'
        m = index - 1 if index else 0
        for start, stop in transitions:
            ax.axvspan(start - .5, stop - .5, color='#dce1e6', alpha=.75, linewidth=0)
        for i, (color, station) in enumerate(zip(STATIONS, names)):
            samples = np.array([traces[f'bs{(i + r) % 3}_{field}'][m, r] for r in REPS])
            _mean_trace(ax, 100 * samples if index else samples, color, station, band=True)
        ax.set(title=label, xlabel='Frame (zero-based)',
               ylabel='Share of LEO users (%)' if index else 'Mbit per BS per frame')
        if index:
            ax.set_ylim(0, 104)
    _axis_legend(fig, axes[0, 0], 3)
    _caption(fig, 'Means and observed ranges across up to 10 environments per frame. Grey bands mark the 32-frame migrations.',
             'Aligned BS i is physical BS (i + replicate ID) modulo 3. Aligned BS0 starts as the hotspot.')
    return fig


def _bursts(summary, traces):
    fig, axes = _figure('B2 burst response and backlog recovery by burst duration',
                        2, 2, (12, 8.3), top=.83, bottom=.17, hspace=.43)
    x = np.arange(len(DURATIONS))
    for ax, (metric, (label, unit)) in zip(axes.flat, METRICS.items()):
        for method in METHODS:
            for suffix, style in (('_pre8', ':'), ('', '-'), ('_post16', '--')):
                rows = [summary['B2', f'duration{duration}{suffix}', method, metric]
                        for duration in DURATIONS]
                _line(ax, x, [_number(row['mean']) for row in rows], method, linestyle=style)
                for pos, row in zip(x, rows):
                    n, mean = (_number(row[k]) for k in ('n', 'mean'))
                    if 0 < n < len(SEEDS) and np.isfinite(mean):
                        ax.annotate(f'n={n:g}', (pos, mean), xytext=(3, 3),
                                    textcoords='offset points', fontsize=7, color=COLORS[method])
        ax.set(title=label, ylabel=unit)

    spans = [(start, stop) for name, start, stop in windows('B2') if re.fullmatch(r'burst\d+', name)]
    recovery = axes[1, 1]
    for m, method in enumerate(METHODS):
        by_duration = defaultdict(list)
        backlog = traces['backlog_mbit'][m]
        for start, stop in spans:
            before, after = backlog[:, start - 8:start], backlog[:, stop:stop + 16]
            valid = np.isfinite(before).all(axis=1) & np.isfinite(after).all(axis=1)
            baseline = before[valid].mean(axis=1, keepdims=True)
            by_duration[stop - start].extend((after[valid] <= baseline).any(axis=1))
        points = [by_duration[duration] for duration in DURATIONS]
        rates = [100 * np.mean(values) if values else np.nan for values in points]
        _line(recovery, x, rates, method)
        for pos, rate, values in zip(x, rates, points):
            if 0 < len(values) < 2 * len(REPS):
                recovery.annotate(f'n={len(values)}', (pos, rate), xytext=(3, 3),
                                  textcoords='offset points', fontsize=7, color=COLORS[method])
    recovery.set(title='Backlog recovered within 16 frames', ylabel='Episodes recovered (%)', ylim=(0, 104))
    for ax in axes.flat:
        ax.set(xlabel='Burst duration (frames)', xticks=x, xticklabels=DURATIONS)
    _methods(fig)
    _caption(fig, 'Dotted, solid and dashed lines mark the 8 frames before, the burst itself and the 16 frames after.',
             'Performance uses up to 5 model means (2 environments per model). Each recovery rate uses up to 20 episodes.',
             'An episode recovers when frame-end backlog first reaches or falls below its mean in the preceding 8 frames.')
    return fig


def _counterfactual():
    groups = defaultdict(list)
    seen = set()
    expected = {(s, r, frame) for s, r in product(SCENARIOS, REPS) for frame in sample_frames(s, r)}
    fields = ('scenario', 'replicate_id', 'frame', 'delta_j', 'winner')
    for row in _rows('counterfactual_states.csv', fields):
        s, r, frame = row['scenario'], int(row['replicate_id']), int(row['frame'])
        key = (s, r, frame)
        delta = _number(row['delta_j'])
        winner = row['winner'].upper()
        actual = 'TIE' if abs(delta) <= 1e-12 else 'STATION' if delta > 0 else 'GLOBAL'
        if (key not in expected or key in seen or not np.isfinite(delta) or winner != actual
                or ('model_seed' in row and int(row['model_seed']) != BINDINGS[r]['model_seed'])):
            raise ValueError(f'counterfactual_states.csv: invalid or duplicate key {key}')
        seen.add(key)
        groups[s].append((delta, winner))
    if seen != expected:
        raise ValueError(f'counterfactual_states.csv: found {len(seen)} of {len(expected)} sampled states')
    all_states = [state for s in SCENARIOS for state in groups[s]]
    fig, axes = _figure('Counterfactual value of station routing at the same state', 1, 2,
                        (12.5, 5.6), top=.83, bottom=.19, wspace=.36)
    distribution, wins = axes[0]
    values = np.sort([delta for delta, _ in all_states])
    distribution.step(np.r_[values[0], values], 100 * np.arange(len(values) + 1) / len(values),
                      where='post', color=COLORS[QUOTA], linewidth=1.5)
    distribution.axvline(0, color='#66717e', linewidth=.8)
    distribution.set(title=f'Empirical distribution · n={len(values):,}',
                     xlabel=f'ΔJ = {GLOBAL} − {QUOTA} (DPP objective units)',
                     ylabel='Cumulative states (%)', ylim=(0, 101))
    samples = (all_states, *(groups[s] for s in SCENARIOS))
    y = np.arange(len(samples))
    left = np.zeros(len(samples))
    for outcome, color, label in (('STATION', COLORS[QUOTA], f'{QUOTA} wins'),
                                  ('TIE', '#bcc5cf', 'Tie'),
                                  ('GLOBAL', COLORS[GLOBAL], f'{GLOBAL} wins')):
        rates = np.array([100 * sum(w == outcome for _, w in obs) / len(obs) for obs in samples])
        wins.barh(y, rates, left=left, label=label, color=color)
        left += rates
    wins.set(title='Wins, ties and losses', xlabel='Sampled states (%)', xlim=(0, 100),
             yticks=y, yticklabels=[f'{s} (n={len(obs):,})'
                                    for s, obs in zip(('All', *SCENARIOS), samples)],
             ylim=(len(samples) - .5, -.5))
    _axis_legend(fig, wins, 3)
    _caption(fig, 'n counts states. Both branches evaluate the same mother state. Positive ΔJ favors station routing.',
             'A tie is an absolute score difference of at most 10⁻¹² DPP objective units.')
    return fig


def _first_final(scores):
    pairs = [len(scores[s, m]) for s, m in product(SCENARIOS, METHODS)]
    by_method = [np.asarray([value for s in SCENARIOS for value in scores[s, m]]).reshape(-1, 2)
                 for m in METHODS]
    fig, axes = _figure('Improvement from the first-round best to the final action', 1, 2,
                        (12.2, 5.7), top=.86, bottom=.22, left=.23, wspace=.31)
    gain, retention = axes[0]
    y = np.arange(len(METHODS))
    for pos, method, samples in zip(y, METHODS, by_method):
        if samples.size:
            lo, mid, hi = np.percentile(samples[:, 0], (5, 50, 95))
            _interval(gain, pos, lo, hi, COLORS[method], horizontal=True)
            gain.plot(mid, pos, MARKERS[method], color=COLORS[method])
        flags = samples[:, 1]
        observed = flags[np.isfinite(flags)]
        if observed.size:
            rate = 100 * observed.mean()
            retention.barh(pos, rate, color=COLORS[method])
        else:
            rate = 0
        retention.annotate(f'n={len(observed):,}', (rate, pos), xytext=(4, 0),
                           textcoords='offset points', va='center', fontsize=7)
    gain.axvline(0, color='#69717c', linewidth=.8)
    gain.set(title='Median and 5th–95th percentiles', xlabel='First − final score (DPP objective units)')
    retention.set(title='First-round best action retained', xlabel='Frames with retained action (%)',
                  xlim=(0, 112))
    for ax in axes[0]:
        ax.set(yticks=y, ylim=(len(METHODS) - .5, -.5))
    gain.set_yticklabels([f'{m}\nn={len(samples):,}' for m, samples in zip(METHODS, by_method)])
    retention.set_yticklabels([''] * len(METHODS))
    _caption(fig, 'n counts observed frame pairs across A0–B2. Positive score gains indicate improvements.',
             f'Per-scenario counts range from {min(pairs):,} to {max(pairs):,} per method.',
             f'For {CONTROL}, the climb begins from its initial action. Retention uses recorded action indicators.')
    return fig


def _primary(results):
    from matplotlib.lines import Line2D

    seed_colors = ('#0072b2', '#b94800', '#00865f', '#8653a3', '#9a6900')
    fig, axes = _figure('P1–P3 paired effects on dynamic delay penalty', size=(12.8, 4.7),
                        top=.81, bottom=.25, left=.35, right=.80)
    ax = axes[0, 0]
    ax.axvline(0, color='#69717c', linewidth=.8)
    handles = [Line2D([], [], marker='o', color=c, linestyle='None') for c in seed_colors]
    _legend(fig, handles, [f'Seed {s}' for s in SEEDS], len(SEEDS))
    labels = []
    for i, (lhs, rhs) in enumerate(PRIMARY):
        comparison = f'P{i + 1}'
        row = results['dynamic', 'full512', comparison, lhs, rhs, 'delay_s']
        labels.append(f'{comparison} · {lhs} − {rhs}')
        for j, field in enumerate(MODEL_FIELDS):
            value = _number(row[field])
            ax.plot(value, i + (j - 2) * .084 + .24, 'o', color=seed_colors[j], markersize=3.8)
        _estimate(ax, i, row, '#182c41', 'D', horizontal=True)
        p_raw, p_holm = (_number(row[key]) for key in ('p_raw', 'p_holm'))
        if np.isfinite([p_raw, p_holm]).all():
            ax.text(1.02, i, f'Raw p={p_raw:.3g}\nHolm p={p_holm:.3g}', va='center',
                    transform=ax.get_yaxis_transform(), fontsize=8)
    ax.set(yticks=range(len(PRIMARY)), yticklabels=labels, ylim=(2.55, -.55),
           xlabel='Paired delay-penalty difference (s per task)')
    _caption(fig, 'Small dots show individual model-seed pairs. Diamonds and bars show paired means and two-sided 95% t intervals (df = 4).',
             'Pairing uses the same environments and equal weighting of B0–B2. Negative differences favor the left-hand method.')
    return fig


CLOCKS = ('dnn_forward_ms', 'quota_head_ms', 'gate_ms', 'quota_decode_ms',
          'candidate_generation_ms', 'score_batch_ms', 'decision_ms',
          'training_ms', 'commit_ms', 'frame_elapsed_ms')


def _latency_data():
    name = 'latency_frames.csv'
    groups = defaultdict(dict)
    fields = ('scenario', 'method', 'replicate_id', 'frame', *CLOCKS)
    for row in _rows(name, fields):
        s, m, f = row['scenario'], row['method'], int(row['frame'])
        key = (s, m)
        if (s not in PROFILE or m not in METHODS or f not in range(TIMED.start, TIMED.stop)
                or f in groups[key] or int(row['replicate_id']) != 0
                or any(int(row[k]) != value for k, value in BINDINGS[0].items() if k in row)):
            raise ValueError(f'{name}: invalid or duplicate key {(s, m, f)}')
        clocks = {field: _number(row[field]) for field in CLOCKS}
        required = {'candidate_generation_ms', 'score_batch_ms', 'decision_ms',
                    'commit_ms', 'frame_elapsed_ms'}
        nested = {'dnn_forward_ms': m != CONTROL,
                  'quota_head_ms': m in (GLOBAL, 'Station_K0', QUOTA),
                  'quota_decode_ms': m in (GLOBAL, 'Station_K0', QUOTA),
                  'gate_ms': m == GATED}
        required.update(field for field, active in nested.items() if active)
        if (any(value < 0 for value in clocks.values())
                or any(not np.isfinite(clocks[field]) for field in required)
                or any(not active and np.isfinite(clocks[field]) for field, active in nested.items())):
            raise ValueError(f'{name}: invalid clocks for {(s, m, f)}')
        forward, head, gate, decode, generation, score, decision, training, commit, elapsed = (
            np.nan_to_num(tuple(clocks.values())))
        # Gate and decoding are measured within generation. The head runs independently
        # before decoder construction, within decision.
        other_generation = generation - gate - decode
        other_frame = elapsed - decision - training - commit
        if min(other_generation, other_frame) < -1e-9:
            raise ValueError(f'{name}: nested clocks exceed their parent for {(s, m, f)}')
        groups[key][f] = (forward, head, gate, decode, other_generation, score,
                         decision - forward - head - generation - score, training, commit,
                         other_frame, elapsed)
    count = TIMED.stop - TIMED.start
    data = {}
    for key in product(PROFILE, METHODS):
        if len(groups[key]) != count:
            raise ValueError(f'{name}: expected {count} measured frames for {key}')
        data[key] = np.asarray([groups[key][f] for f in range(TIMED.start, TIMED.stop)])
    return data


def _cost(latency, frames):
    fig, axes = _figure('Measured end-to-end latency and matched-frame system performance',
                        3, 3, (13.3, 9.5), top=.83, bottom=.13, hspace=.55, wspace=.37)
    for panels, scenario in zip(axes, PROFILE):
        for ax, (metric, (label, unit)) in zip(panels, METRICS.items()):
            for m, method in enumerate(METHODS):
                elapsed = latency[scenario, method][:, -1]
                matched = frames[scenario][metric][m, 0, TIMED]
                if not np.isfinite(matched).all():
                    raise ValueError(f'frame_metrics.csv: incomplete matched {scenario}/{method}/{metric}')
                ax.scatter(elapsed.mean(), matched.mean(), color=COLORS[method], marker=MARKERS[method],
                           s=34, zorder=3)
            ax.set(title=f'{scenario} · {label}', xlabel='End-to-end frame time (ms)', ylabel=unit)
    _methods(fig)
    _caption(fig, 'Each point averages the same 32 frames (64–95) for replicate 0. Latency is the observed serial elapsed time.',
             'Performance comes from the matching frames of the formal trajectory.')
    return fig


def _components(data):
    from matplotlib.lines import Line2D

    components = (
        ('Backbone forward', '#4076a8'), ('Quota head', '#8653a3'), ('Gate', '#e0a336'),
        ('Quota decoding', '#62b5be'), ('Other candidate generation', '#b9702b'),
        ('Batch scoring', '#3c9366'), ('Other decision time', '#9bb6a8'),
        ('Training', '#b75664'), ('Commit', '#80659b'), ('Other frame time', '#a8b1bb'),
    )
    fig, axes = _figure('Serial wall-clock components and observed frame latency',
                        3, 2, (14.6, 10.6), top=.82, bottom=.12, left=.21, hspace=.50)
    y = np.arange(len(METHODS))
    for (stack, distribution), scenario in zip(axes, PROFILE):
        samples = [data[scenario, m] for m in METHODS]
        mean_components = np.stack([sample.mean(axis=0) for sample in samples])
        positive, negative = np.zeros(y.size), np.zeros(y.size)
        for (label, color), values in zip(components, mean_components[:, :-1].T):
            stack.barh(y, values, left=np.where(values >= 0, positive, negative), color=color,
                       height=.68, label=label, linewidth=.25, edgecolor='white')
            positive += np.maximum(values, 0)
            negative += np.minimum(values, 0)
        stack.plot(mean_components[:, -1], y, '|', color='#182c41', markersize=10,
                   label='Mean measured total')
        for pos, sample in zip(y, samples):
            elapsed = np.sort(sample[:, -1])
            distribution.scatter(elapsed, pos + (np.arange(elapsed.size) % 7 - 3) * .055,
                                 s=7, color='#506f89', alpha=.38, linewidth=0)
            for q, marker in ((50, 'o'), (95, 'D'), (100, 'x')):
                distribution.plot(np.percentile(elapsed, q), pos, marker, color='#182c41', markersize=4)
        stack.set_title(f'{scenario} · Mean time by component')
        distribution.set_title(f'{scenario} · Observed end-to-end time')
        for ax in (stack, distribution):
            ax.set(xlabel='Wall-clock time per frame (ms)', yticks=y, ylim=(y.size - .55, -.55))
            ax.grid(axis='x', alpha=.22)
        stack.set_yticklabels([f'{m} (n={len(sample)})' for m, sample in zip(METHODS, samples)], fontsize=8)
        distribution.set_yticklabels([''] * len(METHODS))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    for marker, label in (('o', 'Median'), ('D', '95th percentile'), ('x', 'Maximum')):
        handles.append(Line2D([], [], marker=marker, color='#182c41', linestyle='None'))
        labels.append(label)
    _legend(fig, handles, labels, 5, y=.94)
    _caption(fig, 'n counts serial profile frames after the 64-frame warm-up. Every measured frame contributes.',
             'Gate and quota decoding each contribute once within candidate generation. The quota head is timed separately within decision.',
             f'{CONTROL} generation can include scheduling time. Signed residuals reconcile components to the measured parent clocks.')
    return fig


def main():
    summary = _table('summary.csv', ('scenario', 'window', 'method', 'metric'), STAT,
                     lambda row: row['metric'] in METRICS and (
                         (row['scenario'] in SCENARIOS[:5] and row['window'] == 'full512')
                         or (row['scenario'] == 'B2' and row['window'].startswith('duration'))))
    effects = _table('factorial_effects.csv', ('scenario', 'window', 'effect', 'metric'), STAT,
                     lambda row: row['metric'] in METRICS and
                     (row['scenario'], row['window']) == ('dynamic', 'full512'))
    primary_keys = ('scenario', 'window', 'comparison', 'lhs', 'rhs', 'metric')
    primary = _table('primary_comparisons.csv', primary_keys,
                     (*STAT, *MODEL_FIELDS, 'p_raw', 'p_holm'))
    frames = _frame_data()
    quota_counts, scores = _candidate_data()
    latency = _latency_data()
    figures = (
        ('01_architecture_and_candidate_flow', _architecture, ()),
        ('02_training_history', _training, ()),
        ('03_total_count_prediction', _prediction, ()),
        ('04_station_count_confusion', _confusion, ()),
        ('05_dynamic_factorial_effects', _factorial, (effects,)),
        ('06_static_performance', _static, (summary,)),
        ('07_b0_demand_and_station_submissions', _b0, (frames['B0'], quota_counts)),
        ('08_b1_migration_and_station_shares', _b1, (frames['B1'],)),
        ('09_b2_burst_and_recovery', _bursts, (summary, frames['B2'])),
        ('10_counterfactual_score_and_outcomes', _counterfactual, ()),
        ('11_first_round_and_final', _first_final, (scores,)),
        ('12_primary_paired_comparisons', _primary, (primary,)),
        ('13_latency_performance_tradeoff', _cost, (latency, frames)),
        ('14_latency_components', _components, (latency,)),
    )
    directory = OUT / 'figures'
    if directory.is_symlink():
        raise ValueError(f'Figure directory is a symlink: {directory}')
    directory.mkdir(exist_ok=True)
    previous = os.environ.get('MPLCONFIGDIR')
    with TemporaryDirectory(prefix='.mpl-', dir=directory) as config:
        os.environ['MPLCONFIGDIR'] = config
        try:
            import matplotlib

            matplotlib.use('Agg')
            with matplotlib.rc_context({'pdf.fonttype': 42, 'font.size': 9}):
                for stem, render, args in figures:
                    _save(render(*args), directory, stem)
        finally:
            if previous is None:
                os.environ.pop('MPLCONFIGDIR', None)
            else:
                os.environ['MPLCONFIGDIR'] = previous
    print(f'Wrote {len(figures)} PDF and 300 dpi PNG pairs to {directory}')


if __name__ == '__main__':
    main()
