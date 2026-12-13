"""Render the Phase 3A figures from CSVs with python -B -m analysis.phase3a_figures."""
from __future__ import annotations

import csv
import os
from collections import defaultdict
from itertools import product
from tempfile import TemporaryDirectory

import numpy as np

from analysis.phase3a_inputs import METHODS, OUT, SCENARIOS, binding, windows


STATIC = SCENARIOS[:5]
GATED = ('Gated_DropDuplicate', 'Gated_AdaptiveBudget')
REFERENCES = ('Baseline', 'C_trueDPP_b16')
METRICS = {
    'delay_s': ('Delay penalty', 's per task'),
    'backlog_mbit': ('Frame-end network backlog', 'Mbit'),
    'bs_energy_j': ('BS energy', 'J per BS per frame'),
}
COLORS = dict(zip(METHODS, ('#383f4a', '#0072b2', '#b94800', '#00865f', '#8653a3', '#8c5800')))
MARKERS = dict(zip(METHODS, ('o', 's', '^', 'D', 'v', 'P')))
STATIONS = ('#0072b2', '#b94800', '#00865f')
REPLICATES = range(10)
IDENTITIES = tuple(binding(r) for r in REPLICATES)
MODEL_GROUPS = tuple(
    tuple(row['replicate_id'] for row in IDENTITIES if row['model_seed'] == seed)
    for seed in dict.fromkeys(row['model_seed'] for row in IDENTITIES)
)
MODELS = len(MODEL_GROUPS)
FRAMES = 512
DURATIONS = (4, 8, 16, 32)
EDGES = ('1', '1.15', '1.30', '1.40', '1.50', '1.60', '1.75', '2.00', '2.50', 'inf')
LOWER_EDGES = tuple(map(float, EDGES[:-1]))
BIN_KEYS = tuple(f'[{lo},{hi})' for lo, hi in zip(EDGES, EDGES[1:])) + ('zero_denominator',)
BIN_LABELS = tuple(key.replace(',', ', ').replace('inf', '∞') for key in BIN_KEYS[:-1]) + ('Zero min.',)
CATEGORIES = {
    'total_count': ('Total count changed', '#bc502b'),
    'station_only': ('Between stations only', '#067eb2'),
    'within_only': ('Within stations only', '#16866b'),
    'both': ('Between and within stations', '#765199'),
    'unchanged': ('Unchanged', '#cdd3db'),
}
CLOCKS = (
    'decision_ms', 'candidate_generation_ms', 'dnn_forward_ms', 'gate_ms', 'budget_ms',
    'score_batch_ms', 'training_ms', 'commit_ms', 'frame_elapsed_ms',
)
INTERVAL = ('Points use up to 5 model means (2 environments per model). Bars show two-sided 95% '
            'Student t intervals (df = 4) when all 5 model means are available.')


def _rows(name, fields):
    with (OUT / name).open(encoding='utf-8-sig', newline='') as source:
        reader = csv.DictReader(source)
        missing = set(fields).difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f'{name} is missing columns: {", ".join(sorted(missing))}')
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f'{name}:{reader.line_num} differs in width from its header')
            yield row


def _number(value):
    value = value.strip().lower()
    if value in ('', 'none', 'nan', 'na', 'n/a', 'null'):
        return np.nan
    if value in ('true', 'false'):
        return float(value == 'true')
    number = float(value)
    if not np.isfinite(number):
        raise ValueError(f'Unexpected infinite CSV value: {value!r}')
    return number


def _index(name, keys, rows):
    result = {}
    for row in rows:
        key = tuple(row[field] for field in keys)
        if key in result:
            raise ValueError(f'{name} contains a duplicate key: {key}')
        result[key] = row
    return result


def _table(name, keys, fields, *, keep=None):
    rows = _rows(name, (*keys, *fields))
    return _index(name, keys, rows if keep is None else filter(keep, rows))


def _value_rows():
    name = 'candidate_value_summary.csv'
    values = _table(name, ('bin',), (
        'scope', 'count', 'non_ties', 'mean_delta_j', 'median_delta_j', 'on_better_rate',
        'off_better_rate', 'same_action_rate', 'gate_accuracy', 'mean_regret',
    ), keep=lambda row: row['scope'] == 'all')
    if set(values) != {(key,) for key in BIN_KEYS}:
        raise ValueError(f'{name}: scope=all must contain nine ratio bins and the zero-denominator bin')
    ordered = [values[(key,)] for key in BIN_KEYS]
    counts = [int(row['count']) for row in ordered]
    if sum(counts) != len(SCENARIOS) * len(REPLICATES) * (FRAMES // 8) or any(
        not 0 <= int(row['non_ties']) <= count for row, count in zip(ordered, counts)
    ):
        raise ValueError(f'{name}: scope=all must account for 5,120 states with valid non-tie counts')
    return ordered


def _frame_data():
    """Read frames once, retaining only B0/B1 traces and the gate bin counts."""
    trace_fields = {
        'B0': ('nominal_ratio', 'workload_ratio', 'current_ratio', 'rolling_ratio', 'gate_enabled'),
        'B1': tuple(f'bs{i}_{field}' for field in ('workload_mbit', 'leo') for i in range(3)),
    }
    shape = (len(METHODS), len(REPLICATES), FRAMES)
    seen = np.zeros((len(SCENARIOS), *shape), dtype=bool)
    traces = {s: {field: np.full(shape, np.nan) for field in fields}
              for s, fields in trace_fields.items()}
    nominal = {s: set() for s in STATIC}
    counts = np.zeros((len(SCENARIOS), len(GATED), 2, len(BIN_KEYS), 2), dtype=int)
    fields = ('scenario', 'method', 'frame', 'replicate_id', 'model_seed',
              *(field for fields in trace_fields.values() for field in fields))
    for row in _rows('frame_metrics.csv', fields):
        scenario, method = row['scenario'], row['method']
        r, f = int(row['replicate_id']), int(row['frame'])
        s, m = SCENARIOS.index(scenario), METHODS.index(method)
        key = (scenario, method, r, f)
        if not (r in REPLICATES and 0 <= f < FRAMES) or seen[s, m, r, f]:
            raise ValueError(f'Invalid or duplicate frame_metrics.csv key: {key}')
        if any(int(row[field]) != value for field, value in IDENTITIES[r].items() if field in row):
            raise ValueError(f'Inconsistent environment identity for {key}')
        seen[s, m, r, f] = True
        if scenario in nominal:
            nominal[scenario].add(_number(row['nominal_ratio']))
        for field, array in traces.get(scenario, {}).items():
            array[m, r, f] = _number(row[field])
        if method in GATED:
            enabled = _number(row['gate_enabled'])
            if enabled not in (0, 1):
                raise ValueError(f'Missing or invalid gate_enabled for {key}')
            for j, field in enumerate(('rolling_ratio', 'current_ratio')):
                ratio = _number(row[field])
                if ratio < 1:
                    raise ValueError(f'Invalid {field} for {key}')
                index = (len(BIN_KEYS) - 1 if np.isnan(ratio)
                         else np.searchsorted(LOWER_EDGES, ratio, side='right') - 1)
                counts[s, GATED.index(method), j, index] += (1, int(enabled))
    if not seen.all():
        raise ValueError(f'frame_metrics.csv has {seen.sum()} of {seen.size} expected frames')
    ratios = []
    for scenario, values in nominal.items():
        if len(values) != 1 or not np.isfinite(next(iter(values))):
            raise ValueError(f'{scenario} must have a single finite nominal ratio')
        ratios.append(values.pop())
    return ratios, traces, counts


def _figure(title, rows=1, cols=1, size=(10, 5.2), *, top=.86, bottom=.17,
            left=.11, right=.97, wspace=.31, hspace=.47):
    from matplotlib.figure import Figure

    fig = Figure(figsize=size)
    fig.suptitle(title, y=.98, fontsize=15, weight='semibold')
    axes = fig.subplots(rows, cols, squeeze=False)
    fig.subplots_adjust(left=left, right=right, top=top, bottom=bottom, wspace=wspace, hspace=hspace)
    for ax in axes.flat:
        ax.set_axisbelow(True)
        ax.grid(axis='y', alpha=.23)
        for spine in ('top', 'right'):
            ax.spines[spine].set_visible(False)
    return fig, axes


def _legend(fig, handles, labels, cols, *, y=.925):
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, y),
               ncol=cols, frameon=False, fontsize=8)


def _axis_legend(fig, ax, cols, *, y=.925):
    handles, labels = ax.get_legend_handles_labels()
    _legend(fig, handles, labels, cols, y=y)


def _methods(fig, methods=METHODS, *, color=True):
    from matplotlib.lines import Line2D

    handles = [Line2D([], [], color=COLORS[m] if color else '#383f4a', marker=MARKERS[m],
                      linestyle='-' if color else 'None') for m in methods]
    _legend(fig, handles, methods, len(methods))


def _caption(fig, *lines):
    fig.text(.5, .027, '\n'.join(lines), ha='center', va='bottom', fontsize=8, linespacing=1.4)


def _stats(row):
    return tuple(_number(row[key]) for key in ('mean', 'ci95_low', 'ci95_high', 'n'))


def _interval(ax, position, low, high, color, *, horizontal=False):
    if np.isfinite([low, high]).all():
        if horizontal:
            ax.hlines(position, low, high, color=color, linewidth=1)
            ax.plot([low, high], [position, position], '|', color=color, markersize=4)
        else:
            ax.vlines(position, low, high, color=color, linewidth=1)
            ax.plot([position, position], [low, high], '_', color=color, markersize=4)


def _static(summary, ratios, metric):
    label, unit = METRICS[metric]
    fig, axes = _figure(f'{label} across A0–A4', size=(11.8, 5.4), top=.84, bottom=.23)
    ax = axes[0, 0]
    for i, method in enumerate(METHODS):
        effects = [_stats(summary[s, 'full512', method, metric]) for s in STATIC]
        x = np.asarray(ratios) + (i - 2.5) * .013
        color = COLORS[method]
        ax.plot(x, [effect[0] for effect in effects], color=color, marker=MARKERS[method], linewidth=1.2)
        for pos, (mean, low, high, n) in zip(x, effects):
            _interval(ax, pos, low, high, color)
            if np.isfinite(mean) and n < MODELS:
                ax.annotate(f'n={n:g}', (pos, mean), xytext=(2, 5),
                            textcoords='offset points', fontsize=7, color=color)
    ax.set_xticks(ratios, [f'{s}\n{ratio:g}' for s, ratio in zip(STATIC, ratios)])
    ax.set_xlabel('Nominal workload ratio R (highest / lowest configured station mean)')
    ax.set_ylabel(f'{label} ({unit})')
    _methods(fig)
    _caption(fig, 'Full 512-frame trajectories. Markers are offset slightly around each nominal R.', INTERVAL)
    return fig


def _ratio_ticks(ax):
    ax.set_xticks(range(len(BIN_LABELS)), BIN_LABELS, rotation=48, ha='right', fontsize=8)


def _gate_probability(counts):
    fig, axes = _figure('Gate activation by actual demand ratio', 2, 4, (16, 8.5),
                        top=.86, left=.07, bottom=.19, wspace=.24, hspace=.62)
    x = np.arange(len(BIN_KEYS))
    for s, (ax, scenario) in enumerate(zip(axes.flat, SCENARIOS)):
        for m, method in enumerate(GATED):
            for j, (name, style) in enumerate((('Rolling ratio', '-'), ('Current ratio', '--'))):
                totals, enabled = counts[s, m, j].T
                present = totals > 0
                probability = np.divide(100 * enabled, totals, where=present,
                                        out=np.full(len(x), np.nan))
                color = COLORS[method]
                ax.plot(x, probability, style, color=color, label=f'{method} · {name}', linewidth=1.2)
                ax.scatter(x[present], probability[present], color=color, marker=MARKERS[method],
                           s=9 + 35 * np.sqrt(totals[present] / 5120), linewidths=0, zorder=3)
        ax.set_title(scenario, fontsize=10)
        ax.set_ylim(-4, 104)
        ax.set_yticks((0, 25, 50, 75, 100))
        _ratio_ticks(ax)
        if s % axes.shape[1] == 0:
            ax.set_ylabel('Gate enabled (% of bin)')
    _axis_legend(fig, axes[0, 0], 4)
    _caption(fig, '5,120 frames per method and scenario (10 environments × 512 frames). Marker size increases with bin count.',
             'Actual ratios use the highest / lowest station nonlocal demand, over the trailing 8-frame window or the current frame.',
             'Bins include the lower bound and exclude the upper bound. “Zero min.” indicates an undefined ratio.')
    return fig


def _same_state_value(rows):
    fig, axes = _figure('Candidate value on the same predecision state', 2, 1, (10.6, 7.5),
                        top=.84, bottom=.23, hspace=.27)
    score, rates = axes[:, 0]
    x = np.arange(len(rows))
    for field, label, color, marker in (
        ('mean_delta_j', 'Mean', '#0072b2', 'o'), ('median_delta_j', 'Median', '#8c5800', 'D'),
    ):
        score.plot(x, [_number(row[field]) for row in rows], color=color, marker=marker, label=label)
    score.axhline(0, color='#505966', linewidth=.8)
    score.set_ylabel('OFF − ON DPP score\n(objective units)')
    for field, label, color, marker in (
        ('on_better_rate', 'ON better', '#00865f', '^'), ('off_better_rate', 'OFF better', '#bc502b', 'v'),
        ('same_action_rate', 'Same action', '#505966', 's'),
    ):
        rates.plot(x, [100 * _number(row[field]) for row in rows], color=color, marker=marker, label=label)
    for ax in (score, rates):
        ax.set_xlim(-.5, len(x) - .5)
    score.set_xticks(x, [])
    _ratio_ticks(rates)
    rates.set_ylim(-4, 104)
    rates.set_ylabel('Share of eligible states (%)')
    rates.set_xlabel('Actual rolling nonlocal demand ratio (highest / lowest station)')
    score_handles, score_labels = score.get_legend_handles_labels()
    rate_handles, rate_labels = rates.get_legend_handles_labels()
    _legend(fig, score_handles + rate_handles, score_labels + rate_labels, 5)
    _caption(fig, '5,120 pooled Gated_DropDuplicate replay states (64 per environment and scenario). Positive score differences favor ON.',
             'ON/OFF-better rates use non-ties (tolerance 10⁻¹²). The same-action rate uses all states in the bin.',
             'Numeric bins include the lower bound. “Zero min.” indicates an undefined ratio.')
    return fig


def _regret(rows):
    fig, axes = _figure('Gate misclassification cost and replay sample size', 3, 1, (10.6, 8.9),
                        top=.87, bottom=.19, hspace=.38)
    cost, accuracy, samples = axes[:, 0]
    x = np.arange(len(rows))
    cost.bar(x, [_number(row['mean_regret']) for row in rows], color='#bc502b', width=.66)
    cost.set_ylabel('Mean regret per state\n(objective units)')
    accuracy.plot(x, [100 * _number(row['gate_accuracy']) for row in rows], color='#0072b2', marker='o')
    accuracy.set_ylim(-4, 104)
    accuracy.set_ylabel('Gate accuracy (%)')
    samples.bar(x, [int(row['count']) for row in rows], width=.66, color='#aab8c7', label='All states')
    samples.bar(x, [int(row['non_ties']) for row in rows], width=.45, color='#536c86', label='Non-ties')
    samples.bar_label(samples.containers[0], padding=2, fmt='%g', fontsize=7)
    samples.margins(y=.32)
    _axis_legend(fig, samples, 2)
    samples.set_ylabel('Replay states (count)')
    for ax in (cost, accuracy, samples):
        ax.set_xlim(-.5, len(x) - .5)
        ax.set_xticks(x, [])
    _ratio_ticks(samples)
    samples.set_xlabel('Actual rolling nonlocal demand ratio (highest / lowest station)')
    _caption(fig, '5,120 pooled Gated_DropDuplicate replay states (64 per environment and scenario).',
             'Regret is the chosen DPP score minus the lower same-state score. Mean regret uses all states.',
             'Gate accuracy uses non-ties (tolerance 10⁻¹²). Numeric bins include the lower bound. “Zero min.” indicates an undefined ratio.')
    return fig


def _trace(ax, x, samples, color, label, style='-'):
    """Plot frame means and observed ranges, leaving missing frames blank."""
    low, high, mean = (np.full(len(x), np.nan) for _ in range(3))
    present = np.isfinite(samples).any(axis=0)
    selected = samples[:, present]
    if present.any():
        low[present], high[present], mean[present] = (
            np.nanmin(selected, axis=0), np.nanmax(selected, axis=0), np.nanmean(selected, axis=0),
        )
    ax.plot(x, mean, style, color=color, label=label, linewidth=1.2)
    ax.fill_between(x, low, high, color=color, alpha=.10, linewidth=0)


def _b0(traces):
    fig, axes = _figure('B0 continuous load and gate switching', 4, 1, (13.2, 10),
                        top=.84, bottom=.12, hspace=.40)
    load, demand, drop, adaptive = axes[:, 0]
    x = np.arange(FRAMES)
    _trace(load, x, traces['workload_ratio'][0], '#0072b2', 'Actual offered workload')
    load.plot(x, traces['nominal_ratio'][0, 0], '--', color='#3f4754',
              label='Nominal workload (configured station means)')
    load.set_ylabel('Workload ratio\n(highest / lowest BS)')
    _axis_legend(fig, load, 2)
    for method, ax in zip(GATED, (drop, adaptive)):
        m, color = METHODS.index(method), COLORS[method]
        _trace(demand, x, traces['current_ratio'][m], color, f'{method} · current', ':')
        _trace(demand, x, traces['rolling_ratio'][m], color, f'{method} · rolling')
        r, f = np.nonzero(traces['gate_enabled'][m] == 1)
        ax.scatter(f, r, marker='s', color=color, s=5, linewidths=0)
        ax.set_yticks(REPLICATES)
        ax.set_ylim(-.6, 9.6)
        ax.set_ylabel('Replicate ID')
        ax.set_title(f'{method} · Gate ON frames', fontsize=10)
    demand.axhline(1.5, color='#505966', linestyle='--', linewidth=.8, label='Gate threshold (1.5)')
    demand.set_ylabel('Actual nonlocal demand ratio\n(highest / lowest BS)')
    _axis_legend(fig, demand, 5, y=.887)
    adaptive.set_xlabel('Frame (zero-based)')
    for ax in axes.flat:
        ax.set_xlim(-.5, FRAMES - .5)
        for start in (128, 256, 384):
            ax.axvline(start - .5, color='#abb2bc', linewidth=.7, zorder=0)
    _caption(fig, 'Lines show per-frame means and shading shows observed min–max across 10 environments. Each gate mark is an ON frame.',
             'The trailing demand window uses up to 8 frames. Ratio traces use frames with a positive station minimum.')
    return fig


def _b1(traces):
    fig, axes = _figure('B1 smooth hotspot migration and station LEO allocations', 4, 2, (13.0, 11.3),
                        top=.86, bottom=.11, hspace=.58)
    x = np.arange(FRAMES)
    transitions = [(start, stop) for name, start, stop in windows('B1')
                   if name.startswith('migration') and '_' not in name]
    panels = [('Actual offered workload', 0, 'workload_mbit', 'Mbit per BS per frame')]
    panels.extend((method, m, 'leo', 'LEO users per BS') for m, method in enumerate(METHODS))
    for ax, (title, m, field, ylabel) in zip(axes.flat, panels):
        for start, stop in transitions:
            ax.axvspan(start - .5, stop - .5, color='#dbdfe5', alpha=.65, zorder=0)
        for station, color in enumerate(STATIONS):
            samples = np.stack([traces[f'bs{(station + r) % 3}_{field}'][m, r] for r in REPLICATES])
            _trace(ax, x, samples, color, f'Aligned BS{station}')
        ax.set_title(title, fontsize=10)
        ax.set_xlim(0, FRAMES - 1)
        ax.set_ylabel(ylabel)
        ax.set_xlabel('Frame (zero-based)')
        if field == 'leo':
            ax.set_ylim(-.25, 10.25)
            ax.set_yticks((0, 2, 4, 6, 8, 10))
    axes[-1, -1].set_axis_off()
    _axis_legend(fig, axes[0, 0], 3)
    _caption(fig, 'Per-frame means and observed min–max across 10 environments. Grey regions mark the three 32-frame transitions.',
             'Aligned BS k is physical BS (k + replicate ID) modulo 3. Aligned BS0 starts as the nominal hotspot.')
    return fig


def _burst_rows():
    groups = defaultdict(list)
    repeats = defaultdict(int)
    fields = ('method', 'replicate_id', 'duration', 'detected', 'open_delay', 'close_delay', 'missed')
    for row in _rows('burst_response.csv', fields):
        method = row['method']
        if method not in GATED:
            continue
        r, duration = int(row['replicate_id']), int(row['duration'])
        key = (method, r, duration)
        if r not in REPLICATES or duration not in DURATIONS:
            raise ValueError(f'Invalid B2 burst response identity: {key}')
        detected, opened, closed, missed = (_number(row[field]) for field in fields[3:])
        if detected not in (0, 1) or missed != 1 - detected:
            raise ValueError(f'Invalid B2 detection flags at {key}')
        if ((detected and not 0 <= opened < duration) or (missed and np.isfinite([opened, closed]).any())
                or closed < 0):
            raise ValueError(f'Invalid B2 gate delays at {key}')
        repeats[key] += 1
        groups[method, duration].append((detected, opened, closed))
    if any(repeats[key] != 2 for key in product(GATED, REPLICATES, DURATIONS)):
        raise ValueError('Expected two B2 episodes per duration, environment and gated method')
    return groups


def _burst_change(summary, duration, method, metric):
    before = summary['B2', f'duration{duration}_pre8', method, metric]
    during = summary['B2', f'duration{duration}', method, metric]
    delta = [_number(during[f'rep_{r}']) - _number(before[f'rep_{r}']) for r in REPLICATES]
    models = [np.mean([delta[r] for r in group]) for group in MODEL_GROUPS]
    available = [value for value in models if np.isfinite(value)]
    return np.mean(available) if available else np.nan, len(available)


def _burst(summary, responses):
    fig, axes = _figure('B2 gate response and burst performance by duration', 2, 3, (15, 8.5),
                        top=.84, left=.08, bottom=.19, wspace=.34, hspace=.48)
    x = np.arange(len(DURATIONS))
    detected, opened, closed = axes[0]
    for j, method in enumerate(GATED):
        color, marker = COLORS[method], MARKERS[method]
        xs = x + (-.17, .17)[j]
        samples = [np.asarray(responses[method, duration]) for duration in DURATIONS]
        detected.plot(xs, [100 * group[:, 0].mean() for group in samples], color=color, marker=marker)
        for ax, column in ((opened, 1), (closed, 2)):
            for pos, group in zip(xs, samples):
                values = np.sort(group[np.isfinite(group[:, column]), column])
                if values.size:
                    jitter = np.linspace(-.075, .075, values.size) if values.size > 1 else 0
                    ax.scatter(pos + jitter, values, color=color, s=12, alpha=.45, linewidths=0)
                    ax.plot(pos, np.median(values), marker=marker, color=color, markersize=5)
                ax.text(pos, .97, str(values.size), transform=ax.get_xaxis_transform(),
                        ha='center', va='top', color=color, fontsize=8)
    detected.set_ylabel('Detected (% of episodes)')
    detected.set_ylim(-4, 104)
    opened.set_ylabel('Delay to first ON (frames)')
    closed.set_ylabel('Delay to first OFF after end (frames)')
    for ax, title in zip(axes[0], ('Episode detection', 'Opening delay', 'Closing delay')):
        ax.set_title(title, fontsize=10)
    for ax in (opened, closed):
        ax.margins(y=.30)

    for ax, (metric, (label, unit)) in zip(axes[1], METRICS.items()):
        for method in METHODS:
            changes = [_burst_change(summary, duration, method, metric) for duration in DURATIONS]
            ax.plot(x, [value for value, _ in changes], marker=MARKERS[method],
                    color=COLORS[method], linewidth=1.2)
            for pos, (value, n) in zip(x, changes):
                if 0 < n < MODELS:
                    ax.annotate(f'n={n}', (pos, value), xytext=(2, 4), textcoords='offset points',
                                color=COLORS[method], fontsize=7)
        ax.axhline(0, color='#505966', linewidth=.8)
        ax.set_title(label, fontsize=10)
        ax.set_ylabel(f'Change ({unit})')
    for ax in axes.flat:
        ax.set_xlim(-.52, len(x) - .48)
        ax.set_xticks(x, DURATIONS)
    fig.supxlabel('Burst duration (frames)', y=.119, fontsize=10)
    _methods(fig)
    _caption(fig, 'Detection uses 20 episodes per duration and gated method (2 episodes × 10 environments).',
             'Timing dots show all observed responses, with medians and observed counts above. Misses and unobserved closures have blank delays.',
             'Performance is the burst minus the preceding 8 frames, averaged over up to 5 models with 2 paired environments per model.')
    return fig


def _allocation(data):
    fig, axes = _figure('Changes from the forecast top-k LEO allocation', 2, 4, (16.5, 7.3),
                        top=.86, left=.16, bottom=.17, wspace=.23, hspace=.41)
    neural = tuple(m for m in METHODS if m != REFERENCES[1])
    y = np.arange(len(METHODS))
    for s, (ax, scenario) in enumerate(zip(axes.flat, SCENARIOS)):
        offsets = np.zeros(len(neural))
        for category, (label, color) in CATEGORIES.items():
            rates = [100 * _number(data[scenario, method, category]['rate']) for method in neural]
            ax.barh(y[:len(neural)], rates, left=offsets, color=color, height=.67, label=label)
            for i, (rate, start) in enumerate(zip(rates, offsets)):
                if rate >= 15:
                    shade = '#24303d' if category == 'unchanged' else 'white'
                    ax.text(start + rate / 2, i, f'{rate:.0f}%', ha='center', va='center',
                            color=shade, fontsize=7)
            offsets += rates
        if not np.allclose(offsets, 100):
            raise ValueError(f'Allocation category rates do not sum to one for {scenario}')
        ax.text(2, METHODS.index(REFERENCES[1]), 'N/A', va='center', fontsize=8)
        ax.set_title(scenario, fontsize=10)
        ax.set_xlim(0, 100)
        ax.set_xticks((0, 25, 50, 75, 100))
        ax.set_yticks(y, METHODS if s % axes.shape[1] == 0 else [''] * len(METHODS), fontsize=8)
        ax.set_ylim(len(METHODS) - .5, -.5)
        ax.grid(False)
    fig.supxlabel('Share of all frames in each method and scenario (%)', y=.098, fontsize=10)
    _axis_legend(fig, axes[0, 0], 5)
    _caption(fig, '5,120 frames per neural method and scenario (10 environments × 512 frames). Categories are mutually exclusive.',
             'The forecast top-k comparison is N/A for C_trueDPP_b16.')
    return fig


def _comparison(data, scenario, method, reference, metric):
    direct = (scenario, 'full512', method, reference, metric)
    if direct in data:
        return _stats(data[direct])
    mean, low, high, n = _stats(data[scenario, 'full512', reference, method, metric])
    return -mean, -high, -low, n


def _paired(data):
    scenarios = (*SCENARIOS, 'dynamic')
    fig, axes = _figure('Paired full-trajectory effects against Baseline and C_trueDPP_b16',
                        3, 2, (14.0, 11.6), top=.85, bottom=.105, left=.12, hspace=.44)
    y = np.arange(len(scenarios))
    for i, (metric, (label, unit)) in enumerate(METRICS.items()):
        for j, reference in enumerate(REFERENCES):
            ax = axes[i, j]
            ax.axvline(0, color='#505966', linewidth=.8)
            for k, method in enumerate(m for m in METHODS if m != reference):
                color = COLORS[method]
                for level, scenario in zip(y + (k - 2) * .15, scenarios):
                    mean, low, high, n = _comparison(data, scenario, method, reference, metric)
                    _interval(ax, level, low, high, color, horizontal=True)
                    if np.isfinite(mean):
                        ax.plot(mean, level, marker=MARKERS[method], color=color, markersize=3.7)
                        if n < MODELS:
                            ax.annotate(f'n={n:g}', (mean, level), xytext=(4, 0),
                                        textcoords='offset points', va='center', fontsize=7, color=color)
            ax.set_title(f'vs {reference}', fontsize=10)
            ax.set_xlabel(f'{label} difference ({unit})')
            ax.set_yticks(y, [*SCENARIOS, 'Dynamic mean'], fontsize=8)
            ax.set_ylim(len(scenarios) - .5, -.5)
            ax.margins(x=.10)
    _methods(fig)
    _caption(fig, 'Effects subtract the comparator from the method within the same environment. Negative values favor the method.',
             'The dynamic mean gives equal weight to B0, B1 and B2 within each environment before pairing.', INTERVAL)
    return fig


def _tradeoff(summary):
    from matplotlib import colormaps
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    data = {(s, m): [_stats(summary[s, 'full512', m, metric]) for metric in METRICS]
            for s, m in product(SCENARIOS, METHODS)}
    energy = np.asarray([items[2][0] for items in data.values()])
    finite = energy[np.isfinite(energy)]
    cmap = colormaps['viridis']
    lo, hi = (finite.min(), finite.max()) if finite.size else (0., 1.)
    norm = Normalize(lo, hi if lo != hi else hi + 1.)
    fig, axes = _figure('Delay, backlog and BS energy trade-off', 2, 4, (16.5, 8),
                        top=.85, bottom=.15, left=.08, right=.89, wspace=.40, hspace=.48)
    for ax, scenario in zip(axes.flat, SCENARIOS):
        for method in METHODS:
            (delay, _, _, nd), (backlog, _, _, nb), (bs_energy, _, _, ne) = data[scenario, method]
            if np.isfinite([delay, backlog]).all():
                face = cmap(norm(bs_energy)) if np.isfinite(bs_energy) else 'none'
                ax.scatter(delay, backlog, marker=MARKERS[method], s=53,
                           facecolors=face, edgecolors='#222934', linewidths=.65)
                if min(nd, nb, ne) < MODELS:
                    ax.annotate(f'n={nd:g}/{nb:g}/{ne:g}', (delay, backlog), xytext=(4, 1),
                                textcoords='offset points', fontsize=7)
        ax.set_title(scenario, fontsize=10)
        ax.set_xlabel('Delay penalty (s per task)', fontsize=8)
        ax.set_ylabel('Frame-end backlog (Mbit)', fontsize=8)
        ax.margins(x=.14, y=.12)
    if finite.size:
        cax = fig.add_axes((.920, .24, .013, .50))
        fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax,
                     label='BS energy (J per BS per frame)', ticks=[lo] if lo == hi else None)
    _methods(fig, color=False)
    _caption(fig, 'Each point uses the full 512-frame window, averaged across up to 5 models (2 environments per model).',
             'Open markers indicate missing energy. Incomplete sample counts are shown in delay / backlog / energy order.')
    return fig


def _latency_data():
    groups = defaultdict(list)
    for row in _rows('latency_frames.csv', ('scenario', 'method', 'frame', *CLOCKS)):
        scenario, method, frame = row['scenario'], row['method'], int(row['frame'])
        if scenario not in SCENARIOS or method not in METHODS or not 0 <= frame < FRAMES:
            raise ValueError(f'Unknown latency identity: {(scenario, method, frame)}')
        key = (scenario, method)
        values = [_number(row[field]) for field in CLOCKS]
        decision, candidate, dnn, gate, budget, score, training, commit, elapsed = values
        if not np.isfinite([decision, elapsed]).all() or any(v < 0 for v in values):
            raise ValueError(f'Invalid latency timing at {(*key, frame)}')
        # A missing leaf contributes to the residual of the nearest observed parent.
        dnn, gate, budget, score, training, commit = np.nan_to_num(values[2:-1])
        if np.isnan(candidate):
            candidate = gate + budget
        # Gate and budget are sibling clocks inside generation. Generation,
        # forward and scoring are inside decision. Training and commit follow decision.
        groups[key].append((
            dnn, gate, budget, candidate - gate - budget, score,
            decision - dnn - candidate - score, training, commit,
            elapsed - decision - training - commit, elapsed,
        ))
    scenarios = [s for s in SCENARIOS if any((s, m) in groups for m in METHODS)]
    if len(scenarios) != 3 or any(key not in groups for key in product(scenarios, METHODS)):
        raise ValueError('latency_frames.csv must contain all methods in three serial profile scenarios')
    return scenarios, {key: np.asarray(group) for key, group in groups.items()}


def _latency(data):
    from matplotlib.lines import Line2D

    scenarios, groups = data
    fig, axes = _figure('Serial end-to-end frame time and wall-clock components',
                        3, 2, (16.2, 11.6), top=.81, bottom=.12, left=.19, wspace=.25, hspace=.48)
    components = (
        ('DNN forward', '#4076a8'), ('Gate', '#e0a336'), ('Budget', '#f2ca6c'),
        ('Other candidate generation', '#b9702b'), ('Batch scoring', '#3c9366'),
        ('Other decision time', '#9bb6a8'), ('Training', '#b75664'),
        ('Commit', '#80659b'), ('Other frame time', '#a8b1bb'),
    )
    y = np.arange(len(METHODS))
    for i, scenario in enumerate(scenarios):
        stack, distribution = axes[i]
        samples = [groups[scenario, method] for method in METHODS]
        means = np.stack([group.mean(axis=0) for group in samples])
        positive, negative = np.zeros(len(METHODS)), np.zeros(len(METHODS))
        for (label, color), values in zip(components, means[:, :-1].T):
            offsets = np.where(values >= 0, positive, negative)
            stack.barh(y, values, left=offsets, color=color, linewidth=.3,
                       edgecolor='white', label=label, height=.68)
            positive += np.maximum(0, values)
            negative += np.minimum(0, values)
        stack.plot(means[:, -1], y, '|', color='#15202e', markersize=11, label='Mean total')
        for j, group in enumerate(samples):
            elapsed = np.sort(group[:, -1])
            median, p95 = np.percentile(elapsed, (50, 95))
            jitter = (np.arange(elapsed.size) % 7 - 3) * .053
            distribution.scatter(elapsed, j + jitter, s=7, alpha=.33, color='#607f9b', linewidths=0)
            distribution.plot(median, j, 'o', color='#13243a', markersize=4)
            distribution.plot(p95, j, 'D', color='#13243a', markersize=4)
            distribution.plot(elapsed[-1], j, 'x', color='#b13e31', markersize=5)
        distribution.axvline(150, color='#505966', linestyle='--', linewidth=.8)
        stack.set_title(f'{scenario} · Mean components', fontsize=10)
        distribution.set_title(f'{scenario} · All observed frames', fontsize=10)
        for ax in (stack, distribution):
            ax.set_xlabel('Wall-clock time per frame (ms)', fontsize=9)
            ax.set_ylim(len(METHODS) - .55, -.55)
            ax.grid(axis='x', alpha=.22)
        stack.set_yticks(y, [f'{m}  (n={len(group)})' for m, group in zip(METHODS, samples)], fontsize=8)
        distribution.set_yticks(y, [''] * len(METHODS))
    _axis_legend(fig, axes[0, 0], 5, y=.940)
    marks = (
        ('#13243a', 'o', 'None', 'Median'), ('#13243a', 'D', 'None', '95th percentile'),
        ('#b13e31', 'x', 'None', 'Maximum'), ('#505966', '', '--', '150 ms'),
    )
    handles = [Line2D([], [], color=color, marker=mark, linestyle=style)
               for color, mark, style, _ in marks]
    _legend(fig, handles, [label for _, _, _, label in marks], 4, y=.868)
    _caption(fig, 'n counts serially timed frames in each method and scenario. Every frame contributes to the means and elapsed-time distribution.',
             'Gate and budget are drawn separately from the rest of candidate generation. The C_trueDPP_b16 candidate timer can include scheduling residual.',
             'Unmeasured clocks have no separate segment. Signed residuals reconcile the components to the parent clock.')
    return fig


def _save(fig, directory, stem):
    for suffix in ('.pdf', '.png'):
        path = directory / (stem + suffix)
        if path.is_symlink():
            raise ValueError(f'Figure destination is a symlink: {path}')
        fig.savefig(path, dpi=300, bbox_inches='tight', pad_inches=.10)
    fig.clear()


def main():
    stat_fields = ('mean', 'ci95_low', 'ci95_high', 'n')
    bursts = {f'duration{duration}{suffix}' for duration in DURATIONS for suffix in ('', '_pre8')}
    summary = _table('summary.csv', ('scenario', 'window', 'method', 'metric'),
                     (*stat_fields, *(f'rep_{r}' for r in REPLICATES)),
                     keep=lambda row: row['metric'] in METRICS and (
                         row['window'] == 'full512' or
                         (row['scenario'] == 'B2' and row['window'] in bursts)))
    paired = _table('paired.csv', ('scenario', 'window', 'lhs', 'rhs', 'metric'), stat_fields,
                    keep=lambda row: row['window'] == 'full512' and row['metric'] in METRICS)
    value = _value_rows()
    allocation = _table('station_allocation_analysis.csv', ('scenario', 'method', 'category'), ('rate',))
    responses = _burst_rows()
    latency = _latency_data()
    ratios, traces, counts = _frame_data()
    figures = (
        ('01_static_delay_penalty', _static, (summary, ratios, 'delay_s')),
        ('02_static_backlog', _static, (summary, ratios, 'backlog_mbit')),
        ('03_static_bs_energy', _static, (summary, ratios, 'bs_energy_j')),
        ('04_gate_probability', _gate_probability, (counts,)),
        ('05_same_state_candidate_value', _same_state_value, (value,)),
        ('06_gate_regret', _regret, (value,)),
        ('07_b0_continuous_load', _b0, (traces['B0'],)),
        ('08_b1_migration', _b1, (traces['B1'],)),
        ('09_b2_burst_response', _burst, (summary, responses)),
        ('10_station_allocation_categories', _allocation, (allocation,)),
        ('11_paired_effects', _paired, (paired,)),
        ('12_delay_backlog_energy', _tradeoff, (summary,)),
        ('13_serial_latency', _latency, (latency,)),
    )
    directory = OUT.resolve() / 'figures'
    if directory.is_symlink():
        raise ValueError(f'Figure directory is a symlink: {directory}')
    directory.mkdir(exist_ok=True)
    previous_config = os.environ.get('MPLCONFIGDIR')
    # Contain the font cache in the figure output directory.
    with TemporaryDirectory(prefix='.mpl-', dir=directory) as config:
        os.environ['MPLCONFIGDIR'] = config
        try:
            import matplotlib

            matplotlib.use('Agg')
            with matplotlib.rc_context({'pdf.fonttype': 42, 'font.size': 9}):
                for stem, build, arguments in figures:
                    _save(build(*arguments), directory, stem)
        finally:
            if previous_config is None:
                os.environ.pop('MPLCONFIGDIR', None)
            else:
                os.environ['MPLCONFIGDIR'] = previous_config
    print(f'Wrote {len(figures)} PDF and 300 dpi PNG pairs to {directory}')


if __name__ == '__main__':
    main()
