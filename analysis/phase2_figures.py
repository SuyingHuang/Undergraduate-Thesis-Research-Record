"""Read-only ten-figure renderer for the Phase-2 adaptive candidate study.

Run from the project root with::

    python -B -m analysis.phase2_figures

The module reads the already-published tables under ``OUT`` and writes only
the ten PDF/PNG pairs below ``OUT/figures``.  It never computes a formal
metric, rewrites a CSV, reads a concurrent trajectory timing, or trains a
model.  Frame-level diagnostic arrays are consumed exactly as serialized by
the Phase-2 diagnostics writer (JSON in one CSV cell).
"""
from __future__ import annotations

import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import PercentFormatter

from analysis.phase11_metrics import WINDOWS

plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42


PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / 'results/v2_physical_scaling_20261205/phase2_adaptive_candidate_5seed'
FIGURES = OUT / 'figures'

METHODS = (
    'Always_Restore',
    'Always_DropDuplicate',
    'Always_AdaptiveBudget',
    'Gated_Restore',
    'Gated_DropDuplicate',
    'Gated_AdaptiveBudget',
)
NEW = METHODS[2:]
MAIN_METHOD = 'Gated_AdaptiveBudget'
ADAPTIVE = ('Always_AdaptiveBudget', 'Gated_AdaptiveBudget')
COMPARATORS = ('Baseline', 'C_trueDPP_b16')
SCENARIOS = ('legacy', 'S1', 'S2', 'S3')
MAIN_WINDOWS = {
    'legacy': 'full512',
    'S1': 'full512',
    'S2': 'full512',
    'S3': 'pass_window',
}
MAIN_METRICS = ('delay_s', 'backlog_mbit', 'bs_energy_j')
EFFECTS = (
    'Gate',
    'DropDuplicate',
    'AdaptiveBudget',
    'Gate_x_DropDuplicate',
    'Gate_x_AdaptiveBudget',
)
LATENCY_METHODS = METHODS + ('Baseline', 'MultiScale')

METRIC_LABELS = {
    'delay_s': ('Delay penalty', 's per task'),
    'backlog_mbit': ('Backlog', 'Mbit'),
    'bs_energy_j': ('BS energy', 'J per BS per frame'),
}
EFFECT_LABELS = {
    'Gate': 'Gate\nmain effect',
    'DropDuplicate': 'DropDuplicate\nmain effect',
    'AdaptiveBudget': 'AdaptiveBudget\nmain effect',
    'Gate_x_DropDuplicate': 'Gate x\nDropDuplicate',
    'Gate_x_AdaptiveBudget': 'Gate x\nAdaptiveBudget',
}
ABBREVIATIONS = {
    'Always_Restore': 'AR',
    'Always_DropDuplicate': 'AD',
    'Always_AdaptiveBudget': 'AA',
    'Gated_Restore': 'GR',
    'Gated_DropDuplicate': 'GD',
    'Gated_AdaptiveBudget': 'GA',
    'Baseline': 'BL',
    'MultiScale': 'MS',
}

METHOD_COLORS = {
    'Always_Restore': '#3B6EA5',
    'Always_DropDuplicate': '#D17A22',
    'Always_AdaptiveBudget': '#2E8B57',
    'Gated_Restore': '#B23A48',
    'Gated_DropDuplicate': '#7B5AA6',
    'Gated_AdaptiveBudget': '#8C6D31',
    'Baseline': '#4D4D4D',
    'MultiScale': '#1F9E9E',
    'LoadAware': '#C44E52',
    'C_trueDPP_b16': '#6A3D9A',
    'LDA_trueDPP': '#E31A1C',
}
SCENARIO_COLORS = {
    'legacy': '#4D4D4D',
    'S1': '#3B6EA5',
    'S2': '#D17A22',
    'S3': '#2E8B57',
}
METHOD_MARKERS = {
    'Always_Restore': 'o',
    'Always_DropDuplicate': 's',
    'Always_AdaptiveBudget': '^',
    'Gated_Restore': 'D',
    'Gated_DropDuplicate': 'v',
    'Gated_AdaptiveBudget': 'P',
    'Baseline': 'X',
    'MultiScale': '*',
}
LATENCY_LEAVES = (
    ('dnn_forward_ms', 'DNN forward', '#3B6EA5'),
    ('gate_ms', 'Gate', '#E6A23C'),
    ('budget_ms', 'Adaptive budget', '#F3C677'),
    (None, 'Other candidate generation', '#B86B1F'),
    ('score_batch_ms', 'Batch scoring', '#2E8B57'),
    ('training_ms', 'Training', '#B23A48'),
    ('commit_ms', 'Commit', '#7B5AA6'),
)
LATENCY_RESIDUAL = ('Other frame overhead', '#BDBDBD')
PHASES = ((0, 128, 'BS0'), (128, 256, 'BS1'),
          (256, 384, 'BS2'), (384, 512, 'BS0+BS1'))
HOTSPOT_BS = ((0,), (1,), (2,), (0, 1))

_T975 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
    6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
    11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
    16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
    21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060,
    26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042,
}


def _fail(message):
    raise SystemExit('phase2_figures: ' + message)


def _num(value):
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        result = float(value)
        return result if math.isfinite(result) else None
    text = str(value).strip()
    if not text or text.lower() in ('nan', 'none', 'null', 'na', 'n/a'):
        return None
    try:
        result = float(text)
    except (TypeError, ValueError, OverflowError):
        return None
    return result if math.isfinite(result) else None


def _bool(value):
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    text = str(value).strip().lower()
    if text in ('1', 'true', 'yes', 'y', 't'):
        return True
    if text in ('0', 'false', 'no', 'n', 'f', '', 'none', 'nan'):
        return False
    number = _num(text)
    return bool(number) if number is not None else False


def _json_list(value):
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    text = str(value).strip()
    if not text:
        return []
    try:
        data = json.loads(text)
    except (TypeError, ValueError):
        try:
            data = json.loads(text.replace("'", '"'))
        except (TypeError, ValueError):
            return []
    if isinstance(data, dict):
        return list(data.values())
    if isinstance(data, (list, tuple)):
        return list(data)
    return [data]


def _floats(value):
    return [number for number in (_num(item) for item in _json_list(value))
            if number is not None]


def _t_critical(df):
    return _T975.get(int(df), 1.96)


def _stats(values):
    finite = [float(value) for value in values
              if value is not None and _num(value) is not None]
    n = len(finite)
    if not n:
        return {'n': 0, 'mean': None, 'ci95_low': None, 'ci95_high': None}
    mean = statistics.fmean(finite)
    if n < 2:
        return {'n': 1, 'mean': mean, 'ci95_low': None, 'ci95_high': None}
    width = _t_critical(n - 1) * statistics.stdev(finite) / math.sqrt(n)
    return {'n': n, 'mean': mean,
            'ci95_low': mean - width, 'ci95_high': mean + width}


def _row_stats(row):
    if not row:
        return _stats([])
    mean = _num(row.get('mean'))
    if mean is None:
        return _stats([])
    low = _num(row.get('ci95_low'))
    high = _num(row.get('ci95_high'))
    if low is None or high is None:
        return {'n': 0, 'mean': mean, 'ci95_low': None, 'ci95_high': None}
    if low > high:
        low, high = high, low
    return {'n': 1, 'mean': mean, 'ci95_low': low, 'ci95_high': high}


def _errors(stats_list):
    lower, upper = [], []
    for record in stats_list:
        mean = record.get('mean')
        low = record.get('ci95_low')
        high = record.get('ci95_high')
        if mean is None:
            lower.append(0.0)
            upper.append(0.0)
        else:
            lower.append(max(0.0, mean - low) if low is not None else 0.0)
            upper.append(max(0.0, high - mean) if high is not None else 0.0)
    return [lower, upper]


def _means(stats_list):
    return [record['mean'] if record.get('mean') is not None else 0.0
            for record in stats_list]


def _read_table(name, required):
    path = OUT / name
    if not path.is_file():
        _fail('missing required table: %s' % path)
    with path.open(newline='', encoding='utf-8') as stream:
        reader = csv.DictReader(stream)
        fields = tuple(reader.fieldnames or ())
        missing = [field for field in required if field not in fields]
        if missing:
            _fail('%s misses required columns: %s' % (path, ', '.join(missing)))
        return list(reader)


def _index(rows, fields):
    result = {}
    for row in rows:
        key = tuple(str(row.get(field, '')).strip() for field in fields)
        result[key] = row
    return result


def _summary_index(rows):
    return _index(rows, ('scenario', 'window', 'method', 'metric'))


def _effect_index(rows):
    return _index(rows, ('scenario', 'window', 'effect', 'metric'))


def _paired_index(rows):
    return _index(rows, ('scenario', 'window', 'lhs', 'rhs', 'metric'))


def _latency_index(rows):
    return _index(rows, ('method', 'component'))


def _paired_stats(paired, scenario, formal, external, metric):
    window = MAIN_WINDOWS[scenario]
    row = paired.get((scenario, window, formal, external, metric))
    if row is not None:
        return _row_stats(row)
    row = paired.get((scenario, window, external, formal, metric))
    if row is None:
        return _stats([])
    record = _row_stats(row)
    if record.get('mean') is None:
        return record
    high = record.get('ci95_high')
    low = record.get('ci95_low')
    return {'n': record.get('n', 0), 'mean': -record['mean'],
            'ci95_low': -high if high is not None else None,
            'ci95_high': -low if low is not None else None}


def _window_bounds(scenario, window):
    for name, start, stop in WINDOWS[scenario]:
        if name == window:
            return int(start), int(stop)
    _fail('unknown window %s/%s' % (scenario, window))


def _main_bounds(scenario):
    return _window_bounds(scenario, MAIN_WINDOWS[scenario])


def _frame_groups(rows):
    groups = defaultdict(list)
    for row in rows:
        try:
            frame = int(float(row['frame']))
            seed = int(float(row['seed']))
        except (KeyError, TypeError, ValueError):
            continue
        row['_frame'] = frame
        row['_seed'] = seed
        key = (str(row.get('scenario', '')).strip(),
               str(row.get('method', '')).strip(), seed)
        groups[key].append(row)
    for items in groups.values():
        items.sort(key=lambda item: item['_frame'])
    return groups


def _method_frames(groups, scenario, method):
    return sorted(((key[2], items) for key, items in groups.items()
                   if key[0] == scenario and key[1] == method),
                  key=lambda pair: pair[0])


def _pick_method(groups, scenario, preferred, candidates):
    present = {key[1] for key in groups if key[0] == scenario}
    if preferred in present:
        return preferred
    for method in candidates:
        if method in present:
            return method
    return preferred


def _summary_stats(summary, scenario, method, metric):
    row = summary.get((scenario, MAIN_WINDOWS[scenario], method, metric))
    return _row_stats(row)


def _frame_seed_means(groups, scenario, method, field, window):
    start, stop = _window_bounds(scenario, window)
    values = []
    for _, rows in _method_frames(groups, scenario, method):
        current = [_num(row.get(field)) for row in rows
                   if start <= row['_frame'] < stop]
        finite = [value for value in current if value is not None]
        if finite:
            values.append(statistics.fmean(finite))
    return _stats(values)


def _gate_rate(groups, scenario, method):
    start, stop = _main_bounds(scenario)
    values = []
    for _, rows in _method_frames(groups, scenario, method):
        current = [1.0 if _bool(row.get('gate_enabled')) else 0.0
                   for row in rows if start <= row['_frame'] < stop]
        if current:
            values.append(statistics.fmean(current))
    return _stats(values)


def _imbalance(row):
    maximum = _num(row.get('demand_max'))
    minimum = _num(row.get('demand_min'))
    if maximum is None or minimum is None:
        demand = _bs_values(row, ('station_demand_bits',
                                  'rolling_station_demand_bits'))
        if demand:
            maximum = max(demand)
            minimum = min(demand)
    if maximum is None:
        return None
    if maximum <= 0.0:
        return 0.0
    if minimum is None:
        minimum = 0.0
    return max(0.0, (maximum - minimum) / maximum)


def _imbalance_values(groups, scenario, method):
    start, stop = _main_bounds(scenario)
    values = []
    for _, rows in _method_frames(groups, scenario, method):
        for row in rows:
            if start <= row['_frame'] < stop:
                value = _imbalance(row)
                if value is not None:
                    values.append(value)
    return values


def _restoration_stats(summary, groups, scenario, method):
    row = summary.get((scenario, MAIN_WINDOWS[scenario], method,
                       'restored_given_duplicate'))
    if row is not None and _num(row.get('mean')) is not None:
        return _row_stats(row)
    start, stop = _main_bounds(scenario)
    values = []
    for _, rows in _method_frames(groups, scenario, method):
        selected = [row for row in rows
                    if start <= row['_frame'] < stop
                    and _bool(row.get('load_duplicate'))]
        if selected:
            values.append(statistics.fmean(
                1.0 if _bool(row.get('restoration_performed')) else 0.0
                for row in selected))
    return _stats(values)


def _search_effort_stats(summary, groups, scenario, method, metric):
    row = summary.get((scenario, MAIN_WINDOWS[scenario], method, metric))
    if row is not None and _num(row.get('mean')) is not None:
        return _row_stats(row)
    field = ('first_batch_unique_count' if metric == 'first_batch_unique_mean'
             else 'neighborhood_evaluations')
    return _frame_seed_means(groups, scenario, method, field,
                             MAIN_WINDOWS[scenario])


def _bs_values(row, fields):
    """Return three per-BS totals from a flat or nested JSON array.

    The physical S2 records store ``leo_users_by_bs`` as a (3, 10) array in
    some sources and as a three-element vector in others.  Nested values are
    summed over the inner dimension; flat values are already per-BS totals.
    """
    for field in fields:
        raw = _json_list(row.get(field))
        if len(raw) < 3:
            continue
        values = []
        for item in raw[:3]:
            if isinstance(item, dict):
                candidates = list(item.values())
            elif isinstance(item, (list, tuple)):
                candidates = list(item)
            else:
                candidates = [item]
            finite = [number for number in
                      (_num(candidate) for candidate in candidates)
                      if number is not None]
            values.append(sum(finite) if finite else None)
        if all(value is not None for value in values):
            return [float(value) for value in values]
    return []


def _style(ax, axis='y'):
    ax.grid(axis=axis, color='0.9', linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)


def _h_bars(ax, methods, records, colors):
    positions = list(range(len(methods)))
    ax.barh(positions, _means(records), height=0.72,
            color=colors, xerr=_errors(records), capsize=2.1,
            error_kw={'lw': 0.8})
    ax.set_yticks(positions)
    ax.set_yticklabels(methods, fontsize=7.6)
    ax.invert_yaxis()
    _style(ax, 'x')


def _v_bars(ax, positions, width, records, colors, labels=None,
            edgecolor='0.25', hatch=None):
    bars = ax.bar(positions, _means(records), width=width,
                  color=colors, yerr=_errors(records), capsize=2.0,
                  error_kw={'lw': 0.8}, edgecolor=edgecolor,
                  linewidth=0.4, hatch=hatch,
                  label=labels)
    return bars


def _save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    for suffix in ('.pdf', '.png'):
        path = FIGURES / (name + suffix)
        fig.savefig(path, dpi=300 if suffix == '.png' else None,
                    bbox_inches='tight', pad_inches=0.08)
    plt.close(fig)


def _figure_main(summary):
    methods = METHODS + ('Baseline',)
    colors = [METHOD_COLORS[method] for method in methods]
    fig, axes = plt.subplots(3, 4, figsize=(14.8, 9.4))
    for row_index, metric in enumerate(MAIN_METRICS):
        label, unit = METRIC_LABELS[metric]
        for column, scenario in enumerate(SCENARIOS):
            ax = axes[row_index, column]
            records = [_summary_stats(summary, scenario, method, metric)
                       for method in methods]
            _h_bars(ax, methods, records, colors)
            if column == 0:
                ax.set_ylabel('%s\n(%s)' % (label, unit), fontsize=8)
            else:
                ax.tick_params(axis='y', labelleft=False)
            ax.set_title('%s . %s' % (scenario, MAIN_WINDOWS[scenario]),
                         loc='left', fontsize=9)
            if row_index == 2:
                ax.set_xlabel('%s (%s)' % (label, unit), fontsize=8)
    handles = [Patch(facecolor=METHOD_COLORS[method], label=method)
               for method in methods]
    fig.legend(handles=handles, loc='upper center', ncol=7,
               frameon=False, fontsize=7.6, bbox_to_anchor=(0.5, 0.965))
    fig.suptitle('Phase 2 main-window performance: six factorial arms '
                 'and Baseline', fontsize=12, y=0.995)
    fig.text(0.5, 0.012,
             'Bars are five-seed means; error bars are two-sided 95% Student-t '
             'intervals (n=5). Main windows are full512 [0, 512) for legacy, '
             'S1 and S2, and pass_window [34, 108) for S3. Lower is better '
             'for all three metrics.',
             ha='center', fontsize=7.6)
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
    _save(fig, 'fig01_main_metrics')


def _figure_gate_imbalance(summary, frame_groups):
    del summary
    gated = _pick_method(frame_groups, 'S1', MAIN_METHOD, METHODS[3:])
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))
    ax = axes[0]
    rate_records = [_gate_rate(frame_groups, scenario, gated)
                    for scenario in SCENARIOS]
    positions = list(range(len(SCENARIOS)))
    ax.bar(positions, _means(rate_records), width=0.62,
           color=[SCENARIO_COLORS[scenario] for scenario in SCENARIOS],
           yerr=_errors(rate_records), capsize=2.2,
           error_kw={'lw': 0.8}, edgecolor='0.25', linewidth=0.5)
    for position, record in zip(positions, rate_records):
        if record.get('mean') is not None:
            ax.text(position, min(1.01, record['mean'] + 0.035),
                    '%.0f%%' % (100.0 * record['mean']),
                    ha='center', va='bottom', fontsize=7.5)
    ax.set_xticks(positions)
    ax.set_xticklabels(SCENARIOS)
    ax.set_ylim(0.0, 1.08)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_ylabel('Gate enabled rate')
    ax.set_title('(a) Gate activation in the main window', loc='left')
    _style(ax)

    ax = axes[1]
    data = [_imbalance_values(frame_groups, scenario, gated)
            for scenario in SCENARIOS]
    box = ax.boxplot(data, widths=0.55, patch_artist=True,
                     showfliers=False, manage_ticks=False,
                     medianprops={'color': '#222222', 'linewidth': 1.0},
                     whiskerprops={'linewidth': 0.8},
                     capprops={'linewidth': 0.8})
    for patch, scenario in zip(box['boxes'], SCENARIOS):
        patch.set_facecolor(SCENARIO_COLORS[scenario])
        patch.set_alpha(0.72)
    for index, values in enumerate(data, start=1):
        if values:
            ax.scatter([index], [statistics.fmean(values)], marker='D',
                       color='#111111', s=14, zorder=4,
                       label='Mean' if index == 1 else None)
    ax.set_xticks(range(1, len(SCENARIOS) + 1))
    ax.set_xticklabels(SCENARIOS)
    ax.set_ylabel('Exogenous imbalance\n(max - min) / max')
    ax.set_title('(b) Exogenous station-load imbalance', loc='left')
    ax.legend(loc='best', frameon=False, fontsize=7.5)
    _style(ax)

    fig.suptitle('Gate activation and exogenous imbalance (%s)' % gated,
                 fontsize=12)
    fig.text(0.5, 0.012,
             'Panel (a): mean of per-seed gate-enabled fractions; error bars '
             'are two-sided 95% Student-t intervals (n=5). Panel (b): '
             'per-frame distributions in the same main window; zero maximum '
             'demand is mapped to 0. One representative Gated method is shown.',
             ha='center', fontsize=7.6)
    fig.tight_layout(rect=(0, 0.11, 1, 0.94))
    _save(fig, 'fig02_gate_imbalance')


def _figure_s2_migration(frame_groups):
    gated = _pick_method(frame_groups, 'S2', MAIN_METHOD, METHODS[3:])
    start, stop = _main_bounds('S2')
    seeds = _method_frames(frame_groups, 'S2', gated)
    maps = [(seed, {row['_frame']: row for row in rows})
            for seed, rows in seeds]
    frames = list(range(start, stop))

    rolling = [[], [], []]
    gate_fraction = []
    for frame in frames:
        current = [[], [], []]
        gates = []
        for _, frame_map in maps:
            row = frame_map.get(frame)
            if row is None:
                continue
            values = _bs_values(row, ('rolling_station_demand_bits',
                                      'station_demand_bits'))
            for index in range(3):
                if index < len(values):
                    current[index].append(values[index] / 1.0e6)
            gates.append(1.0 if _bool(row.get('gate_enabled')) else 0.0)
        for index in range(3):
            rolling[index].append(
                statistics.fmean(current[index]) if current[index] else None)
        gate_fraction.append(statistics.fmean(gates) if gates else 0.0)

    fig = plt.figure(figsize=(13.0, 10.2))
    grid = fig.add_gridspec(3, 1, height_ratios=(1.0, 0.9, 1.15),
                            hspace=0.42)
    ax_load = fig.add_subplot(grid[0, 0])
    ax_gate = fig.add_subplot(grid[1, 0], sharex=ax_load)
    ax_hot = fig.add_subplot(grid[2, 0])

    load_colors = ('#3B6EA5', '#D17A22', '#2E8B57')
    for index in range(3):
        ax_load.plot(frames, rolling[index], color=load_colors[index],
                     linewidth=1.25, label='BS%d' % index)
    ax_load.set_ylabel('Rolling station load\n(Mbit per frame)')
    ax_load.set_title('(a) S2 exogenous per-station rolling load', loc='left')
    ax_load.legend(loc='upper right', bbox_to_anchor=(1.0, 0.90),
                   ncol=3, frameon=False, fontsize=8)
    _style(ax_load)

    ax_gate.step(frames, gate_fraction, where='post', color='#8C6D31',
                 linewidth=1.2, label='Seed mean')
    ax_gate.fill_between(frames, 0.0, gate_fraction, step='post',
                         color='#8C6D31', alpha=0.16)
    ax_gate.set_ylim(-0.03, 1.08)
    ax_gate.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax_gate.set_ylabel('Gate enabled\nfraction of seeds')
    ax_gate.set_title('(b) S2 gate time series', loc='left')
    _style(ax_gate)
    ax_gate.set_xlabel('Frame')

    for ax in (ax_load, ax_gate):
        for index, (phase_start, phase_stop, name) in enumerate(PHASES):
            if index % 2 == 0:
                ax.axvspan(phase_start, phase_stop, color='0.95', zorder=0)
            ax.axvline(phase_start, color='0.8', linewidth=0.6, zorder=0)
            ax.text((phase_start + phase_stop) / 2.0, 0.88, name,
                    transform=ax.get_xaxis_transform(), ha='center',
                    va='top', fontsize=7.2, color='0.35',
                    bbox={'facecolor': 'white', 'edgecolor': 'none',
                          'alpha': 0.72, 'pad': 1.0})
        ax.set_xlim(start, stop - 1)

    activity = [[0.0, 0.0, 0.0, 0.0] for _ in range(3)]
    counts = [[0, 0, 0, 0] for _ in range(3)]
    for seed, frame_map in maps:
        for column, (phase_start, phase_stop, _) in enumerate(PHASES):
            for frame in range(phase_start, phase_stop):
                row = frame_map.get(frame)
                if row is None:
                    continue
                values = _bs_values(row, ('leo_users_by_bs',
                                          'station_demand_bits',
                                          'rolling_station_demand_bits'))
                for bs in range(min(3, len(values))):
                    activity[bs][column] += values[bs]
                    counts[bs][column] += 1
    matrix = [[activity[bs][column] / counts[bs][column]
               if counts[bs][column] else 0.0
               for column in range(4)] for bs in range(3)]
    image = ax_hot.imshow(matrix, aspect='auto', cmap='YlOrRd',
                          origin='upper')
    for bs in range(3):
        for column in range(4):
            value = matrix[bs][column]
            color = 'white' if value > 0.62 * max(
                max(row) for row in matrix) else '#222222'
            ax_hot.text(column, bs, '%.1f' % value, ha='center',
                        va='center', fontsize=8, color=color)
    for column, hotspots in enumerate(HOTSPOT_BS):
        for bs in hotspots:
            ax_hot.add_patch(Rectangle((column - 0.5, bs - 0.5), 1, 1,
                                       fill=False, edgecolor='#111111',
                                       linewidth=1.8))
    ax_hot.set_xticks(range(4))
    ax_hot.set_xticklabels(['[0,128)\nBS0', '[128,256)\nBS1',
                            '[256,384)\nBS2', '[384,512)\nBS0+BS1'],
                           fontsize=8)
    ax_hot.set_yticks(range(3))
    ax_hot.set_yticklabels(['BS0', 'BS1', 'BS2'])
    ax_hot.set_title('(c) Hotspot activity by phase '
                     '(black boxes: expected hotspot)', loc='left')
    ax_hot.set_xlabel('Phase and expected hotspot')
    colorbar = fig.colorbar(image, ax=ax_hot, fraction=0.035, pad=0.015)
    colorbar.set_label('Mean optional LEO users per frame')

    fig.suptitle('S2 station migration, gate response and hotspot alignment '
                 '(%s)' % gated, fontsize=12)
    fig.text(0.5, 0.012,
             'Five-seed mean trajectory. Rolling load, gate state and LEO '
             'users are frame-level diagnostics; panels (a) and (b) shade the '
             'four migration phases. Hotspot boxes mark the prescribed '
             '[0,128) BS0, [128,256) BS1, [256,384) BS2 and [384,512) '
             'BS0+BS1 phases. Rolling load is converted from bits to Mbit.',
             ha='center', fontsize=7.6)
    fig.subplots_adjust(left=0.09, right=0.95, top=0.94, bottom=0.08)
    _save(fig, 'fig03_s2_migration')


def _figure_s3_windows(summary):
    methods = METHODS + ('Baseline',)
    colors = [METHOD_COLORS[method] for method in methods]
    windows = ('pass_early', 'pass_late')
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 6.8))
    for row_index, window in enumerate(windows):
        for column, metric in enumerate(MAIN_METRICS):
            ax = axes[row_index, column]
            records = []
            for method in methods:
                row = summary.get(('S3', window, method, metric))
                records.append(_row_stats(row))
            _h_bars(ax, methods, records, colors)
            if column == 0:
                ax.set_ylabel('%s\n(%s)' % METRIC_LABELS[metric],
                              fontsize=8)
            else:
                ax.tick_params(axis='y', labelleft=False)
            start, stop = _window_bounds('S3', window)
            label, unit = METRIC_LABELS[metric]
            ax.set_title('%s (%s)\n%s [%d, %d)' %
                         (label, unit, window, start, stop),
                         loc='left', fontsize=9)
            if row_index == 1:
                ax.set_xlabel('%s (%s)' % (label, unit), fontsize=8)
    handles = [Patch(facecolor=METHOD_COLORS[method], label=method)
               for method in methods]
    fig.legend(handles=handles, loc='upper center', ncol=7,
               frameon=False, fontsize=7.6, bbox_to_anchor=(0.5, 0.97))
    fig.suptitle('S3 early-pass and late-pass performance', fontsize=12,
                 y=0.995)
    fig.text(0.5, 0.012,
             'S3 pass_early [34, 50) and pass_late [50, 108). Bars are '
             'five-seed means; error bars are two-sided 95% Student-t '
             'intervals (n=5). Lower is better.',
             ha='center', fontsize=7.6)
    fig.tight_layout(rect=(0, 0.07, 1, 0.90))
    _save(fig, 'fig04_s3_pass_windows')


def _figure_bias_restoration(summary, frame_groups):
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2))
    positions = []
    data = []
    colors = []
    seed_medians = []
    for scenario_index, scenario in enumerate(SCENARIOS):
        start, stop = _main_bounds(scenario)
        for method_index, method in enumerate(ADAPTIVE):
            position = scenario_index * 2.8 + method_index
            positions.append(position)
            values = []
            per_seed = []
            for _, rows in _method_frames(frame_groups, scenario, method):
                current = [_num(row.get('historical_median_bias'))
                           for row in rows if start <= row['_frame'] < stop]
                finite = [value for value in current if value is not None]
                values.extend(finite)
                if finite:
                    per_seed.append(statistics.median(finite))
            data.append(values)
            colors.append(METHOD_COLORS[method])
            seed_medians.append(per_seed)

    ax = axes[0]
    box = ax.boxplot(data, positions=positions, widths=0.78,
                     patch_artist=True, showfliers=False,
                     manage_ticks=False,
                     medianprops={'color': '#222222', 'linewidth': 1.0},
                     whiskerprops={'linewidth': 0.8},
                     capprops={'linewidth': 0.8})
    for patch, color in zip(box['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.72)
    for position, medians in zip(positions, seed_medians):
        if medians:
            ax.scatter([position] * len(medians), medians, marker='o',
                       s=10, color='#111111', alpha=0.7, zorder=4)
    ax.axhline(0.0, color='0.35', linewidth=0.8)
    centers = [index * 2.8 + 0.5 for index in range(len(SCENARIOS))]
    ax.set_xticks(centers)
    ax.set_xticklabels(SCENARIOS)
    ax.set_ylabel('Historical median bias\n(users per frame)')
    ax.set_title('(a) Historical median bias', loc='left')
    ax.set_xlim(positions[0] - 0.8, positions[-1] + 0.8)
    ax.legend(handles=[Patch(facecolor=METHOD_COLORS[method], alpha=0.72,
                             label=method) for method in ADAPTIVE],
              loc='upper center', bbox_to_anchor=(0.5, -0.16), ncol=2,
              frameon=False, fontsize=7.5)
    _style(ax)

    ax = axes[1]
    width = 0.34
    per_method = {}
    for method_index, method in enumerate(ADAPTIVE):
        records = [_restoration_stats(summary, frame_groups, scenario, method)
                   for scenario in SCENARIOS]
        offsets = [center + (method_index - 0.5) * width for center in centers]
        per_method[method] = (records, offsets)

    finite = [record for records, _ in per_method.values()
              for record in records if record.get('mean') is not None]
    if finite:
        lows = [record['ci95_low'] if record.get('ci95_low') is not None
                else record['mean'] for record in finite]
        highs = [record['ci95_high'] if record.get('ci95_high') is not None
                 else record['mean'] for record in finite]
        data_low = max(0.0, min(lows))
        data_high = min(1.0, max(highs))
        span = max(data_high - data_low, 0.01)
        lower = max(0.0, data_low - 0.10 * span)
        upper = min(1.05, data_high + max(0.25 * span, 0.01))
        if upper - lower < 0.02:
            upper = lower + 0.02
    else:
        lower, upper = 0.0, 0.02
    label_offset = 0.03 * (upper - lower)
    for method in ADAPTIVE:
        records, offsets = per_method[method]
        drawn_offsets, drawn_records = [], []
        for offset, record in zip(offsets, records):
            if record.get('mean') is None:
                continue
            drawn_offsets.append(offset)
            drawn_records.append(record)
        if drawn_records:
            ax.bar(drawn_offsets, [record['mean'] for record in drawn_records],
                   width=width, color=METHOD_COLORS[method],
                   yerr=_errors(drawn_records), capsize=2.0,
                   error_kw={'lw': 0.8}, edgecolor='0.25', linewidth=0.4,
                   label=method)
        for offset, record in zip(offsets, records):
            mean = record.get('mean')
            if mean is None:
                ax.text(offset, lower + 0.04 * (upper - lower), 'N/A',
                        ha='center', va='bottom', fontsize=7,
                        color='0.45')
            else:
                text = ('%.2f%%' if mean < 0.01 else '%.1f%%') % (100.0 * mean)
                ax.text(offset, mean + label_offset, text,
                        ha='center', va='bottom', fontsize=7)
    ax.set_xticks(centers)
    ax.set_xticklabels(SCENARIOS)
    ax.set_xlim(positions[0] - 0.8, positions[-1] + 0.8)
    ax.set_ylim(min(0.0, lower), upper)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_ylabel('Restoration rate given duplicate')
    ax.set_title('(b) Actual restoration when load is duplicated', loc='left')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.16), ncol=2,
              frameon=False, fontsize=7.5)
    _style(ax)

    fig.suptitle('Historical median bias and duplicate restoration for the '
                 'two adaptive methods', fontsize=12)
    fig.text(0.5, 0.012,
             'Bias uses prior valid errors. Bars show mean restoration rates '
             'conditional on duplicates with 95% t intervals across seeds. '
             'N/A means no duplicates.',
             ha='center', fontsize=7.6)
    fig.tight_layout(rect=(0, 0.20, 1, 0.94))
    _save(fig, 'fig05_bias_restoration')


def _figure_search_effort(summary, frame_groups):
    metrics = ('first_batch_unique_mean', 'neighborhood_evaluations_mean')
    ylabels = ('Unique first-batch\ncandidates per frame',
               'Neighbourhood\nevaluations per frame')
    fig, axes = plt.subplots(2, 4, figsize=(13.8, 7.4), sharey='row')
    positions = list(range(len(METHODS)))
    colors = [METHOD_COLORS[method] for method in METHODS]
    for row_index, metric in enumerate(metrics):
        for column, scenario in enumerate(SCENARIOS):
            ax = axes[row_index, column]
            records = [_search_effort_stats(summary, frame_groups, scenario,
                                            method, metric)
                       for method in METHODS]
            _v_bars(ax, positions, 0.72, records, colors)
            if column == 0:
                ax.set_ylabel(ylabels[row_index], fontsize=8)
            else:
                ax.tick_params(axis='y', labelleft=False)
            ax.set_title('%s . %s' % (scenario, MAIN_WINDOWS[scenario]),
                         loc='left', fontsize=9)
            ax.set_xticks(positions)
            ax.set_xticklabels([ABBREVIATIONS[method] for method in METHODS],
                               fontsize=7.0)
            ax.set_ylim(bottom=0.0)
            _style(ax)
    handles = [Patch(facecolor=METHOD_COLORS[method],
                     label='%s = %s' % (ABBREVIATIONS[method], method))
               for method in METHODS]
    fig.legend(handles=handles, loc='upper center', ncol=3,
               frameon=False, fontsize=7.2, bbox_to_anchor=(0.5, 0.95))
    fig.suptitle('Search effort: first-batch uniqueness and neighbourhood '
                 'evaluations', fontsize=12, y=0.995)
    fig.text(0.5, 0.012,
             'Six formal groups; bars are five-seed means with two-sided 95% '
             'Student-t intervals (n=5). The first round and the '
             'neighbourhood re-allocation share a total 16-candidate budget; '
             'neighbourhood counts exclude the first round. Counts are not a '
             'timing measure and do not imply a speedup.',
             ha='center', fontsize=7.6)
    fig.tight_layout(rect=(0, 0.10, 1, 0.90))
    _save(fig, 'fig06_search_effort')


def _figure_effect_forest(effects):
    fig, axes = plt.subplots(len(EFFECTS), len(MAIN_METRICS),
                             figsize=(12.8, 12.6), sharex='col',
                             sharey=True)
    y_positions = list(range(len(SCENARIOS)))
    for row_index, effect in enumerate(EFFECTS):
        for column, metric in enumerate(MAIN_METRICS):
            ax = axes[row_index, column]
            for scenario_index, scenario in enumerate(SCENARIOS):
                row = effects.get((scenario, MAIN_WINDOWS[scenario],
                                   effect, metric))
                record = _row_stats(row)
                mean = record.get('mean')
                if mean is None:
                    continue
                low = record.get('ci95_low')
                high = record.get('ci95_high')
                left = mean - low if low is not None else 0.0
                right = high - mean if high is not None else 0.0
                ax.errorbar([mean], [scenario_index],
                            xerr=[[max(0.0, left)], [max(0.0, right)]],
                            fmt='o', markersize=4.5, capsize=2.2,
                            color=SCENARIO_COLORS[scenario], linewidth=0.9)
            ax.axvline(0.0, color='0.35', linewidth=0.8)
            ax.set_yticks(y_positions)
            ax.set_ylim(len(SCENARIOS) - 0.5, -0.5)
            _style(ax, 'x')
            if column == 0:
                ax.set_yticklabels(SCENARIOS, fontsize=8)
                ax.set_ylabel(EFFECT_LABELS[effect], fontsize=8)
            else:
                ax.tick_params(axis='y', labelleft=False)
            if row_index == 0:
                ax.set_title('%s (%s)' % METRIC_LABELS[metric],
                             loc='left', fontsize=9)
            if row_index == len(EFFECTS) - 1:
                ax.set_xlabel('%s (%s)' % METRIC_LABELS[metric], fontsize=8)
    fig.suptitle('Five factorial effects on the three main metrics',
                 fontsize=12, y=0.995)
    fig.text(0.5, 0.008,
             'Per-seed contrasts, five-seed means with two-sided 95% Student t '
             'intervals. Negative values indicate lower costs.',
             ha='center', fontsize=6.8)
    fig.tight_layout(rect=(0, 0.085, 1, 0.975))
    _save(fig, 'fig07_effect_forest')


def _figure_external_differences(paired):
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.9))
    offsets = {'Baseline': -0.17, 'C_trueDPP_b16': 0.17}
    colors = {'Baseline': METHOD_COLORS['Baseline'],
              'C_trueDPP_b16': METHOD_COLORS['C_trueDPP_b16']}
    for column, metric in enumerate(MAIN_METRICS):
        ax = axes[column]
        positions = list(range(len(SCENARIOS)))
        for rhs in COMPARATORS:
            xs, means, errors = [], [], []
            for scenario_index, scenario in enumerate(SCENARIOS):
                record = _paired_stats(paired, scenario, MAIN_METHOD,
                                       rhs, metric)
                if record.get('mean') is None:
                    continue
                xs.append(scenario_index + offsets[rhs])
                means.append(record['mean'])
                errors.append((max(0.0, record['mean'] - record['ci95_low'])
                               if record.get('ci95_low') is not None else 0.0,
                               max(0.0, record['ci95_high'] - record['mean'])
                               if record.get('ci95_high') is not None else 0.0))
            if xs:
                lower = [item[0] for item in errors]
                upper = [item[1] for item in errors]
                ax.errorbar(xs, means, yerr=[lower, upper], fmt='o',
                            markersize=5.0, capsize=2.4, linewidth=0.9,
                            color=colors[rhs], label=rhs)
        if _paired_stats(paired, 'legacy', MAIN_METHOD,
                         'C_trueDPP_b16', metric).get('mean') is None:
            ax.text(0.17, 0.0, 'n/a', ha='center', va='center',
                    fontsize=7.5, color='0.45', rotation=90)
        ax.axhline(0.0, color='0.35', linewidth=0.9)
        ax.set_xticks(positions)
        ax.set_xticklabels(SCENARIOS)
        ax.set_xlim(-0.55, len(SCENARIOS) - 0.45)
        ax.set_ylabel('%s - comparator (%s)' % (MAIN_METHOD,
                                                METRIC_LABELS[metric][1]),
                      fontsize=8)
        ax.set_title('%s (%s)' % METRIC_LABELS[metric], loc='left')
        ax.legend(loc='best', frameon=False, fontsize=7.5)
        _style(ax)
    fig.suptitle('Gated_AdaptiveBudget paired differences from Baseline and '
                 'C_trueDPP_b16', fontsize=12)
    fig.text(0.5, 0.012,
             'Each point is the paired seed difference '
             'Gated_AdaptiveBudget minus the comparator; negative values '
             'favour Gated_AdaptiveBudget for all three lower-is-better '
             'metrics. Error bars are two-sided 95% Student-t intervals '
             '(n=5). Legacy has no matched P0 reference, so its '
             'C_trueDPP_b16 difference is not available.',
             ha='center', fontsize=7.6)
    fig.tight_layout(rect=(0, 0.12, 1, 0.93))
    _save(fig, 'fig08_adaptive_vs_external')


def _figure_tradeoff(summary):
    methods = METHODS + ('Baseline',)
    points = defaultdict(list)
    energies = []
    for scenario in SCENARIOS:
        for method in methods:
            records = [_summary_stats(summary, scenario, method, metric)
                       for metric in MAIN_METRICS]
            if any(record.get('mean') is None for record in records):
                continue
            delay, backlog, energy = [record['mean'] for record in records]
            points[scenario].append((method, delay, backlog, energy))
            energies.append(energy)
    if not energies:
        _fail('no finite main-window records for the trade-off figure')
    energy_min, energy_max = min(energies), max(energies)
    if math.isclose(energy_min, energy_max):
        energy_max = energy_min + 1.0
    norm = Normalize(vmin=energy_min, vmax=energy_max)
    cmap = plt.get_cmap('viridis')
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 9.2))
    for index, scenario in enumerate(SCENARIOS):
        ax = axes[index // 2, index % 2]
        for method, delay, backlog, energy in points[scenario]:
            ax.scatter([delay], [backlog], c=[energy], cmap=cmap, norm=norm,
                       marker=METHOD_MARKERS[method], s=62,
                       edgecolors='#222222', linewidths=0.55, zorder=3)
            ax.annotate(ABBREVIATIONS[method], (delay, backlog),
                        xytext=(3, 3), textcoords='offset points',
                        fontsize=6.2, color='#222222')
        ax.set_xlabel('Delay penalty (s per task)')
        ax.set_ylabel('Backlog (Mbit)')
        ax.set_title('%s . %s' % (scenario, MAIN_WINDOWS[scenario]),
                     loc='left')
        ax.text(0.02, 0.03, 'lower-left is better', transform=ax.transAxes,
                fontsize=7, color='0.45')
        _style(ax)
        _style(ax, 'x')
    handles = [Line2D([0], [0], marker=METHOD_MARKERS[method], color='none',
                      markerfacecolor='0.78', markeredgecolor='#222222',
                      markersize=6,
                      label='%s (%s)' % (method, ABBREVIATIONS[method]))
               for method in methods]
    fig.legend(handles=handles, loc='lower center', ncol=4, frameon=False,
               fontsize=7.4, bbox_to_anchor=(0.44, 0.03))
    colorbar_axis = fig.add_axes([0.91, 0.19, 0.016, 0.63])
    scalar = ScalarMappable(norm=norm, cmap=cmap)
    scalar.set_array([])
    colorbar = fig.colorbar(scalar, cax=colorbar_axis)
    colorbar.set_label('BS energy (J per BS per frame)')
    fig.suptitle('Delay, backlog and energy trade-off in the main windows',
                 fontsize=12)
    fig.text(0.5, 0.008,
             'Each point is a five-seed main-window mean. Marker shape '
             'identifies the method; colour identifies BS energy (viridis: '
             'dark low, yellow high). Delay and backlog are lower-is-better. '
             'The legend pairs each method name with its two-letter code.',
             ha='center', fontsize=7.2)
    fig.subplots_adjust(left=0.075, right=0.89, top=0.92, bottom=0.18,
                        wspace=0.26, hspace=0.34)
    _save(fig, 'fig09_latency_backlog_energy_tradeoff')


def _figure_latency(latency):
    def component_mean(method, component):
        row = latency.get((method, component))
        return _num(row.get('mean_ms')) if row else None

    values = {}
    totals = {}
    for method in LATENCY_METHODS:
        direct = {
            component: component_mean(method, component)
            for component in ('dnn_forward_ms', 'gate_ms', 'budget_ms',
                              'score_batch_ms', 'training_ms', 'commit_ms')
        }
        candidate = component_mean(method, 'candidate_generation_ms')
        gate = direct['gate_ms'] or 0.0
        budget = direct['budget_ms'] or 0.0
        if candidate is None:
            candidate = gate + budget
        other_candidate = max(0.0, candidate - gate - budget)
        leaves = [
            direct['dnn_forward_ms'] if direct['dnn_forward_ms'] is not None else 0.0,
            gate,
            budget,
            other_candidate,
            direct['score_batch_ms'] if direct['score_batch_ms'] is not None else 0.0,
            direct['training_ms'] if direct['training_ms'] is not None else 0.0,
            direct['commit_ms'] if direct['commit_ms'] is not None else 0.0,
        ]
        frame_total = component_mean(method, 'frame_elapsed_ms')
        if frame_total is None:
            if not any(value > 0.0 for value in leaves):
                continue
            frame_total = sum(leaves)
        values[method] = leaves
        totals[method] = frame_total

    methods = sorted(totals, key=lambda method: totals[method], reverse=True)
    if not methods:
        _fail('no finite latency rows for the eight-method breakdown')
    y_positions = list(range(len(methods)))
    fig, ax = plt.subplots(figsize=(12.0, 6.4))
    left = [0.0] * len(methods)
    any_residual = False
    for leaf_index, (_component, label, color) in enumerate(LATENCY_LEAVES):
        heights = [values[method][leaf_index] for method in methods]
        ax.barh(y_positions, heights, left=left, height=0.68,
                color=color, edgecolor='white', linewidth=0.5, label=label)
        left = [a + b for a, b in zip(left, heights)]
    residuals = []
    for method in methods:
        residual = totals[method] - sum(values[method])
        residuals.append(residual if residual > 1.0e-9 else 0.0)
        any_residual = any_residual or residual > 1.0e-9
    if any_residual:
        ax.barh(y_positions, residuals, left=left, height=0.68,
                color=LATENCY_RESIDUAL[1], edgecolor='white', linewidth=0.5,
                label=LATENCY_RESIDUAL[0])
        left = [a + b for a, b in zip(left, residuals)]
    ax.scatter([totals[method] for method in methods], y_positions,
               marker='|', s=180, color='#111111', linewidths=1.4,
               zorder=5, label='frame_elapsed_ms total')
    for y, method in zip(y_positions, methods):
        ax.text(totals[method] + 0.015 * max(totals.values()), y,
                '%.0f ms' % totals[method], va='center', ha='left',
                fontsize=7.2)
    ax.set_yticks(y_positions)
    tick_labels = []
    for method in methods:
        gate_us = component_mean(method, 'gate_ms')
        budget_us = component_mean(method, 'budget_ms')
        gate_text = 'N/A' if gate_us is None else '%.1f' % (1000.0 * gate_us)
        budget_text = ('N/A' if budget_us is None
                       else '%.1f' % (1000.0 * budget_us))
        tick_labels.append('%s\nmean gate=%s μs, mean budget=%s μs' %
                           (method, gate_text, budget_text))
    ax.set_yticklabels(tick_labels, fontsize=7.2)
    ax.invert_yaxis()
    ax.set_xlabel('Serial wall-clock time per frame (ms)')
    ax.set_xlim(0.0, 1.15 * max(list(totals.values()) + left))
    _style(ax, 'x')
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center',
               bbox_to_anchor=(0.5, 0.065), ncol=4, frameon=False,
               fontsize=7.4)
    fig.suptitle('Serial per-frame computation breakdown for eight methods',
                 fontsize=12)
    fig.text(0.5, 0.01,
             'S1, seed 42, frames [64, 96). Gate and budget are included once '
             'within candidate generation. Markers show mean frame totals.',
             ha='center', fontsize=7.2)
    fig.subplots_adjust(left=0.23, right=0.98, top=0.90, bottom=0.31)
    _save(fig, 'fig10_serial_latency_breakdown')


def main():
    summary_rows = _read_table(
        'summary.csv',
        ('scenario', 'window', 'method', 'metric', 'mean',
         'ci95_low', 'ci95_high'))
    effect_rows = _read_table(
        'effects.csv',
        ('scenario', 'window', 'effect', 'metric', 'mean',
         'ci95_low', 'ci95_high'))
    paired_rows = _read_table(
        'paired.csv',
        ('scenario', 'window', 'lhs', 'rhs', 'metric', 'mean',
         'ci95_low', 'ci95_high'))
    frame_rows = _read_table(
        'frame_diagnostics.csv',
        ('scenario', 'seed', 'method', 'frame', 'gate_enabled',
         'demand_max', 'demand_min', 'load_duplicate',
         'restoration_performed', 'historical_median_bias',
         'first_batch_unique_count', 'neighborhood_evaluations',
         'station_demand_bits', 'rolling_station_demand_bits',
         'leo_users_by_bs'))
    latency_rows = _read_table(
        'latency_profile.csv',
        ('method', 'component', 'mean_ms'))

    summary = _summary_index(summary_rows)
    effects = _effect_index(effect_rows)
    paired = _paired_index(paired_rows)
    latency = _latency_index(latency_rows)
    frame_groups = _frame_groups(frame_rows)
    del frame_rows

    _figure_main(summary)
    _figure_gate_imbalance(summary, frame_groups)
    _figure_s2_migration(frame_groups)
    _figure_s3_windows(summary)
    _figure_bias_restoration(summary, frame_groups)
    _figure_search_effort(summary, frame_groups)
    _figure_effect_forest(effects)
    _figure_external_differences(paired)
    _figure_tradeoff(summary)
    _figure_latency(latency)
    print('wrote 10 PDF and 10 300-dpi PNG figures to %s' % FIGURES)


if __name__ == '__main__':
    main()
