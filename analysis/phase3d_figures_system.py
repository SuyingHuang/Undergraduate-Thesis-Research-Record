"""Render Phase 3D closed-loop figures with python -m analysis.phase3d_figures_system."""
from __future__ import annotations

import argparse
import csv
import os
from itertools import product
from math import isclose, isfinite, sqrt
from pathlib import Path
from statistics import fmean, stdev
from tempfile import TemporaryDirectory

import numpy as np

from analysis.phase3a_figures import METRICS, _caption, _figure, _index, _interval, _legend, _number, _save
from analysis.phase3b_figures import STAT, _estimate
from analysis.phase3c_figures_system import _forest_axis
from analysis.phase3d_inputs import C, FACTOR, METHODS, N, OUT, SCENARIOS, binding, means, windows
from analysis.phase3d_statistics import PRIMARY, T_CRITICAL, holm, signflip


NAMES = dict(zip(METHODS, (
    'Legacy True-DPP Block Scan', 'Block Scan with Station Rotation', 'Interleaved Scan',
    'Interleaved Scan with Station Rotation', 'Interleaved Scan with Station and User Rotation',
    'Neural Baseline', 'Gated Duplicate Removal', 'MultiScale Global Ranking (K0)',
    'Uniform Station Quotas (K0)', 'Pressure-Based Station Quotas (K0)',
    'Learned Station Quotas (K0)', 'Global Ranking (K4)', 'Uniform Station Quotas (K4)',
    'Pressure-Based Station Quotas (K4)', 'Learned Station Quotas (K4)',
), strict=True))
IDS = {method: f'{kind}{i}' for kind, group in (('C', C), ('N', N)) for i, method in enumerate(group)}
STYLES = dict(zip(METHODS, (
    ('#222d39', 'o'), ('#7363a3', 's'), ('#a06b00', '^'), ('#127b71', 'D'), ('#a63e63', 'v'),
    ('#636975', 'X'), ('#547087', 'P'), ('#0072b2', 'o'), ('#ba5500', '^'), ('#8653a3', 's'),
    ('#00865f', 'D'), ('#0072b2', 'v'), ('#ba5500', '<'), ('#8653a3', '>'), ('#00865f', 'p'),
), strict=True))
SYSTEM_METRICS = {**METRICS, 'exposure_gap': ('Station exposure gap', 'coverage fraction')}
STATIC, DYNAMIC = SCENARIOS[:5], SCENARIOS[5:]
WARM = ('dynamic', 'warm')
WARM_SCOPE = 'Dynamic warm frames [128, 512). B0–B2 receive equal weight within each environment.'
MODEL_CI = 'n = 5 model seeds, each averaging environments r and r+5. Bars show two-sided 95% Student t intervals (df = 4).'
TEACHER_CI = 'Teacher estimates use n = 10 environment replicates with two-sided 95% Student t intervals (df = 9).'
REP_FIELDS = tuple(f'rep_{r}' for r in range(10))
MODEL_FIELDS = tuple(f'model_{binding(r)["model_seed"]}' for r in range(5))
INFERENCE = (*STAT, 'std', 'n_replicates', *REP_FIELDS, *MODEL_FIELDS)
PAIR_FIELDS = ('wins', 'ties', 'losses', 'relative_pct', 'p_raw', 'p_signflip')
SENSITIVITY = tuple(f'sensitivity_{field}' for field in (*STAT, 'std'))
ALLOCATION = ('Global ranking', 'Uniform station quotas', 'Pressure-based station quotas', 'Learned station quotas')
CONTRASTS = ((3, 1), (3, 2), (3, 0), (1, 0), (2, 0))
COUNT_LEVELS = ('K0', 'K4')
PROFILE = ('A0', 'A2', 'A4')
TIMING_WINDOWS = {'early': (64, 96), 'warm': (288, 320)}
ELAPSED = 'frame_elapsed_ms'
PROFILE_STATS = ('mean_ms', 'p50_ms', 'p95_ms', 'p99_ms', 'max_ms', 'le_150_rate')
SCOPES = {(s, w): (start, stop) for s in SCENARIOS for w, start, stop in windows(s)}
SCOPES[WARM] = SCOPES[DYNAMIC[0], 'warm']


def _label(method):
    return f'{IDS[method]}  {NAMES[method]}'


def _table(filename, keys, fields, expected, *, exact=False):
    path = OUT / filename
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.reader(stream)
        header = next(reader, [])
        missing = set((*keys, *fields)).difference(header)
        if missing or len(set(header)) != len(header) or '' in header:
            raise ValueError(f'{path}: invalid header, missing columns {sorted(missing)}')
        positions = [header.index(key) for key in keys]

        def selected():
            for row in reader:
                if len(row) != len(header):
                    raise ValueError(f'{path}:{reader.line_num}: row width differs from header')
                key = tuple(row[pos] for pos in positions)
                if key in expected:
                    yield dict(zip(header, row))
                elif exact:
                    raise ValueError(f'{path}:{reader.line_num}: unexpected key {key}')

        rows = _index(path, keys, selected())
    return rows


def _require_keys(filename, rows, expected):
    if missing := expected.difference(rows):
        raise ValueError(f'{filename}: {len(missing)} required rows missing, first key {min(missing)}')


def _value(row, field, where):
    try:
        value = _number(row[field])
        if isfinite(value):
            return value
    except ValueError as exc:
        raise ValueError(f'{where}: invalid numeric value for {field}: {row[field]!r}') from exc
    raise ValueError(f'{where}: missing numeric value for {field}')


def _validate_stats(row, where, teacher):
    reps = [_value(row, field, where) for field in REP_FIELDS]
    models = [_value(row, field, where) for field in MODEL_FIELDS]
    for model, left, right in zip(models, reps[:5], reps[5:], strict=True):
        if not isclose(model, (left + right) / 2, rel_tol=1e-10, abs_tol=1e-12):
            raise ValueError(f'{where}: r and r+5 do not reproduce the model seed mean')
    if _value(row, 'n_replicates', where) != len(reps):
        raise ValueError(f'{where}: n_replicates disagrees with the available environments')
    sample_groups = ((reps, ''), (models, 'sensitivity_')) if teacher else ((models, ''),)
    for samples, prefix in sample_groups:
        n = len(samples)
        mean, std = fmean(samples), stdev(samples)
        radius = T_CRITICAL[n] * std / sqrt(n)
        expected = dict(n=n, mean=mean, std=std, ci95_low=mean - radius, ci95_high=mean + radius)
        for field, value in expected.items():
            column = prefix + field
            if not isclose(_value(row, column, where), value, rel_tol=1e-9, abs_tol=1e-12):
                raise ValueError(f'{where}: {column} disagrees with the {n} statistical units')
    return reps if teacher else models


def _context(scenario, window, metric, *, teacher):
    start, stop = SCOPES[scenario, window]
    return dict(study='closed_loop', frame_start=start, frame_stop_exclusive=stop,
                source_scenarios=','.join(DYNAMIC) if scenario == 'dynamic' else scenario,
                metric_label=SYSTEM_METRICS[metric][0], unit=SYSTEM_METRICS[metric][1],
                sample_unit='environment replicate' if teacher else 'model seed',
                ci_method='two-sided 95% Student t', df=9 if teacher else 4)


def _summary():
    name = 'summary.csv'
    keys = ('scenario', 'window', 'method', 'metric')
    factorial = {(s, 'warm', method, 'delay_s') for s, method in product((*DYNAMIC, 'dynamic'), FACTOR)}
    static = {(s, 'full512', method, m) for s, method, m in product(STATIC, METHODS, METRICS)}
    rows = _table(name, keys, (*INFERENCE, *SENSITIVITY), factorial | static)
    _require_keys(name, rows, factorial | static)
    ratios = {s: means(s, 0)[0].max() / means(s, 0)[0].min() for s in STATIC}
    for key, row in rows.items():
        scenario, window, method, metric = key
        teacher = method in C
        _validate_stats(row, f'{name} {key}', teacher)
        row.update(_context(scenario, window, metric, teacher=teacher), source_csv=name,
                   method_id=IDS[method], method_name=NAMES[method])
        if key in static:
            row['nominal_load_ratio'] = ratios[scenario]
    for method in FACTOR:
        pooled = rows[(*WARM, method, 'delay_s')]
        for field in REP_FIELDS:
            expected = fmean(float(rows[s, 'warm', method, 'delay_s'][field]) for s in DYNAMIC)
            if not isclose(float(pooled[field]), expected, rel_tol=1e-10, abs_tol=1e-12):
                raise ValueError(f'{name}: pooled warm delay disagrees with B0–B2 for {method}/{field}')
    return rows, ratios


def _allocation_rows():
    name = 'paired.csv'
    keys = ('scenario', 'window', 'lhs', 'rhs', 'metric')
    allocation = {(*WARM, FACTOR[4 * k + lhs], FACTOR[4 * k + rhs], metric)
                  for k, (lhs, rhs), metric in product(range(2), CONTRASTS, METRICS)}
    inverse = {(s, w, rhs, lhs, m) for s, w, lhs, rhs, m in allocation}
    paired = _table(name, keys, (*INFERENCE, *PAIR_FIELDS), allocation | inverse | set(PRIMARY))
    _require_keys(name, paired, set(PRIMARY))
    rows = {}
    for key in sorted(allocation):
        scenario, window, lhs, rhs, metric = key
        reverse = (scenario, window, rhs, lhs, metric)
        if (key in paired) + (reverse in paired) != 1:
            raise ValueError(f'{name}: expected one orientation of {key}')
        source_key = key if key in paired else reverse
        source = paired[source_key]
        _validate_stats(source, f'{name} {source_key}', teacher=False)
        row = dict(source, lhs=lhs, rhs=rhs, source_lhs=source['lhs'], source_rhs=source['rhs'],
                   source_relative_pct=source['relative_pct'])
        del row['relative_pct']
        if source_key != key:
            for field in ('mean', *REP_FIELDS, *MODEL_FIELDS):
                row[field] = str(-float(source[field]))
            row.update(ci95_low=str(-float(source['ci95_high'])), ci95_high=str(-float(source['ci95_low'])),
                       wins=source['losses'], losses=source['wins'])
        comparison = f'P{PRIMARY.index(key) + 1}' if key in PRIMARY else 'exploratory'
        row.update(_context(scenario, window, metric, teacher=False), source_csv=name,
                   comparison=comparison, count_level=COUNT_LEVELS[FACTOR.index(lhs) // 4],
                   lhs_id=IDS[lhs], lhs_name=NAMES[lhs], rhs_id=IDS[rhs], rhs_name=NAMES[rhs])
        rows[key] = row
    return rows, paired


def _primary_rows(paired):
    name = 'primary_comparisons.csv'
    keys = ('scenario', 'window', 'lhs', 'rhs', 'metric')
    rows = _table(name, keys, ('comparison', *INFERENCE, *PAIR_FIELDS, 'p_holm', 'reject_holm',
                              *SENSITIVITY, 'sensitivity_p_raw', 'sensitivity_p_signflip'), set(PRIMARY), exact=True)
    _require_keys(name, rows, set(PRIMARY))
    adjusted = holm(_value(rows[key], 'p_raw', f'{name} {key}') for key in PRIMARY)
    for i, (key, holm_p) in enumerate(zip(PRIMARY, adjusted, strict=True), 1):
        scenario, window, lhs, rhs, metric = key
        row, where = rows[key], f'{name} P{i} {key}'
        teacher = lhs in C and rhs in C
        samples = _validate_stats(row, where, teacher)
        p_raw, p_holm, p_flip = (_value(row, field, where) for field in ('p_raw', 'p_holm', 'p_signflip'))
        if (row['comparison'] != f'P{i}' or not 0 <= p_raw <= 1 or not isclose(p_holm, holm_p)
                or p_flip != signflip(samples) or _value(row, 'reject_holm', where) != (p_holm <= .05)):
            raise ValueError(f'{where}: inconsistent primary test, Holm decision or exact sign-flip p-value')
        if any(row[field] != paired[key][field] for field in (*INFERENCE, *PAIR_FIELDS)):
            raise ValueError(f'{where}: disagrees with paired.csv')
        row.update(_context(scenario, window, metric, teacher=teacher), source_csv=name,
                   lhs_id=IDS[lhs], lhs_name=NAMES[lhs], rhs_id=IDS[rhs], rhs_name=NAMES[rhs],
                   holm_alpha=.05, signflip_assignments=2 ** len(samples))
    return rows


def _cost_rows():
    timing_name, profile_name, science_name = 'latency_frames.csv', 'latency_profile.csv', 'frame_metrics.csv'
    groups = tuple(product(PROFILE, TIMING_WINDOWS, METHODS))
    frames = {(s, '0', method, str(frame)) for s, window, method in groups
              for frame in range(*TIMING_WINDOWS[window])}
    keys = ('scenario', 'replicate_id', 'method', 'frame')
    identity = {'protocol_scenario': 'S1', **{key: str(value) for key, value in binding(0).items()}}
    timing = _table(timing_name, keys, ('window', ELAPSED, *identity), frames, exact=True)
    formal = _table(science_name, keys, ('delay_s', *identity), frames)
    for filename, table in ((timing_name, timing), (science_name, formal)):
        _require_keys(filename, table, frames)
        for key, row in table.items():
            if any(row[field] != value for field, value in identity.items()):
                raise ValueError(f'{filename}: incorrect r0 binding for {key}')
    profile_keys = {(s, window, method, 'all', ELAPSED) for s, window, method in groups}
    profile = _table(profile_name, ('scenario', 'window', 'method', 'subset', 'component'),
                     (*identity, 'n', *PROFILE_STATS), profile_keys)
    _require_keys(profile_name, profile, profile_keys)

    rows = {}
    for s, window, method in groups:
        start, stop = TIMING_WINDOWS[window]
        selected = [(s, '0', method, str(frame)) for frame in range(start, stop)]
        elapsed, delay = [], []
        for key in selected:
            elapsed.append(_value(timing[key], ELAPSED, f'{timing_name} {key}'))
            delay.append(_value(formal[key], 'delay_s', f'{science_name} {key}'))
            if timing[key]['window'] != window or elapsed[-1] <= 0 or delay[-1] < 0:
                raise ValueError(f'{timing_name} / {science_name}: invalid timing window or values for {key}')
        profile_key = (s, window, method, 'all', ELAPSED)
        source = profile[profile_key]
        where = f'{profile_name} {profile_key}'
        if any(source[field] != value for field, value in identity.items()):
            raise ValueError(f'{where}: incorrect r0 binding')
        p50, p95, p99 = np.percentile(elapsed, (50, 95, 99))
        stats = dict(n=stop - start, mean_ms=fmean(elapsed), p50_ms=p50, p95_ms=p95, p99_ms=p99,
                     max_ms=max(elapsed), le_150_rate=fmean(value <= 150 for value in elapsed))
        if any(not isclose(_value(source, field, where), value, rel_tol=1e-9, abs_tol=1e-12)
               for field, value in stats.items()):
            raise ValueError(f'{where}: profile statistics disagree with {timing_name}')
        rows[s, window, method] = dict(
            scenario=s, window=window, method=method, method_name=NAMES[method], method_id=IDS[method],
            **identity, frame_start=start, frame_stop_exclusive=stop, sample_unit='matched frame',
            study='closed_loop', deployment_runs=1, ci_method='descriptive, no interval',
            timing_component=ELAPSED, timing_subset='all', timing_unit='ms per frame',
            quality_metric='delay_s', quality_unit='s per task', mean_delay_s=fmean(delay), **stats,
            timing_source_csv=timing_name, profile_source_csv=profile_name, quality_source_csv=science_name,
        )
    return rows


def _neural_grid(summary):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    fig, axes = _figure('Closed-loop delay by optional user count and allocation', 2, 4,
                        (15, 6.9), left=.08, right=.985, top=.82, bottom=.20, wspace=.17, hspace=.56)
    scenarios = (*DYNAMIC, 'dynamic')
    for i, (ax, method) in enumerate(zip(axes.flat, FACTOR, strict=True)):
        if i:
            ax.sharey(axes[0, 0])
        ax.axvspan(2.62, 3.38, color='#eaf0f5', zorder=0)
        for x, s in enumerate(scenarios):
            color, marker = STYLES[method]
            _estimate(ax, x, summary[s, 'warm', method, 'delay_s'], color, marker if s != 'dynamic' else 'D')
        ax.set(title=_label(method), xlim=(-.45, 3.45), xticks=range(4), xticklabels=(*DYNAMIC, 'Pooled'))
        ax.tick_params(labelleft=i % 4 == 0)
        if i % 4 == 0:
            ax.set_ylabel(f'{COUNT_LEVELS[i // 4]}\nDelay penalty (s per task)')
    _legend(fig, [Line2D([], [], color='#253449', marker='o'), Patch(facecolor='#eaf0f5')],
            ['Mean and 95% interval', 'Pooled B0–B2 estimate'], 2)
    _caption(fig, f'Source summary.csv. {WARM_SCOPE}', MODEL_CI,
             'K0 uses the forecast optional count. K4 targets four optional users, limited by eligibility.')
    return fig


def _allocation_figure(rows):
    from matplotlib.lines import Line2D

    fig, axes = _figure('Closed-loop allocation contrasts at the same count setting', 1, 3,
                        (15.4, 5.6), left=.26, top=.80, bottom=.26, wspace=.28)
    labels = []
    for lhs, rhs in CONTRASTS:
        ids = '   '.join(f'{IDS[FACTOR[offset + lhs]]} − {IDS[FACTOR[offset + rhs]]}' for offset in (0, 4))
        labels.append(f'{ALLOCATION[lhs]}\n− {ALLOCATION[rhs]}\n{ids}')
    styles = (('#0072b2', 'o'), ('#b64800', 'D'))
    for j, (metric, (label, unit)) in enumerate(METRICS.items()):
        ax = axes[0, j]
        for k, (color, marker) in enumerate(styles):
            for i, (lhs, rhs) in enumerate(CONTRASTS):
                row = rows[(*WARM, FACTOR[k * 4 + lhs], FACTOR[k * 4 + rhs], metric)]
                _estimate(ax, i + (-.15, .15)[k], row, color, marker, horizontal=True)
        _forest_axis(ax, labels, show_labels=j == 0, zero=True)
        ax.set(title=label, xlabel=f'Paired difference ({unit})')
    _legend(fig, [Line2D([], [], color=color, marker=marker) for color, marker in styles],
            ['K0 · forecast optional count (N2–N5)', 'K4 · up to four optional users (N6–N9)'], 2)
    _caption(fig, f'Source paired.csv. {WARM_SCOPE}', MODEL_CI,
             'The first three K4 delay contrasts are P3, P4 and P5. Other contrasts are exploratory.',
             'Pairing subtracts the reference from the named allocation within each environment. Negative values favor the named allocation.')
    return fig


def _static_figure(summary, ratios):
    fig, axes = _figure('Closed-loop performance across static workloads', 3, 3,
                        (15.3, 10.8), left=.09, top=.76, bottom=.15, wspace=.18, hspace=.27)
    groups = (C, N[:6], N[6:])
    headings = ('True-DPP teachers', 'Neural references and K0', 'Neural K4')
    x = np.arange(len(STATIC))
    for i, (metric, (label, unit)) in enumerate(METRICS.items()):
        for j, (heading, methods) in enumerate(zip(headings, groups, strict=True)):
            ax = axes[i, j]
            if j:
                ax.sharey(axes[i, 0])
            for k, method in enumerate(methods):
                color, marker = STYLES[method]
                rows = [summary[s, 'full512', method, metric] for s in STATIC]
                positions = x + .065 * (k - (len(methods) - 1) / 2)
                ax.plot(positions, [float(row['mean']) for row in rows], color=color, marker=marker,
                        markersize=4, linewidth=.9, label=_label(method))
                for pos, row in zip(positions, rows, strict=True):
                    _interval(ax, pos, float(row['ci95_low']), float(row['ci95_high']), color)
            ax.set(xticks=x, xticklabels=[f'{s}\n{ratios[s]:g}' for s in STATIC], xlim=(-.35, 4.35))
            ax.tick_params(labelleft=j == 0, labelbottom=i == 2)
            if j == 0:
                ax.set_ylabel(f'{label}\n({unit})')
            if i == 0:
                ax.legend(loc='lower center', bbox_to_anchor=(.5, 1.04), title=heading,
                          fontsize=8.5, title_fontsize=9, frameon=False)
            if i == 2:
                ax.set_xlabel('Nominal station workload ratio (max / min)')
    _caption(fig, 'Source summary.csv. Full windows [0, 512). Points are offset slightly for legibility.',
             TEACHER_CI, MODEL_CI)
    return fig


def _primary_figure(rows):
    from matplotlib.lines import Line2D

    fig, axes = _figure('Prespecified closed-loop comparisons', 2, 1, (15.4, 8.1))
    layout = ((.72, .12, PRIMARY[:1]), (.22, .34, PRIMARY[1:]))
    for ax, (bottom, height, comparisons) in zip(axes[:, 0], layout, strict=True):
        ax.set_position((.36, bottom, .36, height))
        stats = fig.add_axes((.735, bottom, .25, height), sharey=ax)
        stats.set_axis_off()
        columns = (.13, .49, .85)
        for x, heading in zip(columns, ('Raw t p', 'Holm p', 'Exact sign-flip p'), strict=True):
            stats.text(x, 1.04, heading, transform=stats.transAxes, ha='center', fontsize=9, weight='semibold')
        labels = []
        for y, key in enumerate(comparisons):
            row = rows[key]
            _, _, lhs, rhs, _ = key
            teacher = lhs in C
            color = '#156e68' if teacher else '#155c96'
            fields = REP_FIELDS if teacher else MODEL_FIELDS
            labels.append(f'{row["comparison"]}  {_label(lhs)}\n− {_label(rhs)}')
            ax.scatter([float(row[field]) for field in fields], y + np.linspace(.12, .32, len(fields)),
                       color=color, alpha=.55, s=11, zorder=3)
            mean, low, high = (float(row[field]) for field in ('mean', 'ci95_low', 'ci95_high'))
            _interval(ax, y, low, high, color, horizontal=True)
            ax.plot(mean, y, 'D', color=color, markersize=5)
            for x, field in zip(columns, ('p_raw', 'p_holm', 'p_signflip'), strict=True):
                stats.text(x, y, f'{float(row[field]):.4g}', transform=stats.get_yaxis_transform(),
                           ha='center', va='center', fontsize=9)
        _forest_axis(ax, labels, zero=True)
        ax.set_xlabel('Exposure-gap difference (coverage fraction)' if len(comparisons) == 1
                      else 'Delay-penalty difference (s per task)')
    specs = (('#156e68', 'o', 'Environment differences'), ('#155c96', 'o', 'Model-seed differences'),
             ('#253449', 'D', 'Mean and two-sided 95% Student t interval'))
    _legend(fig, [Line2D([], [], color=color, marker=marker, linestyle='None') for color, marker, _ in specs],
            [label for _, _, label in specs], 3)
    _caption(fig, 'Source primary_comparisons.csv. P1 uses A0 warm frames [128, 512) and the gap between highest and lowest station coverage.',
             'P2–P5 use dynamic warm frames [128, 512), averaging B0–B2 equally within each environment.',
             'P1–P2 use 10 paired environments (df = 9), and P3–P5 use 5 paired model-seed means (df = 4, r with r+5).',
             'Intervals are pointwise. Negative differences favor the left method. Holm adjusts five two-sided paired t tests at α = 0.05.',
             'Exact two-sided sign-flip p-values enumerate 1,024 assignments for P1–P2 and 32 for P3–P5.')
    return fig


def _cost_figure(rows):
    from matplotlib.lines import Line2D

    fig, axes = _figure('Serial frame time and closed-loop delay penalty', 2, 3,
                        (15.4, 8.3), left=.09, top=.73, bottom=.18, wspace=.22, hspace=.48)
    for i, (window, (start, stop)) in enumerate(TIMING_WINDOWS.items()):
        for j, scenario in enumerate(PROFILE):
            ax = axes[i, j]
            if i or j:
                ax.sharex(axes[0, 0])
                ax.sharey(axes[0, 0])
            ax.set_xscale('log')
            for method in METHODS:
                row = rows[scenario, window, method]
                color, marker = STYLES[method]
                ax.scatter(row['mean_ms'], row['mean_delay_s'], s=32, color=color, marker=marker, alpha=.85)
            ax.set_title(f'{scenario} · {window.capitalize()} [{start}, {stop})')
            ax.tick_params(labelleft=j == 0, labelbottom=i == 1)
            if i == 1:
                ax.set_xlabel('Mean end-to-end frame time (ms, log scale)')
            if j == 0:
                ax.set_ylabel('Mean delay penalty (s per task)')
    handles = [Line2D([], [], color=color, marker=marker, linestyle='None', markersize=5)
               for color, marker in STYLES.values()]
    _legend(fig, handles, [_label(method) for method in METHODS], 3, y=.935)
    _caption(fig, 'Sources latency_frames.csv, latency_profile.csv and frame_metrics.csv. Each point averages the same 32 frames for replicate 0.',
             'Timing comes from a single serial deployment measurement per scenario and method. Delay comes from the matching formal closed-loop frames.',
             'The profile uses a dedicated CPU core and synchronizes CUDA for the neural methods.')
    return fig


def _write_csv(path, rows):
    fields = tuple(dict.fromkeys(field for row in rows for field in row))
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    summary, ratios = _summary()
    allocation, paired = _allocation_rows()
    primary = _primary_rows(paired)
    costs = _cost_rows()
    figures = (
        ('07_phase3d_neural_count_allocation', _neural_grid, (summary,),
         [summary[s, 'warm', method, 'delay_s'] for method, s in product(FACTOR, (*DYNAMIC, 'dynamic'))]),
        ('08_phase3d_fixed_count_allocation_contrasts', _allocation_figure, (allocation,), list(allocation.values())),
        ('09_phase3d_static_workload_profiles', _static_figure, (summary, ratios),
         [summary[s, 'full512', method, metric] for s, method, metric in product(STATIC, METHODS, METRICS)]),
        ('20_phase3d_primary_comparisons', _primary_figure, (primary,), [primary[key] for key in PRIMARY]),
        ('21_phase3d_serial_cost_and_quality', _cost_figure, (costs,), list(costs.values())),
    )
    directory = OUT / 'figures'
    if directory.is_symlink():
        raise ValueError(f'Figure directory is a symlink: {directory}')
    directory.mkdir(exist_ok=True)
    names = [f'{stem}.{ext}' for stem, *_ in figures for ext in ('pdf', 'png', 'csv')]
    for name in names:
        path = directory / name
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise ValueError(f'Invalid figure destination: {path}')
    previous = os.environ.get('MPLCONFIGDIR')
    with TemporaryDirectory(prefix='.phase3d-system-', dir=directory) as staging:
        os.environ['MPLCONFIGDIR'] = staging
        try:
            import matplotlib

            matplotlib.use('Agg')
            with matplotlib.rc_context({'pdf.fonttype': 42, 'font.size': 9}):
                for stem, render, args, rows in figures:
                    _save(render(*args), Path(staging), stem)
                    _write_csv(Path(staging) / f'{stem}.csv', rows)
        finally:
            if previous is None:
                os.environ.pop('MPLCONFIGDIR', None)
            else:
                os.environ['MPLCONFIGDIR'] = previous
        for name in names:
            (Path(staging) / name).replace(directory / name)
    print(f'Wrote five PDF, 300 dpi PNG and source CSV sets to {directory}')


if __name__ == '__main__':
    main()
