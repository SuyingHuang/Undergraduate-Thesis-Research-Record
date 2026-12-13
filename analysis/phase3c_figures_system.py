"""Render Phase 3C system figures with ``python -B -m analysis.phase3c_figures_system``.

The plotted estimates and intervals come from the formal CSVs in OUT. The
statistics pipeline does the environment pairing and averages r with r+5.
"""
from __future__ import annotations

import csv
import os
from itertools import product
from tempfile import TemporaryDirectory

import numpy as np

from analysis.phase3a_figures import METRICS, _caption, _figure, _index, _legend, _number, _save, _stats
from analysis.phase3b_figures import COLORS as PHASE3B_COLORS, STAT, _estimate
from analysis.phase3c_inputs import METHODS, OUT, SCENARIOS, binding, means, windows


DYNAMIC = 'dynamic'
WARM = (DYNAMIC, 'warm')
STATIC = SCENARIOS[:5]
WINDOWS = {
    'cold64': 'Cold start', 'transition64': 'Transition', 'warm': 'Warm',
    'second_half': 'Second half',
}
EFFECTS = ('A', 'B', 'C', 'AB', 'AC', 'BC', 'ABC')
PRIMARY = ((9, 8), (10, 8), (9, 7), (9, 3), (14, 12))
P_FIELDS = ('p_raw', 'p_holm', 'p_signflip')
SEEDS = tuple(dict.fromkeys(binding(r)['model_seed'] for r in range(10)))
MODEL_FIELDS = tuple(f'model_{seed}' for seed in SEEDS)
PROFILES = ((8, 9, 10, 11), (12, 14, 7, 3, 4))
COLORS = {
    3: PHASE3B_COLORS['Gated_DropDuplicate'], 4: PHASE3B_COLORS['C_trueDPP_b16'],
    7: '#424956', 8: PHASE3B_COLORS['Station_K0'], 9: '#0072b2', 10: '#886400',
    11: '#006961', 12: PHASE3B_COLORS['Station_QSum'], 14: '#4358a7',
}
MARKERS = {3: 'v', 4: 'D', 7: 'X', 8: 'o', 9: 's', 10: '^', 11: 'P', 12: 'o', 14: 'p'}
MODEL_COLORS = ('#0072b2', '#b94800', '#00865f', '#8653a3', '#9a6900')
INTERVAL = ('Means weight up to 5 models equally (2 equally weighted environments per model, 10 total). '
            'Bars show two-sided 95% Student t intervals (df = 4, n = 5).')
WARM_SCOPE = 'Dynamic warm window [128, 512), with B0–B2 weighted equally within each environment.'


def _table(name, keys, fields, expected, *, required=True):
    path = OUT / name
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        header = reader.fieldnames or []
        missing = set((*keys, *fields)).difference(header)
        if missing or len(set(header)) != len(header) or '' in header:
            raise ValueError(f'{path}: invalid header, missing columns {sorted(missing)}')
        rows = _index(path, keys, (row for row in reader
                                  if tuple(row[field] for field in keys) in expected))
    if any(None in row or None in row.values() for row in rows.values()):
        raise ValueError(f'{path}: selected row width differs from the header')
    if required and (missing := expected.difference(rows)):
        raise ValueError(f'{path}: {len(missing)} missing rows, first key {min(missing)}')
    return rows


def _effects():
    factorial = 'factorial_effects.csv'
    interactions = 'interaction_effects.csv'
    keys = ('scenario', 'window', 'effect', 'metric')
    expected = {(*WARM, effect, metric) for effect, metric in product(EFFECTS, METRICS)}
    rows = _table(factorial, keys, STAT, expected, required=False)
    source = factorial
    if (OUT / interactions).is_file():
        higher_order = {key for key in expected if len(key[2]) > 1}
        extra = _table(interactions, keys, STAT, higher_order, required=False)
        for key in rows.keys() & extra.keys():
            if not np.allclose(_stats(rows[key]), _stats(extra[key]), rtol=1e-10, atol=1e-12,
                               equal_nan=True):
                raise ValueError(f'{factorial} and {interactions} disagree for {key}')
        if expected.difference(rows) & extra.keys():
            source += f' and {interactions}'
        rows = extra | rows
    if missing := expected.difference(rows):
        raise ValueError(f'{source}: missing factorial effects, first key {min(missing)}')
    return rows, source


def _method_label(i):
    return f'M{i}  {METHODS[i]}'


def _layout(title, rows, cols, size, **kwargs):
    # Reserve physical space for ticks, axis labels and the figure note.
    return _figure(title, rows, cols, size, bottom=1.65 / size[1], **kwargs)


def _forest_axis(ax, labels, *, show_labels=True, zero=False):
    ax.set_yticks(range(len(labels)), labels if show_labels else [''] * len(labels), fontsize=9)
    ax.set_ylim(len(labels) - .5, -.5)
    if zero:
        ax.axvline(0, color='#69717c', linewidth=.8, zorder=1)


def _factorial(rows, source):
    fig, axes = _layout('Factorial effects in the dynamic warm window', 1, 3,
                        (12.8, 5.8), left=.10, wspace=.32)
    for j, (metric, (label, unit)) in enumerate(METRICS.items()):
        ax = axes[0, j]
        for y, effect in enumerate(EFFECTS):
            color = ('#0072b2', '#8653a3', '#a33762')[len(effect) - 1]
            _estimate(ax, y, rows[(*WARM, effect, metric)], color, 'o', horizontal=True)
        _forest_axis(ax, EFFECTS, show_labels=j == 0, zero=True)
        ax.set(title=label, xlabel=f'Effect ({unit})')
    _caption(fig, f'Source {source}. {WARM_SCOPE}',
             'A changes K0 to KQ. B changes Live features to Anchor features. C changes Fixed to self-distillation (SD).',
             'Within each environment, effects are high minus low and successive differences of contrasts. Other factors receive equal weight.',
             INTERVAL)
    return fig


def _warm(summary):
    fig, axes = _layout('System performance in the dynamic warm window', 1, 3,
                        (13.2, 8.2), left=.285, wspace=.29)
    labels = [_method_label(i) for i in range(len(METHODS))]
    for j, (metric, (label, unit)) in enumerate(METRICS.items()):
        ax = axes[0, j]
        for i, method in enumerate(METHODS):
            _estimate(ax, i, summary[(*WARM, method, metric)], COLORS.get(i, '#84909d'),
                      MARKERS.get(i, 'o'), horizontal=True)
        ax.axhline(7.5, color='#acb3bd', linewidth=.8)
        _forest_axis(ax, labels, show_labels=j == 0)
        ax.set(title=label, xlabel=unit)
    _caption(fig, f'Source summary.csv. {WARM_SCOPE}', INTERVAL)
    return fig


def _profiles(summary, groups, ticks, title, note):
    fig, axes = _layout(title, 3, 2, (12.3, 9.8), top=.83, left=.125, hspace=.25, wspace=.14)
    x = np.arange(len(groups))
    for i, (metric, (label, unit)) in enumerate(METRICS.items()):
        axes[i, 1].sharey(axes[i, 0])
        axes[i, 0].set_ylabel(f'{label}\n({unit})')
        for j, methods in enumerate(PROFILES):
            ax = axes[i, j]
            for order, method in enumerate(methods):
                series = [summary[(*group, METHODS[method], metric)] for group in groups]
                color, marker = COLORS[method], MARKERS[method]
                positions = x + .08 * (order - (len(methods) - 1) / 2)
                ax.plot(positions, [_number(row['mean']) for row in series], color=color,
                        marker=marker, markersize=4, linewidth=1.1, label=_method_label(method))
                for pos, row in zip(positions, series):
                    _estimate(ax, pos, row, color, marker)
            ax.set_xticks(x, ticks)
            ax.tick_params(labelbottom=i == len(METRICS) - 1, labelleft=j == 0)
            ax.margins(x=.06, y=.14)
            if i == 0:
                ax.legend(loc='lower center', bbox_to_anchor=(.5, 1.035), ncol=2,
                          fontsize=8, frameon=False)
    _caption(fig, f'Source summary.csv. {note}', INTERVAL)
    return fig


def _dynamic_profiles(summary):
    spans = {window: (lo, hi) for window, lo, hi in windows('B0')}
    ticks = [f'{label}\n[{spans[window][0]}, {spans[window][1]})' for window, label in WINDOWS.items()]
    return _profiles(summary, tuple(product((DYNAMIC,), WINDOWS)), ticks,
                     'System performance across dynamic frame windows',
                     'B0–B2 receive equal weight within each environment. The Warm window includes the Second half.')


def _static_profiles(summary):
    nominal = [means(scenario, 0)[0] for scenario in STATIC]
    ticks = [f'{scenario}\n{work.max() / work.min():g}' for scenario, work in zip(STATIC, nominal)]
    return _profiles(summary, tuple(product(STATIC, ('full512',))), ticks,
                     'System performance across static workload scenarios A0–A4',
                     'Frames [0, 512). Tick values are highest / lowest configured station means.')


def _primary_key(i, lhs, rhs):
    return (*WARM, f'P{i}', METHODS[lhs], METHODS[rhs], 'delay_s')


def _primary(results):
    from matplotlib.lines import Line2D

    fig, axes = _layout('Prespecified paired delay-penalty comparisons', 1, 1,
                        (14.4, 6.35), top=.79, left=.34, right=.715)
    ax = axes[0, 0]
    box = ax.get_position()
    p_ax = fig.add_axes((.73, box.y0, .25, box.height), sharey=ax)
    p_ax.set_axis_off()
    columns = (.15, .5, .85)
    for x, field in zip(columns, P_FIELDS):
        p_ax.text(x, 1.035, field, ha='center', va='bottom', transform=p_ax.transAxes, weight='semibold')
    labels = []
    for i, (lhs, rhs) in enumerate(PRIMARY, 1):
        row = results[_primary_key(i, lhs, rhs)]
        labels.append(f'P{i}  {_method_label(lhs)} − {_method_label(rhs)}')
        y = i - 1
        for j, (field, color) in enumerate(zip(MODEL_FIELDS, MODEL_COLORS)):
            ax.plot(_number(row[field]), y + .10 + j * .08, 'o', color=color, markersize=3.4)
        _estimate(ax, y, row, '#182c41', 'D', horizontal=True)
        for x, field in zip(columns, P_FIELDS):
            value = _number(row[field])
            p_ax.text(x, y, f'{value:.5g}' if np.isfinite(value) else '—', ha='center', va='center',
                      transform=p_ax.get_yaxis_transform())
    _forest_axis(ax, labels, zero=True)
    ax.set_xlabel('Paired delay-penalty difference (s per task)')
    handles = [Line2D([], [], marker='D', color='#182c41'),
               *(Line2D([], [], marker='o', color=color, linestyle='None') for color in MODEL_COLORS)]
    _legend(fig, handles, ['Mean and 95% CI', *(f'Model seed {seed}' for seed in SEEDS)], 6)
    _caption(fig, f'Source primary_comparisons.csv. {WARM_SCOPE}',
             'Differences are left minus right within the same environment. Negative values favor the left-hand method.',
             INTERVAL,
             'Raw p uses a two-sided Student t test. Holm adjusts the five tests. The two-sided exact sign-flip test includes ties among all 32 assignments.')
    return fig


def main():
    groups = (*product((DYNAMIC,), WINDOWS), *product(STATIC, ('full512',)))
    profile_methods = tuple(METHODS[i] for panel in PROFILES for i in panel)
    expected = {(*group, method, metric) for group, method, metric in product(groups, METHODS, METRICS)
                if group == WARM or method in profile_methods}
    summary = _table('summary.csv', ('scenario', 'window', 'method', 'metric'), STAT, expected)
    effects, source = _effects()
    primary = _table('primary_comparisons.csv', ('scenario', 'window', 'comparison', 'lhs', 'rhs', 'metric'),
                     (*STAT, *MODEL_FIELDS, *P_FIELDS),
                     {_primary_key(i, *pair) for i, pair in enumerate(PRIMARY, 1)})
    figures = (
        ('07_phase3c_factorial_effects', _factorial, (effects, source)),
        ('08_phase3c_dynamic_warm_metrics', _warm, (summary,)),
        ('09_phase3c_dynamic_window_profiles', _dynamic_profiles, (summary,)),
        ('10_phase3c_static_profiles', _static_profiles, (summary,)),
        ('16_phase3c_primary_comparisons', _primary, (primary,)),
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
