"""Render Phase 3D teacher figures 01–06 with python -m analysis.phase3d_figures_teacher."""
from __future__ import annotations

import argparse
import json
import os
from itertools import permutations, product
from math import isfinite, sqrt
from pathlib import Path
from statistics import fmean, median, pstdev, stdev
from tempfile import TemporaryDirectory

import numpy as np
from scipy.special import stdtrit

from analysis.phase3a_figures import (
    METRICS, REPLICATES, STATIONS as STATION_COLORS, _caption, _figure,
    _interval, _legend, _number, _save,
)
from analysis.phase3b_figures import COLORS as LEGACY_COLORS, _axis_legend
from analysis.phase3c_figures_dynamic import _rows, _write_csv
from analysis.phase3d_inputs import C, OUT, binding, exact_frame, windows


SCENARIO, WINDOW = 'A0', 'warm'
START, STOP = next((start, stop) for name, start, stop in windows(SCENARIO) if name == WINDOW)
N_FRAMES = STOP - START
STATIONS, USERS = range(3), range(10)
BINDINGS = tuple(map(binding, REPLICATES))
N_ENV = len(BINDINGS)
T_CRITICAL = float(stdtrit(N_ENV - 1, .975))
T_INTERVAL = f'Two-sided 95% Student t interval for {N_ENV} complete environments (df = {N_ENV - 1})'
SCOPE = f'S1 / {SCENARIO} warm, frames [{START}, {STOP})'
NAMES = (
    'True-DPP, fixed station blocks',
    'True-DPP, rotating station blocks',
    'True-DPP, fixed station interleaving',
    'True-DPP, rotating station interleaving',
    'True-DPP, interleaving with station and user rotation',
)
COLORS = (LEGACY_COLORS[C[0]], '#0072b2', '#00865f', '#8653a3', '#9a6900')
MARKERS = ('o', 's', '^', 'D', 'P')
USER_CSV = 'teacher_users.csv'
STATION_CSV = 'teacher_exposure.csv'
REPLICATE_CSV = 'per_replicate.csv'
SENSITIVITY_CSV = 'teacher_order_sensitivity.csv'
PERMUTATIONS = tuple(permutations(STATIONS))
MODES = {'block': 0, 'interleave': 2}
COUNT_PANELS = (
    ('visited_user_frames_per_frame', 'Distinct users visited', 'Users per frame', 'v'),
    ('accepted_flips_per_frame', 'Accepted flips', 'Flips per frame', 'a'),
    ('satellite_users_per_frame', 'Final LEO assignment', 'Users per frame', 'sat_users_total'),
)


def _method(i):
    return dict(method_id=f'C{i}', method=C[i], method_name=NAMES[i])


def _label(i):
    return f'C{i} · {NAMES[i]}'


def _scope():
    return dict(scenario=SCENARIO, protocol_scenario='S1', window=WINDOW,
                window_start=START, window_stop=STOP)


def _require(condition, where, message):
    if not condition:
        raise ValueError(f'{where}: {message}')


def _identity(row, r, where):
    _require(r in REPLICATES, where, 'invalid replicate ID')
    _require(all(int(row[field]) == value for field, value in BINDINGS[r].items() if field in row)
             and row.get('protocol_scenario', 'S1') == 'S1', where, 'incorrect input identity')


def _complete(rows, expected, name):
    if missing := expected.difference(rows):
        raise ValueError(f'{name}: {len(missing)} missing rows for {SCOPE}, first key {min(missing)}')


def _window_table(name, dimensions, fields):
    expected = set(product(C, REPLICATES, *dimensions.values()))
    columns = ('scenario', 'window', 'window_start', 'window_stop', 'method', 'replicate_id')
    result = {}
    for row in _rows(OUT / name, (*columns, *dimensions, *fields)):
        if (row['scenario'], row['window']) != (SCENARIO, WINDOW) or row['method'] not in C:
            continue
        r = int(row['replicate_id'])
        key = (row['method'], r, *(int(row[field]) for field in dimensions))
        where = f'{name} {key}'
        _require(key in expected and key not in result, where, 'unexpected or duplicate key')
        _identity(row, r, where)
        _require((int(row['window_start']), int(row['window_stop'])) == (START, STOP),
                 where, 'incorrect warm-window bounds')
        result[key] = {field: _number(row[field]) for field in fields}
    _complete(result, expected, name)
    return result


def _ratio(row, field, numerator, denominator, where):
    count, total = row[numerator], row[denominator]
    _require(isfinite(count) and isfinite(total) and count.is_integer() and total.is_integer()
             and 0 <= count <= total, where, f'invalid {numerator}/{denominator}')
    ratio = count / total if total else np.nan
    _require(np.isclose(row[field], ratio, rtol=1e-10, atol=1e-12, equal_nan=True),
             where, f'{field} differs from {numerator}/{denominator}')
    return ratio


def _estimate(values, *, interval=True):
    sample = [value for value in values if isfinite(value)]
    n = len(sample)
    mean = fmean(sample) if n else np.nan
    half = T_CRITICAL * stdev(sample) / sqrt(n) if interval and n == N_ENV else np.nan
    return dict(sampling_unit='environment', n_environments=n, mean=mean,
                ci95_low=mean - half, ci95_high=mean + half,
                interval_method=T_INTERVAL if interval else 'None (descriptive mean)',
                **{f'rep_{r}': value for r, value in zip(REPLICATES, values, strict=True)})


def _plans():
    from analysis.phase3d_teacher import order
    from analysis.v2_milestone3_policy import BUDGET

    t = 5
    valid = [list(USERS) for _ in STATIONS]
    records = []
    for i, method in enumerate(C):
        stations, offsets, plan = order(method, t, valid)
        _require(sorted(plan) == list(product(STATIONS, USERS)), method, 'invalid schematic plan')
        for step, (s, u) in enumerate(plan, 1):
            status = 'scored' if step < BUDGET else 'budget cutoff' if step == BUDGET else 'unreached'
            records.append(dict(source_algorithm='analysis.phase3d_teacher.order', **_method(i),
                                frame=t, available_users_per_station=len(USERS),
                                sampling_unit='constructed state', n_states=1, interval_method='None',
                                evaluation_budget=BUDGET, initial_evaluations=1,
                                station_order=json.dumps(stations), user_offsets=json.dumps(offsets),
                                station=s, user=u, flip_position=step, status=status,
                                evaluation_number=step + 1 if status == 'scored' else None))
    return records


def _closed_loop_data():
    users = _window_table(USER_CSV, {'station': STATIONS, 'user': USERS},
                          ('coverage', 'eligible_frames', 'visits', 'accepts'))
    stations = _window_table(STATION_CSV, {'station': STATIONS},
                             ('coverage', 'n', 'v', 'a', 'sat_users_total', 'sat_users_mean'))
    outcomes = _window_table(REPLICATE_CSV, {}, ('exposure_gap', 'delay_s'))
    for key, row in users.items():
        where = f'{USER_CSV} {key}'
        _ratio(row, 'coverage', 'visits', 'eligible_frames', where)
        _require(row['eligible_frames'] <= N_FRAMES and row['accepts'].is_integer() and row['accepts'] >= 0,
                 where, 'invalid eligible-frame or accepted-flip count')
    for key, row in stations.items():
        where = f'{STATION_CSV} {key}'
        _ratio(row, 'coverage', 'v', 'n', where)
        for field, user_field in (('n', 'eligible_frames'), ('v', 'visits'), ('a', 'accepts')):
            _require(row[field] == sum(users[(*key, u)][user_field] for u in USERS),
                     where, f'{field} differs from {USER_CSV} totals')
        total = row['sat_users_total']
        _require(total.is_integer() and 0 <= total <= len(USERS) * N_FRAMES
                 and np.isclose(row['sat_users_mean'], total / N_FRAMES),
                 where, 'invalid final LEO user counts')
    for key, row in outcomes.items():
        coverage = [stations[(*key, s)]['coverage'] for s in STATIONS]
        gap = max(coverage) - min(coverage) if all(map(isfinite, coverage)) else np.nan
        _require(np.isclose(row['exposure_gap'], gap, rtol=1e-10, atol=1e-12, equal_nan=True),
                 f'{REPLICATE_CSV} {key}', f'exposure_gap differs from {STATION_CSV}')
        _require(isfinite(row['delay_s']) and row['delay_s'] >= 0,
                 f'{REPLICATE_CSV} {key}', 'missing or invalid task delay penalty')

    heat, coverage, counts, tradeoff = [], [], [], []
    for i, method in enumerate(C):
        context = dict(**_scope(), **_method(i))
        for s, u in product(STATIONS, USERS):
            env = [users[method, r, s, u] for r in REPLICATES]
            heat.append(dict(source_csv=USER_CSV, source_fields='visits/eligible_frames',
                             **context, station=s, user=u, unit='percent',
                             visits_by_rep=json.dumps([int(row['visits']) for row in env]),
                             eligible_frames_by_rep=json.dumps([int(row['eligible_frames']) for row in env]),
                             **_estimate([100 * row['coverage'] for row in env], interval=False)))
        for s in STATIONS:
            env = [stations[method, r, s] for r in REPLICATES]
            coverage.append(dict(source_csv=STATION_CSV, source_fields='v/n', **context,
                                 station=s, unit='percent',
                                 **_estimate([100 * row['coverage'] for row in env])))
            for metric, _, unit, field in COUNT_PANELS:
                counts.append(dict(source_csv=STATION_CSV, source_fields=field, **context,
                                   station=s, metric=metric, unit=unit.lower(),
                                   **_estimate([row[field] / N_FRAMES for row in env])))
        # Use identical environment support for both coordinates of each point.
        env = [outcomes[method, r] for r in REPLICATES]
        for field, unit, scale in (('exposure_gap', 'percentage points', 100),
                                   ('delay_s', METRICS['delay_s'][1], 1)):
            tradeoff.append(dict(source_csv=REPLICATE_CSV, source_fields=field, **context,
                                 metric=field, unit=unit, **_estimate([
                                     scale * row[field] if isfinite(row['exposure_gap']) else np.nan
                                     for row in env])))
    return heat, coverage, counts, tradeoff


def _sensitivity_data():
    fields = ('scenario', 'replicate_id', 'frame', 'mode', 'permutation', 'score')
    expected = set(product(MODES, REPLICATES, PERMUTATIONS))
    scores = {}
    for row in _rows(OUT / SENSITIVITY_CSV, fields):
        if row['scenario'] != SCENARIO:
            continue
        r, mode = int(row['replicate_id']), row['mode']
        where = f'{SENSITIVITY_CSV} ({SCENARIO}, {r}, {mode}, {row["permutation"]})'
        perm = json.loads(row['permutation'])
        _require(isinstance(perm, list) and all(type(s) is int for s in perm), where, 'invalid permutation')
        key = (mode, r, tuple(perm))
        _require(key in expected and key not in scores, where, 'unexpected or duplicate key')
        _identity(row, r, where)
        _require(int(row['frame']) == exact_frame(SCENARIO, r) and START <= int(row['frame']) < STOP,
                 where, 'incorrect exact warm frame')
        score = _number(row['score'])
        _require(isfinite(score), where, 'missing or invalid true-DPP score')
        scores[key] = score
    _complete(scores, expected, SENSITIVITY_CSV)

    records = []
    for mode, r in product(MODES, REPLICATES):
        raw = [scores[mode, r, perm] for perm in PERMUTATIONS]
        score_range, score_sd = max(raw) - min(raw), pstdev(raw)
        for perm, score in zip(PERMUTATIONS, raw, strict=True):
            records.append(dict(source_csv=SENSITIVITY_CSV, source_field='score', **_scope(),
                                **_method(MODES[mode]), mother_method=C[0], mode=mode,
                                **BINDINGS[r], frame=exact_frame(SCENARIO, r),
                                permutation=json.dumps(perm), reference_permutation=json.dumps(PERMUTATIONS[0]),
                                score=score, reference_score=raw[0], score_delta=score - raw[0],
                                score_range=score_range, score_population_sd=score_sd,
                                unit='true-DPP objective units', sampling_unit='one state per environment',
                                n_environments=N_ENV,
                                n_permutations_per_state=len(PERMUTATIONS), interval_method='None (descriptive)'))
    medians = {(mode, json.dumps(perm)): median(scores[mode, r, perm] - scores[mode, r, PERMUTATIONS[0]]
                                               for r in REPLICATES)
               for mode, perm in product(MODES, PERMUTATIONS)}
    for row in records:
        row['median_score_delta'] = medians[row['mode'], row['permutation']]
    return records


def _schematic(records):
    from matplotlib.lines import Line2D

    budget = records[0]['evaluation_budget']
    fig, axes = _figure(f'True drift-plus-penalty teacher scan orders with a {budget}-evaluation budget', 5, 1,
                        (12.5, 9.0), top=.875, bottom=.12, hspace=.71, left=.085)
    for i, ax in enumerate(axes[:, 0]):
        ax.set_title(_label(i), loc='left', fontsize=10, pad=5)
        for row in records:
            if row['method'] != C[i]:
                continue
            x, s = row['flip_position'], row['station']
            scored = row['status'] == 'scored'
            cutoff = row['status'] == 'budget cutoff'
            face = STATION_COLORS[s] if scored else 'white'
            edge = '#ae282a' if cutoff else STATION_COLORS[s] if scored else '#bec7ce'
            ax.plot(x, s, 'o', ms=11, color=edge, markerfacecolor=face, markeredgewidth=1.1)
            ax.text(x, s, row['user'], va='center', ha='center', fontsize=7,
                    color='white' if scored else '#354254')
        ax.axvline(budget - .5, color='#ae282a', ls='--', lw=.8)
        ax.set(xlim=(.25, 30.75), ylim=(2.6, -.6))
        ax.set_yticks(STATIONS, [f'BS {s}' for s in STATIONS])
        ax.set_xticks((1, 5, 10, 15, 16, 20, 25, 30))
        ax.tick_params(axis='x', labelbottom=i == len(C) - 1)
    axes[-1, 0].set_xlabel('Position in the first planned pass (flip index)')
    handles = [Line2D([], [], marker='o', ls='', color=edge, markerfacecolor=face)
               for edge, face in (('#354254', '#354254'), ('#ae282a', 'white'), ('#bec7ce', 'white'))]
    _legend(fig, handles, ['New score', 'Attempt truncated at budget', 'Unreached plan position'], 3, y=.942)
    _caption(fig, 'Algorithm illustration at frame 5 with 10 eligible users per station. Numbers inside circles are user IDs.',
             f'The initial action uses one evaluation, leaving {budget - 1} for flips.',
             'One constructed state with no confidence interval.')
    return fig


def _heatmap(records):
    from matplotlib import colormaps

    fig, axes = _figure('Closed loop · User exposure by station and user ID', 2, 3,
                        (14, 7.4), top=.88, bottom=.18, left=.07, wspace=.31, hspace=.52)
    cmap = colormaps['viridis'].with_extremes(bad='#e0e5e9')
    for i, ax in enumerate(axes.flat):
        if i == len(C):
            ax.set_axis_off()
            break
        data = [row for row in records if row['method'] == C[i]]
        cells = np.array([row['mean'] for row in data]).reshape(len(STATIONS), len(USERS))
        image = ax.imshow(cells, cmap=cmap, vmin=0, vmax=100, aspect='auto', interpolation='nearest')
        for row in data:
            n, value = row['n_environments'], row['mean']
            if n < N_ENV:
                ax.text(row['user'], row['station'], n, ha='center', va='center', fontsize=7,
                        color='white' if isfinite(value) and value < 55 else '#172632')
        ax.grid(False)
        ax.set_title(_label(i).replace(' station and user rotation', '\nstation and user rotation'),
                     fontsize=9, pad=7)
        ax.set_xticks(USERS)
        ax.set_yticks(STATIONS)
        ax.set(xlabel='User ID', ylabel='Station ID' if i % 3 == 0 else '')
    key = axes[1, 2]
    bar = fig.colorbar(image, cax=key.inset_axes([.09, .56, .82, .11]), orientation='horizontal')
    bar.set_label('Eligible frames with a new score (%)')
    key.text(.50, .20, 'Gray indicates zero eligible environments', transform=key.transAxes,
             ha='center', fontsize=8)
    _caption(fig, f'{SCOPE}. Each cell averages visits divided by eligible frames within each environment, with equal weights.',
             f'A user is visited when at least one flip for that user gets a new score. Cells use {N_ENV} environments unless shown inside the cell.',
             f'Zero denominators are excluded. Descriptive means with no interval. Source {USER_CSV}.')
    return fig


def _station_series(ax, records):
    for i, method in enumerate(C):
        rows = [row for row in records if row['method'] == method]
        for j, row in enumerate(rows):
            x = row['station'] + .14 * (i - (len(C) - 1) / 2)
            _interval(ax, x, row['ci95_low'], row['ci95_high'], COLORS[i])
            ax.plot(x, row['mean'], marker=MARKERS[i], color=COLORS[i], ls='',
                    label=_label(i) if j == 0 else '_nolegend_', ms=5)
            if 0 < row['n_environments'] < N_ENV:
                ax.annotate(f'n={row["n_environments"]}', (x, row['mean']), xytext=(0, 5),
                            textcoords='offset points', ha='center', fontsize=7)
    ax.set_xticks(STATIONS, [f'BS {s}' for s in STATIONS])
    ax.set(xlabel='Physical station', xlim=(-.48, 2.48))


def _coverage(records):
    fig, axes = _figure('Closed loop · Search opportunity coverage by station',
                        size=(12.0, 5.8), top=.80, bottom=.23, left=.10)
    ax = axes[0, 0]
    _station_series(ax, records)
    ax.set_ylabel('Eligible user-frames visited (%)')
    _axis_legend(fig, ax, 3)
    _caption(fig, f'{SCOPE}. Each environment contributes its ratio of distinct scored user-frames to eligible user-frames.',
             f'{T_INTERVAL}. Smaller effective sample sizes are marked. Undefined ratios leave gaps.',
             f'Source {STATION_CSV}.')
    return fig


def _search_counts(records):
    fig, axes = _figure('Closed loop · Station search activity and final LEO assignments', 1, 3,
                        (13.4, 5.8), top=.76, bottom=.23, left=.08, wspace=.32)
    for ax, (metric, title, unit, _) in zip(axes[0], COUNT_PANELS, strict=True):
        _station_series(ax, [row for row in records if row['metric'] == metric])
        ax.set(title=title, ylabel=unit)
    _axis_legend(fig, axes[0, 0], 3)
    _caption(fig, f'{SCOPE}. Each point averages {N_FRAMES} frames within each environment and then weights {N_ENV} environments equally.',
             'Visits count distinct users with a new flip score in each frame. Accepted flips exclude the initial action.',
             f'Final counts include all committed LEO users. {T_INTERVAL}. Source {STATION_CSV}.')
    return fig


def _tradeoff(records):
    fig, axes = _figure('Closed loop · Search opportunity gap and system delay',
                        size=(12.0, 6.0), top=.80, bottom=.23, left=.10)
    ax = axes[0, 0]
    for i, method in enumerate(C):
        x, y = [row for row in records if row['method'] == method]
        n = x['n_environments']
        _interval(ax, y['mean'], x['ci95_low'], x['ci95_high'], COLORS[i], horizontal=True)
        _interval(ax, x['mean'], y['ci95_low'], y['ci95_high'], COLORS[i])
        ax.plot(x['mean'], y['mean'], marker=MARKERS[i], color=COLORS[i], ls='', ms=6,
                label=f'{_label(i)} (n={n})')
    ax.set(xlabel='Largest minus smallest station coverage (percentage points)',
           ylabel='Mean delay penalty (s per task)')
    _axis_legend(fig, ax, 3)
    _caption(fig, f'{SCOPE}. Gap and delay are paired within environments, then averaged with equal environment weights.',
             f'Bars show marginal intervals. {T_INTERVAL}.',
             f'Source {REPLICATE_CSV}.')
    return fig


def _sensitivity(records):
    from matplotlib.lines import Line2D

    fig, axes = _figure('Offline replay · Immediate objective sensitivity to station order', 1, 2,
                        (12.0, 5.8), top=.81, bottom=.23, left=.11, wspace=.14)
    axes[0, 1].sharey(axes[0, 0])
    x = range(len(PERMUTATIONS))
    for ax, (mode, i) in zip(axes[0], MODES.items(), strict=True):
        panel = [row for row in records if row['mode'] == mode]
        state = np.array([row['score_delta'] for row in panel]).reshape(N_ENV, -1)
        ax.axhline(0, color='#737c84', lw=.8, ls=':')
        for trace in state:
            ax.plot(x, trace, color='#7e8b96', marker='o', ms=3, lw=.9, alpha=.62)
        ax.plot(x, [row['median_score_delta'] for row in panel[:len(PERMUTATIONS)]],
                color=COLORS[i], marker=MARKERS[i], ms=5, lw=1.6)
        ax.set_xticks(x, ['–'.join(map(str, p)) for p in PERMUTATIONS])
        ax.set(title=f'{_label(i)}\nStation permutation override', xlabel='Physical station order (IDs)')
    axes[0, 1].tick_params(labelleft=False)
    axes[0, 0].set_ylabel('Change from order 0–1–2\n(true-DPP objective units)')
    handles = [Line2D([], [], color='#7e8b96', marker='o', markersize=3),
               Line2D([], [], color='#263543', linewidth=1.6)]
    _legend(fig, handles, ['One prepared state', 'Median across states (method color)'], 2, y=.935)
    _caption(fig, f'{SCOPE}. All six permutations per mode on one prespecified C0 mother state from each of {N_ENV} environments.',
             'Each score difference uses that state and mode’s own order 0–1–2 as its reference. Lower true-DPP is better.',
             f'Descriptive replay summaries with no confidence intervals. Source {SENSITIVITY_CSV}.')
    return fig


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    heat, coverage, counts, tradeoff = _closed_loop_data()
    figures = (
        ('01_teacher_scan_orders', _schematic, _plans()),
        ('02_teacher_user_exposure', _heatmap, heat),
        ('03_teacher_station_coverage', _coverage, coverage),
        ('04_teacher_station_search_and_commitment', _search_counts, counts),
        ('05_teacher_coverage_delay_tradeoff', _tradeoff, tradeoff),
        ('06_teacher_station_order_sensitivity', _sensitivity, _sensitivity_data()),
    )
    directory = OUT / 'figures'
    destinations = [directory / f'{stem}.{ext}' for stem, _, _ in figures for ext in ('pdf', 'png', 'csv')]
    for path in (directory, *destinations):
        _require(not path.is_symlink(), path, 'symbolic link at output destination')
    directory.mkdir(exist_ok=True)
    previous = os.environ.get('MPLCONFIGDIR')
    with TemporaryDirectory(prefix='.phase3d-teacher-', dir=directory) as temporary:
        stage = Path(temporary)
        os.environ['MPLCONFIGDIR'] = str(stage / 'mpl')
        try:
            import matplotlib

            matplotlib.use('Agg')
            with matplotlib.rc_context({'pdf.fonttype': 42, 'font.size': 9}):
                for stem, render, records in figures:
                    _save(render(records), stage, stem)
                    _write_csv(stage / f'{stem}.csv', records)
        finally:
            if previous is None:
                os.environ.pop('MPLCONFIGDIR', None)
            else:
                os.environ['MPLCONFIGDIR'] = previous
        for path in destinations:
            (stage / path.name).replace(path)
    print(f'Wrote {len(figures)} PDF, 300 dpi PNG and CSV sets to {directory}')


if __name__ == '__main__':
    main()
