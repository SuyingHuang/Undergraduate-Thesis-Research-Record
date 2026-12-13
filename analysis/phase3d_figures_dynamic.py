"""Render closed-loop figures 10–12 with python -m analysis.phase3d_figures_dynamic."""
from __future__ import annotations

import os
import re
from collections import defaultdict
from math import sqrt
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
from textwrap import fill

import numpy as np

from analysis import phase3c_figures_dynamic as prior
from analysis.phase11_metrics import T4_975
from analysis.phase3a_figures import (
    METRICS, STATIONS, _caption, _figure, _index, _interval, _legend, _number, _save,
)
from analysis.phase3b_figures import COLORS, DURATIONS
from analysis.phase3d_inputs import C, METHODS, N, OUT, _FRAMES, _REPLICATES, binding, windows


FEATURED = (C[0], C[3], N[5], N[7], N[8], N[9])
NEURAL = FEATURED[2:]
NAMES = dict(zip(FEATURED, (
    'True DPP (budget 16)', 'Interleaved True DPP with station rotation (budget 16)',
    'Learned station quota (forecast K0)', 'Uniform quota (fixed K4)',
    'Pressure-weighted quota (fixed K4)', 'Learned station quota (fixed K4)',
), strict=True))
METHOD_ID = {method: f'{prefix}{i}' for prefix, group in (('C', C), ('N', N))
             for i, method in enumerate(group)}
STYLES = dict(zip(FEATURED, (
    (COLORS[C[0]], ':', 'o'), ('#8653a3', '-.', 's'), ('#0072b2', '--', '^'),
    ('#956600', (0, (5, 2, 1, 2, 1, 2)), 'D'), ('#00865f', '--', 'v'), ('#b94800', '-', 'P'),
), strict=True))
STATION_STYLE = tuple(zip(STATIONS, ('-', '--', ':')))
STATION_LABELS = ('Aligned BS0', 'Aligned BS1', 'Aligned BS2')
REPS = tuple(_REPLICATES)
BINDINGS = tuple(binding(r) for r in REPS)
SEEDS = tuple(dict.fromkeys(row['model_seed'] for row in BINDINGS))
MODEL_GROUPS = np.array([[r for r in REPS if BINDINGS[r]['model_seed'] == seed] for seed in SEEDS])
SCENARIOS = ('B0', 'B1', 'B2')
STEMS = ('10_b0_continuous_tracking', '11_b1_hotspot_migration', '12_b2_burst_and_recovery')
FRAMES_CSV, QUOTA_CSV, WINDOWS_CSV, BURSTS_CSV, VALIDATION_CSV = (
    'frame_metrics.csv', 'quota_comparison.csv', 'per_replicate.csv', 'burst_response.csv', 'validation.csv',
)
WORKLOAD, QUOTA, LEO = 'workload_mbit', 'optional_quota', 'leo'
STATION_UNITS = {WORKLOAD: 'Mbit per BS per frame', QUOTA: 'Optional LEO users per BS per frame',
                 LEO: 'LEO users per BS per frame'}
STATION_NOTE = 'Aligned BS i is physical BS (i + replicate ID) modulo 3.'
SAMPLE_NOTE = ('Teacher means use 10 environments (df = 9). Neural means use 5 model means '
               '(df = 4, two environments averaged per model).')


def _source_rows(out, name, fields, scenarios):
    identity = ('scenario', 'method', 'protocol_scenario', *BINDINGS[0])
    for row in prior._rows(out / name, (*identity, *fields)):
        if row['scenario'] not in scenarios:
            continue
        r = int(row['replicate_id'])
        key = (row['scenario'], row['method'], r)
        if (r not in REPS or row['method'] not in METHODS or row['protocol_scenario'] != 'S1'
                or any(int(row[k]) != value for k, value in BINDINGS[r].items())):
            raise ValueError(f'{name}: invalid Phase 3D identity {key}')
        yield dict(row, replicate_id=r)


def _lookup(rows, name, key):
    try:
        return rows[key]
    except KeyError as exc:
        raise ValueError(f'{name}: missing row for {key}') from exc


def _validate_runs(out):
    keys = ('scenario', 'method', 'replicate_id')
    flags = ('exogenous_verified', 'initial_state_verified', 'true_dpp_verified', 'budget_verified',
             'inputs_match_across_methods', 'initial_state_matches_across_methods',
             'action_minimum_verified', 'physical_verified', 'science_seal_verified')
    fields = ('status', 'frames', 'min_budget', 'max_budget', *flags)
    rows = _index(VALIDATION_CSV, keys, _source_rows(out, VALIDATION_CSV, fields, SCENARIOS))
    for s in SCENARIOS:
        for method in METHODS:
            for r in REPS:
                key = (s, method, r)
                row = _lookup(rows, VALIDATION_CSV, key)
                if (row['status'] != 'verified' or tuple(int(row[k]) for k in fields[1:4]) != (_FRAMES, 16, 16)
                        or any(_number(row[k]) != 1 for k in flags)):
                    raise ValueError(f'{VALIDATION_CSV}: verification failed for {key}')


def _frame_data(out, name, scenarios, methods, fields):
    shape = (len(methods), len(REPS), _FRAMES)
    values = {s: np.empty((*shape, len(fields))) for s in scenarios}
    seen = {s: np.zeros(shape, dtype=bool) for s in scenarios}
    method_index = {method: i for i, method in enumerate(methods)}
    for row in _source_rows(out, name, ('frame', *fields), scenarios):
        s, method, r, f = row['scenario'], row['method'], row['replicate_id'], int(row['frame'])
        key = (s, method, r, f)
        if method not in method_index or not 0 <= f < _FRAMES:
            raise ValueError(f'{name}: invalid frame key {key}')
        index = method_index[method], r, f
        if seen[s][index]:
            raise ValueError(f'{name}: duplicate frame {key}')
        numbers = [_number(row[field]) for field in fields]
        if not np.isfinite(numbers).all():
            missing = [field for field, value in zip(fields, numbers) if not np.isfinite(value)]
            raise ValueError(f'{name}: missing values {missing} for {key}')
        values[s][index] = numbers
        seen[s][index] = True
    for s, mask in seen.items():
        if not mask.all():
            m, r, f = np.unravel_index(mask.argmin(), shape)
            raise ValueError(f'{name}: missing {s}/{methods[m]}/replicate {r}/frame {f} '
                             f'({mask.sum()} of {mask.size} rows present in {s})')
    return {s: {method: dict(zip(fields, values[s][i].transpose(2, 0, 1)))
                for i, method in enumerate(methods)} for s in scenarios}


def _method_fields(method):
    return dict(method_id=METHOD_ID.get(method), method=method, method_name=NAMES.get(method))


def _estimate(env, method):
    neural = method in N
    model = env[MODEL_GROUPS].mean(axis=1) if neural else np.full_like(env[:len(SEEDS)], np.nan)
    sample = model if neural else env
    n = len(sample)
    mean = sample.mean(axis=0)
    critical = T4_975 if neural else 2.2621571627409915  # t(9), 97.5th percentile
    width = critical * sample.std(axis=0, ddof=1) / sqrt(n)
    series = dict(zip((f'rep_{r}' for r in REPS), env))
    series.update({f'model_{seed}': value for seed, value in zip(SEEDS, model)})
    return dict(n_replicates=len(REPS), n=n, statistical_unit='model_seed' if neural else 'environment',
                df=n - 1, interval='pointwise two-sided 95% Student t'), dict(
                    mean=mean, ci95_low=mean - width, ci95_high=mean + width, **series)


def _station_field(metric, station):
    return f'q{station}' if metric == QUOTA else f'bs{station}_{metric}'


def _time_series(scenario, frames, quota=None):
    source = FRAMES_CSV
    specs = [(WORKLOAD, None, frames[C[0]], source)]
    if scenario == 'B0':
        specs.extend((QUOTA, m, quota[m], QUOTA_CSV) for m in NEURAL)
        specs.extend((metric, m, frames[m], source) for metric in METRICS for m in FEATURED)
        for method, counts in quota.items():
            assigned = np.stack([counts[f'q{i}'] for i in range(3)])
            if (np.any((assigned < 0) | (assigned > 10) | (assigned != np.floor(assigned)))
                    or not np.array_equal(assigned.sum(axis=0), counts['target_k'])):
                raise ValueError(f'{QUOTA_CSV}: B0 station quotas disagree with target_k for {method}')
    else:
        specs.extend((LEO, m, frames[m], source) for m in FEATURED)
    for method in METHODS:
        for i in range(3):
            field = _station_field(WORKLOAD, i)
            if not np.allclose(frames[method][field], frames[C[0]][field], rtol=0, atol=1e-9):
                raise ValueError(f'{FRAMES_CSV}: {scenario}/{method}/{field} differs from paired workload')

    result = {}
    for metric, method, values, source in specs:
        offsets = range(3) if metric in STATION_UNITS else (None,)
        for i in offsets:
            if i is None:
                env, field, unit = values[metric], metric, METRICS[metric][1]
            else:
                env = np.stack([values[_station_field(metric, (r + i) % 3)][r] for r in REPS])
                field = _station_field(metric, f'((replicate_id+{i})%3)')
                unit = STATION_UNITS[metric]
            sample, stats = _estimate(env, method)
            meta = dict(scenario=scenario, **_method_fields(method), metric=metric, unit=unit,
                        station_offset=i, source_csv=source, source_method=method or C[0],
                        source_field=field, **sample)
            result[metric, method, i] = meta, stats
    return result


def _trace_rows(series):
    for meta, stats in series.values():
        for f in range(_FRAMES):
            yield dict(meta, frame=f, **{key: value[f] for key, value in stats.items()})


def _burst_data(out, frames):
    spans = {name: (start, stop) for name, start, stop in windows('B2')}
    bursts = sorted((start, stop, name) for name, (start, stop) in spans.items() if re.fullmatch(r'burst\d+', name))
    by_duration = {d: [name for start, stop, name in bursts if stop - start == d] for d in DURATIONS}
    if len(bursts) != 8 or any(len(names) != 2 for names in by_duration.values()):
        raise ValueError('B2 requires two scheduled bursts per duration')
    shown = {name + suffix for _, _, name in bursts for suffix, _ in prior.PHASES}
    keys = ('window', 'method', 'replicate_id')
    fields = ('window', 'window_start', 'window_stop', *METRICS)
    records = _index(WINDOWS_CSV, keys, (row for row in _source_rows(out, WINDOWS_CSV, fields, ('B2',))
                                        if row['window'] in shown and row['method'] in FEATURED))
    summary = {}
    for duration, names in by_duration.items():
        for suffix, phase in prior.PHASES:
            sources = [name + suffix for name in names]
            for method in FEATURED:
                values = []
                for name in sources:
                    start, stop = spans[name]
                    expected = np.array([frames[method][metric][:, start:stop].mean(axis=1) for metric in METRICS]).T
                    observed = []
                    for r in REPS:
                        key = (name, method, r)
                        row = _lookup(records, WINDOWS_CSV, key)
                        numbers = [_number(row[field]) for field in METRICS]
                        if ((int(row['window_start']), int(row['window_stop'])) != (start, stop)
                                or not np.allclose(numbers, expected[r], rtol=1e-8, atol=1e-10)):
                            raise ValueError(f'{WINDOWS_CSV}: missing or inconsistent B2 window values for {key}')
                        observed.append(numbers)
                    values.append(observed)
                for metric, env in zip(METRICS, np.mean(values, axis=0).T):
                    sample, stats = _estimate(env, method)
                    summary[duration, suffix, method, metric] = dict(
                        record_type='window', scenario='B2', **_method_fields(method), duration_frames=duration,
                        phase=phase, metric=metric, unit=METRICS[metric][1], source_csv=WINDOWS_CSV,
                        source_field=metric, checked_against_csv=FRAMES_CSV,
                        source_windows='|'.join(sources), **sample, **stats)
    return summary, _recovery(out, frames, bursts)


def _recovery(out, frames, bursts):
    keys = ('burst_index', 'method', 'replicate_id')
    fields = ('start', 'end', 'duration', 'pre8_backlog_mbit', 'observation_stop',
              'recovery_frame', 'recovery_lag', 'recovery_censored', 'observed_frames')
    records = _index(BURSTS_CSV, keys, (dict(row, burst_index=int(row['burst_index'])) for row in
                     _source_rows(out, BURSTS_CSV, ('burst_index', *fields), ('B2',))
                     if row['method'] in FEATURED))
    events = defaultdict(list)
    for i, (start, end, name) in enumerate(bursts):
        cutoff = bursts[i + 1][0] if i + 1 < len(bursts) else _FRAMES
        if name != f'burst{i}' or start < 8 or not start < end < cutoff:
            raise ValueError(f'Invalid B2 burst bounds for {name}')
        for method in FEATURED:
            for r in REPS:
                key = (i, method, r)
                row = _lookup(records, BURSTS_CSV, key)
                backlog = frames[method]['backlog_mbit'][r]
                threshold = fmean(backlog[start - 8:start])
                hits = np.flatnonzero(backlog[end:cutoff] <= threshold)
                lag = int(hits[0]) + 1 if hits.size else None
                recovered = None if lag is None else end + lag - 1
                followup = cutoff - end if lag is None else lag
                expected = (start, end, end - start, threshold, cutoff, recovered, lag, int(lag is None), followup)
                if not np.allclose([_number(row[field]) for field in fields],
                                   [np.nan if x is None else x for x in expected],
                                   rtol=1e-10, atol=1e-10, equal_nan=True):
                    raise ValueError(f'{BURSTS_CSV}: missing or inconsistent recovery values for {key}')
                events[end - start, method].append(dict(
                    record_type='recovery_event', scenario='B2', **_method_fields(method), **BINDINGS[r],
                    source_csv=BURSTS_CSV, checked_against_csv=FRAMES_CSV, source_field='backlog_mbit',
                    burst=name, burst_index=i, duration_frames=end - start, pre_start=start - 8, burst_start=start,
                    burst_end_exclusive=end, cutoff_exclusive=cutoff, pre8_backlog_mbit=threshold,
                    recovery_frame=recovered, recovery_lag_frames=lag, followup_frames=followup,
                    right_censored=int(lag is None),
                    censor_reason=('trajectory_end' if cutoff == _FRAMES else 'next_burst') if lag is None else '',
                ))
    return events


def _method_label(method):
    return f'{METHOD_ID[method]} {NAMES[method]}'


def _legend_methods(fig, y, markers=False):
    from matplotlib.lines import Line2D

    handles = [Line2D([], [], color=color, linestyle=style, marker=marker if markers else None, markersize=4)
               for color, style, marker in STYLES.values()]
    _legend(fig, handles, [_method_label(m) for m in FEATURED], 3, y=y)


def _legend_stations(fig, y):
    from matplotlib.lines import Line2D

    _legend(fig, [Line2D([], [], color=c, linestyle=s) for c, s in STATION_STYLE], STATION_LABELS, 3, y=y)


def _station_panel(ax, traces, metric, method=None):
    title = 'Offered workload' if method is None else fill(_method_label(method), 39)
    ax.set(title=title, ylabel=STATION_UNITS[metric])
    ax.title.set_fontsize(10)
    for offset, (color, style) in enumerate(STATION_STYLE):
        prior._trace(ax, traces[metric, method, offset][1], color, style)


def _b0(traces):
    fig, axes = _figure('B0 closed-loop tracking under continuously changing demand', 2, 4,
                        (15.6, 8.0), top=.825, bottom=.168, left=.075, wspace=.37, hspace=.39)
    for ax, method in zip(axes[0], NEURAL):
        if ax is not axes[0, 0]:
            ax.sharey(axes[0, 0])
            ax.tick_params(labelleft=False)
        _station_panel(ax, traces, QUOTA, method)
        if ax is not axes[0, 0]:
            ax.set_ylabel('')
    _station_panel(axes[1, 0], traces, WORKLOAD)
    for ax, (metric, (label, unit)) in zip(axes[1, 1:], METRICS.items()):
        ax.set(title=label, ylabel=unit)
        ax.title.set_fontsize(10)
        for method, (color, style, _) in STYLES.items():
            prior._trace(ax, traces[metric, method, None][1], color, style, band=method in (C[3], N[9]))
    breaks = [start for name, start, _ in windows('B0') if start and re.fullmatch(r'cycle\d+', name)]
    for i, row in enumerate(axes):
        for ax in row:
            for start in breaks:
                ax.axvline(start - .5, color='#a9b0b8', linewidth=.7, zorder=0)
            prior._frame_axis(ax, i == 1)
    _legend_stations(fig, .945)
    _legend_methods(fig, .913)
    _caption(fig, SAMPLE_NOTE, 'Shading shows pointwise 95% Student t intervals. Performance bands are drawn for C3 and N9.',
             f'{STATION_NOTE} Offered workload uses the 10 paired environments.',
             'Top panels show pre-search optional LEO target quotas. K0 is the forecast count. K4 targets up to four eligible optional users.')
    return fig


def _b1(traces):
    from matplotlib.transforms import Bbox

    fig, axes = _figure('B1 closed-loop LEO allocation during smooth hotspot migration', 2, 4,
                        (15.6, 7.7), top=.847, bottom=.174, left=.075, wspace=.37, hspace=.50)
    workload = axes[0, 0]
    workload.set_position(Bbox.union([ax.get_position() for ax in axes[0, :2]]))
    axes[0, 1].remove()
    panels = (*axes[0, 2:], *axes[1])
    _station_panel(workload, traces, WORKLOAD)
    for ax, method in zip(panels, FEATURED):
        _station_panel(ax, traces, LEO, method)
        if ax is not panels[0]:
            ax.sharey(panels[0])
        if ax not in (panels[0], panels[2]):
            ax.set_ylabel('')
            ax.tick_params(labelleft=False)
    migrations = [(start, stop) for name, start, stop in windows('B1') if re.fullmatch(r'migration\d+', name)]
    for ax in (workload, *panels):
        for start, stop in migrations:
            ax.axvspan(start - .5, stop - .5, color='#dce1e6', alpha=.65, linewidth=0, zorder=0)
        prior._frame_axis(ax, True)
    _legend_stations(fig, .933)
    _caption(fig, SAMPLE_NOTE, 'Shading shows pointwise 95% Student t intervals. Grey spans mark the 32-frame migrations.',
             f'{STATION_NOTE} BS0 starts as the hotspot. Offered workload uses the 10 paired environments.',
             'LEO curves count all users in the committed action, including mandatory LEO users.')
    return fig


def _b2(summary, curves):
    from matplotlib.ticker import MaxNLocator

    fig, axes = _figure('B2 closed-loop burst response and network backlog recovery', 4, 4,
                        (15.6, 11.0), top=.872, bottom=.155, left=.085, wspace=.23, hspace=.44)
    x = np.arange(len(prior.PHASES))
    for row in axes:
        for ax in row[1:]:
            ax.sharey(row[0])
            ax.tick_params(labelleft=False)
    for col, duration in enumerate(DURATIONS):
        axes[0, col].set_title(f'{duration}-frame bursts')
        for i, (metric, (label, unit)) in enumerate(METRICS.items()):
            ax = axes[i, col]
            if col == 0:
                ax.set_ylabel(f'{fill(label, 18)}\n({unit})')
            ax.axvspan(.66, 1.34, color='#dce1e6', alpha=.65, linewidth=0, zorder=0)
            ax.set(xticks=x, xticklabels=[phase for _, phase in prior.PHASES])
            ax.tick_params(labelbottom=i == len(METRICS) - 1)
            for shift, (method, (color, style, marker)) in zip(np.linspace(-.25, .25, len(FEATURED)), STYLES.items()):
                points = [summary[duration, suffix, method, metric] for suffix, _ in prior.PHASES]
                ax.plot(x + shift, [row['mean'] for row in points], color=color, linestyle=style,
                        marker=marker, markersize=3.5, linewidth=.9)
                for position, row in zip(x + shift, points):
                    _interval(ax, position, row['ci95_low'], row['ci95_high'], color)
        ax = axes[-1, col]
        for method, (color, style, _) in STYLES.items():
            rows = curves[duration, method]
            ax.step([row['lag_frames'] for row in rows], [row['km_recovered_pct'] for row in rows],
                    where='post', color=color, linestyle=style, linewidth=1.2)
            censored = [row for row in rows if row['n_right_censored']]
            ax.plot([row['lag_frames'] for row in censored], [row['km_recovered_pct'] for row in censored],
                    '+', color=color, markersize=6)
        ax.set(xlabel='Frames after burst', ylim=(-3, 105), xlim=(0, 1 + max(
            rows[-1]['lag_frames'] for (d, _), rows in curves.items() if d == duration)))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    axes[-1, 0].set_ylabel('Backlog recovered (%)')
    _legend_methods(fig, .947, markers=True)
    _caption(fig, SAMPLE_NOTE,
             'Window points average frames, then the two bursts of equal duration per environment. Bars show pointwise 95% Student t intervals.',
             'Descriptive Kaplan–Meier curves pool 20 episodes per method and duration (2 bursts × 10 environments). + marks right censoring.',
             'Recovery occurs at the first frame-end backlog at or below the preceding 8-frame mean. Lag 1 is the first frame after the burst.',
             'Follow-up ends before the next burst, or after frame 511 for the last burst (exclusive cutoff 512).')
    return fig


def _burst_rows(summary, events, curves):
    rows = [*summary.values(), *(row for group in events.values() for row in group)]
    for (duration, method), curve in curves.items():
        rows.extend(dict(record_type='recovery_curve', scenario='B2', **_method_fields(method),
                         duration_frames=duration, metric='km_recovered_pct', unit='%',
                         source_csv=BURSTS_CSV, source_field='observed_frames|recovery_censored',
                         statistical_unit='burst episode', n_replicates=len(REPS),
                         interval='descriptive Kaplan–Meier point estimate', **point) for point in curve)
    fields = dict.fromkeys(key for row in rows for key in row)
    return (fields | row for row in rows)


def main():
    _validate_runs(OUT)
    fields = (*METRICS, *(_station_field(metric, i) for metric in (WORKLOAD, LEO) for i in range(3)))
    frames = _frame_data(OUT, FRAMES_CSV, SCENARIOS, METHODS, fields)
    quota = _frame_data(OUT, QUOTA_CSV, ('B0',), N, ('q0', 'q1', 'q2', 'target_k'))['B0']
    b0 = _time_series('B0', frames['B0'], quota)
    b1 = _time_series('B1', frames['B1'])
    summary, events = _burst_data(OUT, frames['B2'])
    curves = {key: list(prior._km(rows)) for key, rows in events.items()}

    directory = OUT / 'figures'
    if directory.is_symlink():
        raise ValueError(f'Figure directory is a symlink: {directory}')
    directory.mkdir(exist_ok=True)
    previous = os.environ.get('MPLCONFIGDIR')
    with TemporaryDirectory(prefix='.phase3d-dynamic-', dir=directory) as temporary:
        stage = Path(temporary)
        os.environ['MPLCONFIGDIR'] = str(stage / 'mpl')
        try:
            import matplotlib

            matplotlib.use('Agg')
            with matplotlib.rc_context({'pdf.fonttype': 42, 'font.size': 9}):
                for stem, render, args in zip(STEMS, (_b0, _b1, _b2), ((b0,), (b1,), (summary, curves))):
                    _save(render(*args), stage, stem)
        finally:
            if previous is None:
                os.environ.pop('MPLCONFIGDIR', None)
            else:
                os.environ['MPLCONFIGDIR'] = previous

        for stem, rows in zip(STEMS, (_trace_rows(b0), _trace_rows(b1), _burst_rows(summary, events, curves))):
            prior._write_csv(stage / f'{stem}.csv', rows)
        outputs = sorted(path for path in stage.iterdir() if path.is_file())
        for path in outputs:
            if (directory / path.name).is_symlink():
                raise ValueError(f'Figure destination is a symlink: {directory / path.name}')
        for path in outputs:
            path.replace(directory / path.name)
    print(f'Wrote three PDF, 300 dpi PNG and source CSV sets to {directory}')


if __name__ == '__main__':
    main()
