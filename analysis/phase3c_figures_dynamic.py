"""Render Phase 3C figures 11–13 with python3 -B -m analysis.phase3c_figures_dynamic."""
from __future__ import annotations

import csv
import os
import re
from collections import defaultdict
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from analysis.phase11_metrics import T4_975
from analysis.phase3a_figures import (
    METRICS, STATIONS, _caption, _figure, _index, _interval, _legend, _number, _save,
)
from analysis.phase3b_figures import COLORS, DURATIONS
from analysis.phase3c_inputs import METHODS, OUT, _FRAMES, _REPLICATES, binding, means, windows


METHOD_ID = {method: index for index, method in enumerate(METHODS)}
REPS = tuple(_REPLICATES)
BINDINGS = tuple(binding(r) for r in REPS)
SEEDS = tuple(dict.fromkeys(row['model_seed'] for row in BINDINGS))
MODEL_GROUPS = tuple(tuple(r for r in REPS if BINDINGS[r]['model_seed'] == seed) for seed in SEEDS)
REP_FIELDS = tuple(f'rep_{r}' for r in REPS)
MODEL_FIELDS = tuple(f'model_{seed}' for seed in SEEDS)
STAT_FIELDS = ('n_replicates', 'n', 'mean', 'ci95_low', 'ci95_high')
FRAMES = np.arange(_FRAMES)
SCENARIOS = ('B0', 'B1', 'B2')
STEMS = ('11_b0_continuous_tracking', '12_b1_hotspot_migration', '13_b2_burst_and_recovery')
FEATURED = (9, 8, 10, 11, 14, 12, 7, 3, 4)
B0_COMPARE = (9, 8, 7, 3, 4)
B2_COMPARE = (9, 8, 14, 12, 4)
# Color, line style and marker remain consistent across figures.
METHOD_STYLE = {
    9: ('#0072b2', '-', 'o'), 8: (COLORS[METHODS[8]], '--', 's'),
    7: ('#525963', ':', 'D'), 3: (COLORS[METHODS[3]], '-.', '^'),
    4: (COLORS[METHODS[4]], (0, (5, 2, 1, 2, 1, 2)), 'v'),
    14: ('#b94800', '-.', '^'), 12: (COLORS[METHODS[12]], ':', 'D'),
}
WORKLOAD, SHARE, LEO, BACKLOG = 'workload_mbit', 'share', 'leo', 'backlog_mbit'
STATION_UNITS = {WORKLOAD: 'Mbit per BS per frame', SHARE: '% of LEO users',
                 LEO: 'LEO users per BS per frame'}
STATION_STYLE = tuple(zip(STATIONS, ('-', '--', ':')))
TRACE_METRICS = {'B0': (WORKLOAD, SHARE, *METRICS), 'B1': (WORKLOAD, LEO), 'B2': (BACKLOG,)}
PHASES = (('_pre8', 'Pre 8'), ('', 'Burst'), ('_post8', 'Post 8'), ('_post16', 'Post 16'))
BURST_WINDOWS = {name: (start, stop) for name, start, stop in windows('B2')}
BURSTS = sorted((start, end, name) for name, (start, end) in BURST_WINDOWS.items()
                if re.fullmatch(r'burst\d+', name))
SOURCE_FRAMES = 'frame_metrics.csv'


def _rows(path, fields):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        header = reader.fieldnames or []
        missing = set(fields).difference(header)
        if missing or len(set(header)) != len(header) or '' in header:
            raise ValueError(f'{path}: invalid header, missing columns {sorted(missing)}')
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f'{path}:{reader.line_num}: row width differs from header')
            yield row


def _replicate(row):
    rep = int(row['replicate_id'])
    if rep not in REPS or any(int(row[key]) != value for key, value in BINDINGS[rep].items()
                              if key in row):
        raise ValueError(f'Inconsistent replicate or seed identity: {row}')
    return rep


def _frame_data(out):
    shape = (len(METHODS), len(REPS), _FRAMES)
    data = {s: {field: np.empty((*shape, 3) if field in STATION_UNITS else shape)
                for field in metrics} for s, metrics in TRACE_METRICS.items()}
    seen = {s: np.zeros(shape, dtype=bool) for s in data}
    fields = ('scenario', 'method', 'replicate_id', 'model_seed', 'frame', *METRICS,
              *(f'bs{i}_{field}' for field in STATION_UNITS for i in range(3)))
    for row in _rows(out / SOURCE_FRAMES, fields):
        scenario = row['scenario']
        if scenario not in data:
            continue
        m, r, f = METHOD_ID[row['method']], _replicate(row), int(row['frame'])
        if not 0 <= f < _FRAMES or seen[scenario][m, r, f]:
            raise ValueError(f'{SOURCE_FRAMES}: invalid or duplicate key {(scenario, m, r, f)}')
        seen[scenario][m, r, f] = True
        for field, values in data[scenario].items():
            values[m, r, f] = ([_number(row[f'bs{i}_{field}']) for i in range(3)]
                               if field in STATION_UNITS else _number(row[field]))
    for scenario, mask in seen.items():
        if not mask.all():
            raise ValueError(f'{SOURCE_FRAMES}: {scenario} has {mask.sum()} of {mask.size} frames')
    for scenario in ('B0', 'B1'):
        workload = data[scenario][WORKLOAD]
        if not np.allclose(workload, workload[0:1], rtol=0, atol=1e-9):
            raise ValueError(f'{SOURCE_FRAMES}: offered workload varies by method in {scenario}')
    if not np.isfinite(data['B2'][BACKLOG]).all():
        raise ValueError(f'{SOURCE_FRAMES}: missing B2 backlog observations')
    return data


def _estimates(env):
    """Average complete pairs of environments, then equally weight their model seeds."""
    model = env[np.asarray(MODEL_GROUPS)].mean(axis=1)
    n = np.isfinite(model).sum(axis=0)
    mean = np.where(n > 0, np.nansum(model, axis=0) / np.maximum(n, 1), np.nan)
    # The sum of squares contributes an interval only when all five seeds are present.
    width = T4_975 * np.sqrt(np.sum((model - mean) ** 2, axis=0) / (len(SEEDS) * (len(SEEDS) - 1)))
    return dict(zip((*REP_FIELDS, *MODEL_FIELDS, *STAT_FIELDS),
                    (*env, *model, np.isfinite(env).sum(axis=0), n, mean, mean - width, mean + width)))


def _trace_series(scenario, data):
    # Use the nominal peak and keep station identities fixed across the B1 migrations.
    origins = [int(means(scenario, r)[64 if scenario == 'B0' else 0].argmax()) for r in REPS]
    series = {}
    for field, values in data.items():
        for m in ((0,) if field == WORKLOAD else range(len(METHODS))):
            for offset in (range(3) if field in STATION_UNITS else (None,)):
                samples = (values[m] if offset is None else np.stack([
                    values[m, r, :, (origin + offset) % 3] for r, origin in enumerate(origins)
                ]))
                series[field, m, offset] = _estimates(samples * (100 if field == SHARE else 1))
    return series


def _trace_rows(scenario, series):
    for (field, m, offset), stats in series.items():
        if offset is None:
            source_field, unit = field, METRICS[field][1]
        else:
            source_field = f'bs{{(replicate_id+{offset})%3}}_{field}'
            unit = STATION_UNITS[field]
        for frame in FRAMES:
            yield dict(source_csv=SOURCE_FRAMES, scenario=scenario, method_id=m, method=METHODS[m],
                       frame=frame, station_offset=offset, metric=field, unit=unit,
                       source_field=source_field, **{key: value[frame] for key, value in stats.items()})


def _burst_statistics(out):
    """Trace each duration summary to its two named episode windows per environment."""
    sources = {}
    for duration in DURATIONS:
        for suffix, _ in PHASES:
            names = tuple(name + suffix for start, end, name in BURSTS if end - start == duration)
            sources[duration, suffix] = names
    windows_used = {name for names in sources.values() for name in names}
    rep_keys = ('window', 'method', 'replicate_id')
    records = _index('per_replicate.csv', rep_keys, (
        row for row in _rows(out / 'per_replicate.csv', ('scenario', 'model_seed', 'window_start',
                                                       'window_stop', *rep_keys, *METRICS))
        if row['scenario'] == 'B2' and row['window'] in windows_used
    ))
    for row in records.values():
        _replicate(row)
        if (int(row['window_start']), int(row['window_stop'])) != BURST_WINDOWS[row['window']]:
            raise ValueError(f'per_replicate.csv: invalid bounds for {row["window"]}')
    summary_keys = ('window', 'method', 'metric')
    expected = {f'duration{duration}{suffix}' for duration, suffix in sources}
    summary = _index('summary.csv', summary_keys, (
        row for row in _rows(out / 'summary.csv', ('scenario', *summary_keys, *STAT_FIELDS))
        if row['scenario'] == 'B2' and row['window'] in expected and row['metric'] in METRICS
    ))
    results = {}
    for (duration, suffix), names in sources.items():
        window = f'duration{duration}{suffix}'
        for m, method in enumerate(METHODS):
            for metric, (_, unit) in METRICS.items():
                env = np.array([[_number(records[name, method, str(r)][metric]) for r in REPS]
                                for name in names]).mean(axis=0)
                estimates = _estimates(env)
                source = summary[window, method, metric]
                stats = {field: _number(source[field]) for field in STAT_FIELDS}
                if not np.allclose(list(stats.values()), [estimates[k] for k in stats],
                                   rtol=1e-8, atol=1e-10, equal_nan=True):
                    raise ValueError(f'summary.csv: differs from per_replicate.csv at {window}/{method}/{metric}')
                results[duration, suffix, m, metric] = dict(
                    source_csv='summary.csv', replicate_source_csv='per_replicate.csv', scenario='B2',
                    duration_frames=duration, window=window, source_windows='|'.join(names),
                    method_id=m, method=method, metric=metric, unit=unit, **estimates,
                ) | stats
    return results


def _recovery_events(backlogs):
    grouped = defaultdict(list)
    for i, (start, end, name) in enumerate(BURSTS):
        cutoff = BURSTS[i + 1][0] if i + 1 < len(BURSTS) else _FRAMES
        for m, method in enumerate(METHODS):
            for r, backlog in enumerate(backlogs[m]):
                threshold = float(backlog[start - 8:start].mean())
                hits = np.flatnonzero(backlog[end:cutoff] <= threshold)
                lag = int(hits[0]) + 1 if hits.size else None
                grouped[end - start, m].append(dict(
                    source_csv=SOURCE_FRAMES, source_field=BACKLOG, scenario='B2',
                    method_id=m, method=method, **BINDINGS[r], burst=name, duration_frames=end - start,
                    pre_start=start - 8, burst_start=start, burst_end=end, cutoff_exclusive=cutoff,
                    pre_backlog_mean_mbit=threshold, recovery_frame=None if lag is None else end + lag - 1,
                    recovery_lag_frames=lag, followup_frames=cutoff - end if lag is None else lag,
                    right_censored=int(lag is None),
                    censor_reason=('next_burst' if cutoff < _FRAMES else 'trajectory_end') if lag is None else '',
                ))
    return grouped


def _km(events):
    """Discrete product-limit estimate, with recoveries preceding tied censorings."""
    by_lag = np.zeros((max(row['followup_frames'] for row in events) + 1, 2), dtype=int)
    for row in events:
        by_lag[row['followup_frames'], row['right_censored']] += 1
    n_risk = len(events)
    survival = 1.0
    for lag, (recovered, censored) in enumerate(by_lag):
        survival *= 1 - recovered / n_risk
        yield dict(lag_frames=lag, n_episodes=len(events), n_at_risk=n_risk, n_recovered=recovered,
                   n_right_censored=censored, km_recovered_pct=100 * (1 - survival))
        n_risk -= recovered + censored


def _method_label(m):
    return f'M{m} {METHODS[m]}'


def _method_legend(fig, ids, y, markers=False):
    from matplotlib.lines import Line2D

    handles = [Line2D([], [], color=color, linestyle=style, marker=marker if markers else None,
                      markersize=4) for color, style, marker in (METHOD_STYLE[m] for m in ids)]
    _legend(fig, handles, [_method_label(m) for m in ids], len(ids), y=y)


def _station_legend(fig, labels, y):
    from matplotlib.lines import Line2D

    handles = [Line2D([], [], color=color, linestyle=style) for color, style in STATION_STYLE]
    _legend(fig, handles, labels, 3, y=y)


def _trace(ax, stats, color, style='-', band=True):
    ax.plot(FRAMES, stats['mean'], color=color, linestyle=style, linewidth=1.1)
    if band:
        ax.fill_between(FRAMES, stats['ci95_low'], stats['ci95_high'], color=color,
                        alpha=.15, linewidth=0)


def _frame_axis(ax, xlabel):
    ax.set(xlim=(0, _FRAMES - 1), xticks=(0, 128, 256, 384, 511))
    ax.tick_params(labelbottom=xlabel)
    if xlabel:
        ax.set_xlabel('Frame (zero-based)')


def _b0(series):
    fig, axes = _figure('B0 continuous demand, LEO allocation and system performance', 2, 3,
                        (14.2, 7.8), top=.835, bottom=1.52 / 7.8, left=.09, wspace=.34, hspace=.30)
    panels = ((WORKLOAD, 0, 'Offered workload'), (SHARE, 9, _method_label(9)),
              (SHARE, 8, _method_label(8)))
    axes[0, 2].sharey(axes[0, 1])
    for ax, (metric, m, title) in zip(axes[0], panels):
        ax.set(title=title, ylabel=STATION_UNITS[metric])
        for offset, (color, style) in enumerate(STATION_STYLE):
            _trace(ax, series[metric, m, offset], color, style)
    for ax, (metric, (label, unit)) in zip(axes[1], METRICS.items()):
        ax.set(title=label, ylabel=unit)
        for m in B0_COMPARE:
            color, style, _ = METHOD_STYLE[m]
            _trace(ax, series[metric, m, None], color, style, band=m == 9)
    breaks = [start for name, start, _ in windows('B0') if start and re.fullmatch(r'cycle\d+', name)]
    for i, row in enumerate(axes):
        for ax in row:
            for start in breaks:
                ax.axvline(start - .5, color='#a9b0b8', linewidth=.7, zorder=0)
            _frame_axis(ax, i == 1)
    _station_legend(fig, ('Nominal peak (+0)', 'Middle load (+1)', 'Lowest load (+2)'), .94)
    _method_legend(fig, B0_COMPARE, .90)
    _caption(fig, 'Frame means equally weight up to five complete model means (two environments per model, ten in total).',
             'Shading shows pointwise 95% Student t intervals (df = 4) for five complete model means. Performance bands are shown for M9.',
             'Station offsets are measured from the nominal peak station. LEO shares use frames with LEO users in both environments of a seed.')
    return fig


def _b1(series):
    fig, axes = _figure('B1 hotspot migration and LEO users by station', 2, 5,
                        (16.1, 7.3), top=.855, bottom=1.50 / 7.3, left=.07, wspace=.29, hspace=.32)
    migration = [(start, stop) for name, start, stop in windows('B1') if re.fullmatch(r'migration\d+', name)]
    for i, (ax, m) in enumerate(zip(axes.flat, (0, *FEATURED))):
        field = WORKLOAD if i == 0 else LEO
        for start, stop in migration:
            ax.axvspan(start - .5, stop - .5, color='#dce1e6', alpha=.75, linewidth=0, zorder=0)
        if i > 1:
            ax.sharey(axes[0, 1])
            ax.tick_params(labelleft=i == 5)
        ax.set_title('Offered workload' if i == 0 else _method_label(m), fontsize=9.5)
        if i in (0, 1, 5):
            ax.set_ylabel(STATION_UNITS[field])
        for offset, (color, style) in enumerate(STATION_STYLE):
            _trace(ax, series[field, m, offset], color, style)
        _frame_axis(ax, True)
    _station_legend(fig, ('Initial hotspot (+0)', 'Next in rotation (+1)', 'Remaining station (+2)'), .935)
    _caption(fig, 'Frame means equally weight up to five complete model means (two environments per model, ten in total).',
             'Shading shows pointwise 95% Student t intervals (df = 4). Grey spans mark 32-frame migrations.',
             'Station offsets are fixed relative to the initial hotspot in each environment so the movement remains visible.')
    return fig


def _b2(windows_data, curves):
    fig, axes = _figure('B2 performance during bursts and recovery of network backlog', 4, 4,
                        (14.9, 12.0), top=.89, bottom=1.62 / 12, left=.093, wspace=.27, hspace=.38)
    x = np.arange(len(PHASES))
    for row in axes:
        for ax in row[1:]:
            ax.sharey(row[0])
            ax.tick_params(labelleft=False)
    for col, duration in enumerate(DURATIONS):
        axes[0, col].set_title(f'{duration}-frame bursts')
        for i, (metric, (label, unit)) in enumerate(METRICS.items()):
            ax = axes[i, col]
            if col == 0:
                ax.set_ylabel(f'{label}\n({unit})')
            ax.axvspan(.7, 1.3, color='#dce1e6', alpha=.65, linewidth=0, zorder=0)
            ax.set(xticks=x, xticklabels=[phase for _, phase in PHASES])
            ax.tick_params(labelbottom=i == len(METRICS) - 1)
            for shift, m in zip(np.linspace(-.19, .19, len(B2_COMPARE)), B2_COMPARE):
                color, style, marker = METHOD_STYLE[m]
                rows = [windows_data[duration, suffix, m, metric] for suffix, _ in PHASES]
                ax.plot(x + shift, [row['mean'] for row in rows], color=color, linestyle=style,
                        marker=marker, markersize=3.5, linewidth=.95)
                for pos, row in zip(x + shift, rows):
                    _interval(ax, pos, row['ci95_low'], row['ci95_high'], color)
        ax = axes[-1, col]
        for m in B2_COMPARE:
            color, style, _ = METHOD_STYLE[m]
            records = curves[duration, m]
            ax.step([row['lag_frames'] for row in records], [row['km_recovered_pct'] for row in records],
                    where='post', color=color, linestyle=style, linewidth=1.3)
            censored = [row for row in records if row['n_right_censored']]
            ax.plot([row['lag_frames'] for row in censored], [row['km_recovered_pct'] for row in censored],
                    '+', color=color, markersize=6)
        horizon = max(len(curves[duration, m]) for m in B2_COMPARE)
        ax.set(xlabel='Frames after burst', ylim=(-3, 105), xlim=(0, horizon))
    axes[-1, 0].set_ylabel('Backlog recovered (%)')
    _method_legend(fig, B2_COMPARE, .942, markers=True)
    _caption(fig, 'Window points average frames, then the two equal-duration bursts, then two environments per seed, then up to five seed means.',
             'Bars show two-sided 95% Student t intervals (df = 4) with five complete seeds. Post 8 and Post 16 start at the first normal frame.',
             'Kaplan–Meier curves show cumulative recovery for 20 episodes per duration and method (2 bursts × 10 environments). + denotes right censoring.',
             'Recovery is the first frame-end backlog at or below the pre-burst 8-frame mean. Lag starts at 1 and follow-up ends before the next burst or at frame 511.')
    return fig


def _write_csv(path, records):
    rows = iter(records)
    first = next(rows)
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, first.keys(), lineterminator='\n')
        writer.writeheader()
        for row in chain((first,), rows):
            writer.writerow({key: value for key, value in row.items() if not _is_missing(value)})


def _is_missing(value):
    return isinstance(value, (float, np.floating)) and not np.isfinite(value)


def main():
    data = _frame_data(OUT)
    traces = {s: _trace_series(s, data[s]) for s in ('B0', 'B1')}
    windows_data = _burst_statistics(OUT)
    events = _recovery_events(data['B2'][BACKLOG])
    curves = {key: list(_km(rows)) for key, rows in events.items()}
    directory = OUT / 'figures'
    if directory.is_symlink():
        raise ValueError(f'Figure directory is a symlink: {directory}')
    directory.mkdir(exist_ok=True)
    previous = os.environ.get('MPLCONFIGDIR')
    with TemporaryDirectory(prefix='.phase3c-dynamic-', dir=directory) as temporary:
        stage = Path(temporary)
        os.environ['MPLCONFIGDIR'] = str(stage / 'mpl')
        try:
            import matplotlib

            matplotlib.use('Agg')
            with matplotlib.rc_context({'pdf.fonttype': 42, 'font.size': 9}):
                for stem, render, args in zip(STEMS, (_b0, _b1, _b2),
                                              ((traces['B0'],), (traces['B1'],), (windows_data, curves))):
                    _save(render(*args), stage, stem)
        finally:
            if previous is None:
                os.environ.pop('MPLCONFIGDIR', None)
            else:
                os.environ['MPLCONFIGDIR'] = previous

        for stem, scenario in zip(STEMS, ('B0', 'B1')):
            _write_csv(stage / f'{stem}_timeseries.csv', _trace_rows(scenario, traces[scenario]))
        _write_csv(stage / f'{STEMS[2]}_windows.csv', windows_data.values())
        _write_csv(stage / f'{STEMS[2]}_events.csv', (row for rows in events.values() for row in rows))
        _write_csv(stage / f'{STEMS[2]}_km.csv', (
            dict(source_csv=f'{STEMS[2]}_events.csv', scenario='B2', duration_frames=duration,
                 method_id=m, method=METHODS[m], **row)
            for (duration, m), rows in curves.items() for row in rows
        ))
        outputs = sorted(path for path in stage.iterdir() if path.is_file())
        for path in outputs:
            if (directory / path.name).is_symlink():
                raise ValueError(f'Figure destination is a symlink: {directory / path.name}')
        for path in outputs:
            path.replace(directory / path.name)
    print(f'Wrote three PDF and 300 dpi PNG pairs and five source CSVs to {directory}')


if __name__ == '__main__':
    main()
