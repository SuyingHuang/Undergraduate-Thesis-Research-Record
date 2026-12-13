"""Render Phase 3C figures 14, 15, 17 and 18 from the formal CSVs.

Run ``python -B -m analysis.phase3c_figures_cf`` from the project root.
Use ``--figure 14`` (repeatable) to render a subset. Figure 15 uses the
optional-user target K and three station quotas q for each CF2 branch when
the replay export includes them (for example, A_k and JSON A_q).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from itertools import combinations, product
from math import fsum
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

import numpy as np

from analysis import phase3b_figures as phase3b
from analysis.phase11_metrics import _stats
from analysis.phase3a_figures import (
    FRAMES, METRICS, REPLICATES, STATIONS, _caption, _figure, _interval, _legend, _number, _save,
)
from analysis.phase3c_inputs import METHODS, OUT, SCENARIOS, binding, sample_frames


BINDINGS = tuple(map(binding, REPLICATES))
SEEDS = tuple(dict.fromkeys(identity['model_seed'] for identity in BINDINGS))
BRANCHES = 'ABCD'
PAIRS = tuple(''.join(pair) for pair in combinations(BRANCHES, 2))
DELTA_FIELDS = tuple(f'delta_{pair}' for pair in PAIRS)
TIE = 1e-12
BIN = 64
PROFILE = ('A0', 'A2', 'A4')
WINDOWS = {'early': (64, 96), 'warm': (288, 320)}
FOCUS = tuple(METHODS[i] for i in (9, 8, 10, 11, 14, 12, 7, 3, 4))
METHOD_COLORS = dict(zip(FOCUS, ('#0072b2', '#4c80a2', '#00865f', '#006349', '#b94800',
                                 '#b86c36', '#5c6570', *(phase3b.COLORS[m] for m in FOCUS[-2:]))))
METHOD_MARKERS = dict(zip(FOCUS, ('o', 's', '^', 'v', 'D', 'P', 'X', '<', '>')))
BRANCH_COLORS = ('#0072b2', '#00865f', '#b94800', '#59636f')
OUTCOME_COLORS = ('#0072b2', '#ced5dd', '#b94800')
CF1 = 'counterfactual_cf1.csv'
CF2 = 'counterfactual_cf2.csv'
LATENCY = 'latency_frames.csv'
PERFORMANCE = 'frame_metrics.csv'
STEMS = {
    '14': '14_cf1_branch_value_and_outcomes',
    '15': '15_cf2_count_allocation_and_interaction',
    '17': '17_serial_latency_components',
    '18': '18_measured_latency_performance_tradeoff',
}


def _rows(name, fields):
    with (OUT / name).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        header = reader.fieldnames or []
        missing = set(fields).difference(header)
        if missing or '' in header or len(set(header)) != len(header):
            raise ValueError(f'{name}: invalid header, missing fields {sorted(missing)}')
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f'{name}:{reader.line_num}: row width differs from header')
            yield row


def _check_binding(row, r, where):
    if any(int(row[key]) != value for key, value in BINDINGS[r].items() if key in row):
        raise ValueError(f'{where}: seed binding differs')


def _flag(raw, where):
    value = _number(raw)
    if value not in (0, 1):
        raise ValueError(f'{where}: expected a binary flag, got {raw!r}')
    return bool(value)


def _allocation_columns(row):
    header = {key.lower(): key for key in row}

    def column(*names):
        return next((header[key] for key in names if key in header), None)

    columns = []
    for b in BRANCHES.lower():
        k = column(f'{b}_k', f'k_{b}', f'k{b}', f'{b}_target_k')
        q = column(f'{b}_q', f'q_{b}', f'q{b}', f'{b}_target_q')
        sites = tuple(column(f'{b}_q{i}', f'{b}_q_{i}', f'{b}_q_bs{i}', f'q_{b}_{i}', f'q_{b}_bs{i}')
                      for i in range(3))
        columns.append((k, q, sites, column(b)))
    if not any(k or q or any(sites) or record for k, q, sites, record in columns):
        return None
    if any(not (k and (q or all(sites)) or record) for k, q, sites, record in columns):
        raise ValueError(f'{CF2}: incomplete branch k/q columns')
    return columns


def _allocation(row, columns, crossed, where):
    targets = []
    for k, q, sites, record in columns:
        if k and (q or all(sites)):
            total = _number(row[k])
            quotas = json.loads(row[q]) if q else [_number(row[key]) for key in sites]
        else:
            branch = json.loads(row[record])
            total, quotas = branch['k'], branch['q']
        if (total not in range(31) or not isinstance(quotas, list) or len(quotas) != 3
                or any(value not in range(11) for value in quotas) or sum(quotas) != total):
            raise ValueError(f'{where}: invalid optional-user target k/q')
        targets.append((total, *quotas))
    ka, kb, kc, kd = (target[0] for target in targets)
    if ka != kb or kc != kd or ((ka >= 7) != (kc >= 7)) != crossed:
        raise ValueError(f'{where}: CF2 branch counts do not match the factorial or threshold flag')
    return np.asarray(targets)


def _cf_data(name):
    groups = {s: [] for s in SCENARIOS}
    missing = {(s, r, f) for s, r in product(SCENARIOS, REPLICATES) for f in sample_frames(s, r)}
    fields = ('scenario', 'replicate_id', 'model_seed', 'frame', 'threshold_crossed', *DELTA_FIELDS)
    columns = None
    for i, row in enumerate(_rows(name, fields)):
        s, r, f = row['scenario'], int(row['replicate_id']), int(row['frame'])
        key = (s, r, f)
        where = f'{name}: {key}'
        if key not in missing:
            raise ValueError(f'{where}: unexpected or duplicate sampled frame')
        missing.remove(key)
        _check_binding(row, r, where)
        if i == 0 and name == CF2:
            columns = _allocation_columns(row)
        crossed = _flag(row['threshold_crossed'], where)
        delta = {pair: _number(row[f'delta_{pair}']) for pair in PAIRS}
        if not np.isfinite(tuple(delta.values())).all() or (name == CF1 and crossed):
            raise ValueError(f'{where}: invalid score difference or CF1 threshold crossing')
        targets = _allocation(row, columns, crossed, where) if columns else None
        groups[s].append((r, f, delta, crossed, targets))
    if missing:
        raise ValueError(f'{name}: {len(missing):,} sampled frames missing, first {min(missing)}')
    return groups


def _estimate(states, value):
    by_rep = defaultdict(list)
    for state in states:
        by_rep[state[0]].append(value(state))
    env = {r: fmean(values) for r, values in by_rep.items()}
    models = {seed: fmean(mean for r, mean in env.items() if BINDINGS[r]['model_seed'] == seed)
              for seed in SEEDS}
    stats = _stats(models.values())
    return dict(n_frames=len(states), n_replicates=len(env), n_model_seeds=stats['n'],
                **{key: stats[key] for key in ('mean', 'ci95_low', 'ci95_high')},
                **{f'model_{seed}': mean for seed, mean in models.items()})


def _plot_interval(ax, x, estimates, color):
    for position, row in zip(x, estimates, strict=True):
        _interval(ax, position, row['ci95_low'], row['ci95_high'], color)


def _layout(title, rows, cols, size, **kwargs):
    return _figure(title, rows, cols, size, bottom=1.55 / size[1], **kwargs)


def _pooled(groups):
    return [state for s in SCENARIOS for state in groups[s]]


def _cf1(groups):
    fig, axes = _layout('CF1 · Four fixed-K0 branches on the M9 Station_K0_SD trajectory',
                        3, 3, (14.8, 10.5), top=.87, left=.095, wspace=.36, hspace=.49)
    labels = ('A  Live features + current head', 'B  Live features + initial Phase 3B head',
              'C  Anchor features + initial Phase 3B head', 'D  M7 Uniform_K0')
    starts = range(0, FRAMES, BIN)
    centers = np.arange(BIN / 2, FRAMES, BIN)
    output = []
    for ax, (s, states) in zip(axes.flat, groups.items()):
        for b, label, color in zip(BRANCHES, labels, BRANCH_COLORS):
            estimates = []
            for start in starts:
                selected = [state for state in states if start <= state[1] < start + BIN]
                stats = _estimate(selected, lambda state: 0. if b == 'D' else state[2][b + 'D'])
                estimates.append(stats)
                output.append(dict(source=CF1, panel='time', scenario=s, frame_start=start,
                                   frame_stop=start + BIN, branch=b, branch_label=label,
                                   metric='score_D_minus_branch', **stats))
            ax.plot(centers, [row['mean'] for row in estimates], color=color, marker='o',
                    markersize=3, linewidth=1.2, linestyle='--' if b == 'D' else '-', label=label)
            if b != 'D':
                _plot_interval(ax, centers, estimates, color)
        ax.set(title=s, xlim=(0, FRAMES), xticks=np.arange(0, FRAMES + 1, 128), xlabel='Frame index',
               ylabel='Score gain (DPP objective units)')
    _legend(fig, *axes[0, 0].get_legend_handles_labels(), 2, y=.942)

    ax = axes[-1, -1]
    y = np.arange(len(PAIRS))
    pooled = _pooled(groups)
    for s, states in (('all', pooled), *groups.items()):
        left = np.zeros(len(PAIRS))
        deltas = np.asarray([[state[2][pair] for pair in PAIRS] for state in states])
        for outcome, mask, color in zip(('first_wins', 'tie', 'second_wins'),
                                        (deltas > TIE, abs(deltas) <= TIE, deltas < -TIE),
                                        OUTCOME_COLORS):
            counts = mask.sum(axis=0)
            rates = 100 * counts / len(states)
            for pair, count, rate in zip(PAIRS, counts, rates):
                output.append(dict(source=CF1, panel='outcomes', scenario=s, pair=pair,
                                   outcome=outcome, n_frames=len(states), count=count, percent=rate))
            if s == 'all':
                ax.barh(y, rates, left=left, color=color, height=.64)
                for pos, origin, rate in zip(y, left, rates):
                    if rate >= 14:
                        ax.text(origin + rate / 2, pos, f'{rate:.0f}%', ha='center', va='center',
                                color='#182c41' if outcome == 'tie' else 'white', fontsize=8)
                left += rates
    ax.set(title=f'First wins / tie / second wins · n={len(pooled):,} pooled states',
           xlabel='Sampled states (%)', xlim=(0, 100), yticks=y, yticklabels=list(PAIRS),
           ylim=(len(PAIRS) - .5, -.5))
    ax.grid(axis='y', visible=False)
    _caption(fig, 'Each 64-frame bin contains 80 sampled states per scenario. Points average frames within environment, then two environments within each of five models.',
             'Bars give two-sided 95% Student t intervals across the five model means (df = 4). Score gain is D minus the branch score, with larger gains better.',
             'Blue, gray and orange count first-branch wins, ties (absolute score difference ≤ 10⁻¹²) and second-branch wins. All branches share the mother sorting, logits, K0 and priorities.')
    return fig, output


CLOCKS = (*phase3b.CLOCKS, 'anchor_ms', 'probability_ms', 'backbone_train_ms', 'feature_ms', 'head_train_ms')
REQUIRED_CLOCKS = ('frame_elapsed_ms', 'decision_ms', 'candidate_generation_ms', 'score_batch_ms', 'commit_ms')
NESTED = {
    'candidate_generation_ms': ('quota_decode_ms', 'gate_ms', 'budget_ms'),
    'decision_ms': ('dnn_forward_ms', 'anchor_ms', 'quota_head_ms', 'probability_ms',
                    'candidate_generation_ms', 'score_batch_ms'),
    'training_ms': ('backbone_train_ms', 'feature_ms', 'head_train_ms'),
    'frame_elapsed_ms': ('decision_ms', 'training_ms', 'commit_ms'),
}
COMPONENTS = {
    'dnn_forward_ms': ('Backbone forward', '#4076a8'),
    'anchor_ms': ('Anchor forward', '#80a7cb'),
    'quota_head_ms': ('Quota head', '#8653a3'),
    'probability_ms': ('Quota probabilities', '#c4a0d5'),
    'quota_decode_ms': ('Quota decoding', '#62b5be'),
    'gate_budget_ms': ('Gate and budget', '#e0a336'),
    'other_candidate_generation_ms': ('Other candidate generation', '#b9702b'),
    'score_batch_ms': ('Batch scoring', '#3c9366'),
    'other_decision_ms': ('Other decision time', '#a0c6a3'),
    'backbone_train_ms': ('Backbone training', '#a64859'),
    'feature_ms': ('Feature recomputation', '#d48686'),
    'head_train_ms': ('Head training', '#edaaa0'),
    'other_training_ms': ('Other training time', '#d7a56b'),
    'commit_ms': ('Commit', '#735a85'),
    'other_frame_elapsed_ms': ('Other frame time', '#a8b1bb'),
}


def _latency_data():
    data = defaultdict(dict)
    fields = ('scenario', 'method', 'window', 'replicate_id', 'model_seed', 'frame', 'is_update', *CLOCKS)
    for row in _rows(LATENCY, fields):
        s, w, m, f = row['scenario'], row['window'], row['method'], int(row['frame'])
        key = (s, w, m)
        where = f'{LATENCY}: {(*key, f)}'
        if (s not in PROFILE or w not in WINDOWS or m not in METHODS or int(row['replicate_id']) != 0
                or f not in range(*WINDOWS[w]) or f in data[key]):
            raise ValueError(f'{where}: unexpected or duplicate profile frame')
        _check_binding(row, 0, where)
        update = _flag(row['is_update'], where)
        clocks = {field: _number(row.get(field, '')) for field in (*CLOCKS, 'budget_ms')}
        required = (*REQUIRED_CLOCKS, 'training_ms') if update else REQUIRED_CLOCKS
        if any(v < 0 for v in clocks.values()) or any(not np.isfinite(clocks[k]) for k in required):
            raise ValueError(f'{where}: invalid profile clock')
        # Blank subclocks represent inapplicable components. Compute all residuals
        # from the original parents, then chart the disjoint leaves and residuals.
        clocks = {k: v if np.isfinite(v) else 0. for k, v in clocks.items()}
        for parent, children in NESTED.items():
            clocks[f'other_{parent}'] = clocks[parent] - fsum(clocks[k] for k in children)
        clocks['gate_budget_ms'] = clocks['gate_ms'] + clocks['budget_ms']
        data[key][f] = dict(is_update=update, **clocks)

    measured = set(FOCUS) | {key[-1] for key in data}
    for key in product(PROFILE, WINDOWS, (m for m in METHODS if m in measured)):
        if set(data.get(key, ())) != set(range(*WINDOWS[key[1]])):
            raise ValueError(f'{LATENCY}: incomplete profile window {key}')
    return dict(data)


def _profile_metadata(key):
    s, w, m = key
    start, stop = WINDOWS[w]
    return dict(scenario=s, method=m, method_id=f'M{METHODS.index(m)}', window=w,
                frame_start=start, frame_stop=stop, in_figure=m in FOCUS, **BINDINGS[0])


def _latency_summary(data):
    means, output = {}, []
    for key, frames in data.items():
        rows = tuple(frames.values())
        for scope, selected in (('all', rows), ('update', [r for r in rows if r['is_update']]),
                                ('non_update', [r for r in rows if not r['is_update']])):
            if not selected:
                continue
            elapsed = [r['frame_elapsed_ms'] for r in selected]
            p50, p95 = np.percentile(elapsed, (50, 95))
            mean = {f'mean_{field}': fmean(r[field] for r in selected)
                    for field in (*COMPONENTS, *NESTED)}
            row = dict(source=LATENCY, **_profile_metadata(key), frame_group=scope,
                       n_frames=len(selected), n_updates=sum(r['is_update'] for r in selected),
                       p50_frame_elapsed_ms=p50, p95_frame_elapsed_ms=p95, **mean)
            output.append(row)
            if scope == 'all':
                means[key] = row
    return means, output


def _components(data):
    fig, axes = _layout('Serial deployment time by phase and measured update component',
                        3, 2, (15.0, 11.8), top=.81, left=.20, wspace=.15, hspace=.45)
    means, output = _latency_summary(data)
    y = np.arange(len(FOCUS))
    for i, s in enumerate(PROFILE):
        for j, (w, (start, stop)) in enumerate(WINDOWS.items()):
            ax = axes[i, j]
            rows = [means[s, w, m] for m in FOCUS]
            positive, negative = np.zeros(len(y)), np.zeros(len(y))
            for field, (label, color) in COMPONENTS.items():
                values = np.asarray([row[f'mean_{field}'] for row in rows])
                ax.barh(y, values, left=np.where(values >= 0, positive, negative), color=color,
                        edgecolor='white', linewidth=.22, height=.65, label=label)
                positive += np.maximum(values, 0)
                negative += np.minimum(values, 0)
            ax.plot([row['mean_frame_elapsed_ms'] for row in rows], y, '|', color='#182c41',
                    markersize=10, linestyle='None', label='Measured total mean')
            ax.set(title=f'{s} · {w.capitalize()} [{start}, {stop})', xlabel='Wall-clock time per frame (ms)',
                   yticks=y, yticklabels=[f'{row["method_id"]}  {m}' for m, row in zip(FOCUS, rows)] if j == 0
                   else [''] * len(y), ylim=(len(y) - .5, -.5))
            ax.grid(axis='y', visible=False)
            ax.grid(axis='x', alpha=.22)
        limits = [ax.get_xlim() for ax in axes[i]]
        for ax in axes[i]:
            ax.set_xlim(min(lo for lo, _ in limits), max(hi for _, hi in limits))
    _legend(fig, *axes[0, 0].get_legend_handles_labels(), 4, y=.944)
    _caption(fig, 'Each bar averages all 32 measured frames for replicate 0 in its scenario and window. Update-only and non-update means and frame counts are in the source table.',
             'Each child clock contributes once within its parent. Signed residuals reconcile to the measured total. For M4 C_trueDPP_b16, generation can include scheduling time.',
             'The profile uses one replicate. The aggregate CSV reports the empirical frame-time 95th percentile and no confidence interval.')
    return fig, output


def _matched_metrics(data):
    expected = {(s, m, f): w for (s, w, m), frames in data.items() for f in frames}
    seen = set()
    matched = defaultdict(list)
    fields = ('scenario', 'method', 'replicate_id', 'model_seed', 'frame', *METRICS)
    for row in _rows(PERFORMANCE, fields):
        s, m = row['scenario'], row['method']
        if s not in PROFILE or int(row['replicate_id']) != 0:
            continue
        f = int(row['frame'])
        key = (s, m, f)
        w = expected.get(key)
        if w is None:
            continue
        where = f'{PERFORMANCE}: {key}'
        if key in seen:
            raise ValueError(f'{where}: duplicate matched frame')
        seen.add(key)
        _check_binding(row, 0, where)
        values = tuple(_number(row[metric]) for metric in METRICS)
        if not np.isfinite(values).all():
            raise ValueError(f'{where}: invalid matched metric')
        matched[s, w, m].append(values)
    if missing := expected.keys() - seen:
        raise ValueError(f'{PERFORMANCE}: {len(missing):,} timed frames missing, first {min(missing)}')
    return matched


def _tradeoff(data):
    from matplotlib.lines import Line2D

    matched = _matched_metrics(data)
    rows = {key: dict(latency_source=LATENCY, performance_source=PERFORMANCE,
                      **_profile_metadata(key), n_frames=len(values),
                      mean_frame_elapsed_ms=fmean(row['frame_elapsed_ms'] for row in data[key].values()),
                      **{f'mean_{metric}': fmean(samples)
                         for metric, samples in zip(METRICS, zip(*values), strict=True)})
            for key, values in matched.items()}
    if any(row['mean_frame_elapsed_ms'] <= 0 for row in rows.values()):
        raise ValueError(f'{LATENCY}: mean elapsed time must be positive for the log scale')
    fig, axes = _layout('Measured deployment time and matched-frame performance',
                        3, 3, (14.3, 10.3), top=.81, left=.095, wspace=.37, hspace=.56)
    for panels, s in zip(axes, PROFILE):
        for ax, (metric, (label, unit)) in zip(panels, METRICS.items()):
            for m in FOCUS:
                points = [rows[s, w, m] for w in WINDOWS]
                x = [point['mean_frame_elapsed_ms'] for point in points]
                y = [point[f'mean_{metric}'] for point in points]
                color, mark = METHOD_COLORS[m], METHOD_MARKERS[m]
                ax.plot(x, y, color=color, alpha=.48, linewidth=.8)
                ax.scatter(x, y, facecolors=['white', color], edgecolors=color, marker=mark,
                           linewidths=1.1, s=35, zorder=3)
            ax.set(title=f'{s} · {label}', xlabel='End-to-end frame time (ms, log scale)', ylabel=unit,
                   xscale='log')
            ax.margins(x=.13, y=.13)
    handles = [Line2D([], [], color=METHOD_COLORS[m], marker=METHOD_MARKERS[m], linestyle='None') for m in FOCUS]
    _legend(fig, handles, [f'M{METHODS.index(m)}  {m}' for m in FOCUS], 3, y=.945)
    windows = [Line2D([], [], marker='o', markeredgecolor='#263641', markerfacecolor=color,
                      linestyle='None') for color in ('white', '#263641')]
    _legend(fig, windows, ['Early [64, 96)', 'Warm [288, 320)'], 2, y=.86)
    _caption(fig, 'Each point is an arithmetic mean of the same 32 frames in replicate 0. The x-axis uses measured serial wall-clock frame time, including update frames.',
             'Delay penalty, frame-end network backlog and base-station (BS) energy use the matching formal trajectory frames. Lines join windows for the same method.',
             'Each point represents one replicate and has no confidence interval.')
    return fig, list(rows.values())


def _write_table(path, rows):
    fields = tuple(dict.fromkeys(field for row in rows for field in row))
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--figure', action='append', choices=STEMS,
                        help='render this figure number (repeatable, default: all four)')
    selected = tuple(dict.fromkeys(parser.parse_args(argv).figure or STEMS))
    directory = OUT / 'figures'
    if directory.is_symlink():
        raise ValueError(f'Figure directory is a symlink: {directory}')
    for number, suffix in product(selected, ('.pdf', '.png', '.csv')):
        path = directory / (STEMS[number] + suffix)
        if path.is_symlink():
            raise ValueError(f'Figure destination is a symlink: {path}')

    latency = None
    builders = {
        '14': lambda: _cf1(_cf_data(CF1)), '15': lambda: _cf2(_cf_data(CF2)),
        '17': lambda: _components(latency), '18': lambda: _tradeoff(latency),
    }
    directory.mkdir(exist_ok=True)
    previous = os.environ.get('MPLCONFIGDIR')
    with TemporaryDirectory(prefix='.mpl-', dir=directory) as config:
        os.environ['MPLCONFIGDIR'] = config
        try:
            import matplotlib

            matplotlib.use('Agg')
            staging = Path(config)
            with matplotlib.rc_context({'pdf.fonttype': 42, 'font.size': 9}):
                for number in selected:
                    if number in ('17', '18') and latency is None:
                        latency = _latency_data()
                    stem = STEMS[number]
                    fig, rows = builders[number]()
                    _save(fig, staging, stem)
                    _write_table(staging / (stem + '.csv'), rows)
                    for suffix in ('.pdf', '.png', '.csv'):
                        name = stem + suffix
                        (staging / name).replace(directory / name)
        finally:
            if previous is None:
                os.environ.pop('MPLCONFIGDIR', None)
            else:
                os.environ['MPLCONFIGDIR'] = previous
    print(f'Wrote {len(selected)} figures (PDF, 300 dpi PNG and aggregate CSV) to {directory}')


def _cf2(groups):
    from matplotlib.lines import Line2D

    fig, axes = _layout('CF2 · Count and station allocation on the M12 Station_QSum trajectory',
                        2, 2, (13.8, 9.4), top=.86, left=.09, wspace=.31, hspace=.46)
    totals, sites, effects, threshold = axes.flat
    labels = ('A  Live count + Live µ', 'B  Live count + Anchor µ',
              'C  Anchor count + Live µ', 'D  Anchor count + Anchor µ')
    pooled = _pooled(groups)
    targets_available = pooled[0][-1] is not None
    scopes = {'all': pooled, **groups}
    per_scope = defaultdict(dict)
    output = []
    contrasts = {
        'Anchor count': lambda d: (d['AC'] + d['BD']) / 2,
        'Anchor µ': lambda d: (d['AB'] + d['CD']) / 2,
        'Interaction': lambda d: d['AB'] - d['CD'],
    }
    for s, states in scopes.items():
        def record(metric, value, branch=''):
            stats = _estimate(states, value)
            per_scope[metric, branch][s] = stats
            output.append(dict(source=CF2, scenario=s, metric=metric, branch=branch,
                               branch_label=labels[BRANCHES.index(branch)] if branch else '',
                               branch_kq_available=targets_available, **stats))

        if targets_available:
            for i, b in enumerate(BRANCHES):
                for j, metric in enumerate(('k', 'q_bs0', 'q_bs1', 'q_bs2')):
                    record(metric, lambda state: state[-1][i, j], b)
        for metric, contrast in contrasts.items():
            record(metric, lambda state: contrast(state[2]))
        count = sum(state[3] for state in states)
        percent = 100 * count / len(states)
        output.append(dict(source=CF2, scenario=s, metric='threshold_crossed', branch_kq_available=targets_available,
                           n_frames=len(states), count=count, percent=percent))
        per_scope['threshold_crossed', ''][s] = percent

    x = np.arange(len(SCENARIOS))
    if targets_available:
        for b, label, color in zip(BRANCHES, labels, BRANCH_COLORS):
            offset = (BRANCHES.index(b) - 1.5) * .19
            estimates = [per_scope[f'q_bs{i}', b]['all'] for i in range(3)]
            pos = np.arange(3) + offset
            sites.bar(pos, [row['mean'] for row in estimates], .17, color=color, label=label)
            _plot_interval(sites, pos, estimates, '#263641')
        for b, label, color in (('A', 'A / B · Live count', BRANCH_COLORS[0]),
                                ('C', 'C / D · Anchor count', BRANCH_COLORS[2])):
            estimates = [per_scope['k', b][s] for s in SCENARIOS]
            pos = x + (-.08 if b == 'A' else .08)
            totals.plot(pos, [row['mean'] for row in estimates], 'o-', color=color,
                        markersize=4, linewidth=1, label=label)
            _plot_interval(totals, pos, estimates, color)
        totals.set(ylabel='Optional satellite users per state', xticks=x, xticklabels=SCENARIOS)
        totals.legend(loc='best', frameon=False, fontsize=8)
        sites.set(ylabel='Optional satellite users per state', xticks=np.arange(3),
                  xticklabels=[f'BS {i}' for i in range(3)])
    else:
        print(f'{CF2}: branch k/q fields are absent; figure 15 has two unavailable panels.', file=sys.stderr)
        for ax in (totals, sites):
            ax.set_axis_off()
            ax.text(.5, .5, 'Branch target counts and quotas are absent from the replay CSV.',
                    ha='center', va='center', transform=ax.transAxes)
    totals.set_title('Total target count by scenario')
    sites.set_title('Station target quota · Pooled scenarios')
    handles = [Line2D([], [], color=color, marker='s', linestyle='None') for color in BRANCH_COLORS]
    _legend(fig, handles, labels, 4, y=.935)

    effects.axhline(0, color='#62707d', linewidth=.8)
    for i, (metric, color) in enumerate(zip(contrasts, STATIONS)):
        pos = x + (i - 1) * .19
        estimates = [per_scope[metric, ''][s] for s in SCENARIOS]
        effects.plot(pos, [row['mean'] for row in estimates], 'o', color=color, markersize=4, label=metric)
        _plot_interval(effects, pos, estimates, color)
    effects.legend(loc='best', frameon=False, fontsize=8)
    effects.set(title='Paired score effects', ylabel='Score change (DPP objective units)',
                xticks=x, xticklabels=SCENARIOS)
    scope_labels = (*SCENARIOS, 'all')
    rates = [per_scope['threshold_crossed', ''][s] for s in scope_labels]
    threshold.bar(np.arange(len(rates)), rates, color=[*(['#0072b2'] * len(SCENARIOS)), '#59636f'])
    for pos, rate in enumerate(rates):
        threshold.annotate(f'{rate:.1f}%', (pos, rate), xytext=(0, 4), textcoords='offset points',
                           ha='center', fontsize=8)
    threshold.set(title='Live and anchor counts straddle K = 7', ylabel='Sampled states (%)',
                  xticks=np.arange(len(rates)), xticklabels=(*SCENARIOS, 'Pooled'),
                  ylim=(0, min(110, max(5, max(rates) * 1.19))))
    _caption(fig, 'All branches use the fixed initial Phase 3B head and mother ranking, logits, K0 and priorities. K and q are first-round targets for optional satellite users.',
             '640 states per scenario, 5,120 pooled. Points and quota bars average frames within environment, then two environments within each of five models. Intervals are two-sided 95% Student t (df = 4).',
             'Score effects compare anchor with live, averaging over the other input. Interaction is (B − A) − (D − C). Crossing rates use raw state counts.')
    return fig, output


if __name__ == '__main__':
    main()
