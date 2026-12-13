"""Render Phase 3D offline mechanism figures 13–19 from the published CSVs.

Run python -m analysis.phase3d_figures_cf. Repeat --figure to render a subset.
Each figure has a PDF, a 300 dpi PNG and a CSV of the plotted values.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict
from itertools import permutations, product
from math import isclose, isfinite, sqrt
from pathlib import Path
from statistics import fmean, pstdev, stdev
from tempfile import TemporaryDirectory
from textwrap import fill

import numpy as np

from analysis.phase11_metrics import _stats
from analysis.phase3a_figures import REPLICATES, _caption, _figure, _interval, _legend, _number, _save
from analysis.phase3b_figures import MARKERS
from analysis.phase3c_figures_cf import BRANCH_COLORS, _write_table
from analysis.phase3d_inputs import C, HEAD, METHODS, N, OUT, SCENARIOS, binding, exact_frame, sample_frames


IDS = {method: f'{prefix}{i}' for prefix, methods in (('C', C), ('N', N))
       for i, method in enumerate(methods)}
NAMES = dict(zip(METHODS, (
    'True DPP Station Blocks', 'Station Block Rotation', 'Station Interleaving',
    'Station Interleaving with Rotation', 'Station Interleaving with Station and User Rotation',
    'Baseline', 'Gated Search with Duplicate Removal', 'MultiScale Global Ranking (K0)',
    'Uniform Quota (K0)', 'Pressure Quota (K0)', 'Learned Station Quota (K0)',
    'Global Ranking (K4)', 'Uniform Quota (K4)', 'Pressure Quota (K4)',
    'Learned Station Quota (K4)',
), strict=True))
TEACHERS = (C[0], C[3])
BRANCHES = tuple(IDS[method] for method in C)
ORDERS = tuple(permutations(range(3)))
MODES = ('block', 'interleave')
BINDINGS = {r: binding(r) for r in REPLICATES}
TOL = 1e-12
DPP = 'True DPP objective units'
CF1 = 'cf1_teacher_order.csv'
ORDER = 'teacher_order_sensitivity.csv'
CF2 = 'cf2_quota_allocation.csv'
WITHIN = 'cf3_within_station.csv'
CROSS = 'cf3_cross_station.csv'
EXACT = 'conditional_oracle.csv'
SEARCH = 'conditional_oracle_search.csv'
COMPARISON = 'teacher_neural_comparison.csv'
OFFLINE = 'Legacy S1 · offline mechanism analysis on fixed mother states'
UNITS = ('Means weight frames within each scenario and replicate, then scenarios within replicate.',
         'Teacher bars are 95% Student t intervals across 10 environment means (df = 9).',
         'Neural bars are 95% Student t intervals across 5 model means (df = 4), with equal weight per available environment within model.')
STEMS = {
    '13': '13_teacher_visit_order',
    '14': '14_quota_allocation_value',
    '15': '15_within_and_cross_station_exchanges',
    '16': '16_within_station_regret_before_after_search',
    '17': '17_conditional_rank_percentile',
    '18': '18_conditional_ideal_candidate_search',
    '19': '19_teacher_neural_same_state',
}


def _label(method):
    return f'{IDS[method]} {NAMES[method]}'


def _keys(mothers, *, exact=False, suffixes=((),)):
    for s, r, mother in product(SCENARIOS, REPLICATES, mothers):
        frames = (exact_frame(s, r),) if exact else sample_frames(s, r)
        for f, suffix in product(frames, suffixes):
            yield s, r, mother, f, *suffix


def _read(out, name, expected, fields, parse, *, fixed_mother=None, identify=lambda row: ()):
    """Validate the full frozen key set while retaining only plotting data."""
    path = out / name
    expected = set(expected)
    data = {}
    identity = ('scenario', 'replicate_id', 'frame')
    if fixed_mother is None:
        identity += ('method',)
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        header = reader.fieldnames or []
        missing = set((*identity, *fields)).difference(header)
        if missing:
            raise ValueError(f'{path}: missing columns {", ".join(sorted(missing))}')
        if '' in header or len(header) != len(set(header)):
            raise ValueError(f'{path}: blank or duplicate column names')
        try:
            for row in reader:
                where = f'{path}:{reader.line_num}'
                try:
                    if None in row or None in row.values():
                        raise ValueError('row width differs from header')
                    r = int(row['replicate_id'])
                    key = (row['scenario'], r, row.get('method', fixed_mother),
                           int(row['frame']), *identify(row))
                    if key not in expected or key in data:
                        raise ValueError(f'unexpected or duplicate state {key}')
                    if any(int(row[k]) != v for k, v in BINDINGS[r].items() if k in row):
                        raise ValueError(f'seed binding differs for {key}')
                    data[key] = parse(row)
                except (KeyError, TypeError, ValueError, OverflowError) as exc:
                    raise ValueError(f'{where}: {exc}') from exc
        except csv.Error as exc:
            raise ValueError(f'{path}:{reader.line_num}: {exc}') from exc
    if missing := expected.difference(data):
        raise ValueError(f'{path}: {len(missing):,} sampled rows missing, first {min(missing)}')
    return data


def _num(row, field):
    raw = row[field]
    value = _number(raw) if isinstance(raw, str) else float(raw)
    if not isfinite(value):
        raise ValueError(f'{field} must be finite')
    return value


def _count(row, field):
    value = _num(row, field)
    if value < 0 or not value.is_integer():
        raise ValueError(f'{field} must be a nonnegative integer')
    return int(value)


def _flag(row, field):
    value = _count(row, field)
    if value not in (0, 1):
        raise ValueError(f'{field} must be a binary flag')
    return value


def _mask(value):
    mask = np.asarray(value)
    if mask.shape != (3, 10) or not np.isin(mask, (0, 1)).all():
        raise ValueError('expected a binary 3-by-10 routing mask')
    return tuple(map(tuple, value))


def _branch(row, field):
    branch = json.loads(row[field])
    _num(branch, 'score')
    if not 1 <= _count(branch, 'used') <= 16:
        raise ValueError(f'{field}: candidate evaluation count outside budget 16')
    return branch


def _same(a, b, field):
    if not isclose(a, b, rel_tol=1e-9, abs_tol=1e-10):
        raise ValueError(f'{field}: inconsistent values {a} and {b}')


def _values(data, fn, *, mother=None, suffix=None):
    return {key: fn(value) for key, value in data.items()
            if (mother is None or key[2] == mother) and (suffix is None or key[4:] == suffix)}


def _estimate(values, teacher):
    episodes = defaultdict(list)
    for (s, r, *_), value in values.items():
        if value is not None:
            episodes[s, r].append(float(value))
    by_rep = defaultdict(list)
    for (_, r), frames in episodes.items():
        by_rep[r].append(fmean(frames))
    rep = {r: fmean(means) for r, means in by_rep.items()}
    by_seed = defaultdict(list)
    for r, mean in rep.items():
        by_seed[BINDINGS[r]['model_seed']].append(mean)
    model = {seed: fmean(means) for seed, means in by_seed.items()}
    if teacher:
        mean = fmean(rep.values()) if rep else None
        width = 2.2621571628 * stdev(rep.values()) / sqrt(10) if len(rep) == 10 else None
        low, high = (mean - width, mean + width) if width is not None else (None, None)
    else:
        stats = _stats(model.values())
        mean, low, high = (stats[k] for k in ('mean', 'ci95_low', 'ci95_high'))
    return dict(n_sampled_states=len(values), n_states=sum(map(len, episodes.values())),
                n_episodes=len(episodes), n_scenarios=len({s for s, _ in episodes}),
                n_replicates=len(rep), n_model_seeds=None if teacher else len(model),
                n_interval_units=len(rep) if teacher else len(model),
                interval_unit='environment replicate' if teacher else 'model seed',
                interval='two-sided 95% Student t' if low is not None else 'none',
                mean=mean, ci95_low=low, ci95_high=high,
                **{f'rep_{r}': rep[r] for r in sorted(rep)},
                **{f'model_{seed}': model[seed] for seed in sorted(model) if not teacher})


def _means(ax, table, title, source, categories, series, ylabel, *,
           fields, zero=False, legend=False, methods=None):
    """Draw grouped means and write the exact plotted estimates and denominators."""
    x = np.arange(len(categories))
    for i, (label, mother, groups) in enumerate(series):
        offset = (i - (len(series) - 1) / 2) * .18
        color, marker = BRANCH_COLORS[i], tuple(MARKERS.values())[i]
        points = []
        for j, (category, values) in enumerate(zip(categories, groups, strict=True)):
            stat = _estimate(values, mother in C)
            method = methods[j] if methods else None
            points.append(stat['mean'])
            table.append(dict(source=source, source_fields=fields, panel=title,
                              category=category.replace('\n', ' '),
                              method_id=IDS.get(method), method=method, method_name=NAMES.get(method),
                              series=label, mother_id=IDS[mother], mother_method=mother,
                              mother_method_name=NAMES[mother], axis=ylabel.replace('\n', ' '),
                              **stat))
            pos = x[j] + offset
            if stat['mean'] is None:
                ax.text(pos, .04, 'n=0', ha='center', transform=ax.get_xaxis_transform(), fontsize=8)
                continue
            low, high = stat['ci95_low'], stat['ci95_high']
            if low is not None:
                _interval(ax, pos, low, high, color)
        ax.plot(x + offset, points, linestyle='None', marker=marker, markersize=5, color=color,
                label=label)
    if zero:
        ax.axhline(0, color='#65707c', linewidth=.8, zorder=0)
    ax.set(title=title, ylabel=ylabel, xticks=x, xticklabels=categories, xlim=(-.55, len(x) - .45))
    if legend:
        ax.legend(loc='upper center', bbox_to_anchor=(.5, -.20), ncol=2, frameon=False, fontsize=8)


def _figure13(out):
    def scores(row):
        return {name: _num(_branch(row, name), 'score') for name in BRANCHES}

    def order_row(row):
        score = _num(row, 'score')
        _same(score, _num(_branch(row, 'branch'), 'score'), 'permutation score')
        counts = []
        for field in visit_fields:
            values = json.loads(row[field])
            if len(values) != 3:
                raise ValueError(f'{field} must contain one count per station')
            counts.append(tuple(_count(dict(value=value), 'value') for value in values))
        return score, counts

    visit_fields = ('scored_by_station', 'accepted_by_station')
    trials = _read(out, CF1, _keys(TEACHERS), BRANCHES, scores)
    orders = _read(out, ORDER, _keys(C[:1], exact=True, suffixes=tuple(product(MODES, ORDERS))),
                   ('mode', 'permutation', 'score', 'branch', *visit_fields), order_row,
                   fixed_mother=C[0], identify=lambda r: (r['mode'], tuple(json.loads(r['permutation']))))
    fig, axes = _figure('13 · Teacher visit order on fixed states', 2, 2, (14.6, 10.6),
                        left=.09, top=.89, bottom=.24, wspace=.30, hspace=.82)
    rows = []
    _means(axes[0, 0], rows, 'A  Visit-order branch value', CF1, BRANCHES,
           [(_label(m), m, [_values(trials, lambda v: v['C0'] - v[b], mother=m) for b in BRANCHES])
            for m in TEACHERS], f'C0 minus branch score\n({DPP})',
           fields='C0.score through C4.score', zero=True, legend=True, methods=C)

    series = {mode: {key: [orders[(*key, mode, p)] for p in ORDERS]
                     for key in _keys(C[:1], exact=True)} for mode in MODES}
    mode_labels = (_label(C[0]), _label(C[2]))
    order_labels = ['–'.join(str(i + 1) for i in p) for p in ORDERS]
    _means(axes[0, 1], rows, 'B  Permutations of station order', ORDER, order_labels,
           [(label, C[0], [_values(series[mode], lambda v: v[0][0] - v[i][0]) for i in range(6)])
            for label, mode in zip(mode_labels, MODES)], f'1–2–3 minus permutation score\n({DPP})',
           fields='mode, permutation, score', zero=True, legend=True)
    _means(axes[1, 0], rows, 'C  Score dispersion over six permutations', ORDER,
           ('Range', 'Population SD'),
           [(label, C[0], [_values(series[mode], lambda v: fn([score for score, _ in v]))
                          for fn in (lambda v: max(v) - min(v), pstdev)])
            for label, mode in zip(mode_labels, MODES)], f'Within-state dispersion\n({DPP})',
           fields='mode, permutation, score', legend=True)
    _means(axes[1, 1], rows, 'D  Scoring and acceptance by station position', ORDER,
           ('First', 'Second', 'Third'),
           [(f'{label} · {metric}', C[0],
             [_values(series[mode], lambda v: fmean(counts[i][p[pos]]
                                                   for p, (_, counts) in zip(ORDERS, v)))
              for pos in range(3)])
            for label, mode in zip(mode_labels, MODES) for i, metric in enumerate(('scored', 'accepted'))],
           'Candidates per position per permutation',
           fields='mode, permutation, scored_by_station, accepted_by_station', legend=True)
    _caption(fig, OFFLINE,
             'A uses 5,120 states per mother. B–D use the same 80 C0 states with six permutations per mode. Each search has a budget of 16.',
             'A and B use paired score gains, positive favors the alternative. D averages counts at each position across the six orders.',
             *UNITS[:2],
             'C0 True DPP Station Blocks  ·  C1 Station Block Rotation  ·  C2 Station Interleaving',
             'C3 Station Interleaving with Rotation  ·  C4 Station Interleaving with Station and User Rotation')
    return fig, rows


def _quota(branch):
    q = branch['q']
    if len(q) != 3 or any(type(x) is not int or not 0 <= x <= 10 for x in q):
        raise ValueError('quota must contain three optional-user counts')
    if sum(q) != _count(branch, 'k'):
        raise ValueError('station quotas do not sum to optional K')
    return tuple(q)


def _figure14(out):
    def parse(row):
        branches = [_branch(row, b) for b in 'ABCD']
        if len({sum(_quota(b)) for b in branches}) != 1:
            raise ValueError('CF2 branches differ in optional K')
        return tuple((_num(b, 'target_score'), _num(b, 'score')) for b in branches)

    data = _read(out, CF2, _keys(HEAD), tuple('ABCD'), parse)
    fig, (axes,) = _figure('14 · Value of quota allocation at fixed optional K', cols=2,
                           size=(13.6, 5.9), top=.78, bottom=.27)
    rows = []
    for ax, mother, methods in zip(axes, HEAD, (N[2:6], N[6:10]), strict=True):
        categories = [f'{IDS[m]}\n{fill(NAMES[m], width=19)}' for m in methods]
        _means(ax, rows, f'Mother · {_label(mother)}', CF2, categories,
               [(stage, mother, [_values(data, lambda v: v[0][i] - v[j][i], mother=mother)
                                 for j in range(4)])
                for i, stage in enumerate(('Quota target', 'Search final'))],
               f'Global minus branch score\n({DPP})',
               fields='A–D target_score, score', zero=True, methods=methods)
    _legend(fig, *axes[0].get_legend_handles_labels(), 2, y=.91)
    _caption(fig, OFFLINE,
             '5,120 paired states per mother. Each branch shares its mother’s optional-user K and ranking. The final search uses a budget of 16.',
             'Positive values favor the branch over the global ranking at the same stage.',
             UNITS[0], UNITS[2])
    return fig, rows


def _gain(row, field):
    value = _num(row, field)
    if value < -TOL:
        raise ValueError(f'{field} must be nonnegative')
    return max(0., value)


def _matched(row, field, count, exhaustive):
    raw = row[field].strip()
    if not count:
        # No equal-size nonempty draw exists on this state.
        if raw.lower() not in ('', '[]', 'na', 'n/a', 'none', 'nan', 'null'):
            _same(_gain(row, field), 0., field)
        return None
    if raw.startswith('['):
        draws = json.loads(raw)
        if len(draws) != 100:
            raise ValueError(f'{field} must contain 100 draw results')
        value = fmean(_gain({'draw': draw}, 'draw') for draw in draws)
    else:
        value = _gain(row, field)
    if value > exhaustive and not isclose(value, exhaustive, rel_tol=1e-9, abs_tol=1e-10):
        raise ValueError(f'{field} exceeds the exhaustive gain')
    return value


def _figure15(out):
    def parse(row):
        counts = [_count(row, f'{kind}_count') for kind in kinds]
        gains = [_gain(row, f'{kind}_regret') for kind in kinds]
        _same(_gain(row, 'any_regret'), max(gains), 'best gain from either pool')
        for count, gain in zip(counts, gains):
            if not count:
                _same(gain, 0., 'empty exchange pool')
        matched = [_matched(row, f'matched_{kind}', min(counts), gain)
                   for kind, gain in zip(kinds, gains)]
        return counts, gains, matched

    kinds = ('within', 'cross')
    fields = ('within_count', 'cross_count', 'within_regret', 'cross_regret', 'any_regret',
              'matched_within', 'matched_cross')
    mother = HEAD[1]
    data = _read(out, CROSS, _keys((mother,)), fields, parse)
    paired = sum(min(counts) > 0 for counts, _, _ in data.values())
    fig, (axes,) = _figure('15 · Within-station and cross-station exchange value', cols=2,
                           size=(13.2, 6.0), top=.79, bottom=.28)
    rows = []
    _means(axes[0], rows, 'A  Best gain from one exchange', CROSS,
           ('Exhaustive\nall states', 'Exhaustive\nmatch-eligible states', 'Matched\nmatch-eligible states'),
           [(f'{kind.title()}-station exchanges', mother, [
               _values(data, lambda v: v[1][i]),
               _values(data, lambda v: v[1][i] if min(v[0]) else None),
               _values(data, lambda v: v[2][i]),
           ]) for i, kind in enumerate(kinds)], f'Best score gain\n({DPP})',
           fields='within_regret, cross_regret, matched_within, matched_cross, within_count, cross_count')
    _means(axes[1], rows, 'B  Candidate pool and matched draw sizes', CROSS,
           ('Within-station pool', 'Cross-station pool', 'Each matched draw'),
           [('', mother, [_values(data, lambda v: v[0][0]), _values(data, lambda v: v[0][1]),
                          _values(data, lambda v: min(v[0]) or None)])], 'Candidates per state',
           fields='within_count, cross_count')
    _legend(fig, *axes[0].get_legend_handles_labels(), 2, y=.91)
    _caption(fig, OFFLINE,
             f'Mother · {_label(mother)}. Target masks from {len(data):,} states. Both exchange pools are nonempty on {paired:,} states.',
             'Each matched draw samples the smaller pool size from each pool without replacement. Averages use 100 draw maxima per state.',
             'Exchanges preserve the optional total and forced routes. Within-station exchanges also preserve every station quota.',
             UNITS[0], UNITS[2])
    return fig, rows


def _figure16(out):
    def parse(row):
        regret = _gain(row, 'regret')
        _same(regret, max(0., _num(row, 'start_score') - _num(row, 'best_score')), 'within-station regret')
        has_swap, improved = (_flag(row, f) for f in ('has_swap', 'improved'))
        if not has_swap and (improved or regret > TOL):
            raise ValueError('within-station gain without a legal swap')
        return regret, improved

    starts = (('target',), ('final',))
    data = _read(out, WITHIN, _keys(HEAD, suffixes=starts),
                 ('start', 'start_score', 'best_score', 'regret', 'has_swap', 'improved'), parse,
                 identify=lambda row: (row['start'],))
    fig, (axes,) = _figure('16 · Within-station regret before and after search', cols=2,
                           size=(12, 5.8), top=.79, bottom=.26)
    rows = []
    for i, (title, unit, scale) in enumerate((
        ('A  Best one-exchange gain', f'Score regret ({DPP})', 1),
        ('B  States with a strictly improving exchange', 'Sampled states (%)', 100),
    )):
        _means(axes[i], rows, title, WITHIN, ('Quota target', 'Search final'),
               [(_label(m), m, [_values(data, lambda v: v[i] * scale, mother=m, suffix=start)
                                for start in starts]) for m in HEAD], unit,
               fields=('start, regret', 'start, improved')[i])
    _legend(fig, *axes[0].get_legend_handles_labels(), 2, y=.91)
    _caption(fig, OFFLINE,
             '5,120 paired states per mother. Each start fixes its own optional-user quota vector and its forced routes.',
             'Regret is the gain from the best legal within-station exchange, with zero for states with no improving exchange.',
             UNITS[0], UNITS[2])
    return fig, rows


def _figure17(out):
    flags = ('swap_optimal', 'rank_optimal', 'visited_optimal')

    def parse(row):
        rank = _num(row, 'percentile')
        if not 0 <= rank <= 100:
            raise ValueError('rank percentile outside [0, 100]')
        _same(_gain(row, 'regret'), _num(row, 'rank_score') - _num(row, 'exact_score'),
              'conditional regret')
        return rank, tuple(_flag(row, f) for f in flags)

    mother = HEAD[1]
    data = _read(out, EXACT, _keys((mother,), exact=True),
                 ('percentile', 'regret', 'rank_score', 'exact_score', *flags),
                 parse, fixed_mother=mother)
    fig, (axes,) = _figure('17 · Network rank under the original station quotas', cols=2,
                           size=(12.8, 5.7), top=.83, bottom=.26)
    ax = axes[0]
    x, counts = np.unique([rank for rank, _ in data.values()], return_counts=True)
    cumulative = counts.cumsum()
    if x[0] > 0:
        x, cumulative = np.r_[0, x], np.r_[0, cumulative]
    if x[-1] < 100:
        x, cumulative = np.r_[x, 100], np.r_[cumulative, len(data)]
    percent = 100 * cumulative / len(data)
    ax.step(np.r_[0, x], np.r_[0, percent], where='post', color=BRANCH_COLORS[0], linewidth=2,
            label='Empirical distribution')
    ax.set(title='A  Empirical rank distribution', xlim=(0, 100), ylim=(-2, 102),
           xlabel='Legal masks with strictly lower score (%)', ylabel='Exact states at or below rank (%)')
    rows = [dict(source=EXACT, source_fields='percentile', panel='A  Empirical rank distribution',
                 mother_id=IDS[mother],
                 mother_method=mother, mother_method_name=NAMES[mother], n_states=len(data),
                 n_episodes=len(data), n_replicates=len(REPLICATES), n_scenarios=len(SCENARIOS),
                 percentile_threshold_pct=a, cumulative_states=int(n), cumulative_state_pct=b,
                 n_interval_units=0, interval='none')
            for a, n, b in zip(x, cumulative, percent)]
    _means(axes[1], rows, 'B  Optimality across exact states', EXACT,
           ('Target swap\noptimal', 'Target conditionally\noptimal', 'Search visited\nconditional optimum'),
           [('Mean state share with 95% interval', mother,
             [_values(data, lambda v: v[1][i] * 100) for i in range(len(flags))])],
           'Exact states (%)', fields=', '.join(flags))
    line_handles, line_labels = ax.get_legend_handles_labels()
    point_handles, point_labels = axes[1].get_legend_handles_labels()
    _legend(fig, line_handles + point_handles, line_labels + point_labels, 2, y=.925)
    _caption(fig, OFFLINE,
             f'Mother · {_label(mother)}. One prespecified exact state per scenario and environment (n = {len(data)}).',
             'Percentiles count strictly better masks at the original optional quota vector (0% is best). The empirical curve has no interval.',
             'The conditional oracle enumerates all legal masks at fixed quotas and serves as an offline benchmark.',
             UNITS[2])
    return fig, rows


def _figure18(out):
    def parse(row):
        original, ideal = (_branch(row, field) for field in ('original', 'ideal'))
        _same(_num(row, 'original_score'), _num(original, 'score'), 'original final score')
        _same(_num(row, 'ideal_score'), _num(ideal, 'score'), 'ideal final score')
        gains = tuple(_num(original, f) - _num(ideal, f) for f in ('target_score', 'first_score', 'score'))
        _same(_num(row, 'delta_j'), gains[-1], 'original minus ideal')
        q_changed = _quota(original) != _quota(ideal)
        if q_changed:
            raise ValueError('ideal target changed the original optional quota vector')
        target_changed = _mask(original['target_mask']) != _mask(ideal['target_mask'])
        final_changed = _mask(original['action']['b']) != _mask(ideal['action']['b'])
        return gains, (target_changed, final_changed, q_changed)

    mother = HEAD[1]
    data = _read(out, SEARCH, _keys((mother,), exact=True),
                 ('original_score', 'ideal_score', 'delta_j', 'original', 'ideal'), parse,
                 fixed_mother=mother)
    fig, (axes,) = _figure('18 · Search after substituting the conditional best target', cols=2,
                           size=(12.8, 5.7), top=.83, bottom=.25)
    rows = []
    for i, (title, labels, unit, scale) in enumerate((
        ('A  Gain from substituting the target', ('Quota target', 'First-round best', 'Search final'),
         f'Original minus ideal score\n({DPP})', 1),
        ('B  Changes after substitution', ('Target mask', 'Final routing mask', 'Target quota vector'),
         'Exact states changed (%)', 100),
    )):
        _means(axes[i], rows, title, SEARCH, labels,
               [(_label(mother), mother,
                 [_values(data, lambda v: v[i][j] * scale) for j in range(3)])],
               unit, fields=('original/ideal target_score, first_score, score',
                             'original/ideal target_mask, action.b, q')[i], zero=(i == 0))
    _legend(fig, *axes[0].get_legend_handles_labels(), 1, y=.925)
    _caption(fig, OFFLINE,
             f'The original and substituted searches share {len(data)} prespecified mother states.',
             'The offline oracle replaces only the quota target at the original optional K and station quotas. Search budget is 16.',
             'Positive values favor the substituted target. The candidate is conditionally optimal under the original quotas.',
             UNITS[2])
    return fig, rows


def _figure19(out):
    teachers = ('C0', 'C3')

    def parse(row):
        branches = {b: _branch(row, b) for b in (*teachers, 'D')}
        path = {b: {_mask(item['b']) for item in branch['path']} for b, branch in branches.items()}
        if any(len(path[b]) != _count(branch, 'used') for b, branch in branches.items()):
            raise ValueError('search path has missing or duplicate candidate masks')
        neural = _num(branches['D'], 'score')
        return {b: (_num(branches[b], 'score') - neural,
                    _num(branches[b], 'score') - _num(row, f'{b}_rank_score'),
                    100 * len(path[b] & path['D']) / len(path[b] | path['D']))
                for b in teachers}

    mother = HEAD[1]
    data = _read(out, COMPARISON, _keys((mother,)),
                 (*teachers, 'D', 'C0_rank_score', 'C3_rank_score'), parse)
    fig, (axes,) = _figure('19 · Teacher and neural decisions on common states', cols=3,
                           size=(15.6, 5.8), top=.83, bottom=.29, left=.075, wspace=.41)
    rows = []
    categories = ('C0 True DPP\nStation Blocks', 'C3 Station Interleaving\nwith Rotation')
    for i, (title, ylabel) in enumerate((
        ('A  Final decision score gap', f'Teacher minus N9 score\n({DPP})'),
        ('B  Network reranking at teacher quotas', f'Teacher minus reranked score\n({DPP})'),
        ('C  Candidate intersection over union', 'Teacher and N9 candidate overlap (%)'),
    )):
        _means(axes[i], rows, title, COMPARISON, categories,
               [(_label(mother), mother, [_values(data, lambda v: v[b][i]) for b in teachers])],
               ylabel, fields=('C0/C3/D score', 'C0/C3 score, C0_rank_score, C3_rank_score',
                               'C0/C3/D path.b')[i], zero=i < 2, methods=TEACHERS)
    _legend(fig, *axes[0].get_legend_handles_labels(), 1, y=.925)
    _caption(fig, OFFLINE,
             f'All branches are compared on the same {len(data):,} mother states.',
             'A compares final searches. B transfers only the mother network’s within-station ranking at each teacher’s chosen quotas.',
             'Positive scores in A and B favor the neural decision or reranked mask, respectively. C compares the sets of scored routing masks.',
             UNITS[0], UNITS[2])
    return fig, rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--figure', action='append', choices=STEMS,
                        help='render this number (repeatable, default: 13 through 19)')
    selected = tuple(dict.fromkeys(parser.parse_args(argv).figure or STEMS))
    builders = dict(zip(STEMS, (_figure13, _figure14, _figure15, _figure16, _figure17,
                                _figure18, _figure19), strict=True))
    directory = OUT / 'figures'
    if not OUT.is_dir():
        parser.exit(1, f'{parser.prog}: missing Phase 3D results directory: {OUT}\n')
    suffixes = ('.pdf', '.png', '.csv')
    names = [STEMS[number] + suffix for number, suffix in product(selected, suffixes)]
    for path in (directory, *(directory / name for name in names)):
        if path.is_symlink():
            parser.exit(1, f'{parser.prog}: output path is a symlink: {path}\n')
    previous = os.environ.get('MPLCONFIGDIR')
    field_limit = csv.field_size_limit(16 * 1024 * 1024)
    try:
        directory.mkdir(exist_ok=True)
        with TemporaryDirectory(prefix='.phase3d-cf-', dir=directory) as temporary:
            os.environ['MPLCONFIGDIR'] = temporary
            import matplotlib

            matplotlib.use('Agg')
            staging = Path(temporary)
            with matplotlib.rc_context({'pdf.fonttype': 42, 'font.size': 9}):
                for number in selected:
                    fig, rows = builders[number](OUT)
                    stem = STEMS[number]
                    _save(fig, staging, stem)
                    _write_table(staging / (stem + '.csv'),
                                 [dict(figure=number, study='offline_fixed_state', **r) for r in rows])
            for name in names:
                source = staging / name
                source.replace(directory / name)
    except (OSError, ValueError) as exc:
        parser.exit(1, f'{parser.prog}: {exc}\n')
    finally:
        csv.field_size_limit(field_limit)
        if previous is None:
            os.environ.pop('MPLCONFIGDIR', None)
        else:
            os.environ['MPLCONFIGDIR'] = previous
    print(f'Wrote {len(selected)} figures (PDF, 300 dpi PNG and source-data CSV) to {directory}')


if __name__ == '__main__':
    main()
