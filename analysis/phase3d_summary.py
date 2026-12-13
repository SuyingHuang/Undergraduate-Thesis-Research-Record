"""Summarize the completed Phase 3D replay and oracle CSVs.

Run with python -m analysis.phase3d_summary. Delta J is control minus treatment.
The reports describe the sampled states, with no frame-level inference. The
sum of a Delta J row is its cumulative net benefit. Counts are pooled across
mothers, while the all-mother rates, means and quantiles give each represented
mother equal weight among its defined observations.
"""

import argparse
import csv
import json
from collections import defaultdict
from functools import lru_cache
from math import fsum, isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

from analysis import phase3d_inputs as inputs


TOL = 1e-12
WINDOWS = ('full512', 'cold64', 'transition64', 'warm')
STATIONS = range(3)
CF1_PAIRS = ((1, 0), (2, 0), (3, 2), (3, 1), (4, 3))
CF2_LABELS = ('Global', 'Uniform', 'Pressure', 'Station')
CF2_PAIRS = ((1, 0), (2, 0), (2, 1), (3, 0), (3, 1), (3, 2))
ACTION_FIELDS = ('l', 'b', 'f_bs', 'f_sat')
COLUMNS = (
    'section', 'comparison', 'scenario', 'window', 'start_frame', 'stop_frame',
    'mother', 'control', 'treatment', 'metric', 'unit', 'state_count', 'count',
    'denominator', 'numerator', 'wins', 'ties', 'losses', 'non_tie_win_rate',
    'mean', 'median', 'p90', 'p95', 'min', 'max', 'sum',
)


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _quantile(values, p):
    position = (len(values) - 1) * p
    lo = int(position)
    return values[lo] + (position - lo) * (values[min(lo + 1, len(values) - 1)] - values[lo])


def _distribution(groups, signed):
    count = sum(map(len, groups))
    if not count:
        return dict(count=0, denominator=0, **(dict(wins=0, ties=0, losses=0) if signed else {}))
    groups = [group for group in groups if group]
    values = sorted(value for group in groups for value in group)
    if len({len(group) for group in groups}) == 1:
        quantiles = [_quantile(values, p) for p in (.5, .9, .95)]
    else:
        # Inverse weighted empirical CDF when available observations differ by mother.
        weighted = sorted((value, 1 / len(group)) for group in groups for value in group)
        quantiles, index, mass = [], 0, weighted[0][1]
        for p in (.5, .9, .95):
            while mass < p * len(groups) and index < len(weighted) - 1:
                index += 1
                mass += weighted[index][1]
            quantiles.append(weighted[index][0])
    total = fsum(values)
    median, p90, p95 = quantiles
    result = dict(count=count, denominator=count, mean=fsum(fsum(g) / len(g) for g in groups) / len(groups),
                  median=median, p90=p90, p95=p95, min=values[0], max=values[-1], sum=total)
    if signed:
        counts = [(sum(v > TOL for v in g), sum(v < -TOL for v in g)) for g in groups]
        wins, losses = map(sum, zip(*counts))
        rates = [w / (w + l) for w, l in counts if w + l]
        result.update(wins=wins, losses=losses, ties=count - wins - losses,
                      non_tie_win_rate=_ratio(fsum(rates), len(rates)))
    return result


@lru_cache(maxsize=None)
def _windows(scenario):
    spans = dict((name, (lo, hi)) for name, lo, hi in inputs.windows(scenario))
    return {name: spans[name] for name in WINDOWS}


class Report:
    """Accumulate descriptive measures by scenario, window, and mother."""

    def __init__(self, section, comparison, controls):
        self.section, self.comparison, self.controls = section, comparison, controls
        self.counts, self.values = defaultdict(int), defaultdict(list)
        self.metrics = {}

    def add(self, key, *, values=None, deltas=None, rates=None):
        scenario, _, mother, frame = key
        items = [(kind, name, value)
                 for kind, fields in (('value', values), ('delta_j', deltas), ('rate', rates))
                 for name, value in (fields or {}).items()]
        self.metrics.update((name, kind) for kind, name, _ in items)
        for window, (lo, hi) in _windows(scenario).items():
            if lo <= frame < hi:
                for area in ('all', scenario):
                    cell = area, window, mother
                    self.counts[cell] += 1
                    for _, name, value in items:
                        if value is not None:
                            self.values[(*cell, name)].append(value)

    def rows(self):
        groups = [(mother, (mother,), *labels) for mother, labels in self.controls.items()]
        if len(groups) > 1:
            control, treatment = (' / '.join(dict.fromkeys(labels)) for labels in zip(*self.controls.values()))
            groups.append(('all', tuple(self.controls), control, treatment))
        for scenario in ('all', *inputs.SCENARIOS):
            for window, (lo, hi) in _windows(inputs.SCENARIOS[0] if scenario == 'all' else scenario).items():
                for mother, members, control, treatment in groups:
                    cells = [(scenario, window, member) for member in members]
                    state_count = sum(self.counts.get(cell, 0) for cell in cells)
                    for metric, kind in self.metrics.items():
                        groups_values = [self.values.get((*cell, metric), ()) for cell in cells]
                        if kind == 'rate':
                            totals = [(fsum(n for n, _ in g), fsum(d for _, d in g)) for g in groups_values]
                            rates = [n / d for n, d in totals if d]
                            numerator, denominator = map(fsum, zip(*totals))
                            stats = dict(count=sum(map(len, groups_values)), numerator=numerator,
                                         denominator=denominator, mean=_ratio(fsum(rates), len(rates)))
                        else:
                            stats = _distribution(groups_values, kind == 'delta_j')
                        yield dict(section=self.section, comparison=self.comparison, scenario=scenario,
                                   window=window, start_frame=lo, stop_frame=hi, mother=mother,
                                   control=control, treatment=treatment, metric=metric, unit=kind,
                                   state_count=state_count, **stats)


def _read(path, mothers, *, exact=False, starts=(), required=()):
    expected = {
        (s, r, mother, frame, *start)
        for s in inputs.SCENARIOS for r in inputs._REPLICATES for mother in mothers
        for frame in ([inputs.exact_frame(s, r)] if exact else inputs.sample_frames(s, r))
        for start in ([(name,) for name in starts] if starts else [()])
    }
    mandatory = {'scenario', 'replicate_id', 'frame', *required}
    if not exact:
        mandatory.add('method')
    if starts:
        mandatory.add('start')
    with path.open(newline='', encoding='utf-8-sig') as stream:
        reader = csv.DictReader(stream)
        names = reader.fieldnames or []
        missing = mandatory.difference(names)
        if missing or len(names) != len(set(names)) or '' in names:
            raise ValueError(f'{path}: invalid header, missing fields {sorted(missing)}')
        for row in reader:
            where = f'{path}:{reader.line_num}'
            try:
                if None in row or None in row.values():
                    raise ValueError('row width differs from header')
                key = (row['scenario'], int(row['replicate_id']), row.get('method', mothers[0]),
                       int(row['frame']))
                identity = (*key, row['start']) if starts else key
                if identity not in expected:
                    raise ValueError(f'unexpected or duplicate sample {identity}')
                expected.remove(identity)
                yield key, row, where
            except ValueError as error:
                raise ValueError(f'{where}: {error}') from error
    if expected:
        raise ValueError(f'{path}: {len(expected)} samples missing, including {min(expected)}')


def _float(value):
    number = float(value)
    if not isfinite(number):
        raise ValueError(f'non-finite number {value!r}')
    return number


def _flag(value):
    if isinstance(value, str):
        value = value.strip().lower()
    if value in (True, 1, '1', 'true', '1.0'):
        return 1
    if value in (False, 0, '0', 'false', '0.0'):
        return 0
    raise ValueError(f'invalid indicator {value!r}')


def _value(row, *names):
    for name in names:
        if name in row:
            return row[name]
    raise KeyError(f'expected a column named {", ".join(names)}')


def _mask(value):
    return tuple(map(tuple, value))


def _allocation(mask, valid=None):
    if valid is None:
        return tuple(bits.count(0) for bits in mask)
    return tuple(sum(bits[j] == 0 for j in users) for bits, users in zip(mask, valid, strict=True))


def _distance(left, right):
    flips = tuple(sum(a != b for a, b in zip(x, y, strict=True)) for x, y in zip(left, right, strict=True))
    by_station = tuple(abs(a - b) for a, b in zip(_allocation(left), _allocation(right), strict=True))
    return dict(hamming=sum(flips), allocation_l1=sum(by_station),
                within_station_hamming=sum(flips) - sum(by_station),
                same_allocation=int(not any(by_station)))


def _action_equal(left, right):
    return int(all(left[field] == right[field] for field in ACTION_FIELDS))


def _branch(row, name, *, quota=False, teacher=False, keep_path=False):
    data = json.loads(row[name])
    action = data['action']
    mask = _mask(action['b'])
    scores = (_float(data['score']),)
    q = target = None
    extras = {}
    if quota:
        scores = (*scores, _float(data['target_score']), _float(data['first_score']))
        q, target = tuple(data['q']), _mask(data['target_mask'])
        first = data['path'][:len(data['first_masks'])]
        first_winner = min((_float(p['active_score']), _mask(p['b'])) for p in first)[1]
        extras.update(target_first_win=int(target == first_winner),
                      neighborhood_corrected=int(data['search']['successful_moves'] > 0),
                      target_retained=_flag(data['target_selected']),
                      first_best_retained=int(mask == first_winner))
    if teacher:
        ledger = data['search']['teacher']
        valid = ledger['valid']
        visits = [set() for _ in STATIONS]
        new_visits = [set() for _ in STATIONS]
        for attempt in ledger['attempts']:
            if attempt['score'] is not None:
                visits[attempt['i']].add(attempt['j'])
            if attempt['scored']:
                new_visits[attempt['i']].add(attempt['j'])
        extras.update(valid=valid, visits=tuple(map(len, visits)), new_visits=tuple(map(len, new_visits)))
    if keep_path:
        extras['path'] = tuple(_mask(entry['b']) for entry in data['path'])
    return action, mask, scores, q, target, extras


def _prefix(prefix, values):
    return {f'{prefix}_{name}': value for name, value in values.items()}


def _cf1(out):
    mothers = inputs.C[0], inputs.C[3]
    columns = tuple(f'C{i}' for i in range(len(inputs.C)))
    reports = {
        (a, b): Report('CF1', f'C{a}-C{b}', dict.fromkeys(mothers, (inputs.C[b], inputs.C[a])))
        for a, b in CF1_PAIRS
    }
    for key, row, where in _read(out / 'cf1_teacher_order.csv', mothers, required=columns):
        try:
            branches = [_branch(row, name, teacher=True) for name in columns]
            for (a, b), report in reports.items():
                action, mask, score, _, _, exp = branches[a]
                base_action, base_mask, base_score, _, _, base = branches[b]
                if exp['valid'] != base['valid']:
                    raise ValueError('paired teacher branches disagree on eligible users')
                eligible = tuple(map(len, exp['valid']))
                values = _prefix('final', _distance(mask, base_mask))
                values['final_action_equal'] = _action_equal(action, base_action)
                values['final_optional_count_change'] = sum(_allocation(mask, exp['valid'])) - sum(
                    _allocation(base_mask, exp['valid']))
                rates = {}
                for kind in ('visits', 'new_visits'):
                    for station in (*STATIONS, 'all'):
                        picks = STATIONS if station == 'all' else (station,)
                        n = sum(eligible[i] for i in picks)
                        treatment = sum(exp[kind][i] for i in picks)
                        control = sum(base[kind][i] for i in picks)
                        rates.update({f'{kind}_{station}_control_coverage': (control, n),
                                      f'{kind}_{station}_treatment_coverage': (treatment, n),
                                      f'{kind}_{station}_coverage_change': (treatment - control, n)})
                report.add(key, values=values, deltas={'final': base_score[0] - score[0]}, rates=rates)
        except (KeyError, TypeError, ValueError, IndexError) as error:
            raise ValueError(f'{where}: {error}') from error
    return [row for report in reports.values() for row in report.rows()]


def _retention(initial, first, final):
    return dict(first_over_target_gain=_ratio(first, initial),
                final_over_target_gain=_ratio(final, initial),
                final_over_first_gain=_ratio(final, first),
                final_over_negative_target_gain=_ratio(final, initial) if initial < -TOL else None,
                final_over_negative_first_gain=_ratio(final, first) if first < -TOL else None)


def _quota_pair(report, key, experiment, control):
    action, mask, scores, q, target, extras = experiment
    base_action, base_mask, base_scores, base_q, base_target, base_extras = control
    final_gain, target_gain, first_gain = (a - b for a, b in zip(base_scores, scores, strict=True))
    values = dict(final_action_equal=_action_equal(action, base_action),
                  target_mask_equal=int(target == base_target), quota_equal=int(q == base_q),
                  quota_l1=sum(abs(a - b) for a, b in zip(q, base_q, strict=True)),
                  final_optional_count_change=sum(_allocation(mask)) - sum(_allocation(base_mask)),
                  **_prefix('final', _distance(mask, base_mask)),
                  **_prefix('target', _distance(target, base_target)),
                  **_retention(target_gain, first_gain, final_gain))
    final_q, base_final_q = _allocation(mask), _allocation(base_mask)
    for i in STATIONS:
        values.update({f'q{i}_change': q[i] - base_q[i],
                       f'final_station{i}_count_change': final_q[i] - base_final_q[i]})
    flags = {**_prefix('treatment', extras), **_prefix('control', base_extras)}
    rates = {name: (value, 1) for name, value in flags.items()}
    rates.update(final_loss_given_target_loss=(int(final_gain < -TOL and target_gain < -TOL),
                                               int(target_gain < -TOL)),
                 final_loss_given_first_loss=(int(final_gain < -TOL and first_gain < -TOL),
                                              int(first_gain < -TOL)))
    report.add(key, values=values, rates=rates,
               deltas=dict(target=target_gain, first=first_gain, final=final_gain))


def _cf2(out):
    labels = {inputs.HEAD[0]: inputs.N[2:6], inputs.HEAD[1]: inputs.N[6:10]}
    reports = {
        (a, b): Report('CF2', f'{CF2_LABELS[a]}-{CF2_LABELS[b]}',
                       {mother: (names[b], names[a]) for mother, names in labels.items()})
        for a, b in CF2_PAIRS
    }
    for key, row, where in _read(out / 'cf2_quota_allocation.csv', inputs.HEAD, required='ABCD'):
        try:
            branches = [_branch(row, name, quota=True) for name in 'ABCD']
            if len({sum(branch[3]) for branch in branches}) != 1:
                raise ValueError('quota branches differ in optional target count')
            for (a, b), report in reports.items():
                _quota_pair(report, key, branches[a], branches[b])
        except (KeyError, TypeError, ValueError, IndexError) as error:
            raise ValueError(f'{where}: {error}') from error
    return [row for report in reports.values() for row in report.rows()]


def _station_measure(row, i, field):
    aliases = {
        'count': ('count', 'swap_count', 'swaps', 'n'),
        'improved_count': ('improved_count', 'better_count', 'improvement_count', 'improved_swaps',
                           'improving_swaps', 'improvements', 'improved', 'better'),
        'best_gain': ('best_gain', 'best_improvement', 'max_improvement', 'gain', 'max_gain', 'regret'),
    }[field]
    names = [name for alias in aliases for name in (
        f'station{i}_{alias}', f'station_{i}_{alias}', f's{i}_{alias}', f'{alias}{i}',
        f'{alias}_{i}', f'station_{alias}_{i}', f'within_{alias}_{i}', f'{alias}_bs{i}',
    )]
    if 'stations' in row:
        return _value(json.loads(row['stations'])[i], *aliases)
    return _value(row, *names)


def _within(out, exact_swaps):
    reports = {
        start: Report('CF3_within', start, dict.fromkeys(inputs.HEAD, (start, 'best_within_swap')))
        for start in ('target', 'final')
    }
    difference = Report('CF3_within', 'final-target', dict.fromkeys(inputs.HEAD, ('target', 'final')))
    required = ('count', 'start_score', 'best_score', 'regret', 'has_swap', 'improved',
                'visited_count', 'visited_better_count')
    pairs = defaultdict(dict)
    for key, row, where in _read(out / 'cf3_within_station.csv', inputs.HEAD,
                                 starts=reports, required=required):
        try:
            start = row['start']
            count, visited, visited_better = (int(row[name]) for name in
                                             ('count', 'visited_count', 'visited_better_count'))
            has_swap, improved = (_flag(row[name]) for name in ('has_swap', 'improved'))
            regret, score = (_float(row[name]) for name in ('regret', 'start_score'))
            best = _float(row['best_score']) if has_swap else score
            stations = [
                (int(_station_measure(row, i, 'count')), int(_station_measure(row, i, 'improved_count')),
                 _station_measure(row, i, 'best_gain'))
                for i in STATIONS
            ]
            improving_count = sum(n_better for _, n_better, _ in stations)
            if (count != sum(n for n, _, _ in stations) or has_swap != int(count > 0)
                    or improved != int(improving_count > 0)
                    or not 0 <= visited_better <= min(visited, improving_count)
                    or not 0 <= visited <= count):
                raise ValueError('inconsistent within-station counts')
            values = dict(legal_swaps=count, improving_swaps=improving_count, visited_swaps=visited,
                          visited_improving_swaps=visited_better, start_score=score, best_score=best)
            rates = dict(has_legal_swap=(has_swap, 1), no_legal_swap=(1 - has_swap, 1),
                         improved_all_states=(improved, 1), improved_eligible_states=(improved, has_swap),
                         path_swap_coverage=(visited, count),
                         path_improving_swap_coverage=(visited_better, improving_count),
                         state_has_improving_swap_in_path=(int(visited_better > 0), improved))
            for i, (n, n_better, gain) in enumerate(stations):
                values.update(_prefix(f'station{i}', dict(legal_swaps=n, improving_swaps=n_better,
                                                          best_gain=_float(gain) if n else None)))
                rates[f'station{i}_improving_swap_rate'] = n_better, n
                rates[f'station{i}_improved_eligible_states'] = int(n > 0 and n_better > 0), int(n > 0)
            reports[start].add(key, values=values, rates=rates,
                               deltas=dict(regret_all=regret, regret_eligible=regret if has_swap else None,
                                           regret_improved=regret if improved else None))
            pairs[key][start] = score, best, regret, count, improved, visited
            if start == 'target' and key in exact_swaps:
                exact_swaps[key] = score, best, count
        except (KeyError, TypeError, ValueError, IndexError) as error:
            raise ValueError(f'{where}: {error}') from error
    for key, pair in pairs.items():
        target_score, target_best, target_regret, target_n, target_improved, target_visited = pair['target']
        final_score, final_best, final_regret, final_n, final_improved, final_visited = pair['final']
        values = dict(legal_swaps_change=final_n - target_n, visited_swaps_change=final_visited - target_visited,
                      both_improvable=int(target_improved and final_improved),
                      target_only_improvable=int(target_improved and not final_improved),
                      final_only_improvable=int(final_improved and not target_improved))
        difference.add(key, values=values, deltas=dict(start=target_score - final_score,
                       best=target_best - final_best, regret=target_regret - final_regret,
                       regret_both_eligible=target_regret - final_regret if target_n and final_n else None))
    return [row for report in (*reports.values(), difference) for row in report.rows()]


def _matched(value):
    data = json.loads(value)
    if not isinstance(data, list):
        return _float(data)
    if len(data) != 100:
        raise ValueError('expected 100 equal-budget subsamples')
    return fsum(map(_float, data)) / len(data)


def _cross(out):
    mother = inputs.HEAD[1]
    report = Report('CF3_cross', 'cross-within', {mother: ('within', 'cross')})
    required = ('within_count', 'cross_count', 'within_regret', 'cross_regret', 'any_regret',
                'matched_within', 'matched_cross')
    for key, row, where in _read(out / 'cf3_cross_station.csv', (mother,), required=required):
        try:
            nw, nc = (int(row[name]) for name in ('within_count', 'cross_count'))
            wr, cr, ar = (_float(row[name]) for name in ('within_regret', 'cross_regret', 'any_regret'))
            budget = min(nw, nc)
            mw, mc = (_matched(row[name]) if budget else None for name in ('matched_within', 'matched_cross'))
            values = dict(within_count=nw, cross_count=nc, matched_count=budget,
                          matched_within=mw, matched_cross=mc)
            for name, n in (('within', nw), ('cross', nc)):
                raw = _value(row, *(f'{name}_{suffix}' for suffix in (
                    'mean_positive_gain', 'mean_positive_improvement', 'mean_gain', 'avg_positive_gain',
                    'positive_gain_mean', 'mean_positive', 'mean_improvement', 'positive_mean', 'mean_pos_gain',
                    'avg_positive_improvement', 'mean_positive_improvement_per_candidate',
                    'mean_positive_delta', 'mean_pos_improvement',
                )))
                values[f'{name}_candidate_mean_positive_gain'] = _float(raw) if n and raw.strip() else None
            report.add(key, values=values, deltas=dict(
                within_regret=wr, cross_regret=cr, any_regret=ar, cross_gain_vs_within=cr - wr,
                cross_gain_vs_within_both_eligible=cr - wr if budget else None,
                matched_cross_gain_vs_within=mc - mw if budget else None),
                rates=dict(matched_eligible=(int(budget > 0), 1), within_eligible=(int(nw > 0), 1),
                           cross_eligible=(int(nc > 0), 1)))
        except (KeyError, TypeError, ValueError, IndexError) as error:
            raise ValueError(f'{where}: {error}') from error
    return list(report.rows())


def _conditional(out, exact_swaps):
    mother = inputs.HEAD[1]
    oracle = Report('conditional_oracle', 'conditional-rank', {mother: ('network_rank', 'conditional_optimum')})
    submitted = Report('conditional_oracle', 'conditional-submitted',
                       {mother: ('formal_submission', 'conditional_optimum')})
    search = Report('conditional_oracle_search', 'ideal-original', {mother: ('original', 'ideal')})
    scores = {}
    required = ('count', 'rank_score', 'exact_score', 'regret', 'percentile', 'swap_optimal', 'rank_optimal',
                'visited_optimal', 'hamming')
    for key, row, where in _read(out / 'conditional_oracle.csv', (mother,), exact=True, required=required):
        try:
            rank, exact = (_float(row[name]) for name in ('rank_score', 'exact_score'))
            scores[key] = rank, exact
            values = dict(legal_masks=int(row['count']), percentile=_float(row['percentile']),
                          hamming=_float(row['hamming']))
            rates = {name: (_flag(row[name]), 1) for name in ('swap_optimal', 'rank_optimal', 'visited_optimal')}
            start, best, swap_count = exact_swaps[key]
            report_regret = rank - exact
            if abs(start - rank) > TOL or abs(report_regret - _float(row['regret'])) > TOL:
                raise ValueError('conditional oracle differs from the target score or recorded regret')
            suboptimal = report_regret > TOL
            reaches = int(suboptimal and swap_count > 0 and abs(best - exact) <= TOL)
            rates.update(optimal_in_at_most_one_swap=(int(not suboptimal) + reaches, 1),
                         one_swap_reaches_optimum_given_suboptimal=(reaches, int(suboptimal)))
            oracle.add(key, values=values, rates=rates, deltas=dict(regret=report_regret))
        except (KeyError, TypeError, ValueError, IndexError) as error:
            raise ValueError(f'{where}: {error}') from error
    required = ('original_score', 'ideal_score', 'delta_j', 'original', 'ideal')
    for key, row, where in _read(out / 'conditional_oracle_search.csv', (mother,), exact=True, required=required):
        try:
            original = _branch(row, 'original', quota=True)
            ideal = _branch(row, 'ideal', quota=True)
            rank, exact = scores[key]
            if abs(rank - original[2][1]) > TOL or abs(exact - ideal[2][1]) > TOL:
                raise ValueError('conditional rank/exact scores differ from replay target scores')
            if (abs(original[2][0] - _float(row['original_score'])) > TOL
                    or abs(ideal[2][0] - _float(row['ideal_score'])) > TOL
                    or abs(original[2][0] - ideal[2][0] - _float(row['delta_j'])) > TOL):
                raise ValueError('conditional replay final scores disagree with the CSV')
            _quota_pair(search, key, ideal, original)
            submitted.add(key, deltas=dict(final=original[2][0] - exact))
        except (KeyError, TypeError, ValueError, IndexError) as error:
            raise ValueError(f'{where}: {error}') from error
    return [row for report in (oracle, submitted, search) for row in report.rows()]


def _teacher_gap(out):
    mother = inputs.HEAD[1]
    reports = {
        name: Report('teacher_neural', f'{name}-D', {mother: (mother, inputs.C[i])})
        for i, name in ((0, 'C0'), (3, 'C3'))
    }
    path_fields = ('C0', 'C3', 'D', 'C0_rank_score', 'C3_rank_score')
    for key, row, where in _read(out / 'teacher_neural_comparison.csv', (mother,), required=path_fields):
        try:
            action, mask, score, q, _, neural = _branch(row, 'D', quota=True, keep_path=True)
            for name, report in reports.items():
                teacher_action, teacher_mask, teacher_score, _, _, teacher = _branch(
                    row, name, teacher=True, keep_path=True)
                valid = teacher['valid']
                teacher_q, final_q = _allocation(teacher_mask, valid), _allocation(mask, valid)
                teacher_path, neural_path = teacher['path'], neural['path']
                common = len(set(teacher_path) & set(neural_path))
                union = len(set(teacher_path) | set(neural_path))
                rank_score = _float(row[f'{name}_rank_score'])
                values = dict(**_distance(teacher_mask, mask), action_equal=_action_equal(teacher_action, action),
                              teacher_optional_count=sum(teacher_q), network_optional_count=sum(final_q),
                              optional_count_change=sum(teacher_q) - sum(final_q),
                              target_quota_l1=sum(abs(a - b) for a, b in zip(teacher_q, q, strict=True)),
                              path_equal=int(teacher_path == neural_path), common_candidates=common,
                              teacher_final_in_neural_path=int(teacher_mask in neural_path),
                              neural_final_in_teacher_path=int(mask in teacher_path))
                report.add(key, values=values, rates=dict(candidate_jaccard=(common, union)),
                           deltas=dict(teacher_vs_neural_final=score[0] - teacher_score[0],
                                       reranked_teacher_vs_neural_final=score[0] - rank_score,
                                       network_rank_vs_teacher_at_teacher_q=teacher_score[0] - rank_score))
        except (KeyError, TypeError, ValueError, IndexError) as error:
            raise ValueError(f'{where}: {error}') from error
    return [row for report in reports.values() for row in report.rows()]


def _ranking(out):
    exact_swaps = {(s, r, inputs.HEAD[1], inputs.exact_frame(s, r)): None
                   for s in inputs.SCENARIOS for r in inputs._REPLICATES}
    yield from _within(out, exact_swaps)
    yield from _cross(out)
    yield from _conditional(out, exact_swaps)
    yield from _teacher_gap(out)


def run(out=None):
    """Validate the source CSV products and write the three descriptive summaries."""
    out = inputs.OUT if out is None else Path(out)
    csv.field_size_limit(max(csv.field_size_limit(), 16 * 1024 * 1024))
    required = ('cf1_teacher_order.csv', 'cf2_quota_allocation.csv', 'cf3_within_station.csv',
                'cf3_cross_station.csv', 'conditional_oracle.csv', 'conditional_oracle_search.csv',
                'teacher_neural_comparison.csv')
    missing = [name for name in required if not (out / name).is_file()]
    if missing:
        raise FileNotFoundError(f'{out}: missing source CSVs: {", ".join(missing)}')
    paths = tuple(out / name for name in ('cf1_summary.csv', 'cf2_summary.csv', 'ranking_regret_summary.csv'))
    with TemporaryDirectory(dir=out, prefix='.phase3d-summary-') as directory:
        staged = [Path(directory) / path.name for path in paths]
        for path, build in zip(staged, (_cf1, _cf2, _ranking), strict=True):
            with path.open('w', encoding='utf-8', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=COLUMNS, lineterminator='\n')
                writer.writeheader()
                writer.writerows(build(out))
        for temporary, path in zip(staged, paths, strict=True):
            temporary.replace(path)
    return paths


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    for path in run():
        print(path)


if __name__ == '__main__':
    main()
