"""Check the Phase 3B CSV statistics with synthetic S1 replicate rows."""

import csv
from collections import defaultdict
from itertools import combinations, product
from math import sqrt
from pathlib import Path
from statistics import fmean, stdev
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


SEEDS = (42, 123, 456, 789, 1000)
REPLICATES = range(10)
DYNAMIC = ('B0', 'B1', 'B2')
FACTOR_METHODS = ('MultiScale', 'Global_QSum', 'Station_K0', 'Station_QSum')
METHODS = ('Baseline', *FACTOR_METHODS, 'Gated_DropDuplicate', 'C_trueDPP_b16')
P1 = (-1, 0, 1, 2, 3)
P2 = (-4, 1, 6, 11, 16)
METRICS = ('delay_s', 'backlog_mbit', 'bs_energy_j', 'worst_delay_s', 'online_updated_frames')
EFFECTS = {
    'total': (-0.5, 0.5, -0.5, 0.5),
    'station': (-0.5, -0.5, 0.5, 0.5),
    'interaction': (1, -1, -1, 1),
}
TABLE_KEYS = {
    'per_model_seed': ('method', 'model_seed'),
    'summary': ('method', 'metric'),
    'paired': ('lhs', 'rhs', 'metric'),
    'factorial_effects': ('effect', 'metric'),
    'dynamic_summary': ('method', 'metric'),
    'primary_comparisons': ('lhs', 'rhs', 'metric'),
}


def _record(scenario, scenario_index, span, method, identity):
    window, start, stop = span
    rep = identity['replicate_id']
    model = rep % len(SEEDS)
    # The two environments for each model differ, including in their contrasts.
    environment = (2 * (rep // len(SEEDS)) - 1) * (model + 1)
    dynamic_shift = {'B0': -7, 'B1': -1, 'B2': 8}.get(scenario, 0)
    global_delta = P2[model] + environment + dynamic_shift
    station_delta = global_delta + P1[model] + 2 * environment - dynamic_shift
    gated_delta = station_delta + (3 * dynamic_shift if scenario in DYNAMIC else 6)
    offsets = (-4, 0, global_delta, -3 + model - environment + 2 * dynamic_shift,
               station_delta, gated_delta, 10)
    delay = 100 + 6 * scenario_index ** 2 + 3 * rep + start + stop + offsets[METHODS.index(method)]
    missing = (scenario, window, method, rep) == ('B1', 'full512', 'Station_QSum', 5)
    # Numeric-looking identifiers would enter an unfiltered numeric scan.
    return dict(scenario=scenario, protocol_scenario='S1', **identity, method=method, window=window,
                window_start=start, window_stop=stop, stop=stop, frame=start, frame_index=start,
                online_first_update_frame=start, event_id=rep, event_no=rep, trajectory_id=rep + 10,
                seed=identity['policy_seed'], replay_seed=100 + rep, state_hash=f'{rep + 1:064d}',
                worst_delay_station=rep % 3, worst_backlog_station=(rep + 1) % 3,
                worst_energy_station=(rep + 2) % 3, delay_s=delay,
                backlog_mbit=None if missing else 5000 - 2 * delay, bs_energy_j=100 + 3 * delay,
                worst_delay_s=2 * delay, online_updated_frames=rep % 4)


class Phase3bStatisticsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from analysis import phase3b_inputs as inputs, phase3b_statistics

        cls.observations = {}
        cls.sources = {}
        for scenario_index, scenario in enumerate(inputs.SCENARIOS):
            for span in inputs.windows(scenario):
                group = (scenario, span[0])
                cls.sources[group] = (group,)
                for method, rep in product(METHODS, REPLICATES):
                    cls.observations[(*group, method, rep)] = _record(
                        scenario, scenario_index, span, method, inputs.binding(rep))
        if len(cls.observations) != 6720:
            raise AssertionError(f'Expected 6720 synthetic rows, got {len(cls.observations)}')
        cls.sources['dynamic', 'full512'] = tuple((scenario, 'full512') for scenario in DYNAMIC)
        for burst, duration in enumerate((4, 8, 16, 32)):
            for suffix in ('_pre8', '', '_post8', '_post16'):
                cls.sources['B2', f'duration{duration}{suffix}'] = (
                    ('B2', f'burst{burst}{suffix}'), ('B2', f'burst{7 - burst}{suffix}'))

        with TemporaryDirectory() as directory:
            out = Path(directory)
            with (out / 'per_replicate.csv').open('w', newline='', encoding='utf-8') as stream:
                writer = csv.DictWriter(stream, fieldnames=next(iter(cls.observations.values())).keys())
                writer.writeheader()
                writer.writerows(cls.observations.values())
            with patch.object(inputs, 'OUT', out), patch.object(phase3b_statistics, 'OUT', out):
                phase3b_statistics.main()

            cls.tables = {}
            for name, columns in TABLE_KEYS.items():
                with (out / f'{name}.csv').open(newline='', encoding='utf-8-sig') as stream:
                    rows = list(csv.DictReader(stream))
                keys = ('scenario', 'window', *columns)
                cls.tables[name] = {tuple(row[key] for key in keys): row for row in rows}
                if len(cls.tables[name]) != len(rows):
                    raise AssertionError(f'Duplicate statistics keys in {name}.csv')

    def _values(self, group, method, metric):
        values = []
        for rep in REPLICATES:
            source_values = [self.observations[(*source, method, rep)][metric]
                             for source in self.sources[group]]
            values.append(None if None in source_values else fmean(source_values))
        return values

    def _assert_series(self, row, values):
        def assert_cell(column, value):
            if value is None:
                self.assertEqual(row[column], '', column)
            else:
                self.assertAlmostEqual(float(row[column]), value, msg=column)

        for rep, value in enumerate(values):
            assert_cell(f'rep_{rep}', value)
        model_values = []
        for i, seed in enumerate(SEEDS):
            pair = values[i], values[i + len(SEEDS)]
            value = None if None in pair else fmean(pair)
            assert_cell(f'model_{seed}', value)
            if value is not None:
                model_values.append(value)
        n = len(model_values)
        self.assertEqual(int(row['n_replicates']), sum(value is not None for value in values))
        self.assertEqual(int(row['n']), n)
        mean = fmean(model_values) if n else None
        std = stdev(model_values) if n > 1 else None
        assert_cell('mean', mean)
        assert_cell('std', std)
        width = 2.7764451051977934 * std / sqrt(5) if n == 5 else None
        assert_cell('ci95_low', None if width is None else mean - width)
        assert_cell('ci95_high', None if width is None else mean + width)

    def test_metric_and_window_coverage(self):
        for name in ('summary', 'paired', 'factorial_effects', 'dynamic_summary'):
            groups = {('dynamic', 'full512')} if name == 'dynamic_summary' else set(self.sources)
            self.assertEqual({(s, w, parts[-1]) for (s, w, *parts) in self.tables[name]},
                             {(*group, metric) for group in groups for metric in METRICS}, name)
        wide = self.tables['per_model_seed']
        self.assertEqual(set(wide), {(*group, method, str(seed)) for group in self.sources
                                     for method, seed in product(METHODS, SEEDS)})
        self.assertEqual(set(next(iter(wide.values()))),
                         {'scenario', 'window', 'method', 'model_seed', *METRICS})

    def test_all_pair_differences_and_directions(self):
        pairs = {frozenset(pair) for pair in combinations(METHODS, 2)}
        fixed = {('Global_QSum', 'MultiScale'), ('Station_K0', 'MultiScale')}
        by_metric = defaultdict(set)
        for scenario, window, lhs, rhs, metric in self.tables['paired']:
            by_metric[scenario, window, metric].add((lhs, rhs))
        self.assertEqual(set(by_metric), {(*group, metric) for group in self.sources for metric in METRICS})
        for key, directions in by_metric.items():
            self.assertEqual(len(directions), 21, key)
            self.assertEqual({frozenset(pair) for pair in directions}, pairs, key)
            self.assertTrue(fixed <= directions, key)
            self.assertTrue(all(rhs != 'Station_QSum' for _, rhs in directions), key)

        group, metric = ('A0', 'full512'), 'delay_s'
        for lhs, rhs in by_metric[(*group, metric)]:
            with self.subTest(lhs=lhs, rhs=rhs):
                row = self.tables['paired'][(*group, lhs, rhs, metric)]
                left, right = (self._values(group, method, metric) for method in (lhs, rhs))
                self._assert_series(row, [a - b for a, b in zip(left, right)])
        row = self.tables['paired'][(*group, 'Station_QSum', 'Global_QSum', metric)]
        self.assertEqual(tuple(int(row[key]) for key in ('wins', 'ties', 'losses')), (1, 1, 3))
        reference = fmean(self._values(group, 'Global_QSum', metric))
        self.assertAlmostEqual(float(row['relative_pct']), 100 * fmean(P1) / reference)

    def test_factorial_effects(self):
        rows = self.tables['factorial_effects']
        self.assertEqual(set(rows), {(*group, effect, metric) for group in self.sources
                                     for effect, metric in product(EFFECTS, METRICS)})
        for group, effect, metric in product((('A0', 'full512'), ('B2', 'burst3'),
                                              ('dynamic', 'full512')), EFFECTS, METRICS):
            inputs = [self._values(group, method, metric) for method in FACTOR_METHODS]
            expected = [None if None in cell else sum(x * weight for x, weight in zip(cell, EFFECTS[effect]))
                        for cell in zip(*inputs)]
            with self.subTest(group=group, effect=effect, metric=metric):
                self._assert_series(rows[(*group, effect, metric)], expected)

    def test_dynamic_and_burst_means(self):
        group = ('dynamic', 'full512')
        for method, metric in product(METHODS, METRICS):
            with self.subTest(method=method, metric=metric):
                row = self.tables['dynamic_summary'][(*group, method, metric)]
                self._assert_series(row, self._values(group, method, metric))
                for seed in SEEDS:
                    wide = self.tables['per_model_seed'][(*group, method, str(seed))]
                    self.assertEqual(wide[metric], row[f'model_{seed}'])
        for group in self.sources:
            if group[0] == 'B2' and group[1].startswith('duration'):
                method, metric = 'Station_K0', 'delay_s'
                with self.subTest(group=group):
                    self._assert_series(self.tables['summary'][(*group, method, metric)],
                                        self._values(group, method, metric))

    def test_missing_environment_leaves_model_and_interval_blank(self):
        group, method, metric = ('dynamic', 'full512'), 'Station_QSum', 'backlog_mbit'
        expected = self._values(group, method, metric)
        self._assert_series(self.tables['summary'][(*group, method, metric)], expected)
        row = self.tables['per_model_seed'][(*group, method, '42')]
        self.assertEqual(row[metric], '')
        rhs = self._values(group, 'Global_QSum', metric)
        pair = self.tables['paired'][(*group, method, 'Global_QSum', metric)]
        self._assert_series(pair, [None if a is None else a - b for a, b in zip(expected, rhs)])

    def test_primary_two_sided_p_values_and_monotone_holm(self):
        from scipy.stats import t

        # P2 ranks first, and its adjusted p must carry forward to P1.
        p1, p2 = (2 * t.sf(abs(fmean(values)) * sqrt(5) / stdev(values), df=4)
                  for values in (P1, P2))
        self.assertLess(p2, p1)
        self.assertTrue(2 * p1 < 3 * p2 < 1)
        expected = {
            ('Station_QSum', 'Global_QSum'): (p1, 3 * p2),
            ('Global_QSum', 'MultiScale'): (p2, 3 * p2),
            ('Station_QSum', 'Gated_DropDuplicate'): (1.0, 1.0),
        }
        zero_pair = self.tables['paired']['dynamic', 'full512', 'Station_QSum',
                                          'Gated_DropDuplicate', 'delay_s']
        self._assert_series(zero_pair, [0] * len(REPLICATES))
        rows = self.tables['primary_comparisons']
        self.assertEqual(set(rows), {('dynamic', 'full512', *pair, 'delay_s') for pair in expected})
        for pair, (raw, adjusted) in expected.items():
            with self.subTest(pair=pair):
                row = rows[('dynamic', 'full512', *pair, 'delay_s')]
                self._assert_p_value(row, raw, ('p_raw', 'p_value_raw', 'p_value', 'p_two_sided',
                                               'p_value_two_sided', 'raw_p'))
                self._assert_p_value(row, adjusted, ('p_holm', 'p_value_holm', 'holm_p', 'holm_p_value',
                                                     'p_holm_adjusted', 'holm_adjusted_p', 'p_adjusted'))

    def _assert_p_value(self, row, value, columns):
        for column in columns:
            if column in row:
                self.assertAlmostEqual(float(row[column]), value, places=10, msg=column)
                return
        self.fail(f'Expected a p-value column from {columns}, got {tuple(row)}')
