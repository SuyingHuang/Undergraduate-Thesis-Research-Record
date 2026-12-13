"""Check Phase 3C statistics with synthetic S1 observations and exact contrasts."""

import csv
from collections import defaultdict
from itertools import combinations, permutations, product
from math import sqrt
from pathlib import Path
from statistics import fmean, stdev
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


METHODS = (
    'Baseline', 'MultiScale', 'Global_QSum', 'Gated_DropDuplicate',
    'C_trueDPP_b16', 'Global_K4', 'Station_K4', 'Uniform_K0',
    'Station_K0', 'Station_K0_SD', 'Station_K0_Anchor', 'Station_K0_AnchorSD',
    'Station_QSum', 'Station_QSum_SD', 'Station_QSum_Anchor', 'Station_QSum_AnchorSD',
)
SEEDS = (42, 123, 456, 789, 1000)
REPS = range(10)
DYNAMIC = ('B0', 'B1', 'B2')
PRIMARY_GROUP = ('dynamic', 'warm')
PRIMARY = ((9, 8), (10, 8), (9, 7), (9, 3), (14, 12))
EXPLORATORY = ((8, 7), (6, 5), (12, 6), (2, 5), (9, 11), (13, 12), (11, 10), (11, 3))
PRIMARY_VALUES = ((-1, 0, 1, 2, 3), (-4, 1, 6, 11, 16), (0, 0, 0, 0, 0),
                  (-8, -4, -2, -1, -1), (1, 2, 2, 3, 4))
METRICS = ('delay_s', 'backlog_mbit', 'bs_energy_j', 'worst_delay_s',
           'online_updated_frames', 'target_mae', 'first_round_evaluations')
# Coefficients follow the 000, 001, ..., 111 treatment order.
CONTRASTS = {
    'A': (4, (-1, -1, -1, -1, 1, 1, 1, 1)),
    'B': (4, (-1, -1, 1, 1, -1, -1, 1, 1)),
    'C': (4, (-1, 1, -1, 1, -1, 1, -1, 1)),
    'AB': (2, (1, 1, -1, -1, -1, -1, 1, 1)),
    'AC': (2, (1, -1, 1, -1, -1, 1, -1, 1)),
    'BC': (2, (1, -1, -1, 1, 1, -1, -1, 1)),
    'ABC': (1, (-1, 1, 1, -1, 1, -1, -1, 1)),
}


def _effect(effect, cells):
    scale, signs = CONTRASTS[effect]
    return None if None in cells else sum(x * sign for x, sign in zip(cells, signs)) / scale


def _holm_expected(values):
    return [min(1, max(p * sum(q >= p for q in values) for p in values if p <= value))
            for value in values]


def _signflip_expected(values):
    total = sum(values)
    sums = (total - 2 * sum(flipped) for n in range(6) for flipped in combinations(values, n))
    return sum(abs(value) >= abs(total) for value in sums) / 32


def _model_means(values):
    return [None if None in pair else fmean(pair) for pair in zip(values[:5], values[5:])]


def _record(scenario, window, span, method, rep):
    start, stop = span
    model = rep % 5
    env = (model + 1) * (-1 if rep < 5 else 1)
    shift = {'B0': -4, 'B1': -1, 'B2': 5}.get(scenario, 0)
    m = METHODS.index(method)
    offsets = [i * (i - 12 + model) + (i % 4) * env for i in range(len(METHODS))]
    d1, d2, d3, d4, d5 = (values[model] + (i + 1) * (env + shift) + stop - start - 384
                          for i, values in enumerate(PRIMARY_VALUES))
    offsets[9] = offsets[8] + d1
    offsets[10] = offsets[8] + d2
    offsets[7] = offsets[9] - d3
    offsets[3] = offsets[9] - d4
    offsets[14] = offsets[12] + d5
    delay = 1500 + 3 * rep + 2 * start + stop + 20 * shift + offsets[m]
    missing = (scenario, window, m, rep) == ('B1', 'warm', 9, 5)
    return dict(scenario=scenario, protocol_scenario='S1', window=window, method=method,
                replicate_id=rep, model_seed=SEEDS[model], policy_seed=SEEDS[model],
                channel_seed=33000 + rep, workload_seed=43000 + rep, window_start=start,
                window_stop=stop, event_id=rep, delay_s=delay, backlog_mbit=9000 - 2 * delay,
                bs_energy_j=3 * delay + 100, worst_delay_s=2 * delay,
                online_updated_frames=(m + rep) % 5, target_mae=None if missing else delay / 32,
                first_round_evaluations=delay + 3 * m)


class Phase3cNumericalTest(unittest.TestCase):
    def test_factorial_contrasts(self):
        from analysis.phase3c_statistics import effects

        for cells in product((0, 1), repeat=8):
            with self.subTest(cells=cells):
                self.assertEqual(effects(cells), {key: _effect(key, cells) for key in CONTRASTS})

    def test_holm_in_input_order(self):
        from analysis.phase3c_statistics import holm

        for sample in ((0.01, 0.021, 0.022, 0.60, 0.95), (0.0, 0.02, 0.02, 0.9, 1.0)):
            for values in set(permutations(sample)):
                with self.subTest(values=values):
                    actual = holm(values)
                    self.assertIsInstance(actual, list)
                    for result, expected in zip(actual, _holm_expected(values), strict=True):
                        self.assertAlmostEqual(result, expected)

    def test_exact_two_sided_signflip_including_ties(self):
        from analysis.phase3c_statistics import signflip

        for values in product(range(-2, 3), repeat=5):
            with self.subTest(values=values):
                self.assertEqual(signflip(values), _signflip_expected(values))


class Phase3cStatisticsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from analysis import phase3c_inputs as inputs, phase3c_statistics

        cls.spans = {(scenario, window): (start, stop) for scenario in inputs.SCENARIOS
                     for window, start, stop in inputs.windows(scenario)}
        cls.sources = {key: (key,) for key in cls.spans}
        common = set.intersection(*({w for s, w in cls.spans if s == scenario}
                                    for scenario in DYNAMIC))
        cls.dynamic = {('dynamic', window) for window in common}
        cls.sources.update({('dynamic', w): tuple((s, w) for s in DYNAMIC) for w in common})
        for burst, duration in enumerate((4, 8, 16, 32)):
            for suffix in ('_pre8', '', '_post8', '_post16'):
                cls.sources['B2', f'duration{duration}{suffix}'] = (
                    ('B2', f'burst{burst}{suffix}'), ('B2', f'burst{7 - burst}{suffix}'))

        directory = TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.out = Path(directory.name)
        records = (_record(s, w, span, method, rep) for (s, w), span in cls.spans.items()
                   for method, rep in product(METHODS, REPS))
        first = next(records)
        with (cls.out / 'per_replicate.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(first))
            writer.writeheader()
            writer.writerow(first)
            writer.writerows(records)
        with patch.object(phase3c_statistics, 'OUT', cls.out):
            phase3c_statistics.main()

    def _rows(self, table):
        with (self.out / f'{table}.csv').open(newline='', encoding='utf-8-sig') as stream:
            yield from csv.DictReader(stream)

    def _values(self, group, method, metric):
        values = []
        for rep in REPS:
            obs = [_record(*key, self.spans[key], method, rep)[metric] for key in self.sources[group]]
            values.append(None if None in obs else fmean(obs))
        return values

    def _differences(self, group, lhs, rhs, metric):
        left, right = (self._values(group, method, metric) for method in (lhs, rhs))
        return [None if None in (a, b) else a - b for a, b in zip(left, right)]

    def _assert_cell(self, row, field, value):
        if value is None:
            self.assertEqual(row[field], '', field)
        else:
            self.assertAlmostEqual(float(row[field]), value, places=10, msg=field)

    def _assert_series(self, row, values):
        for rep, value in enumerate(values):
            self._assert_cell(row, f'rep_{rep}', value)
        models = _model_means(values)
        for seed, value in zip(SEEDS, models):
            self._assert_cell(row, f'model_{seed}', value)
        complete = [v for v in models if v is not None]
        mean = fmean(complete) if complete else None
        std = stdev(complete) if len(complete) > 1 else None
        width = 2.7764451051977934 * std / sqrt(5) if len(complete) == 5 else None
        for field, value in dict(n=len(complete), n_replicates=sum(v is not None for v in values),
                                 mean=mean, std=std, ci95_low=None if width is None else mean - width,
                                 ci95_high=None if width is None else mean + width).items():
            self._assert_cell(row, field, value)

    def test_summary_windows_and_model_means(self):
        self.assertTrue(all(self.spans[s, 'warm'] == (128, 512) for s in DYNAMIC))
        combined = self.sources.keys() - self.spans.keys()
        for table, groups in (('summary', set(self.sources)), ('dynamic_summary', self.dynamic)):
            seen = set()
            for row in self._rows(table):
                group = row['scenario'], row['window']
                method, metric = row['method'], row['metric']
                self.assertIn(group, groups)
                self.assertNotIn((*group, method, metric), seen)
                seen.add((*group, method, metric))
                if group in combined and method == METHODS[9] and metric in METRICS:
                    with self.subTest(table=table, group=group, metric=metric):
                        self._assert_series(row, self._values(group, method, metric))
            self.assertTrue({(*group, m, metric) for group, m, metric in
                             product(groups, METHODS, METRICS)} <= seen, table)

        seen = set()
        for row in self._rows('per_model_seed'):
            group = row['scenario'], row['window']
            method, seed = row['method'], int(row['model_seed'])
            self.assertNotIn((*group, method, seed), seen)
            seen.add((*group, method, seed))
            if group == PRIMARY_GROUP and method == METHODS[9]:
                for metric in METRICS:
                    models = _model_means(self._values(group, method, metric))
                    self._assert_cell(row, metric, models[SEEDS.index(seed)])
        self.assertEqual(seen, {(*group, m, seed) for group, m, seed in
                                product(self.sources, METHODS, SEEDS)})

    def test_all_pair_differences_and_required_directions(self):
        unordered = {frozenset(pair) for pair in combinations(METHODS, 2)}
        directed = {(METHODS[i], METHODS[j]) for i, j in (*PRIMARY, *EXPLORATORY)}
        seen = defaultdict(set)
        for row in self._rows('paired'):
            group = row['scenario'], row['window']
            lhs, rhs, metric = row['lhs'], row['rhs'], row['metric']
            pairs = seen[(*group, metric)]
            self.assertNotIn((lhs, rhs), pairs)
            pairs.add((lhs, rhs))
            if (group == ('A0', 'full512') and metric == 'delay_s') or (
                    group == PRIMARY_GROUP and (lhs, rhs) == (METHODS[9], METHODS[8])
                    and metric == 'target_mae'):
                diffs = self._differences(group, lhs, rhs, metric)
                with self.subTest(group=group, lhs=lhs, rhs=rhs, metric=metric):
                    self._assert_series(row, diffs)
                    if metric == 'delay_s':
                        models = _model_means(diffs)
                        self.assertEqual(row['direction'], 'lower_better')
                        self.assertEqual(tuple(int(row[k]) for k in ('wins', 'ties', 'losses')),
                                         (sum(v < 0 for v in models), models.count(0),
                                          sum(v > 0 for v in models)))
                        reference = fmean(self._values(group, rhs, metric))
                        self._assert_cell(row, 'relative_pct', 100 * fmean(models) / abs(reference))
        self.assertTrue({(*group, metric) for group, metric in product(self.sources, METRICS)} <= seen.keys())
        for (scenario, window, metric), pairs in seen.items():
            key = scenario, window, metric
            self.assertIn((scenario, window), self.sources)
            self.assertEqual(len(pairs), 120, key)
            self.assertEqual({frozenset(pair) for pair in pairs}, unordered, key)
            self.assertTrue(directed <= pairs, key)

    def test_factorial_table(self):
        seen = set()
        for row in self._rows('factorial_effects'):
            group = row['scenario'], row['window']
            effect, metric = row['effect'], row['metric']
            self.assertIn(group, self.sources)
            self.assertIn(effect, CONTRASTS)
            self.assertNotIn((*group, effect, metric), seen)
            seen.add((*group, effect, metric))
            if group in (('A0', 'full512'), ('B2', 'duration16_post8'), PRIMARY_GROUP) and metric in METRICS:
                cells = [self._values(group, method, metric) for method in METHODS[8:]]
                with self.subTest(group=group, effect=effect, metric=metric):
                    self._assert_series(row, [_effect(effect, values) for values in zip(*cells)])
        self.assertTrue({(*g, effect, metric) for g, effect, metric in
                         product(self.sources, CONTRASTS, METRICS)} <= seen)

    def test_primary_scope_order_and_p_values(self):
        from scipy.stats import t

        rows = list(self._rows('primary_comparisons'))
        pairs = [(METHODS[i], METHODS[j]) for i, j in PRIMARY]
        self.assertEqual([(r['comparison'], r['scenario'], r['window'], r['lhs'], r['rhs'], r['metric'])
                          for r in rows], [(f'P{i}', *PRIMARY_GROUP, *pair, 'delay_s')
                                           for i, pair in enumerate(pairs, 1)])
        diffs = [self._differences(PRIMARY_GROUP, *pair, 'delay_s') for pair in pairs]
        models = [_model_means(values) for values in diffs]
        self.assertEqual(models, [list(values) for values in PRIMARY_VALUES])
        raw = []
        for model in models:
            mean, std = fmean(model), stdev(model)
            raw.append(2 * t.sf(abs(mean) * sqrt(5) / std, df=4) if std else float(mean == 0))
        for row, values, model, p, adjusted in zip(rows, diffs, models, raw, _holm_expected(raw)):
            with self.subTest(comparison=row['comparison']):
                self._assert_series(row, values)
                self._assert_cell(row, 'p_raw', p)
                self._assert_cell(row, 'p_holm', adjusted)
                self._assert_cell(row, 'p_signflip', _signflip_expected(model))
