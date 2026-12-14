"""CPU-only contract tests for analysis.cross_site_report.

The fixtures are tiny synthetic JSON artifacts; no environment, policy, model,
GPU or formal experiment is constructed. The end-to-end fixture covers the
complete 3 scenarios x 5 seeds x 5 methods input matrix.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy import stats

from analysis import cross_site_report as report


METHOD_BASE = {
    'LocalEquiv': 4.0,
    'LocalEquiv_K': 3.5,
    'CrossPool_K': 3.0,
    'HierAttn': 2.5,
    'PressureRule_K4': 3.2,
}
PENALTY_OFFSETS = {
    ('legacy', 'LocalEquiv_K'): (0.30, 0.20, 0.40, 0.15, 0.18),
    ('legacy', 'CrossPool_K'): (0.05, 0.10, 0.15, 0.20, 0.08),
    ('legacy', 'HierAttn'): (0.01, 0.05, 0.12, 0.03, 0.10),
    ('S1', 'LocalEquiv_K'): (-0.04, 0.00, 0.02, 0.05, 0.07),
    ('S2', 'LocalEquiv_K'): (0.12, 0.05, 0.02, -0.08, -0.14),
    ('S1', 'CrossPool_K'): (0.20, 0.40, 0.80, 1.20, 0.60),
    ('S2', 'CrossPool_K'): (0.65, 0.10, 0.60, 0.70, 0.15),
    ('S1', 'HierAttn'): (0.12, 0.18, 0.10, 0.30, 0.22),
    ('S2', 'HierAttn'): (0.18, 0.09, 0.15, 0.12, 0.30),
}
SECOND_HALF_SHIFT = {'LocalEquiv_K': 0.16, 'CrossPool_K': -0.10, 'HierAttn': 0.04}
RANKER_BASE = {
    'LocalEquiv_K': 1.0,
    'CrossPool_K': 0.9,
    'HierAttn': 0.8,
    'PressureRule': 0.95,
    'SatDelay': 0.95,  # deliberately tied with PressureRule to exercise 1e-12
}


def _rows(scenario, seed, name, frames=512):
    rows = []
    shape = (3, 10)
    offset = PENALTY_OFFSETS.get((scenario, name), (0.0,) * 5)[report.SEEDS.index(seed)]
    for frame in range(frames):
        shift = SECOND_HALF_SHIFT.get(name, 0.0) if frame >= 256 else 0.0
        penalty = np.full(shape, METHOD_BASE[name] + offset + shift + seed * 0.001 + frame * 1e-6)
        backlog = 10.0 + METHOD_BASE[name] + seed / 1000.0 + frame * 0.001
        rows.append({
            'scenario': scenario, 'seed': seed, 'method': name, 'frame': frame,
            'workload_bits': np.ones(shape).tolist(),
            'task_delay_penalty_s': penalty.tolist(),
            'cost_mean_seconds': float(penalty.mean()),
            'backlog_total_mbit': backlog,
            'bs_node_energy_j': [1.0 + METHOD_BASE[name], 2.0, 3.0],
            'leo_users_by_bs': [1.0, 2.0, 0.0],
            'leo_users': 3,
        })
    return rows


def _cf(name, seed):
    records = []
    # 32 uniformly spaced second-half frames.
    for frame in range(256, 512, 8):
        for snapshot in ('online', 'frozen'):
            for ranker, base in RANKER_BASE.items():
                score = base + frame * 1e-4
                phase_bias = 0.0
                if ranker == 'LocalEquiv_K':
                    score += 0.01 * report.SEEDS.index(seed)
                    score += 0.2 * (name == 'LocalEquiv_K') + 0.02 * (snapshot == 'frozen')
                    phase_bias = 0.03
                if ranker == 'SatDelay':
                    # A sub-tolerance perturbation must be a frame tie against
                    # PressureRule, and a visible difference against everyone else.
                    score = RANKER_BASE['PressureRule'] + frame * 1e-4 + 5e-13
                records.append({
                    'frame': frame, 'anchor': 4 + (frame // 8 + seed) % 3, 'snapshot': snapshot,
                    'ranker': ranker, 'phase_a': score + 0.1 + phase_bias, 'final': score,
                })
    return records


def _write_fixture(root):
    raw = root / 'raw'
    raw.mkdir(parents=True)
    for scenario in report.SCENARIOS:
        for seed in report.SEEDS:
            for name in report.METHODS:
                payload = {'rows': _rows(scenario, seed, name)}
                if scenario in report.PRIMARY_SCENARIOS and name in ('HierAttn', 'LocalEquiv_K'):
                    payload['cf'] = _cf(name, seed)
                (raw / f'{scenario}_{seed}_{name}.json').write_text(
                    json.dumps(payload), encoding='utf-8')
    with (root / 'offline_summary.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, ('name', 'seed', 'params', 'ap', 'top5', 'mae',
                                         'mean_ms', 'p95_ms'))
        writer.writeheader()
        for i, seed in enumerate(report.SEEDS):
            writer.writerow({'name': 'HierAttn', 'seed': seed, 'params': 'k=16',
                             'ap': 0.8 + i / 1000, 'top5': 0.7, 'mae': 0.1,
                             'mean_ms': 12.0, 'p95_ms': 20.0})


def _read_csv(path):
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


class CrossSiteReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        _write_fixture(cls.root)
        cls.artifacts = report.run(cls.root)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_run_publishes_exact_artifact_set(self):
        self.assertEqual(set(self.artifacts), set(report.ARTIFACTS))
        for name in report.ARTIFACTS:
            self.assertTrue((self.root / name).is_file(), name)
        self.assertEqual(self.artifacts[report.SUMMARY_CSV], (self.root / report.SUMMARY_CSV).resolve())

    def test_closed_loop_tables_cover_scenarios_windows_and_methods(self):
        summary = _read_csv(self.root / report.SUMMARY_CSV)
        per_seed = _read_csv(self.root / report.PER_SEED_CSV)
        self.assertEqual({row['scenario'] for row in summary}, {'legacy', 'S1', 'S2'})
        self.assertEqual({row['window'] for row in summary}, {'full512', 'second_half'})
        self.assertEqual({row['method'] for row in summary}, set(report.METHODS))
        self.assertEqual({row['metric'] for row in summary}, {
            'delay_penalty_s', 'final_backlog_mbit', 'bs_energy_j_per_bs_frame', 'leo_jain',
            'worst_mean_station_delay_s', 'task_delay_completed_p95_s',
            'task_delay_completed_p99_s', 'same_frame_completion_rate',
        })
        self.assertIn('seed_42', summary[0])
        self.assertIn('seed_1000', summary[0])
        self.assertEqual({row['seed'] for row in per_seed},
                         {str(seed) for seed in report.SEEDS})
        primary_rows = {(row['scenario'], row['window'], row['method'])
                        for row in per_seed if row['window'] == 'full512'}
        self.assertEqual(primary_rows, {(scenario, 'full512', method)
                                       for scenario in report.SCENARIOS
                                       for method in report.METHODS})
        main = next(row for row in summary if row['scenario'] == 'S1'
                    and row['window'] == 'full512' and row['method'] == 'HierAttn'
                    and row['metric'] == report.PRIMARY_METRIC)
        self.assertEqual(main['n'], '5')
        expected = (2.5 + np.mean(PENALTY_OFFSETS['S1', 'HierAttn'])
                    + np.mean(report.SEEDS) * 0.001 + np.mean(np.arange(512)) * 1e-6
                    + SECOND_HALF_SHIFT['HierAttn'] / 2)
        self.assertAlmostEqual(float(main['mean']), expected, places=9)
        self.assertGreater(float(main['ci95_low']), 0.0)

    def test_s2_phases_have_four_bound_windows(self):
        rows = _read_csv(self.root / report.S2_PHASES_CSV)
        self.assertTrue(rows)
        self.assertEqual({row['window'] for row in rows},
                         {name for name, *_rest in report.PHASES})
        self.assertEqual({(row['window'], row['frame_start'], row['frame_stop_exclusive'],
                           row['hotspot_stations']) for row in rows},
                         {('phase_A', '0', '128', 'BS0'), ('phase_B', '128', '256', 'BS1'),
                          ('phase_C', '256', '384', 'BS2'), ('phase_D', '384', '512', 'BS0+BS1')})
        phases = [row for row in rows if row['method'] == 'LocalEquiv'
                  and row['metric'] == report.PRIMARY_METRIC]
        for i, row in enumerate(phases):
            expected = 4.0 + 0.042 + np.mean(np.arange(i * 128, (i + 1) * 128)) * 1e-6
            self.assertAlmostEqual(float(row['seed_42']), expected)

    def test_primary_holm_family_and_descriptive_contrasts(self):
        rows = _read_csv(self.root / report.PRIMARY_CSV)
        primary = [row for row in rows if row['kind'] == 'primary']
        self.assertEqual([row['comparison'] for row in primary], ['P1', 'P2', 'P3', 'P4'])
        self.assertEqual({row['scenario'] for row in primary}, {'S1+S2'})
        self.assertEqual({row['holm_family'] for row in primary},
                         {'S1+S2 equal-weight P1-P4 (4 tests)'})
        self.assertFalse({'p_adjusted', 'p_holm_within_scenario', 'reject'} & primary[0].keys())

        def method_sample(scenario, method):
            offsets = PENALTY_OFFSETS.get((scenario, method), (0.0,) * 5)
            return (METHOD_BASE[method] + np.asarray(offsets) + np.asarray(report.SEEDS) * 0.001
                    + SECOND_HALF_SHIFT.get(method, 0.0) / 2)

        def assert_effect(row, differences):
            self.assertEqual(row['metric'], report.PRIMARY_METRIC)
            self.assertEqual(row['window'], 'full512')
            self.assertEqual(row['n'], '5')
            self.assertAlmostEqual(float(row['mean']), differences.mean(), places=10)
            lo, hi = stats.t.interval(0.95, 4, loc=differences.mean(), scale=stats.sem(differences))
            self.assertAlmostEqual(float(row['ci95_low']), lo, places=10)
            self.assertAlmostEqual(float(row['ci95_high']), hi, places=10)
            np.testing.assert_allclose([float(row[f'seed_{seed}']) for seed in report.SEEDS],
                                       differences, atol=1e-12)

        primary_p = []
        for row in primary:
            left, right = (np.mean([method_sample(scenario, row[field])
                                    for scenario in ('S1', 'S2')], axis=0)
                           for field in ('method_a', 'method_b'))
            expected = stats.ttest_rel(left, right, alternative='two-sided')
            with self.subTest(comparison=row['comparison']):
                assert_effect(row, left - right)
                self.assertEqual(row['df'], '4')
                self.assertAlmostEqual(float(row['t_stat']), expected.statistic, places=10)
                self.assertAlmostEqual(float(row['p_value']), expected.pvalue, places=12)
                primary_p.append(expected.pvalue)

        order = np.argsort(primary_p)
        ordered_holm = np.minimum(1.0, np.maximum.accumulate(np.asarray(primary_p)[order]
                                                           * np.arange(4, 0, -1)))
        for index, adjusted in zip(order, ordered_holm):
            self.assertAlmostEqual(float(primary[index]['p_holm']), adjusted, places=12)
            self.assertEqual(primary[index]['reject_holm'], str(adjusted <= 0.05))
        self.assertEqual({row['comparison'] for row in primary if row['reject_holm'] == 'True'},
                         {'P1', 'P3', 'P4'})

        descriptive = [row for row in rows if row['kind'] != 'primary']
        expected_keys = {('scenario' if label.startswith('P') else 'exploratory', scenario, label)
                         for scenario in report.SCENARIOS
                         for label, _left, _right in (*report.PRIMARY_CONTRASTS,
                                                      *report.EXPLORATORY_CONTRASTS)}
        self.assertEqual(len(descriptive), 18)
        self.assertEqual({(row['kind'], row['scenario'], row['comparison'])
                          for row in descriptive}, expected_keys)
        for row in descriptive:
            self.assertTrue(all(row[field] == '' for field in (
                'p_value', 'p_holm', 'reject_holm', 'alpha', 'holm_family')))
            left, right = (method_sample(row['scenario'], row[field])
                           for field in ('method_a', 'method_b'))
            assert_effect(row, left - right)

    def test_primary_requires_both_scenarios_for_each_seed(self):
        per_seed = _read_csv(self.root / report.PER_SEED_CSV)
        for row in per_seed:
            row['seed'] = int(row['seed'])
            row[report.PRIMARY_METRIC] = float(row[report.PRIMARY_METRIC])
        filtered = [row for row in per_seed if
                    (row['scenario'], row['seed'], row['method'], row['window']) !=
                    ('S2', 1000, 'HierAttn', 'full512')]
        with self.assertRaisesRegex(ValueError, 'HierAttn, seed 1000'):
            report.build_primary(filtered)

    def test_cf_all_pairwise_with_seed_ci_and_frame_ties(self):
        rows = _read_csv(self.root / report.CF_CSV)
        self.assertEqual(len(rows), 2 * 2 * 2 * 2 * 10)
        self.assertNotIn('anchor', rows[0])
        self.assertEqual({row['mother'] for row in rows}, {'HierAttn', 'LocalEquiv_K'})
        self.assertEqual({row['metric'] for row in rows}, set(report.CF_METRICS))
        self.assertTrue(all(row['tolerance'] == '1e-12' for row in rows))
        self.assertTrue(all(row['n_seeds'] == '5' for row in rows))
        self.assertTrue(all(row['frames_per_seed'] == '32' for row in rows))
        self.assertTrue(all(row['n_frames'] == '160' for row in rows))
        self.assertTrue(all(sum(int(row[field]) for field in ('wins', 'ties', 'losses')) == 160
                            for row in rows))

        def pick(mother, snapshot, metric, a, b):
            return next(row for row in rows
                        if row['scenario'] == 'S1' and row['mother'] == mother
                        and row['snapshot'] == snapshot and row['metric'] == metric
                        and row['ranker_a'] == a and row['ranker_b'] == b)

        comparison = pick('HierAttn', 'online', 'final', 'LocalEquiv_K', 'CrossPool_K')
        differences = np.array([0.10, 0.11, 0.12, 0.13, 0.14])
        self.assertAlmostEqual(float(comparison['mean']), 0.12, places=9)
        np.testing.assert_allclose([float(comparison[f'seed_{seed}']) for seed in report.SEEDS],
                                   differences, atol=1e-12)
        np.testing.assert_allclose([float(comparison['ci95_low']), float(comparison['ci95_high'])],
                                   stats.t.interval(0.95, 4, loc=0.12, scale=stats.sem(differences)))
        other = pick('LocalEquiv_K', 'frozen', 'phase_a', 'LocalEquiv_K', 'CrossPool_K')
        self.assertAlmostEqual(float(other['mean']), 0.37, places=9)
        self.assertEqual((comparison['wins'], comparison['ties'], comparison['losses']),
                         ('0', '0', '160'))
        tie = pick('HierAttn', 'online', 'final', 'PressureRule', 'SatDelay')
        self.assertEqual((tie['wins'], tie['ties'], tie['losses']), ('0', '160', '0'))
        self.assertAlmostEqual(float(tie['mean']), -5e-13, places=12)

    def test_cf_requires_shared_anchor_and_complete_frames(self):
        bundles = {(scenario, seed, name): {'cf': _cf(name, seed), 'path': 'synthetic.json'}
                   for scenario in ('S1', 'S2') for seed in report.SEEDS
                   for name in ('HierAttn', 'LocalEquiv_K')}
        cf = bundles['S1', 42, 'HierAttn']['cf']
        record = next(item for item in cf if item['snapshot'] == 'frozen')
        record['anchor'] += 1
        with self.assertRaisesRegex(ValueError, 'inconsistent cf anchor at frame 256'):
            report.load_cf(bundles)
        cf.remove(record)
        with self.assertRaisesRegex(ValueError, 'missing counterfactual scores'):
            report.load_cf(bundles)

    def test_report_opens_with_five_conclusions_and_includes_offline_table(self):
        text = (self.root / report.REPORT).read_text(encoding='utf-8')
        lines = text.splitlines()
        self.assertEqual(len(lines[:5]), 5)
        for index, label in enumerate(('P1', 'P2', 'P3', 'P4')):
            self.assertIn(f'结论 {label}', lines[index])
            self.assertIn('S1/S2 等权合并差', lines[index])
            self.assertIn('p_holm=', lines[index])
        self.assertIn('结论 5/5', lines[4])
        self.assertIn('4 项主检验通过 3 项（P1、P3、P4）', lines[4])
        self.assertEqual(lines[5], '')
        self.assertTrue(lines[6].startswith('# 跨站四层'))
        self.assertIn('| name | seed | params | ap | top5 | mae | mean_ms | p95_ms |', text)
        self.assertIn('legacy full512 主指标', text)
        self.assertIn('HierAttn', text)
        self.assertIn('0.8', text)
        self.assertIn('offline_summary.csv', text)
        self.assertIn('`256:512:8`', text)
        self.assertIn('`online` 使用各自母轨迹同一帧决策前', text)
        self.assertIn('(sum Q_bs + 非本地负荷) / Q_ref_phys / (1 + (负荷 / R_sat + prop) / tau)', text)
        for name in report.ARTIFACTS:
            self.assertIn(f']({name})', text)

    def test_metric_extraction_from_raw_rows(self):
        rows = []
        shape = (3, 10)
        for frame in range(4):
            penalty = np.full(shape, 1.0 + frame)
            rows.append({
                'frame': frame,
                'workload_bits': np.ones(shape).tolist(),
                'task_delay_penalty_s': penalty.tolist(),
                'backlog_total_mbit': 2.0 + frame,
                'bs_node_energy_j': [1.0, 2.0, 6.0],
                'leo_users_by_bs': [1.0, 3.0, 0.0],
                'task_delay_lower_s': np.full(shape, 1.0).tolist(),
                'task_delay_upper_s': np.full(shape, 1.0).tolist(),
            })
        metrics = report.window_metrics(rows, 0, 4)
        self.assertAlmostEqual(metrics['delay_penalty_s'], 2.5)
        self.assertAlmostEqual(metrics['final_backlog_mbit'], 5.0)
        self.assertAlmostEqual(metrics['bs_energy_j_per_bs_frame'], 3.0)
        self.assertAlmostEqual(metrics['leo_jain'], 16 / (3 * 10))
        self.assertAlmostEqual(metrics['worst_mean_station_delay_s'], 2.5)
        self.assertEqual(set(metrics), set(report.METRICS))
        for key in ('task_delay_completed_p95_s', 'task_delay_completed_p99_s',
                    'same_frame_completion_rate'):
            self.assertIsNone(metrics[key])
        for row in rows:
            del row['task_delay_upper_s'], row['task_delay_lower_s']
        penalty_only = report.window_metrics(rows, 0, 4)
        self.assertIsNone(penalty_only['task_delay_completed_p95_s'])
        self.assertIsNone(penalty_only['task_delay_completed_p99_s'])
        self.assertIsNone(penalty_only['same_frame_completion_rate'])

    def test_completion_metrics_use_exact_observations_and_immediate_flags(self):
        rows = [{
            'workload_bits': [[1, 1, 1, 1]],
            'task_delay_penalty_s': [[999, 999, 999, 999]],
            'task_delay_upper_s': [[100, 100, 100, 100]],
            'task_delay_exact_s': [[None, None, None, None]],
            'task_immediate_complete': [[False, False, False, False]],
            'backlog_total_mbit': 1.0,
            'bs_node_energy_j': [1.0],
            'leo_users_by_bs': [1],
        } for _ in range(4)]
        rows[1].update(workload_bits=[[1, 1, 1, 0]],
                       task_delay_exact_s=[[2, None, None, 0]],
                       task_immediate_complete=[[True, False, True, True]],
                       task_delay_resolutions=[dict(task_source_frame=0, station=0, user=0,
                                                    exact_s=50)])
        rows[2].update(task_delay_exact_s=[[None, 3, None, None]], task_delay_resolutions=[
            dict(task_source_frame=1, station=0, user=1, exact_s=4, upper_s=10),
            dict(task_source_frame=1, station=0, user=2, upper_s=10),
        ])
        rows[3]['task_delay_resolutions'] = [dict(task_source_frame=2, station=0, user=0,
                                                 exact_s=20)]
        metrics = report.window_metrics(rows, 1, 3)
        self.assertAlmostEqual(metrics['task_delay_completed_p95_s'], 3.9)
        self.assertAlmostEqual(metrics['task_delay_completed_p99_s'], 3.98)
        self.assertAlmostEqual(metrics['same_frame_completion_rate'], 2 / 7)
        later = report.window_metrics(rows, 1, 4)
        self.assertGreater(later['task_delay_completed_p95_s'], 4.0)

    def test_holm_stepdown_and_paired_direction(self):
        adjusted, rejected = report.holm([0.001, 0.004, 0.003, 0.20])
        self.assertEqual(rejected, [True, True, True, False])
        np.testing.assert_allclose(adjusted, [0.004, 0.009, 0.009, 0.20])
        left = {seed: 1.0 for seed in report.SEEDS}
        right = {seed: 2.0 for seed in report.SEEDS}
        paired = report.paired_difference(left, right)
        self.assertEqual((paired['n'], paired['wins'], paired['ties'], paired['losses']),
                         (5, 5, 0, 0))
        self.assertLess(paired['mean'], 0)
        self.assertAlmostEqual(paired['ci95_low'], -1.0)
        self.assertAlmostEqual(paired['ci95_high'], -1.0)
        tied = report.paired_difference(left, left)
        self.assertEqual(tied['p_value'], 1.0)
        self.assertEqual(tied['ties'], 5)

    def test_missing_raw_directory_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, 'raw directory'):
                report.run(Path(directory))


if __name__ == '__main__':
    unittest.main()
