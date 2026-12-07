"""CPU fixtures for the reporting contract. No replay, model or archive required."""
import csv
import hashlib
from importlib import import_module
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
import unittest
from unittest.mock import patch

from matplotlib.figure import Figure
import numpy as np

from analysis import run_v2_physical_step2_benchmark as step2
from analysis import v2_milestone3_report as report


PROFILE_METHODS = ('LocalEquiv_hybrid_b16_onlineSD', 'HierAttn_hybrid_b16_onlineSD',
                   'ResMLP_hybrid_b16', 'C_trueDPP_b16', 'LDA_trueDPP')
TRACKING_METHODS = ('MTD', 'C_trueDPP_b16', 'LocalEquiv_hybrid_b16_onlineSD',
                    'HierAttn_hybrid_b16_onlineSD', 'LDA_trueDPP')
LEGACY_METHODS = ('LDA_G1', 'MTD', 'C_trueDPP_b16', 'LDA_trueDPP',
                  'ResMLP_hybrid_b16', 'LocalEquiv_hybrid_b16', 'LocalEquiv_hybrid_b16_onlineSD',
                  'HierAttn_hybrid_b16', 'HierAttn_hybrid_b16_onlineSD')
RF_ARCHIVED_METHODS = (*LEGACY_METHODS[:4], 'HierAttn_hybrid_b16')
RF_METHODS = ('ResMLP_hybrid_b16', 'ResMLP_hybrid_b16_fastSD',
              'LocalEquiv_hybrid_b16', 'LocalEquiv_hybrid_b16_fastSD', 'HierAttn_hybrid_b16_fastSD')
RF_CONTROLS = {'ResMLP_hybrid_b16_fastSD': 'ResMLP_hybrid_b16',
               'LocalEquiv_hybrid_b16_fastSD': 'LocalEquiv_hybrid_b16',
               'HierAttn_hybrid_b16_fastSD': 'HierAttn_hybrid_b16'}
CSV_NAMES = {'s1_asymmetric_summary.csv', 's1_pair_differences.csv', 's2_tidal_summary.csv',
             's2_tidal_phases.csv', 's3_rf_fastsd_summary.csv', 's1_serial_latency.csv'}
FIGURE_NAMES = ('s1_asymmetric_comparison', 's2_tidal_tracking', 's2_tidal_phase_bars',
                's3_rf_fastsd_comparison')


def scenario_spec():
    name = 'analysis.v2_milestone3_scenarios'
    try:
        return import_module(name)
    except ModuleNotFoundError as error:
        if error.name != name:
            raise
    # The report-only checkout omits the runner and its scenario module.
    module = ModuleType(name)
    module.S1, module.S2, module.S3 = 'S1', 'S2', 'S3'
    module.SEEDS = (42, 123, 456, 789, 1000)
    module.HORIZONS = {'S1': 512, 'S2': 512, 'S3': 128}
    module.PASS_WINDOW = (34, 108)
    module.PHASES = ((0, 128, (0,)), (128, 256, (1,)), (256, 384, (2,)), (384, 512, (0, 1)))
    module.OUTPUT_RELATIVE = Path('results/v2_physical_scaling_20261205/milestone3_realistic_5seed')
    module.LEGACY_METHODS = LEGACY_METHODS
    module.RF_ARCHIVED_METHODS = RF_ARCHIVED_METHODS
    module.RF_METHODS = RF_METHODS
    return module


def row(scenario='S1', seed=42, method='LDA_G1', frame=0, *, leo=(1, 0, 0), queues=(5, 2, 0),
        penalty=(1, 2, 3), updates=0, steps=None, bs_uplink=True):
    local = np.ones((3, 10), dtype=int)
    bs = np.zeros_like(local)
    for station, count in enumerate(leo):
        local[station, :count] = 0
    # Also include a simultaneous BS uplink for the shared uplink cohort.
    if bs_uplink:
        local[2, -1] = 0
        bs[2, -1] = 1
    delay = np.repeat(np.asarray(penalty)[:, None], 10, axis=1)
    return {'scenario': scenario, 'seed': seed, 'method': method, 'frame': frame,
            'exogenous_hash': hashlib.sha256(f'{scenario}/{seed}/{frame}'.encode()).hexdigest(),
            'workload_bits': np.full((3, 10), 1.e6).tolist(), 'task_delay_penalty_s': delay.tolist(),
            'task_transmission_s': ((1 - local) * np.arange(1, 4)[:, None]).tolist(),
            'task_computation_s': np.full((3, 10), 2.).tolist(),
            'cost_mean_seconds': float(delay.mean()), 'leo_users_by_bs': list(leo),
            'action': {'l': local.tolist(), 'b': bs.tolist()},
            'after': {'Q_bs_bits': np.repeat(np.asarray(queues)[:, None] * 1.e5, 10, 1).tolist(),
                      'Q_sat_bits': np.zeros((3, 10)).tolist()},
            'backlog_total_mbit': sum(queues), 'bs_node_energy_j': [1., 2., 6.],
            'bs_virtual_queue_j': [0., 4., 8.], 'candidate_count': 16,
            'online_updates': updates, 'online_optimizer_steps': updates if steps is None else steps,
            'decision_ms': 150., 'training_ms': 8. * updates, 'frame_elapsed_ms': 170.}


def resolution(birth, upper, *, station=0, user=0):
    return {'task_source_frame': birth, 'station': station, 'user': user,
            'upper_s': upper, 'basis': 'observed_service'}


def tidal_records(seed, variant=0, *, zero_delay=False):
    if zero_delay:
        templates = [row('S2', seed, leo=(0, 0, 0), penalty=(0, 0, 0), bs_uplink=False)] * 4
    elif variant:
        templates = [row('S2', seed, leo=(1 + variant, 2 + phase, 3),
                         queues=(5 + variant, 2 + phase, 0),
                         penalty=(1 + variant, 2 + phase + seed / 1000, 3))
                     for phase in range(4)]
    else:
        standard = row('S2', seed)
        templates = [standard] * 3 + [row('S2', seed, leo=(2, 3, 4))]
    empty = np.zeros((3, 10)).tolist()
    one_task = np.zeros((3, 10))
    one_task[0, 0] = 1.e6
    births = {127: 1., 254: 2., 255: 3., 383: 4., 384: 5.}
    events = {128: (127, 9.), 255: (254, 6.), 256: (255, 8.), 384: (383, 10.), 511: (384, 11.)}
    records = []
    for frame in range(512):
        payload = templates[frame // 128]
        item = {**payload, 'frame': frame, 'workload_bits': one_task.tolist() if frame in births else empty,
                'exogenous_hash': hashlib.sha256(f'S2/{seed}/{frame}'.encode()).hexdigest()}
        if frame in births:
            lower = [[None] * 10 for _ in range(3)]
            lower[0][0] = births[frame]
            item['task_delay_lower_s'] = lower
        if frame in events:
            item['task_delay_resolutions'] = [resolution(*events[frame])]
        records.append(item)
    return records


class Milestone3ReportTests(unittest.TestCase):
    def setUp(self):
        self.spec = scenario_spec()
        self.enterContext(patch.object(report, '_scenarios', return_value=self.spec))

    def test_exact_task_statistics_and_station_reductions(self):
        first = row(leo=(1, 0, 0), queues=(10, 0, 0), penalty=(7, 2, 3))
        second = row(frame=1, leo=(1, 3, 0), queues=(0, 12, 0), penalty=(1, 8, 3))
        metrics = report.measure_window('S1', [first, second])
        expected = {'delay_penalty_s': 4., 'pooled_task_penalty_p95_s': 8.,
                    'worst_mean_station_delay_s': 5., 'delay_jain': 144 / 150,
                    'worst_mean_station_backlog_mbit': 6., 'mean_backlog_mbit': 11.,
                    'bs_energy_j_per_bs_frame': 3., 'bs_virtual_mean_j': 4.,
                    'hotspot_leo_share': .4, 'uplink_tasks': 7, 'uplink_mean_transmission_s': 2.,
                    'uplink_mean_computation_s': 2., 'uplink_transmission_share': .5}
        for key, value in expected.items():
            with self.subTest(metric=key):
                self.assertAlmostEqual(metrics[key], value)
        no_sat = report.measure_window('S1', [row(leo=(0, 0, 0))])
        self.assertIsNone(no_sat['hotspot_leo_share'])
        self.assertEqual(no_sat['task_delay_open_upper_tasks'], 30)
        self.assertIsNone(no_sat['task_delay_p95_lower_s'])

    def test_all_task_bound_open_and_finite_quantile(self):
        observation = row()
        observation['task_delay_lower_s'] = [[1.] * 10 for _ in range(3)]
        observation['task_delay_upper_s'] = [[3.] * 10 for _ in range(3)]
        observation['task_delay_upper_s'][0][0] = None
        finite = report.measure_window('S1', [observation])
        self.assertEqual(finite['task_delay_p95_lower_s'], 1.)
        self.assertEqual(finite['task_delay_p95_upper_s'], 3.)
        self.assertEqual(finite['task_delay_finite_upper_tasks'], 29)
        observation['task_delay_upper_s'][0][1] = None
        opened = report.measure_window('S1', [observation])
        self.assertIsNone(opened['task_delay_p95_upper_s'])
        self.assertEqual(opened['task_delay_open_upper_tasks'], 2)

    def test_resolution_tightens_bounds_without_changing_birth_rows(self):
        observations = [row(frame=frame) for frame in range(4)]
        birth = observations[0]
        birth['workload_bits'] = np.zeros((3, 10)).tolist()
        birth['workload_bits'][1][2] = 1.e6
        birth['task_delay_lower_s'] = [[None] * 10 for _ in range(3)]
        birth['task_delay_upper_s'] = [[None] * 10 for _ in range(3)]
        birth['task_delay_lower_s'][1][2] = 3.
        birth['task_delay_upper_s'][1][2] = 8.
        for observation in observations[1:]:
            observation['workload_bits'] = np.zeros((3, 10)).tolist()
        observations[1]['task_delay_resolutions'] = [resolution(0, 6., station=1, user=2)]
        observations[2]['task_delay_resolutions'] = [resolution(0, 7., station=1, user=2)]
        observations[3]['task_delay_resolutions'] = [resolution(0, 3., station=1, user=2)]
        for stop, upper in enumerate((8., 6., 6., 3.), start=1):
            with self.subTest(stop=stop):
                metrics = report.measure_window('S1', observations, stop=stop)
                self.assertEqual(metrics['task_delay_p95_upper_s'], upper)
                self.assertEqual(metrics['task_delay_p95_lower_s'], 3.)
                self.assertEqual(metrics['task_delay_exact_tasks'], int(stop == 4))
        self.assertEqual(birth['task_delay_upper_s'][1][2], 8.)
        self.assertEqual(report.measure_window('S1', observations, start=1)['task_delay_tasks'], 0)

    def test_reject_invalid_task_delay_evidence_at_its_observation_frame(self):
        first = row()
        first['task_delay_lower_s'] = [[2.] * 10 for _ in range(3)]
        first['workload_bits'][0][1] = 0.
        valid = resolution(0, 4.)
        cases = (
            ({**valid, 'task_source_frame': 1}, 'strictly earlier'),
            ({**valid, 'task_source_frame': 2}, 'strictly earlier'),
            ({**valid, 'task_source_frame': 0.0}, 'strictly earlier'),
            ({**valid, 'station': 3}, 'strictly earlier'),
            ({**valid, 'user': 1}, 'positive workload'),
            ({**valid, 'upper_s': float('inf')}, 'finite'),
            ({**valid, 'upper_s': float('nan')}, 'finite'),
            ({**valid, 'upper_s': 1.}, 'source lower bound'),
            ({**valid, 'basis': ''}, 'resolution basis'),
        )
        for invalid, message in cases:
            with self.subTest(resolution=invalid):
                observations = [first, {**row(frame=1), 'task_delay_resolutions': [invalid]}]
                self.assertIsNone(report.measure_window('S1', observations, stop=1)['task_delay_p95_upper_s'])
                with self.assertRaisesRegex(ValueError, message):
                    report.measure_window('S1', observations, start=1)
        with self.assertRaisesRegex(ValueError, 'contiguous prefix'):
            report.measure_window('S1', [first, row(frame=2)])
        first['task_delay_upper_s'] = [[1.] * 10 for _ in range(3)]
        with self.assertRaisesRegex(ValueError, 'lower bound exceeds'):
            report.measure_window('S1', [first])

    def test_paired_t_interval_and_undefined_seeds(self):
        seeds = self.spec.SEEDS
        first = dict(zip(seeds, [1, 2, 3, 4, 5], strict=True))
        second = {seed: 3 for seed in seeds}
        result = report.paired_interval(first, second, seeds)
        self.assertEqual((result['n'], result['wins'], result['ties'], result['losses']), (5, 2, 1, 2))
        self.assertEqual(result['mean'], 0.)
        self.assertAlmostEqual(result['ci95_high'], 1.9632431615)
        self.assertEqual(result['ci95_low'], -result['ci95_high'])
        self.assertEqual(result['seed_42'], -2)
        one = report.paired_interval(first, {42: 4}, seeds)
        self.assertEqual((one['n'], one['ci95_low'], one['undefined_pairs']), (1, None, 4))
        self.assertIsNone(one['seed_1000'])

    def test_bound_windows_and_tidal_restart(self):
        self.assertEqual(report.windows('S1', 512)['second_half'], (256, 512))
        self.assertEqual(report.windows('S2', 512)['phase_D'], (384, 512))
        self.assertEqual(set(report.windows('S2', 129, smoke=True)),
                         {'smoke_prefix', 'smoke_prefix_second_half', 'phase_A'})
        self.assertNotIn('pass_window', report.windows('S3', 107, smoke=True))
        self.assertEqual(report.windows('S3', 108, smoke=True)['pass_window'], (34, 108))
        self.assertEqual(report.windows('S3', 128)['post_pass'], (108, 128))
        with self.assertRaisesRegex(ValueError, 'horizon'):
            report.windows('S3', 107)
        records = [row('S2', frame=frame, leo=(4, 0, 0) if frame < 128 else (1, 2, 0))
                   for frame in range(130)]
        trace = list(report.tidal_tracking({('S2', 42, 'LDA_G1'): records}, ('LDA_G1',), (42,)))
        self.assertEqual(trace[127]['trailing_frame_start'], 112)
        self.assertEqual(trace[128]['trailing_frame_start'], 128)
        self.assertAlmostEqual(trace[128]['hotspot_leo_share'], 2 / 3)

    def test_profile_and_rf_update_boundary(self):
        prefix = [row(frame=i, updates=1 if i in (63, 64) else 0) for i in range(96)]
        prefix[0]['decision_ms'] = 80000.
        profile = report.profile_rows(('S1', 42, 'LDA_G1'), prefix)
        self.assertEqual((profile['frames'], profile['decision_mean_ms']), (32, 150.))
        self.assertEqual((profile['decision_le_150_ms_rate'], profile['frame_elapsed_le_150_ms_rate']), (1., 0.))
        self.assertEqual((profile['warmup_online_updates'], profile['online_updates']), (1, 1))
        frozen = [row('S3', method='ResMLP_hybrid_b16', frame=i) for i in range(3)]
        fast = [row('S3', method='ResMLP_hybrid_b16_fastSD', frame=i, updates=int(i == 1),
                    leo=(2, 0, 0) if i == 2 else (1, 0, 0))
                for i in range(3)]
        self.assertEqual(report._compare_rf_prefix(fast, frozen), (1, 2))
        fast[1] = row('S3', method='ResMLP_hybrid_b16_fastSD', frame=1, updates=1, leo=(2, 0, 0))
        with self.assertRaisesRegex(ValueError, 'before a prior update'):
            report._compare_rf_prefix(fast, frozen)

    def test_partial_native_timing_does_not_impute_unmeasured_frames(self):
        first, second = row(), row(frame=1, updates=1)
        first.pop('frame_elapsed_ms')
        second['frame_elapsed_ms'] = 183.
        second['dnn_forward_ms'] = 5.
        full = report.measure_window('S1', [first, second])
        self.assertIsNone(full['frame_elapsed_mean_ms'])
        self.assertIsNone(full['dnn_forward_p95_ms'])
        self.assertEqual(full['decision_mean_ms'], 150.)
        self.assertEqual(full['training_total_ms'], 8.)
        selected = report.measure_window('S1', [first, second], start=1)
        self.assertEqual(selected['frame_elapsed_mean_ms'], 183.)
        self.assertEqual(selected['dnn_forward_p95_ms'], 5.)
        self.assertEqual(selected['frame_elapsed_le_150_ms_rate'], 0.)

    def test_rf_pass_and_whole_update_amortization(self):
        methods = (*self.spec.RF_ARCHIVED_METHODS, *self.spec.RF_METHODS)
        jobs = {}
        for method in methods:
            fast = method.endswith('_fastSD')
            jobs['S3', 42, method] = [row('S3', method=method, frame=i,
                                         updates=int(fast and i in (34, 107)),
                                         steps=3 if fast and i in (34, 107) else 0,
                                         leo=(2, 0, 0) if fast and i > 34 else (1, 0, 0))
                                      for i in range(128)]
        timings = {item['method']: item for item in report._rf_timing_rows(self.spec, jobs, (42,), methods, False)}
        archived = timings['HierAttn_hybrid_b16']
        self.assertTrue(archived['archive_timing'])
        self.assertEqual(archived['online_optimizer_steps'], 0)
        timing = timings['HierAttn_hybrid_b16_fastSD']
        self.assertEqual((timing['online_updates'], timing['online_optimizer_steps']), (2, 6))
        self.assertEqual((timing['first_update_frame'], timing['first_changed_route_frame']), (34, 35))
        self.assertAlmostEqual(timing['training_ms_per_pass_frame'], 16 / 74)
        self.assertAlmostEqual(timing['training_ms_per_whole_frame'], 16 / 128)

    def assert_s1_comparisons(self, document, paired, windows):
        section = document.split('### S1 paired improvements', 1)[1].split('### S1 station', 1)[0]
        references = {'LocalEquiv_hybrid_b16_onlineSD': 'LocalEquiv_hybrid_b16',
                      'HierAttn_hybrid_b16_onlineSD': 'HierAttn_hybrid_b16'}
        rows = [tuple(line[2:].split(' | ', 3)[:3]) for line in section.splitlines()
                if line.startswith(tuple(f'| {window} | ' for window in windows))]
        self.assertCountEqual(rows, [(window, method, reference) for window in windows
                                    for method, frozen in references.items()
                                    for reference in (frozen, 'LDA_G1', 'C_trueDPP_b16', 'LDA_trueDPP')])
        all_pairs = set(combinations(self.spec.LEGACY_METHODS, 2))
        for window in windows:
            self.assertEqual({(item['method_a'], item['method_b']) for item in paired
                              if item['window'] == window}, all_pairs)

    def assert_publication_axes(self, figures, s1, phases, rf):
        s1_figure, tracking_figure, phase_figure, rf_figure = figures

        def assert_point(container, ordinate, row):
            line, _, (bars,) = container.lines
            self.assertAlmostEqual(float(line.get_xdata()[0]), float(row['mean']))
            self.assertEqual(line.get_ydata()[0], ordinate)
            np.testing.assert_allclose(bars.get_segments()[0],
                                       [[float(row['ci95_low']), ordinate],
                                        [float(row['ci95_high']), ordinate]])

        s1_metrics = {
            'Mean task PAoI penalty (s/task)': 'delay_penalty_s',
            'Mean network backlog (Mbit)': 'mean_backlog_mbit',
            'Worst station mean backlog (Mbit)': 'worst_mean_station_backlog_mbit',
            'Jain index of station mean penalties': 'delay_jain',
            'Mean BS energy (J/station/frame)': 'bs_energy_j_per_bs_frame',
            'BS0 hotspot share of LEO assignments': 'hotspot_leo_share',
        }
        self.assertEqual([ax.get_xlabel() for ax in s1_figure.axes], list(s1_metrics))
        self.assertEqual(s1_figure.axes[0].get_subplotspec().get_gridspec().get_geometry(), (2, 3))
        s1_values = {(r['method'], r['metric']): r for r in s1 if r['window'] == 'full512'}
        for ax in s1_figure.axes:
            self.assertEqual([tick.get_text() for tick in ax.get_yticklabels()],
                             [report._label(method) for method in self.spec.LEGACY_METHODS])
            metric = s1_metrics[ax.get_xlabel()]
            points = {container.lines[0].get_ydata()[0]: container for container in ax.containers}
            for i, method in enumerate(self.spec.LEGACY_METHODS):
                value = s1_values[method, metric]
                if method == 'ResMLP_hybrid_b16' and metric in ('delay_jain', 'hotspot_leo_share'):
                    self.assertNotIn(i, points)
                    self.assertIn(('—', i), [(label.get_text(), label.get_position()[1])
                                             for label in ax.texts])
                else:
                    assert_point(points[i], i, value)

        phase_labels = ['A · BS0', 'B · BS1', 'C · BS2', 'D · BS0+BS1']
        traces = [ax for ax in tracking_figure.axes if ax.axison]
        self.assertEqual([ax.get_title() for ax in traces], [
            'BS0 share of LEO assignments', 'BS1 share of LEO assignments',
            'BS2 share of LEO assignments', 'Current hotspot share of LEO assignments',
            'Network backlog (Mbit)'])
        for ax, expected in zip(traces, (2 / 9, 3 / 9, 4 / 9, 5 / 9, 7), strict=True):
            self.assertEqual([label.get_text() for label in ax.texts], phase_labels)
            spans = [span.get_path().transformed(span.get_transform()
                     - ax.get_xaxis_transform()).get_extents() for span in ax.patches]
            np.testing.assert_allclose([(span.xmin, span.width) for span in spans],
                                       [(start - .5, 128) for start in range(0, 512, 128)])
            self.assertEqual([(line.get_label(), line.get_xdata()[0], line.get_xdata()[-1])
                              for line in ax.lines],
                             [(method, start, start + 127) for start in range(0, 512, 128)
                              for method in TRACKING_METHODS])
            mtd_last = next(line for line in ax.lines if line.get_label() == 'MTD'
                            and line.get_xdata()[0] == 384)
            np.testing.assert_allclose(mtd_last.get_ydata(), expected)
            if ax.get_title() != 'Network backlog (Mbit)':
                without_leo = next(line for line in ax.lines if line.get_label() == 'C_trueDPP_b16')
                self.assertTrue(all(value is None for value in without_leo.get_ydata()))

        phase_metrics = {
            'Hotspot share of LEO assignments': 'hotspot_leo_share',
            'Mean task PAoI penalty (s/task)': 'delay_penalty_s',
            'Mean network backlog (Mbit)': 'mean_backlog_mbit',
            'Worst station mean penalty (s/task)': 'worst_mean_station_delay_s',
        }
        self.assertEqual([ax.get_ylabel() for ax in phase_figure.axes], list(phase_metrics))
        phase_values = {(r['method'], r['metric'], r['window']): r for r in phases}
        for ax in phase_figure.axes:
            metric = phase_metrics[ax.get_ylabel()]
            self.assertEqual([tick.get_text() for tick in ax.get_xticklabels()], phase_labels)
            plotted_methods = set(self.spec.LEGACY_METHODS)
            if metric == 'hotspot_leo_share':
                plotted_methods.remove('C_trueDPP_b16')
            self.assertEqual({bar.get_label() for bar in ax.containers if hasattr(bar, 'patches')},
                             plotted_methods)
            for method in plotted_methods:
                bars = [bar for bar in ax.containers if bar.get_label() == method]
                self.assertEqual(len(bars), 4)
                for phase, bar in enumerate(bars):
                    value = phase_values[method, metric, f'phase_{"ABCD"[phase]}']
                    (rect,) = bar.patches
                    x = rect.get_x() + rect.get_width() / 2
                    self.assertEqual(round(x), phase)
                    self.assertAlmostEqual(rect.get_height(), float(value['mean']))
                    (whisker,) = bar.errorbar.lines[2]
                    np.testing.assert_allclose(whisker.get_segments()[0],
                                               [[x, float(value['ci95_low'])],
                                                [x, float(value['ci95_high'])]])

        rf_metrics = {
            'Mean task PAoI penalty (s/task)': 'delay_penalty_s',
            'Mean network backlog (Mbit)': 'mean_backlog_mbit',
            'Pooled task penalty P95 (s)': 'pooled_task_penalty_p95_s',
            'Mean BS energy (J/station/frame)': 'bs_energy_j_per_bs_frame',
            'Mean decision time (ms/frame)': 'decision_mean_ms',
            'Mean end-to-end time (ms/frame)': 'frame_elapsed_mean_ms',
        }
        absolute_axes, delta_axes = rf_figure.axes[::2], rf_figure.axes[1::2]
        self.assertEqual([ax.get_xlabel() for ax in absolute_axes], list(rf_metrics))
        self.assertTrue(all(ax.get_xlabel() == 'fastSD − frozen' for ax in delta_axes))
        paired = tuple(method for adapted in self.spec.RF_METHODS if adapted in RF_CONTROLS
                       for method in (RF_CONTROLS[adapted], adapted))
        methods = (*paired, *(method for method in self.spec.RF_ARCHIVED_METHODS if method not in paired))
        labels = [f'{report._label(method)} (frozen)' if i in (0, 2, 4)
                  else report._label(method) for i, method in enumerate(methods)]
        absolute_values = {(r['method'], r['metric']): r for r in rf
                           if r['kind'] == 'method_summary' and r['window'] == 'pass_window'}
        delta_values = {(r['method_a'], r['method_b'], r['metric']): r for r in rf
                        if r['kind'] == 'paired_difference' and r['window'] == 'pass_window'}
        for ax, delta_ax in zip(absolute_axes, delta_axes, strict=True):
            metric = rf_metrics[ax.get_xlabel()]
            self.assertEqual([tick.get_text() for tick in ax.get_yticklabels()], labels)
            points = {container.lines[0].get_ydata()[0]: container for container in ax.containers}
            for i, method in enumerate(methods):
                value = absolute_values[method, metric]
                if method == 'LDA_trueDPP' and metric == 'frame_elapsed_mean_ms':
                    self.assertEqual(value['n'], '0')
                    self.assertNotIn(i, points)
                    self.assertIn('—', [label.get_text() for label in ax.texts])
                else:
                    assert_point(points[i], i, value)
            self.assertEqual(len(delta_ax.containers), 3)
            for i, point in enumerate(delta_ax.containers):
                frozen, adapted = methods[2 * i:2 * i + 2]
                assert_point(point, 2 * i + .5, delta_values[adapted, frozen, metric])

    def test_formal_and_smoke_publication_with_milestone3_rosters(self):
        def target(root, path):
            self.assertEqual(path.parent, root)
            path.parent.mkdir(parents=True, exist_ok=True)
            return path

        self.enterContext(patch.object(step2, 'target', target))
        tracking = self.enterContext(patch.object(report, 'tidal_tracking', wraps=report.tidal_tracking))
        figures = []
        savefig = Figure.savefig

        def capture_figure(figure, *args, **kwargs):
            if kwargs['format'] == 'png':
                figures.append(figure)
            return savefig(figure, *args, **kwargs)

        self.enterContext(patch.object(Figure, 'savefig', capture_figure))
        jobs = {}
        rf_methods = (*self.spec.RF_ARCHIVED_METHODS, *self.spec.RF_METHODS)
        self.assertEqual(self.spec.LEGACY_METHODS, LEGACY_METHODS)
        self.assertEqual(self.spec.RF_ARCHIVED_METHODS, RF_ARCHIVED_METHODS)
        self.assertEqual(self.spec.RF_METHODS, RF_METHODS)
        for seed in self.spec.SEEDS:
            for i, method in enumerate(LEGACY_METHODS):
                shift = i * (1 + seed / 1000) / 10
                zero_delay = method == 'ResMLP_hybrid_b16'
                s1 = row('S1', seed, method, leo=(0, 0, 0) if zero_delay else (i, 1, 0),
                         penalty=(0, 0, 0) if zero_delay else (2 - shift, 3 - shift, 4 - shift),
                         queues=(14 - shift, i / 2, 3), bs_uplink=not zero_delay)
                s1['bs_node_energy_j'] = [i + 1., 2., 6.]
                if method == 'LDA_trueDPP':
                    s1.pop('frame_elapsed_ms')
                elif method.endswith('_onlineSD'):
                    s1['dnn_forward_ms'] = 4.
                jobs['S1', seed, method] = [
                    dict(s1, frame=frame,
                         exogenous_hash=hashlib.sha256(f'S1/{seed}/{frame}'.encode()).hexdigest())
                    for frame in range(512)]
                jobs['S2', seed, method] = [dict(item, method=method) for item in tidal_records(
                    seed, 0 if method == 'MTD' else i + 1, zero_delay=method == 'C_trueDPP_b16')]
            for i, method in enumerate(rf_methods):
                source_method = 'Arch4_HierAttn_hybrid_b16' if method == 'HierAttn_hybrid_b16' else method
                fast = method.endswith('_fastSD')
                trajectory = []
                for frame in range(128):
                    shift = i + (i + 1) * seed / 1000 if 34 <= frame < 108 else 30.
                    item = row('S3', seed, source_method, frame, penalty=(shift, 3., 5.),
                               queues=(shift, 2., 3.), updates=int(fast and frame in (34, 107)),
                               steps=3 if fast and frame in (34, 107) else 0)
                    item.update(decision_ms=100. + shift, frame_elapsed_ms=125. + 2 * shift,
                                pass_available=34 <= frame < 108)
                    if method in RF_ARCHIVED_METHODS:
                        item.pop('scenario')
                        item['arm'] = 'rf'
                    if method == 'LDA_trueDPP':
                        item.pop('frame_elapsed_ms')
                    item['bs_node_energy_j'] = [shift, 4., 5.]
                    trajectory.append(item)
                jobs['S3', seed, method] = trajectory
        profiles = {method: jobs['S1', 42, method][:96] for method in reversed(PROFILE_METHODS)}
        root = Path(self.enterContext(TemporaryDirectory())) / self.spec.OUTPUT_RELATIVE
        receipts = report.publish(root, jobs, profiles, {'stage': 'run',
                                  'csv_names': {'summary': 'unexpected.csv'}, 'tracking_methods': ('LDA_G1',)})
        tracking.assert_called_once_with(jobs, TRACKING_METHODS, self.spec.SEEDS)
        names = {'report.md', *CSV_NAMES, *(f'{name}.{ext}' for name in FIGURE_NAMES for ext in ('png', 'pdf'))}
        self.assertEqual(set(receipts), names)
        self.assertEqual({path.name for path in root.iterdir()}, names)
        report.verify_artifacts(root, receipts)
        wrong_receipts = receipts.copy()
        wrong_receipts['unexpected.csv'] = wrong_receipts.pop('s1_asymmetric_summary.csv')
        with self.assertRaisesRegex(ValueError, 'exact publication artifact set'):
            report.verify_artifacts(root, wrong_receipts)
        document = (root / 'report.md').read_text()
        self.assertIn('accumulated task delay p95 bounds', document.lower())
        for name in names - {'report.md'}:
            with self.subTest(artifact=name):
                self.assertIn(f']({name})', document)
                if name.endswith('.pdf'):
                    data = (root / name).read_bytes()
                    self.assertTrue(data.startswith(b'%PDF'))
                    self.assertNotIn(b'/Subtype /Image', data)

        def read_csv(name, publication=root):
            with (publication / name).open(newline='') as stream:
                return list(csv.DictReader(stream))

        for name, scenario in (('s1_asymmetric_summary.csv', 'S1'), ('s1_pair_differences.csv', 'S1'),
                               ('s2_tidal_summary.csv', 'S2')):
            records = read_csv(name)
            self.assertEqual({item['scenario'] for item in records}, {scenario})
            self.assertEqual({(item['window'], item['frame_start'], item['frame_stop_exclusive']) for item in records},
                             {('full512', '0', '512'), ('second_half', '256', '512')})
        for name in ('s1_asymmetric_summary.csv', 's2_tidal_summary.csv'):
            self.assertEqual(tuple(item['method'] for item in read_csv(name)
                                   if item['window'] == 'full512' and item['metric'] == 'delay_penalty_s'),
                             LEGACY_METHODS)
        paired = read_csv('s1_pair_differences.csv')
        self.assert_s1_comparisons(document, paired, ('full512', 'second_half'))
        penalty_pair = next(item for item in paired if (item['window'], item['metric']) ==
                            ('full512', 'delay_penalty_s') and (item['method_a'], item['method_b']) ==
                            ('LDA_G1', 'LocalEquiv_hybrid_b16_onlineSD'))
        self.assertEqual((penalty_pair['n'], penalty_pair['losses']), ('5', '5'))
        self.assertAlmostEqual(float(penalty_pair['seed_1000']), 1.2)
        self.assertGreater(float(penalty_pair['ci95_low']), 0)
        self.assertIn('| full512 | LocalEquiv_hybrid_b16_onlineSD | LDA_G1 | -0.8892', document)
        self.assertIn('| full512 | LocalEquiv_hybrid_b16_onlineSD | LocalEquiv_hybrid_b16 | -0.1482', document)
        self.assertIn('Transmission (s) | Computation (s) | Transmission share', document)
        self.assertIn('| LDA_G1 | 4 [4, 4] (n=5)', document)
        zero = {item['metric']: item for item in read_csv('s1_asymmetric_summary.csv')
                if item['method'] == 'ResMLP_hybrid_b16' and item['window'] == 'full512'}
        self.assertEqual((float(zero['delay_penalty_s']['mean']), zero['delay_penalty_s']['n']), (0., '5'))
        for metric in ('delay_jain', 'hotspot_leo_share', 'uplink_mean_transmission_s', 'uplink_transmission_share'):
            self.assertEqual((zero[metric]['mean'], zero[metric]['n']), ('', '0'))

        phases = read_csv('s2_tidal_phases.csv')
        self.assertEqual({(item['window'], item['frame_start'], item['frame_stop_exclusive'],
                           item['hotspot_stations']) for item in phases},
                         {('phase_A', '0', '128', 'BS0'), ('phase_B', '128', '256', 'BS1'),
                          ('phase_C', '256', '384', 'BS2'), ('phase_D', '384', '512', 'BS0+BS1')})
        observed = {(item['window'], item['metric']): item['seed_42']
                    for item in (*read_csv('s2_tidal_summary.csv'), *phases) if item['method'] == 'MTD'}
        # These values distinguish window births from earlier births and observations after the cutoff.
        for window, lower, upper, open_count, finite_count in (
            ('full512', 4.8, 10.8, 0, 5), ('second_half', 4.95, 10.95, 0, 2),
            ('phase_A', 1., None, 1, 0), ('phase_B', 2.95, None, 1, 1),
            ('phase_C', 4., None, 1, 0), ('phase_D', 5., 11., 0, 1),
        ):
            with self.subTest(window=window):
                self.assertAlmostEqual(float(observed[window, 'task_delay_p95_lower_s']), lower)
                actual_upper = observed[window, 'task_delay_p95_upper_s']
                if upper is None:
                    self.assertEqual(actual_upper, '')
                else:
                    self.assertAlmostEqual(float(actual_upper), upper)
                self.assertEqual(int(observed[window, 'task_delay_open_upper_tasks']), open_count)
                self.assertEqual(int(observed[window, 'task_delay_finite_upper_tasks']), finite_count)
                self.assertEqual(float(observed[window, 'pooled_task_penalty_p95_s']), 3.)
        self.assertAlmostEqual(float(observed['phase_D', 'hotspot_leo_share']), 5 / 9)
        self.assertIn('| MTD | 1 (n=5) → 1 (n=5) | 0 (n=5) → 0 (n=5) | '
                      '0 (n=5) → 0 (n=5) | 0.55556 (n=5) → 0.55556 (n=5) |', document)
        self.assertIn('| C_trueDPP_b16 | — (n=0) → — (n=0) |', document)
        self.assertIn('| A · BS0 | C_trueDPP_b16 · 0 [0, 0] (n=5) |', document)

        rf = read_csv('s3_rf_fastsd_summary.csv')
        self.assertEqual({item['kind'] for item in rf}, {'method_summary', 'paired_difference', 'seed_timing'})
        for window in ('continuous_all', 'pre_pass', 'pass_window', 'post_pass'):
            self.assertEqual({item['method'] for item in rf
                              if item['kind'] == 'method_summary' and item['window'] == window}, set(rf_methods))
            self.assertEqual({(item['method_a'], item['method_b']) for item in rf
                              if item['kind'] == 'paired_difference' and item['window'] == window},
                             set(RF_CONTROLS.items()))
        timing = {(item['seed'], item['method']) for item in rf if item['kind'] == 'seed_timing'}
        self.assertEqual(timing, {(str(seed), method) for seed in self.spec.SEEDS for method in rf_methods})
        fast = next(item for item in rf if item['kind'] == 'seed_timing' and item['seed'] == '42'
                    and item['method'] == 'HierAttn_hybrid_b16_fastSD')
        self.assertEqual((fast['online_updates'], fast['online_optimizer_steps']), ('2', '6'))
        self.assertAlmostEqual(float(fast['training_ms_per_pass_frame']), 16 / 74)
        self.assertAlmostEqual(float(fast['training_ms_per_whole_frame']), 16 / 128)
        self.assertIn('| HierAttn_hybrid_b16_fastSD | 7.2733', document)
        self.assertIn('Δ PAoI vs LDA_trueDPP (s/task)', document)
        profiles_csv = read_csv('s1_serial_latency.csv')
        self.assertEqual([item['method'] for item in profiles_csv], list(PROFILE_METHODS))
        self.assertEqual(profiles_csv[0]['dnn_forward_mean_ms'], '4.0')
        self.assertEqual(profiles_csv[-1]['frame_elapsed_mean_ms'], '')
        self.assertEqual(profiles_csv[-1]['dnn_forward_mean_ms'], '')
        self.assertIn('| LDA_trueDPP | 150 / 150 | 100.0% | — / — | — | — / — |', document)
        self.assert_publication_axes(figures, read_csv('s1_asymmetric_summary.csv'), phases, rf)

        for rf_frames in (35, 128):
            with self.subTest(smoke_rf_frames=rf_frames), TemporaryDirectory() as directory:
                smoke = {(scenario, seed, method): trajectory[:rf_frames if scenario == 'S3' else 7]
                         for (scenario, seed, method), trajectory in jobs.items() if seed == 42}
                smoke_root = Path(directory) / self.spec.OUTPUT_RELATIVE / 'smoke'
                smoke_receipts = report.publish(smoke_root, smoke, profiles,
                                                {'stage': 'smoke', 'tracking_methods': ('LDA_G1',)})
                self.assertEqual(set(smoke_receipts), names)
                report.verify_artifacts(smoke_root, smoke_receipts)
                tracking.assert_called_with(smoke, TRACKING_METHODS, (42,))
                smoke_document = (smoke_root / 'report.md').read_text()
                masks = ('smoke_prefix', 'smoke_prefix_second_half')
                self.assert_s1_comparisons(smoke_document, read_csv('s1_pair_differences.csv', smoke_root), masks)
                for name in ('s1_asymmetric_summary.csv', 's2_tidal_summary.csv'):
                    records = read_csv(name, smoke_root)
                    self.assertEqual({(item['window'], item['method']) for item in records},
                                     {(window, method) for window in masks for method in LEGACY_METHODS})
                    self.assertTrue(all(item['seed_1000'] == '' and item['ci95_low'] == '' for item in records))
                rf_pass = [item for item in read_csv('s3_rf_fastsd_summary.csv', smoke_root)
                           if item['window'] == 'pass_window']
                if rf_frames == 35:
                    self.assertIn('RF pass unavailable in this prefix', smoke_document)
                    self.assertFalse(rf_pass)
                else:
                    self.assertEqual({item['method'] for item in rf_pass if item['kind'] == 'method_summary'},
                                     set(rf_methods))
                    self.assertEqual({(item['method_a'], item['method_b']) for item in rf_pass
                                      if item['kind'] == 'paired_difference'}, set(RF_CONTROLS.items()))
                    self.assertEqual({(item['frame_start'], item['frame_stop_exclusive']) for item in rf_pass},
                                     {('34', '108')})
                    self.assertTrue(all(item['ci95_low'] == '' for item in rf_pass))
