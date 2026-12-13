import unittest
import numpy as np

from analysis import p0_report as report


class Audit(unittest.TestCase):
    def test_main_and_interaction(self):
        self.assertEqual(tuple(report.effects(10., 8., 7., 4.)), (-3.5, -2.5, -1.))
        self.assertEqual(tuple(report.effects(2., 2., 2., 2.)), (0., 0., 0.))

    def test_paired(self):
        a = np.array([1., 3., 8., 14., 18.])
        d = report.interval((a + 2) - a)
        self.assertEqual(d['mean'], 2.)
        self.assertEqual(d['ci95_low'], 2.)
        self.assertAlmostEqual(report.interval(np.arange(5))['ci95_high'], 3.96324316, places=6)
        with self.assertRaises(ValueError):
            report.interval(a[:-1])

    def test_first_batch_only(self):
        bs = [[0], [0], [0]]
        path = [bs, [[1], [0], [0]], [[0], [0], [1]], [[1], [1], [0]]]
        r = dict(events=[{'new': 3}], candidate_path=[{'b': b} for b in path])
        self.assertEqual(tuple(report.count_bs(r)), (1, 0, 1))
        r['events'][0]['new'] = 4
        with self.assertRaises(ValueError):
            report.count_bs(r)

    def test_censoring_and_boundary(self):
        x = np.array([[[5., 10., np.nan]], [[5., np.nan, 4.]]])
        m = report.business(x)
        self.assertEqual(m['completed_tasks'], 4)
        self.assertEqual(m['delay_completed_max_s'], 10.)
        self.assertEqual(m['delay_censored_mean_s'], 39/6)
        self.assertEqual(m['same_frame_completion_rate'], .5)
        self.assertAlmostEqual(m['timeout_rate_1frame'], 2/6)
        self.assertAlmostEqual(m['timeout_eligible_rate_1frame'], .5)
        self.assertAlmostEqual(m['timeout_eligible_rate_2frame'], 1/3)

    def test_sat_old_first(self):
        old = np.array([[20e6]])
        service, energy, busy = report.old_sat(old, shared=True)
        self.assertAlmostEqual(service, 20e6)
        self.assertAlmostEqual(energy, 20e6 * 1e-24 * (80 / 5e-26)**(2/3))
        self.assertAlmostEqual(busy, 20e6 * 100 / (80 / (5e-26))**(1/3))
        np.testing.assert_allclose(report.old_sat(old, shared=False), (20e6, 3.2, 0.))

    def test_exclude_zero_workload(self):
        x = np.array([[[0., 3., np.nan]]])
        m = report.business(x, np.array([[[False, True, True]]]))
        self.assertEqual(m['total_tasks'], 2)
        self.assertEqual(m['same_frame_completion_rate'], .5)
        self.assertEqual(m['delay_completed_mean_s'], 3.)
        self.assertEqual(m['delay_censored_max_s'], 5.)

    def test_multiseed_contrasts_before_aggregation(self):
        a = np.arange(5.)
        score, order, interaction = report.effects(a, a-1, a-2, a-4)
        np.testing.assert_allclose(score, -2.5)
        np.testing.assert_allclose(order, -1.5)
        np.testing.assert_allclose(interaction, -1.)
        self.assertEqual(report.interval(order)['std'], 0.)

    def test_window_does_not_borrow_post_pass_service(self):
        rows = [dict(workload_bits=[[8e6]], cost_mean_seconds=5., backlog_total_mbit=2.,
                     bs_node_energy_j=[42.]) for _ in range(3)]
        data = report.measures(rows, np.array([[[4.]], [[6.]], [[2.]]]),
                               np.array([[[0.]], [[3e6]], [[0.]]]), 0, 2, False)
        self.assertEqual(data['completed_tasks'], 1)
        self.assertEqual(data['censored_tasks'], 1)
        self.assertEqual(data['delay_censored_max_s'], 5.)
        self.assertEqual(data['delay_completed_max_s'], 4.)
