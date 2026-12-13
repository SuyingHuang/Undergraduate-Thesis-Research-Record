"""Design and accounting checks for the supplemental P0 run."""
import unittest
from copy import deepcopy
from types import SimpleNamespace

from analysis import p0_experiment as exp
from analysis import v2_milestone3_scenarios as sc


class Design(unittest.TestCase):
    def test_product(self):
        jobs = list(exp.jobs())
        self.assertEqual(len(set(jobs)), 90)
        self.assertEqual(sum(sc.HORIZONS[s] for s, _, _ in jobs), 34560)
        self.assertEqual(sum(s == 'S3' for s, _, _ in jobs), 30)

    def test_native_factorial(self):
        case = sc.legacy_case('S1', 42, 1)
        cells = set()
        for method in exp.CELLS:
            _, cfg, learn = exp.configure(case, method)
            self.assertTrue(cfg.online_training_enabled)
            self.assertEqual(cfg.eval_budget, 16)
            self.assertFalse(cfg.include_baseline_candidates)
            self.assertEqual(cfg.sat_resource_model, 'multi_sat_ledger')
            self.assertEqual(cfg.completion_accounting_mode, 'unified')
            self.assertIsNone(learn)
            cells.add((cfg.upper_objective_mode, cfg.coordinate_proposal_order))
        self.assertEqual(cells, {(x, y) for x in ('linear','true_dpp')
                                 for y in ('sequential','interleaved')})
        self.assertEqual(case.cfg.completion_accounting_mode, 'legacy')

    def test_rf_frozen(self):
        case = sc.legacy_case('S1', 42, 1)
        cfg = deepcopy(case.cfg)
        cfg.channel_backend = 'spaceagent'
        cfg.online_training_enabled = False
        cfg.audit_baseline_candidates = cfg.include_baseline_candidates = True
        rf = SimpleNamespace(cfg=cfg, scenario='S3', seed=42, pass_mask=[False],
                             legacy_tape=None, workloads=case.workloads, hashes=case.hashes)
        for method in exp.RF:
            name, treatment, learn = exp.configure(rf, method)
            self.assertEqual(treatment.sat_resource_model, 'single_sat_shared')
            self.assertEqual(treatment.online_training_enabled, name.endswith('_fastSD'))
            self.assertEqual(learn, 'fastSD' if name.endswith('_fastSD') else None)
            if method.startswith('LDA'):
                self.assertTrue(treatment.include_baseline_candidates)
                self.assertFalse(hasattr(treatment, 'eval_budget'))

    def test_fixture(self):
        case = sc.legacy_case('S2', 123, 2)
        case.cfg.dnn_device = 'cpu'
        for method in exp.CELLS:
            rows = exp.trajectory(case, method, None)
            self.assertEqual([r['exogenous_hash'] for r in rows], list(case.hashes))
            self.assertEqual(rows[0]['method'], method)
            self.assertEqual(rows[0]['search_record']['budget'], 16)
            self.assertIn('old_bs_max_raw_residual_bits', rows[0]['task_zeroed_events'])
            self.assertIn('task_delay_exact_s', rows[1])
