"""CPU regressions for the Path B objective and its controlled sweep."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from itertools import product
from pathlib import Path
import math
import pickle
import struct
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from analysis import run_formal_parametric_sweeps as sweep
from analysis import run_v2_physical_v_sweep as runner
from analysis import scale_3x10_trajectory as base
from analysis.run_scale_3x10_true_dpp import checksum
from analysis.run_search_ablation import make_env
from config import SystemConfig
from utils.lyapunov import lyapunov_drift_from_states
from utils.objective import objective_coefficients
from utils.reproducibility import set_seed


class ObjectiveScalingTests(unittest.TestCase):
    def assert_legacy_bits(self, cfg):
        for include in (True, False):
            expected = {
                'queue': 1.0 / (1e9 * cfg.Q_ref),
                'paoi': (cfg.K_p / cfg.PAoI_ref) if include else 0.0,
                'energy': 1.0 / cfg.E_ref,
            }
            actual = objective_coefficients(cfg, include_paoi=include)
            self.assertEqual(list(actual), list(expected))
            self.assertEqual([struct.pack('!d', x) for x in actual.values()],
                             [struct.pack('!d', x) for x in expected.values()])

    def test_default_and_legacy_arithmetic_bit_for_bit(self):
        cfg = SystemConfig()
        self.assertEqual((cfg.objective_scaling_mode, cfg.Q_ref_phys, cfg.energy_weight_beta),
                         ('legacy_empirical', 12e6, 1.0))
        self.assert_legacy_bits(cfg)
        for fields in ((0.018, 0.123, 6.58, 0.3),
                       (753822.7996027403, 14.261291125341119, 70223.63028913195, 100),
                       (np.float64(876277.), np.float64(13.293), np.float64(36626.2), -0.0),
                       (2.17e-82, 3.54e17, 1.51e104, -123.456)):
            with self.subTest(fields=fields):
                cfg.Q_ref, cfg.PAoI_ref, cfg.E_ref, cfg.K_p = fields
                cfg.J, cfg.tau, cfg.Q_ref_phys = 0, -1, math.nan
                self.assert_legacy_bits(cfg)

    def test_old_objects_and_legacy_errors(self):
        cfg = SimpleNamespace(Q_ref=872.3, PAoI_ref=13.293, E_ref=36626.2, K_p=.013)
        self.assert_legacy_bits(cfg)
        legacy = SystemConfig()
        for name in ('objective_scaling_mode', 'Q_ref_phys', 'energy_weight_beta'):
            delattr(legacy, name)
        self.assert_legacy_bits(pickle.loads(pickle.dumps(legacy)))
        for key in ('Q_ref', 'PAoI_ref', 'E_ref'):
            for value in (0., -3., -math.inf):
                for include in (True, False):
                    with self.subTest(key=key, value=value, include=include):
                        invalid = SimpleNamespace(**{**vars(cfg), key: value})
                        with self.assertRaisesRegex(ValueError, '^Objective reference scales must be positive$'):
                            objective_coefficients(invalid, include_paoi=include)
        self.assert_legacy_bits(SimpleNamespace(Q_ref=math.inf, PAoI_ref=math.nan,
                                                E_ref=math.inf, K_p=1.))
        del cfg.K_p
        self.assertEqual(objective_coefficients(cfg, include_paoi=False)['paoi'], 0.0)
        with self.assertRaises(AttributeError):
            objective_coefficients(cfg)

    def test_physical_values_and_fixed_reference(self):
        cfg = SystemConfig()
        cfg.objective_scaling_mode = 'physical'
        for key in ('Q_ref', 'PAoI_ref', 'E_ref'):
            delattr(cfg, key)
        for size, v in product((4e6, 12e6, 24e6), runner.VALUES):
            with self.subTest(L_mean=size, V=v):
                cfg.L_mean, cfg.K_p = size, v
                weights = objective_coefficients(cfg)
                self.assertEqual(cfg.Q_ref_phys, 12e6)
                self.assertEqual(weights['queue'], 1.0 / (10 * (12e6 ** 2)))
                self.assertEqual(weights['energy'], 1.0 / (180.0 ** 2))
                self.assertEqual(weights['paoi'], v / (10 * 5.0))
                self.assertTrue(math.isclose(weights['paoi'], .02 * v, rel_tol=1e-15))
                self.assertEqual(objective_coefficients(cfg, include_paoi=False),
                                 {**weights, 'paoi': 0.0})
        cfg.energy_weight_beta = 2.5
        self.assertEqual(objective_coefficients(cfg)['energy'], 2.5 / (180.0 ** 2))
        del cfg.K_p
        self.assertEqual(objective_coefficients(cfg, include_paoi=False)['paoi'], 0.0)

    def test_physical_validation_and_explicit_unknown_mode(self):
        cfg = SystemConfig()
        cfg.objective_scaling_mode = 'physical'
        for name in ('J', 'Q_ref_phys', 'E_max_BS', 'tau', 'energy_weight_beta'):
            for value, include in product((0., -1., math.inf, -math.inf, math.nan, None), (True, False)):
                with self.subTest(field=name, value=value, include=include):
                    invalid = SimpleNamespace(**{**vars(cfg), name: value})
                    with self.assertRaisesRegex(ValueError, rf'{name} must be finite and strictly positive'):
                        objective_coefficients(invalid, include_paoi=include)
        for mode in ('', None, 'physcial'):
            cfg.objective_scaling_mode = mode
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, 'Unknown objective scaling mode'):
                objective_coefficients(cfg)


class PhysicalTrajectoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        previous_threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, previous_threads)
        torch.set_num_threads(1)
        cls.cfg = runner.case_config(0.1, 3)
        with patch.object(runner, 'FRAMES', 3):
            cls.canonical, cls.hashes, cls.workloads, cls.tape = runner.prepare_case(cls.cfg, 42, 3)

    def test_native_cpu_lda_run_with_both_optimizers_and_mixed_replay(self):
        for method in (runner.LINEAR, runner.NATIVE):
            cfg = runner.policy_config(runner.case_config(100.0, 3), method)
            cfg.dnn_device = 'cpu'
            set_seed(42, use_cuda=False)
            env = make_env(cfg, 42)
            with self.subTest(method=method), redirect_stdout(StringIO()):
                agent = base.AuditedLDAAgent(cfg)
                self.assertEqual(str(agent.device), 'cpu')
                with patch.object(agent.bs_opt, 'optimize_multi_candidate',
                                  wraps=agent.bs_opt.optimize_multi_candidate) as bs_call, patch.object(
                        agent.leo_opt, 'optimize_multi_candidate',
                        wraps=agent.leo_opt.optimize_multi_candidate) as leo_call:
                    nontrivial = False
                    for frame, (workload, entry) in enumerate(zip(self.workloads, self.tape, strict=True)):
                        rates, inputs = base.prepare_inputs(env, workload, entry)
                        self.assertEqual(base.hash_inputs(inputs), self.hashes[frame])
                        before = tuple(x.copy() for x in (env.Q_bs, env.Q_sat, env.E_BS))
                        action = agent.select_action(env, workload, *rates, t=frame)
                        plan, old_sat = env.prepare_frame(), env.sat_ledger
                        env.step(action, workload)
                        after = (env.Q_bs, env.Q_sat, env.E_BS)
                        physical = base.physical_metrics(cfg, action, plan, old_sat)
                        self.assertEqual(physical['physical_raw_excess'], dict.fromkeys(
                            ('bs_frequency', 'sat_frequency', 'sat_energy'), 0.0))
                        self.assertFalse(any(physical['physical_violations'].values()))
                        scored = base.score_replay(env, before, action)
                        drift = lyapunov_drift_from_states(
                            *before, *after, queue_weight=1.0 / (10 * 12e6 ** 2),
                            energy_weight=1.0 / 180.0 ** 2)
                        penalty = (cfg.K_p / (10 * 5.0)) * (env.history['Cost'][-1] * 30)
                        self.assertEqual(scored['true_dpp_posterior'], drift + penalty)
                        if method == runner.NATIVE:
                            error = sweep.validate_true_dpp_witness(
                                scored, scored['true_dpp_analytic'], drift + penalty, (method, frame),
                                expected_replayed_drift=drift, expected_replayed_penalty=penalty)
                            self.assertEqual(scored['active_score'], scored['true_dpp_analytic'])
                            self.assertLessEqual(error, scored['true_dpp_roundoff_bound'])
                            self.assertLessEqual(error, max(
                                1e-12, 1e-12 * scored['true_dpp_operation_roundoff']['scale']))
                        else:
                            self.assertEqual(scored['active_score'], scored['G1'])
                        nontrivial |= bool(np.any(action['f_bs']) and np.any(action['f_sat'])
                                           and any(np.any(x) for x in after))
                    self.assertTrue(nontrivial, 'expected a genuine mixed BS/LEO allocation and queue state')
                    self.assertGreaterEqual(bs_call.call_count, len(self.workloads))
                    self.assertGreaterEqual(leo_call.call_count, len(self.workloads))

    def test_cpu_policies_replay_same_raw_inputs_and_climb_witness(self):
        other = runner.case_config(10.0, 3)
        with patch.object(runner, 'FRAMES', 3):
            canonical, _, _, _ = runner.prepare_case(other, 42, 3)
        self.assertEqual(canonical, self.canonical)
        for method in (runner.CLIMB, 'MTD', 'COB'):
            cfg = runner.policy_config(self.cfg, method)
            with self.subTest(method=method), redirect_stdout(StringIO()), TemporaryDirectory() as tmp:
                output = Path(tmp).resolve()
                attempt = output / 'attempt'
                (attempt / 'chunks' / runner.case_id(.1, 42)).mkdir(parents=True)
                job = (.1, 42, method)
                reference_sha = checksum(self.hashes)
                receipt = runner.execute_job(output, attempt, 'fixture', job, cfg, self.workloads,
                                             self.tape, reference_sha)
                rows, elapsed = runner.checked_chunk(output, attempt, job, receipt, 'fixture',
                                                    reference_sha)
                self.assertGreater(elapsed, 0)
                with self.assertRaisesRegex(ValueError, 'identity or reference mismatch'):
                    runner.checked_chunk(output, attempt, job, receipt, 'fixture', checksum(canonical[1:]))
                audit = runner.validate_job(job, cfg, rows, self.hashes)
                self.assertEqual(audit['compute_device'], 'cpu')
                self.assertEqual(audit['verified_input_list_sha256'], checksum(self.hashes))
                self.assertEqual(audit['online_updates'], 0)
                self.assertEqual(audit['true_dpp_frames'], 3 if method == runner.CLIMB else 0)
                incorrect = deepcopy(rows)
                incorrect[0]['bs_virtual_queue_j'][0] += 2
                with self.assertRaisesRegex(ValueError, 'committed backlog or energy queue'):
                    runner.validate_job(job, cfg, incorrect, self.hashes)


class RunnerTests(unittest.TestCase):
    def test_exact_matrix_methods_windows_and_paths(self):
        values = (.01, .1, .3, 1., 3., 10., 100.)
        seeds = (42, 123, 456, 789, 1000)
        methods = ('LDA_G1', 'LDA_trueDPP', 'C_trueDPP_b16', 'MTD', 'COB')
        self.assertEqual(runner.jobs('run'), tuple(product(values, seeds, methods)))
        self.assertEqual(runner.jobs('smoke'), tuple(product((.1,), (42,), methods)))
        self.assertEqual((runner.FRAMES, runner.SMOKE_FRAMES, runner.FORMAL_WORKERS), (512, 3, 12))
        self.assertEqual(runner.WINDOWS, {'full512': (0, 512), 'second_half': (256, 512)})
        cfg = runner.case_config(3, 512)
        linear = runner.policy_config(cfg, runner.LINEAR)
        native = runner.policy_config(cfg, runner.NATIVE)
        self.assertEqual(vars(native), {**vars(linear), 'upper_objective_mode': 'true_dpp'})
        self.assertEqual(native.coordinate_proposal_order, 'sequential')
        self.assertTrue(native.online_training_enabled)
        climb = runner.policy_config(cfg, runner.CLIMB)
        self.assertEqual((climb.dnn_device, climb.eval_budget, climb.online_training_enabled),
                         ('cpu', 16, False))
        with TemporaryDirectory() as tmp:
            project = Path(tmp).resolve()
            formal = project / runner.OUTPUT_RELATIVE
            self.assertEqual(runner.stage_output('smoke', project, formal), (project, formal / 'smoke'))
            self.assertEqual(runner.stage_output('run', None, formal), (project, formal))
            with self.assertRaises(ValueError):
                runner.stage_output('run', project, project / 'results' / 'old_archive')
            (project / 'results').symlink_to('/tmp')
            with self.assertRaisesRegex(ValueError, 'symlink'):
                runner.stage_output('smoke', project, formal)

    def fixture(self):
        observations = {}
        for value, seed, method in runner.jobs('run'):
            windows = {}
            index = runner.SEEDS.index(seed)
            for window in runner.WINDOWS:
                is_late = window == 'second_half'
                energy = {0.01: 170.0, 0.1: 180.0, 0.3: 180.0, 1.: 181., 3.: 181.,
                          10.: 180., 100.: 182.}[value] if is_late else 183.
                energy += (index - 2) * 2
                delay = {0.01: 6., 0.1: 2., 0.3: 3., 1.: 1., 3.: 1., 10.: 2., 100.: 0.}[value]
                backlog = 5. if value == .3 else 3.
                jain = .75 if method != 'COB' else None
                if method == runner.LINEAR:
                    delay += (1., 0., -1., 2., -2.)[index]
                    jain = (.5, .75, 1., None, .5)[index]
                windows[window] = {
                    runner.DELAY: delay, runner.BACKLOG: backlog, runner.ENERGY: energy,
                    runner.VIRTUAL: 500., runner.JAIN: jain,
                    'virtual_queue_change_j': float(index - 1), 'virtual_queue_max_final_j': 670.,
                }
            observations[value, seed, method] = windows
        return observations

    def test_paired_statistics_jain_and_ci(self):
        summary, pairs = runner.statistics(self.fixture())
        self.assertEqual((len(summary), len(pairs)), (350, 70))
        index = {(r['window'], r['V'], r['metric']): r for r in pairs}
        delay = index['second_half', .1, runner.DELAY]
        self.assertEqual([delay[f'seed_{seed}'] for seed in runner.SEEDS], [-1, 0, 1, -2, 2])
        self.assertEqual((delay['wins'], delay['ties'], delay['losses'], delay['undefined_pairs']),
                         (2, 1, 2, 0))
        self.assertEqual(delay['mean'], 0.)
        self.assertAlmostEqual(delay['std'], math.sqrt(2.5))
        self.assertAlmostEqual(delay['t_critical'], 2.7764451051977987)
        self.assertAlmostEqual(delay['ci95_high'], delay['t_critical'] * math.sqrt(.5))
        jain = index['full512', .1, runner.JAIN]
        self.assertEqual((jain['n'], jain['wins'], jain['ties'], jain['losses'], jain['undefined_pairs']),
                         (4, 2, 1, 1, 1))
        cob = next(r for r in summary if r['method'] == 'COB' and r['metric'] == runner.JAIN)
        self.assertEqual((cob['n'], cob['mean'], cob['std'], cob['ci95_low']), (0, None, None, None))

    def test_selection_uses_feasible_second_half_frontier_and_ties(self):
        observations = self.fixture()
        summary, _ = runner.statistics(observations)
        options = runner.native_options(summary, observations)
        selected = runner.select_v(options)
        self.assertEqual(selected['V'], .1)
        self.assertEqual(selected['full512'][runner.ENERGY], 183.)
        self.assertEqual(selected['second_half'][runner.ENERGY], 180.)
        self.assertEqual(selected['second_half']['seeds_at_or_below_budget'], 3)
        self.assertEqual(selected['second_half']['seeds_with_positive_queue_change'], 3)
        at_point = {point['V']: point for point in options['second_half']}
        self.assertFalse(at_point[.3]['nondominated_among_feasible'])
        self.assertTrue(at_point[.3]['observed_feasible'])
        self.assertFalse(at_point[100.]['observed_feasible'])
        self.assertTrue(at_point[.01]['nondominated_among_feasible'])
        for point in summary:
            if (point['window'], point['method'], point['metric']) == ('second_half', runner.NATIVE,
                                                                       runner.ENERGY):
                point['mean'] = 181.
        self.assertIsNone(runner.select_v(runner.native_options(summary, observations)))


if __name__ == '__main__':
    unittest.main()
