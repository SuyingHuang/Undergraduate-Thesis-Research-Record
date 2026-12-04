"""Frozen-input, budget, and measurement contracts for the 3×10 evaluation."""
import copy
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from analysis.run_scale_3x10_true_dpp import (
    SCHEMA, checksum, legacy_workloads, load_chunk, prepare_protocol,
    summarize_window, validate_chunk, window_bounds,
)
from analysis.run_solver_objective_audit import atomic_json
from analysis.scale_3x10_trajectory import (
    _fallback_attribution, execute_trajectory, exogenous_reference, hash_inputs,
    physical_metrics,
)
from config import SystemConfig
from core.agents.lda_agent import LDAAgent
from run_sweeps import platform_workloads


LEGACY = 'legacy'
RF = 'rf'
HEURISTIC = 'C_trueDPP_b16'


class FrozenRFTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.protocol, cls.cfg, cls.bindings, cls.mask = prepare_protocol()
        workloads = platform_workloads(cls.protocol, 42)[:2]
        cls.expected = exogenous_reference(cls.cfg, workloads, 42)
        cls.rows = execute_trajectory(RF, 42, HEURISTIC, cls.cfg, workloads,
                                      cls.mask[:len(workloads)])

    def test_rf_protocol_mask_and_workloads(self):
        self.assertEqual((self.cfg.I, self.cfg.J), (3, 10))
        self.assertEqual((self.cfg.Q_ref, self.cfg.PAoI_ref, self.cfg.E_ref),
                         (753822.7996027403, 14.261291125341119, 70223.63028913195))
        mask = np.asarray(self.mask, dtype=np.uint8)
        self.assertEqual(mask.shape, (4096,))
        self.assertEqual(hashlib.sha256(mask.tobytes()).hexdigest(),
                         self.protocol['pass_window']['mask_sha256_uint8'])
        prefix = mask[:128]
        np.testing.assert_array_equal(np.flatnonzero(prefix), np.arange(34, 108))
        self.assertEqual(hashlib.sha256(prefix.tobytes()).hexdigest(),
                         '447315a9ead56e7817b80dc2b5cc846818aaf643cc447ae6622e586ef3d55e79')
        prefix_hashes = {
            42: '30482bdb8a1cec5365cae837e4610f10f1309062fd1201ff75b42cb9b43dfc98',
            123: 'd6721e916d646a2ae30fca54ef4e6254adf4d30e47cc1b1b447af5e03040628a',
            456: '005538062e7d724ad67cd3142a7be9f74b10914e228a3058f944470dd9b8787e',
        }
        for seed, expected in prefix_hashes.items():
            with self.subTest(seed=seed):
                tape = platform_workloads(self.protocol, seed)
                self.assertEqual(tape.shape, (4096, 3, 10))
                self.assertEqual(hashlib.sha256(tape[:128].tobytes()).hexdigest(),
                                 expected)

    def test_rf_budget_charges_actual_legal_routes_and_hashes(self):
        """Outside the pass, the unavailable LEO route cannot spend the budget."""
        self.assertEqual(len(self.rows), 2)
        for row, reference in zip(self.rows, self.expected, strict=True):
            with self.subTest(frame=row['frame']):
                self.assertEqual(row['exogenous_hash'], reference['exogenous_hash'])
                self.assertEqual(row['exogenous_hash'], hash_inputs(row))
                self.assertEqual(row['candidate_count'], 1)
                self.assertEqual(row['leo_users'], 0)
                self.assertEqual(row['online_updates'], 0)
                self.assertFalse(any(row['physical_violations'].values()))
                self.assertLessEqual(row['true_dpp_abs_error'], 1e-12)

    def test_resume_requires_semantic_match_even_with_recomputed_checksum(self):
        job = RF, 42, HEURISTIC
        identity = 'fixture-identity'
        expected = [row['exogenous_hash'] for row in self.expected]
        prefix_mask = self.mask[:2]
        original = {'schema': SCHEMA, 'identity_sha256': identity,
                    'key': list(job), 'elapsed_seconds': 1.0, 'records': self.rows}
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'chunk.json'
            atomic_json(path, dict(original, checksum=checksum(original)))
            self.assertEqual(load_chunk(path, identity, job, expected, prefix_mask),
                             original)
            invalid = copy.deepcopy(original)
            row = invalid['records'][1]
            row['workload_bits'][0][0] += 1
            row['exogenous_hash'] = hash_inputs(row)
            atomic_json(path, dict(invalid, checksum=checksum(invalid)))
            with self.assertRaisesRegex(ValueError, 'exogenous hash mismatch'):
                load_chunk(path, identity, job, expected, prefix_mask)

        short = dict(original, records=self.rows[:1])
        with self.assertRaisesRegex(ValueError, 'frame count'):
            validate_chunk(short, identity, *job, expected, prefix_mask)
        duplicate = dict(original, records=[self.rows[0]] * 2)
        with self.assertRaisesRegex(ValueError, 'frame key mismatch'):
            validate_chunk(duplicate, identity, *job, expected, prefix_mask)


class ScaleMeasurementTests(unittest.TestCase):
    def test_legacy_arrivals_follow_seed_and_unchanged_formal_load(self):
        cfg = SystemConfig()
        expected = np.maximum(0, 12e6 + np.random.RandomState(42).normal(
            0, 3e6, (512, 3, 10)))
        full = legacy_workloads(cfg, 512, 42)
        np.testing.assert_array_equal(full, expected)
        np.testing.assert_array_equal(legacy_workloads(cfg, 6, 42), full[:6])
        self.assertGreater(np.count_nonzero(full < 5e6), 0)

    def test_formal_windows_are_end_exclusive(self):
        self.assertEqual({k: tuple(v) for k, v in window_bounds(LEGACY, 512).items()}, {
            'full512': (0, 512), 'first_half': (0, 256), 'second_half': (256, 512),
        })
        self.assertEqual({k: tuple(v) for k, v in window_bounds(RF, 128).items()}, {
            'continuous_all': (0, 128), 'pass_window': (34, 108), 'post_pass': (108, 128),
        })

    def test_default_training_gate_observes_256th_experience(self):
        cfg = SystemConfig()
        self.assertEqual((cfg.batch_size, cfg.memory_capacity, cfg.train_interval),
                         (64, 1024, 5))
        # Training exits before any actor/tensor access for these states. A
        # fake sampler marks when the replay gate opens, with no DNN constructed.
        probe = SimpleNamespace(cfg=cfg, batch_size=cfg.batch_size,
                                memory_capacity=cfg.memory_capacity,
                                train_interval=cfg.train_interval)
        for frame in range(128):
            probe.memories = [range(frame + 1)] * cfg.I
            with patch('core.agents.lda_agent.random.sample') as sample:
                LDAAgent.train(probe, frame)
                sample.assert_not_called()

        marker = RuntimeError('replay sampler entered')
        probe.memories = [range(255)] * cfg.I
        with patch('core.agents.lda_agent.random.sample', side_effect=marker) as sample:
            LDAAgent.train(probe, 255)
            sample.assert_not_called()
            probe.memories = [range(256)] * cfg.I
            LDAAgent.train(probe, 254)
            sample.assert_not_called()
            with self.assertRaisesRegex(RuntimeError, 'replay sampler entered'):
                LDAAgent.train(probe, 255)
            sample.assert_called_once_with(range(256), cfg.batch_size)

    def test_unpinned_dnn_run_fails_before_agent_construction(self):
        cfg = SystemConfig()
        cfg.dnn_device = 'cpu'
        with patch('analysis.scale_3x10_trajectory.make_env') as make_env:
            with self.assertRaisesRegex(RuntimeError, 'pinned host GPU gate'):
                execute_trajectory(LEGACY, 42, 'LDA_G1', cfg,
                                   np.full((1, 3, 10), 12e6))
            make_env.assert_not_called()

    def test_fallback_counts_follow_selected_scores_and_ties(self):
        def action(selected, score, cob, mtd):
            return {'G1': score, 'candidate_audit': {
                'baseline_selected': selected, 'COB_G1': cob, 'MTD_G1': mtd,
            }}

        self.assertEqual(_fallback_attribution(action(False, 0.4, 0.5, 0.5)),
                         (False, None, False))
        self.assertEqual(_fallback_attribution(action(True, 0.4, 0.5, 0.4)),
                         (True, 'MTD', False))
        self.assertEqual(_fallback_attribution(action(True, 0.4, 0.4, 0.4)),
                         (True, 'COB', True))

    def test_physical_limits_are_per_node_resource_sums(self):
        cfg = SystemConfig()
        zeros = np.zeros((cfg.I, cfg.J))
        # Each entry is individually below its cap, but the aggregate shared
        # frequencies at the current LEO and first BS both violate theirs.
        action = {'f_sat': zeros.copy(), 'f_bs': zeros.copy(), 'details': {
            'e_sat_new': 80.0, 'e_bs_total': np.array([80., 180., 190.]),
            'l_proc_old_bs': zeros.copy(),
        }}
        action['f_sat'][0, :2] = 1.1e9
        action['f_bs'][0, :2] = 2.1e9
        old = np.full_like(zeros, 1e6)
        resource = physical_metrics(cfg, action, {'energies': [80.1]}, [old])
        self.assertEqual(resource['physical_violations'], {
            'sat_energy': 1, 'sat_frequency': 1, 'bs_frequency': 1,
        })
        self.assertEqual(resource['bs_node_frequency_hz'], [4.2e9, 0.0, 0.0])
        self.assertEqual(resource['sat_node_frequency_hz'][-1], 2.2e9)

    def test_summary_uses_station_frame_threshold_and_requested_leo_bins(self):
        rows = [{
            'backlog_total_mbit': n * 3, 'backlog_per_user_mbit': n * 3 / 30,
            'bs_node_energy_j': [179, 180, 181], 'bs_virtual_queue_j': [n, n + 1, n + 2],
            'decision_ms': ms, 'leo_users': leo, 'candidate_count': 16,
            'cost_mean_seconds': n * 0.5, 'fallback_selected': winner is not None,
            'fallback_winner': winner, 'online_updates': (3 if n == 4 else 0),
            'online_update_frame': n == 4, 'delta_t_before': 0.5,
            'delta_t_after': (0.45 if n == 4 else 0.5),
        } for n, (ms, leo, winner) in enumerate(zip(
            [50, 100, 150, 200, 250], [0, 1, 2, 4, 7],
            [None, 'COB', 'MTD', 'MTD', None], strict=True))]
        stats = summarize_window(rows)
        self.assertEqual(stats['leo_histogram'], {'0': 1, '1': 1, '2': 1, '3..5': 1, '>=6': 1})
        self.assertEqual((stats['fallback_selected'], stats['fallback_cob'],
                          stats['fallback_mtd']), (3, 1, 2))
        self.assertEqual(stats['bs_energy_j_per_bs_frame'], 180)
        self.assertAlmostEqual(stats['bs_over_180_j_rate'], 1 / 3)
        self.assertEqual((stats['mean_backlog_mbit'], stats['final_backlog_mbit']), (6, 12))
        self.assertEqual(stats['backlog_positive_rate'], 0.8)
        self.assertEqual(stats['bs_virtual_final_j'], 5.0)
        self.assertEqual(stats['bs_virtual_max_final_j'], 6.0)
        self.assertEqual(stats['decision_le_150_ms_rate'], 0.6)
        self.assertEqual(stats['decision_p95_ms'], 240)
        self.assertEqual((stats['online_updates'], stats['online_update_frames']), (3, 1))


if __name__ == '__main__':
    unittest.main()
