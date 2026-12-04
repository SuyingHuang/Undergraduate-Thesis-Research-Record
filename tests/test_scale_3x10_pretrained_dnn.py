import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from analysis.run_scale_3x10_pretrained_dnn import read_checkpoint
from analysis.run_scale_3x10_true_dpp import arm_config, checksum, legacy_workloads
from analysis.run_solver_objective_audit import atomic_json
from analysis.scale_3x10_trajectory import hash_inputs
from analysis.scale_3x10_pretrain_teacher import (
    classification_metrics, collect_teacher, validate_labels,
)
from analysis.scale_3x10_pretrained_trajectory import (
    FROZEN_B8, ONLINE_B16, _make_policy_config, dnn_base_diagnostics, timed_optimizers,
)
from config import SystemConfig


class PretrainedDNNTests(unittest.TestCase):
    def setUp(self):
        self.config = arm_config(SystemConfig())
        self.config.channel_backend = 'legacy'

    def test_teacher_rejects_evaluation_arrivals_before_constructing_actor(self):
        evaluation_workloads = legacy_workloads(self.config, 4, 42)
        with self.assertRaisesRegex(ValueError, 'independent seed 7042'):
            collect_teacher(42, self.config, evaluation_workloads, legacy_tape=None)

    def test_supervised_split_rejects_wrong_domain_seed_and_frame_order(self):
        labels = {
            'states': np.zeros((4, 3, 186), dtype=np.float32),
            'best_action_b': np.ones((4, 3, 10), dtype=np.uint8),
            'offload_mask': np.ones((4, 3, 10), dtype=bool),
            'source_frames': np.arange(4),
            'train_seed': np.asarray(7042),
            'eval_seed': np.asarray(42),
            'channel_backend': np.asarray('legacy'),
            'exogenous_hashes': np.asarray([f'{i:064x}' for i in range(4)]),
        }
        states, _, _ = validate_labels(42, self.config, labels, 3)
        self.assertEqual(states.shape, (4, 3, 186))
        for key, value in (
            ('train_seed', np.asarray(42)),
            ('source_frames', np.asarray([0, 2, 1, 3])),
            ('channel_backend', np.asarray('spaceagent')),
        ):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'matched legacy'):
                validate_labels(42, self.config, dict(labels, **{key: value}), 3)

    def test_leo_is_positive_class_and_local_bits_do_not_count(self):
        teacher = [[[0, 1, 0], [1, 0, 1]]]
        pred = [[[0, 0, 1], [1, 1, 0]]]
        offload = [[[True, True, False], [True, True, True]]]
        metrics = classification_metrics(pred, teacher, offload)
        self.assertEqual(metrics['eligible_bits'], 5)
        self.assertEqual(metrics['leo_precision'], 1 / 3)
        self.assertEqual(metrics['leo_recall'], 1 / 2)
        self.assertEqual(metrics['leo_f1'], 2 / 5)
        self.assertEqual(metrics['bit_accuracy'], 2 / 5)
        self.assertEqual(metrics['b_base_mean_leo_by_bs'], [2.0, 1.0])
        self.assertEqual(metrics['teacher_mean_leo_by_bs'], [1.0, 1.0])

    def test_quantization_and_full_vs_eligible_agreement(self):
        probabilities = [[0.5, 0.49, 0.9], [0.49, 0.8, 0.1]]
        selected = [[0, 0, 1], [1, 1, 0]]
        local = [[0, 0, 1], [0, 0, 0]]
        row = dnn_base_diagnostics(probabilities, selected, local)
        self.assertEqual(row['dnn_base_b'], [[1, 0, 0], [0, 1, 0]])
        self.assertEqual(row['dnn_base_leo_users'], 3)
        self.assertEqual(row['dnn_base_leo_by_bs'], [1, 2])
        self.assertEqual(row['dnn_base_bit_agreement'], 4 / 6)
        self.assertEqual(row['dnn_base_eligible_bit_agreement'], 3 / 5)
        self.assertFalse(row['dnn_base_action_selected'])

    def test_rf_disallows_online_and_preserves_frozen_weights_configuration(self):
        self.config.channel_backend = 'spaceagent'
        with tempfile.TemporaryDirectory() as folder:
            checkpoint = Path(folder, 'placeholder.pt')
            checkpoint.touch()
            with self.assertRaisesRegex(ValueError, 'restricted to the legacy'):
                _make_policy_config(self.config, ONLINE_B16, 128, checkpoint, False, None)
            eval_cfg = _make_policy_config(self.config, FROZEN_B8, 128, checkpoint, False, None)
        self.assertEqual(eval_cfg.eval_budget, 8)
        self.assertEqual(eval_cfg.delta_init, 0.5)
        self.assertEqual(eval_cfg.upper_objective_mode, 'true_dpp')
        self.assertEqual(eval_cfg.coordinate_proposal_order, 'interleaved')
        self.assertFalse(eval_cfg.online_training_enabled)
        self.assertTrue(self.config.online_training_enabled)

    def test_timer_restores_optimizer_even_on_exception(self):
        class Optimizer:
            def optimize_multi_candidate(self, value):
                return 2 * value

        agent = SimpleNamespace(bs_opt=Optimizer(), leo_opt=Optimizer())
        with self.assertRaisesRegex(RuntimeError, 'deliberate'):
            with timed_optimizers(agent) as components:
                self.assertEqual(agent.bs_opt.optimize_multi_candidate(3), 6)
                self.assertGreaterEqual(components['bs_opt_ms'], 0)
                self.assertEqual(agent.leo_opt.optimize_multi_candidate(4), 8)
                raise RuntimeError('deliberate')
        self.assertNotIn('optimize_multi_candidate', vars(agent.bs_opt))
        self.assertNotIn('optimize_multi_candidate', vars(agent.leo_opt))
        self.assertEqual(agent.bs_opt.optimize_multi_candidate(3), 6)

    def test_resume_checks_inputs_against_independent_reference(self):
        key = ('legacy', 42, FROZEN_B8)
        data = np.ones((3, 10)).tolist()
        frame = {
            'arm': key[0], 'seed': key[1], 'method': key[2], 'frame': 0,
            'workload_bits': data,
            'channels': {'R_bs_bps': data, 'R_sat_bps': data, 'T_prop_s': data},
            'physical_violations': {'sat_energy': 0, 'sat_frequency': 0, 'bs_frequency': 0},
            'upper_objective_mode': 'true_dpp', 'true_dpp_abs_error': 0, 'compute_device': 'cuda:0',
            'fallback_selected': False, 'fallback_winner': None, 'cost_mean_seconds': 2.0,
            'decision_ms': 100, 'backlog_total_mbit': 0, 'candidate_count': 8,
            'online_updates': 0, 'online_update_frame': False,
            'delta_t_before': 0.5, 'delta_t_after': 0.5,
            'dnn_base_leo_by_bs': [1, 1, 0], 'dnn_base_leo_users': 2,
            'dnn_base_bit_agreement': 0.9, 'dnn_base_action_selected': False,
        }
        original_hash = hash_inputs(frame)
        frame['exogenous_hash'] = original_hash
        chunk = {
            'identity_sha256': 'identity', 'key': list(key), 'checkpoint_sha256': 'weights',
            'profile': False, 'elapsed_seconds': 1.0, 'max_true_dpp_abs_error': 0,
            'records': [frame],
        }
        manifest = {'identity_sha256': 'identity'}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, 'chunk.json')
            atomic_json(path, dict(chunk, checksum=checksum(chunk)))
            self.assertEqual(
                read_checkpoint(path, key, [original_hash], None, manifest, 'weights', False),
                chunk,
            )
            frame['workload_bits'] = np.full((3, 10), 2.0).tolist()
            frame['exogenous_hash'] = hash_inputs(frame)
            atomic_json(path, dict(chunk, checksum=checksum(chunk)))
            with self.assertRaisesRegex(ValueError, 'exogenous hash mismatch'):
                read_checkpoint(path, key, [original_hash], None, manifest, 'weights', False)


if __name__ == '__main__':
    unittest.main()
