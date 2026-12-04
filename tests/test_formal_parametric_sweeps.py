"""Protocol, candidate integrity and paired statistics for the formal sweeps."""
from copy import deepcopy
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from analysis import formal_parametric_sweep_report as report
from analysis import run_formal_parametric_sweeps as sweep
from analysis.scale_3x10_topk_decoder import TopKDecoder
from analysis.search_ablation import local_decisions, parameter_summary
from config import SystemConfig
from core.models.equivariant_actor import EquivariantOffloadingActor

EXPECTED = {
    'Exp1_J': (4, 6, 8, 10, 12, 14),
    'Exp2_L': (8e6, 10e6, 12e6, 14e6, 16e6),
    'Exp3_fUE': (1e8, 2e8, 4e8, 6e8, 8e8),
    'Exp4_K': (0.001, 0.01, 0.1, 1, 10, 100),
    'Exp5_UAV': (0, 1),
    'Exp6_Bc': (400e6, 500e6, 600e6, 700e6),
    'Exp7_Bsat': (700e6, 800e6, 900e6, 1000e6),
}


class SweepDesignTests(unittest.TestCase):
    def test_exact_matrix_and_original_order(self):
        expected = tuple((group, value) for group, values in EXPECTED.items() for value in values)
        self.assertEqual(sweep.points(), expected)
        self.assertEqual(sweep.SEEDS, (42, 123, 456, 789, 1000))
        self.assertEqual(sweep.METHODS, (
            'LDA_G1', 'COB', 'MTD', 'Heuristic_satdelay_topk_b8', 'C_trueDPP_b16',
            'A_equiv_pooled_topk_b8', 'A_equiv_pooled_topk_b16'))
        matrix = sweep.jobs()
        self.assertEqual(len(set(matrix)), len(matrix))
        self.assertEqual(len(matrix), 1120)
        self.assertEqual(len(matrix) * sweep.FRAMES, 573440)
        selected = sweep.select_points(['Exp5_UAV'], [('Exp2_L', '8e6'), ('Exp1_J', '4')])
        self.assertEqual(selected, (('Exp1_J', 4), ('Exp2_L', 8e6), ('Exp5_UAV', 0), ('Exp5_UAV', 1)))
        with self.assertRaisesRegex(ValueError, 'has no protocol value'):
            sweep.select_points([], [('Exp1_J', '4.0000000000000001')])

    def test_config_only_changes_the_swept_parameter_and_its_derivatives(self):
        defaults = vars(SystemConfig())
        for exp, value in sweep.points():
            with self.subTest(exp=exp, value=value):
                cfg = sweep.point_config(exp, value)
                parameter, _ = sweep.EXPERIMENTS[exp]
                self.assertEqual(getattr(cfg, parameter), value)
                self.assertEqual((cfg.I, cfg.channel_backend, cfg.L_std), (3, 'legacy', 3e6))
                differing = {name for name, setting in vars(cfg).items() if setting != defaults[name]}
                allowed = {parameter}
                if parameter in {'J', 'B_c', 'B_sat'}:
                    allowed.update(sweep.DERIVED)
                    self.assertEqual(cfg.bw_per_user_bs, cfg.B_c / cfg.J)
                    self.assertEqual(cfg.bw_per_user_sat, cfg.B_sat / (3 * cfg.J))
                self.assertLessEqual(differing, allowed)

    def test_accepted_actor_tensor_shapes_and_parameter_count_across_j(self):
        provenance = sweep.readonly_receipts()
        for seed, receipt in provenance['weights'].items():
            with self.subTest(seed=seed):
                path = sweep.PROJECT / receipt['relative_path']
                state = torch.load(path, map_location='cpu', weights_only=True)
                fingerprints = set()
                for j in EXPECTED['Exp1_J']:
                    actor = EquivariantOffloadingActor(3, j, 64)
                    actor.load_state_dict(state, strict=True)
                    actor.eval().requires_grad_(False)
                    counts = parameter_summary(SimpleNamespace(actors=actor))
                    self.assertEqual(counts['parameter_count'], 36353)
                    self.assertEqual(actor.input_dim, 3 * (6 * j + 2))
                    self.assertFalse(any(p.requires_grad for p in actor.parameters()))
                    fingerprints.add(counts['hash'])
                self.assertEqual(len(fingerprints), 1)

    def test_j4_prefix_deduplication_and_high_ue_local_actions(self):
        cfg = sweep.point_config('Exp1_J', 4)
        workload = np.full((3, 4), 2e6)
        workload[0, :] = 12e6
        workload[1, 0] = 13e6
        local = local_decisions(cfg, workload)
        decoder = TopKDecoder(np.arange(12).reshape(3, 4), local, workload)
        self.assertEqual(len(decoder.ranking), 5)
        first = decoder.first_batch(16)
        second = decoder.second_batch(first, first[3])
        candidates = first + second
        self.assertEqual([decoder.optional_count(candidate) for candidate in first], list(range(6)))
        self.assertEqual(len({candidate.tobytes() for candidate in candidates}), len(candidates))
        self.assertTrue(all(not np.any(candidate[local == 1]) for candidate in candidates))

        fast = sweep.point_config('Exp3_fUE', 8e8)
        workload = np.full((3, fast.J), 16e6)
        local = local_decisions(fast, workload)
        self.assertTrue(np.all(local == 1))
        decoder = TopKDecoder(workload, local, workload)
        first = decoder.first_batch(16)
        self.assertEqual(len(first), 1)
        self.assertEqual(decoder.second_batch(first, first[0]), [])
        from core.agents.heuristic_actions import baseline_actions
        workload[2, 0] = 42e6
        local = local_decisions(fast, workload)
        _, routing = baseline_actions(local, workload, np.ones_like(workload))
        self.assertEqual(int(local.sum()), 29)
        self.assertEqual(np.argwhere((local == 0) & (routing == 0)).tolist(), [[2, 0]])

    def test_no_runner_gpu_fallback(self):
        with TemporaryDirectory() as folder:
            class FailedProbe:
                returncode = 1
                stdout = b'Formal GPU gate: BLOCKED - test failure\n'

            with patch.object(sweep.subprocess, 'run', return_value=FailedProbe()) as probe:
                with self.assertRaisesRegex(RuntimeError, 'host formal_gpu_gate failed'):
                    sweep.launch_gate(Path(folder), 'failure')
                self.assertEqual(probe.call_args.args[0], [sweep.PROJECT / 'scripts/formal_gpu_gate'])
            self.assertIn('BLOCKED', (Path(folder) / 'batches/failure.gate.log').read_text())


class ChunkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.cfg = sweep.point_config('Exp1_J', 4)
        cls.hashes = sweep.reference(cls.cfg, 2, 42)
        cls.cob = ('Exp1_J', 4, 42, 'COB')
        cls.mtd = ('Exp1_J', 4, 42, 'MTD')
        cls.topk = ('Exp1_J', 4, 42, 'Heuristic_satdelay_topk_b8')
        cls.records = {job: sweep.execute_job(job, 2, cls.hashes, None)[0]
                       for job in (cls.cob, cls.mtd, cls.topk)}

    def test_shared_exogenous_hashes_and_mtd_j4(self):
        for job, rows in self.records.items():
            self.assertLessEqual(sweep.validate_frames(job, self.cfg, rows, self.hashes, None), 1e-12)
        self.assertEqual(self.records[self.mtd][0]['leo_users_by_bs'], [2, 2, 2])
        poisoned = deepcopy(self.records[self.mtd])
        poisoned[0]['channels']['R_sat_bps'][0][0] *= 1.01
        with self.assertRaisesRegex(ValueError, 'exogenous mismatch'):
            sweep.validate_frames(self.mtd, self.cfg, poisoned, self.hashes, None)

    def test_atomic_resume_partial_write_and_corruption(self):
        payload = {'schema': sweep.SCHEMA, 'identity_sha256': 'fixture', 'key': list(self.cob),
                   'exogenous_reference_sha256': sweep.checksum(self.hashes), 'elapsed_seconds': 0.12,
                   'batch_id': 'fixture', 'workers_configured': 1, 'records': self.records[self.cob]}
        with TemporaryDirectory() as folder:
            output = Path(folder)
            path = sweep.path_for(output, self.cob)
            path.parent.mkdir(parents=True)
            sweep.unified.write_sealed(path, payload)
            with patch.object(sweep.os, 'replace', side_effect=OSError('before rename')):
                with self.assertRaisesRegex(OSError, 'before rename'):
                    sweep.unified.write_sealed(path, dict(payload, elapsed_seconds=0.13))
            args = self.cob, self.cfg, self.hashes, None
            self.assertEqual(sweep.load_chunk(path, 'fixture', *args), (payload, 0.0))
            manifest = {'identity': {'parameter_sha256_by_seed': {'42': None}},
                        'identity_sha256': 'fixture', 'chunks': {}}
            with patch.object(sweep, 'checked_gate', return_value={'workers': 1}):
                recovered = sweep.read_committed(output, manifest, *args[:3], {})
                self.assertEqual(recovered, payload)
                self.assertEqual(manifest['chunks'][sweep.job_id(self.cob)]['frames'], 2)
                sweep.unified.write_sealed(path, dict(payload, elapsed_seconds=0.13))
                with self.assertRaisesRegex(ValueError, 'committed receipt'):
                    sweep.read_committed(output, manifest, *args[:3], {})
            with self.assertRaisesRegex(ValueError, 'chunk identity'):
                sweep.load_chunk(path, 'different', *args)
            sweep.unified.write_sealed(path, dict(payload, records=payload['records'][:1]))
            with self.assertRaisesRegex(ValueError, 'incomplete trajectory'):
                sweep.load_chunk(path, 'fixture', *args)
            sweep.unified.write_sealed(path, payload)
            path.write_text(path.read_text().replace('"elapsed_seconds": 0.12', '"elapsed_seconds": 0.16'))
            with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                sweep.load_chunk(path, 'fixture', *args)

    def test_no_ulp_overage_or_rounding_correction(self):
        for field, limit in (('bs_node_frequency_hz', 4e9), ('sat_node_frequency_hz', 2e9),
                             ('sat_node_energy_j', 80.0)):
            rows = deepcopy(self.records[self.topk])
            rows[0][field][-1] = math.nextafter(limit, math.inf)
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'without tolerance'):
                sweep.validate_frames(self.topk, self.cfg, rows, self.hashes, None)
        rows = deepcopy(self.records[self.topk])
        rows[0]['solver_rounding_corrections']['sat_energy'] = 1
        with self.assertRaisesRegex(ValueError, 'rounding correction'):
            sweep.validate_frames(self.topk, self.cfg, rows, self.hashes, None)
        with self.assertRaisesRegex(ValueError, 'raw Top-k'):
            sweep.reject_rounding(np.array([math.nextafter(80.0, math.inf)]), 80., 'sat_energy', {}, {})

    def test_score_budget_and_fallback_violations(self):
        for field, value, message in (
            ('true_dpp_abs_error', 1.1e-12, 'posterior does not match'),
            ('true_dpp_posterior', 7.0, 'committed queues'),
            ('candidate_count', 9, 'budget exceeded'),
            ('fallback_selected', True, 'fallback'),
        ):
            with self.subTest(field=field):
                rows = deepcopy(self.records[self.topk])
                rows[0][field] = value
                with self.assertRaisesRegex(ValueError, message):
                    sweep.validate_frames(self.topk, self.cfg, rows, self.hashes, None)
        rows = deepcopy(self.records[self.topk])
        rows[0]['search_record']['ranked_optional_flat_indices'][1] = rows[0]['search_record'][
            'ranked_optional_flat_indices'][0]
        with self.assertRaisesRegex(ValueError, 'incorrect or duplicate'):
            sweep.validate_frames(self.topk, self.cfg, rows, self.hashes, None)


class StatisticsTests(unittest.TestCase):
    def test_paired_t_interval_wins_and_undefined_pairs(self):
        left = dict(zip(sweep.SEEDS, [4, 3, 5, 2, 1]))
        right = dict(zip(sweep.SEEDS, [3, 3, 6, 5, 4]))
        stats = report.paired_interval(left, right, sweep.SEEDS)
        self.assertEqual((stats['wins_over_5'], stats['ties'], stats['losses']), ('3/5', 1, 1))
        self.assertAlmostEqual(stats['mean'], -1.2)
        self.assertAlmostEqual(stats['std'], math.sqrt(3.2))
        half_width = 2.7764451051977987 * math.sqrt(3.2 / 5)
        self.assertAlmostEqual(stats['ci95_low'], -1.2 - half_width)
        self.assertAlmostEqual(stats['ci95_high'], -1.2 + half_width)
        left[42] = None
        stats = report.paired_interval(left, right, sweep.SEEDS, higher_better=True)
        self.assertEqual((stats['n'], stats['wins_over_5'], stats['undefined_pairs']), (4, '0/5', 1))
        self.assertIsNone(stats['seed_42'])

    def test_windows_jain_scale_extremes_and_reversal(self):
        for j in (4, 14):
            base = {'leo_users_by_bs': [2, 1, 0], 'cost_mean_seconds': 3.,
                    'workload_bits': [[1] * j for _ in range(3)], 'backlog_total_mbit': 7.,
                    'bs_node_energy_j': [0., 3., 6.], 'decision_ms': 4., 'frame_elapsed_ms': 10.}
            no_leo = dict(base, leo_users_by_bs=[0, 0, 0], cost_mean_seconds=1.)
            windows = report.seed_metrics([base] * 256 + [no_leo] * 256, 2)
            self.assertAlmostEqual(windows['full512']['leo_jain'], 0.6)
            self.assertIsNone(windows['second_half']['leo_jain'])
            self.assertEqual(windows['full512']['network_delay_penalty_sum_s'], 6 * j)
            self.assertEqual(windows['second_half']['bs_energy_j_per_bs_frame'], 3.)
        rows = [{'param_val': j, 'mean': mean} for j, mean in ((4, -2), (10, 1), (14, -0.5))]
        reversals, losses = report.adjacent_events(rows)
        self.assertEqual(reversals, [(rows[0], rows[1]), (rows[1], rows[2])])
        self.assertEqual(losses, [(rows[0], rows[1])])

    def test_summary_refuses_to_publish_missing_matrix(self):
        design = {'groups': {exp: {'values': list(values)} for exp, values in EXPECTED.items()},
                  'mode': 'formal', 'methods': list(sweep.METHODS), 'seeds': list(sweep.SEEDS),
                  'frames_per_chunk': sweep.FRAMES}
        with TemporaryDirectory() as folder:
            output = Path(folder)
            gpu = {'name': 'NVIDIA GeForce RTX 4090', 'uuid': sweep.GPU_UUID, 'cuda_available': True,
                   'expected_uuid': sweep.GPU_UUID, 'visible_devices': sweep.GPU_UUID}
            identity = {'design': design, 'hardware': gpu}
            manifest = {'identity': identity, 'identity_sha256': sweep.checksum(identity),
                        'chunks': {}, 'status': 'partial'}
            with self.assertRaisesRegex(ValueError, 'complete formal matrix'):
                report.publish(output, {}, manifest)
            self.assertFalse(list(output.iterdir()))
            path = output / 'manifest.json'
            sweep.atomic_json(path, manifest)
            with self.assertRaisesRegex(ValueError, '0/1120'):
                sweep.summarize(output, design, 1)
            self.assertEqual(sweep.read_json(path)['status'], 'partial')
            self.assertFalse((output / 'report.md').exists())


if __name__ == '__main__':
    unittest.main()
