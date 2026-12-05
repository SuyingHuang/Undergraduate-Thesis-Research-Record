"""Protocol, candidate integrity and paired statistics for the formal sweeps."""
from copy import deepcopy
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import torch

from analysis import formal_parametric_sweep_report as report
from analysis import scale_3x10_trajectory as base
from analysis import run_formal_parametric_sweeps as sweep
from analysis.scale_3x10_topk_decoder import TopKDecoder
from analysis.search_ablation import local_decisions, parameter_summary
from config import SystemConfig
from core.models.equivariant_actor import EquivariantOffloadingActor
from utils.lyapunov import lyapunov_drift_from_states
from utils.objective import objective_coefficients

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

    def test_readback_operands_tied_and_injected_1e9_drift_fails(self):
        drifted = deepcopy(self.records[self.topk])
        drifted[0]['true_dpp_analytic'] += 1e-9
        drifted[0]['active_score'] = drifted[0]['true_dpp_analytic']
        drifted[0]['true_dpp_signed_error'] = (
            drifted[0]['true_dpp_analytic'] - drifted[0]['true_dpp_posterior'])
        drifted[0]['true_dpp_abs_error'] = abs(drifted[0]['true_dpp_signed_error'])
        witness = drifted[0]['true_dpp_operation_roundoff']
        witness['absolute_error'] = drifted[0]['true_dpp_abs_error']
        eps = np.finfo(float).eps
        drifted[0]['true_dpp_inherited_roundoff_bound'] = (
            witness['predicted_state_effect']
            + 16 * eps * max(1.0, abs(drifted[0]['true_dpp_analytic']),
                             abs(drifted[0]['true_dpp_posterior'])))
        drifted[0]['true_dpp_within_roundoff'] = False
        drifted[0]['true_dpp_mixed_tolerance_met'] = (
            drifted[0]['true_dpp_abs_error'] <= drifted[0]['true_dpp_mixed_tolerance'])
        drifted[0]['true_dpp_absolute_tolerance_met'] = False
        drifted[0]['true_dpp_accepted'] = False
        with self.assertRaisesRegex(ValueError, 'exceeds operation envelope'):
            sweep.validate_frames(self.topk, self.cfg, drifted, self.hashes, None)

        forged = deepcopy(self.records[self.topk])
        witness = forged[0]['true_dpp_operation_roundoff']
        witness['replayed_drift'] += 1e9
        witness['replayed_penalty'] -= 1e9
        envelope, magnitudes = base.roundoff_envelope(
            witness['predicted_state_effect'],
            witness['analytic_drift'], witness['analytic_penalty'],
            witness['replayed_drift'], witness['replayed_penalty'])
        scale, mixed_tol = base.mixed_tolerance_bounds(
            witness['analytic_drift'], witness['analytic_penalty'],
            witness['replayed_drift'], witness['replayed_penalty'])
        witness['magnitudes'] = magnitudes
        witness['bound'] = envelope
        witness['scale'] = scale
        witness['mixed_tolerance'] = mixed_tol
        forged[0]['true_dpp_roundoff_bound'] = envelope
        forged[0]['true_dpp_mixed_tolerance'] = mixed_tol
        with self.assertRaisesRegex(ValueError, 'replayed drift does not match committed queues'):
            sweep.validate_frames(self.topk, self.cfg, forged, self.hashes, None)


class ScoreReplayAuditTests(unittest.TestCase):
    @staticmethod
    def fixture(error=0.0, *, kp=10.0, cost=5.0, energy_delta=0.0,
                state_mismatch=0.0, energy_mismatch=0.0, mixed=True):
        cfg = SimpleNamespace(I=1, J=1, E_max_BS=80.0, K_p=kp, Q_ref=1e-9,
                              PAoI_ref=1.0, E_ref=1.0)
        if mixed:
            setattr(cfg, base.TRAJECTORY_AUDIT_FIELD, base.TRAJECTORY_AUDIT_MIXED)
        before = (np.array([[10.0]]), np.zeros((1, 1)), np.array([0.0]))
        deltas = (np.array([[-9.9]]), np.zeros((1, 1)), np.array([energy_delta]))
        predicted = tuple(np.maximum(0, queue + delta)
                          for queue, delta in zip(before, deltas))
        actual = (predicted[0] + np.array([[state_mismatch]]),
                  predicted[1].copy(),
                  predicted[2] + np.array([energy_mismatch]))
        env = SimpleNamespace(cfg=cfg, Q_bs=actual[0].copy(), Q_sat=actual[1].copy(),
                              E_BS=actual[2].copy(), sat_ledger=[],
                              history={'Cost': [cost]})
        weights = objective_coefficients(cfg)
        predicted_drift = lyapunov_drift_from_states(
            *before, *predicted, queue_weight=weights['queue'],
            energy_weight=weights['energy'])
        analytic_penalty = weights['paoi'] * cost
        state_effect = abs(lyapunov_drift_from_states(
            *predicted, *actual, queue_weight=weights['queue'],
            energy_weight=weights['energy']))
        analytic = predicted_drift + analytic_penalty + state_effect + error
        details = {
            'queue_delta_bs': deltas[0], 'queue_delta_sat': deltas[1],
            'energy_delta_bs': deltas[2], 'l_proc_bs': np.array([[9.9]]),
            'l_proc_sat': np.zeros((1, 1)), 'paoi': np.array([[cost]]),
            'upper_paoi_enabled': True,
            'objective_terms': {'paoi_weighted': analytic_penalty},
            'true_dpp': analytic, 'G1_linear': analytic - 1.0,
            'upper_objective_mode': 'true_dpp',
        }
        action = {'G1': analytic, 'details': details}
        return env, before, action

    def test_kp10_cancellation_witness_passes_only_the_revised_gate(self):
        env, before, action = self.fixture(1.4210854715202004e-14)
        result = base.score_replay(env, before, action)
        self.assertLess(result['true_dpp_inherited_roundoff_bound'],
                        result['true_dpp_abs_error'])
        self.assertGreaterEqual(result['true_dpp_roundoff_bound'],
                                result['true_dpp_abs_error'])
        self.assertTrue(result['true_dpp_state_consistent'])
        self.assertTrue(result['true_dpp_within_roundoff'])
        self.assertTrue(result['true_dpp_mixed_tolerance_met'])
        self.assertTrue(result['true_dpp_accepted'])
        self.assertTrue(result['true_dpp_absolute_tolerance_met'])
        witness = result['true_dpp_operation_roundoff']
        self.assertEqual(witness['units'], 8)
        self.assertEqual(witness['epsilon'], np.finfo(float).eps)
        self.assertAlmostEqual(witness['analytic_drift'], -49.995)
        self.assertAlmostEqual(witness['replayed_drift'], -49.995)
        self.assertAlmostEqual(witness['magnitudes'], 199.99)
        self.assertEqual(witness['bound'], result['true_dpp_roundoff_bound'])
        self.assertEqual(result['true_dpp_accepted'],
                         base.score_replay_accepted(result))

    def test_kp100_one_ulp_passes_mixed_without_fixed_absolute_gate(self):
        error = 2.3874235921539366e-12
        env, before, action = self.fixture(
            error, kp=100.0, cost=6.350160919193304, energy_delta=11.026,
            energy_mismatch=2.2187e-13)
        result = base.score_replay(env, before, action)
        self.assertFalse(result['true_dpp_absolute_tolerance_met'])
        self.assertTrue(result['true_dpp_within_roundoff'])
        self.assertTrue(result['true_dpp_mixed_tolerance_met'])
        self.assertTrue(result['true_dpp_accepted'])
        self.assertGreaterEqual(result['true_dpp_roundoff_bound'], error)
        self.assertGreaterEqual(result['true_dpp_mixed_tolerance'], 1e-12)
        self.assertEqual(result['true_dpp_operation_roundoff']['scale'],
                         result['true_dpp_mixed_tolerance'] / 1e-12)

    def test_negative_one_nanosecond_true_error_and_state_mismatch_fail(self):
        env, before, action = self.fixture(
            1e-9, kp=100.0, cost=6.350160919193304, energy_delta=11.026,
            energy_mismatch=2.2187e-13)
        result = base.score_replay(env, before, action)
        self.assertFalse(result['true_dpp_within_roundoff'])
        self.assertFalse(result['true_dpp_accepted'])
        with self.assertRaisesRegex(ValueError, 'exceeds'):
            sweep.validate_true_dpp_witness(
                dict(result, true_dpp_signed_error=-result['true_dpp_abs_error']),
                result['true_dpp_analytic'], result['true_dpp_posterior'], 'fixture')

        env, before, action = self.fixture(state_mismatch=1.0)
        result = base.score_replay(env, before, action)
        self.assertFalse(result['true_dpp_state_consistent'])
        self.assertFalse(result['true_dpp_accepted'])
        with self.assertRaisesRegex(ValueError, 'state'):
            sweep.validate_true_dpp_witness(
                dict(result, true_dpp_signed_error=result['true_dpp_signed_error']),
                result['true_dpp_analytic'], result['true_dpp_posterior'], 'fixture')

    def test_historical_default_acceptance_is_unchanged(self):
        env, before, action = self.fixture(0.0, mixed=False)
        result = base.score_replay(env, before, action)
        self.assertNotIn('true_dpp_operation_roundoff', result)
        self.assertTrue(result['true_dpp_accepted'])
        env, before, action = self.fixture(1.4210854715202004e-14, mixed=False)
        result = base.score_replay(env, before, action)
        self.assertFalse(result['true_dpp_within_roundoff'])
        self.assertFalse(result['true_dpp_accepted'])

    def test_witness_omission_and_inconsistency_are_rejected(self):
        error = 2.3874235921539366e-12
        env, before, action = self.fixture(
            error, kp=100.0, cost=6.350160919193304, energy_delta=11.026,
            energy_mismatch=2.2187e-13)
        result = base.score_replay(env, before, action)
        row = dict(result, true_dpp_signed_error=-error)
        sweep.validate_true_dpp_witness(
            row, result['true_dpp_analytic'], result['true_dpp_posterior'], 'fixture')
        for field in ('units', 'epsilon', 'bound', 'magnitudes', 'state_consistent'):
            broken = deepcopy(row)
            if field == 'units':
                broken['true_dpp_operation_roundoff']['units'] = 16
            elif field == 'epsilon':
                broken['true_dpp_operation_roundoff']['epsilon'] *= 2
            elif field == 'bound':
                broken['true_dpp_operation_roundoff']['bound'] *= 1.01
            elif field == 'magnitudes':
                broken['true_dpp_operation_roundoff']['magnitudes'] *= 1.01
            else:
                broken['true_dpp_operation_roundoff']['state_consistent'] = False
            with self.subTest(field=field), self.assertRaises(ValueError):
                sweep.validate_true_dpp_witness(
                    broken, result['true_dpp_analytic'], result['true_dpp_posterior'], 'fixture')
        missing = deepcopy(row)
        missing.pop('true_dpp_operation_roundoff')
        with self.assertRaisesRegex(ValueError, 'missing true_dpp operation witness'):
            sweep.validate_true_dpp_witness(
                missing, result['true_dpp_analytic'], result['true_dpp_posterior'], 'fixture')
        broken = deepcopy(row)
        broken['true_dpp_operation_roundoff']['state_drift'][0] = 1e9
        with self.assertRaises(ValueError):
            sweep.validate_true_dpp_witness(
                broken, result['true_dpp_analytic'], result['true_dpp_posterior'], 'fixture')
        broken = deepcopy(row)
        broken['true_dpp_accepted'] = False
        with self.assertRaisesRegex(ValueError, 'aggregate flag'):
            sweep.validate_true_dpp_witness(
                broken, result['true_dpp_analytic'], result['true_dpp_posterior'], 'fixture')
        broken = deepcopy(row)
        broken['true_dpp_operation_roundoff']['replayed_drift'] += 1.0
        with self.assertRaisesRegex(ValueError, 'replayed operands do not match posterior'):
            sweep.validate_true_dpp_witness(
                broken, result['true_dpp_analytic'], result['true_dpp_posterior'], 'fixture')


class RuntimeIdentityTests(unittest.TestCase):
    @staticmethod
    def build(version, *, design=None, hardware=None):
        software = {'torch': version, 'python': '3.11.9', 'numpy': '1.26.4',
                    'platform': 'Linux', 'protocol': 'legacy-v1'}
        if design is None:
            design = {'mode': 'formal', 'seeds': [42], 'frames_per_chunk': 512}
        if hardware is None:
            hardware = {'name': 'NVIDIA GeForce RTX 4090'}
        with patch.object(sweep, 'software_identity', return_value=dict(software)), \
                patch.object(sweep, 'parameter_hashes', return_value={'42': 'a' * 64}):
            return sweep.runtime_identity(design, hardware)

    def test_live_builder_normalizes_real_torchversion_without_changing_identity(self):
        measured = torch.torch_version.TorchVersion('2.5.1+cu121')
        identity = self.build(measured)
        self.assertIs(type(identity['software']['torch']), str)
        self.assertEqual(identity['software']['torch'], str(measured))
        raw = deepcopy(identity)
        raw['software']['torch'] = measured
        self.assertIs(type(raw['software']['torch']), torch.torch_version.TorchVersion)
        # Normalization changes only the Python concrete type, not canonical JSON
        # or the hashed identity.
        self.assertEqual(json.dumps(raw, sort_keys=True), json.dumps(identity, sort_keys=True))
        self.assertEqual(sweep.checksum(raw), sweep.checksum(identity))
        # _diff_paths remains deliberately type-strict.
        self.assertEqual(list(sweep._diff_paths(deepcopy(identity), identity)), [])
        self.assertEqual(list(sweep._diff_paths(deepcopy(identity), raw)),
                         [('software', 'torch')])

    def test_live_builder_normalizes_the_actual_torch_version(self):
        version = torch.__version__
        if not isinstance(version, torch.torch_version.TorchVersion):
            self.skipTest('this torch build does not expose TorchVersion')
        identity = self.build(version)
        self.assertIs(type(identity['software']['torch']), str)
        self.assertEqual(identity['software']['torch'], str(torch.__version__))

    def test_changed_torch_version_still_fails_the_strict_identity_path(self):
        current = self.build(torch.torch_version.TorchVersion('2.5.1+cu121'))
        changed = self.build(torch.torch_version.TorchVersion('2.5.1+cu122'))
        self.assertEqual(list(sweep._diff_paths(current, changed)),
                         [('software', 'torch')])
        with self.assertRaisesRegex(
                ValueError, r"unexpected identity paths.*software.*torch"):
            sweep._audit_identity_diff(current, changed)


class AuditMigrationTests(unittest.TestCase):
    def tree(self, root):
        runner_sha = sweep.digest(sweep.PROJECT / 'analysis/run_formal_parametric_sweeps.py')
        old_design = {
            'mode': 'formal', 'groups': {}, 'seeds': list(sweep.SEEDS),
            'frames_per_chunk': sweep.FRAMES,
            'source_sha256': {'analysis/run_formal_parametric_sweeps.py': '0' * 64,
                              'config.py': 'a' * 64},
            'policy': {'true_dpp_atol': 1e-12},
        }
        hardware = {
            'name': 'NVIDIA GeForce RTX 4090', 'cuda_available': True,
            'visible_devices': sweep.GPU_UUID, 'expected_uuid': sweep.GPU_UUID,
            'uuid': sweep.GPU_UUID.removeprefix('GPU-'),
        }
        old_identity = {
            'design': old_design, 'hardware': hardware, 'software': {'torch': 'test'},
            'parameter_sha256_by_seed': {
                '42': 'b' * 64, '123': '1' * 64, '456': '2' * 64,
                '789': '3' * 64, '1000': '4' * 64,
            },
            'cpu_math_threads': {},
        }
        old_sha = sweep.checksum(old_identity)
        new_design = deepcopy(old_design)
        new_design['source_sha256']['analysis/run_formal_parametric_sweeps.py'] = runner_sha
        for field in sweep.AUDIT_POLICY_FIELDS:
            new_design['policy'][field] = 'fixture'
        new_identity = deepcopy(old_identity)
        new_identity['design'] = new_design
        batch = uuid4().hex
        gate_log = root / 'batches' / f'{batch}.gate.log'
        gate_log.parent.mkdir(parents=True, exist_ok=True)
        gate_log.write_text(
            f'Formal GPU gate: PASS - {sweep.GPU_UUID} is healthy and mapped exclusively as cuda:0\n'
        )
        batch_entry = {
            'workers': 1,
            'gate': {
                'status': 'PASS',
                'path': str(gate_log.relative_to(root)),
                'sha256': sweep.digest(gate_log),
            },
        }
        receipts = {}
        for job in sweep.preserved_jobs():
            path = sweep.path_for(root, job)
            path.parent.mkdir(parents=True, exist_ok=True)
            chunk = {
                'schema': sweep.SCHEMA, 'identity_sha256': old_sha, 'key': list(job),
                'exogenous_reference_sha256': 'c' * 64, 'batch_id': batch,
                'workers_configured': 1, 'records': [{} for _ in range(sweep.FRAMES)],
                'elapsed_seconds': 0.0,
            }
            sweep.unified.write_sealed(path, chunk)
            receipts[sweep.job_id(job)] = {
                'sha256': sweep.digest(path), 'frames': len(chunk['records']),
                'batch_id': batch, 'elapsed_seconds': 0.0,
                'max_true_dpp_abs_error': 0.0,
            }
        manifest = {
            'identity': old_identity, 'identity_sha256': old_sha, 'status': 'partial',
            'git': {'head': None, 'dirty': True}, 'batches': {batch: batch_entry},
            'chunks': receipts,
        }
        sweep.atomic_json(root / 'manifest.json', manifest)
        prior_manifest_sha = sweep.digest(root / 'manifest.json')
        old_bytes = (root / 'manifest.json').read_bytes()
        reviewed = {'analysis/run_formal_parametric_sweeps.py': runner_sha}
        revalidation = {
            'cases': len(sweep.preserved_cases()), 'chunks': 700,
            'frames': 700 * sweep.FRAMES,
            'sha256_mismatches': 0, 'cross_method_input_mismatches': 0,
            'keys_sha256': sweep.checksum(
                [sweep.job_id(job) for job in sweep.preserved_jobs()]),
        }
        return SimpleNamespace(
            root=root, runner_sha=runner_sha, old_design=old_design, new_design=new_design,
            old_identity=old_identity, new_identity=new_identity, old_sha=old_sha,
            prior_manifest_sha=prior_manifest_sha, old_bytes=old_bytes, receipts=receipts,
            batch=batch, gate_log=gate_log, reviewed=reviewed, revalidation=revalidation,
            job_by_key={sweep.job_id(job): job for job in sweep.preserved_jobs()})

    def adopt(self, fixture, *, revalidate=None, **overrides):
        values = {
            'prior_identity_sha256': fixture.old_sha,
            'prior_manifest_sha256': fixture.prior_manifest_sha,
            'reviewed_sources': fixture.reviewed,
            'activation': {'stage': 'evaluate',
                           'argv': ['runner', '--adopt-audit-revision'],
                           'cwd': str(fixture.root)},
        }
        values.update(overrides)
        result = fixture.revalidation if revalidate is None else revalidate
        with patch.object(sweep, 'AUTHORIZED_PRIOR_IDENTITY_SHA256', fixture.old_sha), \
                patch.object(sweep, 'AUTHORIZED_PRIOR_MANIFEST_SHA256',
                             fixture.prior_manifest_sha), \
                patch.object(sweep, 'revalidate_preserved', return_value=result):
            return sweep.adopt_audit_revision(
                fixture.root, fixture.new_design, fixture.new_identity, **values)

    def patched(self, fixture):
        return (patch.object(sweep, 'AUTHORIZED_PRIOR_IDENTITY_SHA256', fixture.old_sha),
                patch.object(sweep, 'AUTHORIZED_PRIOR_MANIFEST_SHA256',
                             fixture.prior_manifest_sha))

    def test_workspace_manifest_is_the_exact_authorized_prior(self):
        self.assertEqual(sweep.AUTHORIZED_PRIOR_IDENTITY_SHA256,
                         'c11641ac49ee9a084853ee844a8fc2e2c4510582d92b2d433074e9a8886ebea7')
        self.assertEqual(sweep.AUTHORIZED_PRIOR_MANIFEST_SHA256,
                         'd88a618847f6463c2d89335b57c5b80e170e84410f76aa852c2b3c7337f9a9e5')
        self.assertEqual((sweep.EXPECTED_MATRIX_CHUNKS, sweep.EXPECTED_PRESERVED_CHUNKS,
                          sweep.EXPECTED_PRESERVED_FRAMES, sweep.EXPECTED_CURRENT_CHUNKS),
                         (1120, 700, 358400, 420))
        preserved = sweep.preserved_jobs()
        current = [job for job in sweep.jobs() if job not in set(preserved)]
        self.assertEqual((len(preserved), len(current), len(sweep.preserved_cases())),
                         (700, 420, 100))
        self.assertTrue(all(
            job[0] in sweep.BATCH3_GROUPS
            or (job[0] == 'Exp4_K' and job[1] in sweep.REMAINING_EXP4_VALUES)
            for job in current
        ))
        with TemporaryDirectory() as folder:
            fixture = self.tree(Path(folder))
            manifest = sweep.read_json(fixture.root / 'manifest.json')
            self.assertEqual(manifest['identity_sha256'], fixture.old_sha)
            self.assertEqual(sweep.checksum(manifest['identity']), fixture.old_sha)
            self.assertEqual(sweep.digest(fixture.root / 'manifest.json'),
                             fixture.prior_manifest_sha)
            inventory = sweep.preserved_inventory(manifest['chunks'])
            self.assertEqual((inventory['chunks'], inventory['frames']), (700, 358400))
            adopted = self.adopt(fixture)
            backup = fixture.root / adopted['audit_transition']['backup']['path']
            self.assertEqual(sweep.digest(backup), fixture.prior_manifest_sha)
            self.assertNotEqual(sweep.digest(fixture.root / 'manifest.json'),
                                fixture.prior_manifest_sha)

    def test_adoption_binds_old_new_and_exact_preserved_inventory(self):
        with TemporaryDirectory() as folder:
            fixture = self.tree(Path(folder))
            adopted = self.adopt(fixture)
            transition = adopted['audit_transition']
            self.assertEqual(transition['schema'], sweep.AUDIT_TRANSITION_SCHEMA)
            self.assertEqual(transition['prior_identity'], fixture.old_identity)
            self.assertEqual(transition['prior_identity_sha256'], fixture.old_sha)
            self.assertEqual(transition['prior_chunk_receipts'], fixture.receipts)
            self.assertEqual(transition['preserved_inventory']['chunks'], 700)
            self.assertEqual(transition['preserved_inventory']['frames'], 358400)
            self.assertEqual(transition['revalidation'], fixture.revalidation)
            self.assertEqual(transition['reviewed_source_sha256'], fixture.reviewed)
            self.assertEqual(transition['preflight']['preserved_chunks'], 700)
            self.assertEqual(transition['preflight']['preserved_frames'], 358400)
            self.assertEqual(transition['preflight']['current_chunks'], 420)
            self.assertEqual(transition['preflight']['revalidated_chunks'], 700)
            self.assertEqual(transition['preflight']['backup_sha256'],
                             fixture.prior_manifest_sha)
            self.assertEqual(adopted['identity'], fixture.new_identity)
            self.assertEqual(adopted['identity_sha256'], sweep.checksum(fixture.new_identity))
            backup = fixture.root / transition['backup']['path']
            self.assertEqual(backup.read_bytes(), fixture.old_bytes)
            self.assertEqual(sweep.digest(backup), fixture.prior_manifest_sha)
            for key in list(fixture.receipts)[:3]:
                path = sweep.path_for(fixture.root, fixture.job_by_key[key])
                self.assertEqual(sweep.digest(path), fixture.receipts[key]['sha256'])
            first, second = self.patched(fixture)
            with first, second:
                self.assertIs(sweep.validate_transition(
                    adopted, fixture.new_design, fixture.root), transition)
                checked = sweep.checked_manifest(fixture.root, fixture.new_design)
            self.assertEqual(checked['identity_sha256'], adopted['identity_sha256'])
            self.assertEqual(sweep.chunk_identity(
                fixture.job_by_key[next(iter(fixture.receipts))],
                adopted['identity_sha256'], transition)[0], fixture.old_sha)
            new_job = ('Exp4_K', 10, 42, 'COB')
            self.assertEqual(sweep.chunk_identity(
                new_job, adopted['identity_sha256'], transition),
                (adopted['identity_sha256'], None))

    def test_adoption_is_idempotent_and_survives_backup_first_crash(self):
        with TemporaryDirectory() as folder:
            fixture = self.tree(Path(folder))
            first = self.adopt(fixture)
            with patch.object(sweep, 'revalidate_preserved') as resumed:
                second = self.adopt(fixture)
                resumed.assert_not_called()
            self.assertEqual(first['identity_sha256'], second['identity_sha256'])
            self.assertEqual(first['audit_transition'], second['audit_transition'])
        with TemporaryDirectory() as folder:
            fixture = self.tree(Path(folder))
            with patch.object(sweep, 'atomic_json', side_effect=OSError('before replace')):
                with self.assertRaisesRegex(OSError, 'before replace'):
                    self.adopt(fixture)
            self.assertEqual((fixture.root / 'manifest.json').read_bytes(), fixture.old_bytes)
            self.assertTrue(sweep.audit_backup_path(
                fixture.root, fixture.prior_manifest_sha).is_file())
            recovered = self.adopt(fixture)
            self.assertIn('audit_transition', recovered)

    def test_adoption_rejects_unreviewed_identity_deltas_before_writing(self):
        cases = ('source', 'config', 'weight', 'gpu', 'software', 'exogenous',
                 'prior_manifest', 'prior_identity', 'reviewed_source')
        for case in cases:
            with self.subTest(case=case), TemporaryDirectory() as folder:
                fixture = self.tree(Path(folder))
                candidate = deepcopy(fixture.new_identity)
                if case == 'source':
                    candidate['design']['source_sha256']['core/model.py'] = 'd' * 64
                elif case == 'config':
                    candidate['design']['configurations'] = {'changed': True}
                elif case == 'weight':
                    candidate['parameter_sha256_by_seed']['42'] = 'd' * 64
                elif case == 'gpu':
                    candidate['hardware']['uuid'] = '0' * 32
                elif case == 'software':
                    candidate['software']['torch'] = str(
                        torch.torch_version.TorchVersion('2.5.1+cu122'))
                elif case == 'exogenous':
                    candidate['design']['provenance'] = {'changed': True}
                overrides = {}
                if case == 'prior_manifest':
                    overrides['prior_manifest_sha256'] = 'f' * 64
                elif case == 'prior_identity':
                    overrides['prior_identity_sha256'] = 'f' * 64
                elif case == 'reviewed_source':
                    overrides['reviewed_sources'] = {
                        'analysis/run_formal_parametric_sweeps.py': 'e' * 64}
                with patch.object(sweep, 'AUTHORIZED_PRIOR_IDENTITY_SHA256', fixture.old_sha), \
                        patch.object(sweep, 'AUTHORIZED_PRIOR_MANIFEST_SHA256',
                                     fixture.prior_manifest_sha), \
                        patch.object(sweep, 'revalidate_preserved',
                                     return_value=fixture.revalidation):
                    if case in ('source', 'config', 'weight', 'gpu', 'software', 'exogenous'):
                        design = (candidate['design'] if case in
                                  ('source', 'config', 'exogenous') else fixture.new_design)
                        with self.assertRaisesRegex(ValueError, 'unexpected identity paths'):
                            sweep.adopt_audit_revision(
                                fixture.root, design, candidate,
                                prior_identity_sha256=fixture.old_sha,
                                prior_manifest_sha256=fixture.prior_manifest_sha,
                                reviewed_sources=fixture.reviewed)
                    else:
                        with self.assertRaises(ValueError):
                            sweep.adopt_audit_revision(
                                fixture.root, fixture.new_design, fixture.new_identity,
                                prior_identity_sha256=overrides.get(
                                    'prior_identity_sha256', fixture.old_sha),
                                prior_manifest_sha256=overrides.get(
                                    'prior_manifest_sha256', fixture.prior_manifest_sha),
                                reviewed_sources=overrides.get(
                                    'reviewed_sources', fixture.reviewed))
                self.assertEqual((fixture.root / 'manifest.json').read_bytes(),
                                 fixture.old_bytes)
                self.assertFalse(sweep.audit_backup_path(
                    fixture.root, fixture.prior_manifest_sha).exists())

    def test_transition_validation_rejects_backup_receipt_and_identity_tamper(self):
        with TemporaryDirectory() as folder:
            fixture = self.tree(Path(folder))
            first, second = self.patched(fixture)
            with first, second:
                adopted = self.adopt(fixture)
                key = next(iter(fixture.receipts))
                tampered = deepcopy(adopted)
                tampered['chunks'][key]['sha256'] = '0' * 64
                with self.assertRaisesRegex(ValueError, 'preserved chunk receipt changed'):
                    sweep.validate_transition(tampered, fixture.new_design, fixture.root)
                tampered = deepcopy(adopted)
                tampered['identity']['software']['torch'] = 'changed'
                identity_sha = sweep.checksum(tampered['identity'])
                tampered['identity_sha256'] = identity_sha
                tampered['audit_transition']['new_identity_sha256'] = identity_sha
                with self.assertRaisesRegex(ValueError, 'unexpected identity paths'):
                    sweep.validate_transition(tampered, fixture.new_design, fixture.root)
                tampered = deepcopy(adopted)
                tampered['audit_transition']['prior_chunk_receipts'][key]['sha256'] = '1' * 64
                tampered['chunks'][key]['sha256'] = '1' * 64
                with self.assertRaisesRegex(ValueError, 'immutable audit backup does not bind'):
                    sweep.validate_transition(tampered, fixture.new_design, fixture.root)
                tampered = deepcopy(adopted)
                tampered['batches'][fixture.batch]['workers'] = 2
                with self.assertRaisesRegex(ValueError, 'prior host batch evidence changed'):
                    sweep.validate_transition(tampered, fixture.new_design, fixture.root)
                tampered = deepcopy(adopted)
                tampered['audit_transition']['backup']['path'] = 'provenance/other.json'
                with self.assertRaisesRegex(ValueError, 'preflight|backup path'):
                    sweep.validate_transition(tampered, fixture.new_design, fixture.root)
                backup = fixture.root / adopted['audit_transition']['backup']['path']
                backup.chmod(0o644)
                backup.write_bytes(b'not the immutable backup')
                with self.assertRaisesRegex(ValueError, 'backup content'):
                    sweep.validate_transition(adopted, fixture.new_design, fixture.root)

    def test_preserved_revalidation_checks_seals_and_cross_method_inputs(self):
        with TemporaryDirectory() as folder:
            fixture = self.tree(Path(folder))
            case = ('Exp1_J', 4, 42)
            hashes = ['h'] * sweep.FRAMES
            expected_actor_hash = fixture.old_identity['parameter_sha256_by_seed']['42']
            base_records = [{'workload_bits': [[1]], 'channels': {}, 'exogenous_hash': 'h'}
                            for _ in range(sweep.FRAMES)]
            old_sha = fixture.old_sha
            second_batch = uuid4().hex
            second_gate_log = fixture.root / 'batches' / f'{second_batch}.gate.log'
            second_gate_log.write_text(
                f'Formal GPU gate: PASS - {sweep.GPU_UUID} is healthy and mapped exclusively as cuda:0\n'
            )
            manifest = sweep.read_json(fixture.root / 'manifest.json')
            manifest['batches'][second_batch] = {
                'workers': 1,
                'gate': {
                    'status': 'PASS',
                    'path': str(second_gate_log.relative_to(fixture.root)),
                    'sha256': sweep.digest(second_gate_log),
                },
            }

            def write_synthetic(job, *, actor_hash=expected_actor_hash, batch_id=fixture.batch,
                                workers=1, elapsed=0.0, records=None, update_receipt=True):
                chunk_records = deepcopy(base_records if records is None else records)
                if job[3] in sweep.FROZEN and actor_hash is not None:
                    chunk_records[0]['initial_parameter_sha256'] = actor_hash
                    chunk_records[-1]['final_parameter_sha256'] = actor_hash
                path = sweep.path_for(fixture.root, job)
                chunk = {
                    'schema': sweep.SCHEMA, 'identity_sha256': old_sha, 'key': list(job),
                    'exogenous_reference_sha256': sweep.checksum(hashes),
                    'batch_id': batch_id, 'workers_configured': workers,
                    'records': chunk_records, 'elapsed_seconds': elapsed,
                }
                sweep.unified.write_sealed(path, chunk)
                if update_receipt:
                    manifest['chunks'][sweep.job_id(job)] = {
                        'sha256': sweep.digest(path),
                        'frames': len(chunk_records),
                        'batch_id': batch_id,
                        'elapsed_seconds': elapsed,
                        'max_true_dpp_abs_error': 0.0,
                    }

            case_jobs = [job for job in sweep.preserved_jobs() if job[:3] == case]
            for index, job in enumerate(case_jobs):
                write_synthetic(job, batch_id=second_batch if index == 0 else fixture.batch)

            seen = []

            def strict_actor_spy(job, cfg, rows, chunk_hashes, parameter_hash, *, audit='mixed'):
                seen.append((job, parameter_hash, audit))
                if job[3] in sweep.FROZEN:
                    initial = rows[0].get('initial_parameter_sha256')
                    if not initial or initial != rows[-1].get('final_parameter_sha256'):
                        raise ValueError(f'frozen actor changed: {job}')
                    if not parameter_hash or initial != parameter_hash:
                        raise ValueError(
                            f'frozen actor does not match the accepted seed tensors: {job}')
                return 0.0

            with patch.object(sweep, 'reference', return_value=hashes), \
                    patch.object(sweep, 'legacy_workloads',
                                 return_value=['load'] * sweep.FRAMES), \
                    patch.object(sweep, 'build_exogenous_tape',
                                 return_value=[{'R_bs': 0., 'R_sat': 0., 'T_prop': 0.}] * sweep.FRAMES), \
                    patch.object(sweep, 'exogenous_hash', return_value='h'), \
                    patch.object(sweep, 'validate_frames', side_effect=strict_actor_spy), \
                    patch.object(sweep, 'checked_gate', wraps=sweep.checked_gate) as gate_spy:
                receipt = sweep.revalidate_preserved(
                    fixture.root, manifest, old_sha, cases=[case])
                self.assertEqual(receipt['chunks'], 7)
                self.assertEqual(receipt['frames'], 7 * sweep.FRAMES)
                self.assertEqual(gate_spy.call_count, 2)
                for job, param_hash, audit_mode in seen:
                    self.assertEqual(audit_mode, 'legacy')
                    if job[3] in sweep.FROZEN:
                        self.assertEqual(param_hash, expected_actor_hash)
                    else:
                        self.assertIsNone(param_hash)

                # Missing or malformed actor hash in prior identity must fail.
                for bad_map, pattern in (
                    ({}, 'missing frozen actor hash'),
                    ({'42': None}, 'lowercase SHA-256'),
                    ({'42': 'not-a-sha'}, 'lowercase SHA-256'),
                ):
                    broken_manifest = deepcopy(manifest)
                    broken_manifest['identity']['parameter_sha256_by_seed'] = bad_map
                    with self.subTest(bad_map=bad_map), self.assertRaisesRegex(ValueError, pattern):
                        sweep.revalidate_preserved(
                            fixture.root, broken_manifest, old_sha, cases=[case])

                # Wrong or missing actor hash in a frozen chunk must fail even when re-sealed.
                frozen_job = ('Exp1_J', 4, 42, 'A_equiv_pooled_topk_b8')
                write_synthetic(frozen_job, actor_hash='e' * 64)
                with self.assertRaisesRegex(
                        ValueError, 'frozen actor does not match the accepted seed tensors'):
                    sweep.revalidate_preserved(fixture.root, manifest, old_sha, cases=[case])
                write_synthetic(frozen_job, actor_hash=None)
                with self.assertRaisesRegex(ValueError, 'frozen actor changed'):
                    sweep.revalidate_preserved(fixture.root, manifest, old_sha, cases=[case])
                write_synthetic(frozen_job, actor_hash=expected_actor_hash)

                # Modified old chunk seal must fail.
                write_synthetic(frozen_job, elapsed=0.5, update_receipt=False)
                with self.assertRaisesRegex(ValueError, 'preserved chunk seal mismatch'):
                    sweep.revalidate_preserved(fixture.root, manifest, old_sha, cases=[case])
                write_synthetic(frozen_job, elapsed=0.0)

                # Runtime mismatch between chunk and receipt must fail.
                saved_elapsed = manifest['chunks'][sweep.job_id(frozen_job)]['elapsed_seconds']
                manifest['chunks'][sweep.job_id(frozen_job)]['elapsed_seconds'] = 9.5
                with self.assertRaisesRegex(ValueError, 'committed receipt'):
                    sweep.revalidate_preserved(fixture.root, manifest, old_sha, cases=[case])
                manifest['chunks'][sweep.job_id(frozen_job)]['elapsed_seconds'] = saved_elapsed

                # Concurrency mismatch with gate batch must fail.
                write_synthetic(frozen_job, workers=4)
                with self.assertRaisesRegex(ValueError, 'chunk concurrency differs'):
                    sweep.revalidate_preserved(fixture.root, manifest, old_sha, cases=[case])
                write_synthetic(frozen_job, workers=1)

                # Tampered GPU gate log must fail.
                saved_gate = second_gate_log.read_bytes()
                second_gate_log.write_text('Formal GPU gate: BLOCKED\n')
                with self.assertRaisesRegex(ValueError, 'GPU gate receipt changed'):
                    sweep.revalidate_preserved(fixture.root, manifest, old_sha, cases=[case])
                second_gate_log.write_bytes(saved_gate)

                # Cross-method raw inputs mismatch must fail.
                tampered_job = case_jobs[0]
                tampered_records = deepcopy(base_records)
                tampered_records[17]['workload_bits'] = [[2]]
                write_synthetic(tampered_job, batch_id=second_batch, records=tampered_records)
                with self.assertRaisesRegex(ValueError, 'cross-method raw inputs'):
                    sweep.revalidate_preserved(
                        fixture.root, manifest, old_sha, cases=[case])

    def test_preserved_revalidation_real_validate_frames_frozen_actor_hash(self):
        torch.set_num_threads(1)
        case = ('Exp1_J', 4, 42)
        frames = 2
        cfg = sweep.point_config('Exp1_J', 4)
        hashes = sweep.reference(cfg, frames, 42)
        cob_rows = sweep.execute_job(('Exp1_J', 4, 42, 'COB'), frames, hashes, None)[0]
        mtd_rows = sweep.execute_job(('Exp1_J', 4, 42, 'MTD'), frames, hashes, None)[0]
        heur_rows = sweep.execute_job(
            ('Exp1_J', 4, 42, 'Heuristic_satdelay_topk_b8'), frames, hashes, None)[0]
        expected_actor_hash = 'b' * 64

        def make_lda_rows():
            rows = deepcopy(cob_rows)
            for row in rows:
                row['method'] = 'LDA_G1'
                row['compute_device'] = 'cuda:0'
            return rows

        def make_climb_rows():
            rows = deepcopy(heur_rows)
            for row in rows:
                row['method'] = 'C_trueDPP_b16'
                row['search_record'] = {'used': row['candidate_count'], 'budget': 16}
            return rows

        def make_frozen_rows(method, actor_hash):
            rows = deepcopy(heur_rows)
            for row in rows:
                row['method'] = method
                row['compute_device'] = 'cuda:0'
                if method == 'A_equiv_pooled_topk_b16':
                    workload = np.asarray(row['workload_bits'], dtype=float)
                    local = local_decisions(cfg, workload)
                    ranking = row['search_record']['ranked_optional_flat_indices']
                    scores = np.zeros(workload.shape)
                    scores.ravel()[ranking] = -np.arange(len(ranking))
                    decoder = TopKDecoder(scores, local, workload)
                    first = decoder.first_batch(16)
                    first_k = next(
                        idx for idx, cand in enumerate(first)
                        if np.array_equal(cand, row['action']['b'])
                    )
                    second = decoder.second_batch(first, first[first_k])
                    proposed = [*first, *second]
                    batches = [len(first)] + ([len(second)] if second else [])
                    row['first_batch_optional_k'] = first_k
                    row['candidate_count'] = len(proposed)
                    row['search_record'] = {
                        **row['search_record'],
                        'budget': 16,
                        'used': len(proposed),
                        'search_used': len(proposed),
                        'truncated': False,
                        'duplicate_inputs': 0,
                        'cache_hits': 0,
                        'evaluated_batches': batches,
                        'rounds': len(batches),
                        'candidate_optional_cardinalities': [
                            decoder.optional_count(b) for b in proposed
                        ],
                    }
            if actor_hash is not None:
                rows[0]['initial_parameter_sha256'] = actor_hash
                rows[-1]['final_parameter_sha256'] = actor_hash
            return rows

        with TemporaryDirectory() as folder, \
                patch.object(sweep, 'FRAMES', frames), \
                patch.object(sweep, 'EXPECTED_PRESERVED_FRAMES', 700 * frames):
            fixture = self.tree(Path(folder))
            rows_by_method = {
                'LDA_G1': make_lda_rows(),
                'COB': deepcopy(cob_rows),
                'MTD': deepcopy(mtd_rows),
                'Heuristic_satdelay_topk_b8': deepcopy(heur_rows),
                'C_trueDPP_b16': make_climb_rows(),
                'A_equiv_pooled_topk_b8': make_frozen_rows(
                    'A_equiv_pooled_topk_b8', expected_actor_hash),
                'A_equiv_pooled_topk_b16': make_frozen_rows(
                    'A_equiv_pooled_topk_b16', expected_actor_hash),
            }

            def write_case_chunk(job, rows):
                path = sweep.path_for(fixture.root, job)
                chunk = {
                    'schema': sweep.SCHEMA, 'identity_sha256': fixture.old_sha,
                    'key': list(job), 'exogenous_reference_sha256': sweep.checksum(hashes),
                    'batch_id': fixture.batch, 'workers_configured': 1,
                    'records': rows, 'elapsed_seconds': 0.25,
                }
                sweep.unified.write_sealed(path, chunk)
                error = (max(0.0, *(r['true_dpp_abs_error'] for r in rows))
                         if job[3] in sweep.TRUE_DPP else 0.0)
                fixture.receipts[sweep.job_id(job)] = {
                    'sha256': sweep.digest(path), 'frames': len(rows),
                    'batch_id': fixture.batch, 'elapsed_seconds': 0.25,
                    'max_true_dpp_abs_error': error,
                }

            for job in (job for job in sweep.preserved_jobs() if job[:3] == case):
                write_case_chunk(job, rows_by_method[job[3]])

            manifest = sweep.read_json(fixture.root / 'manifest.json')
            manifest['chunks'] = fixture.receipts
            gate_before = fixture.gate_log.read_bytes()

            with patch.object(sweep, 'checked_gate', wraps=sweep.checked_gate) as gate_spy:
                receipt = sweep.revalidate_preserved(
                    fixture.root, manifest, fixture.old_sha, cases=[case])
                self.assertEqual(gate_spy.call_count, 1)
            self.assertEqual((receipt['cases'], receipt['chunks'], receipt['frames']),
                             (1, 7, 7 * frames))
            self.assertEqual(fixture.gate_log.read_bytes(), gate_before)

            frozen_job = ('Exp1_J', 4, 42, 'A_equiv_pooled_topk_b8')
            write_case_chunk(
                frozen_job, make_frozen_rows('A_equiv_pooled_topk_b8', 'f' * 64))
            with self.assertRaisesRegex(
                    ValueError, 'frozen actor does not match the accepted seed tensors'):
                sweep.revalidate_preserved(
                    fixture.root, manifest, fixture.old_sha, cases=[case])

            write_case_chunk(
                frozen_job, make_frozen_rows('A_equiv_pooled_topk_b8', None))
            with self.assertRaisesRegex(ValueError, 'frozen actor changed'):
                sweep.revalidate_preserved(
                    fixture.root, manifest, fixture.old_sha, cases=[case])

            # Failing revalidation during adoption must abort before writing manifest or backup.
            manifest_path = fixture.root / 'manifest.json'
            sweep.atomic_json(manifest_path, manifest)
            pre_bytes = manifest_path.read_bytes()
            pre_sha = sweep.digest(manifest_path)
            with patch.object(sweep, 'AUTHORIZED_PRIOR_IDENTITY_SHA256', fixture.old_sha), \
                    patch.object(sweep, 'AUTHORIZED_PRIOR_MANIFEST_SHA256', pre_sha), \
                    patch.object(sweep, 'preserved_cases', return_value=(case,)):
                with self.assertRaisesRegex(ValueError, 'frozen actor changed'):
                    sweep.adopt_audit_revision(
                        fixture.root, fixture.new_design, fixture.new_identity,
                        prior_identity_sha256=fixture.old_sha,
                        prior_manifest_sha256=pre_sha,
                        reviewed_sources=fixture.reviewed)
            self.assertEqual(manifest_path.read_bytes(), pre_bytes)
            self.assertFalse(sweep.audit_backup_path(fixture.root, pre_sha).exists())

    def test_checked_manifest_requires_the_authorized_revision(self):
        with TemporaryDirectory() as folder:
            fixture = self.tree(Path(folder))
            first, second = self.patched(fixture)
            with first, second:
                self.assertEqual(sweep.checked_manifest(
                    fixture.root, fixture.old_design)['status'], 'partial')
                with self.assertRaisesRegex(ValueError, 'manifest identity'):
                    sweep.checked_manifest(fixture.root, fixture.new_design)
                self.adopt(fixture)
                with self.assertRaisesRegex(ValueError, 'manifest identity'):
                    sweep.checked_manifest(fixture.root, fixture.old_design)
                self.assertEqual(sweep.checked_manifest(
                    fixture.root, fixture.new_design)['identity_sha256'],
                    sweep.checksum(fixture.new_identity))

    def test_cli_activation_requires_exact_complete_arguments(self):
        import contextlib
        import io

        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit):
            sweep.main(['--stage', 'evaluate', '--adopt-audit-revision'])
        with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit):
            sweep.main(['--stage', 'summarize', '--adopt-audit-revision',
                        '--prior-identity-sha256', 'a' * 64,
                        '--prior-manifest-sha256', 'b' * 64,
                        '--reviewed-source-sha256',
                        'analysis/run_formal_parametric_sweeps.py=' + 'c' * 64])
        with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit):
            sweep.main(['--stage', 'evaluate',
                        '--prior-identity-sha256', 'a' * 64,
                        '--prior-manifest-sha256', 'b' * 64,
                        '--reviewed-source-sha256',
                        'analysis/run_formal_parametric_sweeps.py=' + 'c' * 64])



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
