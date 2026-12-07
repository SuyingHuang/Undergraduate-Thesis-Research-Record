"""CPU checks for Milestone 3 scenario inputs and sealed RF provenance."""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from analysis import v2_milestone3_scenarios as scenarios
from analysis.v2_milestone3_scenarios import S1, S2, S3, SEEDS


class MethodRosters(unittest.TestCase):
    def test_profile_and_tracking_rosters(self):
        self.assertEqual(scenarios.PROFILE_METHODS, (
            'LocalEquiv_hybrid_b16_onlineSD',
            'HierAttn_hybrid_b16_onlineSD',
            'ResMLP_hybrid_b16',
            'C_trueDPP_b16',
            'LDA_trueDPP',
        ))
        self.assertEqual(scenarios.TRACKING_METHODS, (
            'MTD',
            'C_trueDPP_b16',
            'LocalEquiv_hybrid_b16_onlineSD',
            'HierAttn_hybrid_b16_onlineSD',
            'LDA_trueDPP',
        ))


class LegacyScenarios(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = {(scenario, seed): scenarios.legacy_case(scenario, seed)
                     for scenario in (S1, S2) for seed in SEEDS}

    def test_matrix_and_physical_config(self):
        self.assertEqual(SEEDS, (42, 123, 456, 789, 1000))
        self.assertEqual(dict(scenarios.HORIZONS), {S1: 512, S2: 512, S3: 128})
        self.assertEqual(scenarios.OUTPUT_RELATIVE, Path(
            'results/v2_physical_scaling_20261205/milestone3_realistic_5seed'))
        self.assertEqual(len(self.cases), 10)
        self.assertEqual(len(scenarios.LEGACY_METHODS), 9)
        self.assertEqual(len(set(scenarios.RF_METHODS + scenarios.RF_ARCHIVED_METHODS)), 10)

        original = scenarios.step1.case_config(.3, 512)
        cfg = self.cases[S1, 42].cfg
        self.assertEqual((cfg.B_c, cfg.B_sat, cfg.bw_per_user_bs, cfg.bw_per_user_sat),
                         (12e6, 100e6, 1.2e6, 100e6 / 30))
        for noise, bandwidth, noise_figure, antenna in (
                (cfg.sigma1, cfg.bw_per_user_bs, cfg.NF_BS_dB, cfg.T_ant_BS),
                (cfg.sigma2, cfg.bw_per_user_sat, cfg.NF_Sat_dB, cfg.T_ant_Sat),
                (cfg.sigma_uavr, cfg.bw_per_user_bs, cfg.NF_UAV_dB, cfg.T_ant_UAV)):
            # The default antenna temperatures equal the reference temperature.
            self.assertEqual(antenna, cfg.T0)
            self.assertAlmostEqual(noise / (cfg.k_B * antenna * bandwidth * 10 ** (noise_figure / 10)), 1.)
        self.assertEqual({name for name, value in vars(cfg).items() if value != vars(original)[name]},
                         {'B_c', 'B_sat', 'bw_per_user_bs', 'bw_per_user_sat', 'sigma1', 'sigma2', 'sigma_uavr'})
        self.assertTrue(cfg.online_training_enabled)
        self.assertEqual(len({id(case.cfg) for case in self.cases.values()}), 10)

    def test_s2_rng_trace_and_clipped_mass(self):
        expected_phases = ((0, 128, (0,)), (128, 256, (1,)), (256, 384, (2,)),
                           (384, 512, (0, 1)))
        load = (((18, 12, 6), (3, 3, 2)), ((6, 18, 12), (2, 3, 3)),
                ((12, 6, 18), (3, 2, 3)), ((16, 16, 4), (3, 3, 1.5)))
        self.assertEqual(scenarios.PHASES, expected_phases)
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            case = self.cases[S2, seed]
            for (start, stop, hotspots), (mean, sd) in zip(expected_phases, load, strict=True):
                self.assertEqual(sum(mean) * 10, 360)
                raw = np.stack([rng.normal(np.array(mean)[:, None], np.array(sd)[:, None], (3, 10))
                                for _ in range(start, stop)]) * 1e6
                observed = case.workloads[start:stop]
                np.testing.assert_array_equal(observed, np.clip(raw, 1e6, 28e6))
                self.assertEqual(tuple(np.flatnonzero(observed.mean(axis=(0, 2)) > 12.4e6)), hotspots)
            self.assertFalse(case.workloads.flags.writeable)
            self.assertTrue(np.any(case.workloads.sum(axis=(1, 2)) != 360e6))
        self.assertEqual(scenarios.NOMINAL_MBIT_PER_FRAME, 360)
        workloads = np.stack([self.cases[S2, seed].workloads for seed in SEEDS])
        self.assertEqual((workloads.min(), workloads.max()), (1e6, 28e6))

    def test_s1_workload_is_stationary(self):
        for seed in SEEDS:
            case = self.cases[S1, seed]
            raw = np.random.default_rng(seed).normal(
                np.array([18., 12., 6.])[:, None], np.array([3., 3., 2.])[:, None], (512, 3, 10))
            np.testing.assert_array_equal(case.workloads, np.clip(raw * 1e6, 1e6, 28e6))

    def test_prefix_reference_and_matched_radio(self):
        from analysis.scale_3x10_trajectory import exogenous_reference

        for scenario, frames in ((S1, 96), (S2, 129), (S2, 385)):
            full = self.cases[scenario, 42]
            short = scenarios.legacy_case(scenario, 42, frames)
            self.assertEqual(short.cfg.sim_frames, frames)
            self.assertEqual(len(short.legacy_tape), frames)
            np.testing.assert_array_equal(short.workloads, full.workloads[:frames])
            self.assertEqual(short.hashes, full.hashes[:frames])
            evidence = scenarios.case_evidence(short)
            self.assertEqual(evidence['frame_hashes'], list(full.hashes[:frames]))
            self.assertEqual(evidence['nominal_mbit_per_frame'], 360)
            self.assertEqual(evidence['workload_frame_sha256'],
                             scenarios.case_evidence(full)['workload_frame_sha256'][:frames])
            replayed = exogenous_reference(short.cfg, short.workloads, short.seed,
                                           legacy_tape=short.legacy_tape)
            self.assertEqual(tuple(row['exogenous_hash'] for row in replayed), short.hashes)

        for seed in SEEDS:
            for a, b in zip(self.cases[S1, seed].legacy_tape, self.cases[S2, seed].legacy_tape, strict=True):
                for field in ('R_bs', 'R_sat', 'T_prop'):
                    np.testing.assert_array_equal(a[field], b[field])
                    self.assertFalse(np.shares_memory(a[field], b[field]))

    def test_independent_all_route_transfer_check(self):
        for case in self.cases.values():
            work = case.workloads
            nonlocal_tasks = work * case.cfg.phi / case.cfg.f_max_UE > 5.
            evidence = scenarios.case_evidence(case)['raw_transfer_audit']
            self.assertEqual(evidence['nonlocal_tasks'], int(nonlocal_tasks.sum()))
            for route, rate_key in (('bs', 'R_bs'), ('leo', 'R_sat')):
                transfer = work / np.stack([row[rate_key] for row in case.legacy_tape])
                if route == 'leo':
                    transfer += np.stack([row['T_prop'] for row in case.legacy_tape])
                self.assertTrue(np.all(transfer[nonlocal_tasks] <= 5.))
                self.assertEqual(transfer[nonlocal_tasks].max(), evidence[f'max_{route}_transfer_s'])

    def test_rejects_slow_and_nonphysical_routes(self):
        from analysis.run_search_ablation import build_exogenous_tape

        work = self.cases[S2, 42].workloads[0, 0, 0]
        for rate, message in (('R_bs', 'legacy bs'), ('R_sat', 'legacy leo')):
            with self.subTest(rate=rate):
                def corrupt(cfg, frames, seed):
                    tape = build_exogenous_tape(cfg, frames, seed)
                    # For LEO the bit transfer alone takes 5 s. Propagation breaks the gate.
                    tape[0][rate][0, 0] = work / 5. if rate == 'R_sat' else -1.
                    return tape

                with patch('analysis.run_search_ablation.build_exogenous_tape', side_effect=corrupt):
                    with self.assertRaisesRegex(ValueError, message):
                        scenarios.legacy_case(S2, 42, 1)

    def test_rejects_unknown_case_or_prefix(self):
        for scenario, seed, frames in ((S3, 42, 128), (S1, 7, 16), (S2, 42, 513), (S1, 42, 0)):
            with self.subTest(scenario=scenario, seed=seed, frames=frames):
                with self.assertRaises(ValueError):
                    scenarios.legacy_case(scenario, seed, frames)


class SealedRFInputs(unittest.TestCase):
    def setUp(self):
        from config import SystemConfig

        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.project = Path(temp.name).resolve()
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(self.project)

        cfg = SystemConfig()
        cfg.sim_frames = 128
        cfg.channel_backend = 'spaceagent'
        cfg.K_p, cfg.objective_scaling_mode = .3, 'physical'
        cfg.online_training_enabled = False
        protocol = {'workload_prefix_frames': 128, 'workload_hashes_match_protocol': True,
                    'workload_prefix_hashes': {}, 'pass_mask_matches_first_128': True}
        for name in ('protocol', 'scene', 'calibration_archive'):
            path, receipt = self._write(self.project, f'fixture/{name}.json', b'{}')
            protocol[f'{name}_path'] = str(path)
            protocol[f'{name}_sha256'] = receipt['sha256']
        snapshot = self.project / 'snapshot'
        self.snapshot_file, receipt = self._write(snapshot, 'channel.py', b'# test fixture\n')
        _, sums = self._write(snapshot, 'SHA256SUMS', f'{receipt["sha256"]}  channel.py\n'.encode())
        protocol.update(snapshot_root=str(snapshot), snapshot_manifest_sha256=sums['sha256'])

        mask = np.array([34 <= frame < 108 for frame in range(128)], dtype=np.uint8)
        protocol.update(pass_mask_first_128=mask.tolist(),
                        pass_mask_first_128_sha256_uint8=sha256(mask.tobytes()).hexdigest())
        self.specs, self.hashes = {}, {}
        for arm, frames in (('legacy', 512), ('rf', 128)):
            for seed in SEEDS:
                workload = np.full((frames, 3, 10), 12e6 + seed, dtype=np.float64)
                self.hashes[arm, seed] = tuple(sha256(f'{arm}/{seed}/{frame}'.encode()).hexdigest()
                                               for frame in range(frames))
                if arm == 'rf':
                    protocol['workload_prefix_hashes'][str(seed)] = scenarios.workload_sha256(workload)
                    self.specs[arm, seed] = {'cfg': cfg, 'workloads': workload, 'pass_mask': mask,
                                             'legacy_tape': None}

        self.protocol = protocol
        self.inputs = scenarios.step2.evaluation_document(self.hashes, protocol)
        two_cfg = {'rf_pass': {'mask_inclusive_bounds': [34, 107], 'reference_relay_power_W': 10.,
                               'timestamp_rule': 'frozen SpaceAgent epoch plus frame times tau'}}
        self.step2_root, self.step2_inputs, step2_manifest = self._archive(
            scenarios.step2.OUTPUT_RELATIVE, scenarios.step2.SCHEMA, '1' * 32, vars(cfg),
            'evaluation_references', 'evaluation_references.json', two_cfg,
        )
        m2_cfg = {'archive_manifests': {'step2': step2_manifest},
                  'inputs_sha256': scenarios.step2.checksum(self.inputs)}
        _, self.m2_inputs, m2_manifest = self._archive(
            scenarios.M2_OUTPUT_RELATIVE, scenarios.M2_SCHEMA, '2' * 32, vars(cfg),
            'inputs_receipt', 'inputs.json', m2_cfg,
        )
        manifests = patch.multiple(scenarios, STEP2_MANIFEST_SHA256=step2_manifest['sha256'],
                                   M2_MANIFEST_SHA256=m2_manifest['sha256'])
        manifests.start()
        self.addCleanup(manifests.stop)
        prepare = patch.object(scenarios.step2, 'prepare_specs',
                               return_value=(self.specs, self.hashes, deepcopy(protocol)))
        self.prepare = prepare.start()
        self.addCleanup(prepare.stop)

    def _write(self, root, relative, raw):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        return path, scenarios.step2.file_receipt(root, path)

    def _seal(self, root, relative, document):
        raw = scenarios.step2.json_bytes(dict(document, checksum=scenarios.step2.checksum(document)))
        return self._write(root, relative, raw)

    def _archive(self, relative, schema, attempt, cfg, input_key, input_name, extra_identity):
        root = self.project / relative
        inputs, inputs_receipt = self._seal(root, f'attempts/{attempt}/{input_name}', self.inputs)
        identity = {'schema': schema, 'stage': 'run', 'attempt': attempt, 'rf_config': cfg,
                    input_key: inputs_receipt, **extra_identity}
        _, identity_receipt = self._seal(root, f'attempts/{attempt}/identity.json', identity)
        manifest = {'schema': schema, 'status': 'complete', 'identity': identity,
                    'identity_sha256': scenarios.step2.checksum(identity), 'identity_receipt': identity_receipt,
                    'rf_frozen_protocol': self.protocol}
        if schema == scenarios.M2_SCHEMA:
            _, receipt = self._seal(root, 'manifest.json', dict(manifest, attempt=attempt))
        else:
            _, receipt = self._write(root, 'manifest.json', scenarios.step2.json_bytes(
                dict(manifest, attempt=f'attempts/{attempt}')))
        return root, inputs, receipt

    def test_rf_copies_archived_inputs_and_keeps_exact_pass_edges(self):
        sources = {'run_sweeps.py': '3' * 64}
        cases, protocol, evidence = scenarios.rf_cases(self.project, sources)
        self.prepare.assert_called_once_with(self.project, sources, scenarios.step2.plan_for('run'))
        self.assertEqual(tuple(cases), SEEDS)
        self.assertEqual(protocol, self.protocol)
        self.assertEqual(evidence['pass_window'], [34, 108])
        for seed, case in cases.items():
            self.assertEqual((case.scenario, case.seed, case.cfg.sim_frames), (S3, seed, 128))
            self.assertEqual((case.cfg.B_c, case.cfg.B_sat), (500e6, 800e6))
            self.assertIsNone(case.legacy_tape)
            self.assertEqual(case.hashes, self.hashes['rf', seed])
            np.testing.assert_array_equal(np.flatnonzero(case.pass_mask), np.arange(34, 108))
            np.testing.assert_array_equal(case.workloads, self.specs['rf', seed]['workloads'])
            self.assertFalse(case.pass_mask.flags.writeable)
            self.assertFalse(case.workloads.flags.writeable)
            self.assertIsNot(case.cfg, self.specs['rf', seed]['cfg'])
            self.assertEqual(evidence['cases'][str(seed)]['frame_hashes'], list(case.hashes))
        self.assertEqual(len({id(case.cfg) for case in cases.values()}), 5)

    def test_otherwise_valid_regenerated_protocol_or_inputs_cannot_drift(self):
        protocol = deepcopy(self.protocol)
        protocol['unrelated_frozen_field'] = 1
        self.prepare.return_value = self.specs, self.hashes, protocol
        with self.assertRaisesRegex(ValueError, 'regenerated full RF protocol differs'):
            scenarios.rf_cases(self.project, {})

        hashes = self.hashes.copy()
        hashes['legacy', 42] = ('5' * 64, *hashes['legacy', 42][1:])
        self.prepare.return_value = self.specs, hashes, self.protocol
        with self.assertRaisesRegex(ValueError, 'regenerated per-frame inputs differ'):
            scenarios.rf_cases(self.project, {})

    def test_rejects_regenerated_rf_workload_with_unchanged_frame_fingerprints(self):
        self.specs['rf', 42]['workloads'][0, 0, 0] += 1
        with self.assertRaisesRegex(ValueError, 'workload, pass mask or frame hashes differ'):
            scenarios.rf_cases(self.project, {})

    def test_rejects_manifest_or_reference_byte_changes(self):
        for path in (self.step2_root / 'manifest.json', self.step2_inputs, self.m2_inputs):
            with self.subTest(path=path):
                raw = path.read_bytes()
                path.write_bytes(raw + b'\n')
                with self.assertRaisesRegex(ValueError, 'archive (SHA-256|receipt) differs'):
                    scenarios.rf_cases(self.project, {})
                path.write_bytes(raw)
        self.prepare.assert_not_called()

    def test_rejects_receipt_symlink_even_with_exact_file_bytes(self):
        alternate = self.step2_inputs.with_name('same-bytes.json')
        self.step2_inputs.rename(alternate)
        self.step2_inputs.symlink_to(alternate)
        with self.assertRaisesRegex(ValueError, 'canonical regular file'):
            scenarios.rf_cases(self.project, {})
        self.prepare.assert_not_called()

    def test_rejects_symlink_inside_snapshot_before_calling_archive_loader(self):
        alternate = self.snapshot_file.with_suffix('.copy')
        self.snapshot_file.rename(alternate)
        self.snapshot_file.symlink_to(alternate)
        with self.assertRaisesRegex(ValueError, 'canonical regular file'):
            scenarios.rf_cases(self.project, {})
        self.prepare.assert_not_called()


if __name__ == '__main__':
    unittest.main()
