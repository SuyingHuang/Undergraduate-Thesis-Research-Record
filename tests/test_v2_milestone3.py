"""CPU checks for the M3 runner and bundled archive metadata."""
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
import importlib.util
import json
import os
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from analysis import run_v2_milestone3_realistic as runner


LEGACY_METHODS = ('LDA_G1', 'MTD', 'C_trueDPP_b16', 'LDA_trueDPP', 'ResMLP_hybrid_b16',
                  'LocalEquiv_hybrid_b16', 'HierAttn_hybrid_b16',
                  'LocalEquiv_hybrid_b16_onlineSD', 'HierAttn_hybrid_b16_onlineSD')
RF_METHODS = ('ResMLP_hybrid_b16', 'LocalEquiv_hybrid_b16', 'ResMLP_hybrid_b16_fastSD',
              'LocalEquiv_hybrid_b16_fastSD', 'HierAttn_hybrid_b16_fastSD')
RF_ARCHIVED_METHODS = ('LDA_G1', 'MTD', 'C_trueDPP_b16', 'LDA_trueDPP', 'HierAttn_hybrid_b16')
PROFILE_METHODS = ('LocalEquiv_hybrid_b16_onlineSD', 'HierAttn_hybrid_b16_onlineSD',
                   'ResMLP_hybrid_b16', 'C_trueDPP_b16', 'LDA_trueDPP')
CSV_ARTIFACTS = ('s1_asymmetric_summary.csv', 's1_pair_differences.csv', 's2_tidal_summary.csv',
                 's2_tidal_phases.csv', 's3_rf_fastsd_summary.csv', 's1_serial_latency.csv')
NUMERIC = all(importlib.util.find_spec(name) is not None for name in ('numpy', 'torch', 'scipy', 'matplotlib'))


def scenarios():
    return SimpleNamespace(S1='S1', S2='S2', S3='S3', SEEDS=(42, 123, 456, 789, 1000),
                           HORIZONS={'S1': 512, 'S2': 512, 'S3': 128}, PASS_WINDOW=(34, 108),
                           LEGACY_METHODS=LEGACY_METHODS, RF_METHODS=RF_METHODS,
                           RF_ARCHIVED_METHODS=RF_ARCHIVED_METHODS,
                           PROFILE_METHODS=PROFILE_METHODS, OUTPUT_RELATIVE=runner.OUTPUT_RELATIVE)


@dataclass
class FakeCase:
    scenario: str
    seed: int
    cfg: SimpleNamespace
    workloads: tuple
    hashes: tuple
    legacy_tape: tuple = None
    pass_mask: tuple = None


class MatrixTest(unittest.TestCase):
    def test_exact_formal_product_and_separate_smoke(self):
        fixture = scenarios()
        formal = runner.plan_for('run', fixture)
        expected = {(scenario, seed, method) for scenario in ('S1', 'S2', 'S3')
                    for seed in (42, 123, 456, 789, 1000)
                    for method in (fixture.RF_METHODS if scenario == 'S3' else fixture.LEGACY_METHODS)}
        self.assertEqual(len(formal.jobs), 115)
        self.assertEqual(set(formal.jobs), expected)
        self.assertEqual(Counter(job[0] for job in formal.jobs), {'S1': 45, 'S2': 45, 'S3': 25})
        self.assertEqual(len(formal.archived), 25)
        self.assertEqual(set(formal.archived), {('S3', seed, method) for seed in fixture.SEEDS
                                                for method in fixture.RF_ARCHIVED_METHODS})
        smoke = runner.plan_for('smoke', fixture)
        self.assertEqual((len(smoke.jobs), len(smoke.archived), smoke.seeds), (23, 5, (42,)))
        self.assertEqual(smoke.horizons, {'S1': 96, 'S2': 8, 'S3': 128})
        self.assertEqual(smoke.profile_methods, fixture.PROFILE_METHODS)
        if (runner.SOURCE / 'analysis/v2_milestone3_scenarios.py').is_file():
            candidate = runner.module('v2_milestone3_scenarios')
            for stage, reference in (('run', formal), ('smoke', smoke)):
                observed = runner.plan_for(stage, candidate)
                self.assertEqual(set(observed.jobs), set(reference.jobs))
                self.assertEqual(set(observed.archived), set(reference.archived))
                self.assertEqual(observed.profile_methods, PROFILE_METHODS)

    def test_method_substitution_and_duplicate_rejected(self):
        fixture = scenarios()
        for field, changed, error in (
                ('RF_METHODS', (*RF_METHODS[:4], 'HierAttn_hybrid_b16_onlineSD'), 'S3 new method'),
                ('RF_METHODS', (*RF_METHODS[:4], RF_METHODS[0]), 'S3 new method'),
                ('RF_ARCHIVED_METHODS', (*RF_ARCHIVED_METHODS[:4], 'Arch4_HierAttn_hybrid_b16'), 'S3 archived'),
                ('PROFILE_METHODS', PROFILE_METHODS[::-1], 'profile method order')):
            with self.subTest(field=field, changed=changed), patch.object(fixture, field, changed):
                with self.assertRaisesRegex(ValueError, error):
                    runner.plan_for('run', fixture)

    def test_child_source_first_keeps_both_vendor_paths(self):
        with TemporaryDirectory() as temporary:
            project = Path(temporary)
            vendor = project / 'tmp' / 'SpaceAgentEnv'
            inherited = os.pathsep.join(('', '.', str(vendor / 'src'), 'tmp/SpaceAgentEnv/deps',
                                         str(runner.SOURCE), str(project)))
            with patch.dict(os.environ, PYTHONPATH=inherited):
                env = runner.child_env(project)
                self.assertEqual(os.environ['PYTHONPATH'], inherited)
            self.assertEqual(env['PYTHONPATH'].split(os.pathsep),
                             [str(runner.SOURCE), str(vendor / 'src'), str(vendor / 'deps')])
            self.assertEqual(env['PYTHONSAFEPATH'], '1')

    def test_prefix_preserves_the_same_input_order(self):
        full = FakeCase('S1', 42, SimpleNamespace(sim_frames=512), tuple(range(512)),
                        tuple(str(index) for index in range(512)), tuple(range(512)))
        prefix = runner.prefix_case(full, 96)
        self.assertEqual(prefix.cfg.sim_frames, 96)
        self.assertEqual(full.cfg.sim_frames, 512)
        self.assertEqual(prefix.workloads, full.workloads[:96])
        self.assertEqual(prefix.hashes, full.hashes[:96])
        self.assertEqual(prefix.legacy_tape, full.legacy_tape[:96])
        self.assertIsNone(prefix.pass_mask)
        with self.assertRaisesRegex(ValueError, 'prefix'):
            runner.prefix_case(full, 513)

    def test_all_synthetic_phases_and_rf_edges(self):
        fixture = {range(0, 128): (0,), range(128, 256): (1,), range(256, 384): (2,), range(384, 512): (0, 1)}
        observed = runner.normalize_phases(fixture)
        self.assertEqual(observed, runner.PHASES)
        tape = [None] * 512
        for start, stop, hotspot in observed:
            tape[start:stop] = [hotspot] * (stop - start)
        self.assertEqual([tape[i] for i in (0, 127, 128, 255, 256, 383, 384, 511)],
                         [(0,), (0,), (1,), (1,), (2,), (2,), (0, 1), (0, 1)])
        mask = runner.pass_mask()
        self.assertEqual(len(mask), 128)
        self.assertEqual([i for i, active in enumerate(mask) if active], list(range(34, 108)))

    def test_stage_paths_and_resume_namespace(self):
        with TemporaryDirectory() as temporary:
            project = Path(temporary)
            _, formal = runner.stage_output('run', project)
            _, smoke = runner.stage_output('smoke', project)
            attempt = 'a' * 32
            (formal / 'attempts' / attempt).mkdir(parents=True)
            self.assertEqual(smoke, formal / 'smoke')
            self.assertEqual(runner.checked_attempt(formal, attempt), formal / 'attempts' / attempt)
            with self.assertRaisesRegex(ValueError, 'unknown attempt'):
                runner.checked_attempt(smoke, attempt)
            with self.assertRaisesRegex(ValueError, 'invalid M3 attempt'):
                runner.checked_attempt(formal, '../escape')
            with self.assertRaisesRegex(ValueError, 'canonical live data'):
                runner.stage_output('run', Path('.'))
            smoke.symlink_to(project, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, 'namespace'):
                runner.stage_output('smoke', project)


class ChunkTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.attempt = self.root / 'attempts' / ('a' * 32)
        self.gate_path = self.attempt / 'invocations' / ('b' * 32) / 'formal_gpu_gate.log'
        success = f'Formal GPU gate: PASS - {runner.GPU_UUID} is healthy and mapped exclusively as cuda:0\n'
        runner.write_atomic(self.root, self.gate_path, success.encode())
        self.gate = runner.receipt(self.root, self.gate_path)
        self.identity = 'c' * 64
        self.case = FakeCase('S1', 42, SimpleNamespace(sim_frames=1), (10,), ('d' * 64,))
        self.reference = {'reference_sha256': runner.checksum(list(self.case.hashes))}
        self.weight = {'seed': 42, 'tensor_sha256': 'e' * 64}
        self.method = 'ResMLP_hybrid_b16'
        self.rows = [{'test_fixture': True, 'cost_mean_seconds': 0.125}]
        self.execute = Mock(return_value=self.rows)
        self.auditor = Mock(return_value={'frames': 1})

    def read(self, *, execute=None, **kwargs):
        return runner.chunk(self.root, self.attempt, self.attempt, self.identity, self.case,
                            self.method, self.reference, self.weight, execute=execute, gate=self.gate,
                            auditor=self.auditor, **kwargs)

    @property
    def path(self):
        return runner.chunk_path(self.attempt, ('S1', 42, self.method))

    def test_resume_reads_raw_audit_and_does_not_execute(self):
        rows, committed = self.read(execute=self.execute)
        self.assertEqual(self.read(expected=committed), (rows, committed))
        self.execute.assert_called_once_with()
        self.assertEqual(self.auditor.call_count, 2)
        doc = runner.read_sealed(self.path)
        self.assertEqual((doc['scenario'], doc['seed'], doc['method'], doc['records']),
                         ('S1', 42, self.method, self.rows))

    def test_interrupted_raw_can_be_audited_without_replaying(self):
        self.auditor.side_effect = ValueError('interruption')
        with self.assertRaisesRegex(ValueError, 'interruption'):
            self.read(execute=self.execute)
        self.assertTrue(self.path.exists())
        self.assertFalse(self.path.with_suffix('.audit.json').exists())
        self.auditor.side_effect = None
        with self.assertRaisesRegex(ValueError, 'missing committed'):
            self.read()
        self.read(execute=self.execute)
        self.execute.assert_called_once_with()

    def test_interrupted_actor_replay_resumes_from_existing_science_and_binds_its_receipt(self):
        self.method = PROFILE_METHODS[0]
        initial = self.weight['tensor_sha256']
        row = {'frame': 0, 'exogenous_hash': self.case.hashes[0], 'action': {'b': [[1]]},
               'initial_parameter_sha256': initial, 'final_parameter_sha256': initial,
               'parameter_sha256_before': initial, 'parameter_sha256_after': initial,
               'online_adaptation_enabled': True, 'online_updates': 0, 'online_updates_shared': 0,
               'online_updates_by_bs': [0, 0, 0], 'online_update_frame': False,
               'replay_size': 1, 'online_update': None}
        self.execute.side_effect = [[row], ValueError('replay interrupted'), [deepcopy(row)]]
        with self.assertRaisesRegex(ValueError, 'replay interrupted'):
            self.read(execute=self.execute)
        raw_receipt = runner.receipt(self.root, self.path)
        self.assertFalse(self.path.with_suffix('.replay.json').exists())
        _, accepted = self.read(execute=self.execute)
        self.assertEqual(self.execute.call_count, 3)
        self.assertEqual(accepted['chunk'], raw_receipt)
        self.assertEqual(self.read(expected=accepted)[1], accepted)
        self.auditor.assert_called_with(('S1', 42, self.method), self.case, [row], self.weight,
                                        profile=False, replay=runner.replay_evidence([row]))
        self.path.with_suffix('.replay.json').unlink()
        with self.assertRaisesRegex(ValueError, 'missing receipt'):
            self.read(expected=accepted)

    def test_resealed_payload_has_wrong_committed_receipt(self):
        _, committed = self.read(execute=self.execute)
        tampered = runner.read_sealed(self.path)
        tampered['records'][0]['cost_mean_seconds'] = 0.5
        self.path.unlink()
        runner.seal(self.root, self.path, tampered)
        with self.assertRaisesRegex(ValueError, 'receipt path or content'):
            self.read(expected=committed)
        with self.assertRaisesRegex(ValueError, 'prior sealed document differs'):
            self.read(execute=self.execute)
        self.execute.assert_called_once_with()

    def test_config_source_identity_reference_and_weight_mismatch(self):
        self.read(execute=self.execute)
        mutations = (('identity', 'f' * 64), ('reference', {'reference_sha256': 'f' * 64}),
                     ('weight', {'seed': 42, 'tensor_sha256': 'f' * 64}),
                     ('case', FakeCase('S1', 42, SimpleNamespace(sim_frames=2), (10,), self.case.hashes)))
        for name, changed in mutations:
            with self.subTest(field=name), patch.object(self, name, changed):
                with self.assertRaisesRegex(ValueError, 'chunk execution identity differs'):
                    self.read(execute=self.execute)
        self.execute.assert_called_once_with()

    def test_boolean_and_integer_are_distinct_in_seals_and_gate_receipts(self):
        path = self.attempt / 'booleans.json'
        binding = runner.seal(self.root, path, {'profile': False, 'frames': 1})
        with self.assertRaisesRegex(ValueError, 'prior sealed document differs'):
            runner.seal(self.root, path, {'profile': 0, 'frames': 1})
        with self.assertRaisesRegex(ValueError, 'receipt path or content'):
            runner.check_receipt(self.root, dict(binding, bytes=True), path)
        self.assertFalse(runner.nonnegative(True))
        self.assertFalse(runner.nonnegative(float('nan')))

    def test_gate_path_cannot_be_rebound_even_for_same_bytes(self):
        copied = self.attempt / 'formal_gpu_gate.log'
        runner.write_atomic(self.root, copied, self.gate_path.read_bytes())
        with self.assertRaisesRegex(ValueError, 'outside its attempt'):
            runner.verify_gate(self.root, self.attempt, runner.receipt(self.root, copied))
        with self.assertRaisesRegex(ValueError, 'receipt path or content'):
            runner.check_receipt(self.root, self.gate, copied)

    def test_protect_archives_against_symlink_and_hard_link_outputs(self):
        other = self.root / 'archive.json'
        other.write_text('archived\n')
        link = self.attempt / 'symlink.json'
        link.symlink_to(other)
        with self.assertRaisesRegex(ValueError, 'noncanonical'):
            runner.seal(self.root, link, {'modified': True})
        hard = self.attempt / 'hard.json'
        os.link(other, hard)
        with self.assertRaisesRegex(ValueError, 'hard-linked'):
            runner.write_atomic(self.root, hard, b'modified')
        self.assertEqual(other.read_text(), 'archived\n')


@unittest.skipUnless(importlib.util.find_spec('numpy') is not None, 'numpy required for RF eligibility masks')
class FastReplayTest(unittest.TestCase):
    job = ('S3', 42, RF_METHODS[2])

    def fixture(self, *, ineligible=()):
        import numpy as np

        rows, eligible_masks, labels = [], [], {}
        eligible_frames = [frame for frame in range(34, 108) if frame not in ineligible]
        update_frames = set(eligible_frames[15::4])
        for frame in range(128):
            in_pass = 34 <= frame < 108
            eligible = np.array([[frame not in ineligible]])
            corrected = frame % 3 == 0
            row = {'frame': frame, 'state_hash': runner.checksum(frame), 'exogenous_hash': 'd' * 64,
                   'pass_available': in_pass, 'action': {'b': [[1]]}, 'eligible_sat_mask': eligible.tolist(),
                   'search_record': {'successful_moves': int(corrected),
                                     'candidate_path': [{'accepted_move': corrected}]},
                   'fastsd_label_sha256': None}
            if in_pass and eligible.any():
                labels[frame] = corrected
                row['fastsd_label_sha256'] = runner.checksum({
                    'frame': frame, 'state_hash': row['state_hash'], 'b': row['action']['b'],
                    'eligible': row['eligible_sat_mask'], 'corrected': corrected,
                    'exogenous_hash': row['exogenous_hash'],
                })
            step = frame in update_frames
            batch = None
            if step:
                prefix = list(reversed(range(len(labels))))[:32]
                indices = prefix + prefix[:32 - len(prefix)]
                frames = [eligible_frames[index] for index in indices]
                batch = {'batch_frames': frames, 'batch_indices': indices, 'available_labels': len(labels),
                         'distinct_batch_count': len(prefix), 'repeated_frames': frames[len(prefix):],
                         'corrected_batch_count': sum(labels[label] for label in frames), 'loss': .125}
            row.update(online_updates=int(step), online_updates_shared=int(step),
                       online_updates_by_bs=[0, 0, 0], online_update_frame=step,
                       online_adaptation_enabled=True, replay_size=len(labels), online_update=batch,
                       fastsd_available_labels=len(labels),
                       parameter_sha256_before='a' * 64, parameter_sha256_after='a' * 64)
            rows.append(row)
            eligible_masks.append(eligible)
        return rows, eligible_masks

    def audit(self, rows, masks, replay=None):
        if replay is None:
            replay = runner.replay_evidence(rows, fast=True)
        runner.validate_actor_replay(self.job, rows, replay)
        labels = {}
        for frame, (row, mask) in enumerate(zip(rows, masks, strict=True)):
            runner.validate_fast_replay_frame(row, labels, mask, (*self.job, frame))

    def test_fast_batch_uses_all_available_labels_before_repeating(self):
        rows, masks = self.fixture()
        self.audit(rows, masks)
        steps = [row['frame'] for row in rows if row['online_updates']]
        self.assertEqual(steps, list(range(49, 108, 4)))
        self.assertEqual(rows[107]['fastsd_available_labels'], 74)
        self.assertEqual([32 - len(set(rows[frame]['online_update']['batch_frames'])) for frame in steps[:5]],
                         [16, 12, 8, 4, 0])
        self.assertEqual(rows[65]['fastsd_available_labels'], 32)
        self.assertEqual(rows[65]['online_update']['repeated_frames'], [])

    @unittest.skipUnless(NUMERIC, 'numeric dependencies required for the accepted policy producer')
    def test_accepted_policy_producer_batches_pass_runner_audit(self):
        import numpy as np
        import torch

        attachment = runner.SOURCE / runner.OUTPUT_RELATIVE / 'review_inputs' / 'accepted-policy-interface.txt'
        if attachment.is_file():
            self.assertEqual(runner.receipt(runner.SOURCE, attachment)['sha256'],
                             '278c82081104369a79c1ba0723a472d4b56a8fb29c895243643a72bd7bd7a014')
            distiller = run_path(str(attachment))['_FastSelfDistiller']
        elif importlib.util.find_spec('analysis.v2_milestone3_policy') is not None:
            distiller = runner.module('v2_milestone3_policy')._FastSelfDistiller
        else:
            self.skipTest('accepted policy producer unavailable')

        model = torch.nn.Linear(1, 1)
        learner = distiller(model, lambda model, state: (model(state), None), 'cpu', self.job[1])
        state = torch.zeros((1, 1, 1))
        rows, masks = self.fixture(ineligible=(45,))
        rows, masks = rows[:67], masks[:67]
        for row, mask in zip(rows, masks, strict=True):
            scheduled = learner.record_commit(
                row['frame'], state, np.asarray(row['action']['b']), mask,
                corrected=row['search_record']['successful_moves'] > 0, verified=True, in_pass=row['pass_available'])
            self.assertIs(scheduled, row['online_update_frame'])
            if scheduled:
                row['online_update'] = learner.update()
        self.assertEqual(len(rows[50]['online_update']['repeated_frames']), 16)
        self.assertEqual(rows[66]['online_update']['repeated_frames'], [])
        self.audit(rows, masks)

    def test_fast_schedule_counts_new_labels_and_resumes_after_gaps(self):
        rows, masks = self.fixture(ineligible=(45, 51, 55))
        self.audit(rows, masks)
        steps = [row['frame'] for row in rows if row['online_updates']]
        self.assertEqual(steps, [50, *range(56, 108, 4)])
        for frame, size in ((45, 11), (51, 16), (55, 19)):
            with self.subTest(frame=frame):
                self.assertEqual(rows[frame]['fastsd_available_labels'], size)
                self.assertIsNone(rows[frame]['fastsd_label_sha256'])
                self.assertIsNone(rows[frame]['online_update'])
        for frame, size in ((50, 16), (56, 20), (60, 24)):
            self.assertEqual(rows[frame]['online_update']['available_labels'], size)
        for frame, update in ((49, 1), (50, 0), (51, 1), (55, 1), (56, 0), (109, 1)):
            batch = rows[50]['online_update'] if update else None
            with self.subTest(frame=frame), patch.dict(rows[frame], online_updates=update,
                                                      online_updates_shared=update, online_update_frame=bool(update),
                                                      online_update=batch):
                with self.assertRaisesRegex(ValueError, 'update schedule differs'):
                    self.audit(rows, masks)

    def test_fast_labels_are_checked_independently_of_exact_parity(self):
        rows, masks = self.fixture(ineligible=(45,))
        for frame, field, value, error in (
                (34, 'fastsd_available_labels', True, 'available label count differs'),
                (45, 'fastsd_available_labels', 12, 'available label count differs'),
                (34, 'fastsd_label_sha256', 'e' * 64, 'label checksum differs'),
                (34, 'fastsd_label_sha256', None, 'label checksum differs'),
                (45, 'fastsd_label_sha256', rows[44]['fastsd_label_sha256'], 'label checksum differs'),
                (108, 'fastsd_label_sha256', rows[107]['fastsd_label_sha256'], 'label checksum differs'),
                (34, 'state_hash', 'e' * 64, 'label checksum differs'),
                (34, 'exogenous_hash', 'e' * 64, 'label checksum differs'),
                (34, 'action', {'b': [[0]]}, 'label checksum differs'),
                (45, 'eligible_sat_mask', [[True]], 'label eligibility differs'),
                (108, 'replay_size', rows[108]['replay_size'] + 1, 'label count or update schedule')):
            with self.subTest(frame=frame, field=field, value=value), patch.dict(rows[frame], {field: value}):
                with self.assertRaisesRegex(ValueError, error):
                    self.audit(rows, masks)
        with patch.dict(rows[50]['search_record'], successful_moves=1):
            with self.assertRaisesRegex(ValueError, 'corrected label differs'):
                self.audit(rows, masks)

    def test_fast_batch_membership_and_metadata_are_checked_independently_of_exact_parity(self):
        rows, masks = self.fixture(ineligible=(45,))
        self.audit(rows, masks)
        batch = rows[50]['online_update']
        frames, indices = batch['batch_frames'], batch['batch_indices']
        repeats = batch['repeated_frames']
        for field, value, error in (
                ('batch_frames', [*frames[:-1], 45], 'membership'),
                ('batch_frames', [*frames[:-1], 33], 'membership'),
                ('batch_frames', [*frames[:-1], 51], 'membership'),
                ('batch_frames', [frames[1], *frames[1:]], 'membership'),
                ('batch_frames', frames[:-1], 'membership'),
                ('available_labels', len(set(frames)) + 1, 'metadata'),
                ('corrected_batch_count', batch['corrected_batch_count'] + 1, 'metadata'),
                ('distinct_batch_count', batch['distinct_batch_count'] + 1, 'metadata'),
                ('repeated_frames', len(repeats), 'metadata'),
                ('repeated_frames', tuple(repeats), 'metadata'),
                ('repeated_frames', repeats[::-1], 'metadata'),
                ('repeated_frames', repeats[:-1], 'metadata'),
                ('repeated_frames', [float(repeats[0]), *repeats[1:]], 'metadata'),
                ('batch_indices', [*indices[:-1], indices[-2]], 'metadata'),
                ('batch_indices', [float(indices[0]), *indices[1:]], 'metadata'),
                ('batch_indices', indices[:-1], 'metadata'),
                ('loss', True, 'metadata')):
            with self.subTest(field=field, value=value), patch.dict(batch, {field: value}):
                with self.assertRaisesRegex(ValueError, error):
                    self.audit(rows, masks)

    def test_sealed_second_run_checks_repeated_order_and_source_labels(self):
        rows, masks = self.fixture(ineligible=(45,))
        prior = initial = 'a' * 64
        for row in rows:
            row['parameter_sha256_before'] = prior
            if row['online_updates']:
                prior = runner.checksum(row['frame'])
            row['parameter_sha256_after'] = prior
        rows[0]['initial_parameter_sha256'] = initial
        rows[-1]['final_parameter_sha256'] = prior

        def audit(job, case, observed, weight, *, profile, replay):
            self.assertEqual(job, self.job)
            self.assertFalse(profile)
            self.assertEqual(len(observed), len(case.hashes))
            runner.validate_tensors(observed, weight, job, frozen=False)
            self.audit(observed, masks, replay)
            return {'frames': len(observed)}

        with TemporaryDirectory() as directory:
            root = Path(directory)
            attempt = root / 'attempts' / ('a' * 32)
            gate_path = attempt / 'invocations' / ('b' * 32) / 'formal_gpu_gate.log'
            success = f'Formal GPU gate: PASS - {runner.GPU_UUID} is healthy and mapped exclusively as cuda:0\n'
            runner.write_atomic(root, gate_path, success.encode())
            gate = runner.receipt(root, gate_path)
            hashes = tuple(row['exogenous_hash'] for row in rows)
            case = FakeCase('S3', 42, SimpleNamespace(sim_frames=len(rows)), (), hashes)
            reference = {'reference_sha256': runner.checksum(list(hashes))}
            weight = {'seed': 42, 'tensor_sha256': initial}
            execute = Mock(side_effect=[rows, deepcopy(rows)])
            observed, accepted = runner.chunk(root, attempt, attempt, 'c' * 64, case, self.job[2],
                                              reference, weight, execute=execute, gate=gate, auditor=audit)
            self.assertEqual(execute.call_count, 2)
            self.assertEqual(observed, rows)
            path = runner.chunk_path(attempt, self.job).with_suffix('.replay.json')
            replay = runner.read_sealed(runner.check_receipt(root, accepted['replay'], path))['frames']
        self.audit(rows, masks, replay)
        for frame in (33, 34, 45, 107, 108):
            for field in ('fastsd_available_labels', 'fastsd_label_sha256'):
                self.assertEqual(replay[frame][field], rows[frame][field])
        for frame, field, value in ((45, 'fastsd_available_labels', 0), (34, 'fastsd_label_sha256', 'e' * 64)):
            with self.subTest(field=field), patch.dict(replay[frame], {field: value}):
                with self.assertRaisesRegex(ValueError, 'exact actor replay differs'):
                    self.audit(rows, masks, replay)
        batch = rows[54]['online_update']
        reordered = {field: batch[field].copy() for field in ('batch_frames', 'batch_indices')}
        for values in reordered.values():
            values[20], values[21] = values[21], values[20]
        reordered['repeated_frames'] = reordered['batch_frames'][batch['distinct_batch_count']:]
        with patch.dict(batch, reordered):
            self.audit(rows, masks)
            with self.assertRaisesRegex(ValueError, 'exact actor replay differs'):
                self.audit(rows, masks, replay)
        with patch.dict(rows[34]['action'], b=[[0]]):
            with self.assertRaisesRegex(ValueError, 'exact actor replay differs'):
                self.audit(rows, masks, replay)

    def test_original_onlinesd_rejects_repeats_even_with_matching_replay(self):
        rows, _ = self.fixture()
        job = ('S1', 42, PROFILE_METHODS[0])
        with self.assertRaisesRegex(ValueError, 'invalid actor replay batch or loss'):
            runner.validate_actor_replay(job, rows, runner.replay_evidence(rows))


class EvidenceTest(unittest.TestCase):
    def test_archive_enrichment_cannot_change_original_allocation(self):
        case = FakeCase('S3', 42, SimpleNamespace(sim_frames=1), (10,), ('a' * 64,))
        for method, source in (('C_trueDPP_b16', 'C_trueDPP_b16'),
                               ('HierAttn_hybrid_b16', 'Arch4_HierAttn_hybrid_b16')):
            job = ('S3', 42, method)
            raw = [{'method': source, 'arm': 'rf', 'action': {'b': [[1]], 'f_bs': [[1.0]]},
                    'candidate_count': 12}]
            provenance = {'job': ['rf', 42, source]}
            archive = SimpleNamespace(rows=Mock(return_value=(raw, provenance)))
            policy_row = dict(raw[0], method=method, scenario='S3', task_computation_s=[[0.25]])
            if method != source:
                policy_row['archive_method'] = source
            policy = SimpleNamespace(replay_archive=Mock(return_value=[policy_row]))
            with self.subTest(method=method), patch.object(runner, 'module', return_value=policy), \
                    patch.object(runner, 'validate_rows', return_value={}) as auditor:
                rows, lineage = runner.archived_trajectory(archive, case, job)
                auditor.assert_called_once_with(job, case, rows, historical=provenance)
                self.assertEqual(raw[0]['action'], rows[0]['action'])
                self.assertEqual(lineage['enriched_rows_sha256'], runner.checksum(rows))
                with patch.dict(policy_row, method='wrong'):
                    with self.assertRaisesRegex(ValueError, 'release or source identity'):
                        runner.archived_trajectory(archive, case, job)
                with patch.dict(policy_row, action={'b': [[1]], 'f_bs': [[2.0]]}):
                    with self.assertRaisesRegex(ValueError, 'altered original evidence'):
                        runner.archived_trajectory(archive, case, job)

    def test_profile_retries_contended_measurement_but_rejects_bad_hardware(self):
        plan = runner.plan_for('smoke', scenarios())
        step2 = runner.module('run_v2_physical_step2_benchmark')
        hardware = {'cuda_available': True, 'name': 'NVIDIA GeForce RTX 4090', 'uuid': runner.GPU_UUID[4:],
                    'expected_uuid': runner.GPU_UUID, 'visible_devices': runner.GPU_UUID, 'requested_device': 'cuda:0'}
        core = {'cpu': 7, 'online_siblings': [7, 27], 'quiet_threshold': .05}
        idle = {cpu: [0, 0, 0, 100, 0, 0, 0, 0] for cpu in core['online_siblings']}
        zero = {cpu: [0] * 8 for cpu in idle}
        quiet = step2.occupancy(zero, idle, core['online_siblings'])
        during = step2.occupancy(zero, {**idle, 7: [50, 0, 0, 50, 0, 0, 0, 0]},
                                 core['online_siblings'])
        gpu = [{'entries': ['90, python, 8']}]
        data = dict(hardware=hardware, core=core, pid=90, affinity=[7], gpu_initial=[],
                    gpu_by_method={name: {'before': [], 'after': gpu[0]['entries']} for name in PROFILE_METHODS},
                    method_cpu={name: {'occupancy': during, 'self_before': [0., 0.], 'self_after': [.5, 0.]}
                                for name in PROFILE_METHODS}, occupancy_during=during,
                    accounting={'clock_ticks_per_second': 100, 'self_before': [0., 0.], 'self_after': [.5, 0.],
                                'nvidia_smi_seconds': {name: {'before': 0., 'after': 0.}
                                                       for name in PROFILE_METHODS}})
        accepted = runner.profile_acceptance(plan, data, core, quiet, quiet, gpu)
        self.assertEqual(set(accepted), {'aggregate', *PROFILE_METHODS})
        self.assertEqual(accepted['aggregate']['estimated_unattributed_busy_fraction'], 0.)
        with self.assertRaisesRegex(runner.ProfileContention, 'unexpected GPU'):
            runner.profile_acceptance(plan, data, core, quiet, quiet, [{'entries': ['91, python, 8']}])
        with patch.dict(data['accounting'], self_after=[.45, 0.]):
            with self.assertRaisesRegex(runner.ProfileContention, 'strict 5%'):
                runner.profile_acceptance(plan, data, core, quiet, quiet, gpu)
        with patch.dict(hardware, cuda_available=1):
            with self.assertRaisesRegex(ValueError, 'pinned 4090'):
                runner.profile_acceptance(plan, data, core, quiet, quiet, gpu)

    def test_profile_projection_ignores_clocks_but_keeps_science(self):
        row = {'decision_ms': 1.0, 'cost_mean_seconds': 0.125, 'final_parameter_sha256': 'a' * 64,
               'task_computation_s': [[0.25]], 'task_delay_lower_s': [[1.0]],
               'task_delay_upper_s': [[12.5]], 'task_delay_resolutions': [{'birth_frame': 0}],
               'search_record': {'events': [{'seconds': 0.125, 'active_score': 2.0}]}}
        projected = runner.profile_projection(row, terminal_difference=True)
        self.assertEqual(projected, {'cost_mean_seconds': 0.125, 'task_computation_s': [[0.25]],
                                    'task_delay_lower_s': [[1.0]], 'task_delay_upper_s': [[12.5]],
                                    'task_delay_resolutions': [{'birth_frame': 0}],
                                    'search_record': {'events': [{'active_score': 2.0}]}})
        self.assertEqual(runner.profile_projection(row)['final_parameter_sha256'], 'a' * 64)
        profile_rows = [deepcopy(row) for _ in range(96)]
        full_rows = [deepcopy(row) for _ in range(512)]
        profile_rows[-1]['decision_ms'] = 90
        full_rows[95].pop('final_parameter_sha256')
        job = ('S1', 42, PROFILE_METHODS[0])
        self.assertEqual(runner.compare_profile(job, profile_rows, full_rows), 96)
        with self.assertRaisesRegex(ValueError, 'final_parameter_sha256'):
            runner.compare_profile(job, profile_rows, full_rows[:96])
        for field, changed in (('cost_mean_seconds', .5), ('task_delay_lower_s', [[1.25]]),
                               ('task_delay_upper_s', [[12.75]]), ('task_delay_resolutions', [])):
            with self.subTest(field=field), patch.dict(full_rows[0], {field: changed}):
                with self.assertRaisesRegex(ValueError, field):
                    runner.compare_profile(job, profile_rows, full_rows)

    def test_profile_prefix_compares_persisted_uninstrumented_science(self):
        uninstrumented = {
            'decision_ms': 7.0, 'scoring_ms': 3.0, 'training_ms': 1.0, 'frame_elapsed_ms': 10.0,
            'task_computation_s': [[0.25]], 'parameter_sha256_after': 'a' * 64,
            'online_update': {'batch_frames': [48, 49], 'loss': 0.25},
            'search_record': {'events': [{'seconds': 0.125, 'active_score': 2.0}]},
        }
        instrumented = deepcopy(uninstrumented)
        instrumented.update(decision_ms=8.0, scoring_ms=4.0, training_ms=2.0, frame_elapsed_ms=11.0,
                            dnn_forward_ms=None, bs_opt_ms=2.0, leo_opt_ms=1.0, other_ms=5.0)
        instrumented['search_record']['events'][0]['seconds'] = 0.25
        job = ('S1', 42, 'LDA_trueDPP')
        with TemporaryDirectory() as directory:
            root = Path(directory)
            science_path, profile_path = root / 'science.json', root / 'profile.json'
            full = [deepcopy(uninstrumented) for _ in range(97)]
            trial = [deepcopy(instrumented) for _ in range(96)]
            trial[-1]['final_parameter_sha256'] = 'a' * 64
            runner.seal(root, science_path, {'records': full})
            runner.seal(root, profile_path, {'records': trial})
            science = runner.read_sealed(science_path)['records']
            profile = runner.read_sealed(profile_path)['records']
        self.assertEqual(runner.compare_profile(job, profile, science), 96)
        for row, field, value in (
                (science[-2], 'final_parameter_sha256', 'b' * 64),
                (profile[-1], 'parameter_sha256_after', 'b' * 64),
                (profile[49]['online_update'], 'batch_frames', [49, 48]),
                (profile[0]['search_record']['events'][0], 'active_score', 2)):
            with self.subTest(field=field), patch.dict(row, {field: value}):
                with self.assertRaisesRegex(ValueError, field):
                    runner.compare_profile(job, profile, science)

    def test_native_profile_only_allows_an_unavailable_forward_split(self):
        native = {'decision_ms': 6.0, 'dnn_forward_ms': None, 'bs_opt_ms': 2.0,
                  'leo_opt_ms': 1.0, 'other_ms': 3.0}
        for method in ('LDA_trueDPP', 'LDA_G1'):
            runner.validate_profile_components(method, native, method)
            for field, value in (('bs_opt_ms', None), ('leo_opt_ms', True), ('other_ms', float('nan')),
                                 ('dnn_forward_ms', 'unavailable'), ('decision_ms', 7.0), ('other_ms', -3.0)):
                with self.subTest(method=method, field=field):
                    with self.assertRaisesRegex(ValueError, 'profile decision breakdown differs'):
                        runner.validate_profile_components(method, dict(native, **{field: value}), method)
            for field in runner.COMPONENT_TIMINGS:
                with self.subTest(method=method, missing=field):
                    with self.assertRaisesRegex(ValueError, 'profile decision breakdown differs'):
                        runner.validate_profile_components(method, {k: v for k, v in native.items() if k != field},
                                                           method)
        for method in (*PROFILE_METHODS[:4], 'LDA_trueDPP'):
            runner.validate_profile_components(method, dict(native, dnn_forward_ms=0.5, other_ms=2.5), method)
        for method in PROFILE_METHODS[:4]:
            with self.subTest(method=method):
                with self.assertRaisesRegex(ValueError, 'profile decision breakdown differs'):
                    runner.validate_profile_components(method, native, method)

    def test_no_fallback_audits_zero_scored_heuristic_and_boolean_counter(self):
        clean = {'fallback_selected': False, 'fallback_winner': None, 'fallback_score_tie': False,
                 'candidate_count': 1, 'search_record': {'used': 1, 'budget': 16}}
        runner.validate_fallback(clean, 'fixture')
        with self.assertRaisesRegex(ValueError, 'heuristic'):
            runner.validate_fallback(dict(clean, candidate_audit={'COB_G1': 0.0}), 'fixture')
        with self.assertRaisesRegex(ValueError, 'ledger'):
            runner.validate_fallback(dict(clean, search_record={'used': True, 'budget': 16}), 'fixture')

    def test_matched_seed_initial_tensor_and_frozen_transition(self):
        old, new = 'a' * 64, 'b' * 64
        job = ('S1', 42, PROFILE_METHODS[0])
        weight = {'seed': 42, 'tensor_sha256': old}
        rows = [{'initial_parameter_sha256': old, 'final_parameter_sha256': old,
                 'parameter_sha256_before': old, 'parameter_sha256_after': old, 'online_updates': 0}]
        runner.validate_tensors(rows, weight, job, frozen=True)
        with self.assertRaisesRegex(ValueError, 'frame-zero'):
            runner.validate_tensors(rows, dict(weight, seed=123), job, frozen=True)
        changed = [dict(rows[0], parameter_sha256_after=new, final_parameter_sha256=new, online_updates=1)]
        with self.assertRaisesRegex(ValueError, 'unauthorized update'):
            runner.validate_tensors(changed, weight, job, frozen=False)
        with self.assertRaisesRegex(ValueError, 'unauthorized update'):
            runner.validate_tensors(rows + changed, weight, job, frozen=True)
        runner.validate_tensors([rows[0], changed[0]], weight, job, frozen=False)
        with self.assertRaisesRegex(ValueError, 'unauthorized update'):
            runner.validate_tensors([rows[0], dict(rows[0], online_updates=1)], weight, job, frozen=False)

    def test_public_archive_manifest_pins_and_historical_native_width(self):
        base = runner.SOURCE / runner.OUTPUT_RELATIVE.parent
        paths = {'step2': base / 'step2_unified_and_pareto_5seed' / 'manifest.json',
                 'm2': base / 'milestone2_algo_upgrade_5seed' / 'manifest.json'}
        if not all(path.exists() for path in paths.values()):
            self.skipTest('published manifest files absent from isolated source checkout')
        self.assertEqual(runner.receipt(base, paths['step2'])['sha256'], runner.STEP2_SHA)
        self.assertEqual(runner.receipt(base, paths['m2'])['sha256'], runner.M2_SHA)
        step2 = json.loads(paths['step2'].read_bytes())
        m2 = runner.read_sealed(paths['m2'])
        self.assertEqual(m2['identity']['inputs_receipt']['sha256'],
                         step2['phase1']['recovery']['receipts']['evaluation_references']['sha256'])
        rf_native = next(item for item in step2['phase1']['chunks'] if item['job'] == ['rf', 42, 'LDA_G1'])
        self.assertGreater(rf_native['checks']['max_candidate_count'], 16)
        self.assertEqual(runner.archive_method('C_trueDPP_b16'), 'C_trueDPP_b16')

    def test_archive_loader_uses_published_attempt_and_actual_m2_phase_wrappers(self):
        step2 = runner.module('run_v2_physical_step2_benchmark')
        m2 = runner.module('run_v2_milestone2_upgrade')
        archives = runner.Archives.__new__(runner.Archives)
        archives.step2, archives.m2 = step2, m2

        def stored_seal(path, doc):
            path.write_bytes(json.dumps(dict(doc, checksum=runner.checksum(doc)), sort_keys=True).encode())

        with TemporaryDirectory() as temporary:
            project = Path(temporary)
            archives.roots = {'step2': project / step2.OUTPUT_RELATIVE, 'm2': project / m2.OUTPUT_RELATIVE}
            archives.receipts = {name: {} for name in archives.roots}
            for name, source, digest in (('step2', step2, runner.STEP2_SHA), ('m2', m2, runner.M2_SHA)):
                original = runner.SOURCE / source.OUTPUT_RELATIVE / 'manifest.json'
                if not original.is_file():
                    self.skipTest('bundled archive manifest headers unavailable')
                root = archives.roots[name]
                document = json.loads(original.read_bytes())
                identity_path = root / document['identity_receipt']['path']
                identity_path.parent.mkdir(parents=True)
                (root / 'manifest.json').write_bytes(original.read_bytes())
                stored_seal(identity_path, document['identity'])
                bound, attempt = archives.manifest(project, name, source, digest)
                self.assertEqual(attempt, identity_path.parent)
                self.assertEqual(attempt.name, bound['identity']['attempt'])
                self.assertEqual(runner.checksum(bound['identity']), bound['identity_sha256'])
                if name == 'step2':
                    self.assertEqual(bound['attempt'], f'attempts/{attempt.name}')
                    recovered = bound['phase1']['recovery']
                    self.assertNotEqual(recovered['attempt'], attempt.name)
                    self.assertEqual(bound['phase1']['attempt'], f'attempts/{recovered["attempt"]}')
                    self.assertEqual(bound['phase1']['identity_sha256'], recovered['identity_sha256'])
                else:
                    self.assertEqual(bound['attempt'], attempt.name)
                    archives.two_m2, archives.m2_attempt = bound, attempt
                    for phase in ('phase1', 'offline'):
                        launch = {point: next(receipt for path, receipt in bound['bound_receipts'].items()
                                              if path.endswith(f'/{phase}/{point}.json'))
                                  for point in ('request', 'response')}
                        wrapper = {'identity_sha256': bound['identity_sha256'], 'launch': launch,
                                   'result': bound[phase]}
                        phase_path = attempt / f'{phase}.json'
                        stored_seal(phase_path, wrapper)
                        self.assertEqual(runner.receipt(root, phase_path), bound[f'{phase}_receipt'])
                        self.assertEqual(archives.m2_phase(phase), bound[phase])
                        with patch.dict(bound, identity_sha256='a' * 64):
                            with self.assertRaisesRegex(ValueError, f'{phase} identity or sealed result'):
                                archives.m2_phase(phase)
                        with patch.dict(bound, **{phase: {}}):
                            with self.assertRaisesRegex(ValueError, f'{phase} identity or sealed result'):
                                archives.m2_phase(phase)

    def test_smoke_calls_publication_with_real_short_windows_and_exact_names(self):
        plan = runner.plan_for('smoke', scenarios())
        with TemporaryDirectory() as temporary:
            project = Path(temporary)
            _, formal = runner.stage_output('run', project)
            _, smoke = runner.stage_output('smoke', project)
            manifest = {'stage': 'smoke', 'identity': {'horizons': plan.horizons},
                        'formal_publication': False}

            def render(root, rows, profiles, metadata):
                self.assertEqual(root, smoke)
                self.assertEqual(metadata['stage'], 'smoke')
                self.assertEqual(metadata['identity']['horizons'], {'S1': 96, 'S2': 8, 'S3': 128})
                self.assertEqual(len(rows), 28)
                self.assertEqual({(job[0], len(rows[job])) for job in rows},
                                 {('S1', 96), ('S2', 8), ('S3', 128)})
                self.assertEqual(tuple(profiles), PROFILE_METHODS)
                artifacts = {}
                for name in CSV_ARTIFACTS:
                    path = root / name
                    runner.write_atomic(root, path, b'field\nvalue\n')
                    artifacts[name] = runner.receipt(root, path)
                return artifacts

            profile_rows = {method: [None] * 96 for method in PROFILE_METHODS}
            with patch.object(runner, 'module', return_value=SimpleNamespace(publish=render)):
                expected, artifacts = runner.publish(smoke, plan, manifest, {}, profile_rows,
                                                    lambda job: [None] * plan.horizons[job[0]])
            self.assertEqual(set(expected), set(CSV_ARTIFACTS))
            self.assertFalse((formal / 'manifest.json').exists())
            renamed = dict(artifacts)
            renamed['made_up.csv'] = renamed.pop(CSV_ARTIFACTS[-1])
            with self.assertRaisesRegex(ValueError, 'publication CSVs'):
                runner.verify_artifacts(smoke, renamed, renamed)

    def test_independent_gate_total_counts_include_historical_width(self):
        plan = runner.plan_for('run', scenarios())
        audits = {'score_replays': 128, 'frames': 128, 'max_candidates': 135, 'max_realized_leo_links': 10,
                  'fallback_selected_frames': 2, 'physical_violations': 0, 'exogenous_mismatches': 0,
                  'true_dpp_witnesses': 0, 'online_updates': 0}
        old = {runner.job_key(job): {'checks': audits} for job in plan.archived}
        new = {runner.job_key(job): {'checks': dict(audits, score_replays=plan.horizons[job[0]],
               frames=plan.horizons[job[0]], max_candidates=16, max_realized_leo_links=18,
               fallback_selected_frames=0)} for job in plan.jobs}
        profiles = {method: {'exact_prefix_frames': 96, 'decision_range': [64, 96],
                             'mean_below_threshold': method != PROFILE_METHODS[0]}
                    for method in plan.profile_methods}
        totals = runner.gate_totals(plan, new, old, profiles)
        self.assertEqual((totals['new_chunks'], totals['archived_controls']), (115, 25))
        self.assertEqual(totals['scenarios']['S3']['archived_max_candidates'], 135)
        self.assertEqual(totals['scenarios']['S3']['archived_fallback_selected_frames'], 50)
        self.assertEqual(totals['scenarios']['S1']['new_max_realized_leo_links'], 18)
        self.assertFalse(totals['all_profile_means_below_threshold'])


@unittest.skipUnless(NUMERIC and importlib.util.find_spec('main') is not None,
                     'numeric dependencies and production source required for raw row checks')
class RawValidatorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import numpy as np
        from analysis import run_v2_physical_v_sweep as step1
        from analysis import scale_3x10_trajectory as trajectory

        cls.make_hash = staticmethod(trajectory.hash_inputs)
        cls.rows = {}
        cls.cases = {}
        base = step1.case_config(.3, 3)
        _, hashes, workloads, tape = step1.prepare_case(base, 42, 3)
        for method in ('MTD', 'C_trueDPP_b16'):
            cfg = step1.policy_config(base, method)
            cls.cases[method] = FakeCase('S1', 42, cfg, workloads, hashes, tape)
            rows = trajectory.execute_trajectory('legacy', 42, method, cfg, workloads, legacy_tape=tape)
            for row, work in zip(rows, workloads, strict=True):
                action, channels = row['action'], row['channels']
                b, local = np.asarray(action['b']), np.asarray(action['l'])
                rates = np.where(b == 0, channels['R_sat_bps'], channels['R_bs_bps'])
                delays = np.where(b == 0, channels['T_prop_s'], 0.)
                tx = np.divide(work, rates, out=np.zeros_like(work), where=(local == 0) & (rates > 0))
                row.update(scenario='S1',
                           task_delay_penalty_s=np.full(work.shape, row['cost_mean_seconds']).tolist(),
                           task_transmission_s=np.where(local == 0, tx + delays, 0.).tolist(),
                           task_computation_s=np.where(local == 1, cfg.phi * work / cfg.f_max_UE, 0.).tolist())
            cls.rows[method] = rows

    def test_real_seed42_mtd_uses_linear_score_and_six_routes_with_one_mask(self):
        job = ('S1', 42, 'MTD')
        case, rows = self.cases['MTD'], deepcopy(self.rows['MTD'])
        checks = runner.validate_rows(job, case, rows)
        self.assertEqual([row['leo_users'] for row in rows], [6, 6, 6])
        self.assertEqual([row['candidate_count'] for row in rows], [1, 1, 1])
        self.assertEqual((checks['true_dpp_witnesses'], checks['physical_violations']), (0, 0))
        with patch.dict(rows[0], upper_objective_mode='true_dpp'):
            with self.assertRaisesRegex(ValueError, 'wrong upper objective'):
                runner.validate_rows(job, case, rows)

    def test_exact_legacy_frame_time_and_nonzero_raw_rate_for_both_routes(self):
        import math

        source = self.rows['MTD'][0]
        base_case = self.cases['MTD']
        for b, key in ((0, 'R_sat_bps'), (1, 'R_bs_bps')):
            i, j = next((i, j) for i, bs in enumerate(source['action']['b']) for j, route in enumerate(bs)
                        if route == b and source['action']['l'][i][j] == 0)
            for scenario in ('S1', 'S2'):
                for variant in ('exact', 'zero_rate', 'over_limit'):
                    with self.subTest(route=b, scenario=scenario, variant=variant):
                        row = deepcopy(source)
                        row['scenario'] = scenario
                        if b == 0:
                            row['channels']['T_prop_s'][i][j] = 0.
                        exact_rate = row['workload_bits'][i][j] / 5.
                        # Use an exactly representable 5-second ratio for the closed boundary.
                        if variant == 'exact':
                            while row['workload_bits'][i][j] / exact_rate > 5.:
                                exact_rate = math.nextafter(exact_rate, math.inf)
                            rate = exact_rate
                        elif variant == 'zero_rate':
                            rate = 0.
                        else:
                            rate = row['workload_bits'][i][j] / math.nextafter(5., math.inf)
                            while row['workload_bits'][i][j] / rate <= 5.:
                                rate = math.nextafter(rate, 0.)
                        row['channels'][key][i][j] = rate
                        row['task_transmission_s'][i][j] = row['workload_bits'][i][j] / rate if rate else 0.
                        row['exogenous_hash'] = self.make_hash(row)
                        case = FakeCase(scenario, 42, base_case.cfg, base_case.workloads[:1],
                                        (row['exogenous_hash'],))
                        if variant == 'exact':
                            runner.validate_rows((scenario, 42, 'MTD'), case, [row])
                        else:
                            with self.assertRaisesRegex(ValueError, 'raw route unavailable'):
                                runner.validate_rows((scenario, 42, 'MTD'), case, [row])

    def test_all_five_adaptive_modes_and_s3_frozen_controls_in_real_validator(self):
        from datetime import datetime, timedelta, timezone
        import numpy as np
        from core.env import SAGINEnvironment

        base_case = self.cases['C_trueDPP_b16']
        old, new = 'a' * 64, 'b' * 64
        for scenario, methods in (('S1', PROFILE_METHODS[:2]), ('S2', PROFILE_METHODS[:2]),
                                  ('S3', RF_METHODS[2:])):
            for method in methods:
                with self.subTest(scenario=scenario, method=method):
                    rows = deepcopy(self.rows['C_trueDPP_b16'])
                    fast = scenario == 'S3'
                    for frame, row in enumerate(rows):
                        update = int(frame == 2 and not fast)
                        row['search_record'] = {'used': row['candidate_count'], 'budget': 16}
                        row.update(scenario=scenario, method=method, compute_device='cuda:0',
                                   parameter_sha256_before=old, parameter_sha256_after=new if update else old,
                                   online_adaptation_enabled=True, replay_size=0 if fast else frame + 1,
                                   online_updates=update, online_updates_shared=update,
                                   online_update_frame=bool(update), training_ms=.05 if update else 0.,
                                   online_update=({'batch_frames': [1, 0], 'corrected_batch_count': 0, 'loss': .1}
                                                  if update else None))
                        row.update(dnn_forward_ms=0., bs_opt_ms=0., leo_opt_ms=0., other_ms=row['decision_ms'],
                                   frame_elapsed_ms=row['decision_ms'] + row['training_ms'])
                        if fast:
                            row.update(arm='rf', pass_available=False, reference_relay_tx_power_w=10.,
                                       relay_tx_power_w=1., rf_timestamp=(datetime(2026, 12, 5, tzinfo=timezone.utc)
                                                                        + timedelta(seconds=5 * frame)).isoformat())
                            channels = row['channels']
                            channels['T_bs_prop_s'] = [[0.] * 10 for _ in range(3)]
                            work = base_case.workloads[frame]
                            sat_ok = SAGINEnvironment._platform_task_fits(
                                SimpleNamespace(cfg=base_case.cfg), work, np.asarray(channels['R_sat_bps']),
                                np.asarray(channels['T_prop_s']))
                            row['eligible_sat_mask'] = ((np.asarray(row['action']['l']) == 0)
                                                        & (work > 0) & sat_ok).tolist()
                            row['search_record']['successful_moves'] = 0
                            row.update(fastsd_available_labels=0, fastsd_label_sha256=None)
                        row['exogenous_hash'] = self.make_hash(row)
                    rows[0]['initial_parameter_sha256'] = old
                    rows[-1]['final_parameter_sha256'] = old if fast else new
                    case = FakeCase(scenario, 42, base_case.cfg, base_case.workloads,
                                    tuple(row['exogenous_hash'] for row in rows),
                                    pass_mask=(False,) * len(rows) if fast else None)
                    weight = {'seed': 42, 'tensor_sha256': old}
                    job = (scenario, 42, method)
                    replay = runner.replay_evidence(deepcopy(rows), fast=fast)
                    check = runner.validate_rows(job, case, rows, weight, profile=not fast, replay=replay)
                    self.assertEqual((check['online_updates'], check['true_dpp_witnesses']), (0 if fast else 1, 3))
                    with self.assertRaisesRegex(ValueError, 'missing exact actor replay'):
                        runner.validate_rows(job, case, rows, weight)
                    wrong_batch = {'batch_frames': [0, 1], 'corrected_batch_count': 0, 'loss': .1}
                    with patch.dict(rows[-1], online_update=wrong_batch):
                        with self.assertRaisesRegex(ValueError, 'exact actor replay differs'):
                            runner.validate_rows(job, case, rows, weight, replay=replay)
                    with patch.dict(rows[-1], parameter_sha256_before=new):
                        with self.assertRaisesRegex(ValueError, 'tensor transition'):
                            runner.validate_rows(job, case, rows, weight, replay=runner.replay_evidence(rows, fast=fast))
                    if fast:
                        frozen_method = RF_METHODS[0]
                        frozen_rows = [dict(row, method=frozen_method) for row in rows]
                        frozen_job = scenario, 42, frozen_method
                        runner.validate_rows(frozen_job, case, frozen_rows, weight)
                        with patch.dict(frozen_rows[-1], online_updates=1, online_update_frame=True):
                            with self.assertRaisesRegex(ValueError, 'unauthorized online training'):
                                runner.validate_rows(frozen_job, case, frozen_rows, weight)
                        channels = dict(frozen_rows[0]['channels'])
                        channels.pop('T_bs_prop_s')
                        with patch.dict(frozen_rows[0], channels=channels):
                            digest = self.make_hash(frozen_rows[0])
                            with patch.dict(frozen_rows[0], exogenous_hash=digest), \
                                    patch.object(case, 'hashes', (digest, *case.hashes[1:])):
                                with self.assertRaisesRegex(ValueError, 'source channel changed'):
                                    runner.validate_rows(frozen_job, case, frozen_rows, weight)
                    with patch.dict(rows[-1], scoring_ms=rows[-1]['decision_ms'] + 1.):
                        with self.assertRaisesRegex(ValueError, 'overlapping timings'):
                            runner.validate_rows(job, case, rows, weight, replay=replay)

    def test_native_profile_has_independent_component_and_raw_clock_checks(self):
        rows = deepcopy(self.rows['C_trueDPP_b16'])
        case = self.cases['C_trueDPP_b16']
        job = ('S1', 42, 'LDA_trueDPP')
        for row in rows:
            row['search_record'] = {'used': row['candidate_count'], 'budget': 16}
            row.update(method=job[2], compute_device='cuda:0', dnn_forward_ms=None,
                       bs_opt_ms=0.0, leo_opt_ms=0.0, other_ms=row['decision_ms'])
        self.assertEqual(runner.validate_rows(job, case, rows, profile=True)['frames'], 3)
        with patch.dict(rows[0], other_ms=rows[0]['decision_ms'] + 1.0):
            with self.assertRaisesRegex(ValueError, 'profile decision breakdown'):
                runner.validate_rows(job, case, rows, profile=True)
        with patch.dict(rows[0], frame_elapsed_ms=rows[0]['decision_ms'] / 2.0):
            with self.assertRaisesRegex(ValueError, 'overlapping timings'):
                runner.validate_rows(job, case, rows, profile=True)


if __name__ == '__main__':
    unittest.main()
