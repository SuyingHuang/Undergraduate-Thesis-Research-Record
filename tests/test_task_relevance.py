from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import torch

from analysis import run_energy_queue_pilot as pilot
from analysis import run_task_relevance as study
from analysis.task_relevance import EligibilityActor, EligibilityAgent, append_eligibility
from analysis.run_task_relevance import (check_centered_scores, paired_summary,
                                        validate_online_pairing)
from analysis.run_task_input_oracle import enumerate_joint_actions, score_actions
from config import SystemConfig
from core.agents.baselines import HeuristicAgent
from core.env import SAGINEnvironment
from core.models.tcopq import check_local_feasibility, generate_candidates
from utils.old_bs import old_bs_service
from utils.reproducibility import set_seed


CASE = (30007, 42, 'full_with_mask')


def small_config():
    cfg = SystemConfig()
    cfg.I, cfg.J, cfg.hidden_dim = 1, 3, 16
    cfg.dnn_device = 'cpu'
    cfg.relevance_arm = 'gated_with_mask'
    cfg._update_bandwidth_params()
    return cfg


class TaskRelevanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_local_nuisance_is_invariant_but_next_frame_is_active(self):
        cfg = small_config()
        set_seed(42, use_cuda=False)
        actor = EligibilityActor(cfg, 'gated_with_mask').eval()
        raw = np.arange(20, dtype=np.float32)[None, :] / 10
        active = np.array([[[0, 1, 1]]])
        changed = raw.copy()
        changed[:, [0, 11, 14, 17]] += 3.0
        original_input = torch.from_numpy(append_eligibility(raw, active))
        changed_input = torch.from_numpy(append_eligibility(changed, active))
        torch.testing.assert_close(actor(original_input), actor(changed_input), rtol=0, atol=0)
        prepared = actor.prepare_input(original_input)
        torch.testing.assert_close(prepared[:, 3:11], original_input[:, 3:11])
        active[:, :, 0] = 1
        next_original = torch.from_numpy(append_eligibility(raw, active))
        next_changed = torch.from_numpy(append_eligibility(changed, active))
        self.assertFalse(torch.allclose(actor(next_original), actor(next_changed)))

    def test_initial_parameters_are_matched_between_arms(self):
        cfg = small_config()
        set_seed(42, use_cuda=False)
        full = EligibilityActor(cfg, 'full_with_mask')
        set_seed(42, use_cuda=False)
        gated = EligibilityActor(cfg, 'gated_with_mask')
        for name, weights in full.state_dict().items():
            torch.testing.assert_close(weights, gated.state_dict()[name], rtol=0, atol=0)

    def test_replay_keeps_historical_mask_after_user_becomes_active(self):
        cfg = small_config()
        cfg.batch_size = 1
        cfg.memory_capacity = 4
        agent = EligibilityAgent(cfg)
        raw = torch.arange(20, dtype=torch.float32)[None, :]
        original_active = np.array([[False, True, True]])
        for _ in range(4):
            agent.current_active = original_active.copy()
            agent.store_experience(raw, np.ones((1, 3)), original_active)
        saved = torch.from_numpy(agent.memories[0][0][0])[None, :]
        agent.current_active = np.ones((1, 3), dtype=bool)
        replay = agent._augment_inference(None, (saved,))[0]
        torch.testing.assert_close(replay[0, -3:], torch.tensor([0., 1., 1.]))
        inference = agent._augment_inference(None, (raw,))[0]
        torch.testing.assert_close(inference[0, -3:], torch.ones(3))
        agent.train(0)
        self.assertEqual(len(agent.loss_history), 1)
        self.assertTrue(np.isfinite(agent.loss_history[0][1]))

    def test_oracle_ranking_with_local_users_old_backlog(self):
        cfg = small_config()
        np.random.seed(42)
        env = SAGINEnvironment(cfg)
        env.Q_bs[:] = [[2e6, 1e6, 0]]
        env.L_BS_left_prev_vec = env.Q_bs.copy()
        env.E_BS[:] = 200
        _, _, env.T_BS_left_prev = old_bs_service(
            cfg, env.L_BS_left_prev_vec, env.E_BS)
        env.sat_ledger = [np.array([[1e6, 2e6, 0]])]
        r_bs, r_sat, prop = env.generate_channel_states()
        env.prepare_frame()
        workload = np.array([[2e6, 9e6, 12e6]])
        local = check_local_feasibility(workload, np.full_like(workload, cfg.f_max_UE), cfg)
        actions, _ = enumerate_joint_actions(local)
        evaluator = HeuristicAgent(cfg)
        _, scores, _ = score_actions(evaluator, env, workload, r_bs, r_sat, prop, local, actions)
        changed = workload.copy()
        changed[0, 0] = 4e6
        altered_bs, altered_sat = r_bs.copy(), r_sat.copy()
        altered_bs[0, 0] *= 0.7
        altered_sat[0, 0] *= 1.3
        _, changed_scores, _ = score_actions(
            evaluator, env, changed, altered_bs, altered_sat, prop, local, actions)
        self.assertLess(check_centered_scores(scores, changed_scores), 1e-8)
        self.assertGreater(float(np.max(np.abs(scores - changed_scores))), 1e-6)

    def test_changing_unused_output_does_not_change_candidates(self):
        local = np.array([1, 0, 0])
        probabilities = np.array([0.5, 0.7, 0.4])
        before = generate_candidates(probabilities, 0.5, local)
        probabilities[0] = 0.99
        after = generate_candidates(probabilities, 0.5, local)
        np.testing.assert_array_equal(np.asarray(before), np.asarray(after))

    def test_unused_outputs_cannot_reorder_tied_active_candidates(self):
        probabilities = np.array([1.0, 0.1, 0.0, 1.0, 0.5, 0.9, 0.5, 0.9, 0.5, 0.1])
        local = np.array([1, 0, 1, 1, 1, 0, 0, 0, 1, 0])
        changed = probabilities.copy()
        changed[local == 1] = [0.595, 0.494, 0.802, 0.28, 0.77]
        before = generate_candidates(probabilities, 0.5, local)
        after = generate_candidates(changed, 0.5, local)
        np.testing.assert_array_equal(np.asarray(before), np.asarray(after))

    def test_intervals_use_environment_averages(self):
        rows = [{'environment_seed': environment, 'policy_seed': policy,
                 'arm': arm, 'cost': float(environment if arm == 'gated_with_mask' else 0)}
                for environment in (1, 3) for policy in (42, 123)
                for arm in ('full_with_mask', 'gated_with_mask')]
        differences, summaries = paired_summary(rows, [1, 3], [42, 123], ['cost'])
        self.assertEqual(len(differences), 2)
        self.assertEqual(summaries[0]['environment_count'], 2)
        self.assertEqual(summaries[0]['mean_difference'], 2.0)

    def test_pairing_checks_all_policy_seeds_and_rejects_duplicate_runs(self):
        rows = [{'environment_seed': 30001, 'policy_seed': policy,
                 'arm': arm, 'workload_hash': 'workload', 'channel_hash': 'channel'}
                for policy in (42, 123)
                for arm in ('full_with_mask', 'gated_with_mask')]
        validate_online_pairing(rows, [30001], [42, 123])
        changed = [dict(row) for row in rows]
        for row in changed:
            if row['policy_seed'] == 123:
                row['channel_hash'] = 'different-pool'
        with self.assertRaisesRegex(RuntimeError, 'channel_hash'):
            validate_online_pairing(changed, [30001], [42, 123])
        duplicated = [rows[0], rows[0], rows[2], rows[3]]
        with self.assertRaisesRegex(RuntimeError, 'duplicate'):
            validate_online_pairing(duplicated, [30001], [42, 123])

    def test_specification_initializes_only_new_or_empty_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            requested = {'example': 'specification'}
            for name in ('new', 'empty'):
                output = root / name
                if name == 'empty':
                    output.mkdir()
                path = output / 'specification.json'
                self.assertEqual(pilot.ensure_specification(path, requested), requested)
                self.assertEqual(json.loads(path.read_text()), requested)

    def test_missing_specification_with_existing_content_aborts_before_preflight(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            parent, output = root / 'parent', root / 'output'
            parent.mkdir()
            output.mkdir()
            (parent / 'manifest.json').write_text(json.dumps(
                {'status': 'complete', 'source_hashes': {}}))
            artifact = output / 'old-result.npz'
            artifact.write_bytes(b'preserve this artifact')
            with mock.patch.object(pilot, 'PARENT', parent), \
                    mock.patch.object(pilot, 'OUTPUT', output), \
                    mock.patch.object(pilot, 'preflight') as preflight:
                with self.assertRaisesRegex(ValueError, 'use a new directory'):
                    pilot.main()
            preflight.assert_not_called()
            self.assertEqual(artifact.read_bytes(), b'preserve this artifact')
            self.assertEqual(list(output.iterdir()), [artifact])
            self.assertFalse((output / 'specification.json').exists())

    def test_energy_diagnostics_reject_nonfinite_results(self):
        zero = np.zeros((2, 3))
        huge = np.full((2, 3), np.finfo(float).max)
        cases = ((np.full((2, 3), np.nan), zero, zero, zero, 'accounting'),
                 (np.full((2, 3), np.inf), zero, zero, zero, 'accounting'),
                 (huge, huge, zero, zero, 'accounting'),
                 (zero, zero, zero, np.full((2, 3), np.nan), 'recurrence'),
                 (zero, zero, zero, np.full((2, 3), np.inf), 'recurrence'),
                 (zero, zero, zero, np.vstack((huge[0], -huge[0])), 'recurrence'))
        for old, new, total, queue, error in cases:
            with self.subTest(error=error, old=old[0, 0], queue=queue[0, 0]):
                with self.assertRaisesRegex(RuntimeError, error):
                    pilot.energy_diagnostics(old, new, total, queue, 'case')
        self.assertEqual(pilot.energy_diagnostics(zero, zero, zero, zero, 'case'),
                         (0.0, 0.0, 0.0))

    def test_matching_specification_is_preserved_on_resume(self):
        with tempfile.TemporaryDirectory() as temporary:
            parent = Path(temporary) / 'parent'
            output = Path(temporary) / 'output'
            parent.mkdir()
            output.mkdir()
            manifest = {'status': 'complete', 'source_hashes': {}}
            (parent / 'manifest.json').write_text(json.dumps(manifest))
            with mock.patch.object(pilot, 'PARENT', parent):
                requested = pilot.build_specification(manifest)
            existing = dict(requested, created_at='old-created-at',
                            pilot_script_sha256='old-script',
                            execution_workers=1, purpose='old purpose')
            path = output / 'specification.json'
            path.write_text(json.dumps(existing, indent=2))
            before = path.read_bytes()
            with mock.patch.object(pilot, 'PARENT', parent), \
                    mock.patch.object(pilot, 'OUTPUT', output), \
                    mock.patch.object(pilot, 'preflight',
                                      side_effect=RuntimeError('stop-after-spec')):
                with self.assertRaisesRegex(RuntimeError, 'stop-after-spec'):
                    pilot.main()
            self.assertEqual(path.read_bytes(), before)

    def test_mismatched_specification_aborts_before_any_write(self):
        with tempfile.TemporaryDirectory() as temporary:
            parent = Path(temporary) / 'parent'
            output = Path(temporary) / 'output'
            parent.mkdir()
            output.mkdir()
            manifest = {'status': 'complete', 'source_hashes': {}}
            (parent / 'manifest.json').write_text(json.dumps(manifest))
            with mock.patch.object(pilot, 'PARENT', parent):
                requested = pilot.build_specification(manifest)
            path = output / 'specification.json'
            path.write_text(json.dumps(dict(requested, frames=8192), indent=2))
            before = path.read_bytes()
            with mock.patch.object(pilot, 'PARENT', parent), \
                    mock.patch.object(pilot, 'OUTPUT', output), \
                    mock.patch.object(pilot, 'preflight',
                                      side_effect=AssertionError('must-not-run')):
                with self.assertRaisesRegex(ValueError, 'frames'):
                    pilot.main()
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual([item.name for item in output.iterdir()],
                             ['specification.json'])


class EnergyPilotCacheTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.directory = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.saved = self.directory / f'{pilot.stem(CASE)}.json'
        stack.enter_context(mock.patch.object(pilot.sys, 'path', pilot.sys.path.copy()))
        stack.enter_context(mock.patch.object(study, 'set_seed'))
        self.simulation = stack.enter_context(mock.patch.object(
            study, 'run_simulation', side_effect=self.simulate))

    def simulate(self, cfg, *args, **kwargs):
        self.assertEqual(cfg.dnn_device, 'cuda:0')
        frames = cfg.sim_frames
        loss = np.zeros((2, 2)) if frames > 8 else np.array([])
        history = dict.fromkeys(
            ('Cost', 'Q_total', 'Q_bs', 'Q_sat', 'delta_t',
             'candidate_baseline_selected'), np.zeros(frames))
        history.update(dict.fromkeys(
            ('energy_actual_by_bs', 'energy_queue_by_bs', 'bs_residual_by_bs',
             'energy_old_bs_by_bs', 'energy_new_bs_by_bs', 'old_bs_occupied_by_bs',
             'service_old_bs_by_bs', 'service_new_bs_by_bs'), np.zeros((frames, 3))))
        history.update(Loss=loss, decision_counts_by_bs=np.zeros((frames, 3, 3)))
        env = SimpleNamespace(history=history)
        agent = SimpleNamespace(device=cfg.dnn_device, loss_history=loss,
                                delta_t=0.5, channel_hash=hashlib.sha256())
        return env, agent

    def run_case(self, frames=8, case=CASE):
        return pilot.run_case(case, frames, 'budgeted', self.directory)

    def assert_rebuilds_and_reuses(self, frames=8):
        self.simulation.reset_mock()
        row = self.run_case(frames)
        self.simulation.assert_called_once()
        self.assertEqual(row['device'], 'cuda:0')
        self.assertEqual(row, json.loads(self.saved.read_text()))
        self.assertEqual(self.run_case(frames), row)
        self.simulation.assert_called_once()

    def test_complete_cache_reuses_legacy_horizons_and_update_records(self):
        for frames in (8, 2048, 8192):
            with self.subTest(frames=frames):
                row = self.run_case(frames)
                self.assertEqual(row['online_update_count'], 0 if frames == 8 else 2)
                before = self.saved.read_bytes()
                self.simulation.reset_mock()
                self.assertEqual(self.run_case(frames), row)
                self.assertEqual(self.saved.read_bytes(), before)
                self.simulation.assert_not_called()

    def test_wrong_horizon_rebuilds(self):
        self.run_case()
        self.assert_rebuilds_and_reuses(frames=16)

    def test_stale_or_incomplete_metadata_rebuilds(self):
        row = self.run_case()
        for changed in ({'device': 'cpu'}, {'environment_seed': 30012},
                        {'online_update_count': 1}, {'online_update_count': '0'},
                        {'device': None}, {'cost': None}):
            with self.subTest(changed=changed):
                stale = dict(row, **changed)
                for key, value in changed.items():
                    if value is None:
                        del stale[key]
                self.saved.write_text(json.dumps(stale))
                self.assert_rebuilds_and_reuses()
        self.saved.write_text('{')
        self.assert_rebuilds_and_reuses()

    def test_invalid_report_values_rebuild(self):
        row = self.run_case()
        for key in pilot.REPORT_FIELDS:
            for value in (None, '1', True, float('nan'), float('inf'),
                          float('-inf'), 10 ** 400):
                with self.subTest(key=key, value=value):
                    self.saved.write_text(json.dumps(dict(row, **{key: value})))
                    self.assert_rebuilds_and_reuses()

    def test_invalid_energy_arrays_rebuild_only_affected_case_and_reuse(self):
        self.run_case()
        other = (30012, 42, CASE[2])
        self.run_case(case=other)
        other_files = {path: path.read_bytes()
                       for path in self.directory.glob(f'{pilot.stem(other)}.*')}
        fields = (('.npz', 'energy_actual_by_bs'), ('.npz', 'energy_queue_by_bs'),
                  ('.mechanism.npz', 'energy_old_bs_by_bs'),
                  ('.mechanism.npz', 'energy_new_bs_by_bs'))
        for suffix, key in fields:
            for value in (float('nan'), float('inf'), float('-inf'), 1 + 2j, '1', True):
                with self.subTest(key=key, value=value):
                    path = self.saved.with_suffix(suffix)
                    with np.load(path, allow_pickle=False) as data:
                        arrays = {name: data[name] for name in data.files}
                    arrays[key] = np.full((8, 3), value)
                    np.savez_compressed(path, **arrays)
                    self.assert_rebuilds_and_reuses()
                    self.assertEqual({path: path.read_bytes() for path in other_files},
                                     other_files)
                    self.run_case(case=other)
                    self.simulation.assert_called_once()

    def test_wrong_base_station_shapes_rebuild(self):
        frames = 8
        self.run_case(frames)
        fields = (('.npz', ('energy_actual_by_bs', 'energy_queue_by_bs',
                            'bs_residual_by_bs')),
                  ('.mechanism.npz', pilot.MECHANISM_FIELDS))
        for suffix, keys in fields:
            for key in keys:
                for shape in ((frames,), (frames, 2), (frames, 3, 1)):
                    with self.subTest(key=key, shape=shape):
                        path = self.saved.with_suffix(suffix)
                        with np.load(path, allow_pickle=False) as data:
                            arrays = {name: data[name] for name in data.files}
                        arrays[key] = np.zeros(shape)
                        np.savez_compressed(path, **arrays)
                        self.assert_rebuilds_and_reuses(frames)
        for key, shapes in (('decision_counts_by_bs',
                             ((frames, 3), (frames, 2, 3), (frames, 3, 2))),
                            ('Q_bs', ((frames, 3),))):
            for shape in shapes:
                with self.subTest(key=key, shape=shape):
                    path = self.saved.with_suffix('.npz')
                    with np.load(path, allow_pickle=False) as data:
                        arrays = {name: data[name] for name in data.files}
                    arrays[key] = np.zeros(shape)
                    np.savez_compressed(path, **arrays)
                    self.assert_rebuilds_and_reuses(frames)

    def test_each_required_array_and_empty_archive_rebuilds(self):
        self.run_case()
        for suffix in ('.npz', '.mechanism.npz'):
            path = self.saved.with_suffix(suffix)
            with np.load(path, allow_pickle=False) as data:
                arrays = {key: data[key] for key in data.files}
            for missing in (*arrays, None):
                with self.subTest(suffix=suffix, missing=missing):
                    np.savez_compressed(path, **{
                        key: value for key, value in arrays.items()
                        if missing is not None and key != missing})
                    self.assert_rebuilds_and_reuses()

    def test_wrong_array_lengths_rebuild(self):
        self.run_case()
        for suffix, key, wrong in (('.npz', 'Cost', np.zeros(7)),
                                   ('.npz', 'Loss', np.array(0)),
                                   ('.mechanism.npz', 'energy_old_bs_by_bs', np.zeros((7, 3)))):
            with self.subTest(key=key):
                path = self.saved.with_suffix(suffix)
                with np.load(path, allow_pickle=False) as data:
                    arrays = {name: data[name] for name in data.files}
                np.savez_compressed(path, **dict(arrays, **{key: wrong}))
                self.assert_rebuilds_and_reuses()

    def test_missing_or_corrupt_archive_rebuilds(self):
        self.run_case()
        mechanism = self.saved.with_suffix('.mechanism.npz')
        mechanism.unlink()
        self.assert_rebuilds_and_reuses()
        mechanism.write_bytes(b'corrupt archive')
        self.assert_rebuilds_and_reuses()

    def test_interrupted_rebuild_leaves_no_completion_marker(self):
        self.run_case()
        other = (30012, 42, CASE[2])
        self.run_case(case=other)
        other_files = {path: path.read_bytes()
                       for path in self.directory.glob(f'{pilot.stem(other)}.*')}
        mechanism = self.saved.with_suffix('.mechanism.npz')
        np.savez_compressed(mechanism)
        with mock.patch.object(study, 'save_seed_bank', side_effect=OSError('interrupted')):
            with self.assertRaisesRegex(OSError, 'interrupted'):
                self.run_case()
        self.assertFalse(self.saved.exists())
        with np.load(mechanism, allow_pickle=False) as data:
            self.assertIn('energy_old_bs_by_bs', data.files)
        self.assert_rebuilds_and_reuses()
        self.assertEqual({path: path.read_bytes() for path in other_files}, other_files)


if __name__ == '__main__':
    unittest.main()
