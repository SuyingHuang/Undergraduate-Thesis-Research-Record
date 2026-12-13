"""Audit Phase 3D replay on short, archive-free CPU trajectories."""

from contextlib import closing
from copy import deepcopy
from dataclasses import replace
import math
import random
import unittest
from unittest.mock import patch

import numpy as np
import torch

from analysis import phase3b_model as quota_model
from analysis import phase3c_inputs as historical
from analysis import phase3d_inputs as inputs
from analysis import phase3d_policy as policy
from analysis import phase3d_rank as rank
from analysis import phase3d_replay as replay
from analysis import phase3d_run as runner
from analysis import phase3d_states as states
from analysis.phase1_candidate_search import pressure_bits
from analysis.phase3b_replay import PRIORITY_FIELDS
from analysis.phase3c_states import _prepared_context
from analysis.run_search_ablation import state_summary
from analysis.run_v2_milestone3_realistic import canonical
from analysis.run_v2_physical_step2_benchmark import first_difference, scientific_projection
from analysis.scale_3x10_topk_decoder import TopKDecoder
from core.agents.lda_agent import LDAAgent
from core.models.v2_actors import make_actor


SCENARIO, REPLICATE = 'A4', 0
C0, C3 = inputs.C[0], inputs.C[3]
N5, N9 = inputs.HEAD


class Phase3dReplayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(random.setstate, random.getstate())
        cls.addClassCleanup(np.random.set_state, np.random.get_state())
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        binding = historical.binding(REPLICATE)
        cls.channel_seed = binding['channel_seed']
        cls.mothers = {}
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(binding['model_seed'])
            actor = make_actor('HierAttn').cpu().eval()
            head = quota_model.QuotaHead().cpu().eval()
            cls.actor_hash = states.actor_hash(actor.state_dict())
            cls.head_hash = quota_model.head_hash(head)
            for method in (C0, C3, N5, N9):
                neural = method in inputs.HEAD
                case = historical.case_for(SCENARIO, REPLICATE, frames=65 if neural else 5)
                case.cfg.dnn_device = 'cpu'
                snapshots = {} if neural else None
                rows = policy.trajectory(case, method, actor if neural else None, cls.channel_seed,
                                         head=head if neural else None, snapshots=snapshots)
                for row in rows:
                    row.update(binding, load_scenario=SCENARIO)
                cls.mothers[method] = case, canonical(rows), snapshots

    def _frames(self, method, *, rows=None, case=None):
        original_case, original_rows, _ = self.mothers[method]
        return states.iter_states((SCENARIO, REPLICATE, method),
                                  original_rows if rows is None else rows,
                                  original_case if case is None else case, self.channel_seed)

    def _check_branch(self, branch, state):
        self.assertEqual(canonical(branch), branch)
        path, search = branch['path'], branch['search']
        self.assertEqual(path, search['candidate_path'])
        self.assertTrue(1 <= branch['used'] <= 16)
        self.assertEqual(branch['used'], len(path))
        self.assertEqual(len({tuple(map(tuple, item['b'])) for item in path}), len(path))
        self.assertEqual(branch['used'], sum(event['new'] for event in search['events']))
        self.assertEqual(branch['solve_count'], sum(event['new'] > 0 for event in search['events']))
        self.assertGreaterEqual(branch['seconds'], 0.)
        self.assertEqual(set(branch['action']), {'l', 'b', 'f_bs', 'f_sat'})
        np.testing.assert_array_equal(branch['action']['l'], state['action']['l'])
        self.assertIn((branch['action']['b'], branch['score']),
                      [(item['b'], item['active_score']) for item in path])

    def _check_mother(self, branch, row, state):
        self._check_branch(branch, state)
        self.assertEqual(branch['action'], row['action'])
        self.assertEqual(branch['score'], row['active_score'])
        self.assertEqual(branch['used'], row['candidate_count'])
        self.assertIsNone(first_difference(branch['search'], scientific_projection(row['search_record'])))

    def _check_first_batch(self, branch, expected_masks, topk):
        path = branch['path']
        self.assertEqual(branch['first_masks'], expected_masks)
        self.assertEqual([item['b'] for item in path[:len(expected_masks)]], expected_masks)
        self.assertTrue(all(topk.is_legal(item['b']) for item in path))
        self.assertEqual(branch['first_score'], min(item['active_score'] for item in path[:len(expected_masks)]))
        target = branch['target_mask']
        self.assertEqual(path[expected_masks.index(target)]['active_score'], branch['target_score'])
        self.assertEqual(topk.optional_count(target), branch['k'])
        np.testing.assert_array_equal((topk.optional & (np.asarray(target) == 0)).sum(axis=1), branch['q'])
        self.assertEqual(branch['target_selected'], int(branch['action']['b'] == target))

    @staticmethod
    def _topk(row, state):
        eligible = np.asarray(row['eligible_sat_mask'], dtype=bool)
        forced = np.asarray(row['forced_sat_mask'], dtype=bool)
        local, work = state['action']['l'], state['work']
        return TopKDecoder(row['quota']['logits'], local, work,
                           bs_ok=~forced, sat_ok=eligible | (local == 1) | (work == 0))

    def test_cf1_teacher_mothers_and_each_branch_charge_their_own_path(self):
        calculate = LDAAgent.calculate_objective
        visits = []

        def observe(agent, env, workload, local, ground, *args, **kwargs):
            score, details = calculate(agent, env, workload, local, ground, *args, **kwargs)
            visits.append(dict(b=ground.astype(int).tolist(), active_score=float(score)))
            return score, details

        for mother in (C0, C3):
            _, rows, snapshots = self.mothers[mother]
            self.assertIsNone(snapshots)
            saved = deepcopy(rows)
            for row, state in zip(rows, self._frames(mother), strict=True):
                with self.subTest(mother=mother, frame=row['frame']):
                    branch = replay.teacher(row, state, mother, mother=True)
                    self._check_mother(branch, row, state)
                    if row['frame'] != 4:
                        continue
                    alternatives = [method for method in inputs.C if method != mother]
                    for method in (*alternatives, mother):
                        visits.clear()
                        with patch.object(LDAAgent, 'calculate_objective', observe):
                            alternative = replay.teacher(row, state, method, mother=method == mother)
                        self._check_branch(alternative, state)
                        self.assertEqual(alternative['path'], visits, method)
            self.assertEqual(rows, saved)
            self.assertEqual(state_summary(state['env'])['hash'], rows[-1]['after_state_hash'])

    def test_cf2_neural_mothers_snapshots_and_target_only_first_batch_changes(self):
        for mother, methods in ((N5, inputs.N[2:6]), (N9, inputs.N[6:])):
            case, rows, snapshots = self.mothers[mother]
            self.assertEqual(set(snapshots), {0, 64})
            self.assertEqual([row['frame'] for row in rows if row['online_update_frame']], [63])
            self.assertEqual(states.actor_hash(snapshots[0]['actor']), self.actor_hash)
            self.assertNotEqual(states.actor_hash(snapshots[64]['actor']), self.actor_hash)
            self.assertIs(states.snapshot_at(snapshots, rows[:64], 64), snapshots[64])
            committed = np.zeros(3, dtype=int)
            demands = []
            for row, state in zip(rows, self._frames(mother), strict=True):
                frame = row['frame']
                self.assertEqual(states.boundary(frame), 0 if frame < 64 else 64)
                self.assertEqual((row['head_before'], row['head_after']), (self.head_hash,) * 2)
                np.testing.assert_array_equal(state['committed_leo'], committed)
                committed += row['leo_users_by_bs']
                demands.append(np.where(state['action']['l'] == 0, state['work'], 0.).sum(axis=1))
                np.testing.assert_array_equal(state['rolling'], np.mean(demands[-8:], axis=0))
                if frame not in (0, 63, 64):
                    continue
                with self.subTest(mother=mother, frame=frame):
                    snapshot = states.snapshot_at(snapshots, rows, frame)
                    self.assertEqual(states.verify_outputs(row, snapshot, state=state['state']), 'cpu')
                    self.assertEqual(state['env'].frame_count, frame)
                    self.assertIsNotNone(state['env']._sat_frame_plan)
                    np.testing.assert_array_equal(state['work'], case.workloads[frame])
                    for value, name in zip(state['rates'], ('R_bs', 'R_sat', 'T_prop'), strict=True):
                        np.testing.assert_array_equal(value, case.legacy_tape[frame][name])
                    optional = self._topk(row, state).optional
                    np.testing.assert_array_equal(state['optional'], optional)
                    np.testing.assert_array_equal(state['n'], optional.sum(axis=1))
                    np.testing.assert_array_equal(state['y'], (optional & (state['action']['b'] == 0)).sum(axis=1))
                    base = replay.neural(row, state, mother, mother=True)
                    self._check_mother(base, row, state)
                    for field in ('k', 'mu', 'q', 'target_mask'):
                        self.assertEqual(base[field], row['quota'][field])
                    if frame == 64:
                        self._check_allocations(row, state, methods, base)
            self.assertEqual(state_summary(state['env'])['hash'], rows[-1]['after_state_hash'])

    def _check_allocations(self, row, state, methods, base):
        topk = self._topk(row, state)
        k = row['quota']['k']
        global_mask = topk.prefix(k)
        prefixes = [mask.tolist() for mask in quota_model.candidate_batch(topk, k)]
        slot = prefixes.index(global_mask.tolist())
        pressure = np.asarray(pressure_bits(state['env'], state['work'], state['action']['l']))
        means = (None, [k / 3.] * 3, (k * pressure / pressure.sum()).tolist(), row['quota']['mu'])
        for method, mu in zip(methods, means, strict=True):
            with self.subTest(branch=method):
                branch = base if method == row['method'] else replay.neural(row, state, method)
                self._check_branch(branch, state)
                self.assertEqual(branch['k'], k)
                self.assertEqual(branch['mu'], mu)
                if mu is None:
                    q = (topk.optional & (global_mask == 0)).sum(axis=1)
                    target = global_mask
                else:
                    q = quota_model.allocate(k, mu, topk, row['quota']['logits'])
                    target = quota_model.station_mask(topk, q)
                self.assertEqual(branch['q'], q.tolist())
                self.assertEqual(branch['target_mask'], target.tolist())
                expected = prefixes.copy()
                expected[slot] = target.tolist()
                self._check_first_batch(branch, expected, topk)
                for field in PRIORITY_FIELDS:
                    self.assertEqual(branch['search'][field], row['search_record'][field])

    def test_ideal_override_keeps_quota_and_does_not_write_back(self):
        case, rows, snapshots = self.mothers[N9]
        row = deepcopy(rows[0])
        saved = deepcopy(row)
        with closing(self._frames(N9)) as frames:
            state = next(frames)
            env = state['env']
            context = _prepared_context(env)
            arrays = deepcopy({key: value for key, value in state.items() if key not in ('env', 'state')})
            tensor = state['state'].clone()
            mother = replay.neural(row, state, N9, mother=True)
            target = np.asarray(mother['target_mask'])
            swaps = [mask for _, _, mask in rank.within(target, state['optional'])]
            self.assertTrue(swaps, 'fixture needs a distinct legal mask with the same station quotas')
            scores = rank.score(state, [target, *swaps])
            score, ideal_mask = min(zip(scores[1:], swaps, strict=True), key=lambda item: item[0])
            override = ideal_mask.copy()
            ideal = replay.neural(row, state, N9, override_mask=override)
            self._check_branch(ideal, state)
            self.assertEqual((ideal['k'], ideal['q']), (mother['k'], mother['q']))
            self.assertEqual(ideal['target_mask'], ideal_mask.tolist())
            np.testing.assert_allclose([mother['target_score'], ideal['target_score']],
                                       [scores[0], score], rtol=1e-12, atol=1e-12)
            expected = mother['first_masks'].copy()
            expected[expected.index(mother['target_mask'])] = ideal_mask.tolist()
            self._check_first_batch(ideal, expected, self._topk(row, state))

            ideal['action']['b'][0][0] ^= 1
            ideal['target_mask'][0][0] ^= 1
            self.assertEqual(row, saved)
            np.testing.assert_array_equal(override, ideal_mask)
            np.testing.assert_array_equal(case.workloads[0], saved['workload_bits'])
            for field, tape_key in (('R_bs_bps', 'R_bs'), ('R_sat_bps', 'R_sat'), ('T_prop_s', 'T_prop')):
                np.testing.assert_array_equal(case.legacy_tape[0][tape_key], saved['channels'][field])
            np.testing.assert_equal({key: state[key] for key in arrays}, arrays)
            torch.testing.assert_close(state['state'], tensor, rtol=0, atol=0)
            self.assertEqual(_prepared_context(env), context)
            self._check_mother(replay.neural(row, state, N9, mother=True), row, state)
            self.assertIs(states.snapshot_at(snapshots, rows, 0), snapshots[0])
            self.assertEqual(state_summary(next(frames)['env'])['hash'], row['after_state_hash'])

    def test_rejects_bad_frame_identity_inputs_scores_and_state(self):
        case, rows, _ = self.mothers[C3]
        row = rows[0]
        edits = dict(method=C0, load_scenario='A0', replicate_id=1, channel_seed=self.channel_seed + 1,
                     frame=1, state_hash='0' * 64)
        for field, value in edits.items():
            with self.subTest(field=field), self.assertRaises(ValueError):
                next(self._frames(C3, rows=[dict(row, **{field: value})]))
        for field in ('workload_bits', 'channels', 'active_score'):
            bad = deepcopy(row)
            if field == 'active_score':
                bad[field] = math.nextafter(bad[field], math.inf)
                for item in bad['search_record']['candidate_path']:
                    if item['b'] == bad['action']['b']:
                        item[field] = bad[field]
            else:
                matrix = bad[field] if field == 'workload_bits' else bad[field]['R_sat_bps']
                matrix[0][0] += 1.
            with self.subTest(field=field), self.assertRaises(ValueError):
                next(self._frames(C3, rows=[bad]))
        workloads = case.workloads.copy()
        workloads[0, 0, 0] += 1.
        with self.assertRaises(ValueError):
            next(self._frames(C3, case=replace(case, workloads=workloads)))
        with closing(self._frames(C3)) as frames:
            env = next(frames)['env']
            env.Q_bs[0, 0] += 1.
            with self.assertRaises(ValueError):
                next(frames)
            self.assertEqual(env.frame_count, 0)

    def test_rejects_mother_action_and_path_tampering(self):
        for method, apply in ((C3, replay.teacher), (N9, replay.neural)):
            _, rows, _ = self.mothers[method]
            with closing(self._frames(method)) as frames:
                state = next(frames)
                for field in ('action', 'path'):
                    row = deepcopy(rows[0])
                    if field == 'action':
                        frequency = row['action']['f_bs'][0]
                        frequency[0] = math.nextafter(frequency[0], math.inf)
                    else:
                        row['search_record']['candidate_path'].reverse()
                    with self.subTest(method=method, field=field), self.assertRaises(ValueError):
                        apply(row, state, method, mother=True)
                self.assertEqual(state_summary(state['env'])['hash'], rows[0]['state_hash'])

    def test_rejects_snapshot_tensor_tampering_and_future_snapshot(self):
        _, rows, snapshots = self.mothers[N9]
        for role in ('actor', 'head'):
            with self.subTest(role=role):
                tensor_map = deepcopy(snapshots[64][role])
                next(iter(tensor_map.values())).view(-1)[0] += 1.
                damaged = {**snapshots, 64: {**snapshots[64], role: tensor_map}}
                with self.assertRaises(ValueError):
                    states.snapshot_at(damaged, rows, 64)
        with self.assertRaises(ValueError):
            states.snapshot_at({**snapshots, 0: snapshots[64]}, rows, 63)

    def test_load_job_rejects_receipt_for_another_mother(self):
        case, _, _ = self.mothers[C0]
        job = (SCENARIO, REPLICATE, C0)
        wrong_path = inputs.chunk(SCENARIO, REPLICATE, C3).relative_to(inputs.OUT).as_posix()
        key = '/'.join(map(str, job))
        science = {'chunks': {key: dict(path=wrong_path, bytes=1, sha256='0' * 64)}}
        frozen = dict(jobs=[list(job)], bindings=[historical.binding(REPLICATE)], identity='0' * 64,
                      hashes={key.rsplit('/', 1)[0]: '0' * 64})
        with patch.multiple(runner, _protocol=lambda _: frozen, _science=lambda *_: science,
                            _case=lambda *_: case):
            with self.assertRaisesRegex(ValueError, 'receipt path'):
                runner.load_job(job, science, snapshots=True)


if __name__ == '__main__':
    unittest.main()
