"""Audit Phase 3C counterfactuals on historical CPU development prefixes."""

from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import math
import unittest
from unittest.mock import patch

import numpy as np
import torch

from analysis import p0_experiment as p0
from analysis import phase3a_inputs as historical
from analysis import phase3b_model as quota_model
from analysis import phase3b_train
from analysis import phase3c_inputs as inputs
from analysis import phase3c_policy as policy
from analysis import phase3c_replay as replay
from analysis import phase3c_run as runner
from analysis import phase3c_states as states
from analysis.run_search_ablation import state_summary
from analysis.scale_3x10_topk_decoder import TopKDecoder
from analysis.v2_hybrid_search import HybridSearchDecoder
from analysis.v2_milestone2_offline import model_signature
from core.models.dnn_model import get_input_vector


SCENARIO, REPLICATE = 'A0', 0
MOTHERS = {'CF1': 'Station_K0_SD', 'CF2': 'Station_QSum'}
ACTION_FIELDS = ('b', 'l', 'f_bs', 'f_sat')
CHANNEL_FIELDS = ('R_bs', 'R_sat', 'T_prop')


class Phase3cReplayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        cls.addClassCleanup(np.random.set_state, np.random.get_state())
        torch.set_num_threads(1)
        cls.binding = historical.binding(REPLICATE)
        cls.channel_seed = cls.binding['channel_seed']
        seed = cls.binding['model_seed']
        cls.weight = policy.weights()[seed]
        cls.mothers = {}
        with torch.random.fork_rng(devices=[]):
            cls.actor = p0.bound_model(p0.M2, cls.weight).eval()
            cls.head = phase3b_train.load_head(seed).eval()
            for group, length in (('CF1', 73), ('CF2', 65)):
                job = (SCENARIO, REPLICATE, MOTHERS[group])
                case = historical.case_for(*job[:2], frames=length)
                case.cfg.dnn_device = 'cpu'
                snapshots = {}
                rows = policy.trajectory(case, job[2], cls.actor, cls.channel_seed,
                                         head=cls.head, snapshots=snapshots)
                for row in rows:
                    row.update(cls.binding, load_scenario=SCENARIO)
                cls.mothers[group] = job, case, rows, snapshots

    def _frames(self, group, *, rows=None, case=None):
        job, original_case, original_rows, _ = self.mothers[group]
        return states.iter_states(job, original_rows if rows is None else rows,
                                  original_case if case is None else case, self.channel_seed)

    def _read_snapshot(self, snapshot):
        self.assertEqual(set(snapshot), {'actor', 'head'})
        actor, head = deepcopy(self.actor), deepcopy(self.head)
        for module, key in ((actor, 'actor'), (head, 'head')):
            self.assertTrue(all(tensor.device.type == 'cpu' for tensor in snapshot[key].values()))
            module.load_state_dict(snapshot[key], strict=True)
        return actor, head

    def _check_snapshot(self, snapshots, rows, frame, key):
        snapshot = states.snapshot_at(snapshots, rows, frame)
        actor, head = self._read_snapshot(snapshot)
        row, suffix = (rows[-1], 'after') if frame == 512 else (rows[frame], 'before')
        self.assertEqual(model_signature(actor)['tensor_sha256'], row[f'parameter_sha256_{suffix}'])
        self.assertEqual(quota_model.head_hash(head), row[f'head_{suffix}'])
        for role in ('actor', 'head'):
            for name, tensor in snapshot[role].items():
                torch.testing.assert_close(tensor, snapshots[key][role][name], rtol=0, atol=0)

    def test_snapshot_boundaries_capture_independent_predecision_weights(self):
        for frame in range(513):
            with self.subTest(boundary=frame):
                self.assertEqual(states.boundary(frame), 0 if frame < 64 else frame - frame % 8)
        for group, expected in (('CF1', {0, 64, 72}), ('CF2', {0, 64})):
            _, _, rows, snapshots = self.mothers[group]
            self.assertEqual(set(snapshots), expected)
            self.assertEqual(rows[0]['parameter_sha256_before'], self.weight['tensor_sha256'])
            self.assertEqual(rows[0]['head_before'], quota_model.head_hash(self.head))
            for frame in sorted({0, 63, 64, 71, 72}.intersection(range(len(rows)))):
                with self.subTest(group=group, frame=frame):
                    self._check_snapshot(snapshots, rows, frame, 0 if frame < 64 else frame - frame % 8)
            for old, new in zip(sorted(expected), sorted(expected)[1:]):
                for role in ('actor', 'head'):
                    for name, tensor in snapshots[old][role].items():
                        self.assertNotEqual(tensor.data_ptr(), snapshots[new][role][name].data_ptr())
            for frame in sorted(expected - {0}):
                previous, current = rows[frame - 1:frame + 1]
                self.assertNotEqual(previous['parameter_sha256_before'], current['parameter_sha256_before'])
                self.assertEqual(previous['parameter_sha256_after'], current['parameter_sha256_before'])
                self.assertEqual(previous['head_after'], current['head_before'])
                self.assertEqual(previous['head_before'] != current['head_before'], group == 'CF1')

    def test_snapshot_terminal_uses_last_post_update_hashes(self):
        _, _, rows, snapshots = self.mothers['CF1']
        # Move a real update to the terminal frame to exercise indexing without a full run.
        terminal = [dict(rows[0], frame=frame) for frame in range(511)]
        terminal.append(dict(rows[63], frame=511))
        checkpoints = {key: snapshots[0] for key in (0, *range(64, 512, 8))}
        checkpoints[512] = snapshots[64]
        self._check_snapshot(checkpoints, terminal, 512, 512)

    def test_snapshot_rejects_tampered_and_future_weights(self):
        _, _, rows, snapshots = self.mothers['CF1']
        for role in ('actor', 'head'):
            with self.subTest(role=role, change='tensor'):
                corrupt = deepcopy(snapshots[64][role])
                next(iter(corrupt.values())).view(-1)[0] += 1
                bad = dict(snapshots)
                bad[64] = dict(snapshots[64], **{role: corrupt})
                with self.assertRaises(ValueError):
                    states.snapshot_at(bad, rows, 64)
            with self.subTest(role=role, change='future update'):
                bad = dict(snapshots)
                bad[64] = dict(snapshots[64], **{role: snapshots[72][role]})
                with self.assertRaises(ValueError):
                    states.snapshot_at(bad, rows, 71)

    def test_reconstructs_prepared_state_and_mother_commits(self):
        _, case, rows, _ = self.mothers['CF1']
        before = deepcopy(rows)
        committed = np.zeros(3, dtype=int)
        demands, seen = [], []
        for frame_state, row in zip(self._frames('CF1'), rows, strict=True):
            t, env = frame_state['frame'], frame_state['env']
            self.assertEqual((t, env.frame_count), (row['frame'], row['frame']))
            self.assertIsNotNone(env._sat_frame_plan)
            self.assertEqual(state_summary(env)['hash'], row['state_hash'])
            work, rates, action = (frame_state[key] for key in ('work', 'rates', 'action'))
            np.testing.assert_array_equal(work, case.workloads[t])
            self.assertFalse(np.shares_memory(work, case.workloads[t]))
            for rate, key in zip(rates, CHANNEL_FIELDS, strict=True):
                expected = case.legacy_tape[t][key]
                np.testing.assert_array_equal(rate, expected)
                self.assertFalse(np.shares_memory(rate, expected))
            self.assertEqual(set(action), set(ACTION_FIELDS))
            for key in ACTION_FIELDS:
                self.assertIsInstance(action[key], np.ndarray)
                np.testing.assert_array_equal(action[key], row['action'][key])
            expected_state = get_input_vector(work, env.Q_bs, env.Q_sat, env.E_BS, env.T_BS_left_prev,
                                              *rates[:2], T_prop=rates[2], tau=env.cfg.tau)[:1]
            state = frame_state['state']
            self.assertEqual((state.shape, state.device.type, state.dtype), ((1, 186), 'cpu', torch.float32))
            torch.testing.assert_close(state, expected_state, rtol=0, atol=0)
            local, b = action['l'], action['b']
            eligible = np.asarray(row['eligible_sat_mask'], dtype=bool)
            optional = eligible & ~np.asarray(row['forced_sat_mask'], dtype=bool)
            np.testing.assert_array_equal(frame_state['optional'], optional)
            np.testing.assert_array_equal(frame_state['n'], optional.sum(axis=1))
            np.testing.assert_array_equal(frame_state['y'], (optional & (b == 0)).sum(axis=1))
            np.testing.assert_array_equal(frame_state['committed_leo'], committed)
            np.testing.assert_array_equal(committed, row['search_record']['committed_leo_users_by_bs'])
            committed += ((b == 0) & (local == 0) & (work > 0)).sum(axis=1)
            demands.append(np.where(local == 0, work, 0.).sum(axis=1))
            np.testing.assert_array_equal(frame_state['rolling'], np.mean(demands[-8:], axis=0))
            seen.append(t)
        self.assertEqual(seen, list(range(len(rows))))
        self.assertEqual(env.frame_count, len(rows))
        self.assertEqual(state_summary(env)['hash'], rows[-1]['after_state_hash'])
        self.assertEqual(rows, before)

    def test_yielded_arrays_cannot_pollute_commit_or_next_frame(self):
        _, _, rows, _ = self.mothers['CF1']
        before = deepcopy(rows[0])
        iterator = self._frames('CF1')
        first = next(iterator)
        with torch.inference_mode():
            first['state'].fill_(99)
        first['optional'][:] = ~first['optional']
        for key in ('work', 'n', 'y', 'committed_leo', 'rolling'):
            first[key].fill(99)
        for value in (*first['rates'], *first['action'].values()):
            value.fill(0)
        following = next(iterator)
        self.assertEqual(state_summary(following['env'])['hash'], rows[1]['state_hash'])
        np.testing.assert_array_equal(following['committed_leo'], before['leo_users_by_bs'])
        self.assertEqual(rows[0], before)
        iterator.close()

    def test_rejects_environment_mutation_before_commit(self):
        _, _, rows, _ = self.mothers['CF1']
        iterator = self._frames('CF1')
        next(iterator)
        env = next(iterator)['env']
        self.assertEqual(state_summary(env)['hash'], rows[0]['after_state_hash'])
        env.Q_bs[0, 0] += 1.
        with self.assertRaises(ValueError):
            next(iterator)
        self.assertEqual(env.frame_count, 1)

    def test_rejects_tampered_inputs_and_commit_hash(self):
        _, case, rows, _ = self.mothers['CF1']
        for key in ('workload_bits', 'channels'):
            with self.subTest(field=key):
                bad = deepcopy(rows)
                altered = bad[0][key] if key == 'workload_bits' else bad[0][key]['R_sat_bps']
                altered[0][0] += 1.
                with self.assertRaises(ValueError):
                    next(self._frames('CF1', rows=bad))
        corrupt = case.workloads.copy()
        corrupt[0, 0, 0] += 1.
        with self.assertRaises(ValueError):
            next(self._frames('CF1', case=replace(case, workloads=corrupt)))
        bad = [*rows[:-1], dict(rows[-1], after_state_hash='0' * 64)]
        with self.assertRaises(ValueError):
            for _ in self._frames('CF1', rows=bad):
                pass

    def test_load_job_rejects_another_jobs_chunk_receipt(self):
        job, case, _, _ = self.mothers['CF1']
        other = self.mothers['CF2'][0]
        key = '/'.join(map(str, job))
        other_path = inputs.chunk(*other).relative_to(inputs.OUT).as_posix()
        science = {'chunks': {key: dict(path=other_path, bytes=1, sha256='0' * 64)}}
        seed = self.binding['model_seed']
        frozen = dict(jobs=[list(job)], bindings=[self.binding], identity='0' * 64,
                      weights={seed: self.weight}, heads={seed: {'head_sha256': quota_model.head_hash(self.head)}},
                      hashes={key.rsplit('/', 1)[0]: '0' * 64})
        with patch.multiple(runner, _protocol=lambda _: frozen, _science=lambda *_: science,
                            _case=lambda *_: case):
            with self.assertRaisesRegex(ValueError, 'receipt path'):
                runner.load_job(job, science, snapshots=True)

    @staticmethod
    def _distribution(head, sites, n):
        counts = torch.arange(11)
        raw = head(sites)[0]
        probs = raw.masked_fill(counts > torch.as_tensor(n)[:, None], -torch.inf).softmax(dim=-1)
        return probs.numpy(), (probs * counts).sum(dim=-1).tolist()

    def _alternatives(self, group, row, frame_state, snapshot):
        actor, current_head = self._read_snapshot(snapshot)
        state, n = frame_state['state'], frame_state['n']
        with torch.inference_mode():
            logits, forecast = actor(state)
            live = actor.cross_site(actor.site_encoder(state).mean(dim=2))
            anchor = self.actor.cross_site(self.actor.site_encoder(state).mean(dim=2))
            probs, current_mu = self._distribution(current_head, live, n)
            _, live_mu = self._distribution(self.head, live, n)
            _, anchor_mu = self._distribution(self.head, anchor, n)
        quota = row['quota']
        digest = sha256(live.contiguous().numpy().tobytes()).hexdigest()
        self.assertEqual(quota['live_site_sha256'], digest)
        self.assertEqual(quota['site_sha256'], digest)
        self.assertEqual(quota['head_sha256'], row['head_before'])
        np.testing.assert_array_equal(logits[0].numpy(), quota['logits'])
        np.testing.assert_array_equal(probs, quota['probs'])
        self.assertEqual(current_mu, quota['mu'])
        self.assertEqual(forecast.item(), row['search_record']['forecast_total_leo'])
        self.assertEqual(n.tolist(), quota['n'])
        if frame_state['frame'] < 64:
            self.assertEqual(live_mu, anchor_mu)
            self.assertEqual(current_mu, live_mu)
        else:
            self.assertNotEqual(live_mu, anchor_mu)
            self.assertEqual(current_mu == live_mu, group == 'CF2')
        return dict(live_initial_mu=live_mu, anchor_initial_mu=anchor_mu)

    def _check_neighbors(self, result, topk, search, first_size):
        decoder = HybridSearchDecoder(topk, search['forecast_total_leo'], budget=16)
        priority = [search[key] for key in ('station_order', 'priority_add_by_bs', 'priority_drop_by_bs')]
        path = result['path']
        keys = [np.asarray(entry['b'], dtype=np.int8).tobytes() for entry in path]
        first = min(range(first_size), key=lambda i: (path[i]['active_score'], keys[i]))
        incumbent = path[first]
        offset, solves, swaps_first = first_size, 1, False
        while proposals := decoder.neighbor_batch(np.asarray(incumbent['b']), *priority,
                                                   scored=keys[:offset], swaps_first=swaps_first):
            batch = path[offset:offset + len(proposals)]
            self.assertEqual([(item['b'], item['move']) for item in batch],
                             [(mask.tolist(), move) for mask, move in proposals])
            for item in batch:
                accepted = item['active_score'] < incumbent['active_score']
                self.assertEqual(item['accepted_move'], accepted)
                if accepted:
                    incumbent = item
                    swaps_first = item['move'] == 'flip'
            offset += len(batch)
            solves += 1
        self.assertEqual(offset, result['used'])
        self.assertEqual(solves, result['solve_count'])
        self.assertEqual(incumbent['b'], result['action']['b'])

    def _check_sample(self, group, sample, row, frame_state, alternatives):
        quota, search = row['quota'], row['search_record']
        work, local = frame_state['work'], frame_state['action']['l']
        eligible = np.asarray(row['eligible_sat_mask'], dtype=bool)
        forced = np.asarray(row['forced_sat_mask'], dtype=bool)
        topk = TopKDecoder(quota['logits'], local, work, bs_ok=~forced,
                           sat_ok=eligible | (local == 1) | (work == 0))
        self.assertEqual(list(topk.ranking), search['ranked_optional_flat_indices'])
        live, anchor = (alternatives[key] for key in ('live_initial_mu', 'anchor_initial_mu'))
        capacity = len(topk.ranking)
        k0 = min(capacity, max(0, round(search['forecast_total_leo']) - int(forced.sum())))
        self.assertEqual(quota['k0'], k0)
        if group == 'CF1':
            expected = ((k0, quota['mu']), (k0, live), (k0, anchor), (k0, [k0 / 3.] * 3))
        else:
            kl = min(capacity, max(0, round(sum(live))))
            ka = min(capacity, max(0, round(sum(anchor))))
            expected = ((kl, live), (kl, anchor), (ka, live), (ka, anchor))
        self.assertEqual(sample['mother_exact'], 1)
        self.assertEqual(sample['threshold_crossed'], len({k >= 7 for k, _ in expected}) == 2)
        self.assertTrue(math.isfinite(sample['analysis_seconds']))
        self.assertGreaterEqual(sample['analysis_seconds'], 0.)
        mother = sample['A']
        self.assertEqual((mother['k'], mother['q']), (quota['k'], quota['q']))
        self.assertEqual(mother['action'], row['action'])
        self.assertEqual(mother['score'], row['active_score'])
        self.assertEqual(mother['first_score'], search['initial_G1'])
        self.assertEqual(mother['path'], search['candidate_path'])
        self.assertEqual(mother['used'], row['candidate_count'])
        self.assertEqual(mother['solve_count'], len(search['evaluated_batches']))
        used = 0
        for branch, (k, mu) in zip('ABCD', expected, strict=True):
            with self.subTest(branch=branch):
                result = sample[branch]
                self.assertEqual(result['k'], k)
                np.testing.assert_array_equal(result['mu'], mu)
                q = quota_model.allocate(k, mu, topk, quota['logits'])
                np.testing.assert_array_equal(result['q'], q)
                self.assertEqual(int(q.sum()), k)
                target = quota_model.station_mask(topk, q).tolist()
                first = [mask.tolist() for mask in quota_model.candidate_batch(topk, k, q)]
                self.assertEqual(result['first_masks'], first)
                masks = [entry['b'] for entry in result['path']]
                scores = [entry['active_score'] for entry in result['path']]
                self.assertEqual(masks[:len(first)], first)
                self.assertEqual(result['used'], len(masks))
                self.assertTrue(1 <= len(first) <= len(masks) <= 16)
                self.assertEqual(len({tuple(map(tuple, mask)) for mask in masks}), len(masks))
                self.assertTrue(all(topk.is_legal(mask) for mask in masks))
                self.assertTrue(all(map(math.isfinite, scores)))
                self.assertEqual(result['first_score'], min(scores[:len(first)]))
                self.assertEqual(result['score'], min(scores))
                action = result['action']
                self.assertEqual(set(action), set(ACTION_FIELDS))
                self.assertEqual(action['l'], row['action']['l'])
                self.assertEqual(scores[masks.index(action['b'])], result['score'])
                self.assertEqual(result['target_selected'], action['b'] == target)
                self._check_neighbors(result, topk, search, len(first))
                self.assertTrue(math.isfinite(result['seconds']))
                self.assertGreaterEqual(result['seconds'], 0.)
                used += result['used']
        self.assertEqual(sample['analysis_evaluations'], used)

    def test_cf1_and_cf2_rebuild_mothers_and_search_without_writeback(self):
        for group, selected in (('CF1', {0, 63, 64, 72}), ('CF2', {0, 64})):
            _, _, rows, snapshots = self.mothers[group]
            before = deepcopy(rows)
            for frame_state in self._frames(group):
                t, env = frame_state['frame'], frame_state['env']
                if t not in selected:
                    continue
                with self.subTest(group=group, frame=t):
                    row = rows[t]
                    snapshot = states.snapshot_at(snapshots, rows, t)
                    alternatives = self._alternatives(group, row, frame_state, snapshot)
                    preserved = deepcopy(alternatives)
                    arrays = {key: deepcopy(value) for key, value in frame_state.items() if key != 'env'}
                    sample = replay.sample(group, row, frame_state, alternatives)
                    self._check_sample(group, sample, row, frame_state, preserved)
                    sample['A']['action']['b'][0][0] ^= 1
                    sample['A']['path'][0]['b'][0][0] ^= 1
                    self.assertEqual(row, before[t])
                    self.assertEqual(alternatives, preserved)
                    torch.testing.assert_close(frame_state['state'], arrays.pop('state'), rtol=0, atol=0)
                    np.testing.assert_equal({key: frame_state[key] for key in arrays}, arrays)
                    self.assertEqual(env.frame_count, t)
                    self.assertEqual(state_summary(env)['hash'], row['state_hash'])
            self.assertEqual(rows, before)
            self.assertEqual(env.frame_count, len(rows))
            self.assertEqual(state_summary(env)['hash'], rows[-1]['after_state_hash'])

    def test_counterfactual_rejects_tampered_mother_path(self):
        group = 'CF1'
        _, _, rows, snapshots = self.mothers[group]
        iterator = self._frames(group)
        frame_state = next(iterator)
        alternatives = self._alternatives(group, rows[0], frame_state, snapshots[0])
        for change in ('score', 'order'):
            with self.subTest(change=change):
                row = deepcopy(rows[0])
                search = row['search_record']
                path = search['candidate_path']
                if change == 'score':
                    candidate = next(entry for entry in reversed(path) if not entry['accepted_move'])
                    candidate['active_score'] = math.nextafter(candidate['active_score'], math.inf)
                else:
                    path[0], path[1] = path[1], path[0]
                with self.assertRaises(ValueError):
                    replay.sample(group, row, frame_state, alternatives)
                self.assertEqual(state_summary(frame_state['env'])['hash'], rows[0]['state_hash'])
        iterator.close()


if __name__ == '__main__':
    unittest.main()
