"""Phase 3C policy contracts on short CPU prefixes of historical Phase 3B data."""

from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from analysis import p0_experiment as p0
from analysis import phase3b_inputs as historical
from analysis import phase3b_model as quota_model
from analysis import phase3b_policy as previous
from analysis import phase3b_train as train
from analysis import phase3c_inputs as inputs
from analysis import phase3c_policy as policy
from analysis import phase3c_verify as verifier
from analysis import run_v2_milestone3_realistic as m3
from analysis.phase3c_online import sites_of
from analysis.run_v2_physical_step2_benchmark import first_difference, scientific_projection
from analysis.scale_3x10_topk_decoder import TopKDecoder


METHODS = (
    'Baseline', 'MultiScale', 'Global_QSum', 'Gated_DropDuplicate', 'C_trueDPP_b16',
    'Global_K4', 'Station_K4', 'Uniform_K0', 'Station_K0', 'Station_K0_SD',
    'Station_K0_Anchor', 'Station_K0_AnchorSD', 'Station_QSum', 'Station_QSum_SD',
    'Station_QSum_Anchor', 'Station_QSum_AnchorSD',
)
CLOCKS = ('anchor_ms', 'quota_head_ms', 'probability_ms', 'quota_decode_ms', 'backbone_train_ms')
ADDED = ('head_before', 'head_after', 'anchor_sha256', 'quota_update')
QUOTA_KEYS = {'k0', 'kq', 'k', 'mu', 'q', 'probs', 'n', 'logits', 'global_mask', 'target_mask',
              'head_sha256', 'site_sha256', 'live_site_sha256'}
SEED, REPLICATE = 42, 0
CHANNEL_SEED = historical.binding(REPLICATE)['channel_seed']


def _case(frames):
    case = historical.case_for('A0', REPLICATE, frames=frames)
    case.cfg.dnn_device = 'cpu'
    return case


def _science(row, omit=()):
    result = scientific_projection({key: value for key, value in row.items()
                                    if key not in (*CLOCKS, *omit)})
    if result.get('quota_update') is not None:
        for key in ('feature_ms', 'head_train_ms'):
            result['quota_update'].pop(key)
    return result


def _before_head_update(row):
    result = _science(row, ('method', 'anchor_sha256', 'head_after', 'quota_update'))
    result['search_record']['phase1'].pop('method')
    return result


def _tensor_hash(tensor):
    return sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


class Phase3cDecodeTest(unittest.TestCase):
    def test_input_bindings(self):
        self.assertEqual(inputs.ROOT, Path(__file__).resolve().parents[1])
        self.assertEqual(inputs.OUT, inputs.ROOT / 'results/v2_physical_scaling_20261205'
                         / 'phase3c_online_quota_5seed')
        self.assertEqual(inputs.METHODS, METHODS)
        self.assertEqual(inputs.FACTOR, METHODS[8:])
        self.assertEqual(inputs.HEAD, (METHODS[2], METHODS[6], *METHODS[8:]))
        self.assertEqual(inputs.SD, METHODS[9::2])
        self.assertEqual(inputs.ANCHOR, METHODS[10:12] + METHODS[14:])
        for r in range(10):
            self.assertEqual(inputs.binding(r), dict(historical.binding(r),
                                                     workload_seed=43000 + r, channel_seed=33000 + r))

    def test_quota_totals_and_first_batch_at_capacity_edges(self):
        cases = (
            ('Global_K4', 7, (4, 4), None, (6, None, 4), (4, 0, 0), [0, 3, 4, 5, 6]),
            ('Station_K4', 7, (4, 4), (3, 0, 4), (6, 7, 4), (2, 0, 2), [0, 3, 4, 5, 6]),
            ('Uniform_K0', 7, (4, 4), None, (6, None, 6), (3, 0, 3), [0, 5, 6, 7, 8]),
            ('Uniform_K0', 2, (4, 4), None, (1, None, 1), (1, 0, 0), [0, 1, 2, 3]),
            ('Station_K0', 7, (4, 4), (3, 0, 4), (6, 7, 6), (3, 0, 3), [0, 5, 6, 7, 8]),
            ('Station_QSum', 7, (4, 4), (3, 0, 4), (6, 7, 7), (3, 0, 4), [0, 2, 4, 6, 7]),
            ('Global_QSum', 7, (4, 4), (3, 0, 4), (6, 7, 7), (4, 0, 3), [0, 2, 4, 6, 7]),
            ('Station_K0', 0, (4, 4), (3, 0, 4), (0, 7, 0), (0, 0, 0), [0, 1, 2]),
            ('Station_K0', 30, (4, 4), (3, 0, 4), (8, 7, 8), (4, 0, 4), [0, 2, 4, 6, 8]),
            ('Station_K4', 30, (1, 1), (1, 0, 1), (2, 2, 2), (1, 0, 1), [0, 1, 2]),
            ('Global_K4', 30, (0, 0), None, (0, None, 0), (0, 0, 0), [0]),
        )
        for method, forecast, (left, right), mu, totals, q, counts in cases:
            with self.subTest(method=method, forecast=forecast, capacities=(left, 0, right)):
                work = np.zeros((3, 10))
                work[0, :left] = work[2, :right] = 1.
                work[1, :3] = 1.  # One forced LEO, one forced BS, one local task.
                local = np.zeros_like(work, dtype=np.uint8)
                local[1, 2] = 1
                bs_ok = np.ones_like(work, dtype=bool)
                sat_ok = bs_ok.copy()
                bs_ok[1, 0] = sat_ok[1, 1] = False
                logits = np.zeros_like(work)
                topk = TopKDecoder(logits, local, work, bs_ok=bs_ok, sat_ok=sat_ok)
                self.assertEqual(topk.ranking, (*range(left), *range(20, 20 + right)))
                decoder = policy.QuotaDecoder(
                    method, topk, forecast, budget=16, env=SimpleNamespace(Q_bs=np.zeros_like(work)),
                    workload=work, local=local, logits=logits, n=topk.optional.sum(axis=1), mu=mu,
                )
                actual = decoder.decoded
                self.assertEqual(tuple(actual[key] for key in ('k0', 'kq', 'k')), totals)
                np.testing.assert_array_equal(actual['q'], q)
                k = totals[-1]
                global_mask = topk.prefix(k)
                target = topk.prefix(0)
                for station, count in enumerate(q):
                    target[station, :count] = 0
                np.testing.assert_array_equal(actual['global_mask'], global_mask)
                np.testing.assert_array_equal(actual['target_mask'], target)
                first = decoder.first_batch()
                self.assertEqual(decoder.phase1_record()['first_counts'], counts)
                self.assertIs(decoder.phase1_record()['multiscale_triggered'], k >= 7)
                for mask, count in zip(first, counts, strict=True):
                    np.testing.assert_array_equal(mask, target if count == k else topk.prefix(count))
                    self.assertEqual(mask[1, :3].tolist(), [0, 1, 0])


class Phase3cTrajectoryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cls.weights = previous.weights()
        cls.weight = cls.weights[SEED]
        cls.actor = p0.bound_model(p0.M2, cls.weight).eval()
        cls.head_sha = train.checkpoints()[SEED]['head_sha256']
        cls.head = train.load_head(SEED)

    def _run(self, case, method, snapshots=None, *, profile=False):
        actor, weight = (None, None) if method == p0.C else (self.actor, self.weight)
        head, head_sha = (self.head, self.head_sha) if method in inputs.HEAD else (None, None)
        rows = policy.trajectory(deepcopy(case), method, actor, CHANNEL_SEED, profile=profile,
                                 head=head, snapshots=snapshots)
        verifier.verify(rows, case, method, weight, formal=False, head_sha256=head_sha)
        if snapshots is not None:
            verifier.verify_snapshots(snapshots, rows, method, weight, head_sha256=head_sha)
        self.assertEqual(len(rows), len(case.workloads))
        self.assertTrue(all(row['compute_device'] == 'cpu' for row in rows))
        return rows

    def _assert_clock(self, value, used):
        if used:
            self.assertTrue(m3.nonnegative(value), value)
        else:
            self.assertIsNone(value)

    def _assert_phase3b_parity(self, case, method, rows):
        model = None if method == p0.C else self.actor
        head = self.head if method in previous.NEW else None
        original = previous.trajectory(deepcopy(case), method, model, CHANNEL_SEED, head=head)
        for row, expected in zip(rows, original, strict=True):
            shared = _science(row, ADDED)
            self.assertEqual('quota' in shared, method in previous.NEW)
            if 'quota' in shared:
                self.assertTrue(m3.is_sha(shared['quota'].pop('live_site_sha256')))
            self.assertIsNone(first_difference(shared, _science(expected)), (method, row['frame']))

    def test_seven_phase3b_methods_preserve_path_action_and_actor_ledger(self):
        self.assertEqual(policy.weights(), self.weights)
        case = _case(8)
        for method in historical.METHODS:
            with self.subTest(method=method):
                snapshots = {}
                rows = self._run(case, method, snapshots)
                self._assert_phase3b_parity(case, method, rows)
                self.assertEqual(set(snapshots), set() if method == p0.C else {0})
                if method not in (p0.C, *previous.NEW):
                    self.assertIsNone(snapshots[0]['head'])
                for row in rows:
                    digest = self.head_sha if method in previous.NEW else None
                    self.assertEqual((row['head_before'], row['head_after']), (digest, digest))
                    for key in ('anchor_sha256', 'quota_update', *CLOCKS):
                        self.assertIsNone(row[key])

    def test_k4_and_uniform_trajectory_evidence_and_clocks(self):
        case = _case(2)
        for method in METHODS[5:8]:
            with self.subTest(method=method):
                has_head = method == 'Station_K4'
                for row in self._run(case, method, profile=True):
                    quota = row['quota']
                    self.assertEqual(quota.keys(), QUOTA_KEYS)
                    self.assertTrue(m3.is_sha(quota['live_site_sha256']))
                    target = np.asarray(quota['target_mask'])
                    optional = self._optional(row)
                    np.testing.assert_array_equal(quota['n'], optional.sum(axis=1))
                    np.testing.assert_array_equal(quota['q'], (optional & (target == 0)).sum(axis=1))
                    self.assertEqual(quota['k'], quota['k0'] if method == 'Uniform_K0'
                                     else min(4, sum(quota['n'])))
                    if method == 'Global_K4':
                        self.assertEqual(quota['target_mask'], quota['global_mask'])
                        self.assertIsNone(quota['mu'])
                    if method == 'Uniform_K0':
                        self.assertEqual(quota['mu'], [quota['k0'] / 3] * 3)
                    if has_head:
                        self.assertEqual(quota['site_sha256'], quota['live_site_sha256'])
                        self.assertEqual(quota['head_sha256'], self.head_sha)
                    else:
                        for key in ('kq', 'probs', 'head_sha256', 'site_sha256'):
                            self.assertIsNone(quota[key])
                    for key in CLOCKS:
                        self._assert_clock(row[key], key == 'quota_decode_ms' or
                                           (has_head and key in ('quota_head_ms', 'probability_ms')))

    @staticmethod
    def _optional(row):
        return np.asarray(row['eligible_sat_mask'], dtype=bool) & ~np.asarray(
            row['forced_sat_mask'], dtype=bool)

    def _assert_replay(self, method, row, rows, states, snapshots):
        quota_update, actor_update = row['quota_update'], row['online_update']
        frames = actor_update['batch_frames']
        self.assertEqual(quota_update['batch_frames'], frames)
        labels = []
        for index in frames:
            accepted = rows[index]
            self.assertTrue(accepted['true_dpp_accepted'])
            optional, b = self._optional(accepted), accepted['action']['b']
            labels.append(dict(frame=index, state_sha256=_tensor_hash(states[index]), b=b,
                               optional=optional.tolist(), n=optional.sum(axis=1).tolist(),
                               y=(optional & (np.asarray(b) == 0)).sum(axis=1).tolist(),
                               corrected=accepted['search_record']['successful_moves'] > 0))
        self.assertEqual(quota_update['label_sha256'], m3.checksum(labels))
        self.assertEqual(quota_update['corrected_batch_count'], actor_update['corrected_batch_count'])
        self.assertEqual(quota_update['corrected_batch_count'], sum(label['corrected'] for label in labels))
        for key in ('feature_ms', 'head_train_ms'):
            self._assert_clock(quota_update[key], True)
        actor = deepcopy(self.actor)
        boundary = 0 if method in inputs.ANCHOR else row['frame'] + 1
        actor.load_state_dict(snapshots[boundary]['actor'])
        with torch.no_grad():
            features = sites_of(actor, torch.cat([states[index] for index in frames]))
        self.assertEqual(quota_update['sites_sha256'], _tensor_hash(features))
        return any(label['y'] != rows[label['frame']]['quota']['q'] for label in labels)

    def _assert_independent_snapshots(self, snapshots):
        for part, module in (('actor', self.actor), ('head', self.head)):
            initial = module.state_dict()
            torch.testing.assert_close(snapshots[0][part], initial, rtol=0, atol=0)
            for name in initial:
                tensors = [state[part][name] for state in snapshots.values()]
                self.assertTrue(all(tensor.device.type == 'cpu' and not tensor.requires_grad
                                    for tensor in tensors))
                pointers = {tensor.data_ptr() for tensor in (*tensors, initial[name])}
                self.assertEqual(len(pointers), len(tensors) + 1, (part, name))

    def _assert_snapshot_rejection(self, method, rows, snapshots):
        def verify(candidate, head_sha=self.head_sha):
            verifier.verify_snapshots(candidate, rows, method, self.weight, head_sha256=head_sha)

        with self.assertRaises(ValueError):
            verify({0: snapshots[0], 64: snapshots[64]})
        with self.assertRaises(ValueError):
            verify({0: snapshots[0], 64: snapshots[64], 73: snapshots[72]})
        with self.assertRaises(ValueError):
            verify(snapshots, '0' * 64)
        for part in ('actor', 'head'):
            with self.subTest(tampered_part=part), self.assertRaises(ValueError):
                altered = deepcopy(snapshots)
                next(iter(altered[64][part].values())).reshape(-1)[0].add_(1.)
                verify(altered)

    def _assert_factor_group(self, case, methods):
        runs = {}
        for method in methods:
            with self.subTest(method=method):
                states, snapshots = [], {}
                backbone_outputs = quota_model.backbone_outputs

                def observe(actor, state):
                    states.append(state.detach().cpu().clone())
                    return backbone_outputs(actor, state)

                with patch.object(quota_model, 'backbone_outputs', observe):
                    rows = self._run(case, method, snapshots)
                self.assertEqual(len(states), len(rows))
                runs[method] = rows, snapshots
                self.assertEqual(set(snapshots), {0, 64, 72})
                self._assert_independent_snapshots(snapshots)
                self.assertEqual([r['frame'] for r in rows if r['online_update_frame']], [63, 71])
                is_sd, is_anchor = method in inputs.SD, method in inputs.ANCHOR
                self.assertEqual([r['frame'] for r in rows if r['quota_update'] is not None],
                                 [63, 71] if is_sd else [])
                anchor_sha = rows[0]['anchor_sha256']
                self.assertEqual(m3.is_sha(anchor_sha), is_anchor)
                self.assertEqual({r['anchor_sha256'] for r in rows}, {anchor_sha})
                self.assertEqual(rows[0]['quota']['site_sha256'], rows[0]['quota']['live_site_sha256'])
                decision_actor = deepcopy(self.actor)
                decision_actor.load_state_dict(snapshots[0 if is_anchor else 64]['actor'])
                with torch.inference_mode():
                    expected_sites = sites_of(decision_actor, states[64])
                self.assertEqual(rows[64]['quota']['site_sha256'], _tensor_hash(expected_sites))
                head_sha = self.head_sha
                used_committed_quota = False
                for row in rows:
                    self.assertEqual(row['quota'].keys(), QUOTA_KEYS)
                    self.assertEqual(row['head_before'], head_sha)
                    self.assertEqual(row['quota']['head_sha256'], head_sha)
                    if row['quota_update'] is not None:
                        update = row['quota_update']
                        self.assertEqual(update['head_before'], head_sha)
                        self.assertNotEqual(update['head_after'], head_sha)
                        head_sha = update['head_after']
                        used_committed_quota |= self._assert_replay(method, row, rows, states, snapshots)
                    self.assertEqual(row['head_after'], head_sha)
                    self.assertTrue(all(row[key] is None for key in CLOCKS))
                if is_sd:
                    self.assertTrue(used_committed_quota)

        control, control_states = runs[methods[0]]
        self._assert_phase3b_parity(case, methods[0], control)
        for method in methods[1:]:
            rows, snapshots = runs[method]
            for row, expected in zip(rows[:64], control[:64], strict=True):
                self.assertIsNone(first_difference(_before_head_update(row), _before_head_update(expected)),
                                  (method, row['frame']))
            torch.testing.assert_close(snapshots[64]['actor'], control_states[64]['actor'], rtol=0, atol=0)

        for live, anchored in ((methods[0], methods[2]), (methods[1], methods[3])):
            live_row, anchor_row = (runs[method][0][64] for method in (live, anchored))
            for key in ('state_hash', 'parameter_sha256_before'):
                self.assertEqual(live_row[key], anchor_row[key])
            self.assertEqual(live_row['search_record']['forecast_total_leo'],
                             anchor_row['search_record']['forecast_total_leo'])
            live_quota, anchor_quota = live_row['quota'], anchor_row['quota']
            for key in ('k0', 'n', 'logits', 'live_site_sha256'):
                self.assertEqual(live_quota[key], anchor_quota[key])
            self.assertEqual(live_quota['site_sha256'], live_quota['live_site_sha256'])
            self.assertNotEqual(anchor_quota['site_sha256'], anchor_quota['live_site_sha256'])
        return runs[methods[-1]]

    def test_factorial_first_updates_and_isolated_profiled_rerun(self):
        case = _case(73)
        first_rows, first_snapshots = self._assert_factor_group(case, METHODS[8:12])
        self._assert_factor_group(case, METHODS[12:])

        method = 'Station_K0_AnchorSD'
        profiled = self._run(case, method, profile=True)
        for row, expected in zip(profiled, first_rows, strict=True):
            self.assertIsNone(first_difference(_science(row), _science(expected)), row['frame'])
            for key in CLOCKS:
                self._assert_clock(row[key], key != 'backbone_train_ms' or row['online_update_frame'])
        self._assert_snapshot_rejection(method, first_rows, first_snapshots)
        self.assertEqual(quota_model.head_hash(self.head), self.head_sha)
        self.assertEqual(p0.policy._parameter_hash(SimpleNamespace(actors=self.actor)),
                         self.weight['tensor_sha256'])


if __name__ == '__main__':
    unittest.main()
