"""CPU regression tests for Phase 3C quota labels and shared online training."""

from copy import deepcopy
from hashlib import sha256
import json
import math
import random
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from analysis import phase3b_model as quota_model
from analysis import phase3c_inputs as inputs, phase3c_online as online
from analysis import run_v2_milestone3_realistic as m3
from analysis import v2_hybrid_search as hybrid
from analysis.search_ablation import parameter_summary
from core.models.v2_actors import actor_outputs
from tests.test_equivariant_actor import pack_inputs, sample_inputs
from tests.test_v2_actors import seeded_actor


CPU = torch.device('cpu')
METHODS = (
    'Baseline', 'MultiScale', 'Global_QSum', 'Gated_DropDuplicate', 'C_trueDPP_b16',
    'Global_K4', 'Station_K4', 'Uniform_K0', 'Station_K0', 'Station_K0_SD',
    'Station_K0_Anchor', 'Station_K0_AnchorSD', 'Station_QSum', 'Station_QSum_SD',
    'Station_QSum_Anchor', 'Station_QSum_AnchorSD',
)


def _head():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        return quota_model.QuotaHead().to(CPU)


def _actor_step(actor, states):
    optimizer = torch.optim.SGD(actor.parameters(), lr=0.02)
    logits, _ = actor(states)
    logits.square().mean().backward()
    optimizer.step()


def _state_hash(state):
    return sha256(state.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


class Phase3cInputsTest(unittest.TestCase):
    def test_method_order_groups_and_seed_bindings(self):
        factor = METHODS[8:]
        self.assertEqual(inputs.OUT, inputs.ROOT / 'results/v2_physical_scaling_20261205'
                         / 'phase3c_online_quota_5seed')
        self.assertEqual(inputs.METHODS, METHODS)
        self.assertEqual(inputs.FACTOR, factor)
        self.assertEqual(inputs.HEAD, (METHODS[2], METHODS[6], *factor))
        self.assertEqual(inputs.SD, factor[1::2])
        self.assertEqual(inputs.ANCHOR, factor[2:4] + factor[6:])
        for r in range(10):
            with self.subTest(replicate=r):
                seeds = inputs.binding(r)
                self.assertEqual(seeds['workload_seed'], 43000 + r)
                self.assertEqual(seeds['channel_seed'], 33000 + r)


class Phase3cOnlineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cls.states = pack_inputs([sample_inputs(seed) for seed in range(310, 314)]).to(CPU)

    def _sample(self, frame):
        index = frame % len(self.states)
        users = np.arange(30).reshape(3, 10)
        optional = (users + frame) % 7 < np.array([[0], [4], [6]])
        b = (~optional | ((users + 2 * frame) % 3 == 0)).astype(np.uint8)
        return self.states[index:index + 1], optional, b, frame % 3 == 0

    def test_anchor_copies_and_freezes_only_the_site_modules(self):
        actor = seeded_actor('HierAttn').to(CPU).train()
        anchor = online.Anchor(actor)
        self.assertTrue(actor.training)
        self.assertTrue(all(p.requires_grad for p in actor.parameters()))
        self.assertEqual(set(dict(anchor.named_children())), {'site_encoder', 'cross_site'})
        self.assertTrue(set(anchor.modules()).isdisjoint(actor.modules()))
        self.assertTrue(all(not m.training for m in anchor.modules()))
        self.assertTrue(all(not p.requires_grad for p in anchor.parameters()))
        self.assertTrue({p.data_ptr() for p in anchor.parameters()}.isdisjoint(
            p.data_ptr() for p in actor.parameters()))

        original = []
        actor.eval()
        with torch.no_grad(), actor.cross_site.register_forward_hook(
            lambda _module, _args, sites: original.append(sites)
        ):
            actor(self.states)
        with torch.no_grad():
            torch.testing.assert_close(anchor(self.states), original[0], rtol=0, atol=0)
            torch.testing.assert_close(online.sites_of(actor, self.states), original[0], rtol=0, atol=0)

        frozen = deepcopy(anchor.state_dict())
        _actor_step(actor, self.states)
        with torch.no_grad():
            current = online.sites_of(actor, self.states)
            self.assertGreater((current - original[0]).abs().max().item(), 1e-4)
            torch.testing.assert_close(anchor(self.states), original[0], rtol=0, atol=0)
        for name, value in anchor.state_dict().items():
            self.assertTrue(torch.equal(value, frozen[name]), name)

    def test_label_counts_only_nonlocal_work_with_two_routes(self):
        routes = np.array([list(row) for row in ('DSBL-D----', 'LSB-------', 'dDDd------')])
        work = (routes != '-') * 12e6
        local = routes == 'L'
        bs_ok, sat_ok = routes != 'S', routes != 'B'
        b = np.isin(routes, ('d', 'B', '-')).astype(np.uint8)
        expected = np.zeros((3, 10), dtype=bool)
        expected[0, [0, 5]] = True
        expected[2, :4] = True

        optional, n, y = online.label(work, local, b, bs_ok, sat_ok)
        for actual, target in ((optional, expected), (n, np.array([2, 0, 4], dtype=np.int64)),
                               (y, np.array([2, 0, 2], dtype=np.int64))):
            self.assertIsInstance(actual, np.ndarray)
            self.assertEqual(actual.dtype, target.dtype)
            np.testing.assert_array_equal(actual, target)

        work[expected], b[expected] = 0, 1
        optional, n, y = online.label(work, local, b, bs_ok, sat_ok)
        np.testing.assert_array_equal(optional, np.zeros((3, 10), dtype=bool))
        np.testing.assert_array_equal(n, np.zeros(3, dtype=np.int64))
        np.testing.assert_array_equal(y, np.zeros(3, dtype=np.int64))

    def test_quota_update_reextracts_current_sites_and_preserves_actor_and_rng(self):
        actor = seeded_actor('HierAttn').to(CPU).eval()
        head = _head()
        head_before = quota_model.head_hash(head)
        torch_rng, numpy_rng, python_rng = torch.get_rng_state(), np.random.get_state(), random.getstate()
        frames = [*range(hybrid.BATCH_SIZE - 1), hybrid.BATCH_SIZE]
        documents, states = {}, {}

        with patch.object(np.random, 'default_rng', side_effect=AssertionError('quota RNG')):
            quota = online.QuotaSD(head, actor, CPU, profile=True)
            optimized = {id(p) for group in quota.optimizer.param_groups for p in group['params']}
            self.assertEqual(optimized, {id(p) for p in head.parameters()})
            self.assertTrue(optimized.isdisjoint(id(p) for p in actor.parameters()))

            for frame in frames:
                state, optional, b, corrected = self._sample(frame)
                states[frame] = state
                state = state.clone()
                n = np.count_nonzero(optional, axis=1)
                y = np.count_nonzero(optional & (b == 0), axis=1)
                documents[frame] = dict(frame=frame, state_sha256=_state_hash(state),
                                        optional=optional.tolist(), n=n.tolist(), y=y.tolist(),
                                        b=b.tolist(), corrected=corrected)
                quota.record(frame, state, optional, b, corrected)
                state.zero_()
                optional.fill(False)
                b.fill(0)
                record = quota.records[frame]
                self.assertEqual(record['state'].device, CPU)
                self.assertEqual(record['state'].shape, (186,))
                self.assertEqual(record['state'].dtype, torch.float32)
                self.assertNotEqual(record['state'].data_ptr(), state.data_ptr())
                self.assertEqual(_state_hash(record['state']), documents[frame]['state_sha256'])
                for key in ('optional', 'n', 'y', 'b'):
                    np.testing.assert_array_equal(record[key], documents[frame][key])
                self.assertEqual(record['corrected'], corrected)

            batch = frames[::-1]
            for invalid in (batch[:-1] + [batch[0]], batch[:-1] + [hybrid.BATCH_SIZE - 1],
                            batch[:-1] + [hybrid.BATCH_SIZE + 1]):
                with self.subTest(last_frame=invalid[-1]), self.assertRaises((ValueError, KeyError)):
                    quota.update(invalid)
                self.assertEqual(quota_model.head_hash(head), head_before)

            packed = torch.cat([states[frame] for frame in batch])
            with torch.no_grad():
                stale = quota_model.backbone_outputs(actor, packed)[2]
            _actor_step(actor, self.states)
            parameters = deepcopy(actor.state_dict())
            gradients = {name: p.grad.clone() if p.grad is not None else None
                         for name, p in actor.named_parameters()}
            self.assertTrue(any(g is not None and g.count_nonzero() for g in gradients.values()))

            labels = [documents[frame] for frame in batch]
            with torch.no_grad():
                fresh = quota_model.backbone_outputs(actor, packed)[2]
                expected_loss = quota_model.quota_loss(head(fresh), [row['n'] for row in labels],
                                                       [row['y'] for row in labels]).item()
            self.assertGreater((fresh - stale).abs().max().item(), 1e-4)
            seen = []
            with head.register_forward_pre_hook(lambda _head, args: seen.append(args[0].detach().clone())):
                result = quota.update(batch)

        torch.testing.assert_close(torch.cat(seen), fresh)
        self.assertAlmostEqual(result['loss'], expected_loss, places=6)
        self.assertEqual(result['batch_frames'], batch)
        self.assertEqual(result['corrected_batch_count'], sum(row['corrected'] for row in labels))
        self.assertEqual(result['label_sha256'], m3.checksum(labels))
        self.assertRegex(result['sites_sha256'], r'^[0-9a-f]{64}$')
        self.assertEqual(result['head_before'], head_before)
        self.assertEqual(result['head_after'], quota_model.head_hash(head))
        self.assertNotEqual(result['head_after'], head_before)
        for key in ('loss', 'grad_norm', 'delta_norm', 'feature_ms', 'head_train_ms'):
            self.assertTrue(math.isfinite(result[key]), key)
            self.assertGreaterEqual(result[key], 0, key)
        self.assertGreater(result['grad_norm'], 0)
        self.assertGreater(result['delta_norm'], 0)
        json.dumps(result, allow_nan=False)

        for name, value in actor.state_dict().items():
            self.assertTrue(torch.equal(value, parameters[name]), name)
        for name, parameter in actor.named_parameters():
            if gradients[name] is None:
                self.assertIsNone(parameter.grad, name)
            else:
                self.assertTrue(torch.equal(parameter.grad, gradients[name]), name)
        self.assertFalse(actor.training)
        self.assertTrue(torch.equal(torch.get_rng_state(), torch_rng))
        np.testing.assert_equal(np.random.get_state(), numpy_rng)
        self.assertEqual(random.getstate(), python_rng)

    def test_anchor_quota_update_with_zero_optional_capacity(self):
        actor = seeded_actor('HierAttn').to(CPU).eval()
        head = _head()
        quota = online.QuotaSD(head, online.Anchor(actor), CPU)
        frames = list(range(hybrid.BATCH_SIZE))
        for frame in frames:
            state, optional, b, corrected = self._sample(frame)
            quota.record(frame, state, np.zeros_like(optional), b, corrected)
        result = quota.update(frames)
        self.assertEqual(result['loss'], 0.0)
        self.assertEqual(result['grad_norm'], 0.0)
        json.dumps(result, allow_nan=False)

    def test_original_online_sd_has_identical_actor_parameters_at_every_frame(self):
        initial = seeded_actor('HierAttn').to(CPU).eval()
        interval = hybrid.UPDATE_INTERVAL
        warmup = ((hybrid.BATCH_SIZE + interval - 1) // interval) * interval

        def run(with_quota):
            actor = deepcopy(initial)
            learner = hybrid.OnlineSelfDistiller(actor, actor_outputs, CPU, seed=42)
            quota = online.QuotaSD(_head(), actor, CPU) if with_quota else None
            agent = SimpleNamespace(actors=actor)
            trace = []
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(42)
                for frame in range(warmup + 2 * interval):
                    state, optional, b, corrected = self._sample(frame)
                    learner.record(frame, state, b, optional, corrected=corrected)
                    if quota is not None:
                        quota.record(frame, state, optional, b, corrected)
                    update = learner.update() if learner.ready(frame) else None
                    if quota is not None and update is not None:
                        result = quota.update(update['batch_frames'])
                        self.assertEqual(result['batch_frames'], update['batch_frames'])
                        self.assertEqual(result['corrected_batch_count'], update['corrected_batch_count'])
                        self.assertNotEqual(result['head_after'], result['head_before'])
                    trace.append((parameter_summary(agent)['hash'], update))
                return trace, learner.rng.bit_generator.state, torch.get_rng_state()

        control, control_replay_rng, control_torch_rng = run(False)
        adaptive, adaptive_replay_rng, adaptive_torch_rng = run(True)
        update_frames = [frame for frame, (_, update) in enumerate(control) if update is not None]
        self.assertEqual(update_frames, [warmup - 1 + i * interval for i in range(3)])
        self.assertEqual(len({control[0][0], *(control[f][0] for f in update_frames)}), 4)
        for frame, (expected, actual) in enumerate(zip(control, adaptive, strict=True)):
            with self.subTest(frame=frame):
                self.assertEqual(actual, expected)
        self.assertEqual(adaptive_replay_rng, control_replay_rng)
        self.assertTrue(torch.equal(adaptive_torch_rng, control_torch_rng))


if __name__ == '__main__':
    unittest.main()
