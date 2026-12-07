"""CPU tests for the Milestone 2 actor and checkpoint interface."""

from itertools import permutations
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from config import SystemConfig
from core.models.dnn_model import FocalLoss
from core.models.equivariant_actor import EquivariantOffloadingActor, unpack_offloading_state
from core.models.v2_actors import (
    HierarchicalEquivariantActor,
    LocalEquivariantActor,
    ResMLPOffloadingActor,
    _SiteFeatures,
    actor_outputs,
    make_actor,
)
from tests.test_equivariant_actor import CASE_SHAPE, NUM_BS, NUM_USERS, pack_inputs, sample_inputs


ACTOR_SPECS = {
    'ResMLP': (ResMLPOffloadingActor, 66_630),
    'LocalEquiv': (LocalEquivariantActor, 70_657),
    'HierAttn': (HierarchicalEquivariantActor, 70_722),
    'DeepSets': (EquivariantOffloadingActor, 36_353),
}


def seeded_actor(architecture, seed=154):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return make_actor(architecture)


class V2ActorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cls.cases = [sample_inputs(seed) for seed in range(4)]
        cls.states = pack_inputs(cls.cases)

    def test_factory_types_and_exact_trainable_parameter_counts(self):
        for architecture, (expected_type, expected_params) in ACTOR_SPECS.items():
            with self.subTest(architecture=architecture):
                model = seeded_actor(architecture)
                self.assertIs(type(model), expected_type)
                self.assertTrue(all(p.requires_grad for p in model.parameters()))
                trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
                self.assertEqual(trainable, expected_params)
                if architecture != 'DeepSets':
                    self.assertGreaterEqual(trainable, 60_000)
                    self.assertLessEqual(trainable, 95_000)
        with self.assertRaisesRegex(ValueError, 'unknown actor architecture'):
            make_actor('deep_sets')

    @torch.inference_mode()
    def test_output_adapter_sign_shapes_and_batch_independence(self):
        states = self.states.repeat(16, 1)
        for architecture in ACTOR_SPECS:
            model = seeded_actor(architecture).eval()
            for batch in (None, 1, 4, 64):
                with self.subTest(architecture=architecture, batch=batch):
                    state = self.states[0] if batch is None else states[:batch]
                    logits, k_hat = actor_outputs(model, state)
                    self.assertEqual(logits.shape, (batch or 1, *CASE_SHAPE))
                    native = model(state)
                    if architecture == 'HierAttn':
                        self.assertEqual(k_hat.shape, (batch or 1,))
                        self.assertTrue(torch.all((0 <= k_hat) & (k_hat <= 30)))
                        torch.testing.assert_close(k_hat, native[1], rtol=0, atol=0)
                        native = native[0]
                    else:
                        self.assertIsNone(k_hat)
                    expected = -native if architecture == 'DeepSets' else native
                    torch.testing.assert_close(logits, expected, rtol=0, atol=0)
                    single_logits, single_count = actor_outputs(model, self.states[0])
                    torch.testing.assert_close(logits[0], single_logits[0], rtol=1e-5, atol=1e-6)
                    if k_hat is not None:
                        torch.testing.assert_close(k_hat[0], single_count[0])

    @torch.inference_mode()
    def test_site_and_independent_user_permutations(self):
        site_identity = np.arange(NUM_BS)
        user_identity = np.broadcast_to(np.arange(NUM_USERS), CASE_SHAPE)
        rng = np.random.default_rng(155)
        for architecture in ('LocalEquiv', 'HierAttn', 'DeepSets'):
            model = seeded_actor(architecture).eval()
            logits, count = actor_outputs(model, self.states)
            for site_order in permutations(site_identity):
                sites = np.array(site_order)
                user_orders = np.stack([rng.permutation(NUM_USERS) for _ in site_identity])
                for users in (user_identity, user_orders):
                    with self.subTest(architecture=architecture, sites=site_order,
                                      permuted_users=users is user_orders):
                        cases = [tuple(np.take_along_axis(x[sites], users, axis=1)
                                       if x.ndim == 2 else x[sites] for x in case)
                                 for case in self.cases]
                        actual, actual_count = actor_outputs(model, pack_inputs(cases))
                        expected = np.take_along_axis(logits.numpy()[:, sites], users[None], axis=2)
                        torch.testing.assert_close(actual, torch.from_numpy(expected), rtol=1e-5, atol=1e-6)
                        if count is not None:
                            torch.testing.assert_close(actual_count, count, rtol=1e-6, atol=1e-6)

    @torch.inference_mode()
    def test_site_perturbations_are_local_until_cross_site_attention(self):
        for architecture in ('ResMLP', 'LocalEquiv', 'HierAttn'):
            model = seeded_actor(architecture).eval()
            baseline, _ = actor_outputs(model, self.states[:1])
            for site in range(NUM_BS):
                with self.subTest(architecture=architecture, changed_site=site):
                    changed = [values.copy() for values in self.cases[0]]
                    # Change all input blocks at that site, including both station channels.
                    for target, source in zip(changed, self.cases[1]):
                        target[site] = source[site]
                    actual, _ = actor_outputs(model, pack_inputs([changed]))
                    others = [i for i in range(NUM_BS) if i != site]
                    self.assertGreater((actual[:, site] - baseline[:, site]).abs().max().item(), 1e-5)
                    if architecture == 'HierAttn':
                        self.assertGreater((actual[:, others] - baseline[:, others]).abs().max().item(), 1e-5)
                    else:
                        torch.testing.assert_close(actual[:, others], baseline[:, others], rtol=0, atol=0)

    def test_local_input_gradients_have_no_cross_site_entries(self):
        for architecture in ('ResMLP', 'LocalEquiv'):
            with self.subTest(architecture=architecture):
                model = seeded_actor(architecture)
                state = self.states[:2].clone().requires_grad_()
                logits, _ = actor_outputs(model, state)
                gradient, = torch.autograd.grad(logits[:, 1].sum(), state)
                users, sites = unpack_offloading_state(gradient, NUM_BS, NUM_USERS)
                for features in (users, sites):
                    self.assertEqual(torch.count_nonzero(features[:, [0, 2]]).item(), 0)
                    self.assertGreater(torch.count_nonzero(features[:, 1]).item(), 0)

    def test_residual_networks_keep_independent_parameters(self):
        model = seeded_actor('ResMLP')
        self.assertEqual(len(model.site_networks), NUM_BS)
        site_parameters = [tuple(network.parameters()) for network in model.site_networks]
        pointers = [p.data_ptr() for parameters in site_parameters for p in parameters]
        self.assertEqual(len(set(pointers)), len(pointers))
        self.assertFalse(torch.equal(site_parameters[0][0], site_parameters[1][0]))

    @torch.inference_mode()
    def test_zero_queues_absent_rf_and_extreme_channels_remain_finite(self):
        case = list(sample_inputs(21))
        for block in (1, 2, 5, 6):
            case[block].fill(0)
        mixed = list(sample_inputs(22))
        mixed[6][:, ::2] = 0
        states = torch.cat((pack_inputs([case, mixed]), torch.zeros_like(self.states[:1])))
        extreme = states[0].clone()
        extreme[0:3] = torch.tensor([torch.inf, -torch.inf, torch.nan])
        extreme[3] = torch.finfo(extreme.dtype).max
        for architecture in ACTOR_SPECS:
            with self.subTest(architecture=architecture):
                state = states if architecture == 'DeepSets' else torch.cat((states, extreme[None]))
                logits, k_hat = actor_outputs(seeded_actor(architecture).eval(), state)
                self.assertTrue(torch.isfinite(logits).all())
                if k_hat is not None:
                    self.assertTrue(torch.all((0 <= k_hat) & (k_hat <= 30)))

    def test_physical_features_follow_production_packer_units(self):
        cfg = SystemConfig()
        threshold = cfg.f_max_UE * cfg.tau / cfg.phi

        def fill(value):
            return np.full(CASE_SHAPE, value)

        load = fill(threshold)
        load[0, 1] += 1e6
        bs_rate = fill(20e6)
        bs_rate[0, 2] = 2e6
        case = (load, fill(12e6), fill(24e6), np.full(NUM_BS, 25.0), np.full(NUM_BS, 1.25),
                bs_rate, fill(10e6), fill(0.25))
        state = pack_inputs([case])
        features = _SiteFeatures()(state)
        self.assertEqual(features.shape, (1, *CASE_SHAPE, 22))
        for architecture in ('LocalEquiv', 'HierAttn'):
            encoder = seeded_actor(architecture).site_encoder
            self.assertEqual(encoder.project[0].in_features, 22)
            torch.testing.assert_close(encoder.features(state), features, rtol=0, atol=0)
        users, sites = unpack_offloading_state(state, NUM_BS, NUM_USERS)
        raw = torch.cat((users, sites.unsqueeze(2).expand(-1, -1, NUM_USERS, -1)), dim=-1)
        torch.testing.assert_close(features[..., :8], raw, rtol=0, atol=0)

        transfer_seconds = torch.from_numpy(np.stack((load / bs_rate, load / 10e6), axis=-1)).float()
        torch.testing.assert_close(features[0, ..., 8:10], transfer_seconds.log1p())
        bs_compute_s = cfg.tau - max(threshold / 20e6, 1.25)
        leo_compute_s = cfg.tau - threshold / 10e6 - 0.25
        bs_frequency = cfg.phi * threshold / (bs_compute_s * cfg.f_max_BS)
        leo_frequency = cfg.phi * threshold / (leo_compute_s * cfg.f_max_Sat)
        ratios = torch.tensor([
            1.0,
            12e6 / cfg.Q_ref_phys, 24e6 / cfg.Q_ref_phys,
            (threshold + 1e6) * cfg.phi / (cfg.tau * cfg.f_max_Sat),
            NUM_USERS * 12e6 * cfg.phi / (cfg.tau * cfg.f_max_BS),
            load[0].mean() / threshold, load[0].max() / threshold,
            bs_frequency ** 3, leo_frequency ** 3,
        ], dtype=features.dtype)
        torch.testing.assert_close(features[0, 0, 0, 12:21], ratios.log1p())
        torch.testing.assert_close(features[0, 0, :, 17:19], ratios[5:7].log1p().expand(NUM_USERS, -1))
        torch.testing.assert_close(features[0, 1, :, 17:19], torch.ones(NUM_USERS, 2).log1p())
        transfer_limited_frequency = cfg.phi * threshold / ((cfg.tau - threshold / 2e6) * cfg.f_max_BS)
        torch.testing.assert_close(features[0, 0, 2, 19], torch.tensor(transfer_limited_frequency ** 3).log1p())
        self.assertEqual(features[0, 1, 0, 15].item(), 0.0)
        torch.testing.assert_close(features[0, ..., 21], torch.from_numpy(load <= threshold).float())

    def test_load_share_uses_own_station_total_including_zero_and_tiny_totals(self):
        case = list(sample_inputs(23))
        case[0].fill(0)
        case[0][0, :2] = [1e6, 3e6]
        case[0][2, -2:] = [0.06, 0.02]
        features = _SiteFeatures()(pack_inputs([case]))
        shares = features[0, ..., 11]
        expected = torch.zeros(CASE_SHAPE)
        expected[0, :2] = torch.tensor([0.25, 0.75])
        expected[2, -2:] = torch.tensor([0.75, 0.25])
        torch.testing.assert_close(shares, expected, rtol=0, atol=0)
        torch.testing.assert_close(shares.sum(dim=-1), torch.tensor([1.0, 0.0, 1.0]), rtol=0, atol=0)
        self.assertEqual(torch.count_nonzero(features[0, 1, :, 17:19]).item(), 0)

    def test_transfer_channels_are_bounded_and_satellite_availability_checks_time(self):
        case = list(sample_inputs(24))
        case[0].fill(5e6)
        case[5].fill(20e6)
        case[6].fill(10e6)
        case[7].fill(0.25)
        case[5][0, :2] = [0, 0.1]
        case[6][0, :2] = [0, 0.1]
        case[0][0, 3] = 0
        case[5][0, 3] = case[6][0, 3] = 0
        case[7][0, 4] = SystemConfig().tau
        features = _SiteFeatures()(pack_inputs([case]))[0, 0, :5]
        seconds = torch.tensor([[16.0, 16.0], [16.0, 16.0], [0.25, 0.5], [0.0, 0.0], [0.25, 0.5]])
        torch.testing.assert_close(features[:, 8:10], seconds.log1p())
        torch.testing.assert_close(features[:, 10], torch.tensor([0.0, 0.0, 1.0, 0.0, 0.0]), rtol=0, atol=0)

    @torch.inference_mode()
    def test_count_head_can_change_forecast_without_changing_logits(self):
        model = seeded_actor('HierAttn').eval()
        reference, _ = actor_outputs(model, self.states)
        model.count_head.weight.zero_()
        for bias, expected in ((-100.0, 0.0), (100.0, 30.0)):
            model.count_head.bias.fill_(bias)
            logits, count = actor_outputs(model, self.states)
            torch.testing.assert_close(logits, reference, rtol=0, atol=0)
            torch.testing.assert_close(count, torch.full_like(count, expected), rtol=0, atol=0)

    def test_shared_training_loss_reaches_all_parameters(self):
        b = (torch.arange(4 * NUM_BS * NUM_USERS).reshape(4, *CASE_SHAPE) % 3 == 0).float()
        mask = self.states[:, :NUM_BS * NUM_USERS].reshape_as(b) > 10
        eligible_leo = ((b == 0) & mask).sum(dim=(1, 2)).float()
        criterion = FocalLoss(alpha=0.25, gamma=0.0)
        for architecture in ACTOR_SPECS:
            with self.subTest(architecture=architecture):
                model = seeded_actor(architecture)
                logits, k_hat = actor_outputs(model, self.states)
                loss = criterion(-logits, b, mask)
                if k_hat is not None:
                    self.assertEqual(torch.autograd.grad(loss, model.count_head.weight,
                                                         allow_unused=True, retain_graph=True), (None,))
                    loss = loss + 0.02 * F.smooth_l1_loss(k_hat, eligible_leo)
                loss.backward()
                for name, parameter in model.named_parameters():
                    self.assertIsNotNone(parameter.grad, name)
                    self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                    self.assertGreater(torch.count_nonzero(parameter.grad).item(), 0, name)

    @torch.inference_mode()
    def test_seeded_initialization_and_strict_checkpoint_reload(self):
        for architecture in ACTOR_SPECS:
            with self.subTest(architecture=architecture):
                model = seeded_actor(architecture).eval()
                same_seed = seeded_actor(architecture).eval()
                different_seed = seeded_actor(architecture, seed=99).eval()
                snapshot = {name: value.clone() for name, value in model.state_dict().items()}
                self.assertTrue(any(not torch.equal(value, different_seed.state_dict()[name])
                                    for name, value in snapshot.items()))
                for name, value in same_seed.state_dict().items():
                    torch.testing.assert_close(value, snapshot[name], rtol=0, atol=0)
                different_seed.load_state_dict(snapshot, strict=True)
                actual = actor_outputs(model, self.states)
                reloaded = actor_outputs(different_seed, self.states)
                torch.testing.assert_close(actual, reloaded, rtol=0, atol=0)
                for name, value in model.state_dict().items():
                    torch.testing.assert_close(value, snapshot[name], rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
