"""Tests for the opt-in LocalEquiv_K and CrossPool_K actors."""

from itertools import permutations
import unittest

import numpy as np
import torch

from core.models.equivariant_actor import EquivariantOffloadingActor
from core.models.v2_actors import (
    CrossPoolKActor,
    HierarchicalEquivariantActor,
    LocalEquivKActor,
    LocalEquivariantActor,
    ResMLPOffloadingActor,
    _CrossPoolBlock,
    actor_outputs,
    make_actor,
)
from tests.test_equivariant_actor import CASE_SHAPE, NUM_BS, NUM_USERS, pack_inputs, sample_inputs


ACTORS = ('LocalEquiv', 'LocalEquiv_K', 'CrossPool_K', 'HierAttn')


def seeded_actor(architecture, seed=154):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return make_actor(architecture)


def parameter_count(model):
    return sum(parameter.numel() for parameter in model.parameters())


def permuted_cases(cases, sites, users):
    return [
        tuple(np.take_along_axis(block[sites], users, axis=1) if block.ndim == 2 else block[sites]
              for block in case)
        for case in cases
    ]


class CrossSiteActorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cls.cases = [sample_inputs(seed) for seed in range(4)]
        cls.states = pack_inputs(cls.cases)

    def test_factory_registers_new_actors_without_changing_existing_defaults(self):
        self.assertIs(type(make_actor('LocalEquiv_K')), LocalEquivKActor)
        self.assertIs(type(make_actor('CrossPool_K')), CrossPoolKActor)
        for architecture, expected_type, expected_parameters in (
            ('ResMLP', ResMLPOffloadingActor, 66_630),
            ('LocalEquiv', LocalEquivariantActor, 70_657),
            ('HierAttn', HierarchicalEquivariantActor, 70_722),
            ('DeepSets', EquivariantOffloadingActor, 36_353),
        ):
            with self.subTest(architecture=architecture):
                model = make_actor(architecture)
                self.assertIs(type(model), expected_type)
                self.assertEqual(parameter_count(model), expected_parameters)
        with self.assertRaisesRegex(ValueError, 'unknown actor architecture'):
            make_actor('local_equiv_k')

    def test_parameter_count_difference_is_below_one_percent(self):
        for architecture, base_architecture, expected_parameters in (
            ('LocalEquiv_K', 'LocalEquiv', 70_722),
            ('CrossPool_K', 'HierAttn', 70_594),
        ):
            with self.subTest(architecture=architecture):
                parameters = parameter_count(seeded_actor(architecture))
                base_parameters = parameter_count(seeded_actor(base_architecture))
                self.assertEqual(parameters, expected_parameters)
                self.assertLess(abs(parameters - base_parameters) / base_parameters, 0.01)

        attention_parameters = parameter_count(seeded_actor('HierAttn').cross_site)
        pool_parameters = parameter_count(seeded_actor('CrossPool_K').cross_site)
        self.assertEqual(attention_parameters, 33_472)
        self.assertEqual(pool_parameters, 33_344)
        self.assertLess(abs(pool_parameters - attention_parameters) / attention_parameters, 0.01)

    def test_local_equiv_k_reuses_every_base_parameter_and_only_adds_count_head(self):
        model = seeded_actor('LocalEquiv_K')
        base = seeded_actor('LocalEquiv')
        self.assertIsInstance(model.count_head, torch.nn.Linear)
        self.assertEqual((model.count_head.in_features, model.count_head.out_features), (64, 1))
        self.assertEqual(
            set(model.state_dict()) - set(base.state_dict()),
            {'count_head.weight', 'count_head.bias'},
        )
        for name, value in base.state_dict().items():
            torch.testing.assert_close(model.state_dict()[name], value, rtol=0, atol=0)
        with torch.inference_mode():
            actual, _ = actor_outputs(model, self.states)
            expected, _ = actor_outputs(base, self.states)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    @torch.inference_mode()
    def test_new_actor_counts_are_bounded_scalar_forecasts(self):
        for architecture in ('LocalEquiv_K', 'CrossPool_K'):
            with self.subTest(architecture=architecture):
                logits, count = actor_outputs(seeded_actor(architecture).eval(), self.states)
                self.assertEqual(logits.shape, (4, *CASE_SHAPE))
                self.assertEqual(count.shape, (4,))
                self.assertTrue(torch.all((0 <= count) & (count <= 30)))

    def test_cross_pool_block_matches_the_requested_fusion_shape(self):
        model = seeded_actor('CrossPool_K')
        cross_site = model.cross_site
        self.assertIsInstance(cross_site, _CrossPoolBlock)
        self.assertEqual((cross_site.fusion[0].in_features,
                          cross_site.fusion[0].out_features), (3 * 64, 64))
        self.assertEqual((cross_site.fusion[2].in_features,
                          cross_site.fusion[2].out_features), (64, 64))
        self.assertIsInstance(cross_site.fusion_norm, torch.nn.LayerNorm)
        self.assertEqual(cross_site.fusion_norm.normalized_shape, (64,))
        self.assertIsInstance(cross_site.output_norm, torch.nn.LayerNorm)
        self.assertEqual(cross_site.output_norm.normalized_shape, (64,))
        # Only the cross-site block is replaced; the rest of HierAttn is reused.
        base = seeded_actor('HierAttn')

        def outside_cross_site(module):
            return {name for name in module.state_dict() if not name.startswith('cross_site.')}

        self.assertEqual(outside_cross_site(model), outside_cross_site(base))

    @torch.inference_mode()
    def test_site_and_independent_user_permutations(self):
        site_identity = np.arange(NUM_BS)
        user_identity = np.broadcast_to(np.arange(NUM_USERS), CASE_SHAPE)
        rng = np.random.default_rng(155)
        site_orders = [np.array(order) for order in permutations(site_identity)]
        user_orders = [
            np.stack([rng.permutation(NUM_USERS) for _ in site_identity])
            for _ in range(2)
        ]
        for architecture in ACTORS:
            model = seeded_actor(architecture).eval()
            logits, count = actor_outputs(model, self.states)
            for sites in site_orders:
                for users in (user_identity, *user_orders):
                    with self.subTest(architecture=architecture, sites=tuple(sites),
                                      independent_users=users is not user_identity):
                        actual, actual_count = actor_outputs(
                            model, pack_inputs(permuted_cases(self.cases, sites, users))
                        )
                        expected = np.take_along_axis(
                            logits.numpy()[:, sites], users[None], axis=2
                        )
                        torch.testing.assert_close(
                            actual, torch.from_numpy(expected), rtol=1e-5, atol=1e-6
                        )
                        if count is not None:
                            torch.testing.assert_close(
                                actual_count, count, rtol=1e-6, atol=1e-6
                            )

    @torch.inference_mode()
    def test_perturbing_sites_one_and_two_leaves_site_zero_logits(self):
        changed = [block.copy() for block in self.cases[0]]
        for target, source in zip(changed, self.cases[1]):
            target[1] = source[1]
            target[2] = source[2]
        changed_states = pack_inputs([changed])
        for architecture in ACTORS:
            with self.subTest(architecture=architecture):
                model = seeded_actor(architecture).eval()
                baseline, _ = actor_outputs(model, pack_inputs([self.cases[0]]))
                actual, _ = actor_outputs(model, changed_states)
                difference = (actual[:, 0] - baseline[:, 0]).abs().max()
                if architecture in ('LocalEquiv', 'LocalEquiv_K'):
                    self.assertEqual(difference.item(), 0.0)
                else:
                    self.assertGreater(difference.item(), 1e-6)

    @torch.inference_mode()
    def test_local_equiv_k_count_head_cannot_change_logits(self):
        model = seeded_actor('LocalEquiv_K').eval()
        reference, _ = actor_outputs(model, self.states)
        model.count_head.weight.zero_()
        for bias, expected in ((-1000.0, 0.0), (1000.0, 30.0)):
            with self.subTest(bias=bias):
                model.count_head.bias.fill_(bias)
                logits, count = actor_outputs(model, self.states)
                torch.testing.assert_close(logits, reference, rtol=0, atol=0)
                torch.testing.assert_close(
                    count, torch.full_like(count, expected), rtol=0, atol=0
                )

    def test_local_equiv_k_count_loss_backpropagates_through_shared_layers(self):
        model = seeded_actor('LocalEquiv_K')
        _, count = actor_outputs(model, self.states)
        count.sum().backward()
        for name in ('site_encoder', 'intra_site'):
            with self.subTest(module=name):
                self.assertTrue(any(
                    parameter.grad is not None and torch.count_nonzero(parameter.grad).item() > 0
                    for parameter in getattr(model, name).parameters()
                ))
        for name, parameter in model.count_head.named_parameters():
            with self.subTest(count_parameter=name):
                self.assertIsNotNone(parameter.grad)
                self.assertGreater(torch.count_nonzero(parameter.grad).item(), 0)
        for name, parameter in model.logit_head.named_parameters():
            with self.subTest(logit_parameter=name):
                self.assertIsNone(parameter.grad)


if __name__ == '__main__':
    unittest.main()
