"""Check the production feature layout and actor symmetry on the gated GPU."""

from itertools import permutations
import os
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from core.models.dnn_model import get_input_vector
from core.models.equivariant_actor import EquivariantOffloadingActor, unpack_offloading_state


NUM_BS = 3
NUM_USERS = 10
CASE_SHAPE = (NUM_BS, NUM_USERS)


def sample_inputs(seed):
    rng = np.random.default_rng(seed)
    return (
        rng.uniform(7e6, 17e6, CASE_SHAPE),
        rng.uniform(0, 40e6, CASE_SHAPE),
        rng.uniform(0, 20e6, CASE_SHAPE),
        rng.uniform(0, 360, NUM_BS),
        rng.uniform(0, 5, NUM_BS),
        rng.uniform(1e6, 2e8, CASE_SHAPE),
        rng.uniform(1e7, 8e7, CASE_SHAPE),
        rng.uniform(0.005, 0.040, CASE_SHAPE),
    )


def pack_inputs(cases):
    return torch.stack([get_input_vector(*case)[0] for case in cases])


class OffloadingStateLayoutTests(unittest.TestCase):
    def test_feature_layout_matches_production_packer(self):
        load, q_bs, q_sat, energy, time_left, r_bs, r_sat, propagation = sample_inputs(210)
        r_sat[1, 5] = 0.0
        packed = get_input_vector(load, q_bs, q_sat, energy, time_left, r_bs, r_sat, propagation)
        self.assertEqual(packed.shape, (NUM_BS, 186))
        torch.testing.assert_close(packed, packed[0].expand_as(packed), rtol=0, atol=0)
        users, stations = unpack_offloading_state(packed[0], NUM_BS, NUM_USERS)
        self.assertEqual(users.shape, (1, NUM_BS, NUM_USERS, 6))
        self.assertEqual(stations.shape, (1, NUM_BS, 2))
        transfer = np.divide(load, r_sat, out=np.full_like(load, np.inf), where=r_sat > 0)
        satellite_time = np.maximum(0, 5 - propagation - transfer) / 5
        expected_users = np.stack(
            (load / 1e6, q_bs / 1e6, q_sat / 1e6, r_bs / 2e7, r_sat / 1e7, satellite_time), axis=-1
        )
        expected_stations = np.stack((energy / 10, time_left), axis=-1)
        np.testing.assert_array_equal(users[0].numpy(), expected_users.astype(np.float32))
        np.testing.assert_array_equal(stations[0].numpy(), expected_stations.astype(np.float32))
        self.assertEqual(users[0, 1, 5, 5].item(), 0.0)

    def test_rejects_repeated_state_tensor_instead_of_ignoring_an_axis(self):
        with self.assertRaisesRegex(ValueError, "186"):
            unpack_offloading_state(torch.zeros(4, NUM_BS, 186), NUM_BS, NUM_USERS)


class CandidateRoundoffTests(unittest.TestCase):
    def setUp(self):
        from analysis.scale_3x10_equivariant_trajectory import LIMIT_NAMES

        self.cfg = SimpleNamespace(I=2, J=2, f_max_BS=4.0, f_max_Sat=2.0,
                                   E_max_Sat=1.0, phi=1.0, kappa2=1.0)
        self.counts = dict.fromkeys(LIMIT_NAMES, 0)
        self.excess = dict.fromkeys(LIMIT_NAMES, 0.0)

    def test_bs_boundary_and_outside_solver_tolerance(self):
        from analysis.scale_3x10_equivariant_trajectory import cap_bs_frequencies

        raw = np.array([[2.0, 2.0 + 1e-10, 1.0, 1.0], [0.0, 4.0, 1.0, 1.0]])
        capped = cap_bs_frequencies(self.cfg, raw, self.counts, self.excess)
        self.assertLessEqual(capped[0, :2].sum(), self.cfg.f_max_BS)
        np.testing.assert_array_equal(capped[1], raw[1])
        self.assertEqual(self.counts['bs_frequency'], 1)
        raw[0, 1] += 1e-6
        with self.assertRaisesRegex(RuntimeError, 'original solver tolerance'):
            cap_bs_frequencies(self.cfg, raw, self.counts, self.excess)

    def test_satellite_energy_and_frequency_boundaries(self):
        from analysis.scale_3x10_equivariant_trajectory import cap_sat_frequencies

        raw = np.array([[1.0 + 2e-11, 0.0], [1.5, 0.50000000005]])
        work = np.array([[1.0, 1.0], [0.01, 0.01]])
        available = np.full_like(work, 3.0)
        capped = cap_sat_frequencies(self.cfg, raw, work, available, self.counts, self.excess)
        energy = np.sum(capped ** 2 * np.minimum(work, capped * available), axis=1)
        self.assertTrue(np.all(energy <= self.cfg.E_max_Sat))
        self.assertTrue(np.all(capped.sum(axis=1) <= self.cfg.f_max_Sat))
        self.assertEqual(self.counts['sat_energy'], 1)
        self.assertEqual(self.counts['sat_frequency'], 1)


@unittest.skipUnless(os.environ.get("LDA_GPU_GATE_LOG"), "requires the host formal GPU gate")
class EquivariantActorGPUTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from analysis.scale_3x10_trajectory import assert_pinned_cuda

        assert_pinned_cuda(SimpleNamespace(dnn_device="cuda:0"))
        torch.manual_seed(765)
        cls.model = EquivariantOffloadingActor().cuda().eval()
        cls.cases = [sample_inputs(seed) for seed in range(4)]

    def logits(self, cases):
        with torch.inference_mode():
            return self.model(pack_inputs(cases).cuda()).cpu().numpy()

    def check_orders(self, orders, description):
        reference = self.logits(self.cases)
        error = 0.0
        for stations, users in orders:
            permuted_cases = [
                tuple(np.take_along_axis(x[stations], users, axis=1) if x.ndim == 2 else x[stations]
                      for x in case)
                for case in self.cases
            ]
            expected = np.take_along_axis(reference[:, stations], users[None], axis=2)
            difference = np.max(np.abs(self.logits(permuted_cases) - expected))
            error = max(error, float(difference))
        print(f"{description} max_abs_diff={error:.9g}", flush=True)
        self.assertLess(error, 1e-5)

    def test_independent_user_permutations_each_station(self):
        rng = np.random.default_rng(1970)
        orders = [
            (np.arange(NUM_BS), np.stack([rng.permutation(NUM_USERS) for _ in range(NUM_BS)]))
            for _ in range(12)
        ]
        self.check_orders(orders, "UE permutation")

    def test_all_base_station_permutations(self):
        users = np.broadcast_to(np.arange(NUM_USERS), CASE_SHAPE)
        orders = [(np.array(stations), users) for stations in permutations(range(NUM_BS))]
        self.check_orders(orders, "BS permutation")

    def test_rf_zero_rates_remain_finite(self):
        all_unavailable = list(sample_inputs(17))
        all_unavailable[5][:] = 0.0
        all_unavailable[6][:] = 0.0
        mixed = list(sample_inputs(19))
        mixed[6][:, ::2] = 0.0
        logits = self.logits([all_unavailable, mixed])
        self.assertEqual(logits.shape, (2, NUM_BS, NUM_USERS))
        self.assertTrue(np.isfinite(logits).all())

    def test_shared_parameter_count(self):
        self.assertEqual(sum(p.numel() for p in self.model.parameters()), 36_353)


if __name__ == "__main__":
    unittest.main()
