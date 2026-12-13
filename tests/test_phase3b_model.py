"""CPU checks for the Phase 3B quota head and first-round routing masks."""

from copy import deepcopy
from itertools import permutations, product
import unittest

import numpy as np
import torch

from analysis import phase3b_model as model
from analysis.scale_3x10_topk_decoder import TopKDecoder
from tests.test_equivariant_actor import pack_inputs, sample_inputs
from tests.test_v2_actors import seeded_actor


def _decoder(routes, logits):
    # D allows both offload routes, S and B force one, L is local, and - has no work.
    return TopKDecoder(logits, routes == 'L', (routes != '-') * 12e6,
                       sat_ok=np.isin(routes, ('D', 'S')), bs_ok=np.isin(routes, ('D', 'B')))


class QuotaHeadTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cls.cases = [sample_inputs(seed) for seed in (210, 211)]
        cls.states = pack_inputs(cls.cases)

    @torch.inference_mode()
    def test_backbone_matches_real_hierattn_forward_exactly(self):
        from analysis import p0_experiment as p0
        from analysis import phase3a_policy

        weight = phase3a_policy.weights()[42]
        actor = p0.bound_model(p0.M2, weight).eval()
        captured_sites = []

        def capture_sites(_module, _args, output):
            captured_sites.append(output)

        with actor.cross_site.register_forward_hook(capture_sites):
            expected_logits, expected_k = actor(self.states)
        logits, k_hat, sites = model.backbone_outputs(actor, self.states)
        self.assertEqual(sites.shape, (2, 3, 64))
        torch.testing.assert_close(logits, expected_logits, rtol=0, atol=0)
        torch.testing.assert_close(k_hat, expected_k, rtol=0, atol=0)
        torch.testing.assert_close(sites, captured_sites[0], rtol=0, atol=0)

    def test_head_parameters_are_independent_and_hash_tracks_weights(self):
        actor = seeded_actor('HierAttn').eval()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            head = model.QuotaHead().cpu()
        self.assertIsInstance(head, torch.nn.Module)
        params = tuple(head.parameters())
        self.assertTrue(params)
        self.assertTrue(all(param.requires_grad for param in params))
        self.assertTrue({param.data_ptr() for param in params}.isdisjoint(
            param.data_ptr() for param in actor.parameters()))

        with torch.no_grad():
            _, _, sites = model.backbone_outputs(actor, self.states)
        raw = head(sites)
        self.assertEqual(raw.shape, (2, 3, 11))
        self.assertTrue(torch.isfinite(raw).all())
        raw.square().mean().backward()
        self.assertTrue(any(param.grad is not None and torch.count_nonzero(param.grad)
                            for param in params))
        digest = model.head_hash(head)
        self.assertRegex(digest, r'^[0-9a-fA-F]{64}$')
        self.assertEqual(model.head_hash(head), digest)
        changed = deepcopy(head)
        self.assertEqual(model.head_hash(changed), digest)
        with torch.no_grad():
            next(changed.parameters()).add_(1)
        self.assertNotEqual(model.head_hash(changed), digest)

    @torch.inference_mode()
    def test_station_and_within_station_user_permutations(self):
        actor = seeded_actor('HierAttn').eval()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            head = model.QuotaHead().cpu().eval()
        n = torch.tensor([[0, 4, 10], [7, 2, 5]])
        logits, k_hat, sites = model.backbone_outputs(actor, self.states)
        raw = head(sites)
        probs = model.probabilities(raw, n)
        mu = model.expectations(probs)
        identity = np.broadcast_to(np.arange(10), (3, 10))
        rng = np.random.default_rng(43)
        user_order = np.stack([rng.permutation(10) for _ in range(3)])

        for order in permutations(range(3)):
            station = list(order)
            for users in (identity, user_order):
                with self.subTest(stations=order, permute_users=users is user_order):
                    cases = [tuple(np.take_along_axis(field[station], users, axis=1)
                                   if field.ndim == 2 else field[station] for field in case)
                             for case in self.cases]
                    actual, count, tokens = model.backbone_outputs(actor, pack_inputs(cases))
                    expected = logits[:, station].gather(2, torch.as_tensor(users.copy()).expand_as(logits))
                    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
                    torch.testing.assert_close(count, k_hat, rtol=1e-5, atol=1e-5)
                    torch.testing.assert_close(tokens, sites[:, station], rtol=1e-5, atol=1e-5)
                    quota_logits = head(tokens)
                    quota_probs = model.probabilities(quota_logits, n[:, station])
                    torch.testing.assert_close(quota_logits, raw[:, station], rtol=1e-5, atol=1e-5)
                    torch.testing.assert_close(quota_probs, probs[:, station])
                    torch.testing.assert_close(model.expectations(quota_probs), mu[:, station])

    def test_legal_classes_expectations_and_cross_entropy_include_zero_capacity(self):
        n = torch.tensor([[0, 2, 10], [1, 0, 5]])
        y = torch.tensor([[0, 2, 7], [0, 0, 2]])
        classes = torch.arange(11)
        legal = classes <= n.unsqueeze(-1)
        raw = (torch.arange(66, dtype=torch.float32).reshape(2, 3, 11) / 13)
        raw = torch.where(legal, raw, 1000.).requires_grad_()
        masked = model.masked_logits(raw, n)
        torch.testing.assert_close(masked[legal], raw[legal], rtol=0, atol=0)
        probs = model.probabilities(raw, n)
        torch.testing.assert_close(probs, masked.softmax(dim=-1))
        self.assertEqual(torch.count_nonzero(probs[~legal]).item(), 0)

        expected_loss, expected_mu = [], []
        for row, capacity, target in zip(raw.detach().flatten(0, 1), n.flatten(), y.flatten()):
            allowed = row[:capacity.item() + 1]
            expected_loss.append(allowed.logsumexp(dim=0) - allowed[target])
            expected_mu.append(allowed.softmax(dim=0) @ classes[:len(allowed)].to(row))
        mu = model.expectations(probs)
        torch.testing.assert_close(mu, torch.stack(expected_mu).reshape_as(n))
        torch.testing.assert_close(probs[n == 0], torch.eye(11)[0].expand(2, 11), rtol=0, atol=0)
        self.assertEqual(torch.count_nonzero(mu[n == 0]).item(), 0)

        loss = model.quota_loss(raw, n, y)
        torch.testing.assert_close(loss, torch.stack(expected_loss).mean())
        loss.backward()
        self.assertTrue(torch.isfinite(raw.grad).all())
        self.assertEqual(torch.count_nonzero(raw.grad[~legal]).item(), 0)
        self.assertEqual(torch.count_nonzero(raw.grad[n == 0]).item(), 0)
        self.assertGreater(torch.count_nonzero(raw.grad[n > 0]).item(), 0)
        zeros = torch.zeros_like(n)
        self.assertEqual(model.quota_loss(raw.detach(), zeros, zeros).item(), 0.)


class QuotaRoutingTest(unittest.TestCase):
    def setUp(self):
        self.routes = np.array(list(map(list, ('DLDSBD----', 'BLD-SDL---', 'DD-BDLD---'))))
        self.logits = np.zeros((3, 10))
        self.logits[0, [0, 2, 5]] = [9, 4, 6]
        self.logits[1, [2, 5]] = [8, 3]
        self.logits[2, [0, 1, 4, 6]] = [7, 2, 1, 5]
        self.topk = _decoder(self.routes, self.logits)

    def test_optional_totals_round_half_even_before_clipping(self):
        n = np.array([3, 0, 4])
        for forecast, mandatory, mu, expected in (
            (2.5, 1, [1.25, 0, 1.25], (1, 2)),
            (3.5, 1, [1.75, 0, 1.75], (3, 4)),
            (4.5, 3, [2.25, 0, 2.25], (1, 4)),
            (0.5, 3, [0.25, 0, 0.25], (0, 0)),
            (14.5, 1, [3., 0, 4.], (7, 7)),
        ):
            with self.subTest(forecast=forecast, mandatory=mandatory, mu=mu):
                self.assertEqual(model.optional_totals(forecast, mandatory, n, np.array(mu)), expected)
        self.assertEqual(model.optional_totals(15., 3, np.zeros(3, dtype=int), np.zeros(3)), (0, 0))

    def test_allocation_is_integer_optimal_against_exhaustive_search(self):
        n = self.topk.optional.sum(axis=1)
        feasible = np.array(list(product(*(range(capacity + 1) for capacity in n))))
        for mu in (np.array([0.25, 1.75, 2.5]), np.array([2.75, 0.25, 0.5]), n.astype(float)):
            for k in range(n.sum() + 1):
                with self.subTest(mu=mu, k=k):
                    q = model.allocate(k, mu, self.topk, self.logits)
                    self.assertIsInstance(q, np.ndarray)
                    self.assertEqual(q.shape, (3,))
                    self.assertTrue(np.issubdtype(q.dtype, np.integer))
                    self.assertTrue(np.all((0 <= q) & (q <= n)))
                    self.assertEqual(q.sum(), k)
                    alternatives = feasible[feasible.sum(axis=1) == k]
                    optimum = np.square(alternatives - mu).sum(axis=1).min()
                    self.assertAlmostEqual(np.square(q - mu).sum(), optimum)

    def test_allocation_ties_use_next_optional_logit_then_station_id(self):
        routes = np.tile(list('L-D-D-----'), (3, 1))
        logits = np.zeros((3, 10))
        logits[:, 2] = [30, 40, 20]
        logits[:, 4] = [4, 2, 6]
        mu = np.ones(3)
        np.testing.assert_array_equal(model.allocate(4, mu, _decoder(routes, logits), logits), [1, 1, 2])
        logits[:, 4] = 6
        np.testing.assert_array_equal(model.allocate(4, mu, _decoder(routes, logits), logits), [2, 1, 1])

    def test_station_prefix_preserves_fixed_routes_and_user_order(self):
        q = np.array([2, 1, 3])
        expected = (~np.isin(self.routes, ('L', 'S'))).astype(np.uint8)
        for station, users in enumerate(([0, 5], [2], [0, 6, 1])):
            expected[station, users] = 0
        actual = model.station_mask(self.topk, q)
        self.assertTrue(self.topk.is_legal(actual))
        np.testing.assert_array_equal(actual, expected)

        stations = [2, 0, 1]
        rng = np.random.default_rng(43)
        users = np.stack([rng.permutation(10) for _ in stations])
        permuted = _decoder(np.take_along_axis(self.routes[stations], users, axis=1),
                            np.take_along_axis(self.logits[stations], users, axis=1))
        np.testing.assert_array_equal(model.station_mask(permuted, q[stations]),
                                      np.take_along_axis(expected[stations], users, axis=1))

    def test_empty_all_local_forced_routes_and_single_optional_station(self):
        logits = np.zeros((3, 10))
        for rows in (('LLLLLLLLLL',) * 3, ('----------', 'SBL-------', 'LSB-------')):
            with self.subTest(routes=rows):
                routes = np.array(list(map(list, rows)))
                topk = _decoder(routes, logits)
                q = model.allocate(0, np.zeros(3), topk, logits)
                expected = (~np.isin(routes, ('L', 'S'))).astype(np.uint8)
                np.testing.assert_array_equal(q, [0, 0, 0])
                np.testing.assert_array_equal(model.station_mask(topk, q), expected)
                for quotas in (None, q):
                    batch = model.candidate_batch(topk, 0, quotas)
                    self.assertEqual(len(batch), 1)
                    np.testing.assert_array_equal(batch[0], expected)

        routes = np.array(list(map(list, ('----------', 'BDDS------', 'LLLLLLLLLL'))))
        topk = _decoder(routes, logits)
        for k in range(3):
            with self.subTest(single_station_k=k):
                q = model.allocate(k, np.array([0., 1.5, 0.]), topk, logits)
                np.testing.assert_array_equal(q, [0, k, 0])
                np.testing.assert_array_equal(model.station_mask(topk, q), topk.prefix(k))

    def test_first_round_replaces_only_k_and_keeps_counts_order_and_budget(self):
        from analysis.v2_hybrid_search import BUDGET

        topk = self.topk
        n = topk.optional.sum(axis=1)
        available = int(n.sum())
        for k in range(available + 1):
            with self.subTest(k=k):
                global_batch = model.candidate_batch(topk, k)
                same_q = np.count_nonzero(topk.optional & (topk.prefix(k) == 0), axis=1)
                q = model.allocate(k, np.array([0.25, 1.75, 3.5]), topk, self.logits)
                station_batch = model.candidate_batch(topk, k, q)
                same_batch = model.candidate_batch(topk, k, same_q)
                counts = [topk.optional_count(mask) for mask in global_batch]
                for batch in (global_batch, station_batch, same_batch):
                    self.assertIsInstance(batch, list)
                    self.assertEqual([topk.optional_count(mask) for mask in batch], counts)
                self.assertEqual(counts[0], 0)
                self.assertEqual(counts.count(k), 1)
                self.assertEqual(len(counts), len(set(counts)))
                self.assertLessEqual(len(counts), min(5, BUDGET))
                if k < 7:
                    slots = (0, k - 1, k, k + 1, k + 2)
                    self.assertEqual(counts, list(dict.fromkeys(max(0, size) for size in slots)))
                replacement = model.station_mask(topk, q)
                if k == 4:
                    self.assertFalse(np.array_equal(replacement, topk.prefix(k)))
                for count, global_mask, station_mask, same_mask in zip(
                    counts, global_batch, station_batch, same_batch, strict=True
                ):
                    np.testing.assert_array_equal(global_mask, topk.prefix(count))
                    np.testing.assert_array_equal(same_mask, global_mask)
                    np.testing.assert_array_equal(station_mask, replacement if count == k else global_mask)

        np.testing.assert_array_equal(model.station_mask(topk, np.zeros(3, dtype=int)), topk.prefix(0))
        np.testing.assert_array_equal(model.station_mask(topk, n), topk.prefix(available))


if __name__ == '__main__':
    unittest.main()
