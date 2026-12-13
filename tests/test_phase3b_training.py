"""CPU-only checks of the Phase 3B teacher split and training controls."""

import unittest

import numpy as np
import torch

from analysis import phase3b_train as train, phase3b_inputs as inputs, phase3b_model as model


class Phase3bTrainingTest(unittest.TestCase):
    def test_every_model_seed_uses_the_same_complete_teacher_split(self):
        scenarios = ('A0', 'A1', 'A2', 'A3', 'A4', 'B0', 'B1', 'B2')
        rng = np.random.default_rng(20261205)
        positions = rng.permutation(np.arange(8 * 10 * 512, dtype=np.int64)).reshape(8, 10, 512)
        episodes = {(s, r): positions[i, r].copy()
                    for i, s in enumerate(scenarios) for r in range(10)}
        expected = (
            ('train', list(range(7)), 28_672, np.sort(positions[:, :7].ravel())),
            ('validation', [7, 8, 9], 12_288, np.sort(positions[:, 7:].ravel())),
        )

        for seed in (42, 123, 456, 789, 1000):
            with self.subTest(seed=seed):
                rows, metadata = train._split(inputs, episodes, seed)
                for name, replicates, size, indices in expected:
                    with self.subTest(split=name):
                        actual = rows[name]
                        self.assertEqual(actual.shape, (size,))
                        self.assertTrue(np.issubdtype(actual.dtype, np.integer))
                        np.testing.assert_array_equal(np.sort(actual), indices)
                        self.assertCountEqual(metadata[f'{name}_replicates'], replicates)

    def test_evaluate_masks_unavailable_quotas_and_accounts_for_mandatory(self):
        class FixedHead(torch.nn.Module):
            def __init__(self, logits):
                super().__init__()
                self.register_buffer('logits', logits)

            def forward(self, sites, n=None):
                return self.logits

        sites = torch.zeros((128, 3, 64), device='cpu')
        n = torch.tensor([[2, 0, 3], [1, 2, 2], [0, 1, 2], [10, 2, 1]],
                         dtype=torch.long, device='cpu').repeat(32, 1)
        y = torch.tensor([[1, 0, 2], [0, 1, 1], [0, 0, 0], [10, 0, 0]],
                         dtype=torch.long, device='cpu').repeat(32, 1)
        winners = torch.tensor([[1, 0, 2], [1, 2, 0], [0, 1, 1], [10, 0, 1]],
                               dtype=torch.long, device='cpu').repeat(32, 1)
        logits = torch.zeros((128, 3, 11), device='cpu')
        logits.scatter_(-1, winners.unsqueeze(-1), 20.0)
        logits.masked_fill_(torch.arange(11, device='cpu') > n.unsqueeze(-1), 40.0)

        forecast = np.tile([5.2, 1.2, 9.0, 10.8], 32)
        mandatory = np.tile([2, 3, 1, 1], 32)
        metrics = train._evaluate(FixedHead(logits), model,
                                  (sites, n, y, forecast, mandatory, n.numpy(), y.numpy()))

        # Teacher totals are 3, 2, 0, 10. K0 gives 3, 0, 3, 10 and KQ gives 3, 3, 2, 11.
        # Six of the twelve station labels miss the winning class by a logit gap of 20.
        expected = dict(ce=10.0, k0_mae=1.25, kq_mae=1.0, vector_hit_rate=0.25,
                        station_0_argmax_hit_rate=0.75, station_1_argmax_hit_rate=0.50,
                        station_2_argmax_hit_rate=0.25)
        for key, value in expected.items():
            with self.subTest(metric=key):
                self.assertAlmostEqual(metrics[key], value, places=5)

    def test_training_controls(self):
        expected = dict(epochs=30, batch_size=128, learning_rate=1e-3, weight_decay=1e-4,
                        optimizer='AdamW', gradient_clip=1)
        for key, value in expected.items():
            with self.subTest(control=key):
                self.assertEqual(train.TRAIN[key], value)


if __name__ == '__main__':
    unittest.main()
