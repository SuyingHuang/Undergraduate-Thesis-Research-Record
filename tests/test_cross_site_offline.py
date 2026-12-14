"""CPU-only tests for the cross-site offline comparison and its artifacts."""

from __future__ import annotations

import csv
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from analysis import cross_site_offline as cross
from analysis import v2_milestone2_offline as m2
from analysis.scale_3x10_topk_offline import ranking_metrics
from core.models.dnn_model import get_input_vector
from core.models.v2_actors import HierarchicalEquivariantActor, LocalEquivariantActor


DEVICE = 'cpu'


def synthetic_dataset(frames=6, seed=7):
    """Build a small, physically feasible packed validation split."""
    rng = np.random.default_rng(seed)
    shape = (frames, 3, 10)
    load = rng.uniform(7e6, 17e6, shape)
    q_bs = rng.uniform(0, 40e6, shape)
    q_sat = rng.uniform(0, 20e6, shape)
    energy = rng.uniform(0, 180, (frames, 3))
    time_left = rng.uniform(0, 5, (frames, 3))
    r_bs = rng.uniform(2e7, 2e8, shape)
    r_sat = rng.uniform(1e7, 8e7, shape)
    propagation = rng.uniform(0.005, 0.04, shape)
    states = torch.stack([
        get_input_vector(load[i], q_bs[i], q_sat[i], energy[i], time_left[i],
                         r_bs[i], r_sat[i], propagation[i])
        for i in range(frames)])
    targets = rng.integers(0, 2, shape).astype(np.int8)
    mask = np.ones(shape, dtype=bool)
    return states.numpy(), targets, mask


def empty_dataset(frames):
    state_dim = 3 * 10 * 6 + 3 * 2
    states = np.zeros((frames, 1, state_dim), dtype=np.float32)
    targets = np.zeros((frames, 3, 10), dtype=np.int8)
    mask = np.ones((frames, 3, 10), dtype=bool)
    return states, targets, mask


class ActorTests(unittest.TestCase):
    def test_make_actor_delegates_registered_and_old_architectures(self):
        self.assertIsInstance(cross.make_actor('LocalEquiv'), LocalEquivariantActor)
        self.assertIsInstance(cross.make_actor('HierAttn'), HierarchicalEquivariantActor)
        for name in cross.NEW_ARMS:
            with self.subTest(name=name):
                with patch.object(cross.v2_actors, 'make_actor',
                                  wraps=cross.v2_actors.make_actor) as factory:
                    self.assertIsInstance(cross.make_actor(name), torch.nn.Module)
                    factory.assert_called_once_with(name)
        with self.assertRaisesRegex(ValueError, 'unknown cross-site arm'):
            cross.make_actor('ResMLP_K')

    def test_new_architecture_patch_lifts_m2_restrictions_and_restores_them(self):
        before = (m2.NEW_ARCHITECTURES, m2.make_actor, m2.validate_outputs)
        with cross._new_architecture_support():
            self.assertEqual(set(m2.NEW_ARCHITECTURES),
                             set(before[0]) | set(cross.NEW_ARMS))
            self.assertIs(m2.make_actor, cross.make_actor)
            self.assertIs(m2.validate_outputs, cross.validate_outputs)
        self.assertEqual((m2.NEW_ARCHITECTURES, m2.make_actor, m2.validate_outputs), before)

    def test_fit_model_accepts_new_count_head_architectures(self):
        train = empty_dataset(cross.BATCH_SIZE)
        validation = empty_dataset(3 * cross.HOLDOUT_FRAMES)
        with cross._new_architecture_support():
            model, ranking, details = m2.fit_model(
                'LocalEquiv_K', 42, train, validation, epochs=1, device=DEVICE)
        self.assertEqual(details['optimizer_steps'], 1)
        self.assertEqual(len(details['history']), 2)
        self.assertEqual(len(ranking), 4)
        self.assertEqual([row['validation_teacher_seed'] for row in ranking],
                         [None, 7042, 7123, 7456])
        self.assertTrue(all(row['count_mae'] is not None and row['count_mae'] > 0
                            for row in ranking))
        self.assertFalse(model.training)

    def test_output_contract_allows_each_count_head_and_only_those(self):
        logits = torch.zeros(2, 3, 10)
        count = torch.ones(2)
        for name in cross.COUNT_HEAD_ARMS:
            cross.validate_outputs(logits, count, 2, name)
        cross.validate_outputs(logits, None, 2, 'LocalEquiv')
        for name, value in (('LocalEquiv', count), ('HierAttn', None),
                            ('LocalEquiv_K', None), ('CrossPool_K', None)):
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, 'unexpected actor output'):
                    cross.validate_outputs(logits, value, 2, name)


class MetricTests(unittest.TestCase):
    def test_expected_counts_delegate_to_m3_eligible_expected_count(self):
        dataset = synthetic_dataset(frames=3)
        logits = np.zeros((3, 3, 10))
        with patch('analysis.v2_milestone3_policy.expected_leo_count',
                   return_value=4.5) as expected:
            values = cross.expected_leo_counts(dataset, logits)
        self.assertEqual(expected.call_count, 3)
        np.testing.assert_allclose(values, 4.5)

    def test_evaluate_model_reports_pooled_metrics_and_synchronized_timing(self):
        dataset = synthetic_dataset(frames=5)
        model = cross.make_actor('HierAttn').eval()
        result = cross.evaluate_model(model, 'HierAttn', dataset, device=DEVICE)
        states, _, _ = m2.to_tensors(dataset, DEVICE)
        scores, _ = m2.validation_predictions(model, states, 'HierAttn')
        expected = ranking_metrics(scores, dataset[1], dataset[2])
        self.assertEqual(set(result), {'ap', 'top5', 'mae', 'mean_ms', 'p95_ms'})
        self.assertTrue(all(math.isfinite(value) for value in result.values()))
        self.assertAlmostEqual(result['ap'], expected['average_precision'])
        self.assertAlmostEqual(result['top5'], expected['top5_precision'])
        self.assertGreaterEqual(result['mean_ms'], 0)
        self.assertGreaterEqual(result['p95_ms'], 0)

    def test_evaluate_local_equiv_uses_m3_expected_counts(self):
        dataset = synthetic_dataset(frames=4)
        model = cross.make_actor('LocalEquiv')
        result = cross.evaluate_model(model, 'LocalEquiv', dataset, device=DEVICE)
        self.assertEqual(set(result), {'ap', 'top5', 'mae', 'mean_ms', 'p95_ms'})
        self.assertTrue(all(math.isfinite(value) for value in result.values()))
        self.assertGreaterEqual(result['mae'], 0)

    def test_time_validation_measures_batch_one_on_every_sample(self):
        dataset = synthetic_dataset(frames=4)
        model = cross.make_actor('CrossPool_K')
        timing = cross.time_validation(model, dataset, 'CrossPool_K', device=DEVICE, warmup=2)
        self.assertEqual(len(timing['raw_ms']), 4)
        self.assertAlmostEqual(timing['mean_ms'], float(np.mean(timing['raw_ms'])))
        self.assertAlmostEqual(timing['p95_ms'], float(np.percentile(timing['raw_ms'], 95)))


class ArtifactTests(unittest.TestCase):
    def test_pure_state_manifest_roundtrip_and_tamper_detection(self):
        with tempfile.TemporaryDirectory() as directory:
            out = cross._prepare_out(Path(directory) / 'out')
            torch.manual_seed(31)
            model = cross.make_actor('LocalEquiv_K')
            entry = cross.save_weight(out, 'LocalEquiv_K', 42, model, source='unit')
            cross.write_weight_manifest(out, [entry])
            path = out / entry['file']
            state = torch.load(path, map_location='cpu', weights_only=True)
            self.assertIsInstance(state, dict)
            self.assertTrue(all(torch.is_tensor(value) for value in state.values()))

            loaded = cross.load(out, 'LocalEquiv_K', 42, device=DEVICE)
            self.assertFalse(loaded.training)
            for key, value in model.state_dict().items():
                torch.testing.assert_close(loaded.state_dict()[key], value)

            original = path.read_bytes()
            path.write_bytes(original + b'tampered')
            with self.assertRaisesRegex(ValueError, 'receipt'):
                cross.load(out, 'LocalEquiv_K', 42, device=DEVICE)
            path.write_bytes(original)

            manifest_path = out / 'weights' / 'manifest.json'
            manifest = json.loads(manifest_path.read_text())
            key = next(iter(manifest['weights']))
            manifest['weights'][key]['tensor_sha256'] = '0' * 64
            cross._write_json(manifest_path, manifest)
            with self.assertRaisesRegex(ValueError, 'tensor signature'):
                cross.load(out, 'LocalEquiv_K', 42, device=DEVICE)

    def test_summary_csv_has_the_exact_requested_schema(self):
        rows = [
            {'name': 'LocalEquiv', 'seed': 42, 'params': 70_657, 'ap': 0.5,
             'top5': 0.4, 'mae': 1.25, 'mean_ms': 0.3, 'p95_ms': 0.5},
            {'name': 'HierAttn', 'seed': 42, 'params': 70_722, 'ap': 0.6,
             'top5': 0.5, 'mae': 0.75, 'mean_ms': 0.2, 'p95_ms': 0.4},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'offline_summary.csv'
            receipt = cross.write_summary_csv(path, rows)
            with path.open(newline='') as stream:
                reader = csv.DictReader(stream)
                self.assertEqual(tuple(reader.fieldnames), cross.SUMMARY_FIELDS)
                parsed = list(reader)
            self.assertEqual(len(parsed), 2)
            self.assertEqual([row['name'] for row in parsed], ['LocalEquiv', 'HierAttn'])
            self.assertEqual([int(row['seed']) for row in parsed], [42, 42])
            self.assertEqual(receipt['sha256'], cross._file_receipt(path.parent, path)['sha256'])

    def test_summary_schema_rejects_missing_or_extra_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            row = {'name': 'LocalEquiv', 'seed': 42, 'params': 1, 'ap': 0.5,
                   'top5': 0.4, 'mae': 1.0, 'mean_ms': 0.2}
            with self.assertRaisesRegex(ValueError, 'schema'):
                cross.write_summary_csv(Path(directory) / 'bad.csv', [row])
            row = {'name': 'LocalEquiv', 'seed': 42, 'params': 1, 'ap': 0.5,
                   'top5': 0.4, 'mae': 1.0, 'mean_ms': 0.2, 'p95_ms': 0.3,
                   'extra': 1}
            with self.assertRaisesRegex(ValueError, 'schema'):
                cross.write_summary_csv(Path(directory) / 'bad.csv', [row])


class RunIntegrationTests(unittest.TestCase):
    def test_run_trains_only_new_arms_and_publishes_all_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            out = cross._prepare_out(root / 'out')
            lineage = {'teachers': {}, 'isolation': {'shared_frames': 0}}
            context = cross.ArchiveContext(
                project_root=root, m2_root=root / 'm2',
                m2_manifest={'offline': {'lineage': lineage}, 'identity_sha256': 'a' * 64},
                step2_root=root / 'step2', step2_manifest={}, evaluation={})
            train = empty_dataset(cross.NUM_TEACHERS * cross.TRAIN_FRAMES)
            validation = empty_dataset(cross.NUM_TEACHERS * cross.HOLDOUT_FRAMES)
            fit_calls, archive_calls = [], []

            def archived(context_arg, name, seed, lineage_arg):
                archive_calls.append((name, seed))
                torch.manual_seed(seed + {'LocalEquiv': 0, 'HierAttn': 1}[name])
                return cross.make_actor(name), {'source': 'unit-archive'}

            def fit(name, seed, training, valid, *, epochs, device):
                fit_calls.append({'name': name, 'seed': seed, 'epochs': epochs,
                                  'device': device, 'train_frames': len(training[0])})
                torch.manual_seed(seed + {'LocalEquiv_K': 2, 'CrossPool_K': 3}[name])
                details = {'init_seed': seed, 'shuffle_seed': seed, 'best_epoch': 1,
                           'optimizer_steps': epochs * (len(training[0]) // cross.BATCH_SIZE),
                           'training_seconds': 0.0,
                           'history': [{'epoch': epoch} for epoch in range(epochs + 1)]}
                return cross.make_actor(name), [{'validation_teacher_seed': None}], details

            def evaluate(model, name, dataset, *, device):
                return {'ap': 0.5, 'top5': 0.4, 'mae': 1.0,
                        'mean_ms': 0.2, 'p95_ms': 0.5}

            with patch.object(cross, '_load_archived_model', side_effect=archived), \
                    patch.object(m2, 'datasets_from_archive',
                                 return_value=(train, validation, lineage)), \
                    patch.object(m2, 'fit_model', side_effect=fit), \
                    patch.object(cross, 'evaluate_model', side_effect=evaluate):
                summary = cross._run(out, context, device=DEVICE)

            self.assertEqual({name for name, _ in archive_calls}, set(cross.ARCHIVED_ARMS))
            self.assertEqual(len(archive_calls), 10)
            self.assertEqual({call['name'] for call in fit_calls}, set(cross.NEW_ARMS))
            self.assertEqual(len(fit_calls), 10)
            for call in fit_calls:
                self.assertEqual(call['epochs'], 50)
                self.assertEqual(call['device'], DEVICE)
                self.assertEqual(call['train_frames'],
                                 cross.NUM_TEACHERS * cross.TRAIN_FRAMES)
            self.assertEqual(len(summary['rows']), 20)
            self.assertEqual(len(list((out / 'weights').glob('*.pt'))), 20)
            manifest = json.loads((out / 'weights' / 'manifest.json').read_text())
            self.assertEqual(manifest['schema'], cross.WEIGHT_SCHEMA)
            self.assertEqual(manifest['count'], 20)
            self.assertTrue((out / 'weights' / 'SHA256SUMS').is_file())
            with (out / 'offline_summary.csv').open(newline='') as stream:
                reader = csv.DictReader(stream)
                self.assertEqual(tuple(reader.fieldnames), cross.SUMMARY_FIELDS)
                self.assertEqual(len(list(reader)), 20)
            staged = json.loads((out / 'offline_summary.json').read_text())
            self.assertEqual(staged['schema'], cross.SUMMARY_SCHEMA)
            self.assertEqual(set(staged['pooled']), set(cross.ARMS))
            loaded = cross.load(out, 'CrossPool_K', 1000, device=DEVICE)
            self.assertFalse(loaded.training)


if __name__ == '__main__':
    unittest.main()
