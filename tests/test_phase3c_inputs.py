"""Read-only checks for Phase 3C's paired inputs and Phase 3B lineage."""

import json
from pathlib import Path
import unittest

import numpy as np
import torch

from analysis import p0_experiment as p0
from analysis import phase3a_inputs as phase3a
from analysis import phase3b_inputs as phase3b
from analysis import phase3b_model as quota
from analysis import phase3b_policy, phase3b_run, phase3b_train
from analysis import phase3c_inputs as inputs
from analysis import phase3c_online, phase3c_policy, phase3c_run
from analysis import run_v2_milestone3_realistic as m3
from analysis.run_search_ablation import build_exogenous_tape
from analysis.scale_3x10_trajectory import hash_inputs
from tests.test_equivariant_actor import pack_inputs, sample_inputs


METHODS = (
    'Baseline', 'MultiScale', 'Global_QSum', 'Gated_DropDuplicate',
    'C_trueDPP_b16', 'Global_K4', 'Station_K4', 'Uniform_K0',
    'Station_K0', 'Station_K0_SD', 'Station_K0_Anchor', 'Station_K0_AnchorSD',
    'Station_QSum', 'Station_QSum_SD', 'Station_QSum_Anchor', 'Station_QSum_AnchorSD',
)
SEEDS = (42, 123, 456, 789, 1000)
ARCHIVE_SHA256 = {
    'protocol.json': '329be8839087500a9f9682c017c5727968faf499d3d19155269310fcf10c142a',
    'science.json': '775c6b4fe9665a66f2f285fb5c2c6448e24a37f48be9fc6bc8dcc86c046b9e70',
    'manifest.json': '49f7fc6edc0a7bce319dffdf2b5457fc0293a2b25ca436ba84183fe6d12b28ee',
    'checkpoint_manifest.json': '43f408e6de5f29d897bd373251123f58af48b0f32f18fefe1962fe8487e8769f',
}
CHANNELS = {'R_bs_bps': 'R_bs', 'R_sat_bps': 'R_sat', 'T_prop_s': 'T_prop'}


class Phase3cInputsTest(unittest.TestCase):
    def test_job_order_paths_and_seed_bindings(self):
        self.assertEqual(inputs.ROOT, Path(__file__).resolve().parents[1])
        self.assertEqual(inputs.OUT, inputs.ROOT / 'results/v2_physical_scaling_20261205'
                         / 'phase3c_online_quota_5seed')
        self.assertEqual(inputs.SCENARIOS, phase3a.SCENARIOS)
        self.assertEqual(inputs.METHODS, METHODS)
        factor = METHODS[8:]
        self.assertEqual(inputs.FACTOR, factor)
        self.assertEqual(inputs.HEAD, (METHODS[2], METHODS[6], *factor))
        self.assertEqual(inputs.SD, factor[1::2])
        self.assertEqual(inputs.ANCHOR, factor[2:4] + factor[6:])
        jobs = [(s, r, method) for s in phase3a.SCENARIOS for r in range(10)
                for method in METHODS]
        self.assertEqual(list(inputs.jobs()), jobs)
        for s, r, method in jobs:
            self.assertEqual(inputs.chunk(s, r, method),
                             inputs.OUT / 'chunks' / s / f'rep{r}' / f'{method}.json')
            self.assertEqual(inputs.snapshot_path(s, r, method),
                             inputs.OUT / 'snapshots' / s / f'rep{r}' / f'{method}.pt')

        exogenous_seeds = []
        for r in range(10):
            seed = SEEDS[r % len(SEEDS)]
            self.assertEqual(inputs.binding(r), dict(replicate_id=r, model_seed=seed,
                                                     policy_seed=seed, workload_seed=43000 + r,
                                                     channel_seed=33000 + r))
            for phase in (phase3a, phase3b, inputs):
                binding = phase.binding(r)
                exogenous_seeds.extend((binding['workload_seed'], binding['channel_seed']))
        self.assertEqual(len(exogenous_seeds), len(set(exogenous_seeds)))

    def test_paired_inputs_use_new_exogenous_streams(self):
        prior_hashes = set()
        input_by_key, key_by_hash = {}, {}
        row_count = 0
        for r in range(10):
            rng = np.random.Generator(np.random.PCG64(43000 + r))
            noise = np.clip(3 * rng.standard_normal((512, 3, 10)), -5, 5)
            tape = phase3a._legacy_tape(33000 + r)
            rates = {name: np.stack([entry[name] for entry in tape]) for name in CHANNELS.values()}
            for s in phase3a.SCENARIOS:
                with self.subTest(scenario=s, replicate=r):
                    case = inputs.case_for(s, r)
                    nominal = phase3a.means(s, r)
                    expected = (nominal[:, :, None] + noise) * 1e6
                    np.testing.assert_array_equal(case.workloads, expected)
                    self.assertFalse(case.workloads.flags.writeable)
                    self.assertEqual((case.scenario, case.seed, case.cfg.channel_backend,
                                      case.cfg.sim_frames), ('S1', SEEDS[r % len(SEEDS)], 'legacy', 512))
                    self.assertIsNone(case.pass_mask)
                    for name, expected_rates in rates.items():
                        np.testing.assert_array_equal(
                            np.stack([entry[name] for entry in case.legacy_tape]), expected_rates)
                    self.assertEqual(len(case.hashes), 512)
                    self.assertTrue(all(map(m3.is_sha, case.hashes)))
                    for t, (digest, workload) in enumerate(
                            zip(case.hashes, case.workloads, strict=True)):
                        key = (r, t, tuple(nominal[t]))
                        if key in input_by_key:
                            expected_hash, expected_workload = input_by_key[key]
                            self.assertEqual(digest, expected_hash, (s, r, t))
                            np.testing.assert_array_equal(workload, expected_workload,
                                                          err_msg=f'frame {t}')
                        else:
                            input_by_key[key] = (digest, workload)
                        self.assertEqual(key_by_hash.setdefault(digest, key), key, (s, r, t))
                        row_count += 1
                    for phase in (phase3a, phase3b):
                        prior = phase.case_for(s, r)
                        prior_hashes.update(prior.hashes)
                        if s == 'A0':
                            self.assertFalse(np.array_equal(case.workloads, prior.workloads),
                                             phase.__name__)
                            self.assertTrue(any(not np.array_equal(entry['R_bs'], old['R_bs'])
                                                for entry, old in zip(case.legacy_tape,
                                                                      prior.legacy_tape, strict=True)),
                                            phase.__name__)
        self.assertEqual(row_count, 8 * 10 * 512)
        self.assertTrue(prior_hashes.isdisjoint(key_by_hash))

    def test_prefix_keeps_work_channels_rng_and_frame_hashes(self):
        s, r, frames = 'B2', 5, 20
        full = inputs.case_for(s, r)
        prefix = inputs.case_for(s, r, frames=frames)
        self.assertEqual(prefix.cfg.sim_frames, frames)
        self.assertEqual(prefix.hashes, full.hashes[:frames])
        np.testing.assert_array_equal(prefix.workloads, full.workloads[:frames])
        reference = build_exogenous_tape(prefix.cfg, frames, 33000 + r)
        for frame, entry in enumerate(prefix.legacy_tape):
            expected = full.legacy_tape[frame]
            np.testing.assert_equal(entry, expected)
            np.testing.assert_equal(entry, reference[frame])
            channels = {key: entry[name] for key, name in CHANNELS.items()}
            self.assertEqual(prefix.hashes[frame], hash_inputs(
                {'workload_bits': prefix.workloads[frame], 'channels': channels}))

    def test_stratified_samples_and_windows(self):
        blocks = [(f'block{start}_{start + 128}', start, start + 128)
                  for start in (128, 256, 384)]
        curves = [(f'curve{i}', 64 * i, 64 * (i + 1)) for i in range(8)]
        for i, s in enumerate(phase3a.SCENARIOS):
            self.assertEqual(inputs.windows(s), phase3b.windows(s) + blocks + curves)
            covered = set()
            for r in range(10):
                with self.subTest(scenario=s, replicate=r):
                    frames = inputs.sample_frames(s, r)
                    self.assertEqual(frames, [8 * b + (b + 3 * r + i) % 8 for b in range(64)])
                    covered.update(frames)
            self.assertEqual(covered, set(range(512)))


class Phase3cHistoricalSignaturesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        out = phase3b.OUT
        for name, digest in ARCHIVE_SHA256.items():
            m3.require(m3.receipt(out, out / name)['sha256'] == digest,
                       f'pinned Phase 3B SHA-256 differs: {name}')
        payload, protocol_sha = phase3b_run._read_protocol(out)
        cls.protocol = json.loads(payload)
        phase3b_run._verify_sources(phase3b.ROOT, cls.protocol['runtime_sources'])
        cls.weights = phase3c_policy.weights()
        m3.require({str(seed): weight for seed, weight in cls.weights.items()}
                   == cls.protocol['weights'], 'Phase 3B backbone bindings differ')
        cls.heads, manifest = phase3b_run._checkpoints(
            out, phase3b_train, protocol_sha, cls.protocol['weights'])
        cls.identity = m3.checksum(dict(protocol_sha256=protocol_sha, protocol=cls.protocol,
                                        checkpoint_manifest=manifest, checkpoints={
                                            str(seed): head for seed, head in cls.heads.items()}))
        science = m3.read_sealed(out / 'science.json')
        m3.require(science['identity'] == cls.identity, 'Phase 3B science identity differs')
        m3.product(science['chunks'], ('/'.join(map(str, job)) for job in phase3b.jobs()),
                   'Phase 3B science chunks')
        m3.verify_gate(out, out, science['gate'])

    @torch.inference_mode()
    def test_five_verified_backbones_and_heads_preserve_forward_outputs(self):
        states = pack_inputs([sample_inputs(seed) for seed in (210, 211)])
        n = np.array([0, 4, 10])
        self.assertEqual(set(self.weights), set(SEEDS))
        self.assertEqual(set(self.heads), set(SEEDS))
        for seed in SEEDS:
            with self.subTest(seed=seed):
                actor = p0.bound_model(p0.M2, self.weights[seed]).eval()
                head = phase3b_train.load_head(seed)
                digest = self.heads[seed]['head_sha256']
                self.assertEqual(quota.head_hash(head), digest)
                self.assertFalse(head.training)
                self.assertTrue(all(p.device.type == 'cpu' and not p.requires_grad
                                    for p in head.parameters()))
                expected_logits, expected_count = actor(states)
                logits, count, sites = quota.backbone_outputs(actor, states)
                torch.testing.assert_close(logits, expected_logits, rtol=0, atol=0)
                torch.testing.assert_close(count, expected_count, rtol=0, atol=0)
                anchored = phase3c_online.Anchor(actor)(states)
                torch.testing.assert_close(anchored, sites, rtol=0, atol=0)
                expected_probs, expected_mu, _ = phase3b_policy._head_distribution(
                    head, sites[:1], n, profile=False)
                probs, mu, _, _ = phase3c_policy._head_distribution(
                    head, anchored[:1], n, profile=False)
                np.testing.assert_array_equal(probs, expected_probs)
                np.testing.assert_array_equal(mu, expected_mu)
                self.assertEqual(quota.head_hash(head), digest)

    def test_head_metadata_is_bound_by_seed_and_method(self):
        frozen = dict(bindings=[inputs.binding(r) for r in range(10)], identity=self.identity,
                      weights=self.weights, heads=self.heads)
        head_methods = (METHODS[2], METHODS[6], *METHODS[8:])
        for r in range(10):
            seed = SEEDS[r % len(SEEDS)]
            for method in METHODS:
                with self.subTest(replicate=r, method=method):
                    metadata = phase3c_run._metadata(frozen, ('A0', r, method))
                    head = self.heads[seed] if method in head_methods else None
                    self.assertEqual(metadata['head'], head)
                    self.assertEqual(phase3c_run._head_sha(metadata),
                                     None if head is None else head['head_sha256'])

    def test_wrong_case_and_cross_seed_checkpoints_are_rejected(self):
        s, r = 'A0', 0
        digest = self.protocol['input_hashes'][f'{s}/{r}']
        phase3b_run._case(phase3b, s, r, phase3b.binding(r), digest)
        with self.assertRaisesRegex(ValueError, 'frozen case differs'):
            phase3b_run._case(inputs, s, r, inputs.binding(r), digest)

        seed, other = SEEDS[:2]
        wrong_weight = dict(self.weights[seed], tensor_sha256=self.weights[other]['tensor_sha256'])
        with self.assertRaisesRegex(ValueError, 'checkpoint tensor signature differs'):
            p0.bound_model(p0.M2, wrong_weight)
        wrong_head = self.heads[other]
        path = m3.check_receipt(phase3b.OUT, wrong_head['file'],
                                phase3b.OUT / 'checkpoints' / f'seed{other}' / 'head.pt')
        with self.assertRaisesRegex(ValueError, 'quota checkpoint signature differs'):
            phase3b_train._head(path, quota, self.heads[seed])


if __name__ == '__main__':
    unittest.main()
