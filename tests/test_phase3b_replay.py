"""Replay the historical S1 protocol on short CPU development trajectories."""

from copy import deepcopy
import math
import unittest

import numpy as np
import torch

from analysis import p0_experiment as p0
from analysis import phase3a_inputs
from analysis import phase3a_policy
from analysis import phase3b_inputs as inputs
from analysis import phase3b_policy as policy
from analysis import phase3b_replay as replay
from analysis.phase3b_model import QuotaHead, head_hash
from analysis.scale_3x10_topk_decoder import TopKDecoder


class _DevelopmentHead(QuotaHead):
    """Use a fixed class prior to cover both sides of the replay cutoff."""

    def __init__(self, kq):
        super().__init__()
        prior = torch.full((11,), -20.)
        prior[2] = 0.
        if kq == 7:
            # Give counts 2 and 3 odds of 2:1 so the three means sum to about 7.
            prior[3] = math.log(0.5)
        self.register_buffer('count_prior', prior)

    def forward(self, sites):
        return 0.01 * super().forward(sites) + self.count_prior


class Phase3bSamplingTest(unittest.TestCase):
    def test_rotating_samples_cover_every_frame_of_four_frame_bursts(self):
        scenarios = ('A0', 'A1', 'A2', 'A3', 'A4', 'B0', 'B1', 'B2')
        b2_frames = set()
        for index, scenario in enumerate(scenarios):
            for replicate in range(10):
                with self.subTest(scenario=scenario, replicate=replicate):
                    actual = list(inputs.sample_frames(scenario, replicate))
                    expected = [8 * block + (block + 3 * replicate + index) % 8
                                for block in range(64)]
                    self.assertEqual(actual, expected)
                    self.assertTrue(all(type(frame) is int for frame in actual))
                    if scenario == 'B2':
                        b2_frames.update(actual)
        for start in (16, 7 * 64 + 16):
            with self.subTest(burst_start=start):
                self.assertLessEqual(set(range(start, start + 4)), b2_frames)


class Phase3bReplayTest(unittest.TestCase):
    SCENARIO, REPLICATE = 'A0', 0
    MOTHER = 'Station_QSum'

    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cls.development = phase3a_inputs.binding(cls.REPLICATE)
        cls.weight = policy.weights()[cls.development['model_seed']]
        with torch.random.fork_rng(devices=[]):
            actor = p0.bound_model(p0.M2, cls.weight)
            cls.mothers = {kq: cls._make_mother(actor, kq, frames)
                           for kq, frames in ((6, 8), (7, 16))}

    @classmethod
    def _make_mother(cls, actor, kq, frames):
        s, r = cls.SCENARIO, cls.REPLICATE
        case = phase3a_inputs.case_for(s, r, frames=frames)
        case.cfg.dnn_device = 'cpu'
        torch.random.default_generator.manual_seed(1729)
        head = _DevelopmentHead(kq).cpu().eval()
        digest = head_hash(head)
        rows = policy.trajectory(case, cls.MOTHER, actor,
                                 cls.development['channel_seed'], head=head)
        rows = [dict(row, load_scenario=s, **cls.development) for row in rows]
        cls._verify_historical_mother(rows, case, digest)
        return case, rows, digest

    @classmethod
    def _verify_historical_mother(cls, rows, case, digest):
        # Check the load identity with Phase 3A before auditing the policy ledger.
        phase3a_policy._load_identity(rows, case, formal=False)
        load_fields = {'load_scenario', 'replicate_id', 'model_seed', 'workload_seed', 'channel_seed'}
        ledger = [{key: value for key, value in row.items() if key not in load_fields}
                  for row in rows]
        policy.verify(ledger, case, cls.MOTHER, cls.weight, formal=False, head_sha256=digest)

    def test_paired_replay_reproduces_mother_without_mutating_rows(self):
        for kq, frames in ((6, [0]), (7, [0, 9])):
            with self.subTest(kq=kq):
                case, mothers, _ = self.mothers[kq]
                rows = deepcopy(mothers)
                samples = replay.replay_job(self.SCENARIO, self.REPLICATE, rows, case)
                self.assertEqual(rows, mothers)
                self.assertEqual([sample['frame'] for sample in samples], frames)
                for sample in samples:
                    frame = sample['frame']
                    with self.subTest(frame=frame):
                        self.assertEqual(sample['exogenous_hash'], case.hashes[frame])
                        self._check_sample(sample, mothers[frame], kq)

    def _check_sample(self, sample, mother, kq):
        self.assertEqual(
            (sample['scenario'], sample['replicate_id'], sample['model_seed'], sample['state_hash']),
            (self.SCENARIO, self.REPLICATE, self.development['model_seed'], mother['state_hash']),
        )
        search = mother['search_record']
        self.assertEqual(sample['station_score'], mother['active_score'])
        self.assertEqual(sample['station_first_score'], search['initial_G1'])
        self.assertEqual(sample['station_mask'], mother['action']['b'])
        self.assertEqual(sample['station_used'], mother['candidate_count'])
        self.assertEqual(
            [(item['b'], item['active_score']) for item in sample['station_path']],
            [(item['b'], item['active_score']) for item in search['candidate_path']],
        )
        self._check_candidates(sample, mother, kq)

        delta = sample['global_score'] - sample['station_score']
        self.assertEqual(sample['delta_j'], delta)
        self.assertEqual(sample['first_delta_j'],
                         sample['global_first_score'] - sample['station_first_score'])
        winner = 'TIE' if abs(delta) <= 1e-12 else ('STATION' if delta > 0 else 'GLOBAL')
        self.assertEqual(sample['winner'], winner)
        self.assertEqual(sample['station_corrected'],
                         sample['station_score'] < sample['station_first_score'])
        if sample['station_mask'] != sample['global_mask']:
            self.assertEqual(sample['same_action'], 0)

    def _check_candidates(self, sample, mother, expected_kq):
        quota = mother['quota']
        local = np.asarray(mother['action']['l'])
        work = np.asarray(mother['workload_bits'])
        eligible = np.asarray(mother['eligible_sat_mask'], dtype=bool)
        forced = np.asarray(mother['forced_sat_mask'], dtype=bool)
        topk = TopKDecoder(quota['logits'], local, work,
                           sat_ok=eligible | (local == 1) | (work == 0), bs_ok=~forced)
        search = mother['search_record']
        self.assertEqual(list(topk.ranking), search['ranked_optional_flat_indices'])
        n = topk.optional.sum(axis=1).tolist()
        available = sum(n)
        kq = min(available, max(0, round(sum(quota['mu']))))
        self.assertEqual(kq, expected_kq)
        self.assertEqual(quota['n'], n)
        self.assertEqual((sample['kq'], quota['kq'], quota['k'], sum(quota['q'])), (kq,) * 4)

        global_mask = topk.prefix(kq).tolist()
        self.assertEqual(quota['global_mask'], global_mask)
        target = topk.prefix(0)
        for station, count in enumerate(quota['q']):
            self.assertIn(count, range(n[station] + 1))
            ranked = [user for user in topk.ranking if user // work.shape[1] == station]
            target.ravel()[ranked[:count]] = 0
        target = target.tolist()
        self.assertEqual(quota['target_mask'], target)
        self.assertEqual(sample['station_unique'], target != global_mask)
        self.assertEqual(sample['station_target_selected'], sample['station_mask'] == target)

        counts = (0, 2, 4, 6, kq) if kq >= 7 else (0, kq - 1, kq, kq + 1, kq + 2)
        sizes = list(dict.fromkeys(min(available, max(0, k)) for k in counts))
        global_first = [topk.prefix(k).tolist() for k in sizes]
        station_first = global_first.copy()
        station_first[sizes.index(kq)] = target
        self.assertEqual(search['phase1']['first_counts'], sizes)
        self.assertEqual(search['phase1']['first_total'], len(station_first))
        for side, first in (('station', station_first), ('global', global_first)):
            with self.subTest(branch=side):
                path = sample[f'{side}_path']
                masks = [item['b'] for item in path]
                scores = [item['active_score'] for item in path]
                self.assertEqual(len(path), 16)
                self.assertEqual(sample[f'{side}_used'], len(path))
                self.assertEqual(len({tuple(map(tuple, mask)) for mask in masks}), len(path))
                self.assertTrue(all(topk.is_legal(mask) for mask in masks))
                self.assertTrue(all(math.isfinite(score) for score in scores))
                self.assertEqual(masks[:len(first)], first)
                self.assertEqual(sample[f'{side}_first_score'], min(scores[:len(first)]))
                best = min(scores)
                self.assertEqual(sample[f'{side}_score'], best)
                self.assertIn(sample[f'{side}_mask'],
                              [mask for mask, score in zip(masks, scores, strict=True) if score == best])
        self.assertEqual(sample['analysis_evaluations'], 32)
        self.assertTrue(math.isfinite(sample['analysis_seconds']))
        self.assertGreaterEqual(sample['analysis_seconds'], 0.)

    def test_development_mother_cannot_use_formal_identity(self):
        case, mothers, _ = self.mothers[7]
        s, r = self.SCENARIO, self.REPLICATE
        formal = inputs.binding(r)
        self.assertEqual((self.development['workload_seed'], self.development['channel_seed']),
                         (41000, 31000))
        self.assertEqual((formal['workload_seed'], formal['channel_seed']), (42000, 32000))

        with self.subTest(mismatch='formal identity on historical inputs'):
            rows = deepcopy(mothers)
            for row in rows:
                row.update(formal)
            with self.assertRaises(ValueError):
                replay.replay_job(s, r, rows, case)

        with self.subTest(mismatch='historical rows with formal case'):
            formal_case = inputs.case_for(s, r, frames=len(mothers))
            self.assertNotEqual(tuple(formal_case.hashes), tuple(case.hashes))
            with self.assertRaises(ValueError):
                replay.replay_job(s, r, deepcopy(mothers), formal_case)

        for key in ('workload_seed', 'channel_seed'):
            with self.subTest(field=key):
                rows = deepcopy(mothers)
                rows[0][key] = formal[key]
                with self.assertRaises(ValueError):
                    replay.replay_job(s, r, rows, case)

    def test_sampled_mother_rejects_tampered_candidate_score_after_preflight(self):
        case, mothers, digest = self.mothers[7]
        rows = deepcopy(mothers)
        search = rows[0]['search_record']
        first_total = search['phase1']['first_total']
        rejected = [item for item in search['candidate_path'][first_total:]
                    if not item['accepted_move']]
        self.assertTrue(rejected, 'expected a scored neighbor that did not become the incumbent')
        candidate = rejected[-1]
        candidate['active_score'] = math.nextafter(candidate['active_score'], math.inf)
        self._verify_historical_mother(rows, case, digest)
        with self.assertRaisesRegex(ValueError, r'(?i)\b(?:path|candidate score)\b'):
            replay.replay_job(self.SCENARIO, self.REPLICATE, rows, case)

    def test_sampled_mother_rejects_tampered_path_metadata(self):
        case, mothers, _ = self.mothers[7]
        for change, reason in (('parent_active_score', r'(?i)\b(?:path|neighbor move)\b'),
                               ('order', r'(?i)\b(?:path|first[- ]batch)\b')):
            with self.subTest(change=change):
                rows = deepcopy(mothers)
                path = rows[0]['search_record']['candidate_path']
                if change == 'order':
                    path[0], path[1] = path[1], path[0]
                else:
                    path[-1][change] = math.nextafter(path[-1][change], math.inf)
                with self.assertRaisesRegex(ValueError, reason):
                    replay.replay_job(self.SCENARIO, self.REPLICATE, rows, case)


if __name__ == '__main__':
    unittest.main()
