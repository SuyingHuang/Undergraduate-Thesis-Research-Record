"""Read-only Phase 3B contract tests on historical inputs and short CPU runs."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from analysis import p0_experiment as p0
from analysis import phase3a_inputs as historical
from analysis import phase3a_policy as accepted
from analysis import phase3b_inputs as inputs
from analysis import phase3b_model as quota_model
from analysis import phase3b_policy as policy
from analysis import phase3b_teacher as teacher
from analysis import run_v2_milestone3_realistic as m3
from analysis import v2_hybrid_search as hybrid
from analysis import v2_milestone3_policy as legacy_policy
from analysis.phase11_replay import _fixed_action
from analysis.run_search_ablation import build_exogenous_tape
from analysis.run_v2_physical_step2_benchmark import first_difference, scientific_projection
from analysis.scale_3x10_topk_decoder import TopKDecoder
from analysis.scale_3x10_trajectory import hash_inputs
from analysis.search_ablation import local_decisions
from analysis.v2_milestone3_scenarios import legacy_case
from core.agents.lda_agent import LDAAgent
from core.models.dnn_model import get_input_vector


FRAMES = 512
SEEDS = (42, 123, 456, 789, 1000)
NEW = ('Global_QSum', 'Station_K0', 'Station_QSum')
OLD = ('Baseline', 'MultiScale', 'Gated_DropDuplicate', p0.C)
METHODS = (*OLD[:2], *NEW, *OLD[2:])
TEACHER_KEYS = ('states', 'optional', 'forced', 'local', 'actions', 'n', 'y',
                'frame', 'replicate_id', 'scenario', 'state_hash', 'exogenous_hash')


def _s1_prefix(frames):
    case = legacy_case('S1', SEEDS[0], frames=frames)
    case.cfg.dnn_device = 'cpu'
    return case


def _actor_input(env, work, rates):
    return get_input_vector(work, env.Q_bs, env.Q_sat, env.E_BS, env.T_BS_left_prev,
                            rates[0], rates[1], T_prop=rates[2], tau=env.cfg.tau)


class Phase3bInputsTest(unittest.TestCase):
    def test_input_identity_and_teacher_evaluation_split(self):
        self.assertEqual(inputs.ROOT, Path(__file__).resolve().parents[1])
        self.assertEqual(inputs.OUT, inputs.ROOT / 'results/v2_physical_scaling_20261205'
                         / 'phase3b_station_quota_5seed')
        self.assertEqual(inputs.SCENARIOS, historical.SCENARIOS)
        self.assertEqual(inputs.METHODS, METHODS)
        self.assertEqual(policy.NEW, NEW)
        jobs = [(s, r, method) for s in historical.SCENARIOS for r in range(10)
                for method in METHODS]
        self.assertEqual(list(inputs.jobs()), jobs)
        for s, r, method in jobs:
            self.assertEqual(inputs.chunk(s, r, method), inputs.OUT / 'chunks' / s
                             / f'rep{r}' / (method + '.json'))

        historical_hashes, evaluation_hashes = [], []
        for r in range(10):
            seed = SEEDS[r % len(SEEDS)]
            self.assertEqual(inputs.binding(r), dict(replicate_id=r, model_seed=seed,
                                                     policy_seed=seed, workload_seed=42000 + r,
                                                     channel_seed=32000 + r))
            draws = np.random.default_rng(42000 + r).standard_normal((FRAMES, 3, 10))
            noise = np.clip(3 * draws, -5, 5)
            for s in historical.SCENARIOS:
                with self.subTest(scenario=s, replicate=r):
                    means = historical.means(s, r)
                    np.testing.assert_array_equal(inputs.means(s, r), means)
                    self.assertEqual(inputs.windows(s), historical.windows(s))
                    work = (means[:, :, None] + noise) * 1e6
                    case = inputs.case_for(s, r)
                    self.assertEqual((case.scenario, case.seed, case.cfg.channel_backend,
                                      case.cfg.sim_frames), ('S1', seed, 'legacy', FRAMES))
                    self.assertIsNone(case.pass_mask)
                    np.testing.assert_array_equal(case.workloads, work)
                    np.testing.assert_array_equal(inputs.workloads(s, r), work)
                    self.assertEqual(len(case.hashes), len(set(case.hashes)))
                    self.assertEqual(len(case.hashes), FRAMES)
                    evaluation_hashes.extend(case.hashes)
                    historical_hashes.extend(historical.case_for(s, r).hashes)

        for hashes in (historical_hashes, evaluation_hashes):
            self.assertEqual(len(hashes), 40960)
            self.assertTrue(all(map(m3.is_sha, hashes)))
        self.assertTrue(set(historical_hashes).isdisjoint(evaluation_hashes))

        s, r = 'B2', 5
        case = inputs.case_for(s, r, frames=20)
        self.assertEqual(case.hashes, inputs.case_for(s, r).hashes[:20])
        self.assertEqual(len(case.legacy_tape), 20)
        reference = build_exogenous_tape(case.cfg, 20, 32000 + r)
        for frame, entry in enumerate(reference):
            np.testing.assert_equal(case.legacy_tape[frame], entry)
            channels = dict(zip(('R_bs_bps', 'R_sat_bps', 'T_prop_s'),
                                (entry[k] for k in ('R_bs', 'R_sat', 'T_prop')), strict=True))
            self.assertEqual(case.hashes[frame], hash_inputs(
                {'workload_bits': case.workloads[frame], 'channels': channels}))

    def test_rotating_samples_cover_each_four_frame_burst(self):
        for i, s in enumerate(historical.SCENARIOS):
            for r in range(10):
                with self.subTest(scenario=s, replicate=r):
                    frames = list(inputs.sample_frames(s, r))
                    self.assertTrue(all(isinstance(f, (int, np.integer)) for f in frames))
                    self.assertEqual(frames, [8 * b + (b + 3 * r + i) % 8 for b in range(64)])

        covered = {f for r in range(10) for f in inputs.sample_frames('B2', r)}
        for name, start, stop in historical.windows('B2'):
            if name in ('burst0', 'burst7'):
                self.assertEqual(stop - start, 4)
                self.assertTrue(set(range(start, stop)).issubset(covered), name)


class Phase3bPolicyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cls.weight_bindings = policy.weights()
        cls.weight = cls.weight_bindings[SEEDS[0]]
        cls.actor = p0.bound_model(p0.M2, cls.weight)

    def test_old_methods_match_phase3a_exactly(self):
        self.assertEqual(self.weight_bindings, accepted.weights())
        self.assertEqual(set(self.weight_bindings), set(SEEDS))
        case = _s1_prefix(8)
        for method in OLD:
            with self.subTest(method=method):
                model, weight = (None, None) if method == p0.C else (self.actor, self.weight)
                expected = accepted.trajectory(deepcopy(case), method, model, case.seed)
                rows = policy.trajectory(deepcopy(case), method, model, case.seed, head=None)
                policy.verify(rows, case, method, weight, formal=False)
                self.assertEqual(len(rows), 8)
                for row, original in zip(rows, expected, strict=True):
                    with self.subTest(frame=row['frame']):
                        self.assertIsNone(first_difference(scientific_projection(row),
                                                           scientific_projection(original)))

    def test_station_qsum_keeps_online_replay_and_freezes_head(self):
        method = 'Station_QSum'
        case = _s1_prefix(64)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(315)
            head = quota_model.QuotaHead().cpu().eval()
        tensors = deepcopy(head.state_dict())
        head_sha = quota_model.head_hash(head)
        self.assertTrue(m3.is_sha(head_sha))
        working_heads = {}

        def observe_head(module, _args, _output):
            working_heads[id(module)] = module

        with head.register_forward_hook(observe_head):
            rows = policy.trajectory(case, method, self.actor, case.seed, head=head)
        policy.verify(rows, case, method, self.weight, formal=False, head_sha256=head_sha)

        self.assertEqual(len(rows), 64)
        self.assertEqual([row['frame'] for row in rows if row['online_update_frame']], [63])
        self.assertEqual([row['replay_size'] for row in rows], list(range(1, 65)))
        initial = rows[0]['initial_parameter_sha256']
        final = rows[-1]['final_parameter_sha256']
        self.assertEqual(initial, self.weight['tensor_sha256'])
        self.assertNotEqual(final, initial)
        self.assertEqual(legacy_policy._parameter_hash(SimpleNamespace(actors=self.actor)), initial)

        corrected = []
        for frame, row in enumerate(rows):
            with self.subTest(frame=frame):
                search, quota = row['search_record'], row['quota']
                self.assertEqual(row['compute_device'], 'cpu')
                self.assertEqual(row['parameter_sha256_before'], initial)
                self.assertEqual(row['parameter_sha256_after'], final if frame == 63 else initial)
                self.assertEqual(quota['head_sha256'], head_sha)
                self.assertTrue(m3.is_sha(quota['site_sha256']))
                self.assertEqual(quota['k'], quota['kq'])
                self.assertEqual(sum(quota['q']), quota['k'])
                phase, path = search['phase1'], search['candidate_path']
                first = path[:phase['first_total']]
                self.assertEqual(phase['method'], method)
                self.assertEqual(phase['first_counts'], [entry['optional_k'] for entry in first])
                self.assertTrue(any(np.array_equal(entry['b'], quota['target_mask']) for entry in first))
                corrected.append(search['successful_moves'] > 0)

        self.assertTrue(any(corrected))
        batch = rows[-1]['online_update']
        expected = hybrid.select_replay_indices(np.random.default_rng(case.seed), corrected)
        self.assertEqual(batch['batch_frames'], expected)
        self.assertEqual(batch['corrected_batch_count'], sum(corrected[i] for i in expected))
        self.assertTrue(working_heads)
        for module in (head, *working_heads.values()):
            self.assertEqual(quota_model.head_hash(module), head_sha)
            self.assertEqual(module.state_dict().keys(), tensors.keys())
            for name, value in module.state_dict().items():
                self.assertTrue(torch.equal(value, tensors[name]), name)

    def test_matching_station_quotas_keep_global_first_batch(self):
        self.assertTrue(issubclass(policy.QuotaDecoder, hybrid.HybridSearchDecoder))
        case = _s1_prefix(1)
        name, cfg, _ = p0.configure(case, p0.ONLINE)
        env = legacy_policy.make_env(cfg, case.seed)
        work, rates, _ = legacy_policy._inputs(case, env, 0, (name, 0))
        env.prepare_frame()
        actor = deepcopy(self.actor).eval()
        with torch.inference_mode():
            logits, _ = actor(_actor_input(env, work, rates)[:1])
        local = local_decisions(cfg, work)
        topk = TopKDecoder(logits[0].numpy(), local, work)
        k = 5
        self.assertGreater(len(topk.ranking), k + 2)
        q = np.count_nonzero(topk.optional & (topk.prefix(k) == 0), axis=1)
        raw = torch.full((3, 11), -100.)
        raw[torch.arange(3), torch.from_numpy(q)] = 100.

        def force_quota(_head, _args, output):
            return raw.to(output).expand_as(output)

        head = quota_model.QuotaHead().cpu().eval()
        with head.register_forward_hook(force_quota):
            rows = []
            for method in ('Global_QSum', 'Station_QSum'):
                result = policy.trajectory(deepcopy(case), method, self.actor, case.seed,
                                           profile=True, head=head)
                policy.verify(result, case, method, self.weight, formal=False,
                              head_sha256=quota_model.head_hash(head))
                rows.append(result[0])

        first_paths = []
        for row in rows:
            with self.subTest(method=row['method']):
                quota = row['quota']
                self.assertEqual(quota['k'], k)
                np.testing.assert_array_equal(quota['q'], q)
                np.testing.assert_array_equal(quota['global_mask'], topk.prefix(k))
                np.testing.assert_array_equal(quota['target_mask'], topk.prefix(k))
                search = row['search_record']
                phase = search['phase1']
                self.assertEqual(phase['first_counts'], [0, k - 1, k, k + 1, k + 2])
                first_paths.append(search['candidate_path'][:phase['first_total']])
                for key in ('quota_head_ms', 'quota_decode_ms'):
                    self.assertLessEqual(0, row[key])
                    self.assertLessEqual(row[key], row['decision_ms'])
        for entry, count in zip(first_paths[0], (0, k - 1, k, k + 1, k + 2), strict=True):
            np.testing.assert_array_equal(entry['b'], topk.prefix(count))
        for key in ('b', 'optional_k', 'active_score', 'accepted_move'):
            self.assertEqual([entry[key] for entry in first_paths[0]],
                             [entry[key] for entry in first_paths[1]])


class Phase3bTeacherTest(unittest.TestCase):
    def test_extract_matches_archived_c_states_and_ignores_future_workload(self):
        s, r, prefix = 'A0', 0, 16
        binding = historical.binding(r)
        channel_seed = binding['channel_seed']
        out = historical.OUT
        published = m3.read_sealed(out / 'science.json')
        path = historical.chunk(s, r, p0.C)
        m3.check_receipt(out, published['chunks'][f'{s}/{r}/{p0.C}'], path)
        document = m3.read_sealed(path)
        self.assertEqual(document['job'], [s, r, p0.C])
        self.assertEqual(document['binding'], binding)
        self.assertEqual(len(document['records']), FRAMES)
        rows = document['records'][:prefix]
        case = historical.case_for(s, r, frames=prefix)
        data = teacher.extract(s, r, rows, case, channel_seed)

        _, cfg, _ = p0.configure(case, p0.C)
        env = legacy_policy.make_env(cfg, channel_seed)
        scorer = object.__new__(LDAAgent)
        scorer.cfg = cfg
        scorer._configure_paoi_ablation()
        observer = p0.Observer()
        self.assertEqual(data['states'].shape, (prefix, 186))
        self.assertEqual(data['states'].dtype, np.float32)
        for field in ('optional', 'forced', 'local'):
            self.assertEqual(data[field].dtype, np.bool_)
        for field in ('n', 'y'):
            self.assertEqual(data[field].dtype, np.int64)
        np.testing.assert_array_equal(data['frame'], np.arange(prefix))
        np.testing.assert_array_equal(data['replicate_id'], np.full(prefix, r))
        np.testing.assert_array_equal(data['scenario'], np.full(prefix, s))

        for frame, row in enumerate(rows):
            with self.subTest(frame=frame):
                where = (s, r, p0.C, frame)
                work, rates, exogenous = legacy_policy._inputs(case, env, frame, where)
                before, state_sha = legacy_policy._state(env)
                env.prepare_frame()
                state = _actor_input(env, work, rates)[0].numpy()
                np.testing.assert_array_equal(data['states'][frame], state)
                self.assertEqual(data['state_hash'][frame], state_sha)
                self.assertEqual(state_sha, row['state_hash'])
                self.assertEqual(data['exogenous_hash'][frame], exogenous['exogenous_hash'])
                self.assertEqual(exogenous['exogenous_hash'], row['exogenous_hash'])

                action = {key: np.asarray(row['action'][key]) for key in ('b', 'l', 'f_bs', 'f_sat')}
                local = local_decisions(cfg, work).astype(bool)
                optional = ~local & (work > 0)  # All nonlocal routes are timely in this S1 case.
                np.testing.assert_array_equal(data['optional'][frame], optional)
                np.testing.assert_array_equal(data['forced'][frame], np.zeros_like(local))
                np.testing.assert_array_equal(data['local'][frame], local)
                np.testing.assert_array_equal(data['actions'][frame], action['b'])
                np.testing.assert_array_equal(data['n'][frame], optional.sum(axis=1))
                np.testing.assert_array_equal(data['y'][frame], (optional & (action['b'] == 0)).sum(axis=1))
                _fixed_action(scorer, legacy_policy, env, work, rates, action, where)
                routes = legacy_policy._routes(env, work, rates, action, where)
                committed = legacy_policy._commit(env, frame, work, action, routes, before, observer, where)
                self.assertEqual(committed['after_state_hash'], row['after_state_hash'])

        full = historical.case_for(s, r, frames=prefix + 1)
        burst = historical.case_for('B2', r, frames=prefix + 1)
        np.testing.assert_array_equal(full.workloads[:prefix], burst.workloads[:prefix])
        self.assertNotEqual(full.hashes[prefix], burst.hashes[prefix])
        perturbed = replace(full, workloads=burst.workloads, hashes=burst.hashes)
        for extended in (full, perturbed):
            replayed = teacher.extract(s, r, rows, extended, channel_seed)
            for key in TEACHER_KEYS:
                np.testing.assert_array_equal(replayed[key], data[key], err_msg=key)

        with self.assertRaises(ValueError):
            teacher.extract(s, r, rows, inputs.case_for(s, r, frames=prefix),
                            inputs.binding(r)['channel_seed'])
