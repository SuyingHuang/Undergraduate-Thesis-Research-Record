"""Phase 3A adapter for the accepted P0 S1 policy and its frame evidence."""
from __future__ import annotations

from collections import deque
from contextlib import ExitStack
from unittest.mock import patch

import numpy as np

from analysis import p0_experiment as p0
from analysis import phase1_candidate_search, phase2_search
from analysis import phase3a_inputs as inputs
from analysis import run_v2_milestone3_realistic as m3
from analysis import v2_hybrid_search as hybrid
from analysis import v2_milestone3_policy as policy
from analysis.phase2_run import SCHEMA as PHASE2_SCHEMA, SEEDS
from analysis.search_ablation import local_decisions

PHASE2 = inputs.OUT.with_name('phase2_adaptive_candidate_5seed')
PHASE2_SCIENCE_SHA = '247592fa35fa13c2f0cc105048dcb30e3e5cbb1ab463ece659012cd796867a38'
PHASE1_METHODS = ('Baseline', 'MultiScale')


def weights():
    """Verify the sealed Phase 2 bindings and their M2 CPU checkpoints."""
    path = PHASE2 / 'science.json'
    m3.require(m3.receipt(PHASE2, path)['sha256'] == PHASE2_SCIENCE_SHA,
               'sealed Phase 2 science.json SHA-256 differs')
    science = m3.read_sealed(path)
    receipt = science['inputs']
    document = m3.read_sealed(m3.check_receipt(PHASE2, receipt, PHASE2 / receipt['path']))
    m3.require(science['schema'] == document['schema'] == PHASE2_SCHEMA
               and m3.checksum(document) == science['identity'],
               'sealed Phase 2 input identity differs')
    bindings = document['weights']
    names = {seed: f'HierAttn/seed{seed}' for seed in SEEDS}
    m3.require(set(bindings) == set(names.values()), 'Phase 2 weight bindings differ')
    result = {}
    for seed, name in names.items():
        weight = bindings[name]
        m3.require(type(weight['seed']) is int and weight['seed'] == seed
                   and weight['architecture'] == 'HierAttn',
                   f'Phase 2 checkpoint identity differs for seed {seed}')
        receipt = weight['file']
        m3.check_receipt(p0.M2, receipt, p0.M2 / receipt['path'])
        p0.bound_model(p0.M2, weight)
        result[seed] = weight
    return result


class _ClimbWithLedger(policy._ClimbAgent):
    def _finish_action(self, action, L_t, prob_b, timing, extra, cache):
        action = super()._finish_action(action, L_t, prob_b, timing, extra, cache)
        self.scored_actions = cache
        return action


def _protocol(case, method):
    m3.require(method in inputs.METHODS and case.scenario == 'S1'
               and type(case.seed) is int and case.seed in SEEDS,
               f'invalid Phase 3A policy protocol: {case.scenario}/{case.seed}/{method}')
    return p0.configure(case, p0.C if method == p0.C else p0.ONLINE)


def trajectory(case, method, model, channel_seed, profile=False):
    """Return P0 rows relabelled with the Phase 3A treatment."""
    name, cfg, learn = _protocol(case, method)
    m3.require(type(channel_seed) is int and 0 <= channel_seed < 2**32,
               f'invalid channel seed: {channel_seed}')

    def env_factory(config, policy_seed):
        m3.require(type(policy_seed) is int and policy_seed == case.seed,
                   'M3 environment factory received the wrong policy seed')
        return policy.make_env(config, channel_seed)

    with ExitStack() as stack:
        stack.enter_context(patch.object(policy, '_configured', return_value=(cfg, learn)))
        stack.enter_context(patch.object(policy, '_TaskDelayObserver', p0.Observer))
        if method == p0.C:
            check_search = policy._check_search

            def record_climb_path(agent, action, workload, where):
                check_search(agent, action, workload, where)
                # M3 calls this after measuring the decision.
                action['search_record']['candidate_path'] = [
                    {'b': item['b'].tolist(), 'active_score': float(item['G1'])}
                    for item in agent.scored_actions.values()
                ]
                agent.scored_actions = None

            stack.enter_context(patch.object(policy, '_ClimbAgent', _ClimbWithLedger))
            stack.enter_context(patch.object(policy, '_check_search', record_climb_path))
        else:
            search = phase1_candidate_search if method in PHASE1_METHODS else phase2_search
            stack.enter_context(search.treatment(method))
        rows = policy._run_trajectory(case, name, model=model, profile=profile,
                                      env_factory=env_factory)
    for row in rows:
        row['method'] = method
    return policy._archive_comparison_value(rows)


def _load_identity(rows, case, formal):
    first = rows[0]
    keys = ('load_scenario', 'replicate_id', 'model_seed', 'workload_seed', 'channel_seed')
    if not formal and not any(key in row for row in rows for key in keys):
        return
    scenario, replicate = first.get('load_scenario'), first.get('replicate_id')
    m3.require(scenario in inputs.SCENARIOS and type(replicate) is int and 0 <= replicate < 10,
               'missing or invalid Phase 3A load identity')
    expected = inputs.binding(replicate)
    m3.require(expected['policy_seed'] == case.seed
               and np.array_equal(case.workloads, inputs.workloads(scenario, replicate)[:len(rows)]),
               f'case does not match the load identity: {scenario}/{replicate}')
    for row in rows:
        m3.require(row.get('load_scenario') == scenario
                   and all(type(row.get(key)) is int and row[key] == value
                           for key, value in expected.items()),
                   f'frame load binding differs: {scenario}/{replicate}/{row.get("frame")}')


def _verify_search(row, method, local, where):
    search = row['search_record']
    count, path = row['candidate_count'], search['candidate_path']
    m3.require(type(count) is int and 1 <= count <= policy.BUDGET
               and type(search.get('used')) is int and search['used'] == count
               and search.get('budget') == search.get('search_limit') == policy.BUDGET
               and isinstance(path, list) and len(path) == count
               and all(type(item['active_score']) in (int, float)
                       and np.isfinite(item['active_score']) for item in path),
               f'invalid scored candidate budget or path: {where}')
    m3.require(all(key in search and search[key] == 0 for key in ('reserved_fallback', 'fallback_used'))
               and search.get('fallback') == row['candidate_audit'],
               f'illegal fallback accounting: {where}')
    for item in path:
        mask = policy._matrix(item['b'], local.shape, 'candidate mask', where)
        m3.require(np.isin(mask, (0, 1)).all() and not mask[local == 1].any(),
                   f'illegal candidate mask: {where}')
    m3.validate_fallback(row, where)
    if method == p0.C:
        m3.require(search.get('climb_used') == count and search.get('search_used') == 0
                   and sum(event['new'] for event in search['events']) == count,
                   f'C climb budget differs: {where}')
    else:
        m3.require(search.get('search_used') == count and sum(search['evaluated_batches']) == count
                   and not any(search[key] for key in ('truncated', 'duplicate_inputs',
                                                       'cache_hits', 'direct_used'))
                   and search['successful_moves'] == sum(item['accepted_move'] for item in path)
                   and search['phase1']['method'] == method,
                   f'neural search budget or treatment differs: {where}')


def _verify_commit(row, cfg, before, where):
    caps = dict(bs_frequency=cfg.f_max_BS, sat_frequency=cfg.f_max_Sat, sat_energy=cfg.E_max_Sat)
    for key in ('physical_violations', 'physical_raw_excess',
                'solver_rounding_corrections', 'solver_rounding_max_raw_excess'):
        m3.require(set(row[key]) == set(caps)
                   and all(type(value) in (int, float) and value == 0 for value in row[key].values()),
                   f'hard resource violation in {key}: {where}')

    shape = cfg.I, cfg.J
    work = policy._matrix(row['workload_bits'], shape, 'workload', where)
    action = row['action']
    b, local, bs, sat = (policy._matrix(action[key], shape, key, where)
                         for key in ('b', 'l', 'f_bs', 'f_sat'))
    ground, leo = (local == 0) & (b == 1), (local == 0) & (b == 0)
    m3.require(np.isin(b, (0, 1)).all() and np.array_equal(local, local_decisions(cfg, work))
               and not b[local == 1].any() and not bs[~ground].any() and not sat[~leo].any()
               and row['leo_users_by_bs'] == leo.sum(axis=1).tolist()
               and row['leo_users'] == int(leo.sum()) and row['local_users'] == int(local.sum()),
               f'illegal committed allocation: {where}')

    for values, limit in ((row['bs_node_frequency_hz'], cfg.f_max_BS),
                          (row['bs_old_node_frequency_hz'], cfg.f_max_BS),
                          (row['sat_node_frequency_hz'], cfg.f_max_Sat),
                          (row['sat_node_energy_j'], cfg.E_max_Sat)):
        m3.require(bool(values) and all(m3.nonnegative(v) and v <= limit for v in values),
                   f'raw per-node cap violated: {where}')
    m3.require(bs.sum(axis=1).tolist() == row['bs_node_frequency_hz']
               and sat.sum() == row['sat_node_frequency_hz'][-1]
               and len(row['bs_old_node_frequency_hz']) == cfg.I
               and len(row['sat_node_frequency_hz']) == len(row['sat_node_energy_j']),
               f'committed frequency ledger differs: {where}')

    rate_bs, rate_sat, prop = (policy._matrix(row['channels'][key], shape, key, where)
                               for key in ('R_bs_bps', 'R_sat_bps', 'T_prop_s'))
    tx_bs = np.divide(work, rate_bs, out=np.full(shape, np.inf), where=rate_bs > 0)
    tx_sat = np.divide(work, rate_sat, out=np.full(shape, np.inf), where=rate_sat > 0) + prop
    selected = (local == 0) & (work > 0)
    m3.require(not np.any(selected & ((ground & (tx_bs > cfg.tau)) | (leo & (tx_sat > cfg.tau)))),
               f'committed link misses the frame: {where}')

    energy = policy._matrix(row['bs_node_energy_j'], (cfg.I,), 'BS energy', where)
    after = tuple(policy._matrix(row['after'][key], dims, key, where)
                  for key, dims in zip(policy.AFTER_FIELDS, (shape, shape, (cfg.I,)), strict=True))
    penalty = policy._matrix(row['task_delay_penalty_s'], shape, 'task delay penalty', where)
    m3.require(np.array_equal(after[2], np.maximum(0., before[2] + energy - cfg.E_max_BS))
               and row['bs_virtual_queue_j'] == after[2].tolist()
               and row['backlog_total_mbit'] == float((after[0] + after[1]).sum() / 1e6)
               and row['cost_mean_seconds'] == float(penalty.mean())
               and row['true_dpp_accepted'] is True,
               f'inconsistent committed queues, delay or score: {where}')
    policy.step2.validate_score(cfg, row, before, after, 'true_dpp', where)
    return after, local, bool(np.any(selected & (tx_sat <= cfg.tau)))


def _verify_update(row, neural, labels, rng, eligible, where):
    frame = row['frame']
    if neural and eligible:
        labels.append((frame, row['search_record']['successful_moves'] > 0))
    due = neural and (frame + 1) % hybrid.UPDATE_INTERVAL == 0 and len(labels) >= hybrid.BATCH_SIZE
    m3.require(row['online_adaptation_enabled'] is neural and row['online_update_frame'] is due
               and type(row['online_updates']) is int and row['online_updates'] == int(due)
               and type(row['online_updates_shared']) is int and row['online_updates_shared'] == int(due)
               and row['online_updates_by_bs'] == [0, 0, 0]
               and type(row['replay_size']) is int and row['replay_size'] == len(labels),
               f'online replay or update schedule differs: {where}')
    batch = row['online_update']
    if due:
        indices = hybrid.select_replay_indices(rng, [corrected for _, corrected in labels])
        m3.require(batch['batch_frames'] == [labels[index][0] for index in indices]
                   and batch['corrected_batch_count'] == sum(labels[index][1] for index in indices)
                   and m3.nonnegative(batch['loss']),
                   f'online replay sample differs: {where}')
    else:
        m3.require(batch is None, f'unexpected replay update: {where}')


def verify(rows, case, method, weight, formal=True):
    """Check policy rows against the case and, for formal runs, the load binding."""
    name, cfg, _ = _protocol(case, method)
    job = (case.scenario, case.seed, name)
    neural = method != p0.C
    m3.require(isinstance(rows, list) and len(rows) == len(case.workloads) == len(case.hashes)
               and (len(rows) == 512 if formal else 0 < len(rows) <= 512),
               f'wrong Phase 3A trajectory length: {job}')
    _load_identity(rows, case, formal)
    m3.require((isinstance(weight, dict) if neural else weight is None),
               f'wrong checkpoint binding for {method}')
    if neural:
        policy.verify_initial_weight(rows, weight, job)

    device = rows[0]['compute_device']
    devices = ('cuda:0',) if formal else ('cpu', 'cuda:0')
    m3.require(device in (devices if neural else ('cpu',)), f'wrong compute device for {method}')
    shape = cfg.I, cfg.J
    before = (np.zeros(shape), np.zeros(shape), np.zeros(cfg.I))
    previous = None
    labels = deque(maxlen=hybrid.REPLAY_CAPACITY)
    rng = np.random.default_rng(case.seed)
    for frame, (row, digest) in enumerate(zip(rows, case.hashes, strict=True)):
        where = (case.scenario, case.seed, method, frame)
        m3.require((row['scenario'], row['seed'], row['method'], row['frame']) == where
                   and all(type(row[key]) is int for key in ('seed', 'policy_seed', 'frame'))
                   and row['policy_seed'] == case.seed and row['arm'] == 'legacy'
                   and row['compute_device'] == device
                   and m3.is_sha(digest) and row['exogenous_hash'] == digest == policy.base.hash_inputs(row)
                   and np.array_equal(row['workload_bits'], case.workloads[frame])
                   and m3.is_sha(row['state_hash']) and m3.is_sha(row['after_state_hash'])
                   and (previous is None or row['state_hash'] == previous),
                   f'frame identity, input or state chain differs: {where}')
        previous = row['after_state_hash']
        before, local, eligible = _verify_commit(row, cfg, before, where)
        _verify_search(row, method, local, where)
        _verify_update(row, neural, labels, rng, eligible, where)
        if not neural:
            m3.require(all(row.get(key) is None for key in ('parameter_sha256_before',
                           'parameter_sha256_after', 'initial_parameter_sha256', 'final_parameter_sha256')),
                       f'C reported neural weights: {where}')
    if neural:
        m3.validate_tensors(rows, weight, job, frozen=False)
    if formal:
        m3.require(sum(row['online_updates'] for row in rows) == (57 if neural else 0),
                   f'wrong Phase 3A update total: {job}')
