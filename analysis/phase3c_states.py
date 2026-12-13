"""Reconstruct Phase 3C decisions from the recorded legacy S1 actions."""
from hashlib import sha256
from operator import index
from pickle import dumps
from types import SimpleNamespace

from analysis import run_v2_milestone3_realistic as m3


ACTION_FIELDS = ('b', 'l', 'f_bs', 'f_sat')
COMMIT_FIELDS = (
    'after_state_hash', 'active_score', 'true_dpp_accepted', 'leo_users_by_bs',
    'physical_violations', 'physical_raw_excess', 'bs_node_frequency_hz',
    'bs_old_node_frequency_hz', 'sat_node_frequency_hz', 'sat_node_energy_j',
)


def boundary(t):
    """Return the checkpoint epoch used by decision t."""
    t = index(t)
    m3.require(0 <= t <= 512, f'invalid snapshot frame: {t}')
    return 0 if t < 64 else t // 8 * 8


def actor_hash(state_dict):
    """Hash HierAttn tensors in registration order, as parameter_summary does."""
    digest = sha256()
    for tensor in state_dict.values():
        digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def snapshot_at(states, rows, t):
    """Return the verified checkpoint for a decision or the end of a prefix."""
    from analysis.phase3b_model import head_hash

    t = index(t)
    key = boundary(t)
    m3.require(0 < len(rows) <= 512 and t <= len(rows) and key in states,
               f'missing snapshot at frame {t} (boundary {key})')
    if t == len(rows):
        row, side = rows[-1], 'after'
    else:
        row, side = rows[t], 'before'
    snapshot = states[key]
    actor, head = snapshot['actor'], snapshot['head']
    m3.require(actor is not None and actor_hash(actor) == row[f'parameter_sha256_{side}'],
               f'actor snapshot hash differs at frame {t} (boundary {key})')
    head_sha = None if head is None else head_hash(SimpleNamespace(state_dict=lambda: head))
    m3.require(head_sha == row[f'head_{side}'],
               f'head snapshot hash differs at frame {t} (boundary {key})')
    return snapshot


def _prepared_context(env):
    """Capture commit inputs outside the queue hash."""
    return dumps((vars(env.cfg), env._sat_frame_plan, env.current_old_bs_plan, env.sat_ledger_ids,
                  env.current_q_sat_reduction_mat, env.current_e_sat_old,
                  env.T_Sat_left_prev, env.current_sat_energy_limit, env.current_sat_old_left,
                  env.current_d_bs, env.current_h_sq, env.current_snr_ue_leo, env.current_uavr_power,
                  tuple((key, len(values)) for key, values in env.history.items())))


def iter_states(job, rows, case, channel_seed):
    """Yield prepared decision states, then commit the archived action on resumption."""
    import numpy as np
    import torch

    from analysis import p0_experiment as p0
    from analysis import phase3a_inputs, phase3b_inputs, phase3c_inputs
    from analysis import v2_milestone3_policy as policy
    from analysis.phase11_replay import _fixed_action
    from analysis.phase2_search import History, _station_demand_bits
    from analysis.run_search_ablation import make_env, state_summary
    from analysis.scale_3x10_topk_decoder import TopKDecoder
    from core.agents.lda_agent import LDAAgent
    from core.models.dnn_model import get_input_vector

    s, r, method = job
    bindings = [source.binding(r) for source in (phase3a_inputs, phase3b_inputs, phase3c_inputs)]
    by_channel = {binding['channel_seed']: binding for binding in bindings}
    m3.require(s in phase3c_inputs.SCENARIOS and method in phase3c_inputs.METHODS
               and type(channel_seed) is int and channel_seed in by_channel,
               f'invalid replay binding: {job}')
    binding = by_channel[channel_seed]
    horizon = len(case.workloads)
    m3.require(case.scenario == 'S1' and type(case.seed) is int and case.seed == binding['policy_seed']
               and (case.cfg.channel_backend, case.cfg.I, case.cfg.J) == ('legacy', 3, 10)
               and case.pass_mask is None and case.legacy_tape is not None
               and 0 < len(rows) <= horizon == len(case.hashes) == len(case.legacy_tape) <= 512,
               f'invalid legacy S1 case or replay prefix: {job}')

    _, cfg, _ = p0.configure(case, p0.C if method == p0.C else p0.ONLINE)
    cfg.dnn_device = 'cpu'
    policy.set_seed(case.seed, use_cuda=False)
    env = make_env(cfg, channel_seed)
    scorer = object.__new__(LDAAgent)
    scorer.cfg = cfg
    scorer._configure_paoi_ablation()
    observer, history = p0.Observer(), History()
    committed_leo = np.zeros(cfg.I, dtype=np.int64)
    previous = None

    for frame, row in enumerate(rows):
        where = (*job, frame)
        m3.require((row['scenario'], row['seed'], row['method'], row['frame'], row['arm'])
                   == (case.scenario, case.seed, method, frame, 'legacy')
                   and all(type(row[key]) is int for key in ('seed', 'frame', 'policy_seed'))
                   and row.get('load_scenario', s) == s
                   and all(key not in row or (type(row[key]) is int and row[key] == value)
                           for key, value in binding.items()),
                   f'archived frame binding differs: {where}')
        work, rates, inputs = policy._inputs(case, env, frame, where)
        before, state_hash = policy._state(env)
        m3.require(env.frame_count == frame and row['state_hash'] == state_hash
                   and (previous is None or previous == state_hash)
                   and row['exogenous_hash'] == inputs['exogenous_hash'] == policy.base.hash_inputs(row),
                   f'archived input or pre-decision state chain differs: {where}')

        env.prepare_frame()
        state = get_input_vector(work, env.Q_bs, env.Q_sat, env.E_BS, env.T_BS_left_prev,
                                 rates[0], rates[1], T_prop=rates[2], tau=cfg.tau)[:1]
        m3.require(state.shape == (1, 186) and state.device.type == 'cpu'
                   and state.dtype == torch.float32 and torch.isfinite(state).all().item(),
                   f'invalid prepared actor state: {where}')

        archived = row['action']
        action = {key: np.array(archived[key], copy=True) for key in ACTION_FIELDS}
        action_sha = m3.checksum(archived)
        m3.require(action_sha == m3.checksum({key: array.tolist() for key, array in action.items()})
                   and row.get('action_hash', action_sha) == action_sha,
                   f'archived action hash differs: {where}')
        bs_ok, sat_ok = policy._legacy_route_masks(env, work, rates)
        topk = TopKDecoder(np.zeros_like(work), action['l'], work, bs_ok=bs_ok, sat_ok=sat_ok)
        m3.require(topk.is_legal(action['b']), f'archived action is physically infeasible: {where}')
        n = topk.optional.sum(axis=1, dtype=np.int64)
        y = (topk.optional & (action['b'] == 0)).sum(axis=1, dtype=np.int64)
        quota = row.get('quota')
        m3.require(np.array_equal(row.get('eligible_sat_mask', topk.eligible), topk.eligible)
                   and np.array_equal(row.get('forced_sat_mask', topk.forced_leo), topk.forced_leo)
                   and (quota is None or np.array_equal(quota['n'], n)),
                   f'archived route constraints differ: {where}')

        _fixed_action(scorer, policy, env, work, rates, action, where)
        m3.require(action['details']['upper_objective_mode'] == 'true_dpp'
                   and action['G1'] == action['details']['true_dpp'] == row['active_score']
                   and state_summary(env)['hash'] == state_hash,
                   f'fixed action score or pre-decision state differs: {where}')
        routes = policy._routes(env, work, rates, action, where)
        demand = _station_demand_bits(work, action['l'])
        context = _prepared_context(env)
        yield dict(frame=frame, env=env, work=work.copy(), rates=tuple(rate.copy() for rate in rates),
                   action={key: action[key].copy() for key in ACTION_FIELDS}, state=state.clone(),
                   optional=topk.optional.copy(), n=n, y=y, committed_leo=committed_leo.copy(),
                   rolling=history.rolling_demand(demand))

        m3.require(env.frame_count == frame and state_summary(env)['hash'] == state_hash
                   and _prepared_context(env) == context,
                   f'yielded environment changed before commit: {where}')
        committed = policy._commit(env, frame, work, action, routes, before, observer, where)
        m3.require(all(committed[key] == row[key] for key in COMMIT_FIELDS),
                   f'committed state, score or physical ledger differs: {where}')
        previous = committed['after_state_hash']
        committed_leo += committed['leo_users_by_bs']
        history.commit(demand, None, None, None, committed['true_dpp_accepted'])
