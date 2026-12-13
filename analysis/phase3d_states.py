"""Replay sealed Phase 3D decisions on the legacy S1 physical environment."""

from operator import index
from types import SimpleNamespace

from analysis import run_v2_milestone3_realistic as m3
from analysis.phase3c_states import (
    ACTION_FIELDS, COMMIT_FIELDS, _prepared_context, actor_hash, boundary,
)


def _signature(row, side):
    return row[f'parameter_sha256_{side}'], row[f'head_{side}']


def _verify_snapshot(row, snapshot, side):
    import torch

    from analysis.phase3b_model import head_hash

    where = (row['method'], row['frame'], side)
    m3.require(isinstance(snapshot, dict) and snapshot.keys() == {'actor', 'head'},
               f'invalid snapshot contents: {where}')
    actor, head = snapshot['actor'], snapshot['head']
    m3.require(isinstance(actor, dict) and actor and (head is None or isinstance(head, dict))
               and all(torch.is_tensor(tensor) and tensor.device.type == 'cpu' and not tensor.requires_grad
                       for part in (actor, head) if part is not None for tensor in part.values()),
               f'expected detached CPU snapshot tensors: {where}')
    actor_sha, head_sha = _signature(row, side)
    m3.require(m3.is_sha(actor_sha) and actor_hash(actor) == actor_sha,
               f'actor snapshot hash differs: {where}')
    observed = None if head is None else head_hash(SimpleNamespace(state_dict=lambda: head))
    m3.require(observed == head_sha, f'head snapshot hash differs: {where}')


def snapshot_at(states, rows, t):
    """Return the verified pre-decision checkpoint or the end of a prefix."""
    t = index(t)
    key = boundary(t)
    m3.require(0 < len(rows) <= 512 and t <= len(rows) and key in states,
               f'missing snapshot at frame {t} (boundary {key})')
    terminal = t == len(rows)
    frame, side = (t - 1, 'after') if terminal else (t, 'before')
    row = rows[frame]
    m3.require(type(row['frame']) is int and row['frame'] == frame,
               f'snapshot row is out of order at frame {t}')
    if key < len(rows):
        first = rows[key]
        m3.require(type(first['frame']) is int and first['frame'] == key
                   and first['method'] == row['method']
                   and _signature(first, 'before') == _signature(row, side),
                   f'checkpoint boundary differs at frame {t} (boundary {key})')
    if key:
        previous = rows[key - 1]
        m3.require(type(previous['frame']) is int and previous['frame'] == key - 1
                   and previous['method'] == row['method']
                   and _signature(previous, 'after') == _signature(row, side),
                   f'checkpoint transition differs at frame {t} (boundary {key})')
    snapshot = states[key]
    _verify_snapshot(row, snapshot, side)
    return snapshot


def _replay_binding(job, channel_seed):
    from analysis import phase3a_inputs, phase3b_inputs, phase3c_inputs

    s, r, method = job
    m3.require(type(r) is int and 0 <= r < 10 and type(channel_seed) is int
               and s in phase3c_inputs.SCENARIOS, f'invalid replay binding: {job}')
    sources = (phase3a_inputs, phase3b_inputs, phase3c_inputs)
    by_channel = {source.binding(r)['channel_seed']: source for source in sources}
    formal = channel_seed == 34000 + r
    m3.require(formal or channel_seed in by_channel, f'invalid replay channel seed: {job}')
    if formal or method not in phase3c_inputs.METHODS:
        from analysis import phase3d_inputs

        m3.require(method in phase3d_inputs.METHODS, f'invalid Phase 3D method: {job}')
        control = method in phase3d_inputs.C
    else:
        control = method == 'C_trueDPP_b16'
    if formal:
        source = phase3d_inputs
        expected = dict(phase3c_inputs.binding(r), workload_seed=44000 + r, channel_seed=channel_seed)
        m3.require(source.binding(r) == expected, f'Phase 3D input binding differs: {job}')
        return source, expected, formal, control
    source = by_channel[channel_seed]
    binding = source.binding(r)
    return source, binding, formal, control


def _verify_search(row, topk, committed_leo, budget, where):
    import numpy as np

    search = row['search_record']
    path, count = search['candidate_path'], row['candidate_count']
    m3.require(type(count) is int and 1 <= count == search['used'] == len(path) <= budget
               and search['budget'] == search['search_limit'] == budget
               and search['reserved_fallback'] == search['fallback_used'] == 0,
               f'archived evaluation budget differs: {where}')
    masks = [np.asarray(candidate['b']) for candidate in path]
    m3.require(all(topk.is_legal(mask) for mask in masks)
               and len({mask.astype(np.uint8).tobytes() for mask in masks}) == count
               and all(np.isfinite(candidate['active_score']) for candidate in path)
               and any(candidate['b'] == row['action']['b']
                       and candidate['active_score'] == row['active_score'] for candidate in path)
               and np.array_equal(search.get('committed_leo_users_by_bs', committed_leo), committed_leo),
               f'archived candidate path or LEO history differs: {where}')


def iter_states(job, rows, case, channel_seed):
    """Yield the prepared state before committing each archived action on resumption."""
    import numpy as np
    import torch

    from analysis import p0_experiment as p0
    from analysis import v2_milestone3_policy as policy
    from analysis.phase3a_inputs import _legacy_tape
    from analysis.phase11_replay import _fixed_action
    from analysis.phase2_search import History, _station_demand_bits
    from analysis.run_search_ablation import make_env, state_summary
    from analysis.scale_3x10_topk_decoder import TopKDecoder
    from core.agents.lda_agent import LDAAgent
    from core.models.dnn_model import get_input_vector

    s, r, method = job
    source, binding, formal, control = _replay_binding(job, channel_seed)
    horizon = len(case.workloads)
    m3.require(case.scenario == 'S1' and type(case.seed) is int and case.seed == binding['policy_seed']
               and (case.cfg.channel_backend, case.cfg.I, case.cfg.J) == ('legacy', 3, 10)
               and case.pass_mask is None and case.legacy_tape is not None
               and 0 < len(rows) <= horizon == len(case.hashes) == len(case.legacy_tape) <= 512
               and np.array_equal(case.workloads, source.workloads(s, r)[:horizon]),
               f'invalid legacy S1 case, workload or replay prefix: {job}')
    tape = _legacy_tape(channel_seed)
    _, cfg, learner = p0.configure(case, p0.C if control else p0.ONLINE)
    m3.require(cfg.upper_objective_mode == 'true_dpp' and cfg.eval_budget == 16
               and learner == (None if control else 'onlineSD'), f'wrong P0 replay policy: {job}')
    cfg.dnn_device = 'cpu'
    env = make_env(cfg, channel_seed)
    scorer = object.__new__(LDAAgent)
    scorer.cfg = cfg
    scorer._configure_paoi_ablation()
    observer, history = p0.Observer(), History()
    committed_leo = np.zeros(cfg.I, dtype=np.int64)
    previous = None

    for frame, row in enumerate(rows):
        where = (*job, frame)
        m3.require((row.get('scenario'), row.get('seed'), row.get('method'), row.get('frame'), row.get('arm'))
                   == (case.scenario, case.seed, method, frame, 'legacy')
                   and type(row['seed']) is int and type(row['frame']) is int
                   and row.get('load_scenario', None if formal else s) == s
                   and all((not formal and key != 'policy_seed' and key not in row)
                           or (type(row.get(key)) is int and row[key] == value)
                           for key, value in binding.items()), f'archived frame binding differs: {where}')
        expected_radio = tape[frame]
        m3.require(all(np.array_equal(value, expected) for value, expected in zip(
            case.legacy_tape[frame]['rng_state'], expected_radio['rng_state'], strict=True)),
            f'channel tape RNG differs: {where}')
        # The legacy channel loader installs its tape RNG globally.
        rng = np.random.get_state()
        try:
            work, rates, inputs = policy._inputs(case, env, frame, where)
        finally:
            np.random.set_state(rng)
        before, state_hash = policy._state(env)
        m3.require(env.frame_count == frame and row['state_hash'] == state_hash
                   and (previous is None or previous == state_hash)
                   and row['exogenous_hash'] == inputs['exogenous_hash'] == policy.base.hash_inputs(row)
                   and all(np.array_equal(rate, expected_radio[name])
                           for rate, name in zip(rates, ('R_bs', 'R_sat', 'T_prop'), strict=True)),
                   f'archived inputs or pre-decision state chain differs: {where}')

        env.prepare_frame()
        state = get_input_vector(work, env.Q_bs, env.Q_sat, env.E_BS, env.T_BS_left_prev,
                                 rates[0], rates[1], T_prop=rates[2], tau=cfg.tau)[:1]
        m3.require(state.shape == (1, 186) and state.device.type == 'cpu'
                   and state.dtype == torch.float32 and state.isfinite().all().item(),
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
        _verify_search(row, topk, committed_leo, cfg.eval_budget, where)

        _fixed_action(scorer, policy, env, work, rates, action, where)
        m3.require(action['details']['upper_objective_mode'] == row['upper_objective_mode'] == 'true_dpp'
                   and action['G1'] == action['details']['true_dpp'] == row['active_score']
                   and row['true_dpp_accepted'] is True and state_summary(env)['hash'] == state_hash,
                   f'fixed action score or pre-decision state differs: {where}')
        routes = policy._routes(env, work, rates, action, where)
        demand = _station_demand_bits(work, action['l'])
        context = _prepared_context(env)
        yield dict(frame=frame, env=env, work=work.copy(), rates=tuple(rate.copy() for rate in rates),
                   action={key: action[key].copy() for key in ACTION_FIELDS}, state=state.clone(),
                   optional=topk.optional.copy(), n=n, y=y, committed_leo=committed_leo.copy(),
                   rolling=history.rolling_demand(demand))

        m3.require(env.frame_count == frame and state_summary(env)['hash'] == state_hash
                   and _prepared_context(env) == context, f'yielded environment changed before commit: {where}')
        committed = policy._commit(env, frame, work, action, routes, before, observer, where)
        witnesses = (key for key in committed if key.startswith('true_dpp_'))
        m3.require(all(committed[key] == row.get(key) for key in (*COMMIT_FIELDS, *witnesses, 'after')),
                   f'committed state, TrueDPP witness or physical ledger differs: {where}')
        previous = committed['after_state_hash']
        committed_leo += committed['leo_users_by_bs']
        history.commit(demand, None, None, None, committed['true_dpp_accepted'])


def verify_outputs(row, snapshot, *, state=None):
    """Verify an N5/N9 decision against a snapshot selected by snapshot_at.

    Supply the frame's replayed ``state`` for CPU inference, or use a sealed
    ``actor_state`` if present. Return ``'signatures_only'`` when the input is
    unavailable, and ``'cpu'`` when the numeric outputs were also checked.
    """
    import numpy as np
    import torch

    from analysis import phase3b_model as model
    from analysis.phase3c_policy import _head_distribution
    from analysis.phase3c_verify import _load_snapshot, _verify_distribution
    from core.models.v2_actors import make_actor

    where = (row['method'], row['frame'])
    m3.require(row['method'] in ('Station_K0', 'Station_K4'), f'wrong mother method: {where}')
    _verify_snapshot(row, snapshot, 'before')
    quota = row['quota']
    head_sha = row['head_before']
    m3.require(m3.is_sha(head_sha) and head_sha == row['head_after'] == quota['head_sha256']
               and row.get('quota_update') is None and row.get('anchor_sha256') is None
               and m3.is_sha(quota['site_sha256']) and quota['site_sha256'] == quota['live_site_sha256'],
               f'mother head or live feature signature differs: {where}')
    n = np.asarray(quota['n'])
    logits = np.asarray(quota['logits'], dtype=float)
    forecast = row['search_record']['forecast_total_leo']
    m3.require(n.shape == (3,) and all(type(v) is int and 0 <= v <= 10 for v in quota['n'])
               and logits.shape == (3, 10) and np.isfinite(logits).all()
               and row['search_record']['forecast_source'] == 'actor_count_head'
               and m3.nonnegative(forecast) and forecast <= 30,
               f'invalid sealed neural outputs: {where}')
    _verify_distribution(quota, n, where)
    with torch.random.fork_rng(devices=[]):
        actor, head = make_actor('HierAttn').cpu().eval(), model.QuotaHead().cpu().eval()
    storage = set()
    _load_snapshot(actor, snapshot['actor'], storage, where)
    _load_snapshot(head, snapshot['head'], storage, where)

    recorded_state = row.get('actor_state')
    if state is None:
        state = recorded_state
    if state is None:
        return 'signatures_only'
    state = torch.as_tensor(state, dtype=torch.float32, device='cpu')
    if state.shape == (186,):
        state = state.unsqueeze(0)
    m3.require(state.shape == (1, 186) and state.isfinite().all().item(), f'invalid actor input: {where}')
    if recorded_state is not None:
        recorded = torch.as_tensor(recorded_state, dtype=torch.float32, device='cpu')
        m3.require(recorded.shape in ((186,), (1, 186)) and torch.equal(recorded.reshape_as(state), state),
                   f'replayed actor input differs from sealed input: {where}')
    with torch.inference_mode():
        cpu_logits, cpu_forecast, sites = model.backbone_outputs(actor, state)
        probs, mu, _, _ = _head_distribution(head, sites, n, profile=False)
    for name, actual, expected in (
        ('logits', cpu_logits[0].numpy(), logits), ('forecast', cpu_forecast.item(), forecast),
        ('probs', probs, quota['probs']), ('mu', mu, quota['mu']),
    ):
        # GPU attention and CPU kernels may accumulate float32 in different orders.
        m3.require(np.allclose(actual, expected, rtol=2e-5, atol=2e-5),
                   f'CPU mother {name} differs: {where}')
    return 'cpu'
