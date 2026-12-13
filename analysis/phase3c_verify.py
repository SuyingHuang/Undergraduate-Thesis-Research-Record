"""Verify Phase 3C decisions, committed replay labels and checkpoint boundaries."""
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from analysis import phase3a_inputs, phase3b_inputs
from analysis import phase3a_policy as phase3a
from analysis import phase3b_model as quota_model
from analysis import phase3c_inputs as inputs
from analysis import phase3c_online as online
from analysis import run_v2_milestone3_realistic as m3
from analysis import v2_hybrid_search as hybrid
from analysis import v2_milestone3_policy as legacy
from analysis.phase3b_policy import _verify_path
from analysis.search_ablation import parameter_summary
from core.models.dnn_model import get_input_vector
from core.models.v2_actors import make_actor


QUOTA = (inputs.METHODS[2], *inputs.METHODS[5:])
GLOBAL = ('Global_QSum', 'Global_K4')
C = phase3a.p0.C
require = m3.require


def _verify_heads(rows, method, head_sha256, formal=False):
    initial = rows[0]['head_before']
    anchor = rows[0]['anchor_sha256']
    has_head, anchored = method in inputs.HEAD, method in inputs.ANCHOR
    if has_head:
        require(m3.is_sha(initial) and (head_sha256 == initial
                or (head_sha256 is None and not formal)), f'wrong head checkpoint: {method}')
    else:
        require(initial is head_sha256 is None, f'unexpected head checkpoint: {method}')
    require(m3.is_sha(anchor) if anchored else anchor is None,
            f'wrong anchor identity: {method}')
    require(rows[0].get('initial_head_sha256', initial) == initial,
            f'wrong initial head endpoint: {method}')

    current = initial
    for row in rows:
        where = (method, row['frame'])
        before, after = row['head_before'], row['head_after']
        update = row['quota_update']
        due = method in inputs.SD and row['online_update_frame']
        require(before == current and row['anchor_sha256'] == anchor
                and (isinstance(update, dict) if due else update is None),
                f'wrong head or anchor transition: {where}')
        if has_head:
            require(row['quota']['head_sha256'] == before, f'wrong decision head hash: {where}')
        if due:
            backbone = row['online_update']
            require(m3.is_sha(after) and after != before
                    and (update['head_before'], update['head_after']) == (before, after)
                    and update['batch_frames'] == backbone['batch_frames']
                    and type(update['corrected_batch_count']) is int
                    and update['corrected_batch_count'] == backbone['corrected_batch_count']
                    and all(m3.nonnegative(update[key]) for key in ('loss', 'grad_norm', 'delta_norm'))
                    and update['delta_norm'] > 0
                    and all(m3.is_sha(update[key]) for key in ('sites_sha256', 'label_sha256')),
                    f'wrong head update evidence: {where}')
        else:
            require(after == before, f'head changed outside an SD update: {where}')
        current = after
    require(rows[-1].get('final_head_sha256', current) == current,
            f'wrong final head endpoint: {method}')


def _verify_distribution(quota, n, where):
    probs = legacy._matrix(quota['probs'], (3, 11), 'quota probabilities', where)
    mu = legacy._matrix(quota['mu'], (3,), 'quota expectations', where)
    classes = np.arange(11)
    require(np.all(probs <= 1) and not probs[classes > n[:, None]].any()
            and np.allclose(probs.sum(axis=1), 1., atol=1e-6, rtol=0.)
            and np.allclose(probs @ classes, mu, atol=1e-6, rtol=2e-7),
            f'invalid quota distribution or expectations: {where}')
    return mu


def _verify_quota(row, method, tau, initial_actor):
    where = (method, row['frame'])
    quota, search = row['quota'], row['search_record']
    logits = np.asarray(quota['logits'], dtype=float)
    require(logits.shape == (3, 10) and np.isfinite(logits).all(), f'invalid LEO logits: {where}')
    work = np.asarray(row['workload_bits'], dtype=float)
    bs, sat, prop = (np.asarray(row['channels'][key], dtype=float)
                     for key in ('R_bs_bps', 'R_sat_bps', 'T_prop_s'))
    bs_time = np.divide(work, bs, out=np.full_like(work, np.inf), where=bs > 0)
    sat_time = np.divide(work, sat, out=np.full_like(work, np.inf), where=sat > 0) + prop
    topk = hybrid.TopKDecoder(logits, row['action']['l'], work,
                              bs_ok=bs_time <= tau, sat_ok=sat_time <= tau)
    n = topk.optional.sum(axis=1)
    available, mandatory = int(n.sum()), int(topk.forced_leo.sum())
    require(quota['n'] == n.tolist() and all(type(v) is int for v in quota['n'])
            and row['eligible_sat_mask'] == topk.eligible.tolist()
            and row['forced_sat_mask'] == topk.forced_leo.tolist()
            and row['eligible_sat_users'] == int(topk.eligible.sum())
            and row['forced_sat_users_count'] == mandatory
            and row['eligible_optional_users'] == available,
            f'wrong optional or forced route ledger: {where}')

    forecast = search['forecast_total_leo']
    require(m3.nonnegative(forecast) and forecast <= logits.size
            and search['forecast_source'] == 'actor_count_head', f'invalid actor count forecast: {where}')
    k0 = min(available, max(0, round(forecast) - mandatory))
    site, live = quota['site_sha256'], quota['live_site_sha256']
    require(m3.is_sha(live), f'missing live quota features: {where}')
    if method in inputs.HEAD:
        require(m3.is_sha(site)
                and (site == live or (method in inputs.ANCHOR
                                      and row['parameter_sha256_before'] != initial_actor)),
                f'wrong quota feature source: {where}')
        mu = _verify_distribution(quota, n, where)
        kq = min(available, max(0, round(float(np.sum(mu, dtype=np.float64)))))
    else:
        require(quota['head_sha256'] is None and site is None and quota['probs'] is None,
                f'unexpected head inference evidence: {where}')
        mu = np.full(3, k0 / 3) if method == 'Uniform_K0' else None
        kq = None
        if mu is None:
            require(quota['mu'] is None, f'unexpected allocation means: {where}')
        else:
            observed = legacy._matrix(quota['mu'], (3,), 'uniform quota means', where)
            require(np.allclose(observed, mu, atol=1e-6, rtol=0.), f'wrong uniform quota means: {where}')

    if method in ('Global_K4', 'Station_K4'):
        k = min(available, 4)
    elif 'QSum' in method:
        k = kq
    else:
        k = k0
    for key, expected in (('k0', k0), ('kq', kq), ('k', k)):
        require(type(quota[key]) is type(expected) and quota[key] == expected,
                f'wrong quota total {key}: {where}')

    global_mask = topk.prefix(k)
    station_q = None if method in GLOBAL else quota_model.allocate(k, mu, topk, logits)
    target = global_mask if station_q is None else quota_model.station_mask(topk, station_q)
    q = (topk.optional & (target == 0)).sum(axis=1)
    require(quota['q'] == q.tolist() and all(type(v) is int for v in quota['q'])
            and np.all((0 <= q) & (q <= n)) and int(q.sum()) == k
            and np.array_equal(quota['global_mask'], global_mask)
            and np.array_equal(quota['target_mask'], target), f'wrong quota target: {where}')

    first = quota_model.candidate_batch(topk, k, station_q)[:search['budget']]
    phase = search['phase1']
    require(search['forecast_optional_k'] == phase['forecast_optional_k'] == k0
            and search['ranked_optional_flat_indices'] == list(topk.ranking)
            and phase['budget'] == search['budget'] and phase['mandatory'] == mandatory
            and phase['available_optional_users'] == available
            and phase['multiscale_triggered'] is (k >= 7)
            and phase['first_total'] == len(first)
            and phase['first_counts'] == [topk.optional_count(mask) for mask in first]
            and phase['first_kinds'] == ['prefix'] * len(first)
            and any(np.array_equal(mask, target) for mask in first),
            f'wrong quota ranking or first-round evidence: {where}')
    _verify_path(row, topk, first, where)


def _same_radio_frame(actual, expected):
    if not all(np.array_equal(actual[name], expected[name]) for name in ('R_bs', 'R_sat', 'T_prop')):
        return False
    rng, expected_rng = actual['rng_state'], expected['rng_state']
    return len(rng) == len(expected_rng) and all(
        np.array_equal(value, reference) for value, reference in zip(rng, expected_rng, strict=True))


def _label_channel_seed(rows, case):
    if 'channel_seed' in rows[0]:
        # Phase 3A's verifier has already checked the full Phase 3C binding.
        return rows[0]['channel_seed']

    # Only an unbound development prefix can reach this branch.
    candidates = set()
    for protocol in (phase3a_inputs, phase3b_inputs, inputs):
        for replicate in range(10):
            binding = protocol.binding(replicate)
            if binding['policy_seed'] == case.seed:
                candidates.add(binding['channel_seed'])
    matches = []
    for seed in sorted(candidates):
        tape = phase3a_inputs._legacy_tape(seed)[:len(rows)]
        if all(_same_radio_frame(actual, expected)
               for actual, expected in zip(case.legacy_tape, tape, strict=True)):
            matches.append(seed)
    require(len(matches) == 1, f'expected one channel seed for the development tape: {case.seed}')
    return matches[0]


def _verify_labels(rows, case):
    """Replay fixed allocations to recover the exact predecision float32 inputs."""
    from analysis.phase11_replay import _fixed_action
    from core.agents.lda_agent import LDAAgent

    updates = [row for row in rows if row['quota_update'] is not None]
    if not updates:
        return
    _, cfg, _ = phase3a.p0.configure(case, phase3a.p0.ONLINE)
    rng = np.random.get_state()
    try:
        env = legacy.make_env(cfg, _label_channel_seed(rows, case))
        scorer = object.__new__(LDAAgent)
        scorer.cfg = cfg
        scorer._configure_paoi_ablation()
        labels = {}
        for row in rows[:updates[-1]['frame'] + 1]:
            frame = row['frame']
            where = (row['method'], frame)
            work, rates, _ = legacy._inputs(case, env, frame, where)
            before, digest = legacy._state(env)
            require(digest == row['state_hash'], f'committed replay state differs: {where}')
            env.prepare_frame()
            state = get_input_vector(work, *before, env.T_BS_left_prev, *rates[:2],
                                     T_prop=rates[2], tau=cfg.tau)[0].contiguous()
            state_sha = sha256(state.numpy().tobytes()).hexdigest()
            require(row.get('state_sha256', state_sha) == state_sha,
                    f'actor input hash differs: {where}')
            action = {key: np.asarray(value) for key, value in row['action'].items()}
            bs_ok, sat_ok = legacy._legacy_route_masks(env, work, rates)
            offload = (work > 0) & (action['l'] == 0)
            if (offload & sat_ok).any():
                # JSON checksums distinguish scorer integer bits from boolean masks.
                b = action['b'].astype(np.int64)
                optional, n, y = online.label(work, action['l'], b, bs_ok, sat_ok)
                labels[frame] = dict(frame=frame, state_sha256=state_sha, optional=optional.tolist(),
                                     n=n.tolist(), y=y.tolist(), b=b.tolist(),
                                     corrected=bool(row['search_record']['successful_moves'] > 0))
            update = row['quota_update']
            if update is not None:
                batch_frames = update['batch_frames']
                require(all(type(index) is int and index in labels for index in batch_frames),
                        f'missing committed label in head update: {where}')
                require(update['label_sha256'] == m3.checksum([labels[index] for index in batch_frames]),
                        f'wrong committed label hash: {where}')

            _fixed_action(scorer, legacy, env, work, rates, action, where)
            env.step(action, work)
            require(legacy._state(env)[1] == row['after_state_hash'],
                    f'committed replay result differs: {where}')
    finally:
        np.random.set_state(rng)


def _verify_clocks(row, method):
    clocks = dict(anchor_ms=method in inputs.ANCHOR, quota_head_ms=method in inputs.HEAD,
                  probability_ms=method in inputs.HEAD, quota_decode_ms=method in QUOTA,
                  backbone_train_ms=row['online_update_frame'])
    for key, used in clocks.items():
        value = row[key]
        require(value is None or (used and m3.nonnegative(value)), f'invalid {key}: {method}/{row["frame"]}')
    if row['quota_update'] is not None:
        for key in ('feature_ms', 'head_train_ms'):
            value = row['quota_update'][key]
            require(value is None or m3.nonnegative(value), f'invalid {key}: {method}/{row["frame"]}')


def verify(rows, case, method, weight, formal=True, head_sha256=None):
    """Audit the trajectory against the Phase 3C inputs and matched checkpoints."""
    with patch.object(phase3a, 'inputs', inputs):
        phase3a.verify(rows, case, method, weight, formal=formal)
    _verify_heads(rows, method, head_sha256, formal)
    initial_actor = rows[0]['parameter_sha256_before']
    for row in rows:
        if method in QUOTA:
            _verify_quota(row, method, case.cfg.tau, initial_actor)
        else:
            require('quota' not in row, f'unexpected quota evidence: {method}/{row["frame"]}')
        _verify_clocks(row, method)
    if method in inputs.SD:
        _verify_labels(rows, case)


def _load_snapshot(module, state, storage, where):
    expected = module.state_dict()
    require(isinstance(state, dict) and state.keys() == expected.keys(),
            f'wrong snapshot tensor names: {where}')
    for name, value in state.items():
        reference = expected[name]
        require(torch.is_tensor(value) and value.device.type == 'cpu' and not value.requires_grad
                and value.shape == reference.shape and value.dtype == reference.dtype
                and value.layout == reference.layout and value.isfinite().all().item(),
                f'invalid snapshot tensor {name}: {where}')
        address = value.untyped_storage().data_ptr()
        require(address not in storage, f'aliased snapshot tensor {name}: {where}')
        storage.add(address)
    module.load_state_dict(state, strict=True)


def verify_snapshots(snapshots, rows, method, weight, head_sha256=None):
    """Bind CPU snapshot tensors to the state after exactly the preceding frames."""
    require(method in inputs.METHODS and isinstance(rows, list) and 0 < len(rows) <= 512
            and all(type(row['frame']) is int and (row['method'], row['frame']) == (method, frame)
                    for frame, row in enumerate(rows)), f'invalid snapshot trajectory: {method}')
    require(isinstance(snapshots, dict) and all(type(key) is int for key in snapshots),
            f'invalid snapshot positions: {method}')
    _verify_heads(rows, method, head_sha256)
    if method == C:
        require(not snapshots and weight is None, f'unexpected C snapshots or weight: {method}')
        return

    require(isinstance(weight, dict) and weight['architecture'] == 'HierAttn'
            and all(row['seed'] == weight['seed'] for row in rows)
            and m3.is_sha(weight['tensor_sha256']), f'invalid snapshot checkpoint: {method}')
    initial = current = weight['tensor_sha256']
    boundaries = {0: (initial, rows[0]['head_before'])}
    replay_size = 0
    for boundary, row in enumerate(rows, 1):
        before, after = row['parameter_sha256_before'], row['parameter_sha256_after']
        eligible = any(any(station) for station in row['eligible_sat_mask'])
        replay_size = min(hybrid.REPLAY_CAPACITY, replay_size + int(eligible))
        due = boundary % hybrid.UPDATE_INTERVAL == 0 and replay_size >= hybrid.BATCH_SIZE
        require(type(row['replay_size']) is int and row['replay_size'] == replay_size
                and row['online_update_frame'] is due and type(row['online_updates']) is int
                and row['online_updates'] == int(due) and row['online_updates_shared'] == int(due)
                and before == current and m3.is_sha(after) and (after != before) is due,
                f'wrong backbone boundary transition: {method}/{boundary}')
        if due:
            boundaries[boundary] = (after, row['head_after'])
        current = after
    require(rows[0].get('initial_parameter_sha256', initial) == initial
            and rows[-1].get('final_parameter_sha256', current) == current
            and snapshots.keys() == boundaries.keys(), f'wrong snapshot endpoints or positions: {method}')

    with torch.random.fork_rng(devices=[]):
        actor = make_actor(weight['architecture']).cpu()
        head = quota_model.QuotaHead().cpu() if method in inputs.HEAD else None
    storage = set()
    for boundary, (actor_sha, head_sha) in boundaries.items():
        where = (method, boundary)
        snapshot = snapshots[boundary]
        require(isinstance(snapshot, dict) and snapshot.keys() == {'actor', 'head'},
                f'wrong snapshot contents: {where}')
        _load_snapshot(actor, snapshot['actor'], storage, where)
        signature = parameter_summary(SimpleNamespace(actors=actor))
        require(signature['hash'] == actor_sha and signature['parameter_count'] == weight['parameter_count'],
                f'wrong backbone tensors: {where}')
        if boundary == 0 and method in inputs.ANCHOR:
            require(quota_model.head_hash(online.Anchor(actor)) == rows[0]['anchor_sha256'],
                    f'anchor differs from the initial backbone: {where}')
        if head is None:
            require(snapshot['head'] is None, f'unexpected head tensors: {where}')
        else:
            _load_snapshot(head, snapshot['head'], storage, where)
            require(quota_model.head_hash(head) == head_sha, f'wrong head tensors: {where}')
