"""Mask enumeration and True DPP scoring for prepared Phase 3D frames."""

from itertools import combinations, product
from math import comb, isfinite, prod

import numpy as np


def _mask_arrays(mask, optional):
    mask = np.asarray(mask)
    optional = np.asarray(optional, dtype=bool)
    if mask.ndim != 2 or mask.shape != optional.shape or not np.isin(mask, (0, 1)).all():
        raise ValueError('expected a binary station-by-user mask and matching optional routes')
    return mask, optional


def _swaps(mask, optional, same_station):
    mask, optional = _mask_arrays(mask, optional)
    leo = map(tuple, np.argwhere(optional & (mask == 0)).tolist())
    ground = map(tuple, np.argwhere(optional & (mask == 1)).tolist())
    for source, target in product(leo, ground):
        if (source[0] == target[0]) == same_station:
            candidate = mask.copy()
            candidate[source], candidate[target] = 1, 0
            yield source, target, candidate


def within(mask, optional):
    """Yield every optional LEO-to-BS swap within a station."""
    yield from _swaps(mask, optional, same_station=True)


def cross(mask, optional):
    """Yield every optional LEO-to-BS swap across stations."""
    yield from _swaps(mask, optional, same_station=False)


def _station_options(mask, optional):
    for bits, eligible in zip(mask, optional, strict=True):
        yield np.flatnonzero(eligible), np.count_nonzero(eligible & (bits == 0))


def combinations_for(mask, optional):
    """Yield complete masks with the original optional LEO count at each station."""
    mask, optional = _mask_arrays(mask, optional)
    base = mask.copy()
    base[optional] = 1
    choices = (combinations(users, count) for users, count in _station_options(mask, optional))
    for selected in product(*choices):
        candidate = base.copy()
        for station, users in enumerate(selected):
            candidate[station, users] = 0
        yield candidate


def size(mask, optional):
    """Return the exact number of complete masks at the original station quotas."""
    mask, optional = _mask_arrays(mask, optional)
    return prod(comb(len(users), count) for users, count in _station_options(mask, optional))


def score(state, masks):
    """Score legal masks in input order on the prepared, uncommitted frame."""
    from analysis import v2_milestone3_policy as policy
    from analysis.scale_3x10_topk_decoder import TopKDecoder

    masks = [np.asarray(mask) for mask in masks]
    if not masks:
        return []

    env, work, rates = state['env'], state['work'], state['rates']
    local = state['action']['l']
    cfg, plan = env.cfg, env._sat_frame_plan
    where = ('Phase 3D ranking', state['frame'])
    policy._require(cfg.channel_backend == 'legacy' and cfg.upper_objective_mode == 'true_dpp'
                    and plan is not None and env.frame_count == state['frame'],
                    'expected a prepared legacy True DPP frame', where)
    bs_ok, sat_ok = policy._legacy_route_masks(env, work, rates)
    decoder = TopKDecoder(np.zeros_like(work), local, work, bs_ok=bs_ok, sat_ok=sat_ok)
    policy._require(np.array_equal(decoder.optional, state['optional'])
                    and all(decoder.is_legal(mask) for mask in masks),
                    'optional routes differ or a candidate mask is illegal', where)

    # This ledger belongs to the analysis batch and shares no search budget.
    agent = policy._ClimbAgent(cfg)
    keys = [agent._candidate_key(mask, local) for mask in masks]
    agent._begin_frame(len(set(keys)))
    cache = {}
    agent._evaluate_joint_candidates(env, work, *rates, local, masks,
                                     solution_cache=cache, phase='climb')

    scores = {}
    for key, action in cache.items():
        details = action['details']
        value = float(details['true_dpp'])
        policy._require(details['upper_objective_mode'] == 'true_dpp'
                        and isfinite(value) and action['G1'] == value,
                        'candidate score differs from finite active True DPP', where)
        policy._routes(env, work, rates, action, where)
        resource = policy.base.physical_metrics(cfg, action, plan, env.sat_ledger)
        policy._require(not any(resource['physical_violations'].values())
                        and not any(resource['physical_raw_excess'].values()),
                        'candidate exceeds a physical resource limit', where)
        scores[key] = value
    return [scores[key] for key in keys]


def equal_budget(within_gains, cross_gains, seed):
    """Compare best gains over 100 independent equal-size draws from both pools."""
    pools = tuple(np.asarray(gains, dtype=float) for gains in (within_gains, cross_gains))
    count = min(map(len, pools))
    if count == 0:
        return np.empty((0, 2))

    rng = np.random.default_rng(seed)
    best = np.empty((100, 2))
    for row in best:
        for column, gains in enumerate(pools):
            sample = rng.choice(gains, size=count, replace=False)
            row[column] = sample.max(initial=0.0)
    return best
