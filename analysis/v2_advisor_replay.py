"""Matched-state Path B counterfactuals using the archived production scorer."""
from copy import copy

import numpy as np

from analysis import scale_3x10_trajectory as trajectory
from analysis import v2_hybrid_search as hybrid
from analysis.run_search_ablation import make_env, state_summary
from analysis.scale_3x10_topk_decoder import TopKDecoder
from analysis.search_ablation import local_decisions
from analysis.v2_milestone3_policy import _legacy_route_masks, _routes, expected_leo_count
from core.agents.lda_agent import LDAAgent


ARMS = ('flip_only', 'swap_only', 'hybrid_flip_swap')
SCORE_TOL = 1e-12


def sampled_frames(frames, n=64):
    """Systematic zero-based sample, starting at frame zero."""
    if not 0 < n <= frames:
        raise ValueError('sample size must be between one and the horizon')
    return tuple(i * frames // n for i in range(n))


def historical_swap_win(row):
    return any(c['move'] == 'swap' and c['b'] == row['action']['b']
               for c in row['search_record']['candidate_path'])


def fixed_action(scorer, env, workload, rates, archived):
    """Score the archived frequencies without solving or changing any route."""
    if scorer.cfg is not env.cfg:
        raise ValueError('fixed scoring requires matching environment configuration')
    action = {k: np.asarray(archived[k]) for k in ('b', 'l', 'f_bs', 'f_sat')}
    ground, leo, bs_time, sat_available, _, _ = _routes(
        env, workload, rates, action, env.frame_count)
    env.prepare_frame()
    action['G1'], action['details'] = scorer.calculate_objective(
        env, workload, action['l'], ground, leo, action['f_bs'], action['f_sat'],
        np.full(workload.shape, env.cfg.f_max_UE), bs_time, sat_available,
        old_bs_plan=env.current_old_bs_plan)
    return action


def replay_states(case, rows):
    """Yield the actual pre-decision state and verify the full archived chain.

    Consume the iterator fully for verification, including frames not sampled.
    The yielded environment is read-only apart from ordinary prepare_frame
    memoization and advances when the iterator resumes.
    """
    if len(rows) != len(case.workloads) or len(rows) != len(case.hashes):
        raise ValueError('archive and frozen input lengths differ')
    cfg = copy(case.cfg)
    cfg.upper_objective_mode = 'true_dpp'
    setattr(cfg, trajectory.TRAJECTORY_AUDIT_FIELD, trajectory.TRAJECTORY_AUDIT_MIXED)
    env = make_env(cfg, case.seed)
    scorer = object.__new__(LDAAgent)
    scorer.cfg = cfg
    scorer._configure_paoi_ablation()
    for frame, (row, work, tape, expected) in enumerate(zip(
            rows, case.workloads, case.legacy_tape, case.hashes, strict=True)):
        where = case.seed, frame
        rates, inputs = trajectory.prepare_inputs(env, work, tape)
        before = tuple(x.copy() for x in (env.Q_bs, env.Q_sat, env.E_BS))
        if (row['frame'] != frame or row['seed'] != case.seed or env.frame_count != frame
                or row['upper_objective_mode'] != 'true_dpp'
                or inputs['exogenous_hash'] != expected or row['exogenous_hash'] != expected
                or state_summary(env)['hash'] != row['state_hash']):
            raise ValueError(f'archived pre-decision state or exogenous hash differs {where}')
        yield env, work, rates, row
        if state_summary(env)['hash'] != row['state_hash'] or env.frame_count != frame:
            raise RuntimeError(f'counterfactual changed committed state {where}')
        action = fixed_action(scorer, env, work, rates, row['action'])
        ledger = env.sat_ledger
        resource = trajectory.physical_metrics(cfg, action, env.prepare_frame(), ledger)
        if (any(resource['physical_raw_excess'].values()) or any(resource['physical_violations'].values())
                or abs(action['G1'] - row['active_score']) > SCORE_TOL):
            raise RuntimeError(f'archived action score or physical gate differs {where}')
        env.step(action, work)
        witness = trajectory.score_replay(env, before, action)
        if (not trajectory.score_replay_accepted(witness)
                or state_summary(env)['hash'] != row['after_state_hash']):
            raise RuntimeError(f'archived post-decision state or exact score differs {where}')


def _mask_key(mask):
    return np.asarray(mask, dtype=np.int8).tobytes()


def _batch(decoder, origin, priorities, seen, room, arm, swaps_first):
    """Order moves as production does and charge only newly scored unique masks."""
    limit = min(room, hybrid.NEIGHBOR_BATCH_SIZE)
    if limit <= 0:
        return []
    order, adds, drops = priorities
    seen = set(seen)
    batch = []
    for bits in hybrid._neighbor_moves(origin, order, adds, drops, swaps_first=swaps_first):
        kind = 'flip' if len(bits) == 1 else 'swap'
        if arm != 'hybrid_flip_swap' and arm != f'{kind}_only':
            continue
        mask = np.asarray(origin, dtype=np.int8).copy()
        mask.ravel()[list(bits)] ^= 1
        key = _mask_key(mask)
        if key in seen:
            continue
        if not decoder.is_legal(mask):
            raise RuntimeError('neighborhood included a forced-route or local task')
        seen.add(key)
        batch.append((mask, kind))
        if len(batch) == limit:
            break
    return batch


def _decoder(env, work, rates, logits):
    local = local_decisions(env.cfg, work)
    bs_ok, sat_ok = _legacy_route_masks(env, work, rates)
    if np.any((local == 0) & (work > 0) & ~(bs_ok & sat_ok)):
        raise RuntimeError('archive has a one-way route outside the legacy hybrid protocol')
    return local, TopKDecoder(logits, local, work, bs_ok=bs_ok, sat_ok=sat_ok)


def _search(env, work, rates, local, decoder, prefixes, priorities, arm):
    env.prepare_frame()
    agent = hybrid.Milestone2Agent(env.cfg, hybrid.HYBRID, None, None, None,
                                   profile=False, cache_enabled=True)
    agent._begin_frame(hybrid.BUDGET)
    agent.reserved, agent.search_limit = 0, hybrid.BUDGET
    agent.scored_candidates, agent.scoring_seconds = 0, 0.
    agent.path = []
    # The strict production wrappers reject raw BS/satellite infeasibility
    # on every solve. A single station cache is local to this frame and arm.
    cache = {}
    with hybrid._frame_station_cache(agent.bs_opt, True):
        agent._score_batch(env, work, rates, local, decoder, prefixes, cache, 'search')
        first = best = hybrid._best_candidate(cache)
        swaps_first = False
        while agent.used < hybrid.BUDGET:
            batch = _batch(decoder, best['b'], priorities, cache, hybrid.BUDGET - agent.used,
                           arm, swaps_first)
            if not batch:
                break
            masks, moves = zip(*batch, strict=True)
            best, last = agent._score_batch(
                env, work, rates, local, decoder, masks, cache, 'search', moves=moves, incumbent=best)
            if last is not None:
                swaps_first = last == 'flip'
    if (agent.used != len(cache) or agent.used != len(agent.path)
            or agent.scored_candidates != agent.used
            or any((agent.reserved, agent.cache_hits, agent.duplicate_inputs, agent.truncated))):
        raise RuntimeError('counterfactual budget or fallback ledger differs')

    optional = np.flatnonzero(decoder.optional.ravel())
    distances = np.asarray([
        np.count_nonzero(np.asarray(candidate['b']) != best['b']) for candidate in agent.path
    ])
    scores = [candidate['active_score'] for candidate in agent.path]
    tested_flips = int(np.count_nonzero(distances == 1))
    return dict(score=float(best['G1']), used=agent.used, scores=scores, first=float(first['G1']),
                first_b=first['b'].tolist(), best_b=best['b'].tolist(), path=agent.path,
                batch_ends=[event['used_after'] for event in agent.events],
                no_phase_b_improvement=float(first['G1']) - float(best['G1']) <= SCORE_TOL,
                all_local_flips_checked=tested_flips == len(optional),
                tested_final_flips=tested_flips, legal_final_flips=len(optional))


def _time_to_score(scores, batch_ends, target):
    # Production observes the whole solved batch at once. Charge the complete
    # batch containing the hit, including the Phase A batch when applicable.
    debut = next((i for i, value in enumerate(scores, 1) if value <= target + SCORE_TOL), None)
    return next(end for end in batch_ends if end >= debut) if debut is not None else None


def swap_attribution(env, workload, rates, row):
    """Change only the archived second-stage move generator at the fixed mother."""
    search = row['search_record']
    ranking = search['ranked_optional_flat_indices']
    logits = np.zeros(workload.shape)
    logits.ravel()[ranking] = -np.arange(len(ranking), dtype=float)
    local, decoder = _decoder(env, workload, rates, logits)
    if list(decoder.ranking) != ranking:
        raise RuntimeError('reconstructed optional ranking differs')
    forecast = search['forecast_total_leo']
    prefixes = hybrid.HybridSearchDecoder(decoder, forecast).first_batch()
    prior_prefixes = [c for c in search['candidate_path'] if c['move'] == 'prefix']
    if [b.tolist() for b in prefixes] != [c['b'] for c in prior_prefixes]:
        raise RuntimeError('reconstructed Phase A prefixes differ')
    priorities = (search['station_order'], search['priority_add_by_bs'], search['priority_drop_by_bs'])
    outcomes = {arm: _search(env, workload, rates, local, decoder, prefixes, priorities, arm)
                for arm in ARMS}
    replay = outcomes['hybrid_flip_swap']
    if (replay['path'] != search['candidate_path']
            or replay['first'] != search['initial_G1'] or replay['best_b'] != row['action']['b']):
        raise RuntimeError(f'historical Hybrid ledger did not reproduce at {row["seed"], row["frame"]}')
    common = max(item['score'] for item in outcomes.values())
    best = min(item['score'] for item in outcomes.values())
    result = dict(prefix_count=len(prefixes), prefix_score=replay['first'],
                  prefix_b=replay['first_b'], prefix_scores=replay['scores'][:len(prefixes)],
                  historical_swap_win=historical_swap_win(row), common_target=common, best_target=best,
                  common_budget_full=all(item['used'] == hybrid.BUDGET for item in outcomes.values()))
    for arm, item in outcomes.items():
        for key in ('score', 'used', 'scores', 'best_b', 'batch_ends',
                    'no_phase_b_improvement', 'all_local_flips_checked',
                    'tested_final_flips', 'legal_final_flips'):
            result[f'{arm}_{key}'] = item[key]
        result[f'{arm}_neighbor_exhausted'] = item['used'] < hybrid.BUDGET
        result[f'{arm}_actions_to_common_target'] = _time_to_score(
            item['scores'], item['batch_ends'], common)
        result[f'{arm}_actions_to_best_target'] = _time_to_score(
            item['scores'], item['batch_ends'], best)
    return result


def ranking_attribution(env, workload, rates, *, frame, logits, forecast, committed_by_bs):
    """Swap only the prefix ordering, at the same forecast and move priorities."""
    logits = np.asarray(logits)
    local, decoder = _decoder(env, workload, rates, logits)
    if forecast is None:
        forecast = expected_leo_count(logits, decoder)
    _, sat, prop = rates
    sat_delay = np.divide(workload, sat, out=np.full_like(workload, np.inf), where=sat > 0) + prop
    _, delay = _decoder(env, workload, rates, -sat_delay)
    anchor_a = hybrid.HybridSearchDecoder(decoder, forecast)
    anchor_b = hybrid.HybridSearchDecoder(delay, forecast)
    if (anchor_a.forecast_optional_k != anchor_b.forecast_optional_k
            or anchor_a.prefix_sizes != anchor_b.prefix_sizes):
        raise RuntimeError('the rank intervention changed the cardinality anchor')
    # Retain the original actor's uncertainty, pressure, and station visit order
    # in Phase B. Changing these alongside the prefix ordering is confounded.
    agent = hybrid.Milestone2Agent(env.cfg, hybrid.HYBRID, None, None, None,
                                   profile=False, cache_enabled=True)
    agent.leo_logits = logits
    agent.committed_leo_by_bs = np.asarray(committed_by_bs)
    order, adds, drops, _ = agent._priority(env, workload, rates, decoder, frame)
    out = dict(forecast=float(forecast), anchor_k=anchor_a.forecast_optional_k + anchor_a.mandatory,
               prefix_cardinalities=anchor_a.prefix_sizes)
    for name, d, anchor in (('neural', decoder, anchor_a), ('sat_delay', delay, anchor_b)):
        result = _search(env, workload, rates, local, d, anchor.first_batch(),
                         (order, adds, drops), 'hybrid_flip_swap')
        if result['used'] != hybrid.BUDGET:
            raise RuntimeError(f'fixed-k ranking comparison did not fill its b=16 budget ({name})')
        for key in ('score', 'used', 'first', 'scores', 'first_b', 'best_b'):
            out[f'{name}_{key}'] = result[key]
    return out
def solve_lower(env, workload, rates, archived_action):
    """Compare the archived production KKT allocation with three local exact solves."""
    from scipy.optimize import minimize

    from analysis.scale_3x10_trajectory import physical_metrics
    from analysis.v2_milestone3_policy import _routes
    from core.agents.lda_agent import LDAAgent
    from utils.lyapunov import lyapunov_drift_from_states
    from utils.objective import objective_coefficients

    cfg = env.cfg
    if cfg.old_bs_policy != 'legacy' or cfg.upper_objective_mode != 'true_dpp':
        raise ValueError('2A requires the legacy clearing plan and exact upper objective')
    action = {name: np.asarray(archived_action[name]) for name in ('b', 'l', 'f_bs', 'f_sat')}
    ground, leo, bs_time, sat_available, _, _ = _routes(env, workload, rates, action, '2A')
    plan = env.prepare_frame()
    scorer = object.__new__(LDAAgent)
    scorer.cfg = cfg
    scorer._configure_paoi_ablation()
    local_freq = np.full(workload.shape, cfg.f_max_UE)
    bs_time_available = np.maximum(0., cfg.tau - np.maximum(bs_time, env.T_BS_left_prev[:, None]))
    bs_mask = ground & (workload > 0) & (bs_time_available > 0)
    leo_mask = leo & (workload > 0) & (sat_available > 0)
    bs_count = int(bs_mask.sum())
    station = np.nonzero(bs_mask)[0]
    dim = bs_count + int(leo_mask.sum())
    if not dim:
        raise ValueError('2A expected at least one active continuous frequency')

    def unpack(x):
        fb, fs = np.zeros(workload.shape), np.zeros(workload.shape)
        fb[bs_mask], fs[leo_mask] = x[:bs_count] * cfg.f_max_BS, x[bs_count:] * cfg.f_max_Sat
        return fb, fs

    def score(fb, fs):
        return scorer.calculate_objective(
            env, workload, action['l'], ground, leo, fb, fs, local_freq,
            bs_time, sat_available, old_bs_plan=env.current_old_bs_plan)

    def sat_energy(frequencies):
        served = np.minimum(workload[leo_mask], frequencies * sat_available[leo_mask] / cfg.phi)
        return float(np.sum(cfg.kappa2 * cfg.phi * frequencies ** 2 * served))

    def residuals(x):
        fb, fs = unpack(x)
        return np.r_[1.0 - fb.sum(axis=1) / cfg.f_max_BS,
                     1.0 - fs.sum() / cfg.f_max_Sat,
                     1.0 - sat_energy(fs[leo_mask]) / cfg.E_max_Sat]

    def residual_jacobian(x):
        jac = np.zeros((cfg.I + 2, dim))
        jac[station, np.arange(bs_count)] = -1.
        jac[cfg.I, bs_count:] = -1.
        f = x[bs_count:] * cfg.f_max_Sat
        available_per_cycle = sat_available[leo_mask] / cfg.phi
        served = np.minimum(workload[leo_mask], f * available_per_cycle)
        derivative = 2. * f * served + np.where(
            f * available_per_cycle < workload[leo_mask], f ** 2 * available_per_cycle, 0.)
        jac[cfg.I + 1, bs_count:] = (
            -cfg.kappa2 * cfg.phi * cfg.f_max_Sat / cfg.E_max_Sat * derivative)
        return jac

    def dimensionless_violation(x):
        return max(0., float(-x.min()), float(x.max() - 1.), float(-residuals(x).min()))

    def move_to_feasible_side(x):
        """Use monotonic constraints to nudge near-feasible endpoints into the raw limits."""
        y = np.clip(x, 0., 1.)
        for i in range(cfg.I):
            indices = np.flatnonzero(station == i)
            load = float(y[indices].sum())
            if load > 1.:
                y[indices] *= np.nextafter(1. / load, 0.)
        sat = y[bs_count:]
        load = sat.sum()
        if load > 1.:
            sat *= np.nextafter(1. / load, 0.)
        if sat_energy(sat * cfg.f_max_Sat) > cfg.E_max_Sat:
            low, high = 0., 1.
            for _ in range(56):
                middle = (low + high) / 2.
                if sat_energy(sat * middle * cfg.f_max_Sat) > cfg.E_max_Sat:
                    high = middle
                else:
                    low = middle
            sat *= np.nextafter(low, 0.)
        # Check physical-unit additions as well, since reconstructing Hz can change the last bit.
        for _ in range(4):
            fb, fs = unpack(y)
            over = np.flatnonzero(fb.sum(axis=1) > cfg.f_max_BS)
            sat_over = fs.sum() > cfg.f_max_Sat or sat_energy(fs[leo_mask]) > cfg.E_max_Sat
            if not over.size and not sat_over:
                return y
            for i in over:
                indices = np.flatnonzero(station == i)
                y[indices] = np.nextafter(y[indices], 0.)
            if sat_over:
                sat[:] = np.nextafter(sat, 0.)
        raise RuntimeError('2A could not recover a physically feasible roundoff endpoint')

    def validate(fb, fs, details):
        metrics = physical_metrics(cfg, dict(f_bs=fb, f_sat=fs, details=details), plan, env.sat_ledger)
        return not any(metrics['physical_raw_excess'].values()) and not any(metrics['physical_violations'].values())

    initial_bs, initial_sat = action['f_bs'], action['f_sat']
    if np.any(initial_bs[~bs_mask]) or np.any(initial_sat[~leo_mask]):
        raise ValueError('archived KKT allocates frequency outside the active routes')
    warm = np.r_[initial_bs[bs_mask] / cfg.f_max_BS, initial_sat[leo_mask] / cfg.f_max_Sat]
    kkt_score, kkt_details = score(initial_bs, initial_sat)
    if not np.isfinite(kkt_score) or not validate(initial_bs, initial_sat, kkt_details):
        raise ValueError('archived KKT is not a finite, strictly feasible reference')

    # Relax shared capacity by giving each task an independent maximum frequency.
    # Drop new BS energy and bound each offload cost below by the faster of the
    # maximal-rate completion time and the minimum incomplete-task penalty.
    bs_residual = np.where(ground, np.maximum(0., workload - cfg.f_max_BS * bs_time_available / cfg.phi), 0.)
    sat_residual = np.where(leo, np.maximum(0., workload - cfg.f_max_Sat * sat_available / cfg.phi), 0.)
    queue_floor = (
        np.maximum(0., env.Q_bs + bs_residual - kkt_details['l_proc_old_bs']),
        np.maximum(0., env.Q_sat + sat_residual - env.current_q_sat_reduction_mat),
        np.maximum(0., env.E_BS + kkt_details['e_bs_old'] - cfg.E_max_BS))
    delay_floor = np.where(
        ground, np.minimum(cfg.tau, cfg.tau - bs_time_available + cfg.phi * workload / cfg.f_max_BS), 0.)
    delay_floor += np.where(
        leo, np.minimum(cfg.tau, cfg.tau - sat_available + cfg.phi * workload / cfg.f_max_Sat), 0.)
    delay_floor += np.where(action['l'] == 1, cfg.phi * workload / cfg.f_max_UE, 0.)
    weights = objective_coefficients(cfg)
    drift_floor = lyapunov_drift_from_states(
        env.Q_bs, env.Q_sat, env.E_BS, *queue_floor,
        queue_weight=weights['queue'], energy_weight=weights['energy'])
    penalty_floor = weights['paoi'] * delay_floor.sum()
    score_floor = float(drift_floor + penalty_floor
                        - 1e-12 * max(1., abs(drift_floor) + abs(penalty_floor)))

    # Keep all public frequencies fixed to their routes. The two deterministic perturbations
    # sample both reduced allocations and a reallocation towards completion boundaries.
    thresholds = np.r_[cfg.phi * workload[bs_mask] / bs_time_available[bs_mask] / cfg.f_max_BS,
                       cfg.phi * workload[leo_mask] / sat_available[leo_mask] / cfg.f_max_Sat]
    toward_completion = np.minimum(1., thresholds)
    redistribute = move_to_feasible_side(.64 * warm + .36 * toward_completion)
    reduced = .88 * warm
    if np.array_equal(redistribute, warm) or np.array_equal(redistribute, reduced):
        redistribute = move_to_feasible_side(.37 * warm + .12 * toward_completion)
    if np.array_equal(reduced, warm):
        reduced = move_to_feasible_side(.16 * toward_completion)
    if np.array_equal(redistribute, reduced) or np.array_equal(redistribute, warm):
        raise RuntimeError('2A perturbations must give three distinct starts')

    best_score, best_bs, best_sat, best_start = kkt_score, initial_bs, initial_sat, 'linear_kkt'
    raw_starts = []
    for label, initial in (('kkt', warm), ('reduced', reduced), ('completion', redistribute)):
        # Reuse authoritative production scoring, including the exact zero truncation and
        # completion discontinuity. Numerical starts and converged local optima are not certificates.
        result = minimize(lambda x: score(*unpack(x))[0], initial, method='SLSQP',
                          bounds=[(0., 1.)] * dim,
                          constraints={'type': 'ineq', 'fun': residuals, 'jac': residual_jacobian},
                          options={'ftol': 1e-10, 'maxiter': 90})
        finite = bool(np.all(np.isfinite(result.x)))
        residual = dimensionless_violation(result.x) if finite else None
        accepted = False
        projected = False
        endpoint = None
        if finite and residual <= 1e-9:
            x = move_to_feasible_side(result.x)
            projected = not np.array_equal(x, result.x)
            fb, fs = unpack(x)
            value, details = score(fb, fs)
            if np.isfinite(value) and validate(fb, fs, details):
                endpoint = float(value)
                accepted = True
                if value < best_score:
                    best_score, best_bs, best_sat, best_start = value, fb, fs, label
        raw_starts.append(dict(start=label, converged=bool(result.success), status=int(result.status),
                               iterations=int(result.nit), evaluations=int(result.nfev), endpoint_feasible=accepted,
                               raw_residual=residual, projected=projected, objective=endpoint))

    frequency_change = np.concatenate(((best_bs - initial_bs).ravel(), (best_sat - initial_sat).ravel()))
    norm = np.linalg.norm(np.r_[initial_bs.ravel(), initial_sat.ravel()])
    diff = float(best_score - kkt_score)
    if score_floor > best_score:
        raise RuntimeError('2A feasible score lies below its optimistic physical bound')
    return dict(linear_kkt_score=float(kkt_score), exact_quad_score=float(best_score),
                delta=diff, absolute_improvement=-diff,
                relaxed_score_floor=score_floor, kkt_gap_upper_bound=float(kkt_score - score_floor),
                relative_improvement=-diff / abs(kkt_score) if abs(kkt_score) > 1e-12 else None,
                frequency_relative_change=float(np.linalg.norm(frequency_change) / norm) if norm else None,
                max_frequency_change_hz=float(np.max(np.abs(frequency_change))),
                converged_starts=sum(row['converged'] for row in raw_starts),
                converged_feasible_starts=sum(row['converged'] and row['endpoint_feasible'] for row in raw_starts),
                feasible_starts=sum(row['endpoint_feasible'] for row in raw_starts),
                exact_bs_frequency_hz=best_bs.tolist(), exact_sat_frequency_hz=best_sat.tolist(),
                selected_start=best_start, starts=raw_starts)
