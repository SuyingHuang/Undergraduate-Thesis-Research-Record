"""Feasible primal recovery for the shared-residual PAoI objective.

For a fixed set of completed tasks the remaining optimization is convex.
Small nodes enumerate all sets; larger nodes use bounded, deterministic sets.
The latter is an approximation, not a claim of global optimality. Every result
is checked and compared using the same physical score as the agent.
"""
from itertools import product

import numpy as np
from scipy.optimize import minimize


def node_metrics(L, f, available, cfg, kappa, future_frequency, old_left=0.0):
    """Shared by primal optimization and the reported upper-level score."""
    L, f = np.asarray(L), np.asarray(f)
    available = np.maximum(0.0, available)
    processed = np.minimum(L, f * available / cfg.phi)
    leftover = np.maximum(0.0, L - processed)
    # Roundoff at a completion boundary (less than one millionth of a bit).
    leftover = np.where(leftover <= 1e-6, 0.0, leftover)
    processed = L - leftover
    complete_time = cfg.tau - available + np.divide(
        cfg.phi * processed, f, out=np.zeros_like(f), where=f > 0)
    future = cfg.tau + cfg.w * cfg.phi * (old_left + leftover.sum()) / future_frequency
    paoi = np.where(L > 0, np.where(leftover > 0, future, complete_time), 0.0)
    energy = kappa * cfg.phi * f ** 2 * processed
    return leftover, paoi, energy


def mandatory_partial_mask(L, available, cfg, *, capacity, kappa,
                           energy_limit=None):
    """Classifications that cannot complete under the physical hard limits.

    A nontrivial task with no processing time, or whose minimum completion
    frequency/energy exceeds a hard cap, must be B.  The minimum accounts for
    node_metrics' 1e-6-bit completion tolerance, so borderline tasks remain
    classifiable.  B still has an optimized frequency when time is available.
    """
    L = np.asarray(L, dtype=float)
    available = np.maximum(0.0, np.asarray(available, dtype=float))
    # node_metrics rounds residuals of at most 1e-6 bit to completion.
    active = L > 1e-6
    no_time = available <= 0
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        minimum_complete_frequency = np.divide(
            cfg.phi * np.maximum(0.0, L - 1e-6), available,
            out=np.full_like(L, np.inf), where=~no_time)
        too_large = minimum_complete_frequency > capacity * (1 + 1e-12)
        if energy_limit is None:
            too_costly = np.zeros_like(active)
        else:
            minimum_energy = (kappa * cfg.phi * L
                              * minimum_complete_frequency ** 2)
            too_costly = minimum_energy > energy_limit * (1 + 1e-10)
    return active & (no_time | too_large | too_costly)


def recover_primal(L, Q, available, seed, cfg, *, capacity, kappa,
                   queue_weight, paoi_weight, energy_weight=0.0,
                   energy_limit=None, future_frequency=None, old_left=0.0):
    """Return the best feasible incumbent, including the legacy allocation."""
    L, Q = np.asarray(L, float), np.asarray(Q, float)
    available = np.maximum(0.0, np.asarray(available, float))
    future_frequency = capacity if future_frequency is None else future_frequency
    active = np.flatnonzero((L > 1e-6) & (available > 0))
    if not len(active):
        return np.zeros_like(L)
    if energy_limit is not None:
        if energy_limit < 0:
            raise ValueError('energy_limit must be nonnegative')
        if energy_limit == 0:
            return np.zeros_like(L)

    def metrics(f):
        return node_metrics(L, f, available, cfg, kappa, future_frequency, old_left)

    def score(f):
        left, age, energy = metrics(f)
        return queue_weight * np.dot(Q, left) + paoi_weight * age.sum() + energy_weight * energy.sum()

    def feasible(f):
        return (np.isfinite(f).all() and np.min(f) >= 0 and
                f.sum() <= capacity * (1 + 1e-10) and
                (energy_limit is None or metrics(f)[2].sum() <= energy_limit * (1 + 1e-10)))

    best = np.zeros_like(L)
    seed = np.maximum(0, np.asarray(seed, float))
    seed = np.where((L > 1e-6) & (available > 0), seed, 0.0)
    if feasible(seed) and score(seed) < score(best):
        best = seed.copy()
    best_score = score(best)
    l, q, t = L[active], Q[active], available[active]
    threshold = cfg.phi * l / (capacity * t)
    minimum_complete_share = (np.maximum(0.0, l - 1e-6)
                              * cfg.phi / (capacity * t))
    completion_lower = (np.maximum(0.0, l - 1e-6 + 128 * np.spacing(l))
                        * cfg.phi / (capacity * t))
    n = len(active)
    mandatory_b = mandatory_partial_mask(
        l, t, cfg, capacity=capacity, kappa=kappa,
        energy_limit=energy_limit)
    classifiable = np.flatnonzero(~mandatory_b)
    masks = []
    seen = set()

    def add(mask):
        # Pruning A never removes a B frequency variable from optimization.
        key = tuple(bool(v) and not mandatory_b[i] for i, v in enumerate(mask))
        if key not in seen:
            seen.add(key)
            masks.append(np.array(key, dtype=bool))

    if paoi_weight == 0:
        # Without PAoI, completion does not change the objective's derivative
        # below threshold; frequencies above it can only waste energy.
        add(np.zeros(n, bool))
    elif len(classifiable) <= cfg.completion_enum_limit:
        for choices in product((False, True), repeat=len(classifiable)):
            mask = np.zeros(n, dtype=bool)
            mask[classifiable] = choices
            add(mask)
    else:
        # The corrected legacy optimizer compares valid piecewise Lagrangian
        # branches.  Its realized completion set is a proposal, not proof of
        # the best classification for the shared-residual primal objective.
        seed_complete = metrics(seed)[0][active] == 0
        add(seed[active] / capacity >= threshold * (1 - 1e-12))
        add(seed_complete)
        add(np.zeros(n, bool))
        add(~mandatory_b)
        for order in (np.argsort(threshold, kind='stable'),
                      np.argsort(-q * l, kind='stable')):
            mask = np.zeros(n, bool)
            for j in order:
                if mandatory_b[j]:
                    continue
                trial = mask.copy()
                trial[j] = True
                f_min = np.zeros_like(L)
                f_min[active] = np.where(trial, completion_lower * capacity, 0)
                if feasible(f_min):
                    mask = trial
            add(mask)
            # A second completion count helps when completing everyone
            # consumes too much of the resource needed by queued tasks.
            selected = [j for j in order if mask[j]]
            half = mask.copy()
            half[selected[len(selected)//2:]] = False
            add(half)
        # One-bit neighbors can repair a legacy A/B misclassification without
        # an exponential search.  The budget caps only these new proposals;
        # all existing deterministic proposals remain available.
        budget = max(0, int(getattr(cfg, 'completion_neighbor_budget', 1)))
        uncertainty = np.abs(seed[active] / capacity - threshold) / threshold
        # Completing a near-threshold B task is the first repair to examine.
        # Exact-threshold A tasks would otherwise consume the whole budget.
        ordered = sorted(classifiable, key=lambda index: (
            bool(seed_complete[index]), uncertainty[index], index))
        for j in ordered[:budget]:
            neighbor = seed_complete.copy()
            neighbor[j] = ~neighbor[j]
            add(neighbor)

    no_service = (L > 1e-6) & (available <= 0)
    fixed_left = L[no_service].sum() + old_left
    fixed_incomplete = int(np.count_nonzero(no_service))
    # Per-task lower bounds: even if all resources were given to one B task,
    # capacity and the satellite's total energy cap limit its service.
    largest_b_frequency = np.full(n, capacity)
    if energy_limit is not None:
        largest_b_frequency = np.minimum(
            largest_b_frequency,
            np.cbrt(energy_limit / (kappa * t)))
    fixed_queue_lower = np.dot(Q[no_service], L[no_service])
    for complete in masks:
        # At f_th a task is complete (A).  With a positive PAoI term, keep B
        # strictly below the node_metrics completion tolerance so its smooth
        # objective and gradient describe the same branch as final scoring.
        residual_margin = 1e-6 + 128 * np.spacing(l)
        partial_hi = np.maximum(0.0, l - residual_margin) * cfg.phi / (capacity * t)
        if paoi_weight == 0:
            # Queue + energy are continuous at f_th; a B boundary may be optimal.
            partial_hi = threshold
        lo = np.where(complete, completion_lower, 0.0)
        hi = np.where(complete, 1.0, np.minimum(partial_hi, 1.0))
        if np.any(lo > hi) or lo.sum() > 1 + 1e-12:
            continue
        m = fixed_incomplete + int(np.count_nonzero(~complete))
        # Safe lower bound for this completion set.  Give A tasks only their
        # minimum required frequency, then spend all remaining capacity on B
        # tasks in order of queue + future-age benefit per unit frequency.
        # This fractional-knapsack relaxation ignores shared energy usage;
        # each B task still cannot exceed its individual energy-cap bound.
        # The relaxation can only improve on a physically feasible solution.
        if (queue_weight >= 0 and paoi_weight >= 0 and energy_weight >= 0
                and fixed_left >= 0 and np.all(q >= 0)):
            completion_age_lb = np.sum(
                (cfg.tau - t)[complete]
                + cfg.phi * l[complete] / capacity)
            incomplete = ~complete
            future_age_lb = m * (
                cfg.tau
                + cfg.w * cfg.phi * (
                    fixed_left + l[incomplete].sum())
                / future_frequency)
            queue_lb = fixed_queue_lower + np.dot(
                q[incomplete], l[incomplete])
            energy_lb = kappa * cfg.phi * np.sum(
                l[complete] * (minimum_complete_share[complete] * capacity) ** 2)
            benefit = ((queue_weight * q[incomplete]
                        + paoi_weight * m * cfg.w * cfg.phi / future_frequency)
                       * capacity * t[incomplete] / cfg.phi)
            physical_b_upper = np.minimum(1.0, minimum_complete_share[incomplete])
            upper = np.minimum(
                physical_b_upper, largest_b_frequency[incomplete] / capacity)
            remaining = max(0.0, 1.0 - minimum_complete_share[complete].sum())
            max_benefit = 0.0
            for index in np.argsort(-benefit):
                amount = min(remaining, upper[index])
                max_benefit += benefit[index] * amount
                remaining -= amount
            objective_lb = (queue_weight * queue_lb
                            + paoi_weight * (completion_age_lb + future_age_lb)
                            + energy_weight * energy_lb - max_benefit)
            if objective_lb >= best_score:
                continue
        # Physical energy and its derivative in normalized frequency x=f/F.
        def energy(x):
            return kappa * np.where(complete, cfg.phi * l * capacity**2 * x**2,
                                    capacity**3 * t * x**3)

        def energy_grad(x):
            return kappa * np.where(complete, 2 * cfg.phi * l * capacity**2 * x,
                                    3 * capacity**3 * t * x**2)

        if energy_limit is not None and energy(lo).sum() > energy_limit * (1 + 1e-12):
            continue
        # Constants from old work and unserviceable tasks matter for comparing
        # completion sets; final comparisons below use the exact node score.
        def objective(x):
            left = np.where(complete, 0, l - capacity * t * x / cfg.phi)
            delay = np.divide(cfg.phi * l, capacity * x,
                              out=np.zeros(n), where=complete & (x > 0))
            value = (queue_weight * np.dot(q, left) + energy_weight * energy(x).sum()
                     + paoi_weight * (delay.sum() + np.sum((cfg.tau-t)[complete])
                       + m * (cfg.tau + cfg.w * cfg.phi * (fixed_left + left.sum()) / future_frequency)))
            gradient = np.where(complete,
                -paoi_weight * np.divide(cfg.phi*l, capacity*x*x,
                                         out=np.zeros(n), where=complete & (x > 0)),
                -(queue_weight*q/cfg.phi + paoi_weight*m*cfg.w/future_frequency)*capacity*t)
            gradient += energy_weight * energy_grad(x)
            return value, gradient

        constraints = [dict(type='ineq', fun=lambda x: 1-x.sum(),
                            jac=lambda x: -np.ones(n))]
        if energy_limit is not None:
            constraints.append(dict(type='ineq',
                fun=lambda x: 1-energy(x).sum()/energy_limit,
                jac=lambda x: -energy_grad(x)/energy_limit))
        x0 = np.maximum(lo, np.minimum(hi, seed[active]/capacity))
        # Interpolate towards a known feasible lower-bound point.
        for _ in range(50):
            if x0.sum() <= 1 and (energy_limit is None or energy(x0).sum() <= energy_limit):
                break
            x0 = (x0 + lo) / 2
        result = minimize(objective, x0, jac=True, bounds=list(zip(lo, hi)),
                          constraints=constraints, method='SLSQP',
                          options={'ftol': 1e-10, 'maxiter': 100})
        # SLSQP can stop just outside a hard constraint at the physical scale.
        # Project its candidate toward the feasible lower-bound point along a
        # convex segment, then still validate against the physical metrics.
        candidate = np.clip(result.x, lo, hi)
        trial = np.zeros_like(L)
        trial[active] = candidate * capacity
        if np.isfinite(candidate).all() and not feasible(trial):
            low, high = 0.0, 1.0
            for _ in range(30):
                mid = (low + high) / 2
                probe = lo + mid * (candidate - lo)
                if (probe.sum() <= 1 + 1e-10 and
                        (energy_limit is None or
                         energy(probe).sum() <= energy_limit * (1 + 1e-10))):
                    low = mid
                else:
                    high = mid
            candidate = lo + low * (candidate - lo)
        # Never trust solver status alone: keep feasible improvements only.
        for x in (lo, candidate):
            f = np.zeros_like(L)
            f[active] = np.maximum(0, x) * capacity
            if feasible(f):
                value = score(f)
                if value < best_score:
                    best, best_score = f, value
                # A B-branch optimum can sit infinitesimally below f_th.  Its
                # physical completion has a discontinuous PAoI benefit, so
                # evaluate the adjacent A boundary with node_metrics as well.
                # This retains feasible boundary incumbents found by the old
                # closed B relaxation while B's smooth formula stays strictly
                # on its own side of the threshold.
                touching = (~complete) & (x >= hi - 1e-10) & (completion_lower <= 1)
                if np.any(touching):
                    boundary = f.copy()
                    boundary[active[touching]] = completion_lower[touching] * capacity
                    if feasible(boundary):
                        boundary_value = score(boundary)
                        if boundary_value < best_score:
                            best, best_score = boundary, boundary_value
    return best
