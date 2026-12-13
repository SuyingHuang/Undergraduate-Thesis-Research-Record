"""Feasible primal recovery for the shared-residual PAoI objective.

For a fixed set of completed tasks the remaining optimization is convex.
Small nodes enumerate all sets; larger nodes use bounded, deterministic sets.
The latter is an approximation, not a claim of global optimality. Every result
is checked and compared using the same physical score as the agent.
"""
from itertools import product

import numpy as np
from scipy.optimize import brentq, minimize


def _trim_capacity(x, lo):
    """Remove a floating-point capacity residual while respecting the box."""
    used = x.sum()
    if used > 1.0:
        index = np.argmax(x - lo)
        x[index] = max(lo[index], np.nextafter(x[index] - (used - 1.0), lo[index]))
        if x.sum() > 1.0:
            for index in np.argsort(-(x - lo), kind='stable'):
                used = x.sum()
                if used <= 1.0:
                    break
                x[index] = max(lo[index], np.nextafter(x[index] - (used - 1.0), lo[index]))
    return x


def _fill_linear_ties(x, lo, hi, ties):
    """Fill equal-slope variables in their stable input order."""
    left = 1.0 - x.sum()
    for index in np.flatnonzero(ties):
        add = min(max(left, 0.0), hi[index] - x[index])
        x[index] += add
        left -= add
    return _trim_capacity(x, lo)


def _capacity_without_energy_penalty(lo, hi, complete, delay, benefit):
    """Sweep dual breakpoints analytically for reciprocal and linear costs."""
    reciprocal = complete & (delay > 0)
    linear = ~complete & (benefit > 0)
    preferred = np.where(reciprocal | linear, hi, lo)
    if preferred.sum() <= 1.0:
        return preferred

    reciprocal &= hi > lo
    linear &= hi > lo
    rest = ~(reciprocal | linear)
    low, high = lo[reciprocal], hi[reciprocal]
    roots = np.sqrt(delay[reciprocal])
    slopes = benefit[linear]
    with np.errstate(divide='ignore', over='ignore', under='ignore'):
        leaves_lo = (roots / low) ** 2
        reaches_hi = (roots / high) ** 2
    edges = np.unique(np.concatenate((leaves_lo, reaches_hi, slopes)))
    edges = edges[np.isfinite(edges) & (edges > 0)]
    if len(edges):
        curved_at_edges = np.clip(roots / np.sqrt(edges[:, None]), low, high)
        steps_at_edges = np.where(slopes > edges[:, None], hi[linear], lo[linear])
        demand = lo[rest].sum() + curved_at_edges.sum(axis=1) + steps_at_edges.sum(axis=1)
        index = np.flatnonzero(demand <= 1.0)
        if index.size:
            index = index[0]
            edge = edges[index]
            x = lo.copy()
            x[reciprocal], x[linear] = curved_at_edges[index], steps_at_edges[index]
            ties = linear & (benefit == edge)
            if x.sum() + (hi[ties] - lo[ties]).sum() >= 1.0:
                return _fill_linear_ties(x, lo, hi, ties)
        else:
            edge = np.inf
    else:
        edge = np.inf

    # Between jumps the active reciprocal demand has the form a/sqrt(lambda).
    # Use the active set immediately below the high endpoint of that interval.
    free = (edge <= leaves_lo) & (edge > reaches_hi)
    x = np.where(linear & (benefit >= edge), hi, lo)
    curved = np.where(edge <= reaches_hi, high, low)
    curved[free] = 0.0
    x[reciprocal] = curved
    if np.any(free):
        curved[free] = np.clip(roots[free] * ((1.0 - x.sum()) / roots[free].sum()), low[free], high[free])
        x[reciprocal] = curved
    return _trim_capacity(x, lo)


def _solve_capacity_kkt(lo, hi, complete, a_delay, b_benefit, a_quad, b_cubic):
    """Minimize separable A/B objectives under a box and unit capacity.

    Complete tasks cost ``a_delay/x + a_quad*x**2``. Partial tasks cost
    ``-b_benefit*x + b_cubic*x**3``. Costs are convex for the physical
    nonnegative coefficients used by primal recovery.
    """
    lower_sum = lo.sum()
    if lower_sum > 1.0 or np.any(lo > hi):
        return None
    if lower_sum == 1.0:
        return lo.copy()
    if not (np.any(a_quad[complete]) or np.any(b_cubic[~complete])):
        return _capacity_without_energy_penalty(lo, hi, complete, a_delay, b_benefit)

    a = complete & (a_delay > 0) & (hi > lo)
    a_smooth = a & (a_quad > 0)
    a_closed = a & ~a_smooth
    b_smooth = ~complete & (b_cubic > 0) & (hi > lo)
    linear = ~complete & (b_cubic == 0) & (b_benefit > 0) & (hi > lo)
    smooth_delay = a_delay[a_smooth]
    smooth_quad = 2.0 * a_quad[a_smooth]
    smooth_a_min, smooth_a_max = lo[a_smooth], hi[a_smooth]
    zero_dual = np.cbrt(smooth_delay) / np.cbrt(smooth_quad)
    root_smooth = np.sqrt(smooth_delay)
    root_closed = np.sqrt(a_delay[a_closed])
    b_slope = b_benefit[b_smooth]
    root_three_cubic = np.sqrt(3.0) * np.sqrt(b_cubic[b_smooth])
    b_min, b_max = lo[b_smooth], hi[b_smooth]
    closed_min, closed_max = lo[a_closed], hi[a_closed]

    def allocation(dual):
        x = np.where(linear & (b_benefit > dual), hi, lo)
        root_dual = np.sqrt(dual)
        x[a_closed] = (closed_max if dual == 0 else
                       np.clip(root_closed / root_dual, closed_min, closed_max))
        x[b_smooth] = np.clip(np.sqrt(np.maximum(0, b_slope - dual)) / root_three_cubic, b_min, b_max)
        if dual == 0:
            x[a_smooth] = np.clip(zero_dual, smooth_a_min, smooth_a_max)
        elif smooth_delay.size:
            square_root = root_smooth / root_dual
            upper = np.minimum(zero_dual, square_root)
            # At least one of these dimensionless coefficients is one and
            # both are at most one. Hence the root in y=x/upper is in [.75, 1].
            cubic = (upper / zero_dual) ** 3
            squared = (upper / square_root) ** 2
            y = np.ones_like(upper)
            for _ in range(5):
                y -= ((cubic * y + squared) * y * y - 1) / ((3 * cubic * y + 2 * squared) * y)
            x[a_smooth] = np.clip(upper * y, smooth_a_min, smooth_a_max)
        return x

    x = allocation(0.0)
    if x.sum() <= 1.0:
        return x
    # Locate the interval between linear jumps separately so Brent's method
    # sees a continuous demand function, or fill the exact jump on a tie.
    low = 0.0
    high = None
    low_demand = x.sum() - 1.0
    high_demand = None
    for edge in np.unique(b_benefit[linear]):
        x = allocation(edge)
        demand = x.sum() - 1.0
        if demand <= 0:
            ties = linear & (b_benefit == edge)
            if demand + (hi[ties] - lo[ties]).sum() >= 0:
                return _fill_linear_ties(x, lo, hi, ties)
            high, high_demand = edge, demand
            break
        low, low_demand = edge, demand
    if high is None:
        with np.errstate(divide='ignore', over='ignore'):
            a_bound = a_delay[a] / lo[a] / lo[a] - 2.0 * a_quad[a] * lo[a]
        hi_dual = max(low, b_benefit[~complete].max(initial=0), a_bound[np.isfinite(a_bound)].max(initial=0))
        high = max(2 * hi_dual, a_delay[a].max(initial=0), np.finfo(float).tiny)
        x = allocation(high)
        high_demand = x.sum() - 1.0
        while high_demand > 0:
            high *= 2.0
            x = allocation(high)
            high_demand = x.sum() - 1.0
    if high_demand == 0.0:
        return x

    def residual(dual):
        if dual == low:
            return low_demand
        return allocation(dual).sum() - 1.0

    dual = brentq(residual, low, high, xtol=np.finfo(float).tiny, rtol=4 * np.finfo(float).eps)
    return _trim_capacity(allocation(dual), lo)


def node_metrics(L, f, available, cfg, kappa, future_frequency, old_left=0.0):
    """Shared by primal optimization and the reported upper-level score."""
    tol = float(getattr(cfg, 'completion_tolerance_bits', 1e-6))
    L, f = np.asarray(L), np.asarray(f)
    available = np.maximum(0.0, available)
    processed = np.minimum(L, f * available / cfg.phi)
    leftover = np.maximum(0.0, L - processed)
    # Roundoff at a completion boundary (default: 1e-6 bit).
    leftover = np.where(leftover <= tol, 0.0, leftover)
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
    node_metrics' completion tolerance, so borderline tasks remain
    classifiable.  B still has an optimized frequency when time is available.
    """
    tol = float(getattr(cfg, 'completion_tolerance_bits', 1e-6))
    L = np.asarray(L, dtype=float)
    available = np.maximum(0.0, np.asarray(available, dtype=float))
    # node_metrics rounds residuals of at most tol bits to completion.
    active = L > tol
    no_time = available <= 0
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        minimum_complete_frequency = np.divide(
            cfg.phi * np.maximum(0.0, L - tol), available,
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

    def evaluate(f):
        """Validate and, if needed, remove the old solver's roundoff slack."""
        total = f.sum()
        if not np.isfinite(total) or np.min(f) < 0 or total > capacity * (1 + 1e-10):
            return None
        left, age, energy = metrics(f)
        used_energy = energy.sum() if energy_limit is not None else 0.0
        if energy_limit is not None and used_energy > energy_limit * (1 + 1e-10):
            return None
        if total > capacity or (energy_limit is not None and used_energy > energy_limit):
            # Prefer a correction that preserves the completion set, because
            # the shared-residual objective jumps at that boundary.
            floor = np.where((left == 0) & (L > 1e-6), minimum_frequency, 0.0)
            floor = np.minimum(f, floor)
            floor_total = floor.sum()
            floor_energy = metrics(floor)[2].sum() if energy_limit is not None else 0.0
            if floor_total > capacity or (energy_limit is not None and floor_energy > energy_limit):
                floor = np.zeros_like(f)
                floor_total = floor_energy = 0.0
            if total > capacity:
                index = np.argmax(f - floor)
                excess = total - capacity
                if f[index] - floor[index] >= excess + np.spacing(capacity):
                    f = f.copy()
                    f[index] = max(floor[index], np.nextafter(f[index] - excess, floor[index]))
                    total = f.sum()
                    left, age, energy = metrics(f)
                    used_energy = energy.sum() if energy_limit is not None else 0.0
            if total > capacity or (energy_limit is not None and used_energy > energy_limit):
                high = min(1.0, (capacity - floor_total) / (total - floor_total)) if total > capacity else 1.0
                if energy_limit is not None and used_energy > energy_limit:
                    if floor_total == 0:
                        # Reducing all frequencies cannot increase service.
                        high = min(high, np.sqrt(energy_limit / used_energy))
                    else:
                        # Energy is convex on this segment with fixed completion,
                        # so its secant is a conservative feasible step.
                        high = min(high, (energy_limit - floor_energy) / (used_energy - floor_energy))
                direction = f - floor
                trial = floor + np.nextafter(high, 0.0) * direction
                left, age, energy = metrics(trial)
                if trial.sum() > capacity or (energy_limit is not None and energy.sum() > energy_limit):
                    low = 0.0
                    for _ in range(52):
                        mid = (low + high) / 2
                        probe = floor + mid * direction
                        if (probe.sum() <= capacity and
                                (energy_limit is None or metrics(probe)[2].sum() <= energy_limit)):
                            low = mid
                        else:
                            high = mid
                    trial = floor + low * direction
                    left, age, energy = metrics(trial)
                f = trial
        return f, (queue_weight * np.dot(Q, left) + paoi_weight * age.sum()
                   + energy_weight * energy.sum())

    best = np.zeros_like(L)
    seed = np.maximum(0, np.asarray(seed, float))
    seed = np.where((L > 1e-6) & (available > 0), seed, 0.0)
    l, q, t = L[active], Q[active], available[active]
    threshold = cfg.phi * l / (capacity * t)
    minimum_complete_share = (np.maximum(0.0, l - 1e-6)
                              * cfg.phi / (capacity * t))
    completion_lower = (np.maximum(0.0, l - 1e-6 + 128 * np.spacing(l))
                        * cfg.phi / (capacity * t))
    minimum_frequency = np.zeros_like(L)
    minimum_frequency[active] = completion_lower * capacity
    best_score = score(best)
    initial = evaluate(seed)
    if initial is not None and initial[1] < best_score:
        best, best_score = initial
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
    residual_margin = 1e-6 + 128 * np.spacing(l)
    partial_hi = np.maximum(0.0, l - residual_margin) * cfg.phi / (capacity * t)
    if paoi_weight == 0:
        # Queue + energy are continuous at f_th; a B boundary may be optimal.
        partial_hi = threshold
    a_delay = paoi_weight * cfg.phi * l / capacity
    a_quad = energy_weight * kappa * cfg.phi * l * capacity ** 2
    b_cubic = energy_weight * kappa * capacity ** 3 * t

    # Reuse the original SLSQP objective only on genuinely binding energy
    # branches. Its closures share the current mask and its incomplete count.
    def energy(x):
        return kappa * np.where(complete, cfg.phi * l * capacity**2 * x**2,
                                capacity**3 * t * x**3)

    def energy_grad(x):
        return kappa * np.where(complete, 2 * cfg.phi * l * capacity**2 * x,
                                3 * capacity**3 * t * x**2)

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

    if energy_limit is not None:
        constraints = [dict(type='ineq', fun=lambda x: 1-x.sum(), jac=lambda x: -np.ones(n)),
                       dict(type='ineq', fun=lambda x: 1-energy(x).sum()/energy_limit,
                            jac=lambda x: -energy_grad(x)/energy_limit)]

    original_mask_count = len(masks)
    for mask_index, complete in enumerate(masks):
        # At f_th a task is complete (A).  With a positive PAoI term, keep B
        # strictly below the node_metrics completion tolerance so its smooth
        # objective and gradient describe the same branch as final scoring.
        lo = np.where(complete, completion_lower, 0.0)
        hi = np.where(complete, 1.0, np.minimum(partial_hi, 1.0))
        if np.any(lo > hi) or lo.sum() > 1.0:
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
        if energy_limit is not None and energy(lo).sum() > energy_limit * (1 + 1e-12):
            continue
        benefit = (queue_weight*q/cfg.phi + paoi_weight*m*cfg.w/future_frequency)*capacity*t
        candidate = _solve_capacity_kkt(lo, hi, complete, a_delay, benefit, a_quad, b_cubic)
        if energy_limit is not None and energy(candidate).sum() > energy_limit:
            x0 = np.maximum(lo, np.minimum(hi, seed[active]/capacity))
            # Interpolate towards a known feasible lower-bound point.
            for _ in range(50):
                if x0.sum() <= 1 and energy(x0).sum() <= energy_limit:
                    break
                x0 = (x0 + lo) / 2
            result = minimize(objective, x0, jac=True, bounds=list(zip(lo, hi)),
                              constraints=constraints, method='SLSQP',
                              options={'ftol': 1e-10, 'maxiter': 100})
            # Retain the original feasible-side projection for the constrained
            # SLSQP branch. Exact physical limits are enforced when scoring.
            candidate = np.clip(result.x, lo, hi)
            trial = np.zeros_like(L)
            trial[active] = candidate * capacity
            if np.isfinite(candidate).all() and not feasible(trial):
                low, high = 0.0, 1.0
                for _ in range(30):
                    mid = (low + high) / 2
                    probe = lo + mid * (candidate - lo)
                    if probe.sum() <= 1 + 1e-10 and energy(probe).sum() <= energy_limit * (1 + 1e-10):
                        low = mid
                    else:
                        high = mid
                candidate = lo + low * (candidate - lo)
        # Never trust solver status alone: keep feasible improvements only.
        for x in (lo, candidate):
            f = np.zeros_like(L)
            f[active] = np.maximum(0, x) * capacity
            scored = evaluate(f)
            if scored is not None:
                if scored[1] < best_score:
                    best, best_score = scored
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
                    scored_boundary = evaluate(boundary)
                    if scored_boundary is not None and scored_boundary[1] < best_score:
                        best, best_score = scored_boundary
                    if mask_index < original_mask_count and scored_boundary is not None:
                        # The existing adjacent-boundary comparison promotes
                        # these B tasks, changing the PAoI coefficient of every
                        # remaining B task. Polish that same physical branch
                        # rather than retaining the previous mask's frequencies.
                        add(complete | touching)
    return best
