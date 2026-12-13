"""Phase 3D scan orders for the budgeted P0 true-DPP teacher."""
from contextlib import contextmanager
from itertools import zip_longest
from operator import index
from time import perf_counter
from unittest.mock import patch

import numpy as np

from analysis import phase3a_policy, v2_milestone3_policy as policy
from analysis.scale_3x10_topk_decoder import TopKDecoder
from analysis.search_ablation import EvaluationBudgetExceeded, TOL, local_decisions


C = (
    'C_trueDPP_b16', 'C_BlockRotate_b16', 'C_Interleave_b16',
    'C_InterleaveRotate_b16', 'C_InterleaveUserRotate_b16',
)


def order(method, t, valid, permutation=None):
    """Return physical station order, per-station left shifts, and one pass of flips."""
    mode = C.index(method)
    t = index(t)
    stations = [0, 1, 2]
    if permutation is None:
        start = t % 3 if mode in (1, 3, 4) else 0
        stations = stations[start:] + stations[:start]
    else:
        stations = [index(i) for i in permutation]
        if sorted(stations) != [0, 1, 2]:
            raise ValueError('permutation must contain stations 0, 1 and 2 once each')

    offsets = [(t // 3) % len(users) if mode == 4 and users else 0 for users in valid]
    rotated = [users[shift:] + users[:shift] for users, shift in zip(valid, offsets)]
    if mode < 2:
        plan = [(i, j) for i in stations for j in rotated[i]]
    else:
        plan = [(i, users[i]) for users in zip_longest(*rotated)
                for i in stations if users[i] is not None]
    return stations, offsets, plan


class TeacherAgent(phase3a_policy._ClimbWithLedger):
    """Scan one feasible bit at a time with the inherited M3 scorer and ledger."""

    def __init__(self, cfg, method, permutation=None):
        super().__init__(cfg)
        self.method = method
        self.permutation = None if permutation is None else tuple(permutation)
        self.order_ms = 0.0

    def select_action(self, env, L_t, R_bs, R_sat, T_prop, t=0):
        self._begin_frame(policy.BUDGET)
        started = perf_counter()
        self._decision_started = started
        env.prepare_frame()
        L_t = np.asarray(L_t, dtype=float)
        local = local_decisions(self.cfg, L_t)
        after_state = perf_counter()

        rates = (R_bs, R_sat, T_prop)
        bs_ok, sat_ok = policy._legacy_route_masks(env, L_t, rates)
        decoder = TopKDecoder(np.zeros_like(L_t), local, L_t, bs_ok=bs_ok, sat_ok=sat_ok)
        b = decoder.prefix(0)
        valid = [np.flatnonzero(row).tolist() for row in decoder.optional]
        order_start = perf_counter()
        stations, offsets, plan = order(self.method, t, valid, self.permutation)
        self.order_ms = (perf_counter() - order_start) * 1000.0

        cache, moves, attempts = {}, [], []
        accepted, passes = 0, 0
        incumbent = self._evaluate_joint_candidates(
            env, L_t, *rates, local, [b], solution_cache=cache, phase='climb')
        stop = 'max_passes'
        try:
            for _ in range(int(getattr(self.cfg, 'climb_max_passes', 8))):
                passes += 1
                improved = False
                for i, j in plan:
                    candidate = incumbent['b'].copy()
                    candidate[i, j] = 1 - candidate[i, j]
                    used = self.used
                    attempt = dict(i=i, j=j, before=incumbent['b'].tolist(),
                                   b=candidate.tolist(), incumbent_score=float(incumbent['G1']),
                                   score=None, accepted=False, scored=False,
                                   cache_hit=self._candidate_key(candidate, local) in cache,
                                   remaining=self._remaining('climb'))
                    # The budget exception leaves this attempt unscored and uncharged.
                    attempts.append(attempt)
                    trial = self._evaluate_joint_candidates(
                        env, L_t, *rates, local, [candidate], solution_cache=cache, phase='climb')
                    strict = bool(trial['G1'] < incumbent['G1'] - TOL)
                    attempt.update(score=float(trial['G1']), accepted=strict,
                                   scored=self.used > used, remaining=self._remaining('climb'))
                    moves.append(dict(b=attempt['b'], incumbent_b=attempt['before'],
                                      G1=attempt['score'], incumbent_G1=attempt['incumbent_score'],
                                      accepted=strict))
                    if strict:
                        incumbent, improved, accepted = trial, True, accepted + 1
                if not improved:
                    stop = 'local_optimum'
                    break
        except EvaluationBudgetExceeded:
            stop = 'budget'

        after_scoring = perf_counter()
        timing = dict(state=after_state - started, network=0.0, candidates=0.0,
                      scoring=after_scoring - after_state, total=after_scoring - started)
        extra = dict(candidate_counts=[len(attempts) + 1],
                     candidate_caps=[1 + int(np.sum(local == 0))],
                     initial_b=b.tolist(), moves=moves, passes=passes,
                     accepted_single_bit_moves=accepted, stop_reason=stop,
                     initial_G1=float(cache[self._candidate_key(b, local)]['G1']),
                     fallback=None, teacher=dict(station_order=stations, valid=valid,
                                                 offsets=offsets, plan=plan, attempts=attempts))
        action = self._finish_action(incumbent, L_t, np.asarray(incumbent['b']), timing, extra, cache)
        action['candidate_audit'] = action['search_record']['fallback'] = policy._no_fallback(action)
        return action


@contextmanager
def treatment(method, permutation=None):
    """Install the teacher for a 3C control trajectory and yield its frame clocks."""
    order_ms = []

    class TrajectoryTeacher(TeacherAgent):
        def __init__(self, cfg):
            super().__init__(cfg, method, permutation)

        def select_action(self, *args, **kwargs):
            action = super().select_action(*args, **kwargs)
            order_ms.append(self.order_ms)
            return action

    with patch.object(phase3a_policy, '_ClimbWithLedger', TrajectoryTeacher):
        yield order_ms
