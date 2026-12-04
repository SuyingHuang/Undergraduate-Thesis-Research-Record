"""Primitives for the static solver/search diagnostic.

The module owns the real, budgeted search instruments used by the CLI.  All
complete-action scores still come from the production
``LDAAgent._evaluate_joint_candidates`` path.  The offline oracle table uses a
separate evaluator and cache, and is never consulted by an online decision.
"""
from __future__ import annotations

import copy
import itertools
import math
import time

import numpy as np
import torch

from analysis.search_ablation import (
    AAgent, BAgent, CAgent, EvaluationBudgetExceeded, SearchBudgetMixin,
    canonical_b, enumerate_valid_actions,
)
from core.agents.baselines import HeuristicAgent

# Cross-device numerical differences are allowed, while hashes remain exact.
RTOL = 1e-6
ATOL = 1e-8
# Strict-improvement threshold used by the production search/fallback path.
STRICT_TOL = 1e-12
# Tie-aware hit threshold: a score is optimal if it is within this band.
HIT_TOL = 1e-9


def mask_key(b, local):
    return tuple(canonical_b(b, local).ravel().tolist())


def mask_bytes(mask):
    return np.asarray(mask, dtype=np.int8).tobytes()


def mask_from_bytes(key):
    return tuple(int(value) for value in np.frombuffer(key, dtype=np.int8))


def _unique_ordered(values):
    seen, result = set(), []
    for value in values:
        if value not in seen:
            seen.add(value)
            result.append(value)
    return result


def cartesian_pool(candidates, local):
    """Return every canonical complete action from the station candidate lists."""
    return {mask_key(np.asarray([entry[1] for entry in entries]), local)
            for entries in itertools.product(*candidates)}


def exhaustive_scores(cfg, env, workload, r_bs, r_sat, propagation, local,
                      max_bits=12):
    """Score all valid masks through the production evaluator in a fresh cache."""
    actions = enumerate_valid_actions(local, max_bits=max_bits)
    cache = {}
    evaluator = HeuristicAgent(copy.deepcopy(cfg))
    evaluator._evaluate_joint_candidates(
        copy.deepcopy(env), workload, r_bs, r_sat, propagation, local, actions,
        solution_cache=cache)
    result = {mask_key(solution['b'], local): solution for solution in cache.values()}
    if len(result) != len(actions):
        raise RuntimeError('production evaluator did not return every legal action')
    return result


def compare_value(actual, expected, path=''):
    """Compare archived values with exact hashes and tolerant floating point."""
    mismatches = []
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return [{'field': path, 'actual': actual, 'archived': expected}]
        for key, value in expected.items():
            if key in ('seconds', 'timeline_seconds', 'decision_seconds',
                       'oracle_seconds', 'timing'):
                continue
            child = f'{path}.{key}' if path else key
            if key not in actual:
                mismatches.append({'field': child, 'actual': None,
                                   'archived': value})
            else:
                mismatches.extend(compare_value(actual[key], value, child))
        return mismatches
    if isinstance(expected, list):
        if not isinstance(actual, (list, tuple)) or len(actual) != len(expected):
            return [{'field': path, 'actual': actual, 'archived': expected}]
        for index, (left, right) in enumerate(zip(actual, expected)):
            mismatches.extend(compare_value(
                left, right, f'{path}[{index}]'))
        return mismatches
    if isinstance(expected, bool):
        if bool(actual) != expected:
            mismatches.append({'field': path, 'actual': actual,
                               'archived': expected})
        return mismatches
    if isinstance(expected, (int, np.integer)):
        if actual is None or int(actual) != int(expected):
            mismatches.append({'field': path, 'actual': actual,
                               'archived': expected})
        return mismatches
    if isinstance(expected, (float, np.floating)):
        try:
            equal = math.isclose(float(actual), float(expected), rel_tol=RTOL,
                                 abs_tol=ATOL)
        except (TypeError, ValueError):
            equal = False
        if not equal:
            mismatches.append({'field': path, 'actual': actual,
                               'archived': expected})
        return mismatches
    if actual != expected:
        mismatches.append({'field': path, 'actual': actual,
                           'archived': expected})
    return mismatches


ARCHIVE_REQUIRED = (
    'state_hash', 'exogenous_hash', 'workload_hash', 'channel_hash', 'used',
    'oracle_actions', 'final_G1', 'oracle_G1',
)


def compare_archive(actual, archived):
    """Return precise mismatch records; absence is never treated as agreement."""
    mismatches = []
    for field in ARCHIVE_REQUIRED:
        if field not in archived:
            mismatches.append({'field': field, 'actual': actual.get(field),
                               'archived': None})
        elif field not in actual:
            mismatches.append({'field': field, 'actual': None,
                               'archived': archived[field]})
    mismatches.extend(compare_value(actual, archived))
    return mismatches


def frame_metrics(table, pool_keys=None, search_visited=None, final_key=None,
                  fallback_selected=False):
    """Compute the per-frame pool/search/final decomposition.

    ``pool_keys`` is the full Cartesian product of the two station candidate
    lists, including masks the budget never visited.  ``search_visited`` is the
    set of masks that actually received a new production evaluation during the
    search phase; truncated requests must never be passed here.
    """
    if final_key not in table:
        raise ValueError('final action is absent from the offline oracle table')
    if search_visited is None:
        search_visited = set()
    if not table:
        raise ValueError('offline oracle table is empty')
    oracle_key = min(sorted(table), key=lambda key: float(table[key]['G1']))
    oracle = float(table[oracle_key]['G1'])
    final = float(table[final_key]['G1'])
    result = {
        'table_size': len(table), 'oracle_G1': oracle,
        'oracle_mask': list(oracle_key), 'final_G1': final,
        'final_mask': list(final_key),
        'oracle_hit': final <= oracle + HIT_TOL,
        'oracle_gap': final - oracle,
    }
    if pool_keys is None:
        # C has no fixed pool and no fallback.  Its climb trace is still a
        # genuine visited set, so report the search term but leave pool and
        # fallback fields explicitly null.
        search_key = (min(sorted(search_visited),
                          key=lambda key: float(table[key]['G1']))
                      if search_visited else final_key)
        search = float(table[search_key]['G1'])
        if final < oracle - HIT_TOL or final > search + HIT_TOL:
            raise ValueError('C violates Oracle <= Final <= Search')
        result.update({
            'pool_size': None, 'pool_best_G1': None, 'pool_best_mask': None,
            'search_best_G1': search, 'search_best_mask': list(search_key),
            'search_visited_count': len(search_visited),
            'pool_hit': None, 'search_hit': None,
            'leak_pool_oracle': None, 'leak_search_pool': None,
            'leak_final_search': final - search, 'leak_final_oracle': final - oracle,
            'fallback_selected': None, 'fallback_strict': None,
            'fallback_outside_pool': None, 'fallback_gain': None,
            'identity_residual': None,
        })
        return result
    if not pool_keys:
        raise ValueError('pool must not be empty for A/A0/B')
    if not search_visited:
        raise ValueError('search visited set must not be empty for A/A0/B')
    missing = set(pool_keys) - set(table)
    if missing:
        raise ValueError(f'{len(missing)} pool masks absent from oracle table')
    missing_visited = set(search_visited) - set(table)
    if missing_visited:
        raise ValueError(f'{len(missing_visited)} visited masks absent from oracle table')
    pool_key = min(sorted(pool_keys), key=lambda key: float(table[key]['G1']))
    search_key = min(sorted(search_visited), key=lambda key: float(table[key]['G1']))
    pool = float(table[pool_key]['G1'])
    search = float(table[search_key]['G1'])
    if (pool < oracle - HIT_TOL or search < pool - HIT_TOL
            or final < oracle - HIT_TOL or final > search + HIT_TOL):
        raise ValueError('violates Oracle <= Pool <= Search and '
                         'Oracle <= Final <= Search')
    fallback_term = final - search
    pool_term = pool - oracle
    search_term = search - pool
    identity = (final - oracle) - (pool_term + search_term + fallback_term)
    if pool_term < -HIT_TOL or search_term < -HIT_TOL:
        raise ValueError('pool/search leakage must be non-negative')
    if abs(identity) > 1e-7:
        raise ValueError('pool/search/fallback identity does not close')
    result.update({
        'pool_size': len(pool_keys), 'pool_best_G1': pool,
        'pool_best_mask': list(pool_key),
        'search_best_G1': search, 'search_best_mask': list(search_key),
        'search_visited_count': len(search_visited),
        'pool_hit': pool <= oracle + HIT_TOL,
        'search_hit': search <= pool + HIT_TOL,
        'leak_pool_oracle': pool_term,
        'leak_search_pool': search_term,
        'leak_final_search': fallback_term,
        'leak_final_oracle': final - oracle,
        'fallback_selected': bool(fallback_selected),
        'fallback_strict': bool(fallback_selected and
                                final < search - STRICT_TOL),
        'fallback_outside_pool': bool(final_key not in pool_keys),
        'fallback_gain': search - final if fallback_selected else 0.0,
        'identity_residual': identity,
    })
    return result


def _sync(device):
    if getattr(device, 'type', '') == 'cuda':
        torch.cuda.synchronize()


class ProbeTimer:
    """Time production optimizers/objective only while the context is active."""

    BS_METHODS = ('optimize_multi_candidate', 'optimize_batched',
                  'optimize_vectorized', 'optimize')
    LEO_METHODS = ('optimize_multi_candidate', 'optimize_vectorized',
                   'optimize')

    def __init__(self, agent):
        self.agent = agent
        self.device = getattr(agent, 'device', None)
        self.components = {'bs_optimizer': 0.0, 'leo_optimizer': 0.0,
                           'objective': 0.0}
        self._restore = []
        self._depth = 0

    def __enter__(self):
        self._patch_object(self.agent, 'calculate_objective', 'objective')
        for name, methods, bucket in (
                ('bs_opt', self.BS_METHODS, 'bs_optimizer'),
                ('leo_opt', self.LEO_METHODS, 'leo_optimizer')):
            obj = getattr(self.agent, name, None)
            if obj is None:
                continue
            for method in methods:
                if hasattr(obj, method):
                    self._patch_object(obj, method, bucket)
        return self

    def _patch_object(self, obj, name, bucket):
        original = getattr(obj, name)

        def timed(*args, **kwargs):
            # Nested delegating optimizers must not be charged twice.
            if self._depth:
                return original(*args, **kwargs)
            self._depth += 1
            try:
                _sync(self.device)
                start = time.perf_counter()
                result = original(*args, **kwargs)
                _sync(self.device)
                self.components[bucket] += time.perf_counter() - start
                return result
            finally:
                self._depth -= 1

        setattr(obj, name, timed)
        self._restore.append((obj, name, original))

    def __exit__(self, exc_type, exc, traceback_value):
        for obj, name, original in reversed(self._restore):
            setattr(obj, name, original)
        return False


class RecordingMixin:
    """Record every completed batch, its masks, and the synchronized clock."""

    def begin_decision(self):
        """Start the one decision clock after the caller copied and synced."""
        self._record_started = time.perf_counter()
        self._decision_active = True

    def end_decision(self):
        _sync(getattr(self, 'device', None))
        seconds = time.perf_counter() - self._record_started
        self._decision_active = False
        return seconds

    def _begin_frame(self, budget):
        if not getattr(self, '_decision_active', False):
            self.begin_decision()
        super()._begin_frame(budget)
        self._station_candidates = None
        self._unscored_requests = []

    def _coordinate_search(self, env, L_t, R_bs, R_sat, T_prop, l_mat,
                           bs_candidates):
        self._station_candidates = [
            [canonical_b(b, l_mat[i]).ravel().tolist() for _, b in candidates]
            for i, candidates in enumerate(bs_candidates)]
        return super()._coordinate_search(
            env, L_t, R_bs, R_sat, T_prop, l_mat, bs_candidates)

    def _evaluate_joint_candidates(self, env, L_t, R_bs, R_sat, T_prop, l_mat,
                                   b_candidates, solution_cache=None,
                                   phase='search'):
        cache = {} if solution_cache is None else solution_cache
        before = set(cache)
        requested = _unique_ordered(
            [mask_key(b, l_mat) for b in b_candidates])
        try:
            best = super()._evaluate_joint_candidates(
                env, L_t, R_bs, R_sat, T_prop, l_mat, b_candidates,
                solution_cache=cache, phase=phase)
        except EvaluationBudgetExceeded:
            self._unscored_requests.extend(
                [mask for mask in requested if mask_bytes(mask) not in cache])
            raise
        added_keys = set(cache) - before
        added_set = {mask_from_bytes(key) for key in added_keys}
        added = [mask for mask in requested if mask in added_set]
        hit_masks = [mask for mask in requested
                     if mask_bytes(mask) in before]
        truncated = [mask for mask in requested
                     if mask_bytes(mask) not in before and mask not in added_set]
        best_mask = min(cache, key=lambda key: float(cache[key]['G1']))
        _sync(getattr(self, 'device', None))
        sync_seconds = time.perf_counter() - self._record_started
        event = self.events[-1] if self.events else None
        if event is not None:
            event['requested_masks'] = [list(mask) for mask in requested]
            event['evaluated_masks'] = [list(mask) for mask in added]
            event['cache_hit_masks'] = [list(mask) for mask in hit_masks]
            event['truncated_masks'] = [list(mask) for mask in truncated]
            event['best_mask'] = list(mask_from_bytes(best_mask))
            event['sync_seconds'] = sync_seconds
            # Anytime windows use only this synchronized batch-return clock.
            event['seconds'] = sync_seconds
        return best

    def _finish_action(self, action, L_t, prob_b, timing, extra, cache):
        action = super()._finish_action(
            action, L_t, prob_b, timing, extra, cache)
        action['search_record']['station_candidates'] = self._station_candidates
        action['search_record']['unscored_requests'] = self._unscored_requests
        return action

    def select_action(self, env, L_t, R_bs, R_sat, T_prop, t=0):
        self.begin_decision()
        with ProbeTimer(self) as probe:
            action = super().select_action(
                env, L_t, R_bs, R_sat, T_prop, t=t)
        timing = action['search_record']['timing_seconds']
        components = probe.components
        timing.update({
            'bs_optimizer': components['bs_optimizer'],
            'leo_optimizer': components['leo_optimizer'],
            'objective': components['objective'],
        })
        scoring_other = timing['scoring'] - sum(components.values())
        residual = timing['total'] - (
            timing['state'] + timing['network'] + timing['candidates']
            + timing['scoring'])
        unattributed = timing['total'] - (
            timing['state'] + timing['network'] + timing['candidates']
            + sum(components.values()))
        timing['scoring_other'] = scoring_other
        timing['residual'] = residual
        timing['unattributed'] = unattributed
        timing['unit'] = 'seconds'
        if scoring_other < -1e-6 or unattributed < -1e-6:
            raise RuntimeError(
                f'negative component timing: scoring_other={scoring_other}, '
                f'unattributed={unattributed}')
        action['search_record']['timing_ms'] = {
            key: 1000.0 * value for key, value in timing.items()
            if isinstance(value, (int, float)) and key != 'unit'}
        # End the decision clock only after the complete returned record,
        # including the timing_ms packing, is built; end_decision also syncs.
        decision_seconds = self.end_decision()
        action['search_record']['decision_seconds'] = decision_seconds
        return action


class RecordingAAgent(RecordingMixin, AAgent):
    pass


class RecordingBAgent(RecordingMixin, BAgent):
    pass


class RecordingCAgent(RecordingMixin, CAgent):
    pass


def make_recording_agent(method, cfg, pretrain_path=None, online_training=False):
    cls = {'A': RecordingAAgent, 'A0': RecordingAAgent,
           'B': RecordingBAgent, 'C': RecordingCAgent}[method]
    cfg = copy.deepcopy(cfg)
    cfg.search_pretrain_path = str(pretrain_path) if pretrain_path else None
    cfg.online_training_enabled = bool(online_training)
    return cls(cfg)


def build_equal_pool(start_b, source_stations, local, requested_k):
    """Build equal-length per-station candidate lists with an all-BS start.

    The first entry is always the all-BS canonical action.  Remaining entries
    follow the source's native order, then a deterministic full assignment
    enumeration pads only when the source offers fewer than ``requested_k``
    distinct options.  This is the explicitly declared truncation/padding rule
    for the candidate-source isolation experiment.
    """
    local = np.asarray(local, dtype=int)
    station_lists, caps = [], []
    for i in range(local.shape[0]):
        n_valid = int(np.sum(local[i] == 0))
        cap = 1 << n_valid
        k = min(int(requested_k), cap)
        entries = [canonical_b(start_b[i], local[i]).ravel().tolist()]
        for vector in source_stations[i]:
            value = canonical_b(np.asarray(vector), local[i]).ravel().tolist()
            if value not in entries:
                entries.append(value)
            if len(entries) >= k:
                break
        if len(entries) < k:
            valid = np.flatnonzero(local[i].ravel() == 0)
            for code in range(cap):
                vector = np.zeros(local[i].size, dtype=int)
                for bit, index in enumerate(valid):
                    vector[index] = (int(code) >> bit) & 1
                value = canonical_b(vector.reshape(local[i].shape),
                                    local[i]).ravel().tolist()
                if value not in entries:
                    entries.append(value)
                if len(entries) >= k:
                    break
        if len(entries) != k:
            raise RuntimeError('could not build the declared equal-length pool')
        station_lists.append(entries)
        caps.append(k)
    candidates = [[(local[i], np.asarray(vector, dtype=int))
                   for vector in station_lists[i]]
                  for i in range(local.shape[0])]
    return candidates, station_lists, caps


def _station_difference(left, right, shape):
    a = np.asarray(left, dtype=int).reshape(shape)
    b = np.asarray(right, dtype=int).reshape(shape)
    return int(sum(not np.array_equal(a[i], b[i]) for i in range(shape[0])))


class ControlledAgent(RecordingMixin, SearchBudgetMixin, HeuristicAgent):
    """Controlled search with a declared start, equal pool and fixed fallback."""

    uses_dnn = False

    def _pool_search(self, env, L_t, R_bs, R_sat, T_prop, l_mat, candidates,
                     max_stations):
        pool = cartesian_pool(candidates, l_mat)
        current = mask_key(np.ones((self.cfg.I, self.cfg.J), dtype=int), l_mat)
        if current not in pool:
            raise RuntimeError('declared all-BS start is absent from the pool')
        best, cache, stop = None, {}, 'max_rounds'
        initial_G1, rounds = None, 0
        for _ in range(self.cfg.coordinate_search_rounds):
            if self._remaining('search') <= 0:
                stop = 'budget'
                break
            proposals = [current] + [
                mask for mask in sorted(pool)
                if mask != current
                and 1 <= _station_difference(mask, current,
                                             (self.cfg.I, self.cfg.J)) <= max_stations]
            arrays = [np.asarray(mask, dtype=int).reshape(
                self.cfg.I, self.cfg.J) for mask in proposals]
            rounds += 1
            round_best = self._evaluate_joint_candidates(
                env, L_t, R_bs, R_sat, T_prop, l_mat, arrays,
                solution_cache=cache, phase='search')
            if initial_G1 is None:
                initial_G1 = cache[mask_bytes(current)]['G1']
            if best is not None and round_best['G1'] >= best['G1'] - STRICT_TOL:
                stop = 'no_strict_improvement'
                break
            best = round_best
            current = mask_key(best['b'], l_mat)
            if self._remaining('search') <= 0:
                stop = 'budget'
                break
        return best, cache, {'stop_reason': stop, 'rounds': rounds,
                             'initial_G1': initial_G1}

    def run(self, env, L_t, R_bs, R_sat, T_prop, l_mat, candidates,
            rule='coordinate', t=0):
        self.begin_decision()
        self._begin_frame(getattr(self.cfg, 'eval_budget', 32))
        started = self._record_started
        env.prepare_frame()
        local = np.asarray(l_mat, dtype=int)
        self._station_candidates = [
            [canonical_b(vector, local[i]).ravel().tolist() for _, vector in entries]
            for i, entries in enumerate(candidates)]
        after_state = time.perf_counter()
        if rule == 'coordinate':
            best, cache, meta = self._coordinate_search(
                env, L_t, R_bs, R_sat, T_prop, local, candidates)
        elif rule == 'pool_neighborhood':
            best, cache, meta = self._pool_search(
                env, L_t, R_bs, R_sat, T_prop, local, candidates, 1)
        elif rule == 'two_station':
            best, cache, meta = self._pool_search(
                env, L_t, R_bs, R_sat, T_prop, local, candidates, 2)
        else:
            raise ValueError(f'unknown controlled rule: {rule}')
        best, audit = self._apply_fallback(
            env, L_t, R_bs, R_sat, T_prop, local, cache, best)
        _sync(None)
        after_scoring = time.perf_counter()
        timing = {'state': after_state - started, 'network': 0.0,
                  'candidates': 0.0, 'scoring': after_scoring - after_state,
                  'total': after_scoring - started}
        extra = {'candidate_counts': [len(entries) for entries in candidates],
                 'initial_G1': float(meta['initial_G1']),
                 'rounds': meta['rounds'], 'stop_reason': meta['stop_reason'],
                 'fallback': audit, 'search_rule': rule}
        best['candidate_audit'] = audit
        action = self._finish_action(best, local, np.asarray(best['b']), timing,
                                     extra, cache)
        action['search_record']['decision_seconds'] = self.end_decision()
        return action


def timing_summary(rows):
    """Aggregate raw milliseconds per method/budget/component."""
    components = ('decision', 'state', 'network', 'candidates',
                  'bs_optimizer', 'leo_optimizer', 'objective',
                  'scoring_other', 'scoring', 'residual', 'unattributed',
                  'total')
    output = []
    for method in sorted({row['method'] for row in rows}):
        for budget in sorted({row['budget'] for row in rows
                              if row['method'] == method}):
            selected = [row for row in rows
                        if row['method'] == method and row['budget'] == budget]
            for component in components:
                if component == 'decision':
                    values = [1000.0 * row['decision_seconds']
                              for row in selected]
                else:
                    values = [1000.0 * row['timing_seconds'][component]
                              for row in selected]
                array = np.asarray(values, dtype=float)
                output.append({
                    'method': method, 'budget': budget,
                    'component': component, 'n': len(array),
                    'mean_ms': float(np.mean(array)),
                    'median_ms': float(np.median(array)),
                    'p95_ms': float(np.percentile(array, 95)),
                    'min_ms': float(np.min(array)),
                    'max_ms': float(np.max(array)),
                })
    return output
