"""Phase-1 candidate-search treatments layered on the accepted hybrid search.

The production policy and experiment files are deliberately not modified.  A
``treatment(method)`` block temporarily wraps ``Milestone2Agent._hybrid_search``
and, only for the duration of that agent call, swaps the imported
``HybridSearchDecoder`` symbol for a decoder that knows the current frame's
``env.Q_bs``, workload and local decisions.

The wrapper reuses the accepted search loop verbatim: the same TopKDecoder
ranking and fixed routes, the same priority ordering, ``neighbor_batch``,
``_score_batch``, ``_check_selection`` and evaluation-budget accounting.  The
only behavioural change is the first-batch candidate list.  In particular no
extra candidate is scored, no future frame is read, and the model, loss,
replay, fallback audit and resource solvers are untouched.
"""
from __future__ import annotations

from contextlib import contextmanager
from operator import index
from unittest.mock import patch

import numpy as np

from analysis import v2_hybrid_search as _hybrid


METHODS = ('Baseline', 'MultiScale', 'LoadAware', 'MultiScale_LoadAware')
_LOAD_METHODS = frozenset(('LoadAware', 'MultiScale_LoadAware'))
_MULTISCALE_METHODS = frozenset(('MultiScale', 'MultiScale_LoadAware'))
_ACTIVE_METHOD = None


def _validate_method(method):
    if method not in METHODS:
        raise ValueError(f'unknown phase1 treatment: {method!r}')
    return method


def candidate_slot_specs(method, k, available):
    """Return the five ordered first-batch slots before mask deduplication.

    ``k`` is the accepted forecast-centered optional cardinality
    ``min(available, max(0, round(forecast) - mandatory))``.  Every count is
    truncated into ``[0, available]`` exactly like the accepted decoder; the
    caller then removes duplicate complete masks in stable order.
    """
    _validate_method(method)
    k = index(k)
    available = index(available)
    if k < 0 or available < 0:
        raise ValueError('candidate cardinalities must be nonnegative')

    original = (
        ('prefix', 0), ('prefix', k - 1), ('prefix', k),
        ('prefix', k + 1), ('prefix', k + 2),
    )
    if method == 'Baseline':
        slots = original
    elif method == 'MultiScale':
        slots = (('prefix', 0), ('prefix', 2), ('prefix', 4),
                 ('prefix', 6), ('prefix', k)) if k >= 7 else original
    elif method == 'LoadAware':
        slots = (('prefix', 0), ('prefix', k - 1), ('prefix', k),
                 ('prefix', k + 1), ('load', k))
    else:  # MultiScale_LoadAware
        slots = (('prefix', 0), ('prefix', 2), ('prefix', 4),
                 ('prefix', k), ('load', k)) if k >= 7 else (
            ('prefix', 0), ('prefix', k - 1), ('prefix', k),
            ('prefix', k + 1), ('load', k))

    return tuple((kind, min(available, max(0, int(count))))
                 for kind, count in slots)


def pressure_bits(env, workload, local):
    """Per-station bit pressure, including every forced nonlocal task.

    ``P_i = sum(workload[i][(local == 0) & (workload > 0)]) + sum(Q_bs[i])``.
    Local tasks and zero-workload users do not contribute a workload term;
    forced LEO and forced BS routes do, because they satisfy ``local == 0``
    and positive workload.
    """
    work = np.asarray(workload, dtype=float)
    local = np.asarray(local)
    if work.ndim != 2 or not work.size:
        raise ValueError('workload must be a nonempty (stations, users) matrix')
    if local.shape != work.shape:
        raise ValueError('local decisions must match workload')
    if not np.all((local == 0) | (local == 1)):
        raise ValueError('local decisions must be binary')
    if not np.all(np.isfinite(work)) or np.any(work < 0):
        raise ValueError('workload must be finite and nonnegative')

    stations, users = work.shape
    queue = np.asarray(env.Q_bs, dtype=float)
    if queue.shape == (stations,):
        queue_sum = queue
    elif queue.shape == (stations, users):
        queue_sum = queue.sum(axis=1)
    elif queue.size == stations:
        queue_sum = queue.reshape(stations)
    else:
        raise ValueError('env.Q_bs must have one row per station')
    if not np.all(np.isfinite(queue_sum)) or np.any(queue_sum < 0):
        raise ValueError('env.Q_bs must be finite and nonnegative')

    offload = (local == 0) & (work > 0)
    demand = np.where(offload, work, 0.0).sum(axis=1)
    bits = demand + queue_sum
    if not np.all(np.isfinite(bits)) or np.any(bits < 0):
        raise ValueError('station pressure must be finite and nonnegative')
    return [float(value) for value in bits]


def priority_station(pressure):
    """Return the maximum-pressure station, breaking ties by smallest ID."""
    values = np.asarray(pressure, dtype=float)
    if values.ndim != 1 or not values.size:
        raise ValueError('pressure must be a nonempty vector')
    if not np.all(np.isfinite(values)) or np.any(values < 0):
        raise ValueError('pressure must be finite and nonnegative')
    # np.argmax returns the first occurrence, i.e. the smallest station ID on
    # an exact tie.
    return int(np.argmax(values))


class _Candidate:
    __slots__ = ('mask', 'kind', 'count', 'slot')

    def __init__(self, mask, kind, count, slot):
        self.mask = mask
        self.kind = kind
        self.count = int(count)
        self.slot = int(slot)


class Phase1HybridSearchDecoder(_hybrid.HybridSearchDecoder):
    """Accepted hybrid decoder with the phase-1 first-batch rule.

    ``neighbor_batch`` is inherited unchanged.  ``first_batch`` only replaces
    the five forecast-centered slots and then performs stable full-mask
    deduplication within the original evaluation budget.
    """

    def __init__(self, method, topk, forecast, *, budget, env, workload, local):
        self.method = _validate_method(method)
        super().__init__(topk, forecast, budget=budget)
        self.workload = np.asarray(workload, dtype=float)
        self.local = np.asarray(local)
        self.pressure_bits = pressure_bits(env, self.workload, self.local)
        self.priority_station = priority_station(self.pressure_bits)
        self.multiscale_triggered = (
            self.method in _MULTISCALE_METHODS and self.forecast_optional_k >= 7)
        self.load_proposed = self.method in _LOAD_METHODS
        self._entries, self.load_index = self._build_first_batch()
        self.load_unique = self.load_index is not None
        # The inherited ``prefix_sizes`` diagnostic is intentionally left as
        # the accepted forecast-centered slots; actual phase-1 first-batch
        # counts are published additively in phase1_record()['first_counts'].

    def _load_mask(self, count):
        """Take maximum-pressure station users first, then fill by global rank."""
        if count <= 0:
            return self.topk.prefix(0)
        users_per_station = self.workload.shape[1]
        priority, rest = [], []
        for user in self.topk.ranking:
            (priority if user // users_per_station == self.priority_station
             else rest).append(user)
        selected = (priority + rest)[:count]
        if len(selected) != count:
            raise RuntimeError('load candidate cannot be filled from the ranking')
        mask = self.topk.prefix(0)
        mask.ravel()[list(selected)] = 0
        return mask

    def _build_first_batch(self):
        entries, seen = [], set()
        load_index = None
        slots = candidate_slot_specs(
            self.method, self.forecast_optional_k, self.available)
        for slot, (kind, count) in enumerate(slots):
            mask = (self.topk.prefix(count) if kind == 'prefix'
                    else self._load_mask(count))
            if not self.topk.is_legal(mask):
                raise RuntimeError('phase1 proposal violates a fixed routing bit')
            optional_count = self.topk.optional_count(mask)
            if optional_count != count:
                raise RuntimeError('phase1 proposal cardinality changed')
            key = np.asarray(mask, dtype=np.uint8).tobytes()
            if key in seen:
                continue
            seen.add(key)
            if kind == 'load':
                load_index = len(entries)
            entries.append(_Candidate(
                np.asarray(mask, dtype=np.uint8).copy(), kind, optional_count, slot))
            if len(entries) >= self.budget:
                break
        if len(entries) > min(self.budget, _hybrid.BUDGET):
            raise RuntimeError('phase1 first batch exceeds the scoring budget')
        return entries, load_index

    def first_batch(self):
        return [entry.mask.copy() for entry in self._entries]

    def phase1_record(self):
        return {
            'method': self.method,
            'pressure_bits': [float(value) for value in self.pressure_bits],
            'priority_station': int(self.priority_station),
            'multiscale_triggered': bool(self.multiscale_triggered),
            'load_proposed': bool(self.load_proposed),
            'load_unique': bool(self.load_unique),
            'load_index': None if self.load_index is None else int(self.load_index),
            'first_counts': [entry.count for entry in self._entries],
            'first_kinds': [entry.kind for entry in self._entries],
            # Extra diagnostics are intentionally additive.
            'forecast_optional_k': int(self.forecast_optional_k),
            'mandatory': int(self.mandatory),
            'available_optional_users': int(self.available),
            'budget': int(self.budget),
            'first_total': len(self._entries),
            'load_station': int(self.priority_station) if self.load_proposed else None,
        }


def _mark_load_path(path, decoder):
    """Mark the unique non-prefix load candidate's live path entry.

    ``Milestone2Agent.select_action`` copies ``self.path`` into
    ``search_record['candidate_path']`` only after ``_hybrid_search`` returns,
    so the wrapper marks the live list and lets the accepted code publish it.
    """
    if not isinstance(path, list):
        raise RuntimeError('hybrid search did not build a candidate path')
    entries = decoder._entries
    if len(path) < len(entries):
        raise RuntimeError('hybrid search path is shorter than the first batch')
    for index, entry in enumerate(entries):
        item = path[index]
        if np.asarray(item['b'], dtype=np.uint8).tobytes() != entry.mask.tobytes():
            raise RuntimeError('phase1 first-batch order changed during scoring')
    if decoder.load_index is not None:
        item = path[decoder.load_index]
        if item.get('move') not in ('prefix', 'topk_second_batch'):
            raise RuntimeError('load candidate was already classified as a move')
        if item.get('accepted_move'):
            raise RuntimeError('a load candidate cannot count as a neighborhood success')
        item['move'] = 'load'


def _run_hybrid(agent, method, original, env, workload, rates, frame):
    """Run the accepted search loop with a frame-local phase-1 decoder."""
    local = _hybrid.local_decisions(agent.cfg, workload)
    captured = {}

    def factory(topk, forecast, *, budget=_hybrid.BUDGET):
        if captured:
            raise RuntimeError('hybrid search constructed more than one decoder')
        decoder = Phase1HybridSearchDecoder(
            method, topk, forecast, budget=budget,
            env=env, workload=workload, local=local)
        captured['decoder'] = decoder
        return decoder

    # The imported symbol is patched only for this one agent call.  The
    # original _hybrid_search body, including its TopKDecoder, priority,
    # neighbor_batch, _score_batch and budget checks, is never copied.
    with patch.object(_hybrid, 'HybridSearchDecoder', factory):
        best = original(agent, env, workload, rates, frame)

    decoder = captured.get('decoder')
    if decoder is None:
        raise RuntimeError('hybrid search did not construct a phase1 decoder')
    record = best.get('search_record')
    if not isinstance(record, dict):
        raise RuntimeError('hybrid search did not publish search_record')
    path = getattr(agent, 'path', None)
    if path is None:
        # A direct ``_hybrid_search`` caller may only have the published list.
        path = record.get('candidate_path')
    _mark_load_path(path, decoder)
    record['phase1'] = decoder.phase1_record()
    return best


@contextmanager
def treatment(method):
    """Install one phase-1 treatment for a single-process trajectory.

    Nested treatments are rejected because the accepted search is a single
    in-process symbol and two simultaneous treatments would make the intended
    candidate rule ambiguous.  The previous method is always restored, also on
    exceptions.
    """
    global _ACTIVE_METHOD
    _validate_method(method)
    if _ACTIVE_METHOD is not None:
        raise RuntimeError(
            f'phase1 treatment {_ACTIVE_METHOD!r} is already active')
    original = _hybrid.Milestone2Agent._hybrid_search

    def wrapped(self, env, workload, rates, frame):
        return _run_hybrid(self, method, original, env, workload, rates, frame)

    _ACTIVE_METHOD = method
    try:
        with patch.object(_hybrid.Milestone2Agent, '_hybrid_search', wrapped):
            yield
    finally:
        _ACTIVE_METHOD = None
