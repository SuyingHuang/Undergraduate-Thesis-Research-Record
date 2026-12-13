"""Phase-1.1 candidate restoration on top of the accepted Phase-1 search.

The production policy, hybrid search loop, scoring, priority order, routing
constraints and solvers are deliberately untouched.  This module only refines
the first-batch proposal of ``analysis.phase1_candidate_search``: when a load
proposal is a complete-mask duplicate of a prefix, the missing original prefix
is restored in stable order within the existing budget.  Independent load
proposals keep the parent order unchanged, and no candidate is scored while the
first batch is built.

The two historical ``*_DropDuplicate`` result labels are read-only controls
handled by the experiment around this module; they are not new treatments here.

``treatment(method)`` installs the decoder through the original Phase-1 context
manager, then adds post-search diagnostics once ``select_action`` has published
the final ``candidate_path``.
"""
from __future__ import annotations

from contextlib import contextmanager
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np

from analysis import phase1_candidate_search as _v1
from analysis import v2_hybrid_search as _hybrid


# Experiment locations are exposed for the runner/report only.  This module
# never writes either directory, and OLD is strictly read-only.
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / ('results/v2_physical_scaling_20261205/'
              'phase1_candidate_ablation_v2_5seed')
OLD = ROOT / ('results/v2_physical_scaling_20261205/'
              'phase1_candidate_ablation_5seed')
OLD_SCIENCE_SHA256 = (
    'cd9298372eda0303facb156679cfb37c31df80446993d1d9f151aecb8ba82477')

METHODS = ('Baseline', 'MultiScale', 'LoadAware', 'MultiScale_LoadAware')
READ_ONLY_METHODS = ('LoadAware_DropDuplicate',
                     'MultiScale_LoadAware_DropDuplicate')
ALL_METHODS = METHODS + READ_ONLY_METHODS


def _validate_method(method):
    if method not in METHODS:
        raise ValueError(f'unknown phase1.1 treatment: {method!r}')
    return method


def candidate_slot_specs(method, k, available):
    """Expose the parent's ordered first-batch slots."""
    return _v1.candidate_slot_specs(_validate_method(method), k, available)


# The pressure metric and tie-break are inherited unchanged.
pressure_bits = _v1.pressure_bits
priority_station = _v1.priority_station


class Phase1HybridSearchDecoder(_v1.Phase1HybridSearchDecoder):
    """Phase-1 decoder that restores a prefix dropped as a duplicate load.

    The parent owns every accepted detail: constructor signature, mandatory
    bits, forecast rounding, optional cardinality, forced routes, local
    decisions, maximum-pressure tie-break, neural ranking and neighbourhood
    generation.  Only ``_build_first_batch`` is replaced.
    """

    def __init__(self, method, topk, forecast, *, budget, env, workload, local):
        self.phase11_method = _validate_method(method)
        super().__init__(self.phase11_method, topk, forecast, budget=budget,
                         env=env, workload=workload, local=local)

    def _build_first_batch(self):
        self.load_duplicate = False
        self.restore_attempted = False
        self.original_candidate_restored = False
        self.restored_candidate_k = None
        self.restored_candidate_index = None
        self.raw_restore_k = None

        entries, load_index = super()._build_first_batch()
        self.first_batch_unique_count = len(entries)

        # A unique load is an independent action: its parent order is immutable.
        if not self.load_proposed or load_index is not None:
            return entries, load_index

        k = self.forecast_optional_k
        load_mask = self._load_mask(k)
        load_key = np.asarray(load_mask, dtype=np.uint8).tobytes()
        if not any(np.asarray(entry.mask, dtype=np.uint8).tobytes() == load_key
                   for entry in entries):
            # The load slot was not reached because the budget was exhausted.
            return entries, load_index

        self.load_duplicate = True
        self.restore_attempted = True
        self.raw_restore_k = 6 if self.multiscale_triggered else k + 2
        # Keep the available-truncated k even when truncation makes it a
        # duplicate, so raw_restore_k distinguishes that case from success.
        self.restored_candidate_k = min(
            self.available, max(0, int(self.raw_restore_k)))

        # Restore the original prefix order before the load slot was inserted.
        # Both accepted parent methods are prefix-only in this list.
        slots = _v1.candidate_slot_specs(
            'MultiScale' if self.multiscale_triggered else 'Baseline',
            k, self.available)
        restored, seen = [], set()
        for slot, (kind, count) in enumerate(slots):
            if kind != 'prefix':
                raise RuntimeError('phase1.1 restore expected a prefix slot')
            mask = self.topk.prefix(count)
            if not self.topk.is_legal(mask):
                raise RuntimeError('phase1.1 proposal violates a fixed routing bit')
            optional_count = self.topk.optional_count(mask)
            if optional_count != count:
                raise RuntimeError('phase1.1 proposal cardinality changed')
            key = np.asarray(mask, dtype=np.uint8).tobytes()
            if key in seen:
                continue
            seen.add(key)
            restored.append(_v1._Candidate(
                np.asarray(mask, dtype=np.uint8).copy(), kind, optional_count, slot))
            if len(restored) >= self.budget:
                break
        if len(restored) > min(self.budget, _hybrid.BUDGET):
            raise RuntimeError('phase1.1 first batch exceeds the scoring budget')

        old_keys = {np.asarray(entry.mask, dtype=np.uint8).tobytes()
                    for entry in entries}
        added = next((entry for entry in restored
                      if np.asarray(entry.mask, dtype=np.uint8).tobytes()
                      not in old_keys), None)
        if added is not None:
            self.original_candidate_restored = True
            self.restored_candidate_k = int(added.count)
            self.restored_candidate_index = restored.index(added)
        self.first_batch_unique_count = len(restored)
        return restored, None

    def phase1_record(self):
        record = super().phase1_record()
        record.update({
            'method': self.phase11_method,
            'load_duplicate': bool(self.load_duplicate),
            'first_batch_unique_count': int(self.first_batch_unique_count),
            'restore_attempted': bool(self.restore_attempted),
            'original_candidate_restored': bool(self.original_candidate_restored),
            'restored_candidate_k': self.restored_candidate_k,
            'restored_candidate_index': self.restored_candidate_index,
            'raw_restore_k': self.raw_restore_k,
        })
        return record


def _attach_post_search(action, method):
    """Add post-search evidence once ``candidate_path`` is available."""
    if not isinstance(action, dict):
        raise RuntimeError('select_action did not return an action mapping')
    search = action.get('search_record')
    if not isinstance(search, dict):
        return
    phase = search.get('phase1')
    if not isinstance(phase, dict):
        return
    if phase.get('method') != method:
        raise RuntimeError('phase1.1 method changed during the search')

    path = search.get('candidate_path')
    if not isinstance(path, list) or not path:
        raise RuntimeError('phase1.1 search did not publish a candidate path')
    used = search.get('used')
    budget = search.get('budget')
    if (not isinstance(used, int) or isinstance(used, bool)
            or not isinstance(budget, int) or isinstance(budget, bool)
            or not 1 <= used <= budget <= _hybrid.BUDGET):
        raise RuntimeError('phase1.1 candidate ledger or budget is invalid')
    if used != len(path):
        raise RuntimeError('phase1.1 path length differs from the used budget')

    keys = [np.asarray(item['b'], dtype=np.uint8).tobytes() for item in path]
    if len(set(keys)) != len(keys):
        raise RuntimeError('phase1.1 candidate path is not unique')

    first_total = phase.get('first_total')
    if (not isinstance(first_total, int) or isinstance(first_total, bool)
            or not 1 <= first_total <= 5 or first_total > len(path)):
        raise RuntimeError('phase1.1 first batch is outside one to five candidates')
    if len(phase.get('first_kinds', ())) != first_total:
        raise RuntimeError('phase1.1 first_kinds does not match the first batch')
    if len(phase.get('first_counts', ())) != first_total:
        raise RuntimeError('phase1.1 first_counts does not match the first batch')
    if any(kind not in ('prefix', 'load') for kind in phase['first_kinds']):
        raise RuntimeError('phase1.1 first_kinds must contain only prefix/load')

    first = path[:first_total]
    first_keys = keys[:first_total]
    winner = min(range(first_total),
                 key=lambda position: (float(first[position]['active_score']),
                                       first_keys[position]))
    scores = [float(item['active_score']) for item in path]
    if not all(math.isfinite(score) for score in scores):
        raise RuntimeError('phase1.1 candidate score is nonfinite')
    final_score = float(action.get('G1', scores[winner]))
    if final_score != min(scores):
        raise RuntimeError('phase1.1 final score differs from the path minimum')

    phase['neighborhood_evaluations'] = int(len(path) - first_total)
    phase['first_batch_best_score'] = float(first[winner]['active_score'])
    phase['final_best_score'] = final_score
    phase['successful_moves'] = int(search.get('successful_moves', 0))

    load_index = phase.get('load_index')
    load_unique = bool(phase.get('load_unique')) and load_index is not None
    if load_unique:
        load_index = int(load_index)
        if not 0 <= load_index < first_total:
            raise RuntimeError('phase1.1 load index is outside the first batch')
        if phase['first_kinds'][load_index] != 'load':
            raise RuntimeError('phase1.1 load index does not point at a load kind')
        load_key = (float(path[load_index]['active_score']), keys[load_index])
        winner_key = (float(first[winner]['active_score']), first_keys[winner])
        phase['load_first_win'] = bool(load_key == winner_key)
        phase['load_final_selected'] = bool(
            keys[load_index] == np.asarray(action['b'], dtype=np.uint8).tobytes())
    else:
        # A duplicate load is attributed to its prefix, never to the load slot.
        phase['load_first_win'] = False
        phase['load_final_selected'] = False


@contextmanager
def treatment(method):
    """Install one Phase-1.1 arm through the original Phase-1 context manager."""
    full_method = _validate_method(method)
    original_select = _hybrid.Milestone2Agent.select_action

    def wrapped_select(self, env, workload, R_bs, R_sat, T_prop, t=0):
        action = original_select(self, env, workload, R_bs, R_sat, T_prop, t=t)
        _attach_post_search(action, full_method)
        return action

    with (patch.object(_v1, 'Phase1HybridSearchDecoder', Phase1HybridSearchDecoder),
          patch.object(_hybrid.Milestone2Agent, 'select_action', wrapped_select)):
        with _v1.treatment(full_method):
            yield
