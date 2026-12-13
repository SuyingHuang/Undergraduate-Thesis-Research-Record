"""Phase-2 gate, restoration and adaptive-budget candidate search.

This module is deliberately additive.  It reuses the accepted Phase-1 search
loop and the Phase-1.1 restoration order without changing the production
policy, the hybrid decoder, the neighbourhood, the scorers, the solvers or the
training code.  Only the first-batch proposal is refined:

* the demand gate decides between the Phase-1 ``MultiScale`` and
  ``MultiScale_LoadAware`` schedules;
* a duplicate load action may be replaced by the Phase-1.1 restored prefix;
* the adaptive budget compares the restored cardinality with a median of
  previously committed forecast errors;
* every other action is the parent ``MultiScale``/``MultiScale_LoadAware``
  batch after the same stable full-mask deduplication.

``History`` is updated only after the production ``_commit`` has returned.
Constructing a decoder never mutates the history.  No scenario name, seed,
frame hotspot or score is added to the Phase-2 history or record fields.
"""
from __future__ import annotations

from contextlib import contextmanager
import statistics
from unittest.mock import patch

import numpy as np

from analysis import phase1_candidate_search as _v1
from analysis import phase11_search as _phase11
from analysis import v2_hybrid_search as _hybrid


METHODS = (
    'Always_Restore',
    'Always_DropDuplicate',
    'Always_AdaptiveBudget',
    'Gated_Restore',
    'Gated_DropDuplicate',
    'Gated_AdaptiveBudget',
)
# The adaptive arms are the only arms whose budget depends on committed error
# history.  ``NEW`` is kept as an explicit experiment alias.
NEW = METHODS[2:]

GATE_WINDOW = 8
GATE_WARMUP = 4
GATE_THRESHOLD = 1.5

# The unpatched Phase-1 decoder is retained so restoration can construct the
# parent batch even while ``_v1.Phase1HybridSearchDecoder`` is temporarily
# replaced by the treatment factory.  This avoids recursion.
BASE = _v1.Phase1HybridSearchDecoder

_POLICIES = ('Restore', 'DropDuplicate', 'AdaptiveBudget')
_GATE_MODES = ('Always', 'Gated')


def _validate_method(method):
    if method not in METHODS:
        raise ValueError(f'unknown phase2 treatment: {method!r}')
    return method


def _parse_method(method):
    _validate_method(method)
    gate_mode, policy = method.split('_', 1)
    if gate_mode not in _GATE_MODES or policy not in _POLICIES:
        raise ValueError(f'unknown phase2 treatment: {method!r}')
    return gate_mode, policy


def _as_demand_vector(demand):
    values = np.asarray(demand, dtype=float)
    if values.ndim != 1 or not values.size:
        raise ValueError('station demand must be a nonempty vector')
    if not np.all(np.isfinite(values)) or np.any(values < 0):
        raise ValueError('station demand must be finite and nonnegative')
    return values


def _station_demand_bits(workload, local):
    """Return ``D_i = sum(workload[i][local == 0 and workload > 0])``."""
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
    offload = (local == 0) & (work > 0)
    return np.where(offload, work, 0.0).sum(axis=1)


class History:
    """Committed demand and verified optional-cardinality error history.

    ``commit`` takes the five positional arguments used by the experiment:
    ``demand`` (per-station bit sum), ``forecast_k``, ``selected_k``, ``n``
    (available optional users) and ``verified`` (the committed true-DPP
    witness).  Demand is appended for every frame, including frames with
    ``n == 0`` and gate-off frames.  A prediction error is appended only when
    the commit was verified and ``n > 0``.
    """

    def __init__(self):
        self.demand_history = []
        self.prediction_errors = []
        self._width = None

    @property
    def demand(self):
        return self.demand_history

    @property
    def errors(self):
        return self.prediction_errors

    def commit(self, demand, forecast_k, selected_k, n, verified):
        values = _as_demand_vector(demand)
        width = int(values.size)
        if self._width is None:
            self._width = width
        elif width != self._width:
            raise ValueError('station demand width changed within one history')

        error = None
        if verified and n is not None and int(n) > 0:
            if forecast_k is not None and selected_k is not None:
                error = float(selected_k) - float(forecast_k)
                if not np.isfinite(error):
                    raise ValueError('prediction error must be finite')

        self.demand_history.append(values.tolist())
        del self.demand_history[:-GATE_WINDOW]
        if error is not None:
            self.prediction_errors.append(error)
            del self.prediction_errors[:-GATE_WINDOW]
        return None

    def rolling_demand(self, current):
        current = _as_demand_vector(current)
        window = list(self.demand_history[-(GATE_WINDOW - 1):])
        window.append(current)
        rolling = np.mean(np.asarray(window, dtype=float), axis=0)
        return rolling

    def median_bias(self):
        if not self.prediction_errors:
            return None
        return float(statistics.median(self.prediction_errors))


class Phase2Decoder(_v1.Phase1HybridSearchDecoder):
    """Phase-1 decoder with demand gate, restoration and adaptive budget.

    The parent owns the accepted forecast rounding, mandatory truncation,
    stable full-mask deduplication, legality checks, load priority and
    neighbourhood.  This class only decides which parent first-batch schedule
    to use and whether a duplicate load action is replaced by the Phase-1.1
    restored prefix.
    """

    def __init__(self, method, topk, forecast, *, budget, env, workload, local,
                 history, force_gate=None):
        self.phase2_method = _validate_method(method)
        self.phase2_gate_mode, self.phase2_policy = _parse_method(method)
        if not isinstance(history, History):
            raise TypeError('history must be a phase2_search.History')
        self.history = history
        # Snapshot the committed error window so the record remains the
        # evidence used by this frame even if the history is committed later.
        self.previous_prediction_errors = [
            float(value) for value in history.prediction_errors]
        self.error_history_length = len(self.previous_prediction_errors)
        self.force_gate = None if force_gate is None else bool(force_gate)
        self.workload = np.asarray(workload, dtype=float)
        self.local = np.asarray(local)
        self.station_demand_bits = _station_demand_bits(self.workload, self.local)
        self._phase2_env = env
        self._phase2_forecast = forecast

        # State that must exist before the parent constructor calls
        # ``_build_first_batch``.
        self.rolling_station_demand_bits = np.zeros(
            self.station_demand_bits.size, dtype=float)
        self.demand_history_length = min(
            GATE_WINDOW, len(history.demand_history) + 1)
        self.demand_max = 0.0
        self.demand_min = 0.0
        self.gate_threshold = float(GATE_THRESHOLD)
        self.gate_enabled = False
        self.gate_reason = 'warmup'
        self.load_duplicate = False
        self.budget_policy = self.phase2_policy
        self.budget_decision_reason = None
        self.budget_decision = None
        self.historical_median_bias = None
        self.estimated_optional_k = None
        self.restoration_candidate_k = None
        self.coverage_distance_before = None
        self.coverage_distance_after = None
        self.restoration_attempted = False
        self.restoration_performed = False
        self.original_candidate_restored = False
        self.restored_candidate_index = None
        self.raw_restore_k = None
        self.first_batch_unique_count = 0
        self.restore_attempted = False

        self.gate_enabled = self._gate()
        base_method = 'MultiScale_LoadAware' if self.gate_enabled else 'MultiScale'
        self._phase2_base_method = base_method
        super().__init__(base_method, topk, forecast, budget=budget,
                         env=env, workload=workload, local=local)
        # The record must expose the complete treatment label, while the
        # parent constructor intentionally received the historical base name
        # so that the accepted MultiScale/MultiScale_LoadAware slots are used.
        self.method = self.phase2_method

    # ------------------------------------------------------------------
    # Gate and budget are separate methods so callers can time them without
    # adding timing evidence to the scientific record.
    # ------------------------------------------------------------------
    def _gate(self):
        """Return whether the demand gate is open and publish its evidence.

        ``force_gate`` takes priority over the ``Always`` arm whenever it is
        not None.  For ``Gated`` it overrides the warmup/contrast rule.
        """
        rolling = self.history.rolling_demand(self.station_demand_bits)
        self.rolling_station_demand_bits = np.asarray(rolling, dtype=float)
        self.demand_history_length = min(
            GATE_WINDOW, len(self.history.demand_history) + 1)
        self.demand_max = float(np.max(self.rolling_station_demand_bits))
        self.demand_min = float(np.min(self.rolling_station_demand_bits))
        self.gate_threshold = float(GATE_THRESHOLD)

        if self.force_gate is not None:
            self.gate_enabled = bool(self.force_gate)
            self.gate_reason = 'forced_on' if self.gate_enabled else 'forced_off'
            return self.gate_enabled
        if self.phase2_gate_mode == 'Always':
            self.gate_enabled = True
            self.gate_reason = 'always'
            return self.gate_enabled

        if self.demand_history_length < GATE_WARMUP:
            self.gate_enabled = False
            self.gate_reason = 'warmup'
        elif self.demand_max <= 0:
            self.gate_enabled = False
            self.gate_reason = 'zero_demand'
        elif self.demand_max < self.gate_threshold * self.demand_min:
            self.gate_enabled = False
            self.gate_reason = 'low_contrast'
        else:
            self.gate_enabled = True
            self.gate_reason = 'enabled'
        return self.gate_enabled

    def _historical_bias(self):
        if not self.previous_prediction_errors:
            return None
        return float(statistics.median(self.previous_prediction_errors))

    def _budget(self, entries=None):
        """Apply the fixed/adaptive budget rule for a duplicate load action.

        This method is only called after the gate is open and the load action
        is a complete-mask duplicate.  It never mutates history.  It returns a
        decision mapping and publishes the same values on the decoder so that
        ``phase1_record`` can be built for every branch.
        """
        if entries is None:
            entries = getattr(self, '_entries', ())
        entries = list(entries)
        k = int(self.forecast_optional_k)
        available = int(self.available)
        raw_restore_k = 6 if k >= 7 else k + 2
        restore_k = min(available, max(0, int(raw_restore_k)))
        drop_only = self.phase2_policy == 'DropDuplicate'

        candidate_mask = self.topk.prefix(restore_k)
        candidate_key = np.asarray(candidate_mask, dtype=np.uint8).tobytes()
        existing = {np.asarray(entry.mask, dtype=np.uint8).tobytes()
                    for entry in entries}
        candidate_duplicate = candidate_key in existing

        self.raw_restore_k = int(raw_restore_k)
        self.restoration_candidate_k = int(restore_k)
        # Bias and the implied optional cardinality are diagnostics for every
        # policy, including the fixed arms, so records stay comparable offline.
        self.historical_median_bias = self._historical_bias()
        if self.historical_median_bias is None:
            self.estimated_optional_k = None
        else:
            estimate = float(k) + float(self.historical_median_bias)
            self.estimated_optional_k = float(min(
                available, max(0.0, estimate)))

        counts = [int(entry.count) for entry in entries
                  if getattr(entry, 'kind', None) != 'load']
        before = after = None
        if self.estimated_optional_k is not None and counts:
            before = min(abs(float(count) - self.estimated_optional_k)
                         for count in counts)
            after = min(before, abs(
                float(restore_k) - self.estimated_optional_k))
        self.coverage_distance_before = before
        self.coverage_distance_after = after

        self.budget_policy = self.phase2_policy
        self.restoration_attempted = not drop_only
        decision = 'drop'
        if drop_only:
            reason = 'fixed'
        elif self.phase2_policy == 'Restore':
            if candidate_duplicate:
                reason = 'original_slot_duplicate'
            else:
                decision = 'restore'
                reason = 'fixed'
        else:  # AdaptiveBudget
            if candidate_duplicate:
                reason = 'original_slot_duplicate'
            elif (self.historical_median_bias is None
                  or self.estimated_optional_k is None
                  or len(self.previous_prediction_errors) < 4):
                decision = 'restore'
                reason = 'cold_start'
            elif before is not None and after is not None and after < before:
                decision = 'restore'
                reason = 'coverage_improved'
            else:
                reason = 'leave_to_neighborhood'

        self.budget_decision = decision
        self.budget_decision_reason = reason
        return {
            'decision': decision,
            'reason': reason,
            'policy': self.phase2_policy,
            'restoration_candidate_k': self.restoration_candidate_k,
            'coverage_distance_before': before,
            'coverage_distance_after': after,
            'historical_median_bias': self.historical_median_bias,
            'estimated_optional_k': self.estimated_optional_k,
            'restoration_attempted': bool(self.restoration_attempted),
        }

    # ------------------------------------------------------------------
    # First batch
    # ------------------------------------------------------------------
    def _build_first_batch(self):
        self.load_duplicate = False
        self.budget_policy = self.phase2_policy
        self.budget_decision_reason = None
        self.budget_decision = None
        self.historical_median_bias = None
        self.estimated_optional_k = None
        self.restoration_candidate_k = None
        self.coverage_distance_before = None
        self.coverage_distance_after = None
        self.restoration_attempted = False
        self.restoration_performed = False
        self.original_candidate_restored = False
        self.restored_candidate_index = None
        self.raw_restore_k = None
        self.restore_attempted = False
        self.restored_candidate_k = None

        entries, load_index = super()._build_first_batch()
        self.first_batch_unique_count = len(entries)
        if len(entries) > 5:
            raise RuntimeError('phase2 first batch exceeds five candidates')
        if len(entries) > min(self.budget, _hybrid.BUDGET):
            raise RuntimeError('phase2 first batch exceeds the scoring budget')

        # Bias and the implied optional cardinality are diagnostics for every
        # policy, including the fixed arms, so records stay comparable offline.
        self.historical_median_bias = self._historical_bias()
        if self.historical_median_bias is None:
            self.estimated_optional_k = None
        else:
            estimate = float(self.forecast_optional_k) + float(
                self.historical_median_bias)
            self.estimated_optional_k = float(min(
                self.available, max(0.0, estimate)))

        if not self.gate_enabled:
            self.budget_decision_reason = 'gate_off'
            return entries, load_index
        if not self.load_proposed:
            self.budget_decision_reason = 'no_optional'
            return entries, load_index
        if load_index is not None:
            # An independent load action keeps the parent order unchanged.
            self.budget_decision_reason = 'independent'
            return entries, load_index

        # The parent deduplication leaves ``load_index`` as None both for a
        # duplicate load and for a load slot that the budget never reached.
        # Only a complete-mask duplicate is eligible for restoration.
        k = self.forecast_optional_k
        load_mask = self._load_mask(k)
        load_key = np.asarray(load_mask, dtype=np.uint8).tobytes()
        if not any(np.asarray(entry.mask, dtype=np.uint8).tobytes() == load_key
                   for entry in entries):
            self.budget_decision_reason = 'independent'
            return entries, None

        # Gate open, load action is a complete-mask duplicate.  Run the budget
        # rule even when no optional user is available so ``r`` and the
        # coverage diagnostics are still published; no candidate is added.
        self.load_duplicate = True
        decision = self._budget(entries)
        self.restore_attempted = bool(self.restoration_attempted)
        if self.available <= 0:
            self.budget_decision_reason = 'no_optional'
            return entries, None
        if decision['decision'] != 'restore':
            self.budget_decision_reason = decision['reason']
            return entries, None

        restored = self._restored_entries()
        old_keys = {np.asarray(entry.mask, dtype=np.uint8).tobytes()
                    for entry in entries}
        added = next((entry for entry in restored
                      if np.asarray(entry.mask, dtype=np.uint8).tobytes()
                      not in old_keys), None)
        if added is None:
            self.budget_decision_reason = 'original_slot_duplicate'
            return entries, None

        self.restoration_performed = True
        self.original_candidate_restored = True
        # ``restoration_candidate_k`` is the candidate that the budget rule
        # considered; the extra parent alias records the mask that was added.
        self.restoration_candidate_k = int(decision['restoration_candidate_k'])
        self.restored_candidate_k = int(added.count)
        self.restored_candidate_index = restored.index(added)
        self.first_batch_unique_count = len(restored)
        self.budget_decision_reason = decision['reason']
        if len(restored) > 5:
            raise RuntimeError('phase2 restored first batch exceeds five candidates')
        if len(restored) > min(self.budget, _hybrid.BUDGET):
            raise RuntimeError('phase2 restored first batch exceeds the scoring budget')
        return restored, None

    def _restored_entries(self):
        """Build the Phase-1.1 prefix batch with the unpatched parent class."""
        decoder = BASE(
            'MultiScale', self.topk, self._phase2_forecast, budget=self.budget,
            env=self._phase2_env, workload=self.workload, local=self.local)
        return list(decoder._entries)

    def phase1_record(self):
        record = super().phase1_record()
        record.update({
            'method': self.phase2_method,
            'station_demand_bits': [
                float(value) for value in self.station_demand_bits],
            'rolling_station_demand_bits': [
                float(value) for value in self.rolling_station_demand_bits],
            'demand_history_length': int(self.demand_history_length),
            'demand_max': float(self.demand_max),
            'demand_min': float(self.demand_min),
            'gate_threshold': float(self.gate_threshold),
            'gate_enabled': bool(self.gate_enabled),
            'gate_reason': self.gate_reason,
            'load_duplicate': bool(self.load_duplicate),
            'previous_prediction_errors': [
                float(value) for value in self.previous_prediction_errors],
            'error_history_length': int(self.error_history_length),
            'historical_median_bias': self.historical_median_bias,
            'estimated_optional_k': self.estimated_optional_k,
            'restoration_candidate_k': self.restoration_candidate_k,
            'coverage_distance_before': self.coverage_distance_before,
            'coverage_distance_after': self.coverage_distance_after,
            'restoration_attempted': bool(self.restoration_attempted),
            'restoration_performed': bool(self.restoration_performed),
            'original_candidate_restored': bool(self.original_candidate_restored),
            'budget_policy': self.budget_policy,
            'budget_decision_reason': self.budget_decision_reason,
            'first_batch_unique_count': int(self.first_batch_unique_count),
        })
        return record


def _attach_phase2_fields(action):
    """Add the three post-search Phase-2 evidence fields.

    ``phase11_search._attach_post_search`` already marks a unique load action.
    This helper only copies that result under the Phase-2 name and adds the
    selected optional cardinality from the accepted Top-k diagnostics.
    """
    if not isinstance(action, dict):
        return
    search = action.get('search_record')
    if not isinstance(search, dict):
        return
    phase = search.get('phase1')
    if not isinstance(phase, dict):
        return
    phase['load_selected'] = bool(phase.get('load_final_selected', False))
    moves = search.get('successful_moves', 0)
    phase['corrected'] = bool(moves is not None and moves > 0)
    diagnostics = action.get('topk_diagnostics')
    selected = None
    if isinstance(diagnostics, dict):
        selected = diagnostics.get('selected_optional_k')
    if selected is None:
        selected = phase.get('selected_optional_k')
    phase['selected_optional_k'] = None if selected is None else int(selected)


def _record_committed(history, env, workload, action, committed):
    """Append one committed frame to ``history`` after ``_commit`` returned."""
    phase = None
    search = action.get('search_record') if isinstance(action, dict) else None
    if isinstance(search, dict):
        candidate = search.get('phase1')
        if isinstance(candidate, dict):
            phase = candidate
    forecast_k = None if phase is None else phase.get('forecast_optional_k')
    selected_k = None if phase is None else phase.get('selected_optional_k')
    n = None if phase is None else phase.get('available_optional_users')
    if n is None:
        diagnostics = action.get('topk_diagnostics') if isinstance(action, dict) else None
        if isinstance(diagnostics, dict):
            n = diagnostics.get('eligible_optional_users')
    local = action.get('l') if isinstance(action, dict) else None
    if local is None:
        local = _hybrid.local_decisions(env.cfg, workload)
    demand = _station_demand_bits(workload, local)
    history.commit(demand, forecast_k, selected_k, n,
                   bool(committed.get('true_dpp_accepted')))


@contextmanager
def treatment(method, force_gate=None):
    """Install one Phase-2 arm for a single-process trajectory.

    The accepted Phase-1 treatment is entered unchanged so that its original
    ``_run_hybrid`` loop, path marking and budget checks are borrowed.  The
    decoder class is replaced only for the duration of the context, and the
    production ``_commit`` is wrapped so that history is updated only after a
    successful commit.  All patches are restored on exit, including on
    exceptions.
    """
    full_method = _validate_method(method)
    history = History()

    def factory(base_method, topk, forecast, *, budget, env, workload, local):
        return Phase2Decoder(
            full_method, topk, forecast, budget=budget, env=env,
            workload=workload, local=local, history=history,
            force_gate=force_gate)

    original_select = _hybrid.Milestone2Agent.select_action

    def wrapped_select(self, env, workload, R_bs, R_sat, T_prop, t=0):
        action = original_select(
            self, env, workload, R_bs, R_sat, T_prop, t=t)
        _phase11._attach_post_search(action, full_method)
        _attach_phase2_fields(action)
        return action

    from analysis import v2_milestone3_policy as policy

    original_commit = policy._commit

    def wrapped_commit(env, frame, workload, action, routes, before,
                       observer, where):
        committed = original_commit(
            env, frame, workload, action, routes, before, observer, where)
        _record_committed(history, env, workload, action, committed)
        return committed

    with (patch.object(_v1, 'Phase1HybridSearchDecoder', factory),
          patch.object(_hybrid.Milestone2Agent, 'select_action', wrapped_select),
          patch.object(policy, '_commit', wrapped_commit)):
        with _v1.treatment('MultiScale_LoadAware'):
            yield
