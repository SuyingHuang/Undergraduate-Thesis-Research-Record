"""Cross-site Milestone 2 hybrid policies on the strict b=16 search.

The module is deliberately small.  It only adapts actor/rule forecasts and the
Phase-B move priorities to the accepted :class:`analysis.v2_hybrid_search.Milestone2Agent`
search.  Candidate scoring, allocator calls, the eleven-prefix b=16 budget and
the disabled fallback audit remain the accepted implementation.

Policy names
------------
``LocalEquiv``
    A frozen LocalEquiv actor without a count head.  The forecast is the
    Milestone 3 :func:`analysis.v2_milestone3_policy.expected_leo_count`.
``LocalEquiv_K`` / ``CrossPool_K`` / ``HierAttn``
    Frozen actors with a count head.  Their forecast is the actor output
    returned by :func:`core.models.v2_actors.actor_outputs`.
``PressureRule_K4``
    A zero-parameter deterministic rule.  It ranks optional users by the
    normalized station pressure multiplied by satellite efficiency and locks
    the forecast at four LEO users by default.  Phase B keeps the accepted
    interleaved single-flip/cross-station-swap generator, but replaces the
    actor uncertainty with the same deterministic physical pressure and orders
    stations by pressure rather than by a station index.
``SatDelay``
    A zero-parameter deterministic rule that ranks optional users by ascending
    satellite delay (``L_t / R_sat + T_prop``) and otherwise uses the accepted
    Phase-B generator.

``anchor`` is a caller-supplied locked LEO count.  When it is not ``None`` it
only replaces the frame's forecast; logits, route masks, prefixes beyond the
forecast and Phase-B priorities are untouched.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from analysis import v2_hybrid_search as accepted
from analysis.scale_3x10_topk_decoder import TopKDecoder
from analysis.search_ablation import local_decisions
from core.models import v2_actors
from core.models.dnn_model import get_input_vector


LocalEquiv = 'LocalEquiv'
LocalEquiv_K = 'LocalEquiv_K'
CrossPool_K = 'CrossPool_K'
HierAttn = 'HierAttn'
PressureRule_K4 = 'PressureRule_K4'
SatDelay = 'SatDelay'

NAMES = (LocalEquiv, LocalEquiv_K, CrossPool_K, HierAttn, PressureRule_K4, SatDelay)
COUNT_HEAD_NAMES = frozenset((LocalEquiv_K, CrossPool_K, HierAttn))
EXPECTED_COUNT_NAMES = frozenset((LocalEquiv,))
ZERO_PARAMETER_NAMES = frozenset((PressureRule_K4, SatDelay))
BUDGET = accepted.BUDGET
PRESSURE_FORECAST = 4
_UNUSABLE_DELAY = -np.finfo(np.float64).max


def _validate_anchor(anchor):
    if anchor is None:
        return None
    try:
        value = float(anchor)
    except (TypeError, ValueError):
        raise ValueError('anchor must be a finite nonnegative LEO count') from None
    if not math.isfinite(value) or value < 0:
        raise ValueError('anchor must be a finite nonnegative LEO count')
    return value


def _require_shape(cfg, arrays):
    shape = (int(cfg.I), int(cfg.J))
    for name, array in arrays:
        if np.asarray(array).shape != shape:
            raise ValueError(f'{name} must have shape {shape}')


def _route_masks(env, workload, rates, cfg=None):
    """Return the two-route feasibility masks used by the accepted decoder."""
    bs, sat, prop = (np.asarray(value, dtype=float) for value in rates)
    cfg = env.cfg if cfg is None else cfg
    if getattr(cfg, 'channel_backend', 'legacy') == 'spaceagent':
        return env.platform_route_feasibility(workload, bs, sat, prop)
    if hasattr(env, 'platform_bs_transmission_time'):
        bs_time = env.platform_bs_transmission_time(workload, bs)
    else:
        bs_time = np.divide(
            workload, bs, out=np.zeros_like(np.asarray(workload, dtype=float)), where=bs > 0,
        )
    bs_ok = (bs > 0) & (bs_time <= cfg.tau)
    sat_time = np.divide(
        workload, sat, out=np.zeros_like(np.asarray(workload, dtype=float)), where=sat > 0,
    ) + prop
    sat_ok = (sat > 0) & (sat_time <= cfg.tau)
    return bs_ok, sat_ok


def _expected_leo_count(logits, decoder):
    # Import lazily so importing this module does not pull the full M3 runner.
    from analysis.v2_milestone3_policy import expected_leo_count

    return expected_leo_count(logits, decoder)


def _sigmoid_negative(logits):
    logits = np.asarray(logits, dtype=float)
    return np.exp(-np.logaddexp(0.0, logits))


def satellite_delay(workload, sat, prop):
    """Return ``L_t / R_sat + T_prop`` and mark unusable links as infinite."""
    workload = np.asarray(workload, dtype=float)
    sat = np.asarray(sat, dtype=float)
    prop = np.asarray(prop, dtype=float)
    if workload.shape != sat.shape or workload.shape != prop.shape:
        raise ValueError('workload, satellite rate and propagation must have the same shape')
    delay = np.divide(
        workload, sat, out=np.full_like(workload, np.inf), where=sat > 0,
    ) + prop
    return np.where(sat > 0, delay, np.inf)


def pressure_terms(cfg, env, workload, rates, local):
    """Return station pressure, nonlocal load, delay, efficiency and user scores.

    ``station_pressure`` is ``(sum_j Q_bs[i, j] + nonlocal_load[i]) / Q_ref_phys``.
    ``satellite_efficiency`` is ``1 / (1 + (L_t[i, j] / R_sat[i, j] + prop) / tau)``.
    The per-user score is their product.  Every value is permutation
    equivariant in users and stations.
    """
    workload = np.asarray(workload, dtype=float)
    local = np.asarray(local)
    bs, sat, prop = (np.asarray(value, dtype=float) for value in rates)
    _require_shape(cfg, (('workload', workload), ('local', local), ('R_bs', bs),
                         ('R_sat', sat), ('T_prop', prop), ('Q_bs', env.Q_bs)))
    if local.shape != workload.shape or not np.all((local == 0) | (local == 1)):
        raise ValueError('local decisions must be binary and match workload')
    if not np.isfinite(workload).all() or np.any(workload < 0):
        raise ValueError('workload must be finite and nonnegative')
    if not np.isfinite(bs).all() or np.any(bs < 0):
        raise ValueError('BS rates must be finite and nonnegative')
    if not np.isfinite(sat).all() or np.any(sat < 0):
        raise ValueError('satellite rates must be finite and nonnegative')
    if not np.isfinite(prop).all() or np.any(prop < 0):
        raise ValueError('propagation must be finite and nonnegative')
    q_bs = np.asarray(env.Q_bs, dtype=float)
    if not np.isfinite(q_bs).all() or np.any(q_bs < 0):
        raise ValueError('BS queues must be finite and nonnegative')
    q_ref = float(cfg.Q_ref_phys)
    tau = float(cfg.tau)
    if not math.isfinite(q_ref) or q_ref <= 0:
        raise ValueError('Q_ref_phys must be finite and positive')
    if not math.isfinite(tau) or tau <= 0:
        raise ValueError('tau must be finite and positive')

    nonlocal_load = np.where(local == 0, workload, 0.0)
    station_nonlocal = nonlocal_load.sum(axis=1)
    station_pressure = (q_bs.sum(axis=1) + station_nonlocal) / q_ref
    delay = satellite_delay(workload, sat, prop)
    efficiency = np.where(np.isfinite(delay), 1.0 / (1.0 + delay / tau), 0.0)
    user_pressure = station_pressure[:, None] * efficiency
    return station_pressure, station_nonlocal, delay, efficiency, user_pressure


def pressure_station_order(station_pressure, station_nonlocal, q_bs, workload, efficiency):
    """Order stations by pressure descending without using station indices.

    Secondary keys are permutation-invariant station summaries.  The final
    canonical signature describes the station's per-user content, so stations
    with equal aggregate pressure still order by their physical composition
    rather than by their position in the input tensor.  Python's stable sort
    only keeps the input order for stations that are identical under every
    key, where the choice cannot change the physical action.
    """
    q_bs = np.asarray(q_bs, dtype=float)
    workload = np.asarray(workload, dtype=float)
    efficiency = np.asarray(efficiency, dtype=float)
    q_bs_sum = q_bs.sum(axis=1)
    load_sum = workload.sum(axis=1)
    efficiency_sum = efficiency.sum(axis=1)
    signatures = [
        tuple(sorted(zip(q_bs[station].tolist(), workload[station].tolist(),
                         efficiency[station].tolist(), strict=True)))
        for station in range(q_bs.shape[0])
    ]
    count = len(station_pressure)
    return sorted(range(count), key=lambda i: (
        -float(station_pressure[i]),
        -float(station_nonlocal[i]),
        -float(q_bs_sum[i]),
        -float(load_sum[i]),
        -float(efficiency_sum[i]),
        signatures[i],
    ))


class CrossSiteAgent(accepted.Milestone2Agent):
    """Adapt ``make`` policy names to the accepted b=16 HybridSearch agent."""

    def __init__(self, cfg, name, model, outputs, device, *, anchor=None, profile=False,
                 cache_enabled=True):
        super().__init__(cfg, accepted.HYBRID, model, outputs, device,
                         profile=profile, cache_enabled=cache_enabled)
        self.name = str(name)
        self.policy_name = self.name
        self.architecture = self.name
        self.zero_parameter = self.name in ZERO_PARAMETER_NAMES
        self.anchor = _validate_anchor(anchor)
        self.forecast_source = None
        self.forecast = None
        self.leo_logits = None
        self.state = None
        if self.anchor is not None:
            self.forecast = float(self.anchor)
            self.forecast_source = 'anchor'

    def _apply_anchor(self):
        if self.anchor is not None:
            self.forecast = float(self.anchor)
            self.forecast_source = 'anchor'

    def select_action(self, env, workload, R_bs, R_sat, T_prop, t=0):
        if getattr(self.cfg, 'channel_backend', 'legacy') == 'legacy':
            # The accepted hybrid decoder assumes both nonlocal routes fit.
            local = local_decisions(self.cfg, workload)
            bs_ok, sat_ok = _route_masks(env, workload, (R_bs, R_sat, T_prop), self.cfg)
            required = (local == 0) & (np.asarray(workload) > 0)
            if np.any(required & ~(bs_ok & sat_ok)):
                raise ValueError(
                    f'legacy hybrid assumptions require two timely routes: {(self.name, t)}')
        action = super().select_action(env, workload, R_bs, R_sat, T_prop, t=t)
        # Milestone 2 installs its architecture label after the search.  The
        # cross-site treatment name is the public identifier of this adapter.
        action['topk_diagnostics']['ranking_source'] = self.name
        action['search_record']['forecast_source'] = self.forecast_source
        return action


class _NeuralAgent(CrossSiteAgent):
    """A frozen actor agent with either expected-count or count-head forecast."""

    def __init__(self, cfg, name, model, device, *, anchor=None):
        super().__init__(cfg, name, model, v2_actors.actor_outputs, device, anchor=anchor)
        self.use_count_head = name in COUNT_HEAD_NAMES

    def _dnn_probabilities(self, env, workload, R_bs, R_sat, T_prop):
        # Resolve the accepted adapter at call time so instrumentation or
        # monkeypatching of ``core.models.v2_actors`` remains effective.
        self.outputs = v2_actors.actor_outputs
        state, probability_bs = super()._dnn_probabilities(
            env, workload, R_bs, R_sat, T_prop)
        if self.use_count_head:
            if self.forecast is None:
                raise ValueError(f'{self.name} requires an actor count head')
            self.forecast_source = 'actor_count_head'
        else:
            local = local_decisions(self.cfg, workload)
            bs_ok, sat_ok = _route_masks(env, workload, (R_bs, R_sat, T_prop), self.cfg)
            decoder = TopKDecoder(self.leo_logits, local, workload, bs_ok=bs_ok, sat_ok=sat_ok)
            self.forecast = _expected_leo_count(self.leo_logits, decoder)
            self.forecast_source = 'eligible_expected_leo_count'
        self._apply_anchor()
        return state, probability_bs


class _RuleAgent(CrossSiteAgent):
    """A zero-parameter deterministic policy that never owns actor weights."""

    def __init__(self, cfg, name, *, anchor=None):
        super().__init__(cfg, name, None, None, torch.device('cpu'), anchor=anchor)
        self.uses_dnn = False
        self.actors = None
        self.outputs = None

    def _state(self, env, workload, R_bs, R_sat, T_prop):
        shape = np.asarray(workload).shape
        q_bs = getattr(env, 'Q_bs', np.zeros(shape))
        q_sat = getattr(env, 'Q_sat', np.zeros(shape))
        energy = getattr(env, 'E_BS', np.zeros(shape[0]))
        left = getattr(env, 'T_BS_left_prev', np.zeros(shape[0]))
        return get_input_vector(
            workload, q_bs, q_sat, energy, left,
            R_bs, R_sat, T_prop=T_prop, tau=self.cfg.tau,
        )[:1].contiguous()


class _PressureRuleAgent(_RuleAgent):
    """K=4 pressure ranking with deterministic Phase-B priorities."""

    def __init__(self, cfg, name, *, anchor=None):
        super().__init__(cfg, name, anchor=anchor)
        if self.forecast is None:
            self.forecast = float(PRESSURE_FORECAST)
            self.forecast_source = 'pressure_rule'

    def _dnn_probabilities(self, env, workload, R_bs, R_sat, T_prop):
        local = local_decisions(self.cfg, workload)
        terms = pressure_terms(self.cfg, env, workload,
                               (R_bs, R_sat, T_prop), local)
        _, _, _, _, user_pressure = terms
        logits = np.asarray(user_pressure, dtype=float)
        if logits.shape != workload.shape or not np.isfinite(logits).all():
            raise ValueError('pressure rule produced invalid LEO logits')
        self.leo_logits = logits
        self.state = self._state(env, workload, R_bs, R_sat, T_prop)
        self.forecast = float(PRESSURE_FORECAST)
        self.forecast_source = 'pressure_rule'
        self._apply_anchor()
        return self.state, _sigmoid_negative(logits)

    def _priority(self, env, workload, rates, decoder, frame):
        local = local_decisions(self.cfg, workload)
        station_pressure, station_nonlocal, delay, efficiency, user_pressure = pressure_terms(
            self.cfg, env, workload, rates, local)
        order = pressure_station_order(
            station_pressure, station_nonlocal, np.asarray(env.Q_bs), workload, efficiency)
        pressure = np.asarray(user_pressure, dtype=float).ravel()
        load = np.asarray(workload, dtype=float).ravel()
        q_bs = np.asarray(env.Q_bs, dtype=float).ravel()
        grade = np.asarray(efficiency, dtype=float).ravel()
        optional = np.flatnonzero(decoder.optional.ravel()).tolist()
        groups = [[user for user in optional if user // self.cfg.J == station]
                  for station in range(self.cfg.I)]

        def add_key(user):
            return (-float(pressure[user]), -float(load[user]),
                    -float(q_bs[user]), -float(grade[user]))

        def drop_key(user):
            return (float(pressure[user]), -float(load[user]),
                    -float(q_bs[user]), -float(grade[user]))

        adds = [sorted(users, key=add_key) for users in groups]
        drops = [sorted(users, key=drop_key) for users in groups]
        recorded = [float(pressure[user]) for user in decoder.ranking]
        return order, adds, drops, recorded


class _SatDelayAgent(_RuleAgent):
    """Rank optional users by ascending satellite delay."""

    def _dnn_probabilities(self, env, workload, R_bs, R_sat, T_prop):
        delay = satellite_delay(workload, R_sat, T_prop)
        logits = np.where(np.isfinite(delay), -delay, _UNUSABLE_DELAY)
        if logits.shape != workload.shape or not np.isfinite(logits).all():
            raise ValueError('satellite-delay rule produced invalid LEO logits')
        self.leo_logits = logits
        self.state = self._state(env, workload, R_bs, R_sat, T_prop)
        local = local_decisions(self.cfg, workload)
        bs_ok, sat_ok = _route_masks(env, workload, (R_bs, R_sat, T_prop), self.cfg)
        decoder = TopKDecoder(logits, local, workload, bs_ok=bs_ok, sat_ok=sat_ok)
        self.forecast = _expected_leo_count(logits, decoder)
        self.forecast_source = 'eligible_expected_leo_count'
        self._apply_anchor()
        return self.state, _sigmoid_negative(logits)


def _model_device(model):
    tensors = [*model.parameters(), *model.buffers()]
    if not tensors:
        return torch.device('cpu')
    devices = {tensor.device for tensor in tensors}
    if len(devices) != 1:
        raise ValueError('model parameters and buffers must share one device')
    return devices.pop()


def make(cfg, name, model=None, anchor=None):
    """Build a cross-site policy for the strict Milestone 2 b=16 search.

    Parameters
    ----------
    cfg:
        The accepted 3 x 10 physical configuration.
    name:
        One of :data:`NAMES`.
    model:
        A frozen actor for the four neural names.  ``LocalEquiv`` and
        ``HierAttn`` construct their matching default actor when omitted;
        ``LocalEquiv_K`` and ``CrossPool_K`` require the parallel actor module
        to provide a count-head model.  Rule names require ``model is None``.
    anchor:
        Optional finite nonnegative LEO count that overrides only the frame
        forecast.
    """
    if name not in NAMES:
        raise ValueError(f'unknown cross-site policy: {name!r}')
    anchor = _validate_anchor(anchor)
    if name in ZERO_PARAMETER_NAMES:
        if model is not None:
            raise ValueError(f'{name} is a zero-parameter policy and accepts no model')
        if name == PressureRule_K4:
            return _PressureRuleAgent(cfg, name, anchor=anchor)
        return _SatDelayAgent(cfg, name, anchor=anchor)

    if model is None:
        if name == LocalEquiv:
            model = v2_actors.make_actor('LocalEquiv')
        elif name == HierAttn:
            model = v2_actors.make_actor('HierAttn')
        else:
            raise ValueError(
                f'{name} requires a count-head model from its parallel actor module')
    model.eval()
    device = _model_device(model)
    return _NeuralAgent(cfg, name, model, device, anchor=anchor)
