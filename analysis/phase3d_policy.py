"""Phase 3D teacher ordering and quota treatments on the P0 trajectory."""
from __future__ import annotations

from operator import index
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from analysis import phase1_candidate_search as phase1
from analysis import phase3b_model as quota_model
from analysis import phase3b_policy as phase3b
from analysis import phase3c_policy as phase3c
from analysis import phase3d_inputs as inputs
from analysis.run_v2_milestone3_realistic import require


weights = phase3c.weights
QUOTA_METHODS = inputs.N[3:]
DECISION_CLOCKS = (*phase3c.DECISION_CLOCKS, 'pressure_ms', 'order_ms')
_PRESSURE = ('Pressure_K0', 'Pressure_K4')
_UNIFORM = ('Uniform_K0', 'Uniform_K4')
_GLOBAL = ('MultiScale', 'Global_K4')
_NEURAL_INPUTS = SimpleNamespace(METHODS=inputs.N, HEAD=inputs.HEAD, SD=(), ANCHOR=())


class QuotaDecoder(phase3b.QuotaDecoder):
    """Use the accepted MultiScale batch and neighbors with one quota target.

    pressure_ms measures pressure bits and their normalization. It is included
    in quota_decode_ms, which also covers the usual first-batch construction.
    """

    def __init__(self, method, topk, forecast, *, budget, env, workload, local,
                 logits, n, mu, profile=False, override_k=None, override_mask=None):
        require(method in (*QUOTA_METHODS, 'MultiScale'), f'unknown quota treatment: {method}')
        self.override_k, self.override_mask = override_k, override_mask
        self.pressure_ms = self.decode_ms = None
        args = dict(budget=budget, env=env, workload=workload, local=local,
                    logits=logits, n=n, mu=mu, profile=profile)
        if profile and method in _PRESSURE:
            pressure_bits = phase1.pressure_bits

            def measured_pressure(env, workload, local):
                started = perf_counter()
                value = pressure_bits(env, workload, local)
                self.pressure_ms = (perf_counter() - started) * 1000.
                return value

            # Time the pressure already computed for the Phase 1 ledger.
            with patch.object(phase1, 'pressure_bits', measured_pressure):
                super().__init__(method, topk, forecast, **args)
        else:
            super().__init__(method, topk, forecast, **args)

    def _build_first_batch(self):
        started = perf_counter() if self.profile else None
        pressure_bits_ms = self.pressure_ms
        method = self.quota_method
        k0, kq = self.forecast_optional_k, None
        k = min(4, self.available) if method.endswith('_K4') else k0
        if self.override_k is not None:
            k = index(self.override_k)
            require(0 <= k <= self.available, 'override_k exceeds the optional capacity')

        if method in _PRESSURE:
            pressure_started = perf_counter() if self.profile else None
            pressure = np.asarray(self.pressure_bits, dtype=float)
            total = pressure.sum()
            self.mu = k * pressure / total if total else np.full(3, k / 3.)
            if pressure_started is not None:
                self.pressure_ms += (perf_counter() - pressure_started) * 1000.
        elif method in _UNIFORM:
            self.mu = np.full(3, k / 3.)
        elif method in inputs.HEAD:
            require(self.mu is not None, f'missing head means for {method}')
            self.mu = np.asarray(self.mu, dtype=float)
            _, kq = quota_model.optional_totals(self.forecast_total, self.mandatory,
                                                self.n, self.mu)

        global_mask = self.topk.prefix(k)
        if method in _GLOBAL:
            self.mu = None
            q = (self.topk.optional & (global_mask == 0)).sum(axis=1)
            target = global_mask
            masks = quota_model.candidate_batch(self.topk, k)
        else:
            q = quota_model.allocate(k, self.mu, self.topk, self.logits)
            target = quota_model.station_mask(self.topk, q)
            masks = quota_model.candidate_batch(self.topk, k, q)

        if self.override_mask is not None:
            mask = np.asarray(self.override_mask)
            require(self.topk.is_legal(mask)
                    and np.array_equal((self.topk.optional & (mask == 0)).sum(axis=1), q),
                    'override_mask must be a legal full mask with the original quotas')
            slot = next(i for i, candidate in enumerate(masks) if np.array_equal(candidate, target))
            target = np.asarray(mask, dtype=np.uint8).copy()
            masks[slot] = target

        self.decoded = dict(k0=k0, kq=kq, k=k, q=q, global_mask=global_mask, target_mask=target)
        entries = [phase1._Candidate(mask.copy(), 'prefix', self.topk.optional_count(mask), slot)
                   for slot, mask in enumerate(masks[:self.budget])]
        self.multiscale_triggered = k >= 7
        if started is not None:
            self.decode_ms = (perf_counter() - started) * 1000. + (pressure_bits_ms or 0.)
        return entries, None


def trajectory(case, method, model, channel_seed, profile=False, head=None, *, snapshots=None):
    """Run a Phase 3D treatment with the inherited clocks, hashes and snapshots."""
    require(method in inputs.METHODS, f'unknown Phase 3D treatment: {method}')
    if method in inputs.C:
        from analysis import phase3d_teacher as teacher

        require(model is None and head is None, f'unexpected model for {method}')
        with teacher.treatment(method) as order_times:
            rows = phase3c.trajectory(case, inputs.C[0], None, channel_seed, profile=profile)
        for row, order_ms in zip(rows, order_times, strict=True):
            row.update(method=method, pressure_ms=None, order_ms=order_ms if profile else None)
        return rows

    pressure_times = []

    def make_decoder(*args, **kwargs):
        decoder = QuotaDecoder(*args, **kwargs)
        pressure_times.append(decoder.pressure_ms)
        return decoder

    with (patch.object(phase3c, 'inputs', _NEURAL_INPUTS),
          patch.object(phase3c, 'QUOTA_METHODS', QUOTA_METHODS),
          patch.object(phase3c, 'QuotaDecoder', make_decoder)):
        rows = phase3c.trajectory(case, method, model, channel_seed, profile=profile,
                                  head=head, snapshots=snapshots)
    if method not in QUOTA_METHODS:
        pressure_times = [None] * len(rows)
    for row, pressure_ms in zip(rows, pressure_times, strict=True):
        row.update(pressure_ms=pressure_ms, order_ms=None)
    return rows
