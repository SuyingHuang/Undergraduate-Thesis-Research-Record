"""Phase 3C quota treatments on the accepted Phase 3A online policy."""
from __future__ import annotations

from contextlib import ExitStack
from copy import deepcopy
from hashlib import sha256
from operator import index
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from analysis import phase1_candidate_search as phase1
from analysis import phase3a_policy as phase3a
from analysis import phase3b_model as quota_model
from analysis import phase3b_policy as phase3b
from analysis import phase3c_inputs as inputs
from analysis import phase3c_online as online
from analysis import v2_hybrid_search as hybrid
from analysis import v2_milestone3_policy as policy
from analysis.run_v2_milestone3_realistic import require


weights = phase3b.weights
QUOTA_METHODS = (inputs.METHODS[2], *inputs.METHODS[5:])
DECISION_CLOCKS = ('anchor_ms', 'quota_head_ms', 'probability_ms', 'quota_decode_ms')


class QuotaDecoder(phase3b.QuotaDecoder):
    """Keep Phase 3B's first-batch schedule and the accepted hybrid neighbors."""

    def __init__(self, method, topk, forecast, *, budget, env, workload, local,
                 logits, n, mu, profile=False, override_k=None):
        require(method in QUOTA_METHODS, f'unknown quota treatment: {method}')
        self.override_k = override_k
        super().__init__(method, topk, forecast, budget=budget, env=env, workload=workload,
                         local=local, logits=logits, n=n, mu=mu, profile=profile)

    def _build_first_batch(self):
        started = perf_counter() if self.profile else None
        method = self.quota_method
        k0, kq = self.forecast_optional_k, None
        if method in inputs.HEAD:
            k0, kq = quota_model.optional_totals(self.forecast_total, self.mandatory,
                                                self.n, self.mu)
        elif method == 'Uniform_K0':
            self.mu = np.full(3, k0 / 3.)

        if method in ('Global_K4', 'Station_K4'):
            k = min(4, self.available)
        elif method == 'Global_QSum' or method.startswith('Station_QSum'):
            k = kq
        else:
            k = k0
        if self.override_k is not None:
            k = index(self.override_k)
            require(0 <= k <= self.available, 'override_k exceeds the optional capacity')

        global_mask = self.topk.prefix(k)
        if method in ('Global_QSum', 'Global_K4'):
            q = (self.topk.optional & (global_mask == 0)).sum(axis=1)
            target = global_mask
            masks = quota_model.candidate_batch(self.topk, k)
        else:
            q = quota_model.allocate(k, self.mu, self.topk, self.logits)
            target = quota_model.station_mask(self.topk, q)
            masks = quota_model.candidate_batch(self.topk, k, q)

        self.decoded = dict(k0=k0, kq=kq, k=k, q=q, global_mask=global_mask, target_mask=target)
        entries = [phase1._Candidate(np.asarray(mask, dtype=np.uint8).copy(), 'prefix',
                                     self.topk.optional_count(mask), slot)
                   for slot, mask in enumerate(masks[:self.budget])]
        self.multiscale_triggered = k >= 7
        if started is not None:
            self.decode_ms = (perf_counter() - started) * 1000.
        return entries, None


def _start_clock(device, profile):
    if profile:
        hybrid._sync(device)
        return perf_counter()
    return None


def _elapsed_ms(device, started):
    if started is not None:
        hybrid._sync(device)
        return (perf_counter() - started) * 1000.
    return None


def _head_distribution(head, sites, n, profile):
    device = sites.device
    with torch.inference_mode():
        started = _start_clock(device, profile)
        raw = head(sites)
        head_ms = _elapsed_ms(device, started)

        started = _start_clock(device, profile)
        capacity = torch.as_tensor(n[None], dtype=torch.long, device=device)
        probs = quota_model.probabilities(raw, capacity)
        mu = quota_model.expectations(probs)
        probs, mu = (value[0].cpu().numpy().astype(float) for value in (probs, mu))
        probability_ms = _elapsed_ms(device, started)
    return probs, mu, head_ms, probability_ms


def _sites_hash(sites):
    return sha256(sites.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def _cpu_state_dict(module):
    if module is None:
        return None
    state = module.state_dict()
    for name, tensor in state.items():
        state[name] = tensor.detach().to(device='cpu', copy=True)
    return state


def trajectory(case, method, model, channel_seed, profile=False, head=None, *, snapshots=None):
    """Run a Phase 3C treatment and optionally capture independent CPU checkpoint tensors."""
    require(method in inputs.METHODS, f'unknown Phase 3C treatment: {method}')
    require((head is not None) == (method in inputs.HEAD), f'wrong quota head for {method}')
    use_quota = method in QUOTA_METHODS
    use_sd = method in inputs.SD
    base_method = 'MultiScale' if use_quota else method
    initial_head = quota_model.head_hash(head) if head is not None else None
    head_sha, anchor_sha = initial_head, None
    shared_agent, check_search = policy._shared_agent, policy._check_search
    agent = working_head = anchor = state = live_sites = quota_sites = decoder = optional = None
    probs = anchor_ms = head_ms = probability_ms = None
    quota_updates, backbone_clocks = {}, {}

    def decision_outputs(actor, actor_state):
        nonlocal state, live_sites
        require(live_sites is None, 'quota decision ran the actor twice')
        state = actor_state
        logits, forecast, live_sites = quota_model.backbone_outputs(actor, state)
        return logits, forecast

    def make_agent(cfg, name, actor, outputs, device, profile):
        nonlocal agent, working_head, anchor, anchor_sha
        if head is not None:
            working_head = deepcopy(head).to(device).eval().requires_grad_(use_sd)
            require(quota_model.head_hash(working_head) == initial_head, 'quota head copy differs')
        if method in inputs.ANCHOR:
            anchor = online.Anchor(actor)
            anchor_sha = quota_model.head_hash(anchor)
        agent = shared_agent(cfg, name, actor, decision_outputs, device, profile)
        return agent

    def make_decoder(name, topk, forecast, *, budget, env, workload, local):
        nonlocal decoder, quota_sites, optional, probs, anchor_ms, head_ms, probability_ms
        require(name == 'MultiScale' and live_sites is not None and decoder is None,
                'quota decoder requires one decision backbone pass')
        optional = topk.optional
        n = optional.sum(axis=1)
        mu = None
        if working_head is not None:
            quota_sites = live_sites
            if anchor is not None:
                started = _start_clock(state.device, profile)
                with torch.inference_mode():
                    quota_sites = anchor(state)
                anchor_ms = _elapsed_ms(state.device, started)
            probs, mu, head_ms, probability_ms = _head_distribution(working_head, quota_sites, n, profile)
        decoder = QuotaDecoder(method, topk, forecast, budget=budget, env=env,
                               workload=workload, local=local, n=n, mu=mu,
                               logits=np.asarray(agent.leo_logits, dtype=float), profile=profile)
        return decoder

    def record_evidence(current_agent, action, workload, where):
        nonlocal state, live_sites, quota_sites, decoder
        check_search(current_agent, action, workload, where)
        require(decoder is not None and live_sites is not None, f'missing quota decision: {where}')
        live_sha = _sites_hash(live_sites)
        site_sha = live_sha if quota_sites is live_sites else (
            _sites_hash(quota_sites) if quota_sites is not None else None)
        if anchor is not None and where[-1] == 0:
            require(site_sha == live_sha, 'initial anchor and live representations differ')
        evidence = {key: value.tolist() if isinstance(value, np.ndarray) else value
                    for key, value in decoder.decoded.items()}
        diagnostics = action['topk_diagnostics']
        diagnostics['quota'] = dict(**evidence, mu=None if decoder.mu is None else decoder.mu.tolist(),
                                    probs=None if probs is None else probs.tolist(),
                                    n=decoder.n.tolist(), logits=decoder.logits.tolist(),
                                    head_sha256=head_sha, site_sha256=site_sha, live_site_sha256=live_sha)
        diagnostics.update(anchor_ms=anchor_ms, quota_head_ms=head_ms, probability_ms=probability_ms,
                           quota_decode_ms=decoder.decode_ms if profile else None)
        state = live_sites = quota_sites = decoder = None

    class Distiller(hybrid.OnlineSelfDistiller):
        def __init__(self, actor, outputs, device, seed):
            super().__init__(actor, outputs, device, seed)
            self.quota_sd = None
            if use_sd:
                source = actor if anchor is None else anchor
                self.quota_sd = online.QuotaSD(working_head, source, device, profile=profile)
            if snapshots is not None:
                self.snapshot(0)

        def snapshot(self, boundary):
            snapshots[boundary] = dict(actor=_cpu_state_dict(self.model), head=_cpu_state_dict(working_head))

        def record(self, frame, state, b, eligible, *, corrected=False):
            super().record(frame, state, b, eligible, corrected=corrected)
            self.frame = frame
            # M3 calls record after a verified, eligible commit.
            if self.quota_sd is not None and eligible.any():
                self.quota_sd.record(frame, state, optional, b, corrected)

        def update(self):
            nonlocal head_sha
            started = _start_clock(self.device, profile)
            result = super().update()
            if profile:
                backbone_clocks[self.frame] = _elapsed_ms(self.device, started)
            if self.quota_sd is not None:
                quota_update = self.quota_sd.update(result['batch_frames'])
                quota_updates[self.frame] = quota_update
                head_sha = quota_update['head_after']
                working_head.eval()
            if snapshots is not None:
                self.snapshot(self.frame + 1)
            return result

    with ExitStack() as stack:
        if use_quota:
            stack.enter_context(patch.object(policy, '_shared_agent', make_agent))
            stack.enter_context(patch.object(policy, '_check_search', record_evidence))
            stack.enter_context(patch.object(phase1, 'Phase1HybridSearchDecoder', make_decoder))
        if use_sd or profile or snapshots is not None:
            stack.enter_context(patch.object(hybrid, 'OnlineSelfDistiller', Distiller))
        rows = phase3a.trajectory(case, base_method, model, channel_seed, profile=profile)

    if anchor is not None:
        require(quota_model.head_hash(anchor) == anchor_sha, 'quota anchor changed during trajectory')
    if working_head is not None:
        final_head = quota_model.head_hash(working_head)
        require(final_head == head_sha and quota_model.head_hash(head) == initial_head,
                'quota head changed outside a recorded update')
        rows[0]['initial_head_sha256'] = initial_head
        rows[-1]['final_head_sha256'] = final_head

    for row in rows:
        frame = row['frame']
        quota_update = quota_updates.get(frame)
        before = row['quota']['head_sha256'] if use_quota else None
        after = before if quota_update is None else quota_update['head_after']
        row.update(method=method, head_before=before, head_after=after, anchor_sha256=anchor_sha,
                   quota_update=quota_update, backbone_train_ms=backbone_clocks.get(frame))
        for key in DECISION_CLOCKS:
            row.setdefault(key, None)
    return rows
