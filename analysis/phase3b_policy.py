"""Phase 3B quota treatments for the historical S1 legacy policy."""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from analysis import phase1_candidate_search as phase1
from analysis import phase3a_policy as phase3a
from analysis import phase3b_inputs as inputs
from analysis import phase3b_model as quota_model
from analysis import v2_hybrid_search as hybrid
from analysis import v2_milestone3_policy as policy
from analysis.run_v2_milestone3_realistic import is_sha, nonnegative, require


NEW = ('Global_QSum', 'Station_K0', 'Station_QSum')
weights = phase3a.weights


def _decode(method, topk, forecast, logits, n, mu):
    k0, kq = quota_model.optional_totals(forecast, int(topk.forced_leo.sum()), n, mu)
    k = int(k0 if method == 'Station_K0' else kq)
    global_mask = topk.prefix(k)
    if method == 'Global_QSum':
        q = (topk.optional & (global_mask == 0)).sum(axis=1)
        target = global_mask
    else:
        q = quota_model.allocate(k, mu, topk, logits)
        target = quota_model.station_mask(topk, q)
    return dict(k0=int(k0), kq=int(kq), k=k, q=q, global_mask=global_mask, target_mask=target)


class QuotaDecoder(phase1.Phase1HybridSearchDecoder):
    """Build the quota first batch and inherit the original hybrid neighbors.

    The decode clock spans the integer totals, station allocation and first
    candidate construction. It is inside decision time and constructor time.
    """

    def __init__(self, method, topk, forecast, *, budget, env, workload, local,
                 logits, n, mu, profile=False):
        self.quota_method = method
        self.forecast_total = forecast
        self.logits, self.n, self.mu = logits, n, mu
        self.profile = profile
        super().__init__('MultiScale', topk, forecast, budget=budget,
                         env=env, workload=workload, local=local)

    def _build_first_batch(self):
        if self.profile:
            started = perf_counter()
        self.decoded = _decode(self.quota_method, self.topk, self.forecast_total,
                               self.logits, self.n, self.mu)
        k = self.decoded['k']
        q = None if self.quota_method == 'Global_QSum' else self.decoded['q']
        masks = quota_model.candidate_batch(self.topk, k, q)[:self.budget]
        entries = [phase1._Candidate(np.asarray(mask, dtype=np.uint8).copy(), 'prefix',
                                     self.topk.optional_count(mask), slot)
                   for slot, mask in enumerate(masks)]
        if self.profile:
            self.decode_ms = (perf_counter() - started) * 1000.
        self.multiscale_triggered = k >= 7
        return entries, None

    def phase1_record(self):
        record = super().phase1_record()
        record['method'] = self.quota_method
        return record


def _head_distribution(head, sites, n, profile):
    """Measure head inference and distribution processing within decision time.

    Both quota clocks are included in the existing decision residual, other_ms.
    The original dnn_forward_ms covers the shared actor only.
    """
    if profile:
        hybrid._sync(sites.device)
        started = perf_counter()
    with torch.inference_mode():
        capacity = torch.as_tensor(n[None], dtype=torch.long, device=sites.device)
        probs = quota_model.probabilities(head(sites), capacity)
        mu = quota_model.expectations(probs)
        probs, mu = (value[0].cpu().numpy().astype(float) for value in (probs, mu))
    if profile:
        hybrid._sync(sites.device)
        return probs, mu, (perf_counter() - started) * 1000.
    return probs, mu, None


def trajectory(case, method, model, channel_seed, profile=False, head=None):
    """Run a Phase 3B treatment with the P0 environment, scoring and onlineSD."""
    require(method in inputs.METHODS, f'unknown Phase 3B treatment: {method}')
    if method not in NEW:
        require(head is None, f'unexpected quota head for {method}')
        return phase3a.trajectory(case, method, model, channel_seed, profile=profile)

    require(head is not None, f'missing quota head for {method}')
    initial = quota_model.head_hash(head)
    shared_agent, check_search = policy._shared_agent, policy._check_search
    agent = frozen_head = sites = decoder = head_ms = probs = None

    def decision_outputs(actor, state):
        nonlocal sites
        require(sites is None, 'quota decision ran the actor twice')
        logits, forecast, sites = quota_model.backbone_outputs(actor, state)
        return logits, forecast

    def make_agent(cfg, base_method, actor, outputs, device, profile):
        nonlocal agent, frozen_head
        frozen_head = deepcopy(head).to(device).eval().requires_grad_(False)
        require(quota_model.head_hash(frozen_head) == initial, 'quota head copy differs')
        # The M3 learner independently receives the unmodified outputs callable.
        agent = shared_agent(cfg, base_method, actor, decision_outputs, device, profile)
        return agent

    def make_decoder(base_method, topk, forecast, *, budget, env, workload, local):
        nonlocal decoder, head_ms, probs
        require(base_method == 'MultiScale' and sites is not None and decoder is None,
                'quota decoder requires one decision backbone pass')
        n = topk.optional.sum(axis=1)
        probs, mu, head_ms = _head_distribution(frozen_head, sites, n, profile)
        decoder = QuotaDecoder(method, topk, forecast, budget=budget, env=env,
                               workload=workload, local=local, n=n, mu=mu,
                               logits=np.asarray(agent.leo_logits, dtype=float), profile=profile)
        return decoder

    def record_evidence(current_agent, action, workload, where):
        nonlocal sites, decoder
        check_search(current_agent, action, workload, where)
        require(decoder is not None and sites is not None, f'missing quota decision: {where}')
        evidence = {key: value.tolist() if isinstance(value, np.ndarray) else value
                    for key, value in decoder.decoded.items()}
        diagnostics = action['topk_diagnostics']
        diagnostics['quota'] = dict(**evidence, mu=decoder.mu.tolist(), probs=probs.tolist(),
                                    n=decoder.n.tolist(), logits=decoder.logits.tolist(),
                                    head_sha256=initial,
                                    site_sha256=sha256(sites.cpu().contiguous().numpy().tobytes()).hexdigest())
        if profile:
            diagnostics.update(quota_head_ms=head_ms, quota_decode_ms=decoder.decode_ms)
        sites = decoder = None

    with (patch.object(policy, '_shared_agent', make_agent),
          patch.object(policy, '_check_search', record_evidence),
          patch.object(phase1, 'Phase1HybridSearchDecoder', make_decoder)):
        rows = phase3a.trajectory(case, 'MultiScale', model, channel_seed, profile=profile)
    final = quota_model.head_hash(frozen_head)
    require(final == initial == quota_model.head_hash(head), 'quota head changed during trajectory')
    for row in rows:
        row['method'] = method
    rows[0]['initial_head_sha256'] = initial
    rows[-1]['final_head_sha256'] = final
    return rows


def _verify_path(row, topk, first_masks, where):
    search = row['search_record']
    path, batches = search['candidate_path'], search['evaluated_batches']
    first_total = len(first_masks)
    mandatory = int(topk.forced_leo.sum())
    prefix = path[:first_total]
    require(batches[0] == first_total and search['rounds'] == len(batches)
            and search['climb_used'] == len(path) - first_total
            and [entry['b'] for entry in prefix] == [mask.tolist() for mask in first_masks]
            and all(entry['move'] == 'prefix' and entry['parent_b'] is None
                    and entry['parent_active_score'] is None and entry['accepted_move'] is False
                    for entry in prefix), f'wrong quota first batch: {where}')

    masks = [np.asarray(entry['b']) for entry in path]
    counts = [topk.optional_count(mask) for mask in masks]
    keys = [mask.astype(np.int8).tobytes() for mask in masks]
    require(len(set(keys)) == len(path)
            and search['candidate_optional_cardinalities'] == counts == [entry['optional_k'] for entry in path]
            and search['candidate_cardinalities'] == [n + mandatory for n in counts],
            f'wrong quota candidate cardinalities or uniqueness: {where}')

    scores = [entry['active_score'] for entry in path]
    winner = min(range(first_total), key=lambda i: (scores[i], keys[i]))
    require(search['initial_G1'] == scores[winner] and row['first_batch_optional_k'] == counts[winner]
            and row['first_batch_k'] == counts[winner] + mandatory,
            f'wrong quota first-batch winner: {where}')
    decoder = hybrid.HybridSearchDecoder(topk, search['forecast_total_leo'], budget=search['budget'])
    priorities = (search['station_order'], search['priority_add_by_bs'], search['priority_drop_by_bs'])
    origins = search['neighbor_batches']
    require(len(origins) == len(batches) - 1, f'wrong quota neighbor batch count: {where}')
    offset, swaps_first = first_total, False
    for origin, size in zip(origins, batches[1:], strict=True):
        parent = winner
        batch = decoder.neighbor_batch(masks[parent], *priorities, scored=keys[:offset],
                                       swaps_first=swaps_first)
        require(size == len(batch) == origin['candidate_count'] > 0
                and origin['proposal_origin_b'] == path[parent]['b']
                and origin['proposal_origin_active_score'] == scores[parent],
                f'wrong quota neighbor batch origin: {where}')
        for i, (mask, move) in enumerate(batch, offset):
            entry = path[i]
            improved = scores[i] < scores[winner]
            require(entry['b'] == mask.tolist() and entry['move'] == move
                    and entry['parent_b'] == path[parent]['b'] and entry['parent_active_score'] == scores[parent]
                    and entry['incumbent_b'] == path[winner]['b'] and entry['incumbent_active_score'] == scores[winner]
                    and entry['accepted_move'] is improved, f'wrong quota neighbor move: {where}/{i}')
            if improved:
                winner, swaps_first = i, move == 'flip'
        offset += size
    exhausted = offset == decoder.budget
    require(offset == len(path) and row['action']['b'] == path[winner]['b']
            and row['active_score'] == scores[winner] == min(scores)
            and row['selected_optional_k'] == counts[winner] and row['selected_k'] == counts[winner] + mandatory
            and search['stop_reason'] == ('budget_exhausted' if exhausted else 'neighbors_exhausted')
            and not decoder.neighbor_batch(masks[winner], *priorities, scored=keys, swaps_first=swaps_first),
            f'wrong quota committed winner or stop: {where}')


def _verify_quota(row, method, digest):
    where = (method, row['frame'])
    quota = row['quota']
    require(quota['head_sha256'] == digest and is_sha(quota['site_sha256']),
            f'wrong quota head or site hash: {where}')
    logits = np.asarray(quota['logits'], dtype=float)
    require(logits.shape == (3, 10) and np.isfinite(logits).all(), f'invalid quota LEO logits: {where}')
    topk = hybrid.TopKDecoder(logits, row['action']['l'], row['workload_bits'])
    n = topk.optional.sum(axis=1)
    require(quota['n'] == n.tolist() and all(type(v) is int for v in quota['n']),
            f'wrong station optional capacities: {where}')
    probs = policy._matrix(quota['probs'], (3, 11), 'quota probabilities', where)
    mu = policy._matrix(quota['mu'], (3,), 'quota expectations', where)
    classes = np.arange(probs.shape[1])
    require(np.all(probs <= 1) and not probs[classes > n[:, None]].any()
            and np.allclose(probs.sum(axis=1), 1., atol=1e-6, rtol=0.)
            and np.allclose(probs @ classes, mu, atol=1e-6, rtol=2e-7),
            f'invalid quota distribution or expectations: {where}')

    search = row['search_record']
    forecast = search['forecast_total_leo']
    require(nonnegative(forecast) and forecast <= logits.size and search['forecast_source'] == 'actor_count_head',
            f'invalid original LEO forecast: {where}')
    decoded = _decode(method, topk, forecast, logits, n, mu)
    require(all(type(quota[key]) is int and quota[key] == decoded[key] for key in ('k0', 'kq', 'k'))
            and all(np.array_equal(quota[key], decoded[key]) for key in ('q', 'global_mask', 'target_mask'))
            and all(type(v) is int for v in quota['q']) and sum(quota['q']) == quota['k']
            and np.all((0 <= decoded['q']) & (decoded['q'] <= n))
            and topk.optional_count(quota['target_mask']) == quota['k'], f'wrong quota decode: {where}')

    q = None if method == 'Global_QSum' else decoded['q']
    first = quota_model.candidate_batch(topk, decoded['k'], q)[:search['budget']]
    phase = search['phase1']
    require(search['forecast_optional_k'] == phase['forecast_optional_k'] == decoded['k0']
            and search['ranked_optional_flat_indices'] == list(topk.ranking)
            and phase['budget'] == search['budget']
            and phase['mandatory'] == int(topk.forced_leo.sum())
            and phase['available_optional_users'] == int(n.sum())
            and phase['multiscale_triggered'] is (decoded['k'] >= 7)
            and phase['first_total'] == len(first)
            and phase['first_counts'] == [topk.optional_count(mask) for mask in first]
            and phase['first_kinds'] == ['prefix'] * len(first)
            and any(np.array_equal(mask, decoded['target_mask']) for mask in first),
            f'wrong quota ranking or phase-1 ledger: {where}')
    _verify_path(row, topk, first, where)


def verify(rows, case, method, weight, formal=True, head_sha256=None):
    """Verify the P0 ledger with Phase 3B inputs and audit each quota decision."""
    with patch.object(phase3a, 'inputs', inputs):
        phase3a.verify(rows, case, method, weight, formal=formal)
    if method not in NEW:
        require(head_sha256 is None, f'unexpected quota binding for {method}')
        return
    initial = rows[0].get('initial_head_sha256')
    require(is_sha(initial) and initial == rows[-1].get('final_head_sha256')
            and (head_sha256 is None or head_sha256 == initial), f'wrong quota head binding: {method}')
    profiled = 'quota_head_ms' in rows[0]
    for row in rows:
        _verify_quota(row, method, initial)
        require(all((key in row) == profiled for key in ('quota_head_ms', 'quota_decode_ms'))
                and (not profiled or (nonnegative(row['quota_head_ms']) and nonnegative(row['quota_decode_ms'])
                                      and row['quota_head_ms'] + row['quota_decode_ms'] <= row['other_ms'])),
                f'invalid nested quota clocks: {method}/{row["frame"]}')
