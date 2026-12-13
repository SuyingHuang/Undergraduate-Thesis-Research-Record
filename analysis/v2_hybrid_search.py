"""Exact hybrid routing search and online self-distillation for Path B."""
from __future__ import annotations

from collections import OrderedDict, deque
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from datetime import datetime, timedelta
from itertools import zip_longest
from numbers import Real
from operator import index
import time

import numpy as np
import torch
from torch.nn import functional as F

from analysis.run_formal_parametric_sweeps import reject_rounding
from analysis.run_search_ablation import make_env, state_summary
from analysis.run_v2_physical_step2_benchmark import BASE_V, validate_score
from analysis.run_v2_physical_v_sweep import VALUES as PHYSICAL_SWEEP_VALUES
from analysis.scale_3x10_equivariant_trajectory import (
    LIMIT_NAMES, _disabled_fallback_audit, projected_base_diagnostics,
)
from analysis.scale_3x10_pretrained_trajectory import dnn_base_diagnostics, timed_optimizers
from analysis.scale_3x10_topk_decoder import TopKDecoder
from analysis.scale_3x10_topk_trajectory import HEURISTIC_B8, TopKAgent, _best_candidate
from analysis.scale_3x10_trajectory import (
    TRAJECTORY_AUDIT_FIELD, TRAJECTORY_AUDIT_MIXED, assert_pinned_cuda, hash_inputs,
    physical_metrics, prepare_inputs, score_replay, score_replay_accepted,
)
from analysis.search_ablation import local_decisions, parameter_summary
from core.models.dnn_model import FocalLoss, get_input_vector
from utils.reproducibility import set_seed


RESMLP_TOPK = 'Arch1_ResMLP_topk_b16'
LOCAL_EQUIV_TOPK = 'Arch2_LocalEquiv_topk_b16'
HIER_ATTN_TOPK = 'Arch4_HierAttn_topk_b16'
HYBRID = 'Arch4_HierAttn_hybrid_b16'
ONLINE_SD = 'Arch4_HierAttn_hybrid_b16_onlineSD'
ARCHITECTURES = {
    RESMLP_TOPK: 'ResMLP', LOCAL_EQUIV_TOPK: 'LocalEquiv',
    HIER_ATTN_TOPK: 'HierAttn', HYBRID: 'HierAttn', ONLINE_SD: 'HierAttn',
}
METHODS = tuple(ARCHITECTURES)
TOPK_METHODS = (RESMLP_TOPK, LOCAL_EQUIV_TOPK, HIER_ATTN_TOPK)
BUDGET = 16
NEIGHBOR_BATCH_SIZE = 10
REPLAY_CAPACITY = 512
BATCH_SIZE = 64
UPDATE_INTERVAL = 8
LEARNING_RATE = 3e-4
GRAD_CLIP = 1.0
COUNT_LOSS_WEIGHT = .02
CLASSIFIER = FocalLoss(alpha=.25, gamma=0)


def distillation_loss(leo_logits, original_b, mask, k_hat=None):
    """Use the archived BS-positive target weighting and eligible LEO count."""
    target = original_b.to(leo_logits)
    mask = mask.to(device=leo_logits.device, dtype=torch.bool)
    loss = CLASSIFIER(-leo_logits, target, mask=mask)
    if k_hat is not None:
        count = ((target == 0) & mask).flatten(1).sum(1).to(k_hat)
        loss = loss + COUNT_LOSS_WEIGHT * F.smooth_l1_loss(k_hat, count)
    return loss


class _StationCache(OrderedDict):
    """Count core station-key lookups while retaining its per-batch coalescing."""

    def __init__(self, enabled):
        super().__init__()
        self.enabled = enabled
        self.hits = self.misses = self.requested = 0

    def get(self, key, default=None):
        cached = super().get(key, default)
        self.hits += int(cached is not None)
        self.misses += int(cached is None)
        return cached

    def __setitem__(self, key, value):
        if self.enabled:
            super().__setitem__(key, value)

    def evidence(self):
        return dict(enabled=self.enabled, hits=self.hits, misses=self.misses,
                    requested=self.requested, coalesced=self.requested - self.hits - self.misses)


@contextmanager
def _frame_station_cache(optimizer, enabled):
    previous = vars(optimizer).get('_primal_cache')
    cache = _StationCache(enabled)
    optimizer._primal_cache = cache
    try:
        yield cache
    finally:
        cache.clear()
        if previous is None:
            del optimizer._primal_cache
        else:
            optimizer._primal_cache = previous


def _interleave(groups):
    return (user for layer in zip_longest(*groups) for user in layer if user is not None)


def _neighbor_moves(b, station_order, add_order, drop_order, *, swaps_first):
    flat = b.ravel()
    adds = [[user for user in add_order[i] if flat[user] == 1] for i in station_order]
    drops = [[user for user in drop_order[i] if flat[user] == 0] for i in station_order]
    users_per_station = b.shape[1]
    flips = ((user,) for user in _interleave([
        list(_interleave((bs_adds, bs_drops))) if not swaps_first
        else list(_interleave((bs_drops, bs_adds)))
        for bs_adds, bs_drops in zip(adds, drops, strict=True)
    ]))
    outgoing = list(_interleave(drops))

    def station_swaps(incoming):
        for add in incoming:
            for drop in outgoing:
                if add // users_per_station != drop // users_per_station:
                    yield add, drop

    swaps = _interleave([station_swaps(group) for group in adds])
    first, second = (swaps, flips) if swaps_first else (flips, swaps)
    return (move for layer in zip_longest(first, second) for move in layer if move is not None)


class HybridSearchDecoder:
    """Expand forecast-centered Top-k prefixes with budgeted local moves."""

    def __init__(self, topk: TopKDecoder, forecast: float, *, budget: int = BUDGET):
        self.topk = topk
        self.budget = index(budget)
        if not 1 <= self.budget <= BUDGET:
            raise ValueError(f'hybrid budget must be between 1 and {BUDGET}')
        self.mandatory = int(topk.forced_leo.sum())
        self.available = len(topk.ranking)
        self.forecast_optional_k = min(self.available, max(0, round(forecast) - self.mandatory))
        k = self.forecast_optional_k
        sizes = (min(self.available, max(0, size)) for size in (0, k - 1, k, k + 1, k + 2))
        self.prefix_sizes = list(dict.fromkeys(sizes))[:self.budget]

    def first_batch(self):
        return [self.topk.prefix(k) for k in self.prefix_sizes]

    def neighbor_batch(self, incumbent, station_order, add_order, drop_order, *, scored, swaps_first):
        """Return ordered (mask, move) pairs, skipping all previously scored masks."""
        room = min(NEIGHBOR_BATCH_SIZE, self.budget - len(scored))
        if room <= 0:
            return []
        if not self.topk.is_legal(incumbent):
            raise ValueError('hybrid search origin must be a legal mask')
        # The exact scorer uses the row-major bytes of the canonical binary mask.
        origin = np.asarray(incumbent, dtype=np.int8)
        seen = set(scored)
        batch = []
        for bits in _neighbor_moves(origin, station_order, add_order, drop_order,
                                    swaps_first=swaps_first):
            candidate = origin.copy()
            candidate.ravel()[list(bits)] ^= 1
            key = candidate.tobytes()
            if key in seen:
                continue
            seen.add(key)
            batch.append((candidate, 'flip' if len(bits) == 1 else 'swap'))
            if len(batch) == room:
                break
        return batch


class Milestone2Agent(TopKAgent):
    """Reuse the TopKAgent scorer and use either its old search or the hybrid."""

    def __init__(self, cfg, method, model, outputs, device, *, profile, cache_enabled):
        # The archived checkpoint-free constructor installs the exact joint
        # scorer and both instance wrappers. This adapter owns actor inference.
        super().__init__(cfg, HEURISTIC_B8, k_fixed=5)
        self.uses_dnn = True
        self.method = method
        self.device = device
        self.actors = model
        self.outputs = outputs
        self.profile = profile
        self.cache_enabled = cache_enabled
        self.committed_leo_by_bs = np.zeros(cfg.I, dtype=np.int64)

    def _capped_bs(self, load, *args, **kwargs):
        self.bs_opt._primal_cache.requested += len(load) * self.cfg.I
        frequencies = self._solve_bs(load, *args, **kwargs)
        _check_frequencies(frequencies)
        sums = frequencies.reshape(len(frequencies), self.cfg.I, self.cfg.J).sum(axis=-1)
        reject_rounding(sums, self.cfg.f_max_BS, 'bs_frequency', None, None)
        return frequencies

    def _capped_leo(self, workload, queue, available, **kwargs):
        frequencies = self._solve_leo(workload, queue, available, **kwargs)
        _check_frequencies(frequencies)
        raw_served = np.minimum(workload, frequencies * available / self.cfg.phi)
        if getattr(self.cfg, 'completion_accounting_mode', 'legacy') == 'unified':
            tol = float(getattr(self.cfg, 'completion_tolerance_bits', 1e-6))
            raw_left = np.maximum(0.0, workload - raw_served)
            served = np.where(raw_left <= tol, workload, raw_served)
        else:
            served = raw_served
        energy = np.sum(self.cfg.kappa2 * self.cfg.phi * frequencies ** 2 * served, axis=-1)
        limit = self.cfg.E_max_Sat if kwargs.get('energy_limit') is None else float(kwargs['energy_limit'])
        reject_rounding(energy, limit, 'sat_energy', None, None)
        reject_rounding(frequencies.sum(axis=-1), self.cfg.f_max_Sat, 'sat_frequency', None, None)
        return frequencies

    def _dnn_probabilities(self, env, workload, R_bs, R_sat, T_prop):
        self.state = get_input_vector(
            workload, env.Q_bs, env.Q_sat, env.E_BS, env.T_BS_left_prev,
            R_bs, R_sat, T_prop=T_prop, tau=self.cfg.tau,
        )[:1].contiguous()
        with torch.inference_mode():
            state = self.state.to(self.device)
            if self.profile:
                _sync(self.device)
                started = time.perf_counter()
            logits, k_hat = self.outputs(self.actors, state)
            if self.profile:
                _sync(self.device)
                self.forward_ms = (time.perf_counter() - started) * 1000.0
            if logits.shape != (1, self.cfg.I, self.cfg.J) or (
                    k_hat is not None and k_hat.shape != (1,)):
                raise ValueError('actor output does not match [B, stations, users] and [B]')
            self.leo_logits = logits[0].cpu().numpy()
            if not np.isfinite(self.leo_logits).all():
                raise ValueError('actor returned nonfinite routing logits')
            self.forecast = None if k_hat is None else float(k_hat[0].item())
            if self.forecast is not None and not np.isfinite(self.forecast):
                raise ValueError('actor returned nonfinite LEO count forecast')
            probability_bs = torch.sigmoid(-logits)[0].cpu().numpy()
        return self.state, probability_bs

    def _score_batch(self, env, workload, rates, local, decoder, proposals, cache, phase, *,
                     moves=None, incumbent=None):
        if moves is None:
            kind = 'topk_second_batch' if cache else 'prefix'
            parent = _best_candidate(cache) if cache else None
            moves = [kind] * len(proposals)
        else:
            parent = incumbent
        super()._score_batch(env, workload, rates, local, decoder, proposals, cache, phase)
        parent_mask = None if parent is None else parent['b'].tolist()
        parent_score = None if parent is None else float(parent['G1'])
        last_accepted = None
        for proposal, kind in zip(proposals, moves, strict=True):
            solution = cache[self._candidate_key(proposal, local)]
            active_score = float(solution['G1'])
            if not np.isfinite(active_score) or not np.array_equal(proposal, solution['b']):
                raise RuntimeError('scorer changed a legal mask or returned a nonfinite active score')
            entry = {
                'move': kind, 'b': proposal.tolist(),
                'optional_k': decoder.optional_count(proposal),
                'active_score': active_score, 'parent_b': parent_mask,
                'parent_active_score': parent_score, 'accepted_move': False,
            }
            if incumbent is not None:
                incumbent_score = float(incumbent['G1'])
                accepted = active_score < incumbent_score
                entry.update(incumbent_b=incumbent['b'].tolist(),
                             incumbent_active_score=incumbent_score, accepted_move=accepted)
                if accepted:
                    incumbent = solution
                    last_accepted = kind
            self.path.append(entry)
        return incumbent, last_accepted

    def select_action(self, env, workload, R_bs, R_sat, T_prop, t=0):
        self.scored_candidates, self.scoring_seconds = 0, 0.0
        self.limit_corrections = dict.fromkeys(LIMIT_NAMES, 0)
        self.limit_excess = dict.fromkeys(LIMIT_NAMES, 0.0)
        self.path = []
        rates = (R_bs, R_sat, T_prop)
        with _frame_station_cache(self.bs_opt, self.cache_enabled) as station_cache:
            if self.method in TOPK_METHODS:
                best = super().select_action(env, workload, *rates, t=t)
            else:
                try:
                    best = self._hybrid_search(env, workload, rates, t)
                finally:
                    self._forced_routes = None
            best['search_record'].update(candidate_path=self.path, bs_cache=station_cache.evidence())
        best['topk_diagnostics']['ranking_source'] = ARCHITECTURES[self.method]
        return best

    def _hybrid_search(self, env, workload, rates, frame):
        self._begin_frame(BUDGET)
        # This treatment dedicates the full budget to prefixes and neighbors.
        self.reserved = 0
        self.search_limit = self.budget
        started = self._decision_started
        env.prepare_frame()
        local = local_decisions(self.cfg, workload)
        self._forced_routes = None
        bs_ok = sat_ok = None
        if self.cfg.channel_backend == 'spaceagent':
            rates = self._resolve_platform_rates(env, workload, *rates)
            bs_ok, sat_ok = env.platform_route_feasibility(workload, *rates)
            required = (local == 0) & (workload > 0)
            self._forced_routes = (required & ~sat_ok, required & ~bs_ok)
        after_state = time.perf_counter()
        _, probability_bs = self._dnn_probabilities(env, workload, *rates)
        after_network = time.perf_counter()
        if self.forecast is None:
            raise ValueError('hybrid search requires the actor count head')

        # The forecast includes mandatory LEO users. Only optional bits are searched.
        decoder = TopKDecoder(self.leo_logits, local, workload, bs_ok=bs_ok, sat_ok=sat_ok)
        hybrid = HybridSearchDecoder(decoder, self.forecast, budget=self.budget)
        mandatory = hybrid.mandatory
        prefixes = hybrid.first_batch()
        cache = {}
        self._score_batch(env, workload, rates, local, decoder, prefixes, cache, 'search')
        first = best = _best_candidate(cache)
        order, adds, drops, pressure = self._priority(env, workload, rates, decoder, frame)
        batches = [len(prefixes)]
        neighbor_batches = []
        swaps_first = False
        while self.used < hybrid.budget:
            batch = hybrid.neighbor_batch(best['b'], order, adds, drops, scored=cache,
                                          swaps_first=swaps_first)
            if not batch:
                break
            proposals, moves = zip(*batch, strict=True)
            neighbor_batches.append({
                'proposal_origin_b': best['b'].tolist(),
                'proposal_origin_active_score': float(best['G1']),
                'candidate_count': len(proposals),
            })
            best, last_accepted = self._score_batch(
                env, workload, rates, local, decoder, proposals, cache, 'search',
                moves=moves, incumbent=best,
            )
            batches.append(len(proposals))
            if last_accepted is not None:
                swaps_first = last_accepted == 'flip'
        audit = _disabled_fallback_audit(best)
        selected_k = decoder.optional_count(best['b'])
        first_k = decoder.optional_count(first['b'])
        accepted_moves = sum(item['accepted_move'] for item in self.path)
        candidate_counts = [item['optional_k'] for item in self.path]
        best['candidate_audit'] = audit
        best['search_record'] = {
            'budget': self.budget, 'used': self.used, 'rounds': len(batches),
            'direct_used': 0, 'reserved_fallback': self.reserved, 'fallback_used': 0,
            'search_limit': self.search_limit, 'search_used': self.phase_used['search'],
            'climb_used': self.used - len(prefixes), 'cache_hits': self.cache_hits,
            'duplicate_inputs': self.duplicate_inputs, 'truncated': self.truncated,
            'stop_reason': 'budget_exhausted' if self.used == self.budget else 'neighbors_exhausted',
            'events': self.events, 'evaluated_batches': batches, 'neighbor_batches': neighbor_batches,
            'timing_seconds': {'state': after_state - started, 'network': after_network - after_state,
                               'scoring': self.scoring_seconds, 'total': time.perf_counter() - started},
            'candidate_cardinalities': [n + mandatory for n in candidate_counts],
            'candidate_optional_cardinalities': candidate_counts,
            'ranked_optional_flat_indices': list(decoder.ranking),
            'initial_G1': float(first['G1']), 'selected_kind': 'strict_improvement' if accepted_moves else 'scored_prefix',
            'forecast_total_leo': self.forecast, 'forecast_optional_k': hybrid.forecast_optional_k,
            'prefix_optional_cardinalities': hybrid.prefix_sizes, 'station_order': order,
            'committed_leo_users_by_bs': self.committed_leo_by_bs.tolist(),
            'priority_add_by_bs': adds, 'priority_drop_by_bs': drops,
            'optional_leo_pressure': pressure, 'successful_moves': accepted_moves,
            'fallback': audit,
        }
        best['topk_diagnostics'] = {
            'selected_k': selected_k + mandatory, 'selected_optional_k': selected_k,
            'first_batch_k': first_k + mandatory, 'first_batch_optional_k': first_k,
            'eligible_sat_users': int(decoder.eligible.sum()), 'forced_sat_users_count': mandatory,
            'eligible_optional_users': hybrid.available, 'forced_sat_mask': decoder.forced_leo.tolist(),
            'eligible_sat_mask': decoder.eligible.tolist(),
            **dnn_base_diagnostics(probability_bs, best['b'], local),
            **projected_base_diagnostics(probability_bs, best['b'], local, self._forced_routes),
        }
        return best

    def _priority(self, env, workload, rates, decoder, frame):
        bs, sat, prop = rates
        bs_time = env.platform_bs_transmission_time(workload, bs)
        sat_time = np.divide(workload, sat, out=np.zeros_like(workload), where=sat > 0) + prop
        pressure = (np.log1p(env.Q_bs / self.cfg.Q_ref_phys) - np.log1p(env.Q_sat / self.cfg.Q_ref_phys)
                    + np.log1p(env.E_BS[:, None] / self.cfg.E_max_BS)
                    + (np.maximum(bs_time, env.T_BS_left_prev[:, None]) - sat_time) / self.cfg.tau)
        order = sorted(range(self.cfg.I), key=lambda i: (
            self.committed_leo_by_bs[i], (i - frame) % self.cfg.I))
        optional = np.flatnonzero(decoder.optional.ravel()).tolist()
        bounded = np.tanh(pressure.ravel())
        uncertainty = 1 / (1 + np.abs(self.leo_logits.ravel().astype(float)))
        add_score, drop_score = uncertainty + bounded, uncertainty - bounded
        groups = [[u for u in optional if u // self.cfg.J == i] for i in range(self.cfg.I)]
        adds = [sorted(users, key=lambda u: (-add_score[u], u)) for users in groups]
        drops = [sorted(users, key=lambda u: (-drop_score[u], u)) for users in groups]
        return order, adds, drops, [float(pressure.ravel()[u]) for u in decoder.ranking]


def _check_frequencies(frequencies):
    if not np.all(np.isfinite(frequencies)) or np.any(frequencies < 0):
        raise ValueError('raw solver returned nonfinite or negative frequencies')


def _sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def select_replay_indices(rng, corrected_flags) -> list[int]:
    """Sample a FIFO replay history and return indices in draw order."""
    size = len(corrected_flags)
    if size < BATCH_SIZE:
        raise ValueError('self-distillation requires a full replay batch')
    corrected = np.flatnonzero(corrected_flags)
    prioritized = rng.choice(corrected, min(len(corrected), BATCH_SIZE // 2), replace=False)
    remaining = np.setdiff1d(np.arange(size), prioritized)
    fill = rng.choice(remaining, BATCH_SIZE - len(prioritized), replace=False)
    return prioritized.tolist() + fill.tolist()


class OnlineSelfDistiller:
    """One seed-local shared Adam update on each eligible eighth commit."""

    def __init__(self, model, outputs, device, seed):
        self.model, self.outputs, self.device = model, outputs, device
        self.optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
        self.replay = deque(maxlen=REPLAY_CAPACITY)
        self.rng = np.random.default_rng(seed)

    def record(self, frame, state, b, eligible, *, corrected=False):
        if eligible.any():
            self.replay.append((frame, state[0].clone(), torch.from_numpy(b.copy()),
                                torch.from_numpy(eligible.copy()), bool(corrected)))

    def ready(self, frame):
        return (frame + 1) % UPDATE_INTERVAL == 0 and len(self.replay) >= BATCH_SIZE

    def update(self):
        indices = select_replay_indices(self.rng, [item[-1] for item in self.replay])
        frames, states, targets, masks, corrected = zip(*(self.replay[i] for i in indices), strict=True)
        state, target, mask = (torch.stack(items).to(self.device) for items in (states, targets, masks))
        self.model.train()
        try:
            self.optimizer.zero_grad(set_to_none=True)
            logits, k_hat = self.outputs(self.model, state)
            loss = distillation_loss(logits, target, mask, k_hat)
            if not torch.isfinite(loss).item():
                raise RuntimeError('self-distillation loss is nonfinite')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), GRAD_CLIP, error_if_nonfinite=True)
            self.optimizer.step()
        finally:
            self.model.eval()
        return {'batch_frames': list(frames), 'corrected_batch_count': sum(corrected),
                'loss': float(loss.detach().item())}


def _configured(arm, method, cfg, workloads, pass_mask, tape, expected_hashes, *, profile=False):
    if method not in ARCHITECTURES or arm not in ('legacy', 'rf'):
        raise ValueError(f'unknown Milestone 2 treatment: {arm}, {method}')
    frames = len(workloads)
    if not frames or any(x is not None and len(x) != frames for x in (pass_mask, tape, expected_hashes)):
        raise ValueError('workloads, pass mask, tape and hashes must cover the same nonempty prefix')
    if (cfg.channel_backend != ('spaceagent' if arm == 'rf' else 'legacy')
            or (pass_mask is not None) != (arm == 'rf') or (arm == 'rf' and tape is not None)):
        raise ValueError('RF requires the frozen pass mask and legacy alone accepts a channel tape')
    online_legacy = arm == 'legacy' and method == ONLINE_SD
    accepted_v = PHYSICAL_SWEEP_VALUES if online_legacy and not profile else (BASE_V,)
    if (not isinstance(cfg.K_p, Real) or isinstance(cfg.K_p, bool) or cfg.K_p not in accepted_v
            or (cfg.I, cfg.J, cfg.objective_scaling_mode, cfg.Q_ref_phys, cfg.energy_weight_beta,
                cfg.old_bs_policy, cfg.resource_solver, cfg.paoi_ablation) != (
                    3, 10, 'physical', 12e6, 1., 'legacy', 'coupled', 'none')):
        raise ValueError('Milestone 2 requires the accepted 3x10 Path B configuration')
    cfg = deepcopy(cfg)
    cfg.sim_frames = frames
    cfg.online_training_enabled = online_legacy
    cfg.upper_objective_mode = 'true_dpp'
    cfg.coordinate_proposal_order = 'interleaved'
    cfg.delta_init = .5
    cfg.eval_budget = BUDGET
    cfg.include_baseline_candidates = cfg.audit_baseline_candidates = False
    cfg.search_pretrain_path = None
    setattr(cfg, TRAJECTORY_AUDIT_FIELD, TRAJECTORY_AUDIT_MIXED)
    return cfg


def _check_selection(agent, action, workload, where):
    search = action['search_record']
    audit = action['candidate_audit']
    path = search['candidate_path']
    used = search['used']
    if (not 1 <= used <= BUDGET or search['budget'] != BUDGET or search['search_limit'] != BUDGET
            or used != agent.scored_candidates or used != sum(search['evaluated_batches'])
            or used != len(path) or used != search['search_used']
            or len({np.asarray(item['b'], dtype=np.int8).tobytes() for item in path}) != used
            or any(search[key] for key in ('reserved_fallback', 'fallback_used', 'truncated',
                                           'duplicate_inputs', 'cache_hits', 'direct_used'))
            or audit['evaluated'] or audit['baseline_selected'] or search['fallback'] != audit
            or any(agent.limit_corrections.values()) or any(agent.limit_excess.values())):
        raise RuntimeError(f'invalid strict candidate ledger: {where}')
    b, local = action['b'], action['l']
    diagnostics = action['topk_diagnostics']
    eligible = np.asarray(diagnostics['eligible_sat_mask'], dtype=bool)
    mandatory = np.asarray(diagnostics['forced_sat_mask'], dtype=bool)
    offload = (local == 0) & (workload > 0)
    leo = offload & (b == 0)
    selected = b.tolist()
    if (not np.array_equal(local, local_decisions(agent.cfg, workload))
            or np.any((local != 0) & (b != 0))
            or np.any(leo & ~eligible) or np.any(mandatory & ~leo)
            or int(leo.sum()) != diagnostics['selected_k']
            or float(action['G1']) != min(item['active_score'] for item in path)
            or not any(item['b'] == selected and item['active_score'] == float(action['G1'])
                       for item in path)):
        raise RuntimeError(f'committed mask or active score differs from the legal search: {where}')
    return eligible, leo


def _play_trajectory(arm, seed, method, cfg, workloads, pass_mask, legacy_tape, *,
                     model, expected_hashes, profile, cache_enabled, device, outputs,
                     env_factory=make_env, policy_factory=Milestone2Agent):
    """Play one prefix. Explicit seams let CPU tests inject radio and actor fixtures."""
    set_seed(seed, use_cuda=device.type == 'cuda')
    env = env_factory(cfg, seed)
    model = deepcopy(model).to(device).eval().requires_grad_(cfg.online_training_enabled)
    agent = policy_factory(cfg, method, model, outputs, device, profile=profile,
                           cache_enabled=cache_enabled)
    learner = (OnlineSelfDistiller(model, outputs, device, seed)
               if cfg.online_training_enabled else None)
    initial_sha = current_sha = parameter_summary(agent)['hash']
    np.random.seed(seed)
    legacy_rng = np.random.get_state()
    rows = []
    with (timed_optimizers(agent) if profile else nullcontext()) as components:
        for frame, workload in enumerate(workloads):
            _sync(device)
            frame_start = time.perf_counter()
            where = (arm, seed, method, frame)
            if arm == 'legacy':
                np.random.set_state(legacy_rng)
            rates, inputs = prepare_inputs(env, workload, None if legacy_tape is None else legacy_tape[frame])
            if arm == 'legacy':
                legacy_rng = np.random.get_state()
            if hash_inputs(inputs) != inputs['exogenous_hash'] or (
                    expected_hashes is not None and inputs['exogenous_hash'] != expected_hashes[frame]):
                raise RuntimeError(f'exogenous input hash mismatch: {where}')
            if arm == 'rf':
                timestamp = datetime.fromisoformat(inputs['rf_timestamp'].replace('Z', '+00:00'))
                if (inputs['pass_available'] != bool(pass_mask[frame])
                        or inputs['reference_relay_tx_power_w'] != 10.
                        or timestamp != env._space_start + timedelta(seconds=frame * cfg.tau)):
                    raise RuntimeError(f'RF reference clock, relay power or pass mask differed: {where}')

            before = tuple(queue.copy() for queue in (env.Q_bs, env.Q_sat, env.E_BS))
            before_hash = state_summary(env)['hash']
            if rows and rows[-1]['after_state_hash'] != before_hash:
                raise RuntimeError(f'committed state chain changed between frames: {where}')
            if profile:
                components.update(bs_opt_ms=0., leo_opt_ms=0.)
            _sync(device)
            start = time.perf_counter()
            action = agent.select_action(env, workload, *rates, t=frame)
            _sync(device)
            decision_ms = (time.perf_counter() - start) * 1000.
            if env.frame_count != frame or state_summary(env)['hash'] != before_hash:
                raise RuntimeError(f'policy decision changed committed environment state: {where}')
            eligible, leo = _check_selection(agent, action, workload, where)

            old_sat_ledger = env.sat_ledger
            sat_plan = env.prepare_frame()
            env.step(action, workload)
            resource = physical_metrics(cfg, action, sat_plan, old_sat_ledger)
            score = score_replay(env, before, action)
            if any(resource['physical_violations'].values()) or any(resource['physical_raw_excess'].values()):
                raise RuntimeError(f'exact physical allocation limits exceeded: {where}: {resource}')
            if not score_replay_accepted(score) or score['active_score'] != action['G1']:
                raise RuntimeError(f'true DPP replay failed: {where}, error={score["true_dpp_abs_error"]}')
            after = env.Q_bs, env.Q_sat, env.E_BS
            cost = float(env.history['Cost'][-1])
            if (not all(np.isfinite(q).all() and np.all(q >= 0) for q in after)
                    or not np.isfinite(cost) or cost < 0
                    or not np.array_equal(after[2], np.maximum(
                        0., before[2] + resource['bs_node_energy_j'] - cfg.E_max_BS))):
                raise RuntimeError(f'invalid committed state, cost or energy ledger: {where}')
            validate_score(cfg, dict(score, cost_mean_seconds=cost), before, after, 'true_dpp', where)
            after_hash = state_summary(env)['hash']
            leo_by_bs = leo.sum(axis=1)
            agent.committed_leo_by_bs += leo_by_bs

            weight_before = current_sha
            update = None
            training_ms = 0.
            if learner is not None:
                corrected = action['search_record']['successful_moves'] > 0
                learner.record(frame, agent.state, action['b'], eligible, corrected=corrected)
                if learner.ready(frame):
                    _sync(device)
                    start = time.perf_counter()
                    update = learner.update()
                    current_sha = parameter_summary(agent)['hash']
                    _sync(device)
                    training_ms = (time.perf_counter() - start) * 1000.
            q_total = after[0] + after[1]
            updates = int(update is not None)
            row = {
                **inputs, **resource, **score, **action['topk_diagnostics'],
                'arm': arm, 'seed': seed, 'policy_seed': seed, 'method': method, 'frame': frame,
                'state_hash': before_hash, 'after_state_hash': after_hash,
                'compute_device': str(device), 'cost_mean_seconds': cost,
                'backlog_total_mbit': float(q_total.sum() / 1e6),
                'backlog_per_user_mbit': float(q_total.mean() / 1e6),
                'bs_backlog_mbit': float(after[0].sum() / 1e6),
                'sat_backlog_mbit': float(after[1].sum() / 1e6),
                'bs_virtual_queue_j': after[2].tolist(),
                'leo_users': int(leo_by_bs.sum()), 'leo_users_by_bs': leo_by_bs.tolist(),
                'local_users': int(action['l'].sum()), 'candidate_count': agent.scored_candidates,
                'decision_ms': decision_ms, 'scoring_ms': min(agent.scoring_seconds * 1000., decision_ms),
                'training_ms': training_ms, 'online_updates': updates, 'online_updates_shared': updates,
                'online_updates_by_bs': [0] * cfg.I, 'online_update_frame': bool(updates),
                'online_adaptation_enabled': learner is not None,
                'replay_size': len(learner.replay) if learner is not None else 0,
                'online_update': update, 'parameter_sha256_before': weight_before,
                'parameter_sha256_after': current_sha, 'delta_t_before': None, 'delta_t_after': None,
                'fallback_selected': False, 'fallback_winner': None, 'fallback_score_tie': False,
                'solver_rounding_corrections': agent.limit_corrections,
                'solver_rounding_max_raw_excess': agent.limit_excess,
                'candidate_audit': action['candidate_audit'], 'search_record': action['search_record'],
                'action': {name: action[name].tolist() for name in ('b', 'l', 'f_bs', 'f_sat')},
                'after': dict(zip(('Q_bs_bits', 'Q_sat_bits', 'E_BS_j'),
                                  (queue.tolist() for queue in after), strict=True)),
            }
            if profile:
                other_ms = decision_ms - agent.forward_ms - sum(components.values())
                if other_ms < 0.:
                    raise RuntimeError(f'profile components exceed decision time: {where}')
                row.update(components, dnn_forward_ms=agent.forward_ms, other_ms=other_ms)
            if frame == 0:
                row['initial_parameter_sha256'] = initial_sha
            if frame + 1 == len(workloads):
                final_sha = parameter_summary(agent)['hash']
                if final_sha != current_sha or (learner is None and final_sha != initial_sha):
                    raise RuntimeError(f'actor weights changed outside an authorized update: {where}')
                row['final_parameter_sha256'] = final_sha
            _sync(device)
            row['frame_elapsed_ms'] = (time.perf_counter() - frame_start) * 1000.
            rows.append(row)
    return rows


def run_trajectory(arm, seed, method, cfg, workloads, pass_mask=None, *,
                   legacy_tape=None, model, expected_hashes=None, profile=False, cache_enabled=True):
    """Return strict accepted-style rows for an already loaded matching-seed CPU actor."""
    cfg = _configured(arm, method, cfg, workloads, pass_mask, legacy_tape, expected_hashes,
                      profile=profile)
    if any(t.device.type != 'cpu' for t in (*model.parameters(), *model.buffers())):
        raise ValueError('benchmark must supply the loaded actor on CPU')
    assert_pinned_cuda(cfg)
    from core.models.v2_actors import actor_outputs

    torch.use_deterministic_algorithms(True)
    return _play_trajectory(
        arm, seed, method, cfg, workloads, pass_mask, legacy_tape, model=model,
        expected_hashes=expected_hashes, profile=profile, cache_enabled=cache_enabled,
        device=torch.device('cuda:0'), outputs=actor_outputs,
    )
