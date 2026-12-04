"""Search-mechanism ablation: budgeted A/B coordinate search and pure C climbing.

Production code is untouched.  All complete-action scores still come from
``LDAAgent._evaluate_joint_candidates`` (and therefore the project's coupled
resource optimizers and G1); this module only controls candidate generation and
charges every newly scored canonical joint action to a per-frame budget.
"""
from __future__ import annotations

import copy
import hashlib
import time

import numpy as np
import torch

from core.agents.baselines import HeuristicAgent
from core.agents.lda_agent import LDAAgent
from core.agents.heuristic_actions import baseline_actions
from core.env import SAGINEnvironment
from core.models.dnn_model import get_input_vector
from core.models.tcopq import check_local_feasibility, generate_candidates
from utils.reproducibility import set_seed

TOL = 1e-12


def array_hash(array):
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def canonical_b(b, local):
    """Local offloading bits are physically meaningless and must stay zero."""
    return np.where(np.asarray(local) == 0, np.asarray(b, dtype=int), 0).astype(int)


def local_decisions(cfg, workload):
    return check_local_feasibility(
        workload, np.ones((cfg.I, cfg.J)) * cfg.f_max_UE, cfg)


def tcopq_cap(local):
    return 1 + 2 * int(np.sum(np.asarray(local) == 0))


def coin_candidates(local, rng):
    """B: independent fair coins on non-local bits, deduplicated per BS."""
    local = np.asarray(local, dtype=int)
    valid = np.flatnonzero(local.ravel() == 0)
    cap = tcopq_cap(local)
    seen, candidates = set(), []
    for _ in range(cap):
        b = np.zeros(local.size, dtype=int)
        if len(valid):
            b[valid] = rng.integers(0, 2, size=len(valid), dtype=np.int8)
        b = b.reshape(local.shape)
        key = tuple(b.ravel())
        if key not in seen:
            seen.add(key)
            candidates.append((local, b.copy()))
    if not candidates:
        candidates.append((local, np.zeros_like(local)))
    return candidates


def enumerate_valid_actions(local, max_bits=12):
    local = np.asarray(local, dtype=int)
    valid = np.flatnonzero(local.ravel() == 0)
    if len(valid) > max_bits:
        raise ValueError(f'oracle needs {len(valid)} bits; limit is {max_bits}')
    actions = np.zeros((1 << len(valid), local.size), dtype=int)
    if len(valid):
        codes = np.arange(1 << len(valid), dtype=np.uint64)
        bits = ((codes[:, None] >> np.arange(len(valid), dtype=np.uint64)[None, :])
                & 1).astype(int)
        actions[:, valid] = bits
    return actions.reshape((len(actions),) + local.shape)


def parameter_summary(agent):
    if not hasattr(agent, 'actors'):
        return None
    digest = hashlib.sha256()
    count, total, squares = 0, 0.0, 0.0
    for parameter in agent.actors.parameters():
        value = parameter.detach().cpu().numpy()
        digest.update(value.tobytes())
        count += value.size
        total += float(value.sum())
        squares += float(np.square(value).sum())
    return {'parameter_count': int(count), 'hash': digest.hexdigest(),
            'mean': total / max(count, 1), 'rms': (squares / max(count, 1)) ** 0.5}


def _sync(device):
    if getattr(device, 'type', '') == 'cuda':
        torch.cuda.synchronize()


class EvaluationBudgetExceeded(RuntimeError):
    pass


class SearchBudgetMixin:
    """Charge only newly scored canonical joint actions; cache hits are free."""

    def _begin_frame(self, budget):
        if budget < 1:
            raise ValueError('evaluation budget must be at least 1')
        self.budget = int(budget)
        self.used = 0
        self.reserved = min(2, max(0, self.budget - 1))
        self.search_limit = self.budget - self.reserved
        self.cache_hits = self.duplicate_inputs = self.truncated = 0
        self.phase_used = {}
        self.events = []
        self._decision_started = time.perf_counter()
        self._best_G1 = None

    def _remaining(self, phase='search'):
        limit = self.search_limit if phase == 'search' else self.budget
        return max(0, limit - self.used)

    def _candidate_key(self, b, local):
        return canonical_b(b, local).astype(np.int8).tobytes()

    def _evaluate_joint_candidates(self, env, L_t, R_bs, R_sat, T_prop, l_mat,
                                   b_candidates, solution_cache=None,
                                   phase='search'):
        if solution_cache is None:
            solution_cache = {}
        unseen, pending = [], set()
        hits = duplicates = 0
        for b in b_candidates:
            key = self._candidate_key(b, l_mat)
            if key in solution_cache:
                hits += 1
            elif key in pending:
                duplicates += 1
            else:
                pending.add(key)
                unseen.append(canonical_b(b, l_mat))
        room = self._remaining(phase)
        cut = max(0, len(unseen) - room)
        to_eval = unseen[:room]
        self.cache_hits += hits
        self.duplicate_inputs += duplicates
        self.truncated += cut
        if to_eval:
            before = set(solution_cache)
            super()._evaluate_joint_candidates(
                env, L_t, R_bs, R_sat, T_prop, l_mat, to_eval,
                solution_cache=solution_cache)
            added = len(set(solution_cache) - before)
            if added != len(to_eval):
                raise RuntimeError('budget ledger and scorer disagree')
            self.used += added
            self.phase_used[phase] = self.phase_used.get(phase, 0) + added
            batch_best = min(s['G1'] for s in solution_cache.values())
            self._best_G1 = (float(batch_best) if self._best_G1 is None
                             else min(self._best_G1, float(batch_best)))
        best = None
        for b in b_candidates:
            solution = solution_cache.get(self._candidate_key(b, l_mat))
            if solution is not None and (best is None or solution['G1'] < best['G1']):
                best = solution
        if best is None:
            raise EvaluationBudgetExceeded(
                f'no cached or affordable candidate in phase {phase}')
        if self._best_G1 is None and solution_cache:
            self._best_G1 = float(min(
                s['G1'] for s in solution_cache.values()))
        # One timestamp per completed scoring batch: the ledger never
        # interpolates a time or a score inside the batch above.
        self.events.append({
            'phase': phase, 'requested': len(b_candidates),
            'new': len(to_eval), 'cache_hits': hits,
            'duplicate_inputs': duplicates, 'truncated': cut,
            'used_after': self.used, 'best_after': self._best_G1,
            'seconds': time.perf_counter() - self._decision_started,
            'scored': bool(to_eval),
        })
        return best

    def _coordinate_search(self, env, L_t, R_bs, R_sat, T_prop, l_mat,
                           bs_candidates):
        current_b = np.array([candidates[0][1] for candidates in bs_candidates])
        best, cache, stop = None, {}, 'max_rounds'
        initial_G1, rounds = None, 0
        for _ in range(self.cfg.coordinate_search_rounds):
            if self._remaining('search') <= 0:
                stop = 'budget'
                break
            proposals = self._configured_coordinate_proposals(
                current_b, bs_candidates)
            rounds += 1
            round_best = self._evaluate_joint_candidates(
                env, L_t, R_bs, R_sat, T_prop, l_mat, proposals,
                solution_cache=cache, phase='search')
            if initial_G1 is None:
                initial_G1 = cache[self._candidate_key(current_b, l_mat)]['G1']
            if best is not None and round_best['G1'] >= best['G1'] - TOL:
                stop = 'no_strict_improvement'
                break
            best = round_best
            current_b = best['b'].copy()
            if self._remaining('search') <= 0:
                stop = 'budget'
                break
        return best, cache, {'stop_reason': stop, 'rounds': rounds,
                             'initial_G1': initial_G1}

    def _apply_fallback(self, env, L_t, R_bs, R_sat, T_prop, l_mat, cache, best):
        if best is None:
            raise EvaluationBudgetExceeded('fallback requires an incumbent')
        cob, mtd = baseline_actions(l_mat, L_t, R_sat)
        solutions = {}
        for name, b in (('COB', canonical_b(cob, l_mat)),
                        ('MTD', canonical_b(mtd, l_mat))):
            if self._candidate_key(b, l_mat) not in cache and \
                    self._remaining('fallback') <= 0:
                break
            solutions[name] = self._evaluate_joint_candidates(
                env, L_t, R_bs, R_sat, T_prop, l_mat, [b],
                solution_cache=cache, phase='fallback')
        original = float(best['G1'])
        fallback_best = min(solutions.values(), key=lambda s: s['G1']) \
            if solutions else None
        selected = (bool(getattr(self.cfg, 'include_baseline_candidates', True))
                    and fallback_best is not None
                    and original - fallback_best['G1'] > TOL)
        audit = {
            'original_G1': original,
            'COB_G1': float(solutions['COB']['G1']) if 'COB' in solutions else None,
            'MTD_G1': float(solutions['MTD']['G1']) if 'MTD' in solutions else None,
            'baseline_improvement': (original - fallback_best['G1']
                                     if fallback_best is not None else None),
            'baseline_selected': selected,
            'evaluated': sorted(solutions),
        }
        return (fallback_best if selected else best), audit

    def _finish_action(self, action, L_t, prob_b, timing, extra, cache):
        self._attach_debug_info(action, L_t, prob_b)
        action['search_record'] = {
            'budget': self.budget, 'used': self.used,
            'reserved_fallback': self.reserved,
            'search_limit': self.search_limit,
            'search_used': self.phase_used.get('search', 0),
            'fallback_used': self.phase_used.get('fallback', 0),
            'climb_used': self.phase_used.get('climb', 0),
            'cache_hits': self.cache_hits,
            'duplicate_inputs': self.duplicate_inputs,
            'truncated': self.truncated, 'events': self.events,
            'timing_seconds': timing, **extra,
        }
        return action


class AAgent(SearchBudgetMixin, LDAAgent):
    """A: DNN probabilities -> TCOPQ -> coordinate search -> G1 + COB/MTD."""

    uses_dnn = True

    def __init__(self, cfg):
        super().__init__(cfg)
        path = getattr(cfg, 'search_pretrain_path', None)
        if path:
            state_dicts = torch.load(path, map_location='cpu', weights_only=True)
            if len(state_dicts) != cfg.I:
                raise ValueError('pretrained actor count mismatch')
            for actor, state_dict in zip(self.actors, state_dicts):
                actor.load_state_dict(state_dict)
        self.parameter_summary = parameter_summary(self)

    def _dnn_probabilities(self, env, L_t, R_bs, R_sat, T_prop):
        state = get_input_vector(
            L_t, env.Q_bs, env.Q_sat, env.E_BS, env.T_BS_left_prev,
            R_bs, R_sat, T_prop=T_prop, tau=self.cfg.tau)
        prob = np.zeros((self.cfg.I, self.cfg.J))
        for i in range(self.cfg.I):
            self.actors[i].eval()
            with torch.no_grad():
                logits = self.actors[i](state[i].unsqueeze(0).to(self.device))
                prob[i] = torch.sigmoid(logits).cpu().numpy().flatten()
        return state, prob

    def select_action(self, env, L_t, R_bs, R_sat, T_prop, t=0):
        self._begin_frame(getattr(self.cfg, 'eval_budget', 32))
        _sync(self.device)
        started = time.perf_counter()
        self._decision_started = started
        env.prepare_frame()
        l_mat = local_decisions(self.cfg, L_t)
        _sync(self.device)
        after_state = time.perf_counter()
        state, prob = self._dnn_probabilities(env, L_t, R_bs, R_sat, T_prop)
        _sync(self.device)
        after_network = time.perf_counter()
        candidates = [generate_candidates(prob[i], self.delta_t, l_mat[i])
                      for i in range(self.cfg.I)]
        after_candidates = time.perf_counter()
        best, cache, meta = self._coordinate_search(
            env, L_t, R_bs, R_sat, T_prop, l_mat, candidates)
        best, audit = self._apply_fallback(
            env, L_t, R_bs, R_sat, T_prop, l_mat, cache, best)
        _sync(self.device)
        after_scoring = time.perf_counter()
        if getattr(self.cfg, 'online_training_enabled', True):
            self.store_experience(state, best['b'], l_mat == 0)
        timing = {'state': after_state - started,
                  'network': after_network - after_state,
                  'candidates': after_candidates - after_network,
                  'scoring': after_scoring - after_candidates,
                  'total': after_scoring - started}
        counts = [len(c) for c in candidates]
        n_valid = [int(np.sum(l_mat[i] == 0)) for i in range(self.cfg.I)]
        extra = {'candidate_counts': counts, 'candidate_caps': [
            1 + 2 * n for n in n_valid], 'valid_bits_per_bs': n_valid,
            'raw_candidates': sum(counts),
            'initial_G1': float(meta['initial_G1']), 'rounds': meta['rounds'],
            'stop_reason': meta['stop_reason'], 'fallback': audit}
        best['candidate_audit'] = audit
        return self._finish_action(best, L_t, prob, timing, extra, cache)


class BAgent(SearchBudgetMixin, HeuristicAgent):
    """B: no DNN; independent fair coins replace TCOPQ candidates."""

    uses_dnn = False

    def select_action(self, env, L_t, R_bs, R_sat, T_prop, t=0):
        self._begin_frame(getattr(self.cfg, 'eval_budget', 32))
        started = time.perf_counter()
        self._decision_started = started
        env.prepare_frame()
        l_mat = local_decisions(self.cfg, L_t)
        after_state = time.perf_counter()
        base = int(getattr(self.cfg, 'search_seed', 202405))
        candidates, caps = [], []
        for i in range(self.cfg.I):
            rng = np.random.default_rng([base, int(t), i])
            candidates.append(coin_candidates(l_mat[i], rng))
            caps.append(tcopq_cap(l_mat[i]))
        after_candidates = time.perf_counter()
        best, cache, meta = self._coordinate_search(
            env, L_t, R_bs, R_sat, T_prop, l_mat, candidates)
        best, audit = self._apply_fallback(
            env, L_t, R_bs, R_sat, T_prop, l_mat, cache, best)
        after_scoring = time.perf_counter()
        counts = [len(c) for c in candidates]
        spaces = [2 ** int(np.sum(l_mat[i] == 0)) for i in range(self.cfg.I)]
        timing = {'state': after_state - started, 'network': 0.0,
                  'candidates': after_candidates - after_state,
                  'scoring': after_scoring - after_candidates,
                  'total': after_scoring - started}
        extra = {'candidate_counts': counts, 'candidate_caps': caps,
                 'full_assignment_spaces': spaces,
                 'coverage': [c / s for c, s in zip(counts, spaces)],
                 'raw_candidates': sum(caps),
                 'initial_G1': float(meta['initial_G1']), 'rounds': meta['rounds'],
                 'stop_reason': meta['stop_reason'], 'fallback': audit}
        best['candidate_audit'] = audit
        return self._finish_action(best, L_t, np.asarray(best['b']), timing,
                                   extra, cache)


class CAgent(SearchBudgetMixin, HeuristicAgent):
    """C: non-local all-BS start, fixed local bits, first-improvement 1-bit climb."""

    uses_dnn = False

    def select_action(self, env, L_t, R_bs, R_sat, T_prop, t=0):
        self._begin_frame(getattr(self.cfg, 'eval_budget', 32))
        started = time.perf_counter()
        self._decision_started = started
        env.prepare_frame()
        l_mat = local_decisions(self.cfg, L_t)
        after_state = time.perf_counter()
        b = canonical_b(np.ones((self.cfg.I, self.cfg.J), dtype=int), l_mat)
        cache, proposals, accepted, moves = {}, 0, 0, []
        try:
            incumbent = self._evaluate_joint_candidates(
                env, L_t, R_bs, R_sat, T_prop, l_mat, [b],
                solution_cache=cache, phase='climb')
            stop, passes = 'max_passes', 0
            max_passes = int(getattr(self.cfg, 'climb_max_passes', 8))
            for _ in range(max_passes):
                passes += 1
                improved = False
                for i in range(self.cfg.I):
                    for j in range(self.cfg.J):
                        if l_mat[i, j] == 1:
                            continue
                        candidate = incumbent['b'].copy()
                        candidate[i, j] = 1 - candidate[i, j]
                        proposals += 1
                        trial = self._evaluate_joint_candidates(
                            env, L_t, R_bs, R_sat, T_prop, l_mat, [candidate],
                            solution_cache=cache, phase='climb')
                        strict = trial['G1'] < incumbent['G1'] - TOL
                        moves.append({'b': candidate.tolist(),
                                      'incumbent_b': incumbent['b'].tolist(),
                                      'G1': float(trial['G1']),
                                      'incumbent_G1': float(incumbent['G1']),
                                      'accepted': bool(strict)})
                        if strict:
                            incumbent, improved, accepted = trial, True, accepted + 1
                if not improved:
                    stop = 'local_optimum'
                    break
            else:
                stop = 'max_passes'
        except EvaluationBudgetExceeded:
            stop = 'budget'
            if 'incumbent' not in locals():
                raise
        after_scoring = time.perf_counter()
        timing = {'state': after_state - started, 'network': 0.0,
                  'candidates': 0.0, 'scoring': after_scoring - after_state,
                  'total': after_scoring - started}
        extra = {'candidate_counts': [proposals + 1],
                 'candidate_caps': [1 + int(np.sum(l_mat == 0))],
                 'initial_b': b.tolist(), 'moves': moves,
                 'passes': passes if 'passes' in locals() else 0,
                 'accepted_single_bit_moves': accepted, 'stop_reason': stop,
                 'initial_G1': float(cache[self._candidate_key(b, l_mat)]['G1']),
                 'fallback': None}
        return self._finish_action(incumbent, L_t, np.asarray(incumbent['b']),
                                   timing, extra, cache)


class OracleScorer:
    """Post-decision exhaustive scorer with an isolated cache and clock."""

    def __init__(self, cfg):
        self.evaluator = HeuristicAgent(cfg)

    def score(self, env, L_t, R_bs, R_sat, T_prop, l_mat, max_bits=12):
        actions = enumerate_valid_actions(l_mat, max_bits=max_bits)
        started = time.perf_counter()
        cache = {}
        self.evaluator._evaluate_joint_candidates(
            env, L_t, R_bs, R_sat, T_prop, l_mat, actions,
            solution_cache=cache)
        seconds = time.perf_counter() - started
        best = min(cache.values(), key=lambda solution: solution['G1'])
        return {'best_G1': float(best['G1']), 'actions': len(actions),
                'seconds': seconds, 'cache_size': len(cache),
                'action': best['b'].copy()}


def pretrain_a(base_cfg, frames, environment_seed, policy_seed):
    """Train A on an independent environment/workload stream (no eval oracle)."""
    cfg = copy.deepcopy(base_cfg)
    cfg.online_training_enabled = True
    cfg.search_pretrain_path = None
    cfg.sim_frames = frames
    torch.set_num_threads(1)
    set_seed(policy_seed, use_cuda=False)
    saved_np = np.random.get_state()
    np.random.seed(environment_seed)
    env = SAGINEnvironment(cfg)
    np.random.set_state(saved_np)
    agent = AAgent(cfg)
    initial = parameter_summary(agent)
    rng = np.random.RandomState((environment_seed + 1000003) % (2 ** 32))
    started = time.perf_counter()
    channel_hash = hashlib.sha256()
    np.random.seed(environment_seed)
    for t in range(frames):
        R_bs, R_sat, T_prop = env.generate_channel_states()
        for value in (R_bs, R_sat, T_prop):
            channel_hash.update(array_hash(value).encode())
        L_t = np.maximum(0.0, cfg.L_mean + rng.normal(
            0.0, cfg.L_std, (cfg.I, cfg.J)))
        action = agent.select_action(env, L_t, R_bs, R_sat, T_prop, t=t)
        env.step(action, L_t)
        agent.train(t)
    seconds = time.perf_counter() - started
    return {
        'state_dicts': [actor.state_dict() for actor in agent.actors],
        'initial': initial, 'final': parameter_summary(agent),
        'gradient_updates': int(sum(len(x) for x in agent.loss_history_per_bs)),
        'loss_history': [(int(f), float(v)) for f, v in agent.loss_history],
        'seconds': seconds, 'frames': frames,
        'environment_seed': environment_seed, 'policy_seed': policy_seed,
        'channel_hash': channel_hash.hexdigest(),
    }
