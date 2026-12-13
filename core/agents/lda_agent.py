# core/agents/lda_agent.py

import numpy as np
import torch
import torch.optim as optim
import random
from collections import deque
from itertools import chain, zip_longest

from core.models.dnn_model import OffloadingActor, get_input_vector, FocalLoss
from core.optimizers.bs_optimizer import BS_Optimizer
from core.optimizers.leo_optimizer import LEO_Optimizer
from core.models.tcopq import (
    generate_candidates, generate_exhaustive_candidates,
    check_local_feasibility,
)
from utils.physics_validator import validate_sat_time_constraint
from utils.objective import objective_coefficients
from utils.lyapunov import drift_decomposition, lyapunov_drift_from_states
from core.optimizers.coupled import node_metrics
from core.agents.heuristic_actions import baseline_actions
from utils.old_bs import (
    joint_dpp_frequency_candidates,
    old_bs_service,
    old_bs_service_at_frequency,
)


def resolve_dnn_device(device_spec='auto'):
    """Resolve the requested DNN device without silently ignoring CUDA errors."""
    requested = str(device_spec or 'auto').strip().lower()
    if requested == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if requested == 'cpu':
        return torch.device('cpu')
    if requested == 'cuda' or requested.startswith('cuda:'):
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"DNN device {requested!r} was requested, but CUDA is unavailable"
            )
        device = torch.device(requested)
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise RuntimeError(
                f"DNN device {requested!r} does not exist; "
                f"found {torch.cuda.device_count()} CUDA device(s)"
            )
        return device
    raise ValueError(
        "dnn_device/LDA_DEVICE must be one of: auto, cpu, cuda, cuda:N"
    )


class LDAAgent:
    """
    LDA 算法的智能体
    专职负责：观测环境状态 -> DNN 推理 -> 生成策略候选 -> 寻找最优解 -> 收集经验并自我训练
    """

    # Declares that this agent owns a DNN and therefore legitimately needs the
    # CUDA runtime.  Heuristic baselines set this to False so the sweep can keep
    # them off the GPU entirely (see utils.reproducibility.set_seed).
    uses_dnn = True

    def __init__(self, cfg):
        self.cfg = cfg
        self.device = resolve_dnn_device(getattr(cfg, 'dnn_device', 'auto'))

        self.actors = torch.nn.ModuleList([
            OffloadingActor(cfg.J, num_bs=cfg.I,
                            hidden_dim=cfg.hidden_dim) for _ in range(cfg.I)
        ]).to(self.device)
        self.bs_opt = BS_Optimizer(cfg)
        self.leo_opt = LEO_Optimizer(cfg)
        self._configure_paoi_ablation()

        self.optimizers = [optim.Adam(actor.parameters(), lr=self.cfg.lr) for actor in self.actors]
        self.criterion = FocalLoss(alpha=self.cfg.focal_alpha, gamma=self.cfg.focal_gamma)

        self.memories = [deque(maxlen=self.cfg.memory_capacity) for _ in range(cfg.I)]

        self.batch_size = self.cfg.batch_size
        self.train_interval = self.cfg.train_interval

        self.delta_t = self.cfg.delta_init
        self.delta_min = self.cfg.delta_min
        self.delta_max = self.cfg.delta_max
        self.loss_ema = None
        self.loss_ema_slow = None
        self.loss_history = []
        self.loss_history_per_bs = [[] for _ in range(cfg.I)]
        print(f"[DNN] device={self.device}", flush=True)

    def select_action(self, env, L_t, R_bs, R_sat, T_prop, t=0):
        I, J = self.cfg.I, self.cfg.J
        # The old-satellite plan is needed by G1 but is constant across all
        # current candidates, so it is prepared without entering DNN state.
        env.prepare_frame()
        f_local = np.ones((I, J)) * self.cfg.f_max_UE
        l_decisions = check_local_feasibility(L_t, f_local, self.cfg)
        if getattr(self.cfg, 'channel_backend', 'legacy') == 'spaceagent':
            R_bs, R_sat, T_prop = self._resolve_platform_rates(
                env, L_t, R_bs, R_sat, T_prop)
            self._available_action(env, l_decisions, np.ones((I, J)), L_t, R_bs, R_sat, T_prop)
        state_tensor = get_input_vector(
            L_t, env.Q_bs, env.Q_sat, env.E_BS,
            env.T_BS_left_prev, R_bs, R_sat,
            T_prop=T_prop, tau=self.cfg.tau,
        )

        prob_b = np.zeros((I, J))
        for i in range(I):
            self.actors[i].eval()
            with torch.no_grad():
                actor_state = state_tensor[i].unsqueeze(0).to(self.device)
                logits_i = self.actors[i](actor_state)
                prob_i = torch.sigmoid(logits_i)
                prob_b[i] = prob_i.cpu().numpy().flatten()

        bs_candidates = []
        for i in range(I):
            candidate_mode = getattr(self.cfg, 'candidate_mode', 'tcopq')
            if candidate_mode == 'tcopq':
                cands_i = generate_candidates(
                    prob_b[i], self.delta_t, l_decisions[i])
            elif candidate_mode == 'exhaustive_per_bs':
                cands_i = generate_exhaustive_candidates(
                    l_decisions[i], max_bits=getattr(
                        self.cfg, 'max_exhaustive_candidate_bits', 12))
            else:
                raise ValueError(
                    'candidate_mode must be tcopq or exhaustive_per_bs, got '
                    f'{candidate_mode!r}'
                )
            bs_candidates.append(cands_i)

        if any(not candidates for candidates in bs_candidates):
            raise RuntimeError("generate_candidates returned zero candidates")

        # Bounded coordinate search: every BS gets to expose all of its local
        # candidates even when another BS has only a single candidate.
        current_b = np.array([candidates[0][1] for candidates in bs_candidates])
        best_sol = None
        # Coordinate rounds revisit many complete joint actions.  The
        # environment state is immutable throughout select_action, so an
        # action has exactly the same allocation and score every time it is
        # encountered in this frame.
        solution_cache = {}
        for _ in range(self.cfg.coordinate_search_rounds):
            joint_candidates = self._configured_coordinate_proposals(
                current_b, bs_candidates)
            round_best = self._evaluate_joint_candidates(
                env, L_t, R_bs, R_sat, T_prop, l_decisions,
                joint_candidates, solution_cache=solution_cache)
            if best_sol is not None and round_best['G1'] >= best_sol['G1'] - 1e-12:
                break
            best_sol = round_best
            current_b = best_sol['b'].copy()

        if self.cfg.include_baseline_candidates or self.cfg.audit_baseline_candidates:
            original_score = best_sol['G1']
            baseline_solutions = [self._evaluate_joint_candidates(
                env, L_t, R_bs, R_sat, T_prop, l_decisions, [b],
                solution_cache=solution_cache)
                for b in baseline_actions(l_decisions, L_t, R_sat)]
            baseline_best = min(baseline_solutions, key=lambda sol: sol['G1'])
            improvement = original_score - baseline_best['G1']
            selected = self.cfg.include_baseline_candidates and improvement > 1e-12
            if selected:
                best_sol = baseline_best
            best_sol['candidate_audit'] = {
                'original_G1': float(original_score),
                'COB_G1': float(baseline_solutions[0]['G1']),
                'MTD_G1': float(baseline_solutions[1]['G1']),
                'baseline_improvement': float(improvement),
                'baseline_selected': bool(selected),
            }
        best_action_b = best_sol['b']

        # [DEBUG] 观察三项量级
        objective_log_interval = max(1, int(getattr(
            self.cfg, 'objective_log_interval', 500)))
        if t % objective_log_interval == 0:
            terms = best_sol['details']['objective_terms']
            print(f"[G1 Debug @ Fr {t}]")
            print(f"  Raw: term_q={terms['queue_raw']:12.4e} | "
                  f"term_p={terms['paoi_raw']:12.4f} | term_e={terms['energy_raw']:12.4f}")
            print(f"  Weighted: Q={terms['queue_weighted']:8.4f} | "
                  f"PAoI={terms['paoi_weighted']:8.4f} | E={terms['energy_weighted']:8.4f}")

        if getattr(self.cfg, 'online_training_enabled', True):
            self.store_experience(state_tensor, best_action_b, l_decisions == 0)

        agent_log_interval = max(1, int(getattr(
            self.cfg, 'agent_log_interval', 200)))
        if t % agent_log_interval == 0:
            loss_str = f", loss_ema={self.loss_ema:.4f}" if self.loss_ema is not None else ""
            print(f"[Frame {t:04d}] delta_t={self.delta_t:.4f}{loss_str}")

        self._attach_debug_info(best_sol, L_t, prob_b)
        return best_sol

    def _configured_coordinate_proposals(self, current_b, bs_candidates):
        order = getattr(self.cfg, 'coordinate_proposal_order', 'sequential')
        if order == 'sequential':
            return self._coordinate_proposals(current_b, bs_candidates)
        return self._coordinate_proposals(current_b, bs_candidates, order=order)

    @staticmethod
    def _coordinate_proposals(current_b, bs_candidates, order='sequential'):
        """Start at the incumbent and visit each unique one-station change."""
        def alternatives(i, candidates):
            seen = {tuple(current_b[i].ravel())}
            for _, b_i in candidates:
                proposal = current_b.copy()
                proposal[i] = b_i
                key = tuple(proposal[i].ravel())
                if key not in seen:
                    seen.add(key)
                    yield proposal

        per_station = [alternatives(i, candidates)
                       for i, candidates in enumerate(bs_candidates)]
        if order == 'sequential':
            replacements = chain.from_iterable(per_station)
        elif order == 'interleaved':
            replacements = (proposal for batch in zip_longest(*per_station)
                            for proposal in batch if proposal is not None)
        else:
            raise ValueError(f'invalid coordinate_proposal_order: {order!r}')
        return [current_b.copy(), *replacements]

    def _resolve_platform_rates(self, env, workload, R_bs, R_sat, T_prop):
        """Finalize the platform budget against this frame's actual tasks.

        Callers that pass the generated reference (normal entry) see the
        finalized budget.  Explicitly supplied rates remain untouched so
        unit-level routing checks keep their injected links.
        """
        if getattr(self.cfg, 'channel_backend', 'legacy') != 'spaceagent':
            return R_bs, R_sat, T_prop
        env.finalize_platform_budget(workload)
        if env.platform_rates_match(R_bs, R_sat, T_prop):
            return env.current_platform_rates
        return R_bs, R_sat, T_prop

    @staticmethod
    def _available_action(env, local, action, workload, R_bs, R_sat, T_prop):
        required = (local == 0) & (workload > 0)
        bs_ok, sat_ok = env.platform_route_feasibility(workload, R_bs, R_sat, T_prop)
        if np.any(required & ~bs_ok & ~sat_ok):
            raise ValueError('nonlocal task has no available offload link within frame')
        return np.where(required & ~bs_ok, 0,
                        np.where(required & ~sat_ok, 1, action))

    def _configure_paoi_ablation(self):
        mode = self.cfg.paoi_ablation
        if mode not in ('none', 'upper', 'lower', 'both'):
            raise ValueError('paoi_ablation must be none, upper, lower, or both')
        self.upper_paoi_enabled = mode not in ('upper', 'both')
        if mode in ('lower', 'both'):
            self.bs_opt.paoi_weight = self.leo_opt.paoi_weight = 0.0

    def _evaluate_joint_candidates(self, env, L_t, R_bs, R_sat, T_prop,
                                   l_mat, b_candidates, solution_cache=None):
        """Allocate resources for a bounded set of complete system actions."""
        I, J = self.cfg.I, self.cfg.J
        if getattr(self.cfg, 'channel_backend', 'legacy') == 'spaceagent':
            b_candidates = [self._available_action(env, l_mat, b, L_t, R_bs, R_sat, T_prop)
                            for b in b_candidates]
        if solution_cache is None:
            solution_cache = {}

        def candidate_key(b_mat):
            return np.asarray(b_mat, dtype=np.int8).tobytes()

        # Keep first-seen order so ties are resolved exactly as before, while
        # skipping actions already scored in an earlier coordinate round.
        unseen_candidates = []
        pending_keys = set()
        for b_mat in b_candidates:
            key = candidate_key(b_mat)
            if key not in solution_cache and key not in pending_keys:
                pending_keys.add(key)
                unseen_candidates.append(b_mat)

        K = len(unseen_candidates)
        N = I * J
        l_all = np.zeros((K, I, J), dtype=int)
        b_all = np.zeros((K, I, J), dtype=int)
        L_to_bs_stack = np.zeros((K, N))
        T_tran_bs_stack = np.zeros((K, N))
        L_to_sat_stack = np.zeros((K, N))
        T_avail_sat_stack = np.zeros((K, N))
        mask_bs_list, mask_sat_list = [], []

        sat_model = getattr(self.cfg, 'sat_resource_model', 'multi_sat_ledger')
        sat_occupied = float(getattr(env, 'T_Sat_left_prev', 0.0)) if sat_model == 'single_sat_shared' else 0.0

        for k, b_mat in enumerate(unseen_candidates):
            l_all[k] = l_mat
            b_all[k] = b_mat

            mask_bs = (l_mat == 0) & (b_mat == 1)
            mask_sat = (l_mat == 0) & (b_mat == 0)
            mask_bs_list.append(mask_bs)
            mask_sat_list.append(mask_sat)

            L_to_bs = np.where(mask_bs, L_t, 0.0)
            L_to_bs_stack[k] = L_to_bs.ravel()

            T_tran_bs = np.where(
                mask_bs, env.platform_bs_transmission_time(L_to_bs, R_bs), 0.0)
            T_tran_bs_stack[k] = T_tran_bs.ravel()

            L_to_sat = np.where(mask_sat, L_t, 0.0)
            L_to_sat_stack[k] = L_to_sat.ravel()

            T_tran_sat = np.divide(L_to_sat, R_sat, out=np.zeros_like(L_to_sat, dtype=float),
                                   where=mask_sat & (R_sat > 0))
            T_avail_sat_raw = self.cfg.tau - T_tran_sat - T_prop
            validate_sat_time_constraint(T_avail_sat_raw, mask_sat, T_prop, T_tran_sat)
            if sat_model == 'single_sat_shared':
                T_avail_sat_eff = self.cfg.tau - np.maximum(T_tran_sat + T_prop, sat_occupied)
                T_avail_sat_stack[k] = np.maximum(0.0, T_avail_sat_eff).ravel()
            else:
                T_avail_sat_stack[k] = np.maximum(0, T_avail_sat_raw).ravel()

        # ---- Phase 2: 批量优化 (所有候选一次求解) ----
        old_bs_plans = [None] * K
        if K:
            if self.cfg.old_bs_policy == 'joint_dpp':
                f_bs_all = np.zeros((K, N))
                for k in range(K):
                    f_bs, old_bs_plans[k] = (
                        self._optimize_joint_dpp_bs_candidate(
                            env,
                            L_to_bs_stack[k].reshape(I, J),
                            T_tran_bs_stack[k].reshape(I, J),
                        )
                    )
                    f_bs_all[k] = f_bs.ravel()
            else:
                shared_old_plan = getattr(env, 'current_old_bs_plan', None)
                if shared_old_plan is not None:
                    old_bs_plans = [shared_old_plan] * K
                    old_left_per_bs = np.sum(
                        env.L_BS_left_prev_vec
                        - shared_old_plan['processed'], axis=1)
                else:
                    old_left_per_bs = None
                f_bs_all = self.bs_opt.optimize_multi_candidate(
                    L_to_bs_stack, env.Q_bs.ravel(), env.E_BS,
                    T_tran_bs_stack, env.T_BS_left_prev,
                    old_left_per_bs=old_left_per_bs)           # (K, N)

            if sat_model == 'single_sat_shared':
                f_sat_all = self.leo_opt.optimize_multi_candidate(
                    L_to_sat_stack, env.Q_sat.ravel(), T_avail_sat_stack,
                    energy_limit=float(getattr(env, 'current_sat_energy_limit', self.cfg.E_max_Sat)),
                    old_left=float(getattr(env, 'current_sat_old_left', 0.0)),
                )
            else:
                f_sat_all = self.leo_opt.optimize_multi_candidate(
                    L_to_sat_stack, env.Q_sat.ravel(),
                    T_avail_sat_stack)                              # (K, N)

        # ---- Phase 3: 逐候选计算 G1 ----
        f_local = np.ones((I, J)) * self.cfg.f_max_UE
        for k in range(K):
            l_mat = l_all[k]
            b_mat = b_all[k]
            mask_bs = mask_bs_list[k]
            mask_sat = mask_sat_list[k]
            f_bs = f_bs_all[k].reshape(I, J)
            f_sat = f_sat_all[k].reshape(I, J)
            T_tran_bs = T_tran_bs_stack[k].reshape(I, J)
            T_avail_sat = T_avail_sat_stack[k].reshape(I, J)

            G1, details = self.calculate_objective(
                env, L_t, l_mat, mask_bs, mask_sat,
                f_bs, f_sat, f_local, T_tran_bs, T_avail_sat,
                old_bs_plan=old_bs_plans[k],
            )

            solution_cache[candidate_key(b_mat)] = {
                'l': l_mat, 'b': b_mat,
                'f_bs': f_bs, 'f_sat': f_sat,
                'details': details,
                'G1': G1
            }

        best_G1, best_sol = float('inf'), None
        for b_mat in b_candidates:
            sol = solution_cache[candidate_key(b_mat)]
            if sol['G1'] < best_G1:
                best_G1, best_sol = sol['G1'], sol

        return best_sol

    def _score_bs_node(self, env, node, L_to_bs, T_tran_bs, f_bs,
                       old_processed, old_energy, old_occupied):
        """Score one BS contribution for a fixed old/new allocation pair."""
        t_proc_new = np.maximum(
            0.0, self.cfg.tau - np.maximum(T_tran_bs, old_occupied))
        processed_new = np.minimum(
            L_to_bs, f_bs * t_proc_new / self.cfg.phi)
        left_new = L_to_bs - processed_new
        left_old = np.maximum(
            0.0, env.L_BS_left_prev_vec[node] - old_processed)
        _, paoi, _ = node_metrics(
            L_to_bs, f_bs, t_proc_new, self.cfg, self.cfg.kappa1,
            self.cfg.f_max_BS, float(left_old.sum()))
        energy_new = float(np.sum(
            self.cfg.kappa1 * self.cfg.phi * f_bs ** 2 * processed_new))
        weights = objective_coefficients(
            self.cfg, include_paoi=getattr(
                self, 'upper_paoi_enabled',
                self.cfg.paoi_ablation not in ('upper', 'both')))
        queue_linear = float(np.sum(
            env.Q_bs[node] * (left_new - old_processed)))
        energy_linear = float(
            env.E_BS[node]
            * (old_energy + energy_new - self.cfg.E_max_BS))
        return (weights['queue'] * queue_linear
                + weights['paoi'] * float(np.sum(paoi))
                + weights['energy'] * energy_linear)

    def _optimize_joint_dpp_bs_candidate(self, env, L_to_bs, T_tran_bs):
        """Jointly select old aggregate and current per-user BS frequencies.

        For a fixed offloading candidate the BS terms are separable by node.
        Each node searches a deterministic old-frequency set and re-solves the
        coupled current-task allocation for every point.  This implements a
        bounded approximation to the per-frame DPP problem.
        """
        if self.cfg.resource_solver != 'coupled':
            raise ValueError('joint_dpp requires resource_solver="coupled"')
        I, J = self.cfg.I, self.cfg.J
        f_bs = np.zeros((I, J))
        old_processed = np.zeros((I, J))
        old_energy = np.zeros(I)
        old_occupied = np.zeros(I)
        aggregate_frequency = np.zeros(I)

        cache_epoch = (id(env), env.frame_count)
        if getattr(self, '_joint_dpp_cache_epoch', None) != cache_epoch:
            self._joint_dpp_cache_epoch = cache_epoch
            self._joint_dpp_node_cache = {}
            self._joint_dpp_cache_hits = 0
            self._joint_dpp_cache_misses = 0

        for i in range(I):
            cache_key = (
                i,
                np.asarray(L_to_bs[i], dtype=float).tobytes(),
                np.asarray(T_tran_bs[i], dtype=float).tobytes(),
                np.asarray(env.Q_bs[i], dtype=float).tobytes(),
                np.asarray(
                    env.L_BS_left_prev_vec[i], dtype=float).tobytes(),
                float(env.E_BS[i]),
            )
            cached = self._joint_dpp_node_cache.get(cache_key)
            if cached is not None:
                (f_bs[i], old_processed[i], old_energy[i],
                 old_occupied[i], aggregate_frequency[i]) = (
                    value.copy() if isinstance(value, np.ndarray) else value
                    for value in cached)
                self._joint_dpp_cache_hits += 1
                continue
            self._joint_dpp_cache_misses += 1
            transitions = T_tran_bs[i][L_to_bs[i] > 1e-6]
            frequencies = joint_dpp_frequency_candidates(
                self.cfg, env.L_BS_left_prev_vec[i], env.E_BS[i],
                transition_times=transitions)
            best = None
            for old_frequency in frequencies:
                processed, energy, occupied = old_bs_service_at_frequency(
                    self.cfg, env.L_BS_left_prev_vec[i:i + 1],
                    np.array([old_frequency]))
                remaining_old = float(np.sum(
                    env.L_BS_left_prev_vec[i] - processed[0]))
                current_frequency = self.bs_opt.optimize(
                    L_to_bs[i], env.Q_bs[i], env.E_BS[i], T_tran_bs[i],
                    float(occupied[0]), old_left=remaining_old)
                score = self._score_bs_node(
                    env, i, L_to_bs[i], T_tran_bs[i], current_frequency,
                    processed[0], float(energy[0]), float(occupied[0]))
                if best is None or score < best[0] - 1e-12:
                    best = (
                        score, float(old_frequency), current_frequency,
                        processed[0], float(energy[0]), float(occupied[0]),
                    )
            _, aggregate_frequency[i], f_bs[i], old_processed[i], \
                old_energy[i], old_occupied[i] = best
            self._joint_dpp_node_cache[cache_key] = (
                f_bs[i].copy(), old_processed[i].copy(), old_energy[i],
                old_occupied[i], aggregate_frequency[i],
            )

        return f_bs, {
            'processed': old_processed,
            'energy': old_energy,
            'occupied': old_occupied,
            'aggregate_frequency': aggregate_frequency,
        }

    def calculate_objective(self, env, L_t, l_vec, mask_bs, mask_sat, f_bs,
                            f_sat, f_local, T_tran_bs, T_avail_sat,
                            old_bs_plan=None):
        phi = self.cfg.phi
        kappa1 = self.cfg.kappa1
        kappa2 = self.cfg.kappa2

        # ==========================================
        # 1. 任务到达与分配预处理
        # ==========================================
        L_loc = np.where(l_vec == 1, L_t, 0.0)
        L_to_bs = np.where(mask_bs, L_t, 0.0)
        L_to_sat = np.where(mask_sat, L_t, 0.0)

        t_proc_loc_new = self.cfg.tau
        l_proc_loc_new = np.minimum(L_loc, (f_local * t_proc_loc_new) / phi)

        if (old_bs_plan is None
                and self.cfg.old_bs_policy == 'continuation_budgeted'):
            old_bs_plan = getattr(env, 'current_old_bs_plan', None)
        if old_bs_plan is None:
            old_occupied_for_new = env.T_BS_left_prev
        else:
            old_occupied_for_new = np.asarray(
                old_bs_plan['occupied'], dtype=float)
        T_left_prev_mat = np.broadcast_to(
            old_occupied_for_new[:, None], T_tran_bs.shape)

        unified_completion = (
            getattr(self.cfg, 'completion_accounting_mode', 'legacy') == 'unified'
        )
        completion_tol = float(getattr(self.cfg, 'completion_tolerance_bits', 1e-6))

        t_proc_bs_new = np.maximum(0, self.cfg.tau - np.maximum(T_tran_bs, T_left_prev_mat))
        raw_l_proc_bs_new = np.minimum(L_to_bs, (f_bs * t_proc_bs_new) / phi)
        raw_l_proc_sat_new = np.minimum(L_to_sat, (f_sat * T_avail_sat) / phi)

        raw_l_left_bs_new = np.maximum(0.0, L_to_bs - raw_l_proc_bs_new)
        raw_l_left_sat_new = np.maximum(0.0, L_to_sat - raw_l_proc_sat_new)

        if unified_completion:
            zeroed_bs_new = (raw_l_left_bs_new > 0.0) & (raw_l_left_bs_new <= completion_tol)
            zeroed_sat_new = (raw_l_left_sat_new > 0.0) & (raw_l_left_sat_new <= completion_tol)
            l_left_bs_new = np.where(raw_l_left_bs_new <= completion_tol, 0.0, raw_l_left_bs_new)
            l_left_sat_new = np.where(raw_l_left_sat_new <= completion_tol, 0.0, raw_l_left_sat_new)
            l_proc_bs_new = L_to_bs - l_left_bs_new
            l_proc_sat_new = L_to_sat - l_left_sat_new
        else:
            zeroed_bs_new = np.zeros_like(L_to_bs, dtype=bool)
            zeroed_sat_new = np.zeros_like(L_to_sat, dtype=bool)
            l_proc_bs_new = raw_l_proc_bs_new
            l_proc_sat_new = raw_l_proc_sat_new
            l_left_bs_new = L_to_bs - l_proc_bs_new
            l_left_sat_new = L_to_sat - l_proc_sat_new

        # ==========================================
        # 2. 旧任务的处理量 (基站硬拦截 + 卫星矩阵账本融合)
        # ==========================================
        if old_bs_plan is None:
            l_proc_old_bs, e_old, old_bs_occupied = old_bs_service(
                self.cfg, env.L_BS_left_prev_vec, env.E_BS)
            old_bs_aggregate_frequency = None
            old_bs_frequency_shares = None
            old_bs_ages = None
        else:
            l_proc_old_bs = np.asarray(old_bs_plan['processed'], dtype=float)
            e_old = np.asarray(old_bs_plan['energy'], dtype=float)
            old_bs_occupied = np.asarray(old_bs_plan['occupied'], dtype=float)
            old_bs_aggregate_frequency = np.asarray(
                old_bs_plan['aggregate_frequency'], dtype=float)
            old_bs_frequency_shares = old_bs_plan.get('frequency_shares')
            old_bs_ages = old_bs_plan.get('ages')

        raw_l_left_old_bs = np.maximum(0.0, env.L_BS_left_prev_vec - l_proc_old_bs)
        if unified_completion:
            zeroed_old_bs = (raw_l_left_old_bs > 0.0) & (raw_l_left_old_bs <= completion_tol)
            l_left_old_bs = np.where(raw_l_left_old_bs <= completion_tol, 0.0, raw_l_left_old_bs)
            l_proc_old_bs = env.L_BS_left_prev_vec - l_left_old_bs
        else:
            zeroed_old_bs = np.zeros_like(raw_l_left_old_bs, dtype=bool)
            l_left_old_bs = raw_l_left_old_bs
        l_left_bs_total = l_left_old_bs + l_left_bs_new

        # 系统当前帧总处理量矩阵：新任务 + 基站旧任务 + 卫星环境矩阵账本清算的量
        l_proc_total = l_proc_bs_new + l_proc_sat_new + l_proc_loc_new + l_proc_old_bs + env.current_q_sat_reduction_mat

        # ==========================================
        # 3. 计算系统真实能耗
        # ==========================================
        e_bs_new = np.sum(kappa1 * phi * (f_bs ** 2) * l_proc_bs_new, axis=1)
        e_bs_total = e_bs_new + e_old

        # 卫星总能耗 = 新任务能耗 + 账本自然清算的旧任务真实能耗
        e_sat_new = np.sum(kappa2 * phi * (f_sat ** 2) * l_proc_sat_new)
        e_sat = e_sat_new + env.current_e_sat_old

        # ==========================================
        # 4. PAoI 核算 (当期一次性结清)
        # ==========================================
        total_left_bs_new = np.sum(l_left_bs_total, axis=1, keepdims=True)
        t_next_left_bs_scalar = np.where(total_left_bs_new > 1e-9, (phi * total_left_bs_new) / self.cfg.f_max_BS, 0.0)
        t_next_left_bs_est = np.where(l_left_bs_new > 1e-9, t_next_left_bs_scalar, 0.0)

        paoi_loc = np.where(l_vec == 1, (phi * L_t) / f_local, 0.0)

        paoi_bs = np.zeros_like(L_t)
        for i in range(self.cfg.I):
            _, paoi_bs[i], _ = node_metrics(
                L_to_bs[i], f_bs[i], t_proc_bs_new[i], self.cfg,
                kappa1, self.cfg.f_max_BS, float(l_left_old_bs[i].sum()))
        f_sat_energy_limit = (self.cfg.E_max_Sat / (kappa2 * self.cfg.tau)) ** (1 / 3)
        sat_old_left = (
            float(getattr(env, 'current_sat_old_left', 0.0))
            if getattr(self.cfg, 'sat_resource_model', 'multi_sat_ledger') == 'single_sat_shared'
            else 0.0
        )
        _, paoi_sat, _ = node_metrics(
            L_to_sat, f_sat, T_avail_sat, self.cfg, kappa2,
            min(self.cfg.f_max_Sat, f_sat_energy_limit),
            old_left=sat_old_left)

        paoi_total = paoi_bs + paoi_sat + paoi_loc

        # ==========================================
        # 5. 组装 G1 (量级对齐法)
        # ==========================================
        # Independent physical-queue increments:
        # delta_bs  = A_bs  - S_bs  = new BS residual - old BS service
        # delta_sat = A_sat - S_sat = new SAT residual - old SAT service
        queue_delta_bs = l_left_bs_new - l_proc_old_bs
        queue_delta_sat = l_left_sat_new - env.current_q_sat_reduction_mat
        energy_delta_bs = e_bs_total - self.cfg.E_max_BS
        queue_bs, queue_sat, energy_bs = env.Q_bs, env.Q_sat, env.E_BS
        upper_paoi_enabled = getattr(self, 'upper_paoi_enabled',
                                     self.cfg.paoi_ablation not in ('upper', 'both'))
        weights = objective_coefficients(
            self.cfg, include_paoi=upper_paoi_enabled)
        drift_terms = drift_decomposition(
            queue_bs, queue_sat, energy_bs,
            queue_delta_bs, queue_delta_sat, energy_delta_bs,
        )
        normalized_drift_terms = drift_decomposition(
            queue_bs, queue_sat, energy_bs,
            queue_delta_bs, queue_delta_sat, energy_delta_bs,
            queue_weight=weights['queue'], energy_weight=weights['energy'],
        )

        term_q = drift_terms['queue_linear']
        term_p = np.sum(paoi_total)
        term_e_bs = drift_terms['energy_linear']
        weighted_q = weights['queue'] * term_q
        weighted_p = weights['paoi'] * term_p
        weighted_e = weights['energy'] * term_e_bs
        g1_linear = weighted_q + weighted_p + weighted_e
        queue_bs_after = np.maximum(0.0, queue_bs + queue_delta_bs)
        queue_sat_after = np.maximum(0.0, queue_sat + queue_delta_sat)
        energy_bs_after = np.maximum(0.0, energy_bs + energy_delta_bs)
        true_dpp = lyapunov_drift_from_states(
            queue_bs, queue_sat, energy_bs,
            queue_bs_after, queue_sat_after, energy_bs_after,
            queue_weight=weights['queue'], energy_weight=weights['energy'],
        ) + weighted_p
        objective_mode = getattr(self.cfg, 'upper_objective_mode', 'linear')
        if objective_mode not in ('linear', 'true_dpp'):
            raise ValueError(f'invalid upper_objective_mode: {objective_mode!r}')

        drift_bound_quadratic = drift_terms['quadratic']

        details = {
            'l_proc_total': l_proc_total,
            'l_proc_bs': l_proc_bs_new,
            'l_proc_sat': l_proc_sat_new,
            'raw_l_proc_bs': raw_l_proc_bs_new,
            'raw_l_proc_sat': raw_l_proc_sat_new,
            'raw_l_left_bs': raw_l_left_bs_new,
            'raw_l_left_sat': raw_l_left_sat_new,
            'raw_l_left_old_bs': raw_l_left_old_bs,
            'zeroed_bs_new': zeroed_bs_new,
            'zeroed_sat_new': zeroed_sat_new,
            'zeroed_old_bs': zeroed_old_bs,
            'l_proc_old_bs': l_proc_old_bs,  # 给 Env 更新 BS Q 使用
            'l_left_old_bs': l_left_old_bs,
            'l_left_bs': l_left_bs_new,
            'l_left_bs_total': l_left_bs_total,
            'l_left_sat': l_left_sat_new,
            'e_bs_old': e_old,
            'e_bs_new': e_bs_new,
            'e_bs_total': e_bs_total,
            'e_sat_new': e_sat_new,
            'e_sat': e_sat,
            'paoi': paoi_total,
            'queue_delta_bs': queue_delta_bs,
            'queue_delta_sat': queue_delta_sat,
            'energy_delta_bs': energy_delta_bs,
            'drift_bound_quadratic': drift_bound_quadratic,
            'lyapunov_drift_upper_bound': drift_terms['upper_bound'],
            'normalized_drift_bound_quadratic': normalized_drift_terms['quadratic'],
            'normalized_lyapunov_drift_upper_bound': normalized_drift_terms['upper_bound'],
            'G1_linear': g1_linear,
            'true_dpp': true_dpp,
            'upper_objective_mode': objective_mode,
            'upper_paoi_enabled': upper_paoi_enabled,
            'objective_terms': {
                'queue_raw': float(term_q), 'paoi_raw': float(term_p),
                'energy_raw': float(term_e_bs),
                'queue_weighted': float(weighted_q),
                'paoi_weighted': float(weighted_p),
                'energy_weighted': float(weighted_e),
            },
            't_next_left_bs_scalar': t_next_left_bs_scalar.flatten(),
            'old_bs_occupied': old_bs_occupied,
            'old_bs_aggregate_frequency': old_bs_aggregate_frequency,
            'old_bs_frequency_shares': old_bs_frequency_shares,
            'old_bs_ages': old_bs_ages,
        }

        return (true_dpp if objective_mode == 'true_dpp' else g1_linear), details

    def _update_delta_t(self):
        """基于loss趋势自适应调整探索窗口 delta_t"""
        if self.loss_ema is None or self.loss_ema_slow is None:
            return

        ratio = self.loss_ema / (self.loss_ema_slow + 1e-9)
        if ratio < self.cfg.delta_ratio_lo:
            self.delta_t = max(self.delta_min, self.delta_t * self.cfg.delta_decay)
        elif ratio > (2.0 - self.cfg.delta_ratio_lo):
            self.delta_t = min(self.delta_max, self.delta_t * self.cfg.delta_grow)

    def store_experience(self, state_tensor, best_action_b, offload_mask=None):
        states = state_tensor.detach().cpu().numpy()
        if offload_mask is None:
            offload_mask = np.ones_like(best_action_b, dtype=bool)
        for i in range(self.cfg.I):
            self.memories[i].append((states[i], best_action_b[i].copy(),
                                     offload_mask[i].copy()))

    def train(self, current_frame):
        if not getattr(self.cfg, 'online_training_enabled', True):
            return
        if current_frame % self.cfg.train_interval != 0:
            return

        loss_vals = []
        loss_per_bs = {}
        min_samples = max(self.batch_size * 4, self.cfg.memory_capacity // 4)

        for i in range(self.cfg.I):
            if len(self.memories[i]) < min_samples:
                continue

            batch = random.sample(self.memories[i], self.batch_size)
            state_batch, action_batch, mask_batch = zip(*batch)

            states = torch.as_tensor(
                np.array(state_batch), dtype=torch.float32, device=self.device)
            targets = torch.as_tensor(
                np.array(action_batch), dtype=torch.float32, device=self.device)
            masks = torch.as_tensor(
                np.array(mask_batch), dtype=torch.float32, device=self.device)

            self.actors[i].train()
            self.optimizers[i].zero_grad()

            logits = self.actors[i](states)
            if masks.sum().item() == 0:
                continue
            loss = self.criterion(logits, targets, mask=masks)

            loss.backward()
            self.optimizers[i].step()
            loss_vals.append(loss.item())
            loss_per_bs[i] = loss.item()

        if loss_vals:
            avg_loss = np.mean(loss_vals)
            self.loss_history.append((current_frame, avg_loss))
            for i in range(self.cfg.I):
                if i in loss_per_bs:
                    self.loss_history_per_bs[i].append((current_frame, loss_per_bs[i]))

            # 更新loss指数移动平均，用于驱动delta_t自适应
            if self.loss_ema is None:
                self.loss_ema = avg_loss
                self.loss_ema_slow = avg_loss
            else:
                alpha_f = 1.0 - self.cfg.delta_ema_fast
                alpha_s = 1.0 - self.cfg.delta_ema_slow
                self.loss_ema = self.cfg.delta_ema_fast * self.loss_ema + alpha_f * avg_loss
                self.loss_ema_slow = self.cfg.delta_ema_slow * self.loss_ema_slow + alpha_s * avg_loss

            self._update_delta_t()

    def _attach_debug_info(self, sol, L_t, prob_b):
        l, b = sol['l'], sol['b']
        cnt_local = np.sum(l == 1)
        cnt_bs = np.sum((l == 0) & (b == 1))
        cnt_sat = np.sum((l == 0) & (b == 0))

        util_bs = np.sum(sol['f_bs']) / (self.cfg.I * self.cfg.f_max_BS + 1e-9)
        util_sat = np.sum(sol['f_sat']) / (self.cfg.f_max_Sat + 1e-9)

        arrival_mb = np.sum(L_t) / 1e6
        served_mb = np.sum(sol['details']['l_proc_total']) / 1e6

        sol['debug'] = {
            'dist': (cnt_local, cnt_bs, cnt_sat),
            'util': (util_bs, util_sat),
            'flow': (arrival_mb, served_mb),
            'q_trend': served_mb - arrival_mb,
            'prob_mean': np.mean(prob_b),
            'prob_mean_by_bs': np.mean(prob_b, axis=1).tolist(),
        }
