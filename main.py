# main.py

import numpy as np

from config import SystemConfig
from core.env import SAGINEnvironment
from core.agents.lda_agent import LDAAgent
from utils.plotter import plot_results

ENERGY_ANOMALY_MULTIPLIER = 10.0


from utils.reproducibility import set_seed


def _dump_energy_snapshot(env, action, L_t, R_bs, t, first_time=False):
    """
    BS 虚拟能量队列高积压时 dump 当前帧的完整频率分配和能耗明细。
    该提示用于长期平均约束诊断，不表示单帧物理能耗越界。
    first_time=True 时打印全量，否则打印摘要。
    """
    I, J = env.cfg.I, env.cfg.J
    details = action.get('details', {})
    f_bs = action.get('f_bs', np.zeros((I, J)))
    f_sat = action.get('f_sat', np.zeros((I, J)))
    l_mat = action.get('l', np.zeros((I, J)))
    b_mat = action.get('b', np.zeros((I, J)))
    e_bs_total = details.get('e_bs_total', np.zeros(I))
    l_proc_bs = details.get('l_proc_bs', np.zeros((I, J)))
    l_left_bs = details.get('l_left_bs', np.zeros((I, J)))
    anomaly_threshold = env.cfg.E_max_BS * ENERGY_ANOMALY_MULTIPLIER

    header = "[DBG] ENERGY SNAPSHOT (FIRST)" if first_time else "[DBG] ENERGY SNAPSHOT"
    print(f"\n{'─'*65}")
    print(f"  {header} @ Fr {t}")
    print(f"{'─'*65}")

    # 逐 BS 分析
    for i in range(I):
        e_q = float(env.E_BS[i])
        e_cons = float(e_bs_total[i])
        e_budget = env.cfg.E_max_BS

        # 该 BS 有多少用户卸载到 BS / 卫星 / 本地
        n_bs = int(np.sum((l_mat[i] == 0) & (b_mat[i] == 1)))
        n_sat = int(np.sum((l_mat[i] == 0) & (b_mat[i] == 0)))
        n_loc = int(np.sum(l_mat[i] == 1))

        l_to_bs = float(np.sum(np.where((l_mat[i] == 0) & (b_mat[i] == 1), L_t[i], 0.0)) / 1e6)
        f_bs_mean = float(np.mean(f_bs[i][f_bs[i] > 1e-9])) if np.any(f_bs[i] > 1e-9) else 0.0
        f_bs_max = float(np.max(f_bs[i]))
        l_proc = float(np.sum(l_proc_bs[i]) / 1e6)
        l_left = float(np.sum(l_left_bs[i]) / 1e6)

        marker = " [!!]" if e_q > anomaly_threshold else ""
        print(f"  BS{i} | E_q={e_q:8.1f}{marker} | 能耗={e_cons:.1f}J (预算{e_budget:.0f}J)")
        print(f"       | 卸载: {n_bs}BS/{n_sat}SAT/{n_loc}LOC"
              f" | 数据量: {l_to_bs:.1f}Mb→BS")
        print(f"       | f_BS 均值={f_bs_mean/1e6:.1f}MHz  max={f_bs_max/1e6:.1f}MHz"
              f" | 本帧处理={l_proc:.1f}Mb  剩余={l_left:.1f}Mb")

        if first_time:
            # 首次触发：列出该 BS 所有 BS 卸载用户的具体频率
            bs_users = np.where((l_mat[i] == 0) & (b_mat[i] == 1))[0]
            if len(bs_users) > 0:
                f_vals = " ".join(f"{float(f_bs[i,j])/1e6:.1f}" for j in bs_users)
                r_vals = " ".join(f"{float(R_bs[i,j])/1e6:.1f}" for j in bs_users)
                print(f"       | f(MHz) per-user: [{f_vals}]")
                print(f"       | R(Mbps)per-user: [{r_vals}]")

    # 卫星侧
    n_sat_total = int(np.sum((l_mat == 0) & (b_mat == 0)))
    if n_sat_total > 0:
        f_sat_active = f_sat[(l_mat == 0) & (b_mat == 0) & (f_sat > 1e-9)]
        f_s_mean = float(np.mean(f_sat_active)) if len(f_sat_active) > 0 else 0.0
        l_to_sat = float(np.sum(np.where((l_mat == 0) & (b_mat == 0), L_t, 0.0)) / 1e6)
        print(f"  SAT  | 用户数={n_sat_total} | 卸载量={l_to_sat:.1f}Mb | f_SAT均值={f_s_mean/1e6:.1f}MHz")
    print(f"{'─'*65}\n")


def run_simulation(cfg, agent_class, algorithm_name="Algorithm", agent_kwargs=None,
                   preset_L=None, seed=None, policy_seed=None):
    """
    通用实验运行器
    :param agent_kwargs: dict, 可选的agent属性字典
    :param preset_L: np.array (sim_frames, I, J), 预生成的任务序列
    :param seed: 环境/信道随机种子，控制初始化样本池和逐帧信道抽样
    :param policy_seed: 可选的策略随机种子，独立控制 DNN 初始化和回放采样
    """
    print(f"\n==================================================")
    print(f"   启动仿真实验: {algorithm_name}")
    print(f"==================================================")

    # Heuristic baselines construct no network, so they must not create a CUDA
    # context just to be seeded.  Unknown agents keep the historical behaviour.
    agent_uses_cuda = bool(getattr(agent_class, 'uses_dnn', True))

    # The policy seed controls network initialization and replay sampling.
    # With no explicit policy_seed, preserve the caller's policy RNG state.
    if policy_seed is not None:
        set_seed(policy_seed, use_cuda=agent_uses_cuda)

    # Satellite/UAV fading pools are sampled inside the environment constructor.
    # Seeding only the frame loop is too late: identical draw indices would then
    # select different pool values for each policy seed. Restore the policy's
    # NumPy stream after construction so environment setup cannot consume it.
    if seed is None:
        env = SAGINEnvironment(cfg)
    else:
        policy_numpy_state = np.random.get_state()
        try:
            np.random.seed(seed)
            env = SAGINEnvironment(cfg)
        finally:
            np.random.set_state(policy_numpy_state)
    agent = agent_class(cfg)

    if agent_kwargs:
        for key, val in agent_kwargs.items():
            setattr(agent, key, val)

    print(">>> 时隙仿真开始执行...")

    # 初始化额外跟踪指标
    if hasattr(agent, 'delta_t'):
        env.history['delta_t'] = []
    env.history['f_bs_mean'] = []
    env.history['f_leo_mean'] = []
    env.history['lambda_bs'] = []
    env.history['decision_counts_by_bs'] = []
    env.history['bs_residual_by_bs'] = []
    env.history['energy_queue_by_bs'] = []
    env.history['energy_actual_by_bs'] = []
    env.history['energy_old_bs_by_bs'] = []
    env.history['energy_new_bs_by_bs'] = []
    env.history['service_old_bs_by_bs'] = []
    env.history['service_new_bs_by_bs'] = []
    env.history['old_bs_occupied_by_bs'] = []
    env.history['old_bs_aggregate_frequency_by_bs'] = []
    env.history['old_bs_frequency_shares'] = []
    env.history['old_bs_age_by_user'] = []
    env.history['policy_prob_mean_by_bs'] = []

    # 重置信道随机种子，确保不同算法在同一 seed 下信道序列完全一致
    if seed is not None:
        np.random.seed(seed)

    # BS 虚拟能量队列高积压快照状态
    _anomaly_first_logged = False
    _anomaly_last_logged_frame = -9999
    anomaly_threshold = cfg.E_max_BS * ENERGY_ANOMALY_MULTIPLIER

    for t in range(cfg.sim_frames):
        R_bs, R_sat, T_prop = env.generate_channel_states()
        if preset_L is not None:
            L_t = preset_L[t]
        else:
            noise = np.random.normal(0, cfg.L_std, (cfg.I, cfg.J))
            L_t = np.maximum(0, cfg.L_mean + noise)

        action = agent.select_action(env, L_t, R_bs, R_sat, T_prop, t=t)

        env.step(action, L_t)

        # Per-BS diagnostics expose symmetry breaking and feedback regimes.
        # Counts are ordered as local / BS / satellite.
        l_mat = np.asarray(action.get('l', np.zeros((cfg.I, cfg.J))))
        b_mat = np.asarray(action.get('b', np.zeros((cfg.I, cfg.J))))
        decision_counts = np.stack([
            np.sum(l_mat == 1, axis=1),
            np.sum((l_mat == 0) & (b_mat == 1), axis=1),
            np.sum((l_mat == 0) & (b_mat == 0), axis=1),
        ], axis=1)
        details = action.get('details', {})
        residual = np.asarray(details.get(
            'l_left_bs_total', details.get('l_left_bs', np.zeros((cfg.I, cfg.J)))))
        env.history['decision_counts_by_bs'].append(decision_counts.tolist())
        env.history['bs_residual_by_bs'].append(np.sum(residual, axis=1).tolist())
        env.history['energy_queue_by_bs'].append(np.asarray(env.E_BS).tolist())
        env.history['energy_actual_by_bs'].append(np.asarray(
            details.get('e_bs_total', np.zeros(cfg.I))).tolist())
        env.history['energy_old_bs_by_bs'].append(np.asarray(
            details.get('e_bs_old', np.zeros(cfg.I))).tolist())
        env.history['energy_new_bs_by_bs'].append(np.asarray(
            details.get('e_bs_new', np.zeros(cfg.I))).tolist())
        env.history['service_old_bs_by_bs'].append(np.sum(np.asarray(
            details.get('l_proc_old_bs', np.zeros((cfg.I, cfg.J)))),
            axis=1).tolist())
        env.history['service_new_bs_by_bs'].append(np.sum(np.asarray(
            details.get('l_proc_bs', np.zeros((cfg.I, cfg.J)))),
            axis=1).tolist())
        env.history['old_bs_occupied_by_bs'].append(np.asarray(
            details.get('old_bs_occupied', np.zeros(cfg.I))).tolist())
        aggregate_old_frequency = details.get('old_bs_aggregate_frequency')
        env.history['old_bs_aggregate_frequency_by_bs'].append(
            (np.asarray(aggregate_old_frequency, dtype=float).tolist()
             if aggregate_old_frequency is not None
             else [np.nan] * cfg.I))
        old_shares = details.get('old_bs_frequency_shares')
        old_ages = details.get('old_bs_ages')
        env.history['old_bs_frequency_shares'].append(
            (np.asarray(old_shares, dtype=float).tolist()
             if old_shares is not None
             else np.full((cfg.I, cfg.J), np.nan).tolist()))
        env.history['old_bs_age_by_user'].append(
            (np.asarray(old_ages, dtype=float).tolist()
             if old_ages is not None
             else np.full((cfg.I, cfg.J), np.nan).tolist()))
        prob_by_bs = action.get('debug', {}).get('prob_mean_by_bs')
        env.history['policy_prob_mean_by_bs'].append(
            list(prob_by_bs) if prob_by_bs is not None else [np.nan] * cfg.I)

        if 'candidate_audit' in action:
            for key, value in action['candidate_audit'].items():
                env.history.setdefault('candidate_' + key, []).append(value)

        # 记录每帧的BS/LEO频率（用于验证K_p效应）
        if 'f_bs' in action:
            env.history['f_bs_mean'].append(float(np.mean(action['f_bs'])))
        if 'f_sat' in action:
            env.history['f_leo_mean'].append(float(np.mean(action['f_sat'])))
        # 记录 BS 拉格朗日乘子 λ
        if hasattr(agent, 'bs_opt') and hasattr(agent.bs_opt, '_last_lambda'):
            env.history.setdefault('lambda_bs', []).append(agent.bs_opt._last_lambda)

        # 记录每帧的探索窗口大小
        if hasattr(agent, 'delta_t'):
            env.history['delta_t'].append(agent.delta_t)

        if hasattr(agent, 'train'):
            agent.train(t)

        # 进度日志 + 虚拟能量队列高积压快照
        progress_log_interval = max(1, int(getattr(
            cfg, 'progress_log_interval', 50)))
        if t % progress_log_interval == 0:
            info = action.get('debug', {})
            q_mb = float(np.mean(env.Q_total) / 1e6)
            max_e_virt = float(np.max(env.E_BS))

            energy_flag = f" [E_QUEUE_HIGH: {max_e_virt:.0f}]" if max_e_virt > anomaly_threshold else ""
            log_str = f"[Fr {t:04d}] Q: {q_mb:6.1f}Mb | Max E_virt: {max_e_virt:6.1f}{energy_flag}"

            if info:
                n_loc, n_bs, n_sat = info['dist']
                arr, srv = float(info['flow'][0]), float(info['flow'][1])
                trend_symbol = "[+]" if info['q_trend'] > 0 else "[-]"
                log_str += f" {trend_symbol} | In/Out: {arr:4.1f}/{srv:4.1f} | Dec(L/B/S): {n_loc}/{n_bs}/{n_sat}"

            print(log_str, flush=True)

            # 虚拟能量队列高积压 → dump 快照
            if max_e_virt > anomaly_threshold:
                snapshot_interval = max(1, int(getattr(
                    cfg, 'anomaly_snapshot_interval', 500)))
                if not _anomaly_first_logged:
                    _anomaly_first_logged = True
                    _dump_energy_snapshot(env, action, L_t, R_bs, t, first_time=True)
                elif t - _anomaly_last_logged_frame >= snapshot_interval:
                    _dump_energy_snapshot(env, action, L_t, R_bs, t, first_time=False)
                _anomaly_last_logged_frame = t

    if hasattr(agent, 'loss_history'):
        env.history['Loss'] = list(agent.loss_history)
        env.history['Loss_per_BS'] = agent.loss_history_per_bs
    print("\n>>> 仿真结束。")
    return env, agent


if __name__ == "__main__":
    set_seed(42)
    cfg = SystemConfig()

    # [开发调试] 如果跑的太慢，可以把测试帧数暂时改小
    # cfg.sim_frames = 500

    # 1. 运行主算法 LDA
    lda_env, lda_agent = run_simulation(cfg, LDAAgent, algorithm_name="LDA (DRL-based)")

    # 将模型训练过程中的 Loss 塞入环境的 history 中，方便画图脚本统一处理
    lda_env.history['Loss'] = lda_agent.loss_history

    # 2. 生成分析图表
    print(">>> 正在生成分析图表...")
    plot_results(lda_env.history, cfg, save_path='simulation_results_lda.png')
