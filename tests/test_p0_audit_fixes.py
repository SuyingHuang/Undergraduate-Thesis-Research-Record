"""Unit tests for P0-1 (single-sat shared budget), P0-2 (unified completion), and P0-3."""
from __future__ import annotations

import unittest

import numpy as np

from analysis.scale_3x10_trajectory import physical_metrics
from analysis.v2_milestone3_policy import _TaskDelayObserver, resolve_task_delay_metrics
from config import SystemConfig
from core.agents.baselines import MTDAgent
from core.agents.lda_agent import LDAAgent
from core.env import SAGINEnvironment


def _base_cfg(*, sat_model='multi_sat_ledger', completion_mode='legacy'):
    cfg = SystemConfig()
    cfg.I, cfg.J = 3, 10
    cfg.tau = 5.0
    cfg.K_p = 0.3
    cfg.objective_scaling_mode = 'physical'
    cfg.Q_ref_phys = 12e6
    cfg.energy_weight_beta = 1.0
    cfg.resource_solver = 'coupled'
    cfg.old_bs_policy = 'legacy'
    cfg.dnn_device = 'cpu'
    cfg.sat_resource_model = sat_model
    cfg.completion_accounting_mode = completion_mode
    return cfg


class TestP0AuditFixes(unittest.TestCase):
    def test_default_system_config_vars_unchanged(self):
        """Opt-in class defaults must not pollute vars(SystemConfig()) for sealed archives."""
        cfg = SystemConfig()
        assert cfg.sat_resource_model == 'multi_sat_ledger'
        assert cfg.completion_accounting_mode == 'legacy'
        assert cfg.completion_tolerance_bits == 1e-6
        assert 'sat_resource_model' not in vars(cfg)
        assert 'completion_accounting_mode' not in vars(cfg)
        assert 'completion_tolerance_bits' not in vars(cfg)

    def test_p0_1_single_sat_prevents_over_100mbit_and_energy_double_counting(self):
        """Reproduce seed42-frame50-like heavy old + new sat load under single_sat_shared."""
        cfg = _base_cfg(sat_model='single_sat_shared', completion_mode='unified')
        env = SAGINEnvironment(cfg)

        # Inject 56.437 Mbit of pre-existing backlog on the same satellite (matching seed42 frame 50)
        env.generate_channel_states()
        old_backlog = np.zeros((cfg.I, cfg.J))
        old_backlog[0, :5] = 56.437e6 / 5.0
        env.sat_ledger = [old_backlog.copy()]
        env.sat_ledger_ids = [env.current_satellite_id]

        plan = env.prepare_frame()
        f_eff = min(cfg.f_max_Sat, (cfg.E_max_Sat / (cfg.kappa2 * cfg.tau)) ** (1 / 3))
        expected_occupied = cfg.phi * 56.437e6 / f_eff
        assert np.isclose(plan['occupied'], expected_occupied, rtol=1e-9)
        assert np.isclose(env.T_Sat_left_prev, expected_occupied, rtol=1e-9)
        assert plan['current_sat_old_energy'] < cfg.E_max_Sat
        assert np.isclose(
            plan['current_sat_old_energy'] + plan['energy_remaining'],
            cfg.E_max_Sat,
            rtol=1e-12,
        )

        # Now send 127.193 Mbit of new satellite work in the same frame
        L_t = np.full((cfg.I, cfg.J), 12.7193e6)
        l_mat = np.zeros((cfg.I, cfg.J), dtype=int)
        b_mat = np.ones((cfg.I, cfg.J), dtype=int)
        b_mat[0, :10] = 0  # 10 users -> 127.193 Mbit to satellite

        R_bs = np.full((cfg.I, cfg.J), 50e6)
        R_sat = np.full((cfg.I, cfg.J), 500e6)
        T_prop = np.full((cfg.I, cfg.J), 0.002)

        agent = MTDAgent(cfg)
        sol = agent._evaluate_fixed_action(env, L_t, R_bs, R_sat, T_prop, l_mat, b_mat)
        details = sol['details']

        total_sat_proc = float(np.sum(plan['current_sat_old_service']) + np.sum(details['l_proc_sat']))
        total_sat_energy = float(plan['current_sat_old_energy'] + details['e_sat_new'])
        max_single_sat_bits = cfg.f_max_Sat * cfg.tau / cfg.phi  # 100 Mbit

        assert total_sat_proc <= max_single_sat_bits * (1 + 1e-9)
        assert total_sat_energy <= cfg.E_max_Sat * (1 + 1e-9)

        phys = physical_metrics(cfg, sol, plan, env.sat_ledger)
        assert not any(phys['physical_violations'].values())
        assert phys['sat_single_processed_mbit'] <= 100.0 + 1e-6

        # Step environment and confirm conservation + single merged ledger entry
        q_before = env.Q_sat.copy()
        env.step(sol, L_t)
        assert len(env.sat_ledger) <= 1
        assert len(env.sat_ledger_ids) == len(env.sat_ledger)
        expected_after = np.maximum(
            0.0, q_before + np.where(b_mat == 0, L_t, 0.0) - plan['service'] - details['l_proc_sat']
        )
        assert np.allclose(env.Q_sat, expected_after, rtol=1e-9, atol=1e-5)

    def test_p0_1_single_sat_full_saturation_leaves_zero_new_service(self):
        """When old backlog exceeds max_process (58.48 Mbit), new tasks get 0 time & 0 energy cleanly."""
        cfg = _base_cfg(sat_model='single_sat_shared', completion_mode='unified')
        env = SAGINEnvironment(cfg)

        env.generate_channel_states()
        old_backlog = np.zeros((cfg.I, cfg.J))
        old_backlog[0, :5] = 15e6  # 75 Mbit > 58.48 Mbit
        env.sat_ledger = [old_backlog.copy()]
        env.sat_ledger_ids = [env.current_satellite_id]

        plan = env.prepare_frame()
        assert np.isclose(plan['occupied'], cfg.tau, rtol=1e-12)
        assert plan['energy_remaining'] == 0.0
        assert plan['old_left_current_sat'] > 16e6

        L_t = np.full((cfg.I, cfg.J), 12e6)
        l_mat = np.zeros((cfg.I, cfg.J), dtype=int)
        b_mat = np.ones((cfg.I, cfg.J), dtype=int)
        b_mat[0, :3] = 0
        R_bs = np.full((cfg.I, cfg.J), 50e6)
        R_sat = np.full((cfg.I, cfg.J), 500e6)
        T_prop = np.full((cfg.I, cfg.J), 0.002)

        agent = MTDAgent(cfg)
        sol = agent._evaluate_fixed_action(env, L_t, R_bs, R_sat, T_prop, l_mat, b_mat)
        assert np.all(sol['f_sat'] == 0.0)
        assert sol['details']['e_sat_new'] == 0.0
        assert np.all(sol['details']['l_proc_sat'] == 0.0)

        env.step(sol, L_t)
        assert len(env.sat_ledger) == 1
        assert np.isclose(env.Q_sat.sum(), plan['old_left_current_sat'] + 36e6, rtol=1e-9)

    def test_p0_2_unified_completion_tolerance_and_exact_cross_frame_delay(self):
        """Verify <=1e-6 bit residuals snap consistently and cross-frame delays get exact times."""
        cfg_uni = _base_cfg(sat_model='single_sat_shared', completion_mode='unified')
        env = SAGINEnvironment(cfg_uni)
        scorer = object.__new__(LDAAgent)
        scorer.cfg = cfg_uni
        scorer._configure_paoi_ablation()

        L_t = np.zeros((cfg_uni.I, cfg_uni.J))
        L_t[0, 0] = 10e6  # Will be given frequency leaving 5e-7 bit raw residual (<= 1e-6)
        L_t[0, 1] = 20e6  # Will intentionally leave 5 Mbit residual for next frame

        l_mat = np.zeros((cfg_uni.I, cfg_uni.J), dtype=int)
        b_mat = np.ones((cfg_uni.I, cfg_uni.J), dtype=int)
        ground = (l_mat == 0) & (b_mat == 1)
        leo = np.zeros_like(ground)
        bs_time = np.zeros_like(L_t)
        bs_time[0, 0] = 1.0
        bs_time[0, 1] = 1.0
        t_avail_0 = cfg_uni.tau - 1.0  # 4.0 s

        f_bs = np.zeros_like(L_t)
        # Raw processed for user (0, 0) = 10e6 - 5e-7 bit -> raw residual = 5e-7 <= 1e-6
        f_bs[0, 0] = cfg_uni.phi * (10e6 - 5e-7) / t_avail_0
        # Raw processed for user (0, 1) = 15e6 -> residual = 5e6 bit
        f_bs[0, 1] = cfg_uni.phi * 15e6 / t_avail_0
        f_sat = np.zeros_like(L_t)

        env.generate_channel_states()
        plan0 = env.prepare_frame()
        g1_0, details0 = scorer.calculate_objective(
            env, L_t, l_mat, ground, leo, f_bs, f_sat,
            np.full_like(L_t, cfg_uni.f_max_UE), bs_time, np.zeros_like(L_t),
        )
        assert details0['l_left_bs'][0, 0] == 0.0
        assert np.isclose(details0['raw_l_left_bs'][0, 0], 5e-7, rtol=1e-3)
        assert bool(details0['zeroed_bs_new'][0, 0]) is True
        assert np.isclose(details0['l_left_bs'][0, 1], 5e6, rtol=1e-9)

        observer = _TaskDelayObserver()
        action0 = {'b': b_mat, 'l': l_mat, 'f_bs': f_bs, 'f_sat': f_sat, 'G1': g1_0, 'details': details0}
        routes0 = (ground, leo, bs_time, np.zeros_like(L_t), bs_time, leo)
        obs0 = observer.observe(env, 0, L_t, action0, routes0, plan0, ('test', 0))
        assert obs0['task_immediate_complete'][0][0] is True
        assert obs0['task_immediate_complete'][0][1] is False
        assert obs0['task_zeroed_events']['new_task_count'] == 1
        assert obs0['task_delay_exact_s'][0][0] <= cfg_uni.tau + 1e-12
        assert obs0['task_delay_exact_s'][0][1] is None
        env.step(action0, L_t)

        # Frame 1: no new work; BS clears the 5 Mbit residual at f_max_BS = 4 GHz in 0.125 s!
        env.generate_channel_states()
        L_t1 = np.zeros_like(L_t)
        plan1 = env.prepare_frame()
        f_bs1 = np.zeros_like(L_t)
        g1_1, details1 = scorer.calculate_objective(
            env, L_t1, l_mat, ground, leo, f_bs1, f_sat,
            np.full_like(L_t, cfg_uni.f_max_UE), np.zeros_like(L_t), np.zeros_like(L_t),
        )
        action1 = {'b': b_mat, 'l': l_mat, 'f_bs': f_bs1, 'f_sat': f_sat, 'G1': g1_1, 'details': details1}
        routes1 = (ground, leo, np.zeros_like(L_t), np.zeros_like(L_t), np.zeros_like(L_t), leo)
        obs1 = observer.observe(env, 1, L_t1, action1, routes1, plan1, ('test', 1))
        env.step(action1, L_t1)

        assert len(obs1['task_delay_resolutions']) == 1
        res = obs1['task_delay_resolutions'][0]
        assert res['task_source_frame'] == 0 and res['station'] == 0 and res['user'] == 1
        # Exact completion time = 5.0 s + (100 * 5e6 / 4e9) = 5.125 s (NOT coarse 10.0 s!)
        assert np.isclose(res['exact_s'], 5.125, rtol=1e-9)

        rows = [
            {'frame': 0, **obs0},
            {'frame': 1, **obs1},
        ]
        summary = resolve_task_delay_metrics(rows, tau=cfg_uni.tau)
        assert summary['zeroed_new_task_count'] == 1
        assert summary['overall_completion_rate'] == 1.0
        assert np.isclose(summary['delay_completed_max_s'], 5.125, rtol=1e-9)


if __name__ == '__main__':
    unittest.main()
