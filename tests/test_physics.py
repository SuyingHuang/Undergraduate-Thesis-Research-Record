import unittest
import os
import numpy as np
from tests.helpers import bookkeeping_fixture, fixed_action
from utils.lyapunov import lyapunov_value, drift_decomposition
from utils.objective import objective_coefficients
from utils.old_bs import old_bs_service


@unittest.skipUnless(os.environ.get('SPACEAGENT_ROOT'), 'SPACEAGENT_ROOT is not set')
class PlatformSimulationTests(unittest.TestCase):
    def config(self, timestamp=None, relay=True):
        from config import SystemConfig
        from tests.test_spaceagent_frame import SpaceAgentFrameTests as fixture
        cfg = SystemConfig()
        cfg.I = cfg.J = 2
        cfg._update_bandwidth_params()
        cfg.channel_backend = 'spaceagent'
        cfg.spaceagent_root = os.environ['SPACEAGENT_ROOT']
        cfg.spaceagent_scenario = {
            'timestamp': timestamp or fixture.FRAME_1, 'cells': fixture.CELLS,
            'satellite_id': fixture.SATELLITE, 'relay_uav_id': fixture.RELAY,
            'nodes': fixture.NODE_SPECS,
        }
        cfg.use_uav_relay = relay
        cfg.sim_frames = 2
        cfg.hidden_dim = 16
        cfg.online_training_enabled = False
        return cfg

    def physical_config(self, near_bs=False, target_db=None, b_sat=None,
                        b_c=None, relay=None, bs_latitude=None):
        cfg = self.config(relay=(not near_bs) if relay is None else relay)
        scenario = cfg.spaceagent_scenario
        scenario['relay_uav_id'] = 'TEST_RELAY'
        nodes = [dict(id='TEST_RELAY', type='uav', latitude_deg=22.5,
                      longitude_deg=114., altitude_m=100.)]
        for i, (bs, users) in enumerate(scenario['cells'].items()):
            latitude = (bs_latitude if bs_latitude is not None
                        else (22.501 + i * .002 if near_bs else 38.))
            nodes.append(dict(id=bs, type='ground_station',
                              latitude_deg=latitude,
                              longitude_deg=114., altitude_m=50.))
            for j, user in enumerate(users):
                nodes.append(dict(id=user, type='user',
                                  latitude_deg=22.5 + (1 + 2*i + j)*.0004,
                                  longitude_deg=114.0002, altitude_m=1.5))
        scenario['nodes'] = nodes
        if b_sat is not None:
            cfg.B_sat = b_sat
        elif near_bs:
            cfg.B_sat = 400000
        if b_c is not None:
            cfg.B_c = b_c
        cfg._update_bandwidth_params()
        if target_db is not None:
            self._tune_relay_snr(cfg, target_db)
        return cfg

    def _tune_relay_snr(self, cfg, target_db):
        from core.env import SAGINEnvironment
        env = SAGINEnvironment(cfg)
        env.generate_channel_states()
        reference = env.current_platform_frame['reference_relay_link']
        cfg.G_rx_sat_dbi += target_db - reference['snr_db']

    def test_mtd_ranks_users_after_shared_power_is_finalized(self):
        from core.agents.baselines import MTDAgent
        from core.env import SAGINEnvironment
        from main import run_simulation

        cfg = self.physical_config(b_sat=60e6, b_c=9e6)
        cfg.J, cfg.sim_frames = 3, 1
        cfg._update_bandwidth_params()
        scenario = cfg.spaceagent_scenario
        scenario['cells'] = {bs: users + (f'{bs}_UE_3',)
                             for bs, users in scenario['cells'].items()}
        nodes = {node['id']: node for node in scenario['nodes']}
        for (bs, users), bs_lat, ue_lats in zip(
                scenario['cells'].items(), (22.501, 38.),
                ((22.5004, 22.5055, 22.525), (22.5012, 22.5016, 22.5008))):
            nodes[bs]['latitude_deg'] = bs_lat
            for user, lat in zip(users, ue_lats):
                nodes[user] = dict(id=user, type='user', latitude_deg=lat,
                                   longitude_deg=114.0002, altitude_m=1.5)
        scenario['nodes'] = list(nodes.values())
        self._tune_relay_snr(cfg, 3. + 10 * np.log10(5.))
        workload = np.array([[8.4, 8.0, 6.3], [9., 9., 9.]]) * 1e6

        probe = SAGINEnvironment(cfg)
        _, reference_sat, _ = probe.generate_channel_states()
        self.assertAlmostEqual(probe.current_uavr_power, 2.)
        np.testing.assert_array_equal(
            np.argsort(workload[0] / reference_sat[0])[:2], [2, 1])

        env, _ = run_simulation(cfg, MTDAgent, preset_L=workload[None],
                                seed=19, policy_seed=29)
        decision = env.history['platform_frames'][0]['decision']
        self.assertAlmostEqual(decision['relay_power_w'], 10.)
        sat = np.asarray(decision['R_sat_bps'])
        times = workload / sat
        np.testing.assert_allclose(
            times[0], [2.91639542, 3.33081638, 4.74547363], atol=1e-7, rtol=0)
        self.assertTrue(np.all(times + decision['propagation_s'] <= cfg.tau))
        bs_arrivals = (workload[0] / np.asarray(decision['R_bs_bps'])[0]
                       + env.current_platform_bs_delay[0])
        self.assertTrue(np.all(bs_arrivals <= cfg.tau))
        selected = [[True, True, False], [True, True, True]]
        np.testing.assert_array_equal(decision['satellite_selected'], selected)
        np.testing.assert_allclose(decision['satellite_transmission_s'],
                                   np.where(selected, times, 0.))
        self.assertEqual(env.history['R_sat_min'], [sat.min()])
        self.assertEqual(env.history['R_sat_max'], [sat.max()])

    def test_satellite_path_falls_back_to_timely_direct_per_user(self):
        from unittest.mock import patch
        from core.agents.baselines import COBAgent, MTDAgent
        from core.agents.lda_agent import LDAAgent
        from core.env import SAGINEnvironment
        from main import run_simulation

        cfg = self.physical_config(b_sat=40e6)
        cfg.sim_frames = 1
        cfg.G_tx_ue_dbi = 28.681785235743668
        scenario = cfg.spaceagent_scenario
        scenario['minimum_snr_db'] = -20.
        scenario['nodes'][0]['longitude_deg'] = 114.002
        self._tune_relay_snr(cfg, 3. + 10 * np.log10(5.))
        workload = np.array([[9882421.954845257, 0.], [0., 0.]])

        def path_budgets(frame, user_index, second):
            direct = [link for link in frame['links']
                      if link['kind'] == 'ue_leo'][user_index]
            first = [link for link in frame['links']
                     if link['kind'] == 'ue_uav'][user_index]
            direct_delay = direct['propagation_delay_s']
            relay_delay = max(direct_delay, first['propagation_delay_s']
                              + second['propagation_delay_s'])
            self.assertTrue(all(link['communication_available']
                                for link in (direct, first, second)))
            snr_direct, snr_first, snr_second = (
                10 ** (link['snr_db'] / 10) for link in (direct, first, second))
            cooperative = cfg.bw_per_user_sat / 2 * np.log2(
                1 + snr_direct + snr_first * snr_second / (1 + snr_second))
            relay_rate = min(cooperative, first['capacity_bps'] / 2,
                             second['capacity_bps'] / 2) / (cfg.I * cfg.J)
            return (direct['capacity_bps'], direct_delay), (relay_rate, relay_delay)

        cfg.use_uav_relay = False
        control, _ = run_simulation(cfg, COBAgent, preset_L=workload[None],
                                    seed=19, policy_seed=29)
        control_decision = control.history['platform_frames'][0]['decision']
        cfg.use_uav_relay = True
        for agent in (LDAAgent, COBAgent, MTDAgent):
            with self.subTest(agent=agent.__name__):
                env, _ = run_simulation(cfg, agent, preset_L=workload[None],
                                        seed=19, policy_seed=29)
                frame = env.history['platform_frames'][0]
                decision, second = frame['decision'], frame['links'][-1]
                self.assertAlmostEqual(second['tx_power_w'], 2.)
                direct, relay = path_budgets(frame, 0, second)
                arrivals = [workload[0, 0] / rate + delay
                            for rate, delay in (direct, relay)]
                np.testing.assert_allclose(
                    arrivals, [4.999999532, 5.000000468], atol=1e-9, rtol=0)
                self.assertLess(arrivals[0], cfg.tau)
                self.assertGreater(arrivals[1], cfg.tau)
                self.assertTrue(decision['satellite_selected'][0][0])
                self.assertFalse(decision['relay_used'][0][0])
                self.assertAlmostEqual(decision['R_sat_bps'][0][0], direct[0])
                self.assertAlmostEqual(decision['propagation_s'][0][0], direct[1])
                self.assertAlmostEqual(decision['satellite_transmission_s'][0][0],
                                       workload[0, 0] / direct[0], places=12)
                self.assertEqual(decision['satellite_transmission_s'],
                                 control_decision['satellite_transmission_s'])
                self.assertEqual(decision['relay_energy_j'], 0.)
                self.assertEqual(env.history['uavr_energy'], [0.])
                service_bound = (cfg.tau - arrivals[0]) * cfg.f_max_Sat / cfg.phi
                self.assertLessEqual(workload[0, 0] - env.Q_sat[0, 0], service_bound)
                np.testing.assert_allclose(env.Q_sat, control.Q_sat, rtol=0, atol=1e-8)

        # Bring the second user closer to the UAV for a mixed-path frame.
        other_user = next(iter(scenario['cells'].values()))[1]
        next(node for node in scenario['nodes']
             if node['id'] == other_user)['longitude_deg'] = 114.002
        workload[0, 1] = 6e6
        env, _ = run_simulation(cfg, COBAgent, preset_L=workload[None],
                                seed=19, policy_seed=29)
        frame = env.history['platform_frames'][0]
        decision, second = frame['decision'], frame['links'][-1]
        np.testing.assert_array_equal(decision['relay_used'][0], [False, True])
        np.testing.assert_array_equal(decision['satellite_selected'][0], [True, True])
        _, relay = path_budgets(frame, 1, second)
        relay_time = workload[0, 1] / relay[0]
        self.assertLess(relay_time + relay[1], cfg.tau)
        self.assertAlmostEqual(decision['satellite_transmission_s'][0][1], relay_time)
        self.assertLess(env.Q_sat[0, 1], workload[0, 1])
        energy = second['tx_power_w'] * relay_time / (2 * cfg.I * cfg.J)
        self.assertGreater(energy, 0.)
        self.assertAlmostEqual(decision['relay_energy_j'], energy)
        self.assertAlmostEqual(env.current_uavr_energy, energy)

        direct, relay = path_budgets(frame, 0, frame['reference_relay_link'])
        workload[0] = [max(rate * (cfg.tau - delay)
                           for rate, delay in (direct, relay)) + 1., 0.]
        env = SAGINEnvironment(cfg)
        with patch('main.SAGINEnvironment', return_value=env):
            with self.assertRaisesRegex(ValueError, 'no available offload link'):
                run_simulation(cfg, COBAgent, preset_L=workload[None],
                               seed=19, policy_seed=29)
        self.assertEqual(env.current_uavr_power, 10.)
        self.assertEqual(env.frame_count, 0)
        self.assertFalse(np.any(env.Q_total))
        self.assertEqual(env.history['platform_frames'], [])

    def test_actual_workload_escalates_shared_relay_power(self):
        from core.agents.lda_agent import LDAAgent
        from core.agents.baselines import COBAgent, MTDAgent
        from core.env import SAGINEnvironment
        from main import run_simulation
        target_db = 3. + 10 * np.log10(5.)
        heavy = np.array([np.full((2, 2), 12e6), np.zeros((2, 2))])
        feasible = np.array([np.full((2, 2), 6e6), np.zeros((2, 2))])

        def check_frames(cfg, env, expected_power):
            frame = env.history['platform_frames'][0]
            decision = frame['decision']
            relay = frame['links'][-1]
            self.assertAlmostEqual(decision['relay_power_w'], expected_power)
            self.assertAlmostEqual(relay['tx_power_w'], expected_power)
            self.assertTrue(np.all(decision['relay_used']))
            self.assertTrue(np.all(decision['satellite_selected']))
            times = np.asarray(decision['satellite_transmission_s'])
            prop = np.asarray(decision['propagation_s'])
            self.assertTrue(np.all(times + prop <= cfg.tau * (1 + 1e-12)))
            first = np.asarray([
                link['capacity_bps'] for link in frame['links']
                if link['kind'] == 'ue_uav'])
            rates = np.asarray(decision['R_sat_bps']).ravel()
            np.testing.assert_array_less(
                rates * 2 * cfg.I * cfg.J,
                np.minimum(first, relay['capacity_bps']) * (1 + 1e-12))
            self.assertAlmostEqual(
                decision['relay_energy_j'],
                expected_power * times.sum() / (2 * cfg.I * cfg.J))

        for agent in (LDAAgent, COBAgent, MTDAgent):
            with self.subTest(agent=agent.__name__, workload='heavy'):
                cfg = self.physical_config(target_db=target_db, b_sat=40e6)
                env, _ = run_simulation(
                    cfg, agent, preset_L=heavy, seed=19, policy_seed=29)
                check_frames(cfg, env, env.uavr_opt.p_max_w)
            with self.subTest(agent=agent.__name__, workload='feasible'):
                cfg = self.physical_config(target_db=target_db, b_sat=40e6)
                env, _ = run_simulation(
                    cfg, agent, preset_L=feasible, seed=19, policy_seed=29)
                check_frames(cfg, env, 2.0)

        # A near BS can carry the same heavy task, so the relay budget stays low.
        cfg = self.physical_config(
            near_bs=True, relay=True, target_db=target_db, b_sat=40e6)
        env, _ = run_simulation(
            cfg, COBAgent, preset_L=heavy, seed=19, policy_seed=29)
        decision = env.history['platform_frames'][0]['decision']
        self.assertAlmostEqual(decision['relay_power_w'], 2.0)
        self.assertFalse(np.any(decision['satellite_selected']))

        # Even the maximum legal power cannot meet this deadline: reject.
        infeasible = np.array([np.full((2, 2), 1e9), np.zeros((2, 2))])
        cfg = self.physical_config(target_db=target_db, b_sat=40e6)
        with self.assertRaisesRegex(ValueError, 'no available'):
            run_simulation(
                cfg, COBAgent, preset_L=infeasible, seed=19, policy_seed=29)

        # Re-reading the same finalized frame returns the same rates and does
        # not append a second set of budget-history entries.
        env = SAGINEnvironment(cfg)
        env.generate_channel_states()
        history_length = len(env.history['R_sat_max'])
        first = env.finalize_platform_budget(heavy[0])
        second = env.finalize_platform_budget(heavy[0])
        for a, b in zip(first, second):
            np.testing.assert_array_equal(a, b)
        reread = env.generate_channel_states()
        for a, b in zip(first, reread):
            np.testing.assert_array_equal(a, b)
        self.assertEqual(len(env.history['R_sat_max']), history_length)

    def test_bs_arrival_time_bounds_service_and_energy(self):
        from core.agents.lda_agent import LDAAgent
        from core.agents.baselines import COBAgent, MTDAgent
        from core.env import SAGINEnvironment
        from main import run_simulation
        from unittest.mock import patch

        cfg = self.physical_config(
            relay=False, b_c=1.6e6, bs_latitude=22.56)
        cfg.sim_frames = 1
        probe = SAGINEnvironment(cfg)
        bs, _, _ = probe.generate_channel_states()
        delays = probe.current_platform_bs_delay
        availability = cfg.tau - delays - 0.002
        self.assertTrue(np.all(availability > 0))
        workload = bs * availability
        preset = np.array([workload])
        service_upper = cfg.I * cfg.f_max_BS * 0.002 / cfg.phi

        for agent_type in (LDAAgent, COBAgent, MTDAgent):
            captured = []
            original_step = SAGINEnvironment.step

            def recording_step(self, action, L_t, _step=original_step):
                captured.append((action, np.array(L_t, copy=True)))
                return _step(self, action, L_t)

            with self.subTest(agent=agent_type.__name__), patch.object(
                    SAGINEnvironment, 'step', recording_step):
                env, _ = run_simulation(
                    cfg, agent_type, preset_L=preset, seed=19, policy_seed=29)
            action, L_t = captured[0]
            frame = env.history['platform_frames'][0]
            links = {(link['source']['id'], link['target']['id']): link
                     for link in frame['links'] if link['kind'] == 'ue_bs'}
            frame_delays = np.array([
                [links[(user, base)]['propagation_delay_s'] for user in users]
                for base, users in cfg.spaceagent_scenario['cells'].items()])
            np.testing.assert_allclose(frame_delays, delays)
            actual_rates = np.asarray(frame['decision']['R_bs_bps'])
            arrival = L_t / actual_rates + frame_delays
            np.testing.assert_allclose(arrival, cfg.tau - 0.002)
            self.assertTrue(np.all(
                (action['l'] == 0) & (action['b'] == 1)))
            old_occupied = np.asarray(
                action['details']['old_bs_occupied'])[:, None]
            available = np.maximum(
                0, cfg.tau - np.maximum(arrival, old_occupied))
            f_bs = np.asarray(action['f_bs'])
            bound = np.minimum(L_t, f_bs * available / cfg.phi)
            processed = np.asarray(action['details']['l_proc_bs'])
            np.testing.assert_allclose(
                processed, bound, rtol=1e-12, atol=1e-6)
            self.assertLessEqual(
                processed.sum(), service_upper * (1 + 1e-12) + 1e-6)
            np.testing.assert_allclose(
                action['details']['e_bs_new'],
                np.sum(cfg.kappa1 * cfg.phi * f_bs**2 * processed, axis=1))
            self.assertTrue(np.all(
                f_bs.sum(axis=1) <= cfg.f_max_BS * (1 + 1e-9)))
            np.testing.assert_allclose(
                env.Q_bs, np.maximum(0, L_t - processed), atol=1e-5)

        # Positive old-occupancy case: the policy must reserve the larger
        # existing BS service time, not just the new packet's arrival time.
        env = SAGINEnvironment(cfg)
        bs, sat, prop = env.generate_channel_states()
        workload = bs * (cfg.tau - env.current_platform_bs_delay - 0.002)
        env.Q_bs[:] = 5e6
        env.L_BS_left_prev_vec[:] = 5e6
        env.T_BS_left_prev[:] = 4.999
        agent = COBAgent(cfg)
        local = np.zeros((2, 2), dtype=int)
        all_bs = np.ones((2, 2), dtype=int)
        action = agent._evaluate_fixed_action(
            env, workload, bs, sat, prop, local, all_bs)
        f_bs = np.asarray(action['f_bs'])
        bound = np.minimum(workload, f_bs * (cfg.tau - 4.999) / cfg.phi)
        np.testing.assert_allclose(
            action['details']['l_proc_bs'], bound, rtol=1e-12, atol=1e-6)
        old_service = np.asarray(action['details']['l_proc_old_bs'])
        env.step(action, workload)
        np.testing.assert_allclose(
            env.Q_bs,
            np.maximum(0, 5e6 + workload
                       - action['details']['l_proc_bs'] - old_service),
            atol=1e-5)

    def test_real_relay_power_capacity_and_accounting(self):
        from unittest.mock import patch
        from core.agents.lda_agent import LDAAgent
        from core.agents.baselines import COBAgent, MTDAgent
        from main import run_simulation
        workload = np.array([np.full((2, 2), 12e6), np.zeros((2, 2))])
        for target in (3., 3. + 10*np.log10(5)):
            cfg = self.physical_config(target_db=target)
            for agent in (LDAAgent, COBAgent, MTDAgent):
                with self.subTest(target=target, agent=agent.__name__), patch(
                        'core.optimizers.uavr_optimizer.UAVRelayOptimizer.optimize_power',
                        return_value=2.):
                    env, _ = run_simulation(cfg, agent, preset_L=workload,
                                            seed=19, policy_seed=29)
                    frame = env.history['platform_frames'][0]
                    decision = frame['decision']
                    relay = frame['links'][-1]
                    self.assertAlmostEqual(decision['relay_power_w'], 10. if target == 3. else 2.)
                    self.assertTrue(relay['communication_available'])
                    self.assertTrue(np.all(decision['relay_used']))
                    self.assertTrue(np.all(decision['satellite_selected']))
                    first = [x for x in frame['links'] if x['kind'] == 'ue_uav']
                    rates = np.asarray(decision['R_sat_bps']).ravel()
                    for rate, hop in zip(rates, first):
                        self.assertLessEqual(rate * 8, min(hop['capacity_bps'], relay['capacity_bps']) * (1 + 1e-12))
                    times = np.asarray(decision['satellite_transmission_s'])
                    self.assertLessEqual(times.sum() / 8, cfg.tau / 2)
                    self.assertAlmostEqual(decision['relay_energy_j'], decision['relay_power_w'] * times.sum() / (2 * cfg.I * cfg.J))
                    self.assertEqual(len(env.history['platform_frames']), 2)

    def test_relay_below_threshold_and_zero_power(self):
        from core.env import SAGINEnvironment
        cfg = self.physical_config(target_db=-3.)
        env = SAGINEnvironment(cfg)
        _, sat, _ = env.generate_channel_states()
        self.assertFalse(env.current_platform_frame['reference_relay_link']['communication_available'])
        self.assertFalse(np.any(env.current_platform_relay))
        self.assertTrue(np.all(sat == 0))
        env = SAGINEnvironment(self.physical_config(target_db=3.))
        env.uavr_opt.p_max_w = 0.
        _, sat, _ = env.generate_channel_states()
        self.assertEqual(env.current_uavr_power, 0.)
        self.assertFalse(np.any(env.current_platform_relay))
        self.assertTrue(np.all(sat == 0))

    def test_relay_first_hop_can_be_the_limit(self):
        from unittest.mock import patch
        from core.env import SAGINEnvironment
        cfg = self.physical_config(target_db=3. + 10*np.log10(5))
        cfg.B_c = 400000
        cfg._update_bandwidth_params()
        with patch('core.optimizers.uavr_optimizer.UAVRelayOptimizer.optimize_power',
                   return_value=2.):
            env = SAGINEnvironment(cfg)
            _, sat, _ = env.generate_channel_states()
        frame = env.current_platform_frame
        second = frame['links'][-1]['capacity_bps']
        first = [x['capacity_bps'] for x in frame['links'] if x['kind'] == 'ue_uav']
        self.assertTrue(all(capacity < second for capacity in first))
        self.assertTrue(np.all(env.current_platform_relay))
        self.assertTrue(np.all(sat.ravel() * 8 <= np.asarray(first) * (1 + 1e-12)))

    def test_frame_arrival_reroute_and_boundary(self):
        from core.env import SAGINEnvironment
        from core.agents.lda_agent import LDAAgent
        from core.agents.baselines import COBAgent, MTDAgent
        from main import run_simulation
        cfg = self.physical_config(near_bs=True)
        workload = np.array([np.full((2, 2), 12e6), np.zeros((2, 2))])
        for agent in (LDAAgent, COBAgent, MTDAgent):
            env, _ = run_simulation(cfg, agent, preset_L=workload, seed=19, policy_seed=29)
            self.assertFalse(np.any(env.history['platform_frames'][0]['decision']['satellite_selected']))
        unreachable = self.physical_config(near_bs=False)
        unreachable.use_uav_relay = False
        unreachable.B_sat = 400000
        unreachable._update_bandwidth_params()
        for agent in (LDAAgent, COBAgent, MTDAgent):
            with self.assertRaisesRegex(ValueError, 'no available'):
                run_simulation(unreachable, agent, preset_L=workload, seed=19, policy_seed=29)
        env = SAGINEnvironment(cfg)
        bs, sat, prop = env.generate_channel_states()
        self.assertTrue(np.all(12e6 / sat + prop > cfg.tau))
        agent = COBAgent(cfg)
        local = np.zeros((2, 2), dtype=int)
        boundary = sat * (cfg.tau - prop)
        ok_bs, ok_sat = env.platform_route_feasibility(boundary * (1 - 1e-10), bs, sat, prop)
        self.assertTrue(np.all(ok_sat))
        _, late_sat = env.platform_route_feasibility(boundary * (1 + 1e-10), bs, sat, prop)
        self.assertFalse(np.any(late_sat))
        with self.assertRaisesRegex(ValueError, 'no available'):
            agent._evaluate_fixed_action(env, workload[0], np.zeros_like(bs), sat, prop, local, local)
        self.assertEqual(env.frame_count, 0)
        self.assertFalse(np.any(env.Q_total))
        action = agent._evaluate_fixed_action(env, workload[0], bs, sat, prop, local, local)
        self.assertTrue(np.all(action['b'] == 1))
        action['b'][:] = 0
        with self.assertRaisesRegex(ValueError, 'unavailable'):
            env.step(action, workload[0])
        self.assertEqual(env.frame_count, 0)
        timely = boundary * (1 - 1e-10)
        action = agent._evaluate_fixed_action(env, timely, bs, sat, prop, local, local)
        self.assertTrue(np.all(action['b'] == 0))
        env.step(action, timely)
        self.assertEqual(env.frame_count, 1)

    def test_frame_reuse_reset_and_disabled_relay(self):
        from core.env import SAGINEnvironment
        env = SAGINEnvironment(self.config(relay=False))
        first = env.generate_channel_states()
        for a, b in zip(first, env.generate_channel_states()):
            np.testing.assert_array_equal(a, b)
        self.assertEqual(env.current_uavr_power, 0)
        self.assertEqual(env.current_platform_frame['links'][-1]['tx_power_w'], 0)
        self.assertTrue(np.any(first[1] == 0))
        env.reset()
        for a, b in zip(first, env.generate_channel_states()):
            np.testing.assert_array_equal(a, b)

    def test_selected_relay_energy_matches_action_and_frame(self):
        from core.env import SAGINEnvironment
        from core.agents.baselines import COBAgent
        env = SAGINEnvironment(self.config())
        bs, sat, prop = env.generate_channel_states()
        self.assertGreater(env.current_uavr_power, 0)
        self.assertTrue(np.any(env.current_platform_relay))
        workload = np.full((2, 2), 12e6)
        local = np.zeros((2, 2), dtype=int)
        b = np.where(sat > 0, 0, 1)
        action = COBAgent(env.cfg)._evaluate_fixed_action(
            env, workload, bs, sat, prop, local, b)
        expected = env.current_uavr_power * np.sum(np.divide(
            workload, sat, out=np.zeros_like(sat),
            where=(action['b'] == 0) & env.current_platform_relay & (sat > 0))) / (2 * env.cfg.I * env.cfg.J)
        env.step(action, workload)
        self.assertAlmostEqual(env.current_uavr_energy, expected)
        self.assertAlmostEqual(env.history['platform_frames'][0]['decision']['relay_energy_j'], expected)
        second = env.generate_channel_states()
        self.assertEqual(env.current_platform_frame['timestamp'], '2026-09-29T12:33:05Z')
        self.assertFalse(np.array_equal(sat, second[1]))

    def test_unavailable_routes_and_infeasible_tasks(self):
        from core.env import SAGINEnvironment
        from core.agents.baselines import COBAgent, MTDAgent
        from core.agents.lda_agent import LDAAgent
        env = SAGINEnvironment(self.config())
        _, _, prop = env.generate_channel_states()
        workload = np.full((2, 2), 12e6)
        bs = np.array([[0., 10e6], [10e6, 10e6]])
        sat = np.array([[10e6, 0.], [0., 0.]])
        for agent_type in (COBAgent, MTDAgent, LDAAgent):
            agent = agent_type(env.cfg)
            action = agent.select_action(env, workload, bs, sat, prop)
            self.assertEqual(action['b'][0, 0], 0)
            self.assertEqual(action['b'][0, 1], 1)
            with self.assertRaisesRegex(ValueError, 'no available'):
                agent.select_action(env, workload, np.zeros((2, 2)), np.zeros((2, 2)), prop)
        self.assertEqual(env.frame_count, 0)
        self.assertFalse(np.any(env.Q_total))

    def test_normal_entry_lda_and_cob_reproduce(self):
        from core.agents.lda_agent import LDAAgent
        from core.agents.baselines import COBAgent
        from main import run_simulation
        frames = []
        for agent in (LDAAgent, COBAgent):
            env, _ = run_simulation(self.config(), agent, seed=42, policy_seed=42)
            frames.append(env.history['platform_frames'])
            self.assertEqual(len(env.history['platform_frames']), 2)
            self.assertEqual(env.history['platform_frames'][1]['timestamp'], '2026-09-29T12:33:05Z')
            self.assertTrue(np.all(np.isfinite(env.Q_total)))
        for lda_frame, cob_frame in zip(*frames):
            self.assertEqual(lda_frame['links'], cob_frame['links'])

    def test_invalid_mapping_and_missing_trajectory_fail(self):
        from core.env import SAGINEnvironment
        cfg = self.config()
        cfg.I = 3
        with self.assertRaisesRegex(ValueError, 'ordered cells'):
            SAGINEnvironment(cfg)
        env = SAGINEnvironment(self.config(timestamp='2026-09-29T13:00:00Z'))
        with self.assertRaisesRegex(ValueError, 'trajectory range'):
            env.generate_channel_states()
        self.assertEqual(env.frame_count, 0)

    def test_invisible_satellite(self):
        from core.env import SAGINEnvironment
        from tests.test_spaceagent_frame import SpaceAgentFrameTests as fixture
        env = SAGINEnvironment(self.config(timestamp=fixture.INVISIBLE, relay=False))
        _, sat, _ = env.generate_channel_states()
        np.testing.assert_array_equal(sat, np.zeros((2, 2)))


class PhysicalAccountingTests(unittest.TestCase):
    def test_action_exposes_old_new_bs_feedback_components(self):
        cfg, env, agent = bookkeeping_fixture()
        env.L_BS_left_prev_vec[:] = 5e6
        env.Q_bs[:] = env.L_BS_left_prev_vec
        action, _ = fixed_action(env, agent, workload=10e6)
        details = action['details']
        np.testing.assert_allclose(
            details['e_bs_total'], details['e_bs_old'] + details['e_bs_new'])
        self.assertEqual(np.asarray(details['e_bs_old']).shape, (cfg.I,))
        self.assertEqual(np.asarray(details['old_bs_occupied']).shape, (cfg.I,))

    def test_budgeted_old_bs_time_is_recomputed_before_decision(self):
        cfg, env, _ = bookkeeping_fixture()
        cfg.old_bs_policy = 'budgeted'
        cfg.old_bs_energy_budget_fraction = 0.5
        env.L_BS_left_prev_vec[:] = 30e6
        env.Q_bs[:] = env.L_BS_left_prev_vec
        env.T_BS_left_prev[:] = (
            cfg.phi * env.L_BS_left_prev_vec.sum(axis=1) / cfg.f_max_BS)
        legacy_time = env.T_BS_left_prev.copy()
        _, _, expected_time = old_bs_service(
            cfg, env.L_BS_left_prev_vec, env.E_BS)

        env.prepare_frame()

        np.testing.assert_allclose(env.T_BS_left_prev, expected_time)
        self.assertGreater(env.T_BS_left_prev[0], legacy_time[0])

    def test_continuation_budgeted_tracks_surviving_backlog_age_and_share(self):
        cfg, env, agent = bookkeeping_fixture()
        cfg.old_bs_policy = 'continuation_budgeted'
        cfg.continuation_old_bs_energy_budget_fraction = 0.75
        env.L_BS_left_prev_vec[:] = 100e6
        env.Q_bs[:] = env.L_BS_left_prev_vec
        env.old_bs_backlog_age[:] = 2.0
        env.prepare_frame()
        action, L = fixed_action(env, agent)
        plan_shares = action['details']['old_bs_frequency_shares'].copy()
        env.step(action, L)
        surviving = action['details']['l_left_old_bs'] > 1e-9
        np.testing.assert_allclose(
            env.old_bs_backlog_age[surviving], 3.0)
        np.testing.assert_allclose(
            env.old_bs_previous_shares[surviving], plan_shares[surviving])

    def test_continuation_inherits_current_frequency_for_new_residual(self):
        from config import SystemConfig
        from core.env import SAGINEnvironment
        from core.agents.lda_agent import LDAAgent

        cfg = SystemConfig()
        cfg.I, cfg.J, cfg.use_uav_relay = 1, 2, False
        cfg.old_bs_policy = 'continuation_budgeted'
        cfg.continuation_old_bs_energy_budget_fraction = 0.75
        cfg._update_bandwidth_params()
        env = SAGINEnvironment(cfg)
        env.current_snr_ue_leo = np.ones((1, 2))
        agent = LDAAgent.__new__(LDAAgent)
        agent.cfg = cfg
        env.prepare_frame()
        workload = np.full((1, 2), 100e6)
        local = np.zeros((1, 2), dtype=int)
        bs_mask = np.ones((1, 2), dtype=bool)
        sat_mask = np.zeros((1, 2), dtype=bool)
        f_bs = np.array([[1e8, 2e8]])
        score, details = agent.calculate_objective(
            env, workload, local, bs_mask, sat_mask, f_bs,
            np.zeros((1, 2)), np.full((1, 2), cfg.f_max_UE),
            np.zeros((1, 2)), np.full((1, 2), cfg.tau),
            old_bs_plan=env.current_old_bs_plan,
        )
        action = {'l': local, 'b': np.ones((1, 2)), 'f_bs': f_bs,
                  'G1': score, 'details': details}
        env.step(action, workload)
        np.testing.assert_allclose(
            env.old_bs_previous_shares, [[1 / 3, 2 / 3]])
        np.testing.assert_allclose(env.old_bs_backlog_age, [[1, 1]])

    def test_satellite_backlog_has_single_source(self):
        _,env,_ = bookkeeping_fixture()
        env.sat_ledger = [np.array([[10e6]])]
        np.testing.assert_allclose(env.Q_sat_total,env.Q_sat_pending)
        np.testing.assert_allclose(env.Q_sat,np.array([[10e6]]))

    def test_old_satellite_tail_respects_per_satellite_energy_budget(self):
        cfg,env,_ = bookkeeping_fixture()
        env.sat_ledger = [np.array([[50e6]])]
        plan = env.prepare_frame()
        self.assertLessEqual(max(plan['energies']),cfg.E_max_Sat*(1+1e-9))

    def test_scored_old_satellite_energy_belongs_to_current_frame(self):
        _,env,agent = bookkeeping_fixture()
        env.sat_ledger = [np.array([[80e6]])]
        action,L = fixed_action(env,agent)
        scored_energy = action['details']['e_sat']
        env.step(action,L)
        self.assertAlmostEqual(scored_energy,env.current_e_sat_old)

    def test_new_satellite_is_not_duplicated_in_energy_denominator(self):
        cfg,env,agent = bookkeeping_fixture()
        action,L = fixed_action(env,agent,workload=100e6,sat_frequency=1e9)
        env.step(action,L)
        self.assertEqual(env.history['active_sat_count'][-1],1)
        self.assertAlmostEqual(env.history['E_virt_sat'][-1],action['details']['e_sat'])
        self.assertLessEqual(env.history['E_sat_node_max'][-1],cfg.E_max_Sat*(1+1e-6))

    def test_uncleared_bs_debt_remains_in_physical_ledger(self):
        _,env,agent = bookkeeping_fixture()
        env.Q_bs[:] = 205e6
        env.L_BS_left_prev_vec[:] = 205e6
        env.T_BS_left_prev[:] = env.cfg.tau
        action,L = fixed_action(env,agent)
        env.step(action,L)
        np.testing.assert_allclose(env.L_BS_left_prev_vec,env.Q_bs)

    def test_reported_drift_equals_lyapunov_difference(self):
        _,env,agent = bookkeeping_fixture()
        env.Q_bs[:] = 5e6
        env.L_BS_left_prev_vec[:] = 5e6
        env.sat_ledger = [np.array([[8e6]])]
        before = lyapunov_value(env.Q_bs, env.Q_sat, env.E_BS)
        combined_queue_value = 0.5 * np.sum(env.Q_total ** 2)
        independent_queue_value = 0.5 * (
            np.sum(env.Q_bs ** 2) + np.sum(env.Q_sat ** 2)
        )
        self.assertNotAlmostEqual(combined_queue_value, independent_queue_value)
        action,L = fixed_action(env,agent)
        env.step(action,L)
        after = lyapunov_value(env.Q_bs, env.Q_sat, env.E_BS)
        self.assertAlmostEqual(env.history['Drift'][-1],after-before)

    def test_independent_queue_drift_decomposition_and_upper_bound(self):
        _,env,agent = bookkeeping_fixture()
        env.Q_bs[:] = 5e6
        env.L_BS_left_prev_vec[:] = 5e6
        env.sat_ledger = [np.array([[8e6]])]
        action,L = fixed_action(env,agent,workload=10e6,sat_frequency=1e8)
        details = action['details']

        terms = drift_decomposition(
            env.Q_bs, env.Q_sat, env.E_BS,
            details['queue_delta_bs'], details['queue_delta_sat'],
            details['energy_delta_bs'],
        )
        self.assertAlmostEqual(
            terms['queue_linear'], details['objective_terms']['queue_raw']
        )
        self.assertAlmostEqual(
            terms['energy_linear'], details['objective_terms']['energy_raw']
        )
        self.assertAlmostEqual(
            terms['quadratic'], details['drift_bound_quadratic']
        )
        self.assertAlmostEqual(
            terms['upper_bound'], details['lyapunov_drift_upper_bound']
        )
        weights = objective_coefficients(env.cfg)
        normalized_terms = drift_decomposition(
            env.Q_bs, env.Q_sat, env.E_BS,
            details['queue_delta_bs'], details['queue_delta_sat'],
            details['energy_delta_bs'],
            queue_weight=weights['queue'], energy_weight=weights['energy'],
        )
        self.assertAlmostEqual(
            normalized_terms['queue_linear'],
            details['objective_terms']['queue_weighted'],
        )
        self.assertAlmostEqual(
            normalized_terms['energy_linear'],
            details['objective_terms']['energy_weighted'],
        )
        self.assertAlmostEqual(
            normalized_terms['quadratic'],
            details['normalized_drift_bound_quadratic'],
        )

        env.step(action,L)
        drift = env.history['Drift'][-1]
        upper = env.history['lyapunov_drift_upper_bound'][-1]
        self.assertLessEqual(drift, upper + 1e-9 * max(1.0, abs(upper)))
        normalized_drift = env.history['normalized_Drift'][-1]
        normalized_upper = env.history['normalized_lyapunov_drift_upper_bound'][-1]
        self.assertLessEqual(
            normalized_drift,
            normalized_upper + 1e-9 * max(1.0, abs(normalized_upper)),
        )

    def test_random_independent_queue_updates_satisfy_drift_inequality(self):
        rng = np.random.RandomState(20260908)
        for _ in range(1000):
            q_bs = rng.uniform(0.0, 20e6, (3, 10))
            q_sat = rng.uniform(0.0, 20e6, (3, 10))
            e_bs = rng.uniform(0.0, 5000.0, 3)
            delta_bs = rng.uniform(-25e6, 25e6, (3, 10))
            delta_sat = rng.uniform(-25e6, 25e6, (3, 10))
            delta_energy = rng.uniform(-500.0, 500.0, 3)

            before = lyapunov_value(q_bs, q_sat, e_bs)
            after = lyapunov_value(
                np.maximum(0.0, q_bs + delta_bs),
                np.maximum(0.0, q_sat + delta_sat),
                np.maximum(0.0, e_bs + delta_energy),
            )
            upper = drift_decomposition(
                q_bs, q_sat, e_bs,
                delta_bs, delta_sat, delta_energy,
            )['upper_bound']
            tolerance = 1e-12 * max(1.0, abs(after - before), abs(upper))
            self.assertLessEqual(after - before, upper + tolerance)

    def test_queue_conservation_for_bs_and_satellite(self):
        _,env,agent = bookkeeping_fixture()
        env.Q_bs[:] = 5e6
        env.L_BS_left_prev_vec[:] = 5e6
        env.sat_ledger = [np.array([[8e6]])]
        q_before = env.Q_total.copy()
        action,L = fixed_action(env,agent,workload=10e6,sat_frequency=1e8)
        arrival = L.copy()
        service = action['details']['l_proc_old_bs'] + action['details']['l_proc_sat']
        service += env.current_q_sat_reduction_mat
        env.step(action,L)
        np.testing.assert_allclose(env.Q_total,q_before+arrival-service,atol=1e-6)


if __name__ == '__main__':
    unittest.main()
