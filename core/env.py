import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from core.channels.bs_channel import BSChannel
from core.channels.satellite_channel import SatelliteChannel
from core.channels.uavr_channel import SimplifiedUAVRelayChannel
from core.optimizers.uavr_optimizer import UAVRelayOptimizer
from utils.lyapunov import lyapunov_drift_from_states, lyapunov_value
from utils.objective import objective_coefficients
from utils.old_bs import continuation_budgeted_old_service, old_bs_service


class SAGINEnvironment:
    """
    物理环境模拟器：负责维护队列、能量、信道状态以及记录历史。
    核心创新：引入“基于矩阵延迟账本的跨帧状态摊销机制”，严防跨回合数据污染。
    """

    def __init__(self, cfg):
        self.cfg = cfg
        self.bs_channel = BSChannel(cfg)
        self.sat_channel = SatelliteChannel(cfg)
        self.uavr_channel = SimplifiedUAVRelayChannel(cfg)
        self.uavr_opt = UAVRelayOptimizer(cfg)

        # 记录每帧的UAVr最优发射功率和能耗
        self.current_uavr_power = 0.0
        self.current_uavr_energy = 0.0

        # 存储当前帧的信道状态供step()使用
        self.current_d_bs = None
        self.current_h_sq = None
        self.current_snr_ue_leo = None

        # 平台后端的帧预算。参考预算先由无工作量的生成接口给出，真实
        # L_t 到达后只落实一次；复读同一帧不会重复记账。
        self.current_platform_bs_delay = None
        self.current_platform_relay = None
        self._platform_base = None
        self._platform_reference_power = None
        self._platform_reference_rates = None
        self._platform_budget_workload = None

        # 记录天空中所有正在飞离的“旧卫星”的剩余任务量
        # 列表中存储的是形状为 (I, J) 的 numpy 矩阵，确保每个用户的积压被精准追踪
        self.sat_ledger = []
        self.sat_ledger_ids = []

        # 记录当前帧自然流逝所清算的旧卫星总能耗和各用户队列减少量，供 Agent 读取
        self.current_e_sat_old = 0.0
        self.current_q_sat_reduction_mat = np.zeros((cfg.I, cfg.J))
        self.T_Sat_left_prev = 0.0
        self.current_sat_energy_limit = float(cfg.E_max_Sat)
        self.current_sat_old_left = 0.0
        self._sat_frame_plan = None

        self._space_adapter = None
        if getattr(cfg, 'channel_backend', 'legacy') == 'spaceagent':
            self._init_spaceagent()
        elif getattr(cfg, 'channel_backend', 'legacy') != 'legacy':
            raise ValueError('unknown channel backend')
        self.reset()

    @property
    def current_satellite_id(self):
        scenario = getattr(self, '_space_scenario', None)
        if isinstance(scenario, dict) and scenario.get('satellite_id'):
            return str(scenario['satellite_id'])
        return 'default_sat'

    @property
    def Q_sat_pending(self):
        """所有旧卫星账本中仍未完成的任务量之和, shape (I, J)"""
        total = np.zeros((self.cfg.I, self.cfg.J))
        for mat in self.sat_ledger:
            total += mat
        return total

    @property
    def Q_sat_total(self):
        """兼容旧调用：卫星积压只来自账本，不再重复叠加。"""
        return self.Q_sat_pending

    @property
    def Q_sat(self):
        """卫星物理队列，严格由逐颗卫星账本派生。"""
        return self.Q_sat_pending

    @property
    def Q_total(self):
        return self.Q_bs + self.Q_sat

    def reset(self):
        """重置环境状态，确立物理世界的“大爆炸”奇点"""
        I, J = self.cfg.I, self.cfg.J
        self.Q_bs = np.zeros((I, J))

        self.E_BS = np.zeros(I)

        self.T_BS_left_prev = np.zeros(I)
        self.L_BS_left_prev_vec = np.zeros((I, J))
        self.old_bs_backlog_age = np.zeros((I, J))
        self.old_bs_previous_shares = np.zeros((I, J))
        self.current_old_bs_plan = None

        self.history = {
            'Q_total': [], 'Q_bs': [], 'Q_sat': [],
            'PAoI': [], 'Cost': [], 'E_virt_bs': [], 'E_virt_sat': [],
            'E_queue_bs_max': [], 'Loss': [], 'Drift': [], 'Reward': [],
            'R_bs_max': [], 'R_bs_min': [], 'R_sat_max': [], 'R_sat_min': [],
            'uavr_energy': [], 'lyapunov_value': [], 'drift_bound_quadratic': [],
            'lyapunov_drift_upper_bound': [],
            'normalized_lyapunov_value': [], 'normalized_Drift': [],
            'normalized_drift_bound_quadratic': [],
            'normalized_lyapunov_drift_upper_bound': [],
            'E_sat_total': [], 'E_sat_node_max': [], 'active_sat_count': []
        }
        self.frame_count = 0
        self.current_platform_frame = None
        self.current_platform_rates = None
        self.current_platform_bs_delay = None
        self.current_platform_relay = None
        self._platform_base = None
        self._platform_reference_power = None
        self._platform_reference_rates = None
        self._platform_budget_workload = None
        if getattr(self, '_space_adapter', None) is not None:
            self.history['platform_frames'] = []

        # 🚨【关键修复：清空飞行账本】🚨
        # 严防上一局积压在天上的残余卫星变成“幽灵”带入新一局
        self.sat_ledger = []
        self.sat_ledger_ids = []
        self.current_e_sat_old = 0.0
        self.current_q_sat_reduction_mat = np.zeros((I, J))
        self.T_Sat_left_prev = 0.0
        self.current_sat_energy_limit = float(self.cfg.E_max_Sat)
        self.current_sat_old_left = 0.0
        self._sat_frame_plan = None

    def _completion_cleanup_tol(self):
        mode = getattr(self.cfg, 'completion_accounting_mode', 'legacy')
        if mode == 'unified':
            return float(getattr(self.cfg, 'completion_tolerance_bits', 1e-6))
        if mode == 'legacy':
            return 1e-9
        raise ValueError(f'invalid completion_accounting_mode: {mode!r}')

    def prepare_frame(self):
        """Plan old-satellite service for this frame without mutating queues.

        Old satellites are independent of the current offloading decision, so
        this plan is available to every candidate at the same decision epoch.
        """
        if self._sat_frame_plan is not None:
            return self._sat_frame_plan
        if self.cfg.old_bs_policy == 'continuation_budgeted':
            self.current_old_bs_plan = continuation_budgeted_old_service(
                self.cfg,
                self.L_BS_left_prev_vec,
                self.old_bs_previous_shares,
                self.old_bs_backlog_age,
                self.cfg.continuation_old_bs_energy_budget_fraction,
            )
            self.T_BS_left_prev = self.current_old_bs_plan['occupied'].copy()
        elif self.cfg.old_bs_policy in ('energy_aware', 'budgeted'):
            self.current_old_bs_plan = None
            _, _, self.T_BS_left_prev = old_bs_service(
                self.cfg, self.L_BS_left_prev_vec, self.E_BS)
        else:
            self.current_old_bs_plan = None

        sat_model = getattr(self.cfg, 'sat_resource_model', 'multi_sat_ledger')
        if sat_model not in ('multi_sat_ledger', 'single_sat_shared'):
            raise ValueError(f'invalid sat_resource_model: {sat_model!r}')
        unified = getattr(self.cfg, 'completion_accounting_mode', 'legacy') == 'unified'
        cleanup_tol = self._completion_cleanup_tol()

        phi, tau = self.cfg.phi, self.cfg.tau
        f_limit_energy = (self.cfg.E_max_Sat / (self.cfg.kappa2 * tau)) ** (1 / 3)
        f_effective = min(self.cfg.f_max_Sat, f_limit_energy)
        max_process = f_effective * tau / phi
        service = np.zeros((self.cfg.I, self.cfg.J))
        remaining, remaining_ids, energies = [], [], []
        zeroed_old_sat_count = 0
        zeroed_old_sat_max_raw_bits = 0.0
        current_sat_id = self.current_satellite_id

        if sat_model == 'multi_sat_ledger':
            for leftover in self.sat_ledger:
                total = float(np.sum(leftover))
                if total <= cleanup_tol:
                    continue
                processed = min(total, max_process)
                processed_mat = leftover * (processed / total)
                raw_remain = np.maximum(0.0, leftover - processed_mat)
                if unified:
                    zeroed = (raw_remain > 0.0) & (raw_remain <= cleanup_tol)
                    if np.any(zeroed):
                        zeroed_old_sat_count += int(np.count_nonzero(zeroed))
                        zeroed_old_sat_max_raw_bits = max(
                            zeroed_old_sat_max_raw_bits,
                            float(np.max(raw_remain[zeroed])),
                        )
                    remain = np.where(raw_remain <= cleanup_tol, 0.0, raw_remain)
                    processed_mat = leftover - remain
                else:
                    remain = raw_remain
                service += processed_mat
                # Use exactly the frequency required over one frame. It cannot
                # exceed f_effective, so every old satellite respects E_max_Sat.
                frequency = phi * processed / tau
                energy = self.cfg.kappa2 * phi * frequency ** 2 * processed
                if energy > self.cfg.E_max_Sat * (1 + 1e-9):
                    raise RuntimeError("Old-satellite energy constraint violated")
                energies.append(float(energy))
                if np.sum(remain) > cleanup_tol:
                    remaining.append(remain)
            self.T_Sat_left_prev = 0.0
            self.current_sat_energy_limit = float(self.cfg.E_max_Sat)
            self.current_sat_old_left = 0.0
            self._sat_frame_plan = {
                'service': service,
                'remaining': remaining,
                'remaining_ids': [],
                'energies': energies,
                'energy_total': float(np.sum(energies)),
                'ledger_loads': [float(np.sum(x)) for x in self.sat_ledger],
                'sat_resource_model': sat_model,
                'current_sat_id': current_sat_id,
                'occupied': 0.0,
                'energy_remaining': float(self.cfg.E_max_Sat),
                'old_left_current_sat': 0.0,
                'current_sat_old_energy': 0.0,
                'current_sat_old_frequency': 0.0,
                'current_sat_old_service': np.zeros((self.cfg.I, self.cfg.J)),
                'current_sat_old_remaining': np.zeros((self.cfg.I, self.cfg.J)),
                'other_sat_energies': list(energies),
                'other_sat_frequencies': [],
                'zeroed_old_sat_count': zeroed_old_sat_count,
                'zeroed_old_sat_max_raw_bits': zeroed_old_sat_max_raw_bits,
            }
        else:
            # Single-satellite shared resource model: all historical backlog on
            # current_sat_id shares one f_max_Sat and E_max_Sat budget with new
            # tasks arriving on current_sat_id (old-first clearing, symmetric to BS).
            ledger_ids = (
                list(self.sat_ledger_ids)
                if len(self.sat_ledger_ids) == len(self.sat_ledger)
                else [current_sat_id] * len(self.sat_ledger)
            )
            same_sat_old = np.zeros((self.cfg.I, self.cfg.J))
            other_entries = []
            for sat_id, leftover in zip(ledger_ids, self.sat_ledger):
                if sat_id == current_sat_id:
                    same_sat_old += leftover
                else:
                    other_entries.append((sat_id, leftover))

            other_energies = []
            other_frequencies = []
            for sat_id, leftover in other_entries:
                total = float(np.sum(leftover))
                if total <= cleanup_tol:
                    continue
                processed = min(total, max_process)
                processed_mat = leftover * (processed / total)
                raw_remain = np.maximum(0.0, leftover - processed_mat)
                if unified:
                    zeroed = (raw_remain > 0.0) & (raw_remain <= cleanup_tol)
                    if np.any(zeroed):
                        zeroed_old_sat_count += int(np.count_nonzero(zeroed))
                        zeroed_old_sat_max_raw_bits = max(
                            zeroed_old_sat_max_raw_bits,
                            float(np.max(raw_remain[zeroed])),
                        )
                    remain = np.where(raw_remain <= cleanup_tol, 0.0, raw_remain)
                    processed_mat = leftover - remain
                else:
                    remain = raw_remain
                service += processed_mat
                frequency = phi * processed / tau
                energy = self.cfg.kappa2 * phi * frequency ** 2 * processed
                if energy > self.cfg.E_max_Sat * (1 + 1e-9):
                    raise RuntimeError("Old-satellite energy constraint violated")
                other_energies.append(float(energy))
                other_frequencies.append(float(frequency))
                energies.append(float(energy))
                if np.sum(remain) > cleanup_tol:
                    remaining.append(remain)
                    remaining_ids.append(sat_id)

            same_total = float(np.sum(same_sat_old))
            current_sat_old_service = np.zeros((self.cfg.I, self.cfg.J))
            current_sat_old_remaining = np.zeros((self.cfg.I, self.cfg.J))
            occupied = 0.0
            current_sat_old_energy = 0.0
            current_sat_old_frequency = 0.0
            if same_total > cleanup_tol:
                processed = min(same_total, max_process)
                processed_mat = same_sat_old * (processed / same_total)
                raw_remain = np.maximum(0.0, same_sat_old - processed_mat)
                if unified:
                    zeroed = (raw_remain > 0.0) & (raw_remain <= cleanup_tol)
                    if np.any(zeroed):
                        zeroed_old_sat_count += int(np.count_nonzero(zeroed))
                        zeroed_old_sat_max_raw_bits = max(
                            zeroed_old_sat_max_raw_bits,
                            float(np.max(raw_remain[zeroed])),
                        )
                    remain = np.where(raw_remain <= cleanup_tol, 0.0, raw_remain)
                    processed_mat = same_sat_old - remain
                else:
                    remain = raw_remain
                current_sat_old_service = processed_mat
                current_sat_old_remaining = remain
                service += processed_mat
                current_sat_old_frequency = float(f_effective)
                occupied = float(min(tau, phi * processed / f_effective))
                current_sat_old_energy = float(
                    self.cfg.kappa2 * phi * (f_effective ** 2) * processed
                )
                if current_sat_old_energy > self.cfg.E_max_Sat * (1 + 1e-9):
                    raise RuntimeError("Old-satellite energy constraint violated")
                current_sat_old_energy = min(current_sat_old_energy, float(self.cfg.E_max_Sat))
                energies.append(current_sat_old_energy)
                if np.sum(remain) > cleanup_tol:
                    remaining.append(remain)
                    remaining_ids.append(current_sat_id)

            energy_remaining = max(0.0, float(self.cfg.E_max_Sat) - current_sat_old_energy)
            if energy_remaining <= 1e-12 * float(self.cfg.E_max_Sat):
                energy_remaining = 0.0
            old_left_current_sat = float(np.sum(current_sat_old_remaining))
            self.T_Sat_left_prev = occupied
            self.current_sat_energy_limit = energy_remaining
            self.current_sat_old_left = old_left_current_sat
            self._sat_frame_plan = {
                'service': service,
                'remaining': remaining,
                'remaining_ids': remaining_ids,
                'energies': energies,
                'energy_total': float(np.sum(energies)),
                'ledger_loads': [float(np.sum(x)) for x in self.sat_ledger],
                'sat_resource_model': sat_model,
                'current_sat_id': current_sat_id,
                'occupied': occupied,
                'energy_remaining': energy_remaining,
                'old_left_current_sat': old_left_current_sat,
                'current_sat_old_energy': current_sat_old_energy,
                'current_sat_old_frequency': current_sat_old_frequency,
                'current_sat_old_service': current_sat_old_service,
                'current_sat_old_remaining': current_sat_old_remaining,
                'other_sat_energies': other_energies,
                'other_sat_frequencies': other_frequencies,
                'zeroed_old_sat_count': zeroed_old_sat_count,
                'zeroed_old_sat_max_raw_bits': zeroed_old_sat_max_raw_bits,
            }

        self.current_q_sat_reduction_mat = service
        self.current_e_sat_old = self._sat_frame_plan['energy_total']
        return self._sat_frame_plan

    def _init_spaceagent(self):
        from spaceagentenv import SpaceEnvironment
        from core.channels.spaceagent_frame import (
            LdaRadioConfig, SpaceAgentFrameAdapter, register_static_nodes)

        cfg = self.cfg
        if not cfg.spaceagent_root or not cfg.spaceagent_scenario:
            raise ValueError('spaceagent_root and spaceagent_scenario are required')
        scenario = cfg.spaceagent_scenario
        if isinstance(scenario, (str, Path)):
            scenario = json.loads(Path(scenario).read_text(encoding='utf-8'))
        cells = scenario['cells']
        if not isinstance(cells, dict) or len(cells) != cfg.I or any(
                len(users) != cfg.J for users in cells.values()):
            raise ValueError('scenario must specify I ordered cells with J users each')
        users = [user for group in cells.values() for user in group]
        if len(set(users)) != len(users):
            raise ValueError('scenario users must be unique')
        start = datetime.fromisoformat(scenario['timestamp'].replace('Z', '+00:00'))
        if start.tzinfo is None or start.utcoffset() != timedelta(0):
            raise ValueError('scenario timestamp must be UTC')
        self._space_scenario, self._space_start = scenario, start
        platform = SpaceEnvironment(Path(cfg.spaceagent_root))
        register_static_nodes(platform, scenario.get('nodes', []))
        self._space_adapter = SpaceAgentFrameAdapter(
            platform, LdaRadioConfig.from_system_config(cfg), relay_tx_power_w=1.0,
            minimum_elevation_deg=scenario.get('minimum_elevation_deg', 10.0),
            minimum_snr_db=scenario.get('minimum_snr_db', 0.0))

    def _platform_task_fits(self, workload, rate, delay):
        """Whether each task reaches its node by tau with a real link budget."""
        duration = np.divide(
            workload, rate, out=np.full_like(workload, np.inf, dtype=float),
            where=rate > 0)
        return (workload <= 0) | ((rate > 0) & (duration + delay <= self.cfg.tau))

    def _platform_relay_rates(self, relay, workload=None):
        """Derive per-user satellite rates from one real uav_leo budget."""
        cfg = self.cfg
        base = self._platform_base
        relay_snr = (10 ** (relay['snr_db'] / 10)
                     if relay['communication_available'] else 0.0)
        cooperative = self.uavr_channel.calculate_cooperative_diversity_rate(
            base['direct_snr'], base['first_snr'], relay_snr,
            cfg.B_sat / (cfg.I * cfg.J))
        # Fixed user time division (1/(I*J) each) and two half-duplex phases.
        # Platform capacities are already per-user bounds, so the second hop
        # and the first-hop bottleneck are enforced after those shares.
        hop_limit = np.minimum(base['first'], relay['capacity_bps']) / 2
        cooperative = np.minimum(cooperative, hop_limit) / (cfg.I * cfg.J)
        relay_delay = base['first_delay'] + relay['propagation_delay_s']
        combined_delay = np.where(
            base['direct_snr'] > 0,
            np.maximum(base['direct_delay'], relay_delay), relay_delay)
        use_relay = ((base['first_snr'] > 0) & (relay_snr > 0)
                     & (cooperative > base['direct']))
        if workload is not None:
            relay_ok = self._platform_task_fits(workload, cooperative, combined_delay)
            direct_ok = self._platform_task_fits(
                workload, base['direct'], base['direct_delay'])
            use_relay &= relay_ok | ~direct_ok
        sat = np.where(use_relay, cooperative, base['direct'])
        prop = np.where(use_relay, combined_delay, base['direct_delay'])
        return sat, prop, use_relay

    def _apply_platform_relay(self, power, relay, rates):
        sat, prop, use_relay = rates
        frame = self.current_platform_frame
        frame['links'][-1] = relay
        frame['scenario']['relay_tx_power_w'] = power
        frame['decision'] = {
            'relay_power_w': power,
            'relay_used': use_relay.tolist(),
            'R_bs_bps': self._platform_base['bs'].tolist(),
            'R_sat_bps': sat.tolist(),
            'propagation_s': prop.tolist(),
        }
        self.current_uavr_power = power
        self.current_platform_relay = use_relay
        self.current_platform_rates = (self._platform_base['bs'], sat, prop)

    def _record_platform_rates_history(self):
        bs, sat, _ = self.current_platform_rates
        for key, value in (('R_bs_max', np.max(bs)), ('R_bs_min', np.min(bs)),
                           ('R_sat_max', np.max(sat)),
                           ('R_sat_min', np.min(sat))):
            self.history[key].append(value)

    def _update_platform_rates_history(self):
        if not self.history['R_sat_max']:
            return
        bs, sat, _ = self.current_platform_rates
        self.history['R_bs_max'][-1] = np.max(bs)
        self.history['R_bs_min'][-1] = np.min(bs)
        self.history['R_sat_max'][-1] = np.max(sat)
        self.history['R_sat_min'][-1] = np.min(sat)

    def _platform_workload_needs_high_power(self, workload, sat, prop):
        """Only raise relay power when no other route can carry the task."""
        base = self._platform_base
        local_ok = workload <= (self.cfg.f_max_UE * self.cfg.tau
                                / self.cfg.phi)
        bs_ok = self._platform_task_fits(
            workload, base['bs'], base['bs_delay'])
        direct_ok = self._platform_task_fits(
            workload, base['direct'], base['direct_delay'])
        sat_ok = self._platform_task_fits(workload, sat, prop)
        critical = (workload > 0) & ~(local_ok | bs_ok | direct_ok)
        return bool(np.any(critical & ~sat_ok))

    def platform_rates_match(self, R_bs, R_sat, T_prop):
        """True when the caller passed the generated reference/final budget."""
        passed = (np.asarray(R_bs), np.asarray(R_sat), np.asarray(T_prop))
        for candidate in (self.current_platform_rates,
                          self._platform_reference_rates):
            if candidate is not None and all(
                    np.array_equal(np.asarray(a), np.asarray(b))
                    for a, b in zip(candidate, passed)):
                return True
        return False

    def platform_bs_transmission_time(self, workload, rate):
        """UE->BS arrival time: L/R plus this frame's per-user propagation.

        Legacy channels keep the historical transmission-only semantics
        because ``current_platform_bs_delay`` is only set by the platform
        adapter.
        """
        duration = np.divide(
            workload, rate, out=np.zeros_like(
                np.asarray(workload, dtype=float)), where=rate > 0)
        if self.current_platform_bs_delay is not None:
            duration = duration + self.current_platform_bs_delay
        return duration

    def finalize_platform_budget(self, L_t):
        """Apply this frame's actual workload to the relay power budget once."""
        if getattr(self, '_space_adapter', None) is None:
            return self.current_platform_rates
        if self.current_platform_frame is None or self.current_platform_rates is None:
            self._generate_platform_frame()
        workload = np.asarray(L_t, dtype=float)
        if workload.shape != (self.cfg.I, self.cfg.J):
            raise ValueError('workload shape does not match platform frame')
        if (self._platform_budget_workload is not None
                and np.array_equal(self._platform_budget_workload, workload)):
            return tuple(value.copy() for value in self.current_platform_rates)

        power = self._platform_reference_power
        frame, scenario = self.current_platform_frame, self._space_scenario
        relay = frame['links'][-1]
        if power != self.current_uavr_power:
            relay = self._space_adapter.evaluate_link(
                'uav_leo', scenario['relay_uav_id'], scenario['satellite_id'],
                frame['timestamp'], relay_tx_power_w=power)
        rates = self._platform_relay_rates(relay, workload)
        sat, prop, _ = rates
        high_power = float(self.uavr_opt.p_max_w)
        if 0 < power < high_power and self._platform_workload_needs_high_power(
                workload, sat, prop):
            power = high_power
            relay = self._space_adapter.evaluate_link(
                'uav_leo', scenario['relay_uav_id'], scenario['satellite_id'],
                frame['timestamp'], relay_tx_power_w=power)
            rates = self._platform_relay_rates(relay, workload)
        self._apply_platform_relay(power, relay, rates)
        self._update_platform_rates_history()
        self._platform_budget_workload = workload.copy()
        return tuple(value.copy() for value in self.current_platform_rates)

    def _generate_platform_frame(self):
        if self.current_platform_frame is not None:
            return tuple(value.copy() for value in self.current_platform_rates)
        cfg, scenario = self.cfg, self._space_scenario
        timestamp = self._space_start + timedelta(seconds=self.frame_count * cfg.tau)
        frame = self._space_adapter.evaluate_frame(
            timestamp, scenario['cells'], scenario['satellite_id'],
            scenario['relay_uav_id'], relay_tx_power_w=self.uavr_opt.p_max_w)
        shape = (cfg.I, cfg.J)
        indices = {user: (i, j) for i, users in enumerate(scenario['cells'].values())
                   for j, user in enumerate(users)}
        records = {kind: np.empty(shape, dtype=object)
                   for kind in ('ue_bs', 'ue_leo', 'ue_uav')}
        for link in frame['links']:
            if link['kind'] == 'uav_leo':
                relay = link
            else:
                records[link['kind']][indices[link['source']['id']]] = link

        def values(kind, field):
            return np.array([[records[kind][i, j][field] for j in range(cfg.J)]
                             for i in range(cfg.I)], dtype=float)

        def snr(kind):
            return np.array([[10 ** (r['snr_db'] / 10) if r['communication_available']
                              else 0.0 for r in row] for row in records[kind]])

        bs = values('ue_bs', 'capacity_bps')
        direct = values('ue_leo', 'capacity_bps')
        direct_snr, first_snr = snr('ue_leo'), snr('ue_uav')
        relay_snr = (10 ** (relay['snr_db'] / 10)
                     if relay['communication_available'] else 0.0)
        power = 0.0
        if cfg.use_uav_relay and relay_snr > 0 and np.any(first_snr > 0):
            noise = 10 ** ((relay['noise_power_dbm'] - 30) / 10)
            power = float(self.uavr_opt.optimize_power(
                cfg.L_mean, cfg.tau - float(np.mean(values('ue_leo', 'propagation_delay_s'))),
                cfg.B_sat / (cfg.I * cfg.J), float(np.mean(direct_snr)),
                float(np.mean(first_snr)),
                relay_snr * noise / self.uavr_opt.p_max_w, noise))
        relay = self._space_adapter.evaluate_link(
            'uav_leo', scenario['relay_uav_id'], scenario['satellite_id'],
            timestamp, relay_tx_power_w=power)
        if power > 0 and not relay['communication_available']:
            # The maximum-power budget already passed the platform gate.
            power = self.uavr_opt.p_max_w
            relay = self._space_adapter.evaluate_link(
                'uav_leo', scenario['relay_uav_id'], scenario['satellite_id'],
                timestamp, relay_tx_power_w=power)
        frame['reference_relay_link'] = frame['links'][-1]
        self._platform_base = {
            'bs': bs, 'direct': direct,
            'direct_snr': direct_snr, 'first_snr': first_snr,
            'first': values('ue_uav', 'capacity_bps'),
            'bs_delay': values('ue_bs', 'propagation_delay_s'),
            'direct_delay': values('ue_leo', 'propagation_delay_s'),
            'first_delay': values('ue_uav', 'propagation_delay_s'),
        }
        self.current_platform_bs_delay = self._platform_base['bs_delay']
        self._platform_reference_power = power
        self._platform_budget_workload = None
        self.current_platform_frame = frame
        self._apply_platform_relay(power, relay, self._platform_relay_rates(relay))
        self._platform_reference_rates = tuple(
            value.copy() for value in self.current_platform_rates)
        self._record_platform_rates_history()
        return tuple(value.copy() for value in self.current_platform_rates)

    def generate_channel_states(self):
        """生成本帧的信道状态"""
        if getattr(self, '_space_adapter', None) is not None:
            return self._generate_platform_frame()
        I, J = self.cfg.I, self.cfg.J
        d_bs = np.random.uniform(self.cfg.d_min, self.cfg.d_max, (I, J))
        R_bs = self.bs_channel.calculate_uplink_rate(d_bs)

        d_ue_leo = np.full((I, J), self.cfg.H_sat)
        # 衰落样本独立生成：直连 UE-LEO 与中继 UAV-LEO 为独立信道
        # UAV-LEO 使用专用的轻度 Shadowed-Rician 参数 (b=0.1, Omega=1.5, m=25)
        h_sq_direct = self.sat_channel.generate_channel_gain_samples(I * J).reshape(I, J)
        h_sq_relay = self.uavr_channel.generate_uav_leo_channel_samples(I * J).reshape(I, J)

        # ===== 动态UAV发射功率优化 =====
        # 计算平均数据量和最大容忍延迟
        D_avg = self.cfg.L_mean
        T_prop_avg = self.cfg.H_sat / self.cfg.c
        T_max = self.cfg.tau - T_prop_avg

        # 计算UE-UAVr距离 (Pure LoS)
        d_ue_uavr = np.sqrt(d_bs ** 2 + self.uavr_channel.H_UAV ** 2)

        # 计算各链路SNR

        # UE-UAVr SNR (Pure LoS, sub-6 GHz)
        snr_ue_uavr = self.uavr_channel.calculate_ue_uavr_snr(d_ue_uavr, self.cfg.p_tx)

        # UE-LEO SNR (Ka-band, Shadowed-Rician) — 统一由 SatelliteChannel 计算
        snr_ue_leo = self.sat_channel.calculate_snr(d_ue_leo, h_sq_direct)

        # UAVr-LEO 完整信道增益 (包含 Ka 路径损耗 + 天线增益 + 小尺度衰落)
        d_uavr_leo = self.cfg.H_sat - self.uavr_channel.H_UAV
        h_gain_uavr_leo_complete = self.uavr_channel.calculate_uavr_leo_channel_gain(
            d_uavr_leo, h_sq_relay
        )

        # 保存直连UE-LEO信噪比供step()使用
        self.current_snr_ue_leo = snr_ue_leo.copy()

        if self.cfg.use_uav_relay:
            # 调用优化器计算最优UAV发射功率
            optimal_uavr_power = self.uavr_opt.optimize_power(
                D_avg, T_max, self.cfg.bw_per_user_sat,
                np.mean(snr_ue_leo), np.mean(snr_ue_uavr),
                np.mean(h_gain_uavr_leo_complete), self.cfg.sigma2
            )
            self.current_uavr_power = optimal_uavr_power
            self.current_d_bs = d_bs.copy()
            self.current_h_sq = h_sq_relay.copy()

            # UAV中继增强卫星速率
            R_sat = self.uavr_channel.calculate_enhanced_sat_rate(
                d_bs, h_sq_relay, snr_ue_leo,
                self.cfg.p_tx, self.cfg.bw_per_user_sat,
                p_tx_uavr_w=optimal_uavr_power
            )
        else:
            # 无UAV中继：仅使用直连UE-LEO链路
            self.current_uavr_power = 0.0
            self.current_d_bs = d_bs.copy()
            self.current_h_sq = np.zeros_like(h_sq_relay)
            R_sat = self.cfg.bw_per_user_sat * np.log2(1.0 + snr_ue_leo)

        # 传播时延 (UE -> LEO 直接链路, 用于传输时间计算)
        T_prop = d_ue_leo / self.cfg.c

        self.history['R_bs_max'].append(np.max(R_bs))
        self.history['R_bs_min'].append(np.min(R_bs))
        self.history['R_sat_max'].append(np.max(R_sat))
        self.history['R_sat_min'].append(np.min(R_sat))

        return R_bs, R_sat, T_prop

    def platform_route_feasibility(self, workload, bs, sat, prop):
        return (self._platform_task_fits(workload, bs, self.current_platform_bs_delay),
                self._platform_task_fits(workload, sat, prop))

    def step(self, action, L_t):
        if getattr(self, '_space_adapter', None) is not None:
            if self.current_platform_frame is None:
                raise RuntimeError('generate platform frame before step')
            self.finalize_platform_budget(L_t)
            bs, sat, prop = self.current_platform_rates
            bs_ok, sat_ok = self.platform_route_feasibility(L_t, bs, sat, prop)
            invalid = ((action['l'] == 0) & (L_t > 0) &
                       (((action['b'] == 1) & ~bs_ok) |
                        ((action['b'] == 0) & ~sat_ok)))
            if np.any(invalid):
                raise ValueError('action uses an unavailable platform link')
        self.frame_count += 1
        sat_plan = self.prepare_frame()
        q_bs_before = self.Q_bs.copy()
        q_sat_before = self.Q_sat.copy()
        e_before = self.E_BS.copy()

        # ==========================================================
        # 2. 解析动作与队列更新
        # ==========================================================
        details = action['details']
        l_vec = action['l']
        b_vec = action['b']

        mask_bs = (l_vec == 0) & (b_vec == 1)
        mask_sat = (l_vec == 0) & (b_vec == 0)

        # BS Queue: Q(t+1) = max(0, Q(t) + Arrival - Service)
        service_bs_total = details['l_proc_bs'] + details['l_proc_old_bs']
        arrival_bs = np.where(mask_bs, L_t, 0.0)
        self.Q_bs = np.maximum(0, self.Q_bs + arrival_bs - service_bs_total)

        # ==========================================================
        # 3. UAV中继能耗计算 (LEO卸载分支)
        # ==========================================================
        L_to_sat = np.where(mask_sat, L_t, 0.0)

        if getattr(self, '_space_adapter', None) is not None:
            actual_R_sat = self.current_platform_rates[1]
            actual_T_tran_sat = np.divide(
                L_to_sat, actual_R_sat, out=np.zeros_like(L_to_sat, dtype=float),
                where=mask_sat & (actual_R_sat > 0))
            uavr_energy = self.current_uavr_power * np.sum(
                np.where(self.current_platform_relay,
                         actual_T_tran_sat / (2 * self.cfg.I * self.cfg.J), 0.0))
            self.current_platform_frame['decision']['relay_energy_j'] = float(uavr_energy)
            self.current_platform_frame['decision']['satellite_selected'] = mask_sat.tolist()
            self.current_platform_frame['decision']['satellite_transmission_s'] = actual_T_tran_sat.tolist()
            self.history['platform_frames'].append(self.current_platform_frame)
            self.current_platform_frame = None
            self.current_platform_rates = None
            self._platform_budget_workload = None
        elif self.cfg.use_uav_relay:
            # 用存储的最优UAV功率和信道样本计算实际传输速率
            bw_hz = self.cfg.bw_per_user_sat
            actual_R_sat = self.uavr_channel.calculate_enhanced_sat_rate(
                self.current_d_bs, self.current_h_sq, self.current_snr_ue_leo,
                self.cfg.p_tx, bw_hz,
                p_tx_uavr_w=self.current_uavr_power
            )
            actual_T_tran_sat = np.where(mask_sat & (actual_R_sat > 1e-9),
                                         L_to_sat / actual_R_sat, 0.0)
            uavr_energy = self.current_uavr_power * np.sum(actual_T_tran_sat)
        else:
            # 无UAV中继：使用直连速率
            actual_R_sat = self.cfg.bw_per_user_sat * np.log2(1.0 + self.current_snr_ue_leo)
            actual_T_tran_sat = np.where(mask_sat & (actual_R_sat > 1e-9),
                                         L_to_sat / actual_R_sat, 0.0)
            uavr_energy = 0.0
        self.current_uavr_energy = uavr_energy

        # ==========================================================
        # 4. 更新虚拟能量队列 E (Power Constraint)
        # ==========================================================
        e_bs_total = details['e_bs_total']
        self.E_BS = np.maximum(0.0, self.E_BS + e_bs_total - self.cfg.E_max_BS)
        self.history['E_queue_bs_max'].append(float(np.max(self.E_BS)))

        # ==========================================================
        # 5. 更新物理状态并记账
        # ==========================================================
        l_left_bs_next = details['l_left_bs_total']
        self.T_BS_left_prev = details.get('t_next_left_bs_scalar', np.zeros(self.cfg.I))

        if self.cfg.old_bs_policy == 'continuation_budgeted':
            old_remaining = np.asarray(details['l_left_old_bs'], dtype=float)
            new_remaining = np.asarray(details['l_left_bs'], dtype=float)
            continuing = old_remaining > 1e-9
            newly_waiting = (~continuing) & (new_remaining > 1e-9)
            self.old_bs_backlog_age = np.where(
                continuing, self.old_bs_backlog_age + 1.0,
                np.where(newly_waiting, 1.0, 0.0),
            )
            applied_shares = np.asarray(
                details.get('old_bs_frequency_shares',
                            np.zeros_like(self.old_bs_previous_shares)),
                dtype=float,
            )
            old_component = np.where(continuing, applied_shares, 0.0)
            old_component_sum = old_component.sum(axis=1, keepdims=True)
            old_component = np.divide(
                old_component, old_component_sum,
                out=np.zeros_like(old_component), where=old_component_sum > 0)

            # A current task that becomes old work inherits its actual current
            # BS-frequency share.  This is the first continuation boundary;
            # using workload proportions here would erase the preceding
            # decision before the policy ever had a chance to continue it.
            current_frequency = np.where(
                new_remaining > 1e-9,
                np.asarray(action.get('f_bs', np.zeros_like(new_remaining)),
                           dtype=float),
                0.0,
            )
            current_frequency_sum = current_frequency.sum(
                axis=1, keepdims=True)
            new_fallback_sum = new_remaining.sum(axis=1, keepdims=True)
            new_component = np.divide(
                current_frequency, current_frequency_sum,
                out=np.divide(
                    new_remaining, new_fallback_sum,
                    out=np.zeros_like(new_remaining),
                    where=new_fallback_sum > 0),
                where=current_frequency_sum > 0,
            )

            old_total = old_remaining.sum(axis=1, keepdims=True)
            new_total = new_remaining.sum(axis=1, keepdims=True)
            combined = old_component * old_total + new_component * new_total
            combined_sum = combined.sum(axis=1, keepdims=True)
            self.old_bs_previous_shares = np.divide(
                combined, combined_sum, out=np.zeros_like(combined),
                where=combined_sum > 0)

        cleanup_tol = self._completion_cleanup_tol()
        if np.sum(l_left_bs_next) > cleanup_tol:
            self.L_BS_left_prev_vec = l_left_bs_next.copy()
        else:
            self.L_BS_left_prev_vec = np.zeros((self.cfg.I, self.cfg.J))

        # 提交旧卫星服务计划，再加入本帧当前卫星的新残余。
        sat_model = sat_plan.get('sat_resource_model', 'multi_sat_ledger')
        l_left_sat_next = details['l_left_sat']
        if sat_model == 'single_sat_shared':
            current_sat_id = sat_plan['current_sat_id']
            next_ledger = []
            next_ids = []
            for sat_id, mat in zip(sat_plan['remaining_ids'], sat_plan['remaining']):
                if sat_id != current_sat_id:
                    next_ledger.append(mat.copy())
                    next_ids.append(sat_id)
            combined_current = sat_plan['current_sat_old_remaining'] + l_left_sat_next
            if np.sum(combined_current) > cleanup_tol:
                next_ledger.append(combined_current.copy())
                next_ids.append(current_sat_id)
            self.sat_ledger = next_ledger
            self.sat_ledger_ids = next_ids
        else:
            self.sat_ledger = [x.copy() for x in sat_plan['remaining']]
            self.sat_ledger_ids = []
            if np.sum(l_left_sat_next) > cleanup_tol:
                self.sat_ledger.append(l_left_sat_next.copy())

        # 运行时守恒检查：物理队列只能由“旧队列 + 新到达 - 本帧服务”得到。
        expected_q_bs = np.maximum(
            0.0, q_bs_before + arrival_bs - service_bs_total
        )
        expected_q_sat = np.maximum(
            0.0,
            q_sat_before + L_to_sat
            - sat_plan['service'] - details['l_proc_sat']
        )
        if not np.allclose(self.Q_bs, expected_q_bs, rtol=1e-9, atol=1e-5):
            raise RuntimeError("BS queue conservation violated")
        if not np.allclose(self.L_BS_left_prev_vec, self.Q_bs,
                           rtol=1e-9, atol=1e-5):
            raise RuntimeError("BS physical ledger and queue diverged")
        if not np.allclose(self.Q_sat, expected_q_sat, rtol=1e-9, atol=1e-5):
            raise RuntimeError("Satellite queue conservation violated")

        # ==========================================================
        # 5. 记录历史流水账 (用于画图)
        # ==========================================================
        self.history['Q_total'].append(np.mean(self.Q_total))
        self.history['Q_bs'].append(np.mean(self.Q_bs))
        self.history['Q_sat'].append(np.mean(self.Q_sat))
        self.history['Cost'].append(np.mean(details['paoi']))

        # 【修正 1：基站平均能耗】
        # 记录 1 个基站的平均瞬时能耗 (总能耗 / 基站数量 I)
        avg_e_bs_per_node = np.mean(details['e_bs_total'])
        self.history['E_virt_bs'].append(avg_e_bs_per_node)

        if sat_model == 'single_sat_shared':
            current_sat_energy = (
                float(sat_plan['current_sat_old_energy'])
                + float(details['e_sat_new'])
            )
            current_sat_processed = (
                float(np.sum(sat_plan['current_sat_old_service']))
                + float(np.sum(details['l_proc_sat']))
            )
            single_sat_max_bits = self.cfg.f_max_Sat * self.cfg.tau / self.cfg.phi
            if current_sat_processed > single_sat_max_bits * (1 + 1e-6):
                raise RuntimeError("Single-satellite compute capacity constraint violated")
            node_energies = list(sat_plan['other_sat_energies'])
            if current_sat_energy > 1e-12:
                node_energies.append(current_sat_energy)
            active_sat_count = sum(e > 1e-12 for e in node_energies)
        else:
            old_active = sum(e > 1e-12 for e in sat_plan['energies'])
            new_active = int(details['e_sat_new'] > 1e-12)
            active_sat_count = old_active + new_active
            node_energies = list(sat_plan['energies'])
            if new_active:
                node_energies.append(float(details['e_sat_new']))
        avg_e_sat_per_node = (details['e_sat'] / active_sat_count
                              if active_sat_count else 0.0)
        self.history['E_virt_sat'].append(avg_e_sat_per_node)
        self.history['E_sat_total'].append(details['e_sat'])
        max_sat_energy = max(node_energies, default=0.0)
        if max_sat_energy > self.cfg.E_max_Sat * (1 + 1e-6):
            raise RuntimeError("Per-satellite energy constraint violated")
        self.history['E_sat_node_max'].append(max_sat_energy)
        self.history['active_sat_count'].append(active_sat_count)

        lyapunov_before = lyapunov_value(q_bs_before, q_sat_before, e_before)
        lyapunov_after = lyapunov_value(self.Q_bs, self.Q_sat, self.E_BS)
        drift = lyapunov_drift_from_states(
            q_bs_before, q_sat_before, e_before,
            self.Q_bs, self.Q_sat, self.E_BS)
        drift_upper = float(details['lyapunov_drift_upper_bound'])
        drift_tolerance = max(
            1e-9 * max(1.0, abs(drift), abs(drift_upper)),
            16 * np.finfo(float).eps
            * (abs(lyapunov_before) + abs(lyapunov_after)),
        )
        if drift > drift_upper + drift_tolerance:
            raise RuntimeError("Independent-queue Lyapunov drift bound violated")
        self.history['lyapunov_value'].append(float(lyapunov_after))
        self.history['Drift'].append(drift)
        self.history['drift_bound_quadratic'].append(details['drift_bound_quadratic'])
        self.history['lyapunov_drift_upper_bound'].append(drift_upper)

        weights = objective_coefficients(self.cfg)
        normalized_before = lyapunov_value(
            q_bs_before, q_sat_before, e_before,
            queue_weight=weights['queue'], energy_weight=weights['energy'],
        )
        normalized_after = lyapunov_value(
            self.Q_bs, self.Q_sat, self.E_BS,
            queue_weight=weights['queue'], energy_weight=weights['energy'],
        )
        normalized_drift = lyapunov_drift_from_states(
            q_bs_before, q_sat_before, e_before,
            self.Q_bs, self.Q_sat, self.E_BS,
            queue_weight=weights['queue'], energy_weight=weights['energy'],
        )
        normalized_upper = float(details['normalized_lyapunov_drift_upper_bound'])
        normalized_tolerance = max(
            1e-9 * max(1.0, abs(normalized_drift), abs(normalized_upper)),
            # A one-frame difference may be tiny beside the accumulated
            # Lyapunov value.  This is a rounding floor, not a relaxed queue
            # or energy constraint.
            16 * np.finfo(float).eps
            * (abs(normalized_before) + abs(normalized_after)),
        )
        if normalized_drift > normalized_upper + normalized_tolerance:
            raise RuntimeError("Normalized Lyapunov drift bound violated")
        self.history['normalized_lyapunov_value'].append(normalized_after)
        self.history['normalized_Drift'].append(normalized_drift)
        self.history['normalized_drift_bound_quadratic'].append(
            details['normalized_drift_bound_quadratic']
        )
        self.history['normalized_lyapunov_drift_upper_bound'].append(
            normalized_upper
        )

        # UAV中继通信能耗记录 (可用于后续Penalty计算)
        self.history['uavr_energy'].append(self.current_uavr_energy)

        if 'G1' in action:
            self.history['Reward'].append(-action['G1'])
        self._sat_frame_plan = None
        self.current_old_bs_plan = None
