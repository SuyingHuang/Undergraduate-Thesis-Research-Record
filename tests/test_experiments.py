import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from tests.helpers import small_config, bookkeeping_fixture, fixed_action
from run_sweeps import (_find_convergence_frame, extract_metric_bundle, _ci95,
                        _aggregate_metric_rows, _scenario_hash, _paired_comparisons,
                        _apply_formal_candidate_window_policy,
                        _save_metrics_json, run_experiment_sweep, main)
from config import SystemConfig
from collect_calibration import (compute_raw_terms, log_damped_scale,
                                 reference_scale, run_single_seed)
from core.agents.lda_agent import LDAAgent
from core.agents.baselines import ACAgent
from analysis.run_l16_old_bs_ablation import (
    analyze as analyze_l16_old_bs,
    configuration as l16_old_bs_configuration,
    write_report as write_l16_old_bs_report,
)
from analysis.run_old_bs_generalization import (
    analyze as analyze_old_bs_generalization,
    configuration as old_bs_generalization_configuration,
    feedback_metrics,
    treatment_name,
    workload_capacity_envelope,
)


class ExperimentTests(unittest.TestCase):
    def test_generalization_configuration_is_not_tied_to_l16(self):
        cfg = old_bs_generalization_configuration(
            10, 2, 8, 32, 'cpu', 'budgeted', 0.25)
        self.assertEqual((cfg.L_mean, cfg.L_std, cfg.J), (10e6, 2e6, 8))
        self.assertEqual(cfg.old_bs_policy, 'budgeted')
        self.assertEqual(cfg.old_bs_energy_budget_fraction, 0.25)
        self.assertEqual(treatment_name('budgeted', 0.25), 'budgeted_0p25')
        joint = old_bs_generalization_configuration(
            10, 2, 8, 32, 'cpu', 'joint_dpp', joint_grid_points=7)
        self.assertEqual(joint.old_bs_policy, 'joint_dpp')
        self.assertEqual(joint.joint_dpp_old_frequency_grid_points, 7)
        self.assertEqual(treatment_name('joint_dpp', joint_grid_points=7),
                         'joint_dpp_g7_w75')

    def test_generalization_aggregates_policy_seeds_within_environment(self):
        def row(treatment, environment, policy, paoi):
            return {
                'case': 'L12_std3_J10', 'treatment': treatment,
                'scenario_seed': environment, 'policy_seed': policy,
                'metrics': {
                    'PAoI': paoi, 'Q_Mbit_per_user': paoi,
                    'E_BS_J_per_node': paoi, 'screen_pass': True,
                },
            }
        rows = [
            row('legacy', 1, 10, 4), row('legacy', 1, 20, 6),
            row('budgeted_0p5', 1, 10, 3),
            row('budgeted_0p5', 1, 20, 5),
            row('legacy', 2, 10, 10), row('legacy', 2, 20, 14),
            row('budgeted_0p5', 2, 10, 8),
            row('budgeted_0p5', 2, 20, 10),
        ]
        result = analyze_old_bs_generalization(rows)
        group = result['groups']['L12_std3_J10/budgeted_0p5']
        self.assertEqual(group['n_environment_seeds'], 2)
        self.assertEqual(group['n_runs'], 4)
        self.assertEqual(group['PAoI_environment_mean'], 6.5)
        paired = result['paired_vs_legacy']['L12_std3_J10/budgeted_0p5']
        self.assertEqual(len(paired), 4)

    def test_feedback_metrics_keep_statistical_proxy_separate(self):
        frames, nodes = 8, 2
        ramp = np.arange(frames * nodes, dtype=float).reshape(frames, nodes)
        history = {
            'energy_old_bs_by_bs': ramp + 1,
            'energy_new_bs_by_bs': ramp + 2,
            'service_old_bs_by_bs': ramp + 3,
            'service_new_bs_by_bs': 100 - ramp,
            'old_bs_occupied_by_bs': ramp / 10,
            'energy_queue_by_bs': 2 * ramp,
            'bs_residual_by_bs': 3 * ramp,
        }
        metrics = feedback_metrics(history, frames)
        self.assertIn('feedback_jacobian_ols', metrics)
        self.assertIn('feedback_spectral_radius_ols', metrics)
        self.assertGreater(metrics['E_old_BS_J_per_node'], 0)

    def test_workload_capacity_envelope_matches_completion_energy(self):
        cfg = SystemConfig()
        cfg.I, cfg.J = 1, 2
        workloads = np.array([[[10e6, 20e6]], [[15e6, 5e6]]])
        result = workload_capacity_envelope(cfg, workloads)
        direct = (cfg.kappa1 * cfg.phi ** 3
                  * np.sum(workloads ** 3, axis=-1)
                  / (cfg.tau ** 2 * cfg.E_max_BS))
        self.assertAlmostEqual(
            result['beta_required_all_arrivals_max'], float(np.max(direct)))
        self.assertEqual(result['all_arrivals_frequency_feasible_fraction'], 1)

    def test_l16_old_bs_ablation_changes_only_requested_policy(self):
        legacy = l16_old_bs_configuration('legacy', 32, 'cpu')
        aware = l16_old_bs_configuration('energy_aware', 32, 'cpu')
        self.assertEqual(legacy.L_mean, 16e6)
        self.assertEqual(aware.L_mean, 16e6)
        self.assertEqual(legacy.paoi_ablation, 'none')
        self.assertEqual(aware.paoi_ablation, 'none')
        self.assertEqual(legacy.old_bs_policy, 'legacy')
        self.assertEqual(aware.old_bs_policy, 'energy_aware')
        ignored = {'old_bs_policy'}
        self.assertEqual(
            {k: v for k, v in vars(legacy).items() if k not in ignored},
            {k: v for k, v in vars(aware).items() if k not in ignored},
        )

    def test_l16_old_bs_analysis_pairs_policy_seeds(self):
        def row(variant, seed, value):
            metrics = {
                'PAoI': value,
                'Q_Mbit_per_user': value,
                'E_BS_J_per_node': value,
                'final_max_energy_queue_J': value,
                'max_energy_queue_slope_J_per_frame': value,
                'Q_slope_Mbit_per_user_per_frame': value,
                'all_bs_tail_mean_within_budget': True,
                'energy_queue_tail_nonincreasing': value <= 0,
                'physical_queue_tail_nonincreasing': value <= 0,
            }
            return {'variant': variant, 'policy_seed': seed, 'metrics': metrics}

        rows = [row('legacy', 42, 3.0), row('energy_aware', 42, 1.0),
                row('legacy', 123, 4.0), row('energy_aware', 123, 5.0)]
        result = analyze_l16_old_bs(rows)
        paired = result['paired_vs_legacy']['energy_aware']['PAoI']
        self.assertEqual(paired['n'], 2)
        self.assertEqual(paired['mean'], -0.5)
        self.assertEqual(paired['improved_count'], 1)

    def test_l16_old_bs_partial_report_accepts_no_pairs(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as directory:
            result = analyze_l16_old_bs([])
            write_l16_old_bs_report(Path(directory), result)
            report = (Path(directory) / 'analysis.md').read_text()
            self.assertIn('finite-horizon', report)
            self.assertNotIn('`energy_aware`:', report)

    def test_constant_learning_window_is_not_heuristic(self):
        self.assertEqual(_find_convergence_frame({'delta_t':[.5]*20}),0)
        self.assertEqual(_find_convergence_frame({}),-1)
        self.assertEqual(_find_convergence_frame({'delta_t':[.5,.2,.1]}),0)
        self.assertEqual(_find_convergence_frame({'delta_t':[.5,.2,.1]},.1),2)
        self.assertEqual(
            _find_convergence_frame({'delta_t':[.5]*20},.5,.5),0)

    def test_formal_j4_learning_runs_use_fixed_wide_window(self):
        for algo in ('LDA', 'AC'):
            cfg = SystemConfig()
            cfg.J = 4
            policy = _apply_formal_candidate_window_policy(cfg, algo)
            self.assertEqual(policy, 'fixed_j4:0.5')
            self.assertEqual(
                (cfg.delta_init, cfg.delta_min, cfg.delta_max),
                (0.5, 0.5, 0.5),
            )

    def test_formal_j4_policy_does_not_change_other_runs(self):
        cfg = SystemConfig()
        before = (cfg.delta_init, cfg.delta_min, cfg.delta_max)
        self.assertEqual(
            _apply_formal_candidate_window_policy(cfg, 'LDA'), 'adaptive')
        self.assertEqual(
            _apply_formal_candidate_window_policy(cfg, 'COB'),
            'not_applicable',
        )
        self.assertEqual(
            (cfg.delta_init, cfg.delta_min, cfg.delta_max), before)

    def test_fixed_window_is_same_for_both_algorithm_types(self):
        base = {key:list(range(20)) for key in ('Cost','Q_total','E_virt_bs','E_virt_sat')}
        for history in (base,dict(base,delta_t=[.5]*20)):
            bundle = extract_metric_bundle(history)
            self.assertEqual(bundle['fixed_half_start'],10)
            self.assertEqual(bundle['fixed_half']['PAoI'],14.5)

    def test_primary_aggregation_keeps_all_successful_seeds(self):
        rows = []
        for i,value in enumerate((1.,2.,30.)):
            rows.append(dict(algo='LDA',param_val=1,failed=False,sim_frames=100,
                             conv_frame=0,cleaned_out=True,PAoI=value,E_BS=value,E_LEO=value,Q=value))
        rows.append(dict(rows[0],failed=True,PAoI=999.))
        result, summary = _aggregate_metric_rows(rows,[('LDA',LDAAgent)],[1])
        self.assertEqual(result['LDA1']['n_valid'],[3])
        self.assertEqual(result['LDA1']['n_failed'],[1])
        self.assertEqual(result['LDA1']['PAoI'],[11.])
        self.assertEqual(summary[0]['n_cleaned'],0)

    def test_legacy_cleaning_keeps_deliberately_fixed_windows(self):
        rows = [
            dict(
                algo='LDA', param_val=4, failed=False, sim_frames=100,
                conv_frame=0, cleaned_out=False, clean_reason='',
                candidate_window_policy='fixed_j4:0.5',
                **{metric: float(seed) for metric in
                   ('PAoI', 'E_BS', 'E_LEO', 'Q')},
            )
            for seed in (1, 2, 3)
        ]
        result, summary = _aggregate_metric_rows(
            rows, [('LDA', LDAAgent)], [4], cleaned=True)
        self.assertEqual(result['LDA1']['n_valid'], [3])
        self.assertEqual(summary[0]['n_cleaned'], 0)

    def test_confidence_interval_requires_repeated_observations(self):
        mean,std,ci,n = _ci95([1.,np.nan,np.inf])
        self.assertEqual((mean,n),(1.,1))
        self.assertTrue(np.isnan(std) and np.isnan(ci))
        self.assertEqual(_ci95([1.,3.])[0],2.)
        self.assertAlmostEqual(_ci95([1.,3.])[2],12.706204736,places=6)
        self.assertEqual(_ci95([])[3],0)

    def test_paired_comparisons_use_only_matching_successful_seeds(self):
        rows = []
        for algo,values in [('LDA',{1:10.,2:20.}),('AC',{1:12.,2:19.,3:100.})]:
            for seed,value in values.items():
                rows.append(dict(algo=algo,param_val=.1,seed=seed,failed=False,
                                 **{metric:value for metric in ('PAoI','E_BS','E_LEO','Q')}))
        comparison = _paired_comparisons(rows,[.1])[0]
        self.assertEqual(comparison['paired_seeds'],[1,2])
        self.assertEqual(comparison['n_pairs'],2)
        self.assertEqual(comparison['PAoI_difference_mean'],.5)

    def test_scenario_hash_detects_value_and_shape_changes(self):
        a = np.ones((2,3))
        self.assertEqual(_scenario_hash(a),_scenario_hash(a.copy()))
        self.assertNotEqual(_scenario_hash(a),_scenario_hash(a.reshape(3,2)))
        self.assertNotEqual(_scenario_hash(a),_scenario_hash(a+1))

    def test_invalid_sweep_inputs_fail_before_writing(self):
        cfg = small_config()
        for kwargs in ({'sim_frames':0},{'seeds':[]},{'seeds':[42,42]},{'metric_view':'invalid'}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                run_experiment_sweep('invalid','K_p',[.1],[('LDA',LDAAgent)],cfg,**kwargs)

    def test_cli_help_does_not_start_simulation(self):
        with patch('run_sweeps.run_experiment_sweep') as run, contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as error:
                main(['--help'])
            self.assertEqual(error.exception.code,0)
            run.assert_not_called()

    def test_cli_can_select_only_first_four_experiments(self):
        selected = ['Exp1_J', 'Exp2_L', 'Exp3_fUE', 'Exp4_K']
        with patch('run_sweeps.run_experiment_sweep') as run:
            main(['--experiments', *selected, '--frames', '1',
                  '--seeds', '42', '--workers', '1'])
        self.assertEqual(
            [call.args[0] for call in run.call_args_list], selected)

    def test_metrics_json_preserves_one_step_and_structured_diagnostics(self):
        history = {
            'Cost': [1., 2., 3., 4.],
            'Q_total': [1., 2., 3., 4.],
            'E_virt_bs': [1., 2., 3., 4.],
            'E_virt_sat': [1., 2., 3., 4.],
            'E_queue_bs_max': [0., 1., 2., 3.],
            'candidate_original_G1': [4., 3., 2., 1.],
            'candidate_COB_G1': [3., 3., 3., 3.],
            'candidate_MTD_G1': [2., 2., 2., 2.],
            'candidate_baseline_improvement': [2., 1., 0., -1.],
            'candidate_baseline_selected': [1., 1., 0., 0.],
            'decision_counts_by_bs': [
                [[0., 2., 1.]], [[0., 2., 1.]],
                [[0., 1., 2.]], [[0., 1., 2.]],
            ],
            'bs_residual_by_bs': [[1.], [2.], [3.], [4.]],
            'energy_actual_by_bs': [[10.], [20.], [30.], [40.]],
            'energy_queue_by_bs': [[0.], [5.], [2.], [1.]],
            'policy_prob_mean_by_bs': [[.8], [.7], [.4], [.3]],
        }
        bundle = extract_metric_bundle(history)
        cfg = small_config()
        with tempfile.TemporaryDirectory() as directory:
            path = _save_metrics_json(
                str(Path(directory) / 'run.log'), history, 'K_p', .1,
                'LDA', 42, 4, bundle, 'adaptive', cfg)
            payload = json.loads(Path(path).read_text())
        diagnostics = payload['summary']['candidate_diagnostics']
        self.assertEqual(diagnostics['baseline_selected_fraction_all'], .5)
        self.assertEqual(
            diagnostics['baseline_selected_fraction_fixed_half'], 0.)
        structured = payload['summary']['structured_diagnostics']
        self.assertEqual(
            structured['fixed_half_mean_decision_counts_by_bs'],
            [[0., 1., 2.]])
        self.assertEqual(structured['max_energy_queue_by_bs'], [5.])
        self.assertIn('candidate_original_G1', payload['trajectory'])

    def test_calibration_terms_match_decision_score(self):
        cfg,env,agent = bookkeeping_fixture()
        env.sat_ledger = [np.ones((1,1))*1e6]
        env.E_BS[:] = 20
        action,_ = fixed_action(env,agent,workload=10e6,sat_frequency=1e8)
        q,p,e = compute_raw_terms(env,action['details'],cfg)
        self.assertAlmostEqual(action['G1'],q/cfg.Q_ref+p/cfg.PAoI_ref+e/cfg.E_ref)

    def test_sparse_calibration_scale_ignores_structural_zeros(self):
        self.assertEqual(reference_scale([0.,0.,2.,4.],nonzero_only=True),3.)
        self.assertEqual(reference_scale([0.,0.,2.,4.]),1.)
        self.assertTrue(np.isnan(reference_scale([0.,0.],nonzero_only=True)))
        self.assertAlmostEqual(log_damped_scale(4.,9.),6.)
        with self.assertRaises(ValueError):
            log_damped_scale(0.,9.)

    def test_ac_removes_paoi_from_scoring_and_both_allocators(self):
        cfg = small_config()
        agent = ACAgent(cfg)
        self.assertEqual(agent.bs_opt.paoi_weight,0.0)
        self.assertEqual(agent.leo_opt.paoi_weight,0.0)

    def test_calibration_collects_before_step_and_never_trains(self):
        events = []
        cfg = small_config()
        with patch('collect_calibration.SystemConfig',return_value=cfg), \
             patch('collect_calibration.SAGINEnvironment') as Env, \
             patch('collect_calibration.LDAAgent') as Agent, \
             patch('collect_calibration.compute_raw_terms') as terms:
            Env.return_value.generate_channel_states.return_value = (1.,1.,1.)
            Agent.return_value.select_action.return_value = {'details':{}}
            terms.side_effect = lambda *args: (events.append('terms') or (1.,2.,3.))
            Env.return_value.step.side_effect = lambda *args: events.append('step')
            run_single_seed(20,42,verbose=False)
            self.assertEqual(events,['terms','step']*20)
            Agent.return_value.train.assert_not_called()


class PairedPlatformTests(unittest.TestCase):
    def test_calibration_seed_selection(self):
        from collect_calibration import platform_calibration_seeds
        available = [42, 123, 456, 789, 1024]
        self.assertEqual(platform_calibration_seeds(available, None, None), available)
        self.assertEqual(platform_calibration_seeds(available, 2, None), [42, 123])
        self.assertEqual(platform_calibration_seeds(available, None, '1024,42'), [1024, 42])
        for count, explicit in [(0, None), (6, None), (None, '142'), (None, '42,42')]:
            with self.subTest(count=count, explicit=explicit), self.assertRaises(ValueError):
                platform_calibration_seeds(available, count, explicit)

    def test_view_keeps_empty_window_missing_and_rejects_incomplete(self):
        from run_sweeps import platform_view
        frame = {'decision': {'relay_used': [[True]], 'satellite_selected': [[True]], 'satellite_transmission_s': [[1.]]}}
        history = {'Cost': [1., 3.], 'Q_total': [2., 4.],
                   'energy_actual_by_bs': [[5.], [7.]], 'uavr_energy': [0., 2.],
                   'decision_counts_by_bs': [[[0, 0, 1]], [[1, 0, 0]]],
                   'platform_frames': [frame, frame]}
        self.assertEqual(platform_view(history, [False, False])['weighted_delay_penalty'], None)
        self.assertEqual(platform_view(history, [True, True])['frames'], 2)
        self.assertEqual(platform_view(history, [True, True])['weighted_delay_penalty'], 2.)
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            platform_view(history, [True])

    @patch('run_sweeps.platform_config')
    def test_calibration_binding_and_smoke_restrictions(self, platform_config):
        from run_sweeps import write_platform_calibration, load_platform_calibration
        binding = {'backend': 'spaceagent', 'scene_sha256': 'scene', 'snapshot': 'snapshot'}
        protocol = {'frames': 4096, 'calibration': {'frames': 200, 'seeds': [42]}}
        platform_config.return_value = (protocol, None, binding)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'calibration.json'
            for bad in ({}, dict(binding, scene_sha256='bad')):
                with self.assertRaisesRegex(ValueError, 'binding'):
                    write_platform_calibration(path, bad, [1., 2., 3.], 8, [42], True, protocol, 'protocol')
                self.assertFalse(path.exists())
            with self.assertRaisesRegex(ValueError, 'protocol'):
                write_platform_calibration(path, binding, [1., 2., 3.], 8, [42], True, {}, 'protocol')
            self.assertFalse(path.exists())
            write_platform_calibration(path, binding, [1., 2., 3.], 8, [42], True, protocol, 'protocol')
            original = path.read_bytes()
            self.assertEqual(load_platform_calibration(path, binding, protocol, True)['scales']['E_ref'], 3.)
            with self.assertRaisesRegex(ValueError, 'smoke'):
                load_platform_calibration(path, binding, protocol)
            with self.assertRaisesRegex(ValueError, 'binding'):
                load_platform_calibration(path, dict(binding, snapshot='bad'), protocol, True)
            with self.assertRaises(FileExistsError):
                write_platform_calibration(path, binding, [1., 2., 3.], 8, [42], True, protocol, 'protocol')
            with self.assertRaises(ValueError):
                write_platform_calibration(path, {}, [1., 2., 3.], 8, [42], True, protocol, 'protocol')
            self.assertEqual(path.read_bytes(), original)

    def test_full_workloads_are_frozen_before_prefix(self):
        from run_sweeps import platform_workloads
        protocol = {'frames': 4096, 'I': 3, 'J': 10, 'seeds': [42],
                    'calibration': {'seeds': [42, 1024]},
                    'workload_mean_bits': 12e6, 'workload_std_bits': 3e6,
                    'workload_hashes': {'42': '7587adefc7d2c6db7a0a909cac3014f7814a4c91c25327783583648f54e4c937'}}
        full = platform_workloads(protocol, 42)
        self.assertEqual(_scenario_hash(full[:8]), 'cbe3929d8466a086e8d5c61da7729d3924ab14a21380fdf9878cadcc09f900dd')
        self.assertEqual(full[0, 0, 0], 13490142.459033698)
        protocol['workload_hashes']['42'] = 'bad'
        with self.assertRaisesRegex(ValueError, 'hash'):
            platform_workloads(protocol, 42)
        with self.assertRaisesRegex(ValueError, 'seed'):
            platform_workloads(protocol, 1024)

    def test_calibration_actual_policy_workloads(self):
        from run_sweeps import platform_workloads
        protocol = {'frames': 4096, 'I': 3, 'J': 10, 'seeds': [42, 123],
                    'calibration': {'seeds': [42, 123, 1024]},
                    'workload_mean_bits': 12e6, 'workload_std_bits': 3e6,
                    'workload_hashes': {
                        '42': '7587adefc7d2c6db7a0a909cac3014f7814a4c91c25327783583648f54e4c937',
                        '123': 'b860f9fee5acebaab2686c7807c9a379232adb859f4cc8baea725fcafbc9aadb'}}
        expected = {42: 'cbe3929d8466a086e8d5c61da7729d3924ab14a21380fdf9878cadcc09f900dd',
                    123: '3a47174450b8ae2b51e8b6f5f199fca583fa868c734ad40ab3f65ce7aecd9ed4',
                    1024: 'e6aa2824804887aad44e63cee557f78d042352881b0d5f75501f5ff5ba315d84'}
        for seed, digest in expected.items():
            with self.subTest(seed=seed), patch('collect_calibration.SAGINEnvironment') as Env, \
                 patch('collect_calibration.LDAAgent') as Agent:
                Env.return_value.generate_channel_states.side_effect = lambda: (np.random.random(), 1, 1)
                Agent.return_value.select_action.return_value = {}
                workloads = platform_workloads(protocol, seed, calibration=True)
                run_single_seed(8, seed, verbose=False, workloads=workloads)
                actual = np.stack([call.args[1] for call in Agent.return_value.select_action.call_args_list])
                self.assertEqual(_scenario_hash(actual), digest)
                Agent.return_value.train.assert_not_called()

    @patch('run_sweeps.platform_config')
    def test_calibration_rejects_invalid_fields(self, platform_config):
        from run_sweeps import write_platform_calibration, load_platform_calibration
        protocol = {'frames': 4096, 'calibration': {'frames': 200, 'seeds': [42]}}
        platform_config.return_value = (protocol, None, {})
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'cal.json'
            write_platform_calibration(path, {}, [1., 2., 3.], 8, [42], True, protocol, 'protocol')
            original = json.loads(path.read_text())
            for field, value in [('frames', True), ('frames', 0), ('seeds', []),
                                 ('seeds', [True]), ('seeds', [42, 42]),
                                 ('method', None), ('training', True), ('smoke', 1),
                                 ('scales', {'Q_ref': True, 'PAoI_ref': 2., 'E_ref': 3.}),
                                 ('scales', {'Q_ref': 1., 'PAoI_ref': 2.})]:
                with self.subTest(field=field, value=value):
                    bad = dict(original, **{field: value})
                    path.write_text(json.dumps(bad))
                    with self.assertRaises(ValueError):
                        load_platform_calibration(path, {}, protocol, True)
            with self.assertRaises(ValueError):
                write_platform_calibration(Path(temp) / 'bad', {}, [True, 2., 3.], 8, [42], True, protocol, 'protocol')

    def test_platform_runner_pairs_prefix_and_loads_scales(self):
        from types import SimpleNamespace
        from run_sweeps import run_platform_baseline
        cfg = SystemConfig()
        protocol = {'frames': 4, 'seeds': [42], 'calibration': {'frames': 200, 'seeds': [42]}, 'pass_window': {'reference_power_w': 10.}}
        workload = np.arange(120., dtype=float).reshape(4, 3, 10)
        cfg.channel_backend = 'spaceagent'
        calls = []
        def simulate(config, agent, name, preset_L, seed, policy_seed):
            calls.append((name, config.Q_ref, seed, policy_seed, preset_L.copy()))
            frame = lambda t: {'reference_relay_link': {'communication_available': False, 'timestamp': f'2026-09-29T12:30:{t:02d}Z', 'tx_power_w': 10.},
                     'decision': {'relay_used': [[False]], 'satellite_selected': [[False]], 'satellite_transmission_s': [[0.]]}}
            history = {'Cost': [1., 2.], 'Q_total': [2., 3.], 'energy_actual_by_bs': [[1.], [1.]],
                       'uavr_energy': [0., 0.], 'decision_counts_by_bs': [[[1, 0, 0]], [[1, 0, 0]]],
                       'platform_frames': [frame(0), frame(5)]}
            return SimpleNamespace(history=history), None
        with tempfile.TemporaryDirectory() as temp:
            cal = Path(temp) / 'cal.json'
            cal.write_text('{}')
            scene = Path(temp) / 'scene.json'
            scene.write_text(json.dumps({'timestamp': '2026-09-29T12:30:00Z'}))
            cfg.spaceagent_scenario = str(scene)
            with patch('run_sweeps.platform_config', return_value=(protocol, cfg, {})), \
                 patch('run_sweeps.load_platform_calibration', return_value={'scales': {'Q_ref': 7., 'PAoI_ref': 8., 'E_ref': 9.}}), \
                 patch('run_sweeps.platform_workloads', return_value=workload), \
                 patch('run_sweeps.platform_pass_mask', return_value=np.zeros(4, dtype=np.uint8)), \
                 patch('run_sweeps.run_simulation', side_effect=simulate), \
                 patch('run_sweeps._cuda_health_check', return_value={}):
                result = run_platform_baseline('protocol', str(cal), str(Path(temp) / 'out'), 2, [42], True)
            self.assertEqual([c[0] for c in calls], ['LDA', 'COB', 'MTD'])
            for _, scale, seed, policy_seed, prefix in calls:
                self.assertEqual((scale, seed, policy_seed), (7., 42, 42))
                np.testing.assert_array_equal(prefix, workload[:2])
            self.assertEqual(len(result['paired_differences']), 6)
            self.assertIsNone(result['runs'][0]['views']['pass_window']['queue_bits_per_user'])

    def test_frozen_platform_reference_mask(self):
        import os
        if not os.environ.get('SPACEAGENT_ROOT'):
            self.skipTest('SPACEAGENT_ROOT is not set')
        from run_sweeps import platform_config, platform_pass_mask
        protocol_path = Path(__file__).resolve().parents[1] / 'tmp/lda-rf-continuous-c033dc292190/protocol.json'
        protocol, cfg, _ = platform_config(protocol_path)
        mask = platform_pass_mask(cfg, protocol)
        self.assertEqual(np.flatnonzero(mask).tolist(), list(range(34, 108)))
        protocol['pass_window']['mask_sha256_uint8'] = 'bad'
        with self.assertRaisesRegex(ValueError, 'mask mismatch'):
            platform_pass_mask(cfg, protocol)


if __name__ == '__main__':
    unittest.main()
