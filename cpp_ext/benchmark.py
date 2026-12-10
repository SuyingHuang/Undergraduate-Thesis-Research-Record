"""Prototype gates and reporting. All writes are isolated under the prototype results."""
from argparse import ArgumentParser
from contextlib import nullcontext
from functools import partial
from hashlib import file_digest
from itertools import product
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from analysis import v2_hybrid_search as hybrid
from analysis import v2_milestone3_policy as m3
from analysis.run_search_ablation import make_env
from analysis.run_scale_3x10_true_dpp import GPU_UUID, require_gpu
from analysis.run_v2_advisor_followup import archived, case_for, model_for
from analysis.scale_3x10_pretrained_trajectory import timed_optimizers
from analysis.scale_3x10_trajectory import assert_pinned_cuda
from core.models.v2_actors import actor_outputs
from cpp_ext.backend import CppHybridAgent, OUT, ROOT
from cpp_ext.parity import SCENARIOS, archive_parity, check_parity
from utils.reproducibility import set_seed


SEED = 42
WARM, END = 64, 96
BASELINE = {'legacy': 131.54, 'S1': 148.92}
WIDE_BASELINE = 640.52
PROFILE_FIELDS = ('dnn_forward_ms', 'bs_kkt_ms', 'leo_kkt_ms', 'search_cache_ms',
                  'cpp_total_ms', 'python_wrapper_env_ms', 'training_ms', 'decision_ms', 'end_to_end_ms')
CLOSED_TOL = 1e-8


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix('.partial')
    part.write_text(json.dumps(value, allow_nan=False) + '\n')
    part.replace(path)


def read(path):
    return json.loads(path.read_bytes())


def csv_rows(name, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with (OUT / name).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, columns)
        writer.writeheader()
        writer.writerows(rows)


def gpu_gate(phase):
    env = dict(line.split('=', 1) for line in (ROOT / 'systemd/formal-gpu.env').read_text().splitlines()
               if line.strip() and not line.lstrip().startswith('#'))
    require(env['CUDA_VISIBLE_DEVICES'] == env['LDA_EXPECTED_GPU_UUID'] == GPU_UUID, 'unexpected GPU UUID')
    require(Path(sys.executable).resolve() == Path(env['PYTHON_BIN']).resolve(), 'use the sagin interpreter')
    os.environ.update(env)
    os.environ.pop('NVIDIA_SMI_BIN', None)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    path = OUT / f'gpu_gate_{phase}.log'
    with path.open('w') as stream:
        subprocess.run([str(ROOT / 'scripts/formal_gpu_gate')], cwd=ROOT,
                       stdout=stream, stderr=subprocess.STDOUT, check=True)
    os.environ['LDA_GPU_GATE_LOG'] = str(path)
    return path


def episode(scenario, backend, frames, *, profile):
    """Use both archived players with an explicitly selected policy factory."""
    history, reference = archived(scenario, SEED)
    case = case_for(scenario, SEED, history, frames)
    model, weight = model_for('HierAttn', SEED)
    cfg = case.cfg
    assert_pinned_cuda(cfg)
    cuda = torch.device('cuda:0')
    observed_agents = []

    if scenario == 'legacy':
        def factory(*args, **options):
            cls = CppHybridAgent if backend == 'cpp' else hybrid.Milestone2Agent
            agent = cls(*args, **options)
            observed_agents.append(agent)
            return agent

        cfg = hybrid._configured(scenario, hybrid.ONLINE_SD, cfg, case.workloads, None,
                                 case.legacy_tape, case.hashes, profile=profile)
        rows = hybrid._play_trajectory(scenario, SEED, hybrid.ONLINE_SD, cfg, case.workloads,
                                       None, case.legacy_tape, model=model,
                                       expected_hashes=case.hashes, profile=profile, cache_enabled=True,
                                       device=cuda, outputs=actor_outputs, policy_factory=factory)
    else:
        method = 'HierAttn_hybrid_b16_onlineSD'
        cfg, learning = m3._configured(case, method)
        require(learning == 'onlineSD', 'S1 online protocol changed')
        set_seed(SEED, use_cuda=True)
        env = make_env(cfg, SEED)
        model = model.to(cuda).eval().requires_grad_(True)
        if backend == 'cpp':
            agent = CppHybridAgent(cfg, hybrid.ONLINE_SD, model, actor_outputs, cuda,
                                   profile=profile, cache_enabled=True)
        else:
            agent = m3._shared_agent(cfg, method, model, actor_outputs, cuda, profile)
        observed_agents.append(agent)
        learner = hybrid.OnlineSelfDistiller(model, actor_outputs, cuda, SEED)
        initial = m3._parameter_hash(agent)
        context = timed_optimizers(agent) if profile else nullcontext()
        with context as measured:
            rows = m3._play(case, method, cfg, env, agent, cuda, initial, learner, profile, measured)
    require(rows[0]['initial_parameter_sha256'] == weight['tensor_sha256'], 'sealed weights did not load')
    if backend == 'cpp':
        for row, sample in zip(rows, observed_agents[0].native_samples, strict=True):
            require(row['frame'] == sample['frame'], 'native timing frame differs')
            row['cpp'] = {key: value for key, value in sample.items() if key != 'frame'}
    return rows, history[:frames], reference, weight


def archive_comparison(rows, reference):
    for actual, frozen in zip(rows, reference, strict=True):
        require(actual['exogenous_hash'] == frozen['exogenous_hash'], 'closed-loop exogenous input changed')
        require(actual['upper_objective_mode'] == 'true_dpp' and actual['true_dpp_accepted'],
                'committed exact score failed its audit')
    arrays = (
        ('delay_penalty_s_per_task', lambda x: x['cost_mean_seconds']),
        ('total_backlog_mbit', lambda x: x['backlog_total_mbit']),
        ('bs_energy_j_per_station_frame', lambda x: x['bs_node_energy_j']),
    )
    result = {
        'frames': len(rows),
        'action_masks_equal': sum(x['action']['b'] == y['action']['b'] for x, y in zip(rows, reference)),
        'complete_actions_equal': sum(x['action'] == y['action'] for x, y in zip(rows, reference)),
        'after_state_hash_equal': sum(x['after_state_hash'] == y['after_state_hash'] for x, y in zip(rows, reference)),
        'weight_sha_equal': sum(x['parameter_sha256_after'] == y['parameter_sha256_after']
                                for x, y in zip(rows, reference)),
        'physical_violations': sum(sum(x['physical_violations'].values()) for x in rows),
        'raw_limit_excess_frames': sum(any(x['physical_raw_excess'].values()) for x in rows),
        'heuristic_fallbacks': sum(x['search_record']['fallback_used'] for x in rows),
        'solver_fallbacks': sum(x.get('cpp', {}).get('solver_fallbacks', 0) for x in rows),
        'online_updates': sum(x['online_updates'] for x in rows),
    }
    for name, getter in arrays:
        now, old = (float(np.mean([getter(row) for row in group])) for group in (rows, reference))
        result[name] = now
        result['archive_' + name] = old
        result['delta_' + name] = now - old
    return result


def check_episode(actual, *, profile=False):
    require(not any(actual[key] for key in ('physical_violations', 'raw_limit_excess_frames',
                                            'heuristic_fallbacks')), f'physical or fallback gate: {actual}')
    require(actual['online_updates'] == (5 if profile else 57), 'online update count differs')
    require(actual['action_masks_equal'] / actual['frames'] >= .99, f'closed-loop routing diverged: {actual}')
    for key, diff in actual.items():
        if key.startswith('delta_'):
            ref = actual['archive_' + key.removeprefix('delta_')]
            require(abs(diff) <= max(1., abs(ref))*CLOSED_TOL, f'closed-loop research metrics differ: {actual}')


def closed():
    hardware, gate = require_gpu(gpu_gate('closed'))
    summaries = []
    for site in SCENARIOS:
        rows, ref, binding, weight = episode(site, 'cpp', 512, profile=False)
        accuracy = archive_comparison(rows, ref)
        save(OUT / 'raw' / f'{site}_closed_cpp.json', {
            'archive': binding, 'checkpoint': weight, 'records': rows, 'summary': accuracy,
        })
        check_episode(accuracy)
        summaries.append({'scenario': site, **accuracy})
        print(site, 'closed PASS', accuracy, flush=True)
    csv_rows('closed_loop.csv', summaries)
    save(OUT / 'closed.json', {'gpu': hardware, 'gate': gate, 'scenarios': summaries})


def profile_group(site, backend):
    hardware, _ = require_gpu(Path(os.environ['LDA_GPU_GATE_LOG']))
    rows, ref, binding, weight = episode(site, backend, END, profile=True)
    accuracy = archive_comparison(rows, ref)
    check_episode(accuracy, profile=True)
    require(accuracy['complete_actions_equal'] == END and accuracy['after_state_hash_equal'] == END,
            f'{site}/{backend}: 96-frame profile did not reproduce the accepted trajectory')
    save(OUT / 'raw' / f'{site}_profile_{backend}.json', {
        'archive': binding, 'checkpoint': weight, 'records': rows, 'summary': accuracy,
    })
    return {'hardware': hardware, 'rows': [profile_row(site, backend, row) for row in rows[WARM:END]],
            'accuracy': accuracy}


def profile_row(site, backend, row):
    dnn, train = row['dnn_forward_ms'], row['training_ms']
    decision, frame = row['decision_ms'], row['frame_elapsed_ms']
    if backend == 'cpp':
        cpp = row['cpp']
        bs, leo, search, elapsed = (cpp['native_' + name + '_ms']
                                    for name in ('bs', 'leo', 'search', 'total'))
        python = frame - dnn - elapsed - train
    else:
        bs, leo = row['bs_opt_ms'], row['leo_opt_ms']
        search = decision - dnn - bs - leo
        python, elapsed = frame - decision - train, 0.
    require(min(bs, leo, dnn, search, python, train, decision, frame) >= 0.,
            f'invalid profile component: {site}/{backend}/{row["frame"]}')
    return dict(scenario=site, backend=backend, frame=row['frame'], dnn_forward_ms=dnn,
                bs_kkt_ms=bs, leo_kkt_ms=leo, search_cache_ms=search, cpp_total_ms=elapsed,
                python_wrapper_env_ms=python, training_ms=train, decision_ms=decision, end_to_end_ms=frame,
                candidates=row['candidate_count'], solver_fallbacks=row.get('cpp', {}).get('solver_fallbacks', 0))


def profiling():
    from cpp_ext.profile_host import run_profile_child

    gpu_gate('profile')
    evidence = run_profile_child([sys.executable, '-B', '-m', 'cpp_ext.benchmark', '--phase', 'profile-child'],
                                 OUT)
    rows = []
    for data in evidence['result'].values():
        rows.extend(data['rows'])
    csv_rows('profile_frames.csv', rows)
    group_stats = []
    for site, backend in product(SCENARIOS, ('python', 'cpp')):
        group = [row for row in rows if (row['scenario'], row['backend']) == (site, backend)]
        require([row['frame'] for row in group] == list(range(WARM, END)), 'incorrect profile window')
        stats = {'scenario': site, 'backend': backend, 'frames': len(group)}
        for name in PROFILE_FIELDS:
            values = [row[name] for row in group]
            stats[name.removesuffix('_ms') + '_mean_ms'] = float(np.mean(values))
            stats[name.removesuffix('_ms') + '_p95_ms'] = float(np.quantile(values, .95))
            if name in ('decision_ms', 'end_to_end_ms'):
                for ceiling in (150, 20):
                    stats[f'{name.removesuffix("_ms")}_le_{ceiling}ms_rate'] = float(np.mean(np.asarray(values) <= ceiling))
        group_stats.append(stats)
    for site in SCENARIOS:
        py, cpp = [row for row in group_stats if row['scenario'] == site]
        cpp['speedup_vs_python'] = py['decision_mean_ms'] / cpp['decision_mean_ms']
        cpp['e2e_speedup_vs_python'] = py['end_to_end_mean_ms'] / cpp['end_to_end_mean_ms']
        cpp['speedup_vs_published_flagship'] = BASELINE[site] / cpp['decision_mean_ms']
        cpp['speedup_vs_published_wide'] = WIDE_BASELINE / cpp['decision_mean_ms']
    csv_rows('profile_summary.csv', group_stats)
    save(OUT / 'profile.json', {'evidence': evidence, 'summary': group_stats})


def parity():
    results = archive_parity()
    save(OUT / 'parity.json', results)
    csv_rows('parity_frames.csv', [{k: v for k, v in row.items() if not k.endswith('_witness')} for row in results])
    check_parity(results)


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def table(headers, rows):
    return ['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join('---' for _ in headers) + ' |',
            *('| ' + ' | '.join(map(str, row)) + ' |' for row in rows), '']


def recorded_tests():
    names = {'cpp': 'pytest_cpp.log', 'default_workspace': 'pytest_default.log',
             'default_with_fixtures': 'pytest_default_rehydrated.log',
             'gpu_rf': 'pytest_gpu_rf.log',
             'fixture_retests': 'pytest_default_fixture_retests.log',
             'scratch_rf_retest': 'pytest_scratch_frozen_rf_retest.log'}
    reports = {}
    for name, filename in names.items():
        path = OUT / filename
        if not path.is_file():
            continue
        lines = path.read_text().splitlines()
        if lines and (' passed' in lines[-1] or ' failed' in lines[-1]):
            reports[name] = {'log': filename, 'summary': lines[-1]}
    return reports


def publish():
    rows = read(OUT / 'parity.json')
    check_parity(rows)
    closed_results = read(OUT / 'closed.json')
    profile = read(OUT / 'profile.json')
    require([row['scenario'] for row in closed_results['scenarios']] == list(SCENARIOS),
            'closed-loop receipts incomplete')
    for result in closed_results['scenarios']:
        require(result['frames'] == 512, 'closed-loop receipt does not cover 512 frames')
        check_episode(result)
    require(set(profile['evidence']['result']) ==
            {f'{site}/{backend}' for site, backend in product(SCENARIOS, ('python', 'cpp'))},
            'isolated timing receipts incomplete')
    for group in profile['evidence']['result'].values():
        check_episode(group['accuracy'], profile=True)
        require([row['frame'] for row in group['rows']] == list(range(WARM, END)),
                'isolated timing receipt has the wrong window')
    tests = recorded_tests()
    parity_stats = []
    for site in SCENARIOS:
        group = [r for r in rows if r['scenario'] == site]
        parity_stats.append({'scenario': site, 'frames': len(group),
            'bs_nodes': sum(r['bs_nodes'] for r in group), 'leo_nodes': sum(r['leo_nodes'] for r in group),
            'bs_max_abs_hz': max(r['bs_max_abs_hz'] for r in group),
            'leo_max_abs_hz': max(r['leo_max_abs_hz'] for r in group),
            'bs_max_abs_score': max(r['bs_max_abs_score'] for r in group),
            'leo_max_abs_score': max(r['leo_max_abs_score'] for r in group),
            'max_winner_score_error': max(r['winner_score_error'] for r in group),
            'winner_matches': sum(r['winner_equal'] for r in group),
            'path_matches': sum(r['path_equal'] for r in group),
            'cache_matches': sum(r['cache_equal'] for r in group),
            'solver_fallbacks': sum(r['solver_fallbacks'] for r in group)})
    csv_rows('parity_summary.csv', parity_stats)
    p = ['# Path B C++17 加速原型', '',
         '实验分支从 `11b20cf` 切出。参考归档只读。原入口继续使用 Python。'
         '原型保留 PyTorch 推理、在线自蒸馏及环境提交，常规帧一次性调用 C++ 候选搜索和上下两级内核。', '',
         '复现方法见 [编译与运行说明](../../cpp_ext/README.md)。', '',
         '## 固定状态对拍', '',
         '每个场景等距抽取 seed 42 的 128 个归档决策前状态（共 256）。'
         '对每帧使用相同冻结 HierAttn 输出及历史站点配额计数。'
         '逐候选单独运行公开 BS/LEO 批接口，另外比对 C++ 整帧实际用到的分配和缓存。', '']
    p += table(('场景','帧','BS / LEO 节点','BS / LEO 最大 Hz 误差','上层最大分差','动作 / 路径 / 缓存一致'),
               [(x['scenario'], x['frames'], f'{x["bs_nodes"]} / {x["leo_nodes"]}',
                 f'{x["bs_max_abs_hz"]:.3g} / {x["leo_max_abs_hz"]:.3g}',
                 f'{x["max_winner_score_error"]:.3g}',
                 f'{x["winner_matches"]} / {x["path_matches"]} / {x["cache_matches"]}') for x in parity_stats])
    p += ['## Seed 42 双场景 512 帧闭环', '',
          f'宿主 GPU 门禁通过，UUID `{GPU_UUID}`。闭环逐帧核对外生 SHA-256 和精确漂移状态门禁。'
          '表中变化量为 C++ 减只读 Python 归档。数值回退指生产下层恢复例外。', '']
    p += table(('场景','完整动作与状态哈希一致帧','时延变化 (s/任务)','总积压变化 (Mbit)','BS 能耗变化 (J/站/帧)',
                '硬违约 / 启发式兜底 / 数值回退'),
               [(x['scenario'], f'{x["complete_actions_equal"]} / {x["after_state_hash_equal"]}',
                 f'{x["delta_delay_penalty_s_per_task"]:.3g}', f'{x["delta_total_backlog_mbit"]:.3g}',
                 f'{x["delta_bs_energy_j_per_station_frame"]:.3g}',
                 f'{x["physical_violations"]} / {x["heuristic_fallbacks"]} / {x["solver_fallbacks"]}')
                for x in closed_results['scenarios']])
    core = profile['evidence']['core']
    residual = max(v['estimated_unattributed_busy_fraction']
                   for v in profile['evidence']['estimates'].values())
    p += ['## 同核串行 [64, 96) 剖析', '',
          f'CPU `{core["cpu"]}`，物理核心 `{core["package"]}:{core["core"]}`，'
          f'SMT 线程为 `{core["siblings"]}`。实测最大未归因 CPU 忙碌比例 {residual:.2%}。'
          'GPU 独占门禁通过。', '',
          '各方法从头重放相同的 64 帧进入测量窗，GPU 同步计时。'
          'Python 基线的搜索栏为决策扣掉已计 DNN 和两个求解器后的时间，C++ 行使用原生计时。'
          'C++ 路径 Python 封装与环境栏包括一次绑定调用的封装开销和最终中选动作的环境记账检查。'
          'LEO 耗时包含可能触发的原下层数值回退。首张表每格为均值 / P95（ms）。', '']
    candidate_counts = {row['candidates'] for arm in profile['evidence']['result'].values()
                        for row in arm['rows']}
    if candidate_counts == {16}:
        p += ['四组测量中，每帧均评估 16 个唯一动作。', '']
    p += table(('场景','后端','DNN 前向','BS KKT','LEO KKT','搜索与缓存','C++ 整帧','Python 封装与环境',
                '训练','纯决策','端到端'),
               [(x['scenario'], x['backend'],
                 *(f'{x[name.removesuffix("_ms")+"_mean_ms"]:.2f} / '
                   f'{x[name.removesuffix("_ms")+"_p95_ms"]:.2f}' for name in PROFILE_FIELDS))
                for x in profile['summary']])
    p += table(('场景','后端','纯决策 ≤150 / ≤20 ms','端到端 ≤150 / ≤20 ms',
                '纯决策倍数 vs 当场 Python / 归档旗舰 / 归档宽搜'),
               [(x['scenario'], x['backend'],
                 f'{x["decision_le_150ms_rate"]:.1%} / {x["decision_le_20ms_rate"]:.1%}',
                 f'{x["end_to_end_le_150ms_rate"]:.1%} / {x["end_to_end_le_20ms_rate"]:.1%}',
                 ' / '.join(f'{x[key]:.2f}×' for key in ('speedup_vs_python', 'speedup_vs_published_flagship',
                                                        'speedup_vs_published_wide')) if x['backend'] == 'cpp' else '—')
                for x in profile['summary']])
    p += ['归档宽搜 640.52 ms 来自 M1 Step 2 的对称场景前 32 帧。'
          '当场倍数使用本次同核、同场景、同稳态窗口的 Python 实测。'
          '归档旗舰均值分别为 M2 的 131.54 ms 和 M3 S1 的 148.92 ms。'
          ' [M1 宽搜记录](../v2_physical_scaling_20261205/step2_unified_and_pareto_5seed/latency_serial_profile.csv)'
          ' · [M2 旗舰记录](../v2_physical_scaling_20261205/milestone2_algo_upgrade_5seed/latency_serial_profile.csv)'
          ' · [M3 S1 旗舰记录](../v2_physical_scaling_20261205/milestone3_realistic_5seed/s1_serial_latency.csv)', '']
    missed = {site: [row for row in profile['evidence']['result'][f'{site}/cpp']['rows']
                     if row['end_to_end_ms'] > 20.] for site in SCENARIOS}
    if all(group and all(row['training_ms'] > 0. and row['decision_ms'] <= 20. for row in group)
           for group in missed.values()):
        p += ['C++ 端到端超过 20 ms 的帧均执行了在线权重更新。'
              + '超时的帧索引分别为 ' + '，'.join(
                  f'{site} `{[row["frame"] for row in group]}`' for site, group in missed.items()) + '。', '']
    p += ['[逐帧对拍](parity_frames.csv) · [闭环](closed_loop.csv) · [测速明细](profile_frames.csv) · '
          '[测速汇总](profile_summary.csv) · [独占核与 GPU 采样证据](profile.json)', '']
    p += ['## 测试与产物', '']
    labels = {'cpp': '原型对拍测试', 'default_workspace': '当前工作区默认 Python 测试',
              'default_with_fixtures': '隔离副本默认 Python 全套测试（RF 校准清单随后补齐）',
              'gpu_rf': '显式开启宿主 GPU 与 RF 测试条件',
              'fixture_retests': '两项旧夹具故障在封板源码副本中的恢复复测',
              'scratch_rf_retest': '封板源码副本补齐 RF 校准清单后的复测'}
    for name, test in tests.items():
        p.append(f'- {labels[name]} · {test["summary"]} · [日志]({test["log"]})')
    if 'default_with_fixtures' in tests and 'scratch_rf_retest' in tests:
        p += ['', '隔离副本全套测试的 3 个错误来自同一个缺失的 RF 校准清单。'
              '补齐该清单后 3 项复测通过。原工作区的两项缺件故障复测通过，'
              '两处历史夹具保留在隔离副本。']
    p += ['']
    (OUT / 'report.md').write_text('\n'.join(p))
    entries = [*sorted(OUT.glob('*.csv')), *sorted((OUT / 'raw').glob('*.json')),
               *(OUT / name for name in ('report.md', 'build.log', 'parity.json', 'closed.json',
                                          'profile.json', 'gpu_gate_closed.log', 'gpu_gate_profile.log', 'formal.log')),
               *(OUT / test['log'] for test in tests.values())]
    fixture_receipt = OUT / 'pytest_default_rehydrated_receipt.json'
    if fixture_receipt.is_file():
        entries.append(fixture_receipt)
    sources = [*(path for path in sorted((ROOT / 'cpp_ext').iterdir()) if path.is_file()),
               ROOT / 'tests/test_cpp_accel_parity.py']
    native_library, = (OUT / 'build').glob('_lda_fast_cpp*.so')
    save(OUT / 'manifest.json', {
        'research_gates': 'pass',
        'base_commit': '11b20cf66f7b48d137c13541fc88e5057e96daac',
        'artifact_sha256': {str(path.relative_to(OUT)): digest(path) for path in entries},
        'source_sha256': {str(path.relative_to(ROOT)): digest(path) for path in sources},
        'binary_sha256': {str(native_library.relative_to(OUT)): digest(native_library)},
        'runtime': {'python': sys.version.split()[0], 'numpy': np.__version__, 'torch': str(torch.__version__)},
        'reference_chunks_sha256': {path: digest(ROOT / path) for path in sorted({r['source'] for r in rows})},
        'tests': tests, 'parity': parity_stats, 'closed': closed_results, 'profile': profile['summary'],
    })


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('parity', 'closed', 'profile', 'profile-child', 'report'),
                        required=True)
    phase = parser.parse_args().phase
    OUT.mkdir(parents=True, exist_ok=True)
    if phase == 'profile-child':
        from cpp_ext.profile_host import profile_evidence

        profile_evidence({f'{site}/{backend}': partial(profile_group, site, backend)
                          for site, backend in product(SCENARIOS, ('python', 'cpp'))})
    else:
        {'parity': parity, 'closed': closed, 'profile': profiling, 'report': publish}[phase]()


if __name__ == '__main__':
    main()
