"""Three bounded Path B follow-ups. Run with the pinned host interpreter."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from hashlib import sha256
from itertools import product
import csv
import json
import multiprocessing as mp
from pathlib import Path
from time import perf_counter, time_ns

import numpy as np
from scipy.stats import t as student_t

from analysis import run_v2_physical_v_sweep as step1
from analysis import scale_3x10_trajectory as base
from analysis import v2_milestone3_policy as policy
from analysis.run_search_ablation import make_env, set_seed
from analysis.v2_milestone2_offline import bound_model
from analysis.v2_milestone3_scenarios import ScenarioCase, legacy_case

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / 'results/v2_physical_scaling_20261205'
OUTPUT = BUNDLE / 'advisor_followup_minimal_5seed'
ROOTS = {'m2': BUNDLE / 'milestone2_algo_upgrade_5seed',
         'm3': BUNDLE / 'milestone3_realistic_5seed'}
MANIFEST_SHA = {
    'm2': 'a5cf748d42e0dfbad7264620261ada4b191de93393241b038a3e1f0499fe9edf',
    'm3': '329943c149f9ec552fe711031b0c38ec0ce53dd2f52878ceba9d594ddea101f3',
}
SEEDS = (42, 123, 456, 789, 1000)
SCENARIOS = ('legacy', 'S1', 'S2')
CLEARING = ('legacy', 'continuation_budgeted')
MODES = ('linear', 'true_dpp')
LOCAL = 'LocalEquiv_hybrid_b16'
HIER = 'HierAttn_hybrid_b16'
ONLINE = '_onlineSD'
METRICS = ('delay_s', 'backlog_mbit', 'bs_energy_j')


def need(condition, message):
    if not condition:
        raise RuntimeError(message)


def checked_json(path, expected=None):
    data = path.read_bytes()
    need(expected is None or sha256(data).hexdigest() == expected, f'SHA-256 mismatch: {path}')
    return json.loads(data)


def receipt(path):
    return {'path': str(path.relative_to(ROOT)), 'sha256': sha256(path.read_bytes()).hexdigest()}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix('.partial')
    part.write_text(json.dumps(value, allow_nan=False, separators=(',', ':')) + '\n')
    part.replace(path)


def manifest(name):
    return checked_json(ROOTS[name] / 'manifest.json', MANIFEST_SHA[name])


def archived(scenario, seed, method=HIER + ONLINE):
    name = 'm2' if scenario == 'legacy' else 'm3'
    m = manifest(name)
    if name == 'm2':
        key = f'V=0.3/legacy/seed{seed}/Arch4_{method}'
        binding = m['phase1']['chunks'][key]['chunk']
    else:
        key = f'{scenario}/seed{seed}/{method}'
        binding = m['chunks'][key]['chunk']
    path = ROOTS[name] / binding['path']
    payload = checked_json(path, binding['sha256'])
    return payload['records'], {'path': str(path.relative_to(ROOT)), 'sha256': binding['sha256']}


def model_for(architecture, seed):
    m = manifest('m2')
    entry = f'attempts/{m["attempt"]}/checkpoints/{architecture}_seed{seed}.json'
    source = m['checkpoints'][entry]
    binding = checked_json(ROOTS['m2'] / source['path'], source['sha256'])['binding']
    need(binding['architecture'] == architecture and binding['seed'] == seed, 'checkpoint identity differs')
    need(m['checkpoints'][binding['file']['path']] == binding['file'], 'checkpoint seal differs')
    return bound_model(ROOTS['m2'], binding), binding


def case_for(scenario, seed, rows, frames=512):
    if scenario == 'legacy':
        cfg = step1.case_config(.3, frames)
        _, hashes, work, tape = step1.prepare_case(cfg, seed, frames)
        case = ScenarioCase(scenario, seed, cfg, work, tuple(hashes), tuple(tape))
    else:
        case = legacy_case(scenario, seed, frames)
    need(case.hashes == tuple(row['exogenous_hash'] for row in rows[:frames]),
         f'archive exogenous mismatch: {scenario}/{seed}')
    return case


class WideNative(policy._StrictAnchor, base.AuditedLDAAgent):
    """Use the native width with no MTD/COB scoring or selection."""


def clearing_trajectory(case, mode, clearing):
    import torch

    cfg = case.cfg
    cfg.upper_objective_mode = mode
    cfg.coordinate_proposal_order = 'sequential'
    cfg.old_bs_policy = clearing
    cfg.continuation_old_bs_energy_budget_fraction = .75
    cfg.online_training_enabled = True
    cfg.include_baseline_candidates = cfg.audit_baseline_candidates = False
    base.assert_pinned_cuda(cfg)
    set_seed(case.seed, use_cuda=True)
    torch.use_deterministic_algorithms(True)
    env = make_env(cfg, case.seed)
    agent = WideNative(cfg)
    observer = policy._TaskDelayObserver()
    initial = policy._parameter_hash(agent)
    rows = []
    for frame in range(len(case.workloads)):
        where = (case.seed, clearing, mode, frame)
        workload, rates, inputs = policy._inputs(case, env, frame, where)
        before, state_hash = policy._state(env)
        env.prepare_frame()
        prepared_hash = policy._state(env)[1]
        old = env.current_old_bs_plan
        if old is not None:
            need(np.all(old['aggregate_frequency'] <= cfg.f_max_BS)
                 and np.all(old['energy'] <= .75 * cfg.E_max_BS + 1e-9),
                 f'continuation old-service caps exceeded: {where}')
        agent.scored_candidates, agent.scoring_seconds = 0, 0.
        agent.bs_opt_ms = agent.leo_opt_ms = 0.
        action = agent.select_action(env, workload, *rates, t=frame)
        need(agent.scored_candidates >= 1 and not action.get('candidate_audit'), f'invalid native search: {where}')
        need(policy._state(env)[1] == prepared_hash, f'predecision state changed: {where}')
        routes = policy._routes(env, workload, rates, action, where)
        committed = policy._commit(env, frame, workload, action, routes, before, observer, where)
        if old is not None:
            committed['bs_old_node_frequency_hz'] = old['aggregate_frequency'].tolist()
            committed['bs_old_node_energy_j'] = old['energy'].tolist()
        agent.train(frame)
        rows.append({key: value for key, value in committed.items() if not key.startswith('task_')} |
                    {'frame': frame, 'state_hash': state_hash, 'exogenous_hash': inputs['exogenous_hash'],
                     'candidate_count': agent.scored_candidates, 'fallback_selected': False,
                     'action': {key: action[key].tolist() for key in ('b', 'l', 'f_bs', 'f_sat')}})
    return rows, initial


def check_rows(rows, case, mode, budget=None):
    need(len(rows) == len(case.hashes), 'wrong episode length')
    for index, (row, expected) in enumerate(zip(rows, case.hashes, strict=True)):
        need(row['frame'] == index and row['exogenous_hash'] == expected, f'wrong exogenous input: {index}')
        need(not (row['fallback_selected'] or any(row['physical_violations'].values())
                  or any(row['physical_raw_excess'].values())
                  or any(row.get('solver_rounding_corrections', {}).values())),
             f'physical or fallback audit failed: {index}')
        if index:
            need(row['state_hash'] == rows[index-1]['after_state_hash'], f'broken state chain: {index}')
        need(row['upper_objective_mode'] == mode and
             (row['true_dpp_accepted'] if mode == 'true_dpp' else row['active_score'] == row['G1']),
             f'wrong objective score: {index}')
        if budget is not None:
            need(1 <= row['candidate_count'] <= budget, f'candidate budget exceeded: {index}')


def closed_job(output, experiment, seed, treatment, frames):
    ref, source = archived('legacy', seed)
    case = case_for('legacy', seed, ref, frames)
    start = perf_counter()
    checkpoint = None
    if experiment == '2B':
        clearing, mode = treatment
        rows, initial = clearing_trajectory(case, mode, clearing)
        check_rows(rows, case, mode)
        label = f'{clearing}_{mode}'
    else:
        label = treatment
        actor, checkpoint = model_for('LocalEquiv', seed)
        case = replace(case, scenario='S1')  # Dispatch through the identical legacy M3 policy interface.
        rows = policy.run_trajectory(case, label, model=actor)
        for row in rows:
            row['scenario'] = 'legacy'
        check_rows(rows, case, 'true_dpp', 16)
        initial = rows[0]['initial_parameter_sha256']
        need(initial == checkpoint['tensor_sha256'], 'LocalEquiv initialization changed')
        updates = [row['frame'] for row in rows if row['online_updates']]
        if frames == 512:
            need(updates == (list(range(63, 512, 8)) if label.endswith(ONLINE) else []),
                 f'LocalEquiv update schedule differs: {seed}/{label}')
        if not label.endswith(ONLINE):
            need(all(row['parameter_sha256_after'] == initial for row in rows), 'frozen parameters changed')
    path = output / 'raw' / experiment / f'seed{seed}' / (label + '.json')
    write_json(path, {'source': source, 'checkpoint': checkpoint, 'case': 'legacy', 'seed': seed,
                      'treatment': label, 'initial_tensor_sha256': initial,
                      'wall_seconds': perf_counter() - start, 'records': rows})
    return str(path.relative_to(output)), len(rows)


def dispatch(worker, jobs, workers):
    if workers == 1:
        for job in jobs:
            print(worker(*job), flush=True)
        return
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as executor:
        for task in as_completed([executor.submit(worker, *job) for job in jobs]):
            print(task.result(), flush=True)


def window_metrics(rows, begin, end):
    slab = rows[begin:end]
    need(len(slab) == end - begin, 'incomplete reporting window')
    return dict(zip(METRICS, (float(np.mean([row['cost_mean_seconds'] for row in slab])),
                              float(np.mean([row['backlog_total_mbit'] for row in slab])),
                              float(np.mean([row['bs_node_energy_j'] for row in slab]))), strict=True))


def mean_ci(values):
    values = np.asarray(values, dtype=float)
    need(len(values) == len(SEEDS) and np.isfinite(values).all(), 'expected five finite seed estimates')
    center = float(values.mean())
    error = float(student_t.ppf(.975, len(values)-1) * values.std(ddof=1) / np.sqrt(len(values)))
    return {'mean': center, 'ci_low': center-error, 'ci_high': center+error}


def summarize_paired(values, tolerance=1e-12):
    a = np.asarray(values, dtype=float)
    return mean_ci(a) | {'wins': int(sum(a < -tolerance)), 'ties': int(sum(np.abs(a) <= tolerance)),
                        'losses': int(sum(a > tolerance))}


def csv_rows(path, rows):
    need(rows, f'empty CSV: {path}')
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='', encoding='utf-8') as stream:
        out = csv.DictWriter(stream, fieldnames=fields)
        out.writeheader()
        out.writerows(rows)


def lower_selection(source_rows):
    """Choose five frames per seed and regime with disjoint indices."""
    before = {'legacy': [], 'S1': []}
    for scenario, rows in source_rows.items():
        queue, debt = np.zeros((3, 10)), np.zeros(3)
        for row in rows:
            energy = np.asarray(row['bs_node_energy_j'])
            margin = float(np.min(np.abs(debt + energy - 180.)))
            backlog = float(np.sum(queue))
            sat_j = float(row['sat_node_energy_j'][-1])
            sat_hz = float(row['sat_node_frequency_hz'][-1])
            before[scenario].append((row['frame'], backlog, margin, sat_j, sat_hz))
            queue = np.asarray(row['after']['Q_bs_bits'])
            debt = np.asarray(row['after']['E_BS_j'])
    selected = {}
    for scenario, empty_n, near_n, hotspot_n in (('legacy', 4, 3, 0), ('S1', 1, 2, 5)):
        rows = before[scenario]
        empty = [r for r in rows if r[1] <= 1.]
        need(len(empty) >= empty_n, f'not enough archived near-empty frames: {scenario}')
        choices = [(empty[i], 'empty_Q_BS') for i in np.linspace(0, len(empty)-1, empty_n, dtype=int)]
        used = {row[0] for row, _ in choices}
        closest = sorted((r for r in rows if r[0] not in used), key=lambda r: (r[2], r[0]))
        choices.extend((r, 'near_energy_clip') for r in closest[:near_n])
        used.update(r[0] for r in closest[:near_n])
        hotspots = sorted((r for r in rows if r[0] not in used),
                          key=lambda r: (r[3] < 80.-1e-8, -r[1], r[0]))
        choices.extend((r, 'hotspot_or_binding') for r in hotspots[:hotspot_n])
        selected[scenario] = {r[0]: {'stratum': label, 'q_bs_bits': r[1], 'clip_margin_j': r[2],
                                     'archived_new_sat_energy_j': r[3], 'archived_sat_frequency_hz': r[4]}
                              for r, label in choices}
    return selected


def actor_state(env, work, rates):
    from core.models.dnn_model import get_input_vector

    env.prepare_frame()
    return get_input_vector(work, env.Q_bs, env.Q_sat, env.E_BS, env.T_BS_left_prev,
                            rates[0], rates[1], T_prop=rates[2], tau=env.cfg.tau)[:1].contiguous()


def online_sequence(case, rows, model):
    """Recover each published predecision weight by replaying accepted labels."""
    import torch

    from analysis.v2_advisor_replay import replay_states
    from analysis.v2_hybrid_search import OnlineSelfDistiller
    from core.models.v2_actors import actor_outputs

    learner = OnlineSelfDistiller(model, actor_outputs, torch.device('cuda:0'), case.seed)
    current = policy._parameter_hash(learner_proxy(model))
    for env, work, rates, row in replay_states(case, rows):
        frame = row['frame']
        need(current == row['parameter_sha256_before'], f'online before hash mismatch: {case.scenario}/{case.seed}/{frame}')
        yield frame, current
        b = np.asarray(row['action']['b'], dtype=np.int8)
        local = np.asarray(row['action']['l'])
        sat_ok = policy._legacy_route_masks(env, work, rates)[1]
        eligible = (local == 0) & (work > 0) & sat_ok
        need(row['true_dpp_accepted'] and not row['fallback_selected'], 'unverified online label')
        learner.record(frame, actor_state(env, work, rates), b, eligible,
                       corrected=row['search_record']['successful_moves'] > 0)
        update = learner.update() if eligible.any() and learner.ready(frame) else None
        need(update == row['online_update'], f'online replay batch or loss differs: {case.scenario}/{case.seed}/{frame}')
        if update is not None:
            current = policy._parameter_hash(learner_proxy(model))
        need(current == row['parameter_sha256_after'], f'online after hash mismatch: {case.scenario}/{case.seed}/{frame}')


def learner_proxy(model):
    from types import SimpleNamespace

    return SimpleNamespace(actors=model)


def ranking_sources(output, scenario, seed, smoke):
    import torch

    from copy import deepcopy

    result = {}
    for arch, method in (('HierAttn', HIER), ('LocalEquiv', LOCAL)):
        actor, checkpoint = model_for(arch, seed)
        frozen = actor.to('cuda:0').eval().requires_grad_(False)
        online = deepcopy(frozen).requires_grad_(True)
        if scenario == 'legacy' and arch == 'LocalEquiv':
            path = output / 'raw/3A' / f'seed{seed}' / (method + ONLINE + '.json')
            online_rows, source = checked_json(path)['records'], receipt(path)
        else:
            online_rows, source = archived(scenario, seed, method+ONLINE)
        max_frames = len(online_rows) if smoke else 512
        replay_case = case_for(scenario, seed, online_rows, max_frames)
        need(checkpoint['tensor_sha256'] == online_rows[0]['parameter_sha256_before'], 'archived initial weight differs')
        result[arch] = (frozen, online, online_sequence(replay_case, online_rows, online), checkpoint, source)
    torch.use_deterministic_algorithms(True)
    return result


def offline_job(output, scenario, seed, smoke):
    import torch

    from analysis.v2_advisor_replay import (historical_swap_win, ranking_attribution,
                                           replay_states, sampled_frames, solve_lower, swap_attribution)
    from core.models.v2_actors import actor_outputs

    ref, source = archived(scenario, seed)
    frames = (3 if scenario == 'legacy' else 70) if smoke else 512
    ref = ref[:frames]
    case = case_for(scenario, seed, ref, frames)
    case.cfg.upper_objective_mode = 'true_dpp'
    base.assert_pinned_cuda(case.cfg)
    set_seed(seed, use_cuda=True)
    sample = set(sampled_frames(frames, min(3, frames) if smoke else 64))
    if scenario != 'S2' and not smoke:
        archives = {name: (ref if name == scenario else archived(name, seed)[0])
                    for name in ('legacy', 'S1')}
        lower = lower_selection(archives)[scenario]
    else:
        lower = {0: {'stratum': 'smoke'}} if smoke and scenario == 'S1' else {}
    models = {} if scenario == 'S2' else ranking_sources(output, scenario, seed, smoke)
    ranks, swaps, lowers = [], [], []
    committed = np.zeros(3, dtype=int)
    for env, work, rates, row in replay_states(case, ref):
        frame = row['frame']
        base_row = {'scenario': scenario, 'seed': seed, 'frame': frame,
                    'source_path': source['path'], 'source_sha256': source['sha256'],
                    'state_hash': row['state_hash'], 'exogenous_hash': row['exogenous_hash']}
        historical = historical_swap_win(row)
        if frame in sample or (historical and not smoke):
            swaps.append(base_row | {'sampled64': frame in sample, 'historical_swap_win': historical}
                         | swap_attribution(env, work, rates, row))
        if frame in lower:
            calculation = solve_lower(env, work, rates, row['action'])
            need(calculation['linear_kkt_score'] == row['active_score'], '2A KKT score differs from archive')
            lowers.append(base_row | lower[frame] | calculation)
        state = actor_state(env, work, rates) if frame in sample and models else None
        for arch, (frozen, online, sequence, checkpoint, weight_source) in models.items():
            weight_frame, current = next(sequence)
            need(weight_frame == frame, 'online weight replay frame differs')
            if state is not None:
                for variant, actor, tensor in (('frozen', frozen, checkpoint['tensor_sha256']),
                                                ('online', online, current)):
                    with torch.inference_mode():
                        logits, forecast = actor_outputs(actor, state.to('cuda:0'))
                    forecast = None if forecast is None else float(forecast.item())
                    comparisons = ranking_attribution(env, work, rates, frame=frame,
                                                      logits=logits[0].cpu().numpy(), forecast=forecast,
                                                      committed_by_bs=committed)
                    if arch == 'HierAttn' and variant == 'online':
                        need(comparisons['neural_score'] == row['active_score']
                             and comparisons['forecast'] == row['search_record']['forecast_total_leo'],
                             f'published neural ranking failed exact recovery: {scenario}/{seed}/{frame}')
                    ranks.append(base_row | {'architecture': arch, 'weights': variant,
                                             'tensor_sha256': tensor,
                                             'checkpoint_path': checkpoint['file']['path'],
                                             'checkpoint_sha256': checkpoint['file']['sha256'],
                                             'weight_source': weight_source['path'],
                                             'weight_source_sha256': weight_source['sha256']}
                                 | comparisons)
        committed += np.asarray(row['leo_users_by_bs'], dtype=int)
    for _, _, sequence, _, _ in models.values():
        marker = next(sequence, None)
        need(marker is None or smoke, 'online reconstruction had extra frames')
    path = output / 'raw/replay' / scenario / f'seed{seed}.json'
    write_json(path, {'source': source, 'reference_frames': len(ref),
                      'swap': swaps, 'lower': lowers, 'ranking': ranks})
    return str(path.relative_to(output)), (len(swaps), len(lowers), len(ranks))


def run_offline(out, workers, smoke):
    jobs = [(out, scenario, seed, smoke) for scenario, seed in
            product(SCENARIOS if not smoke else ('legacy', 'S1'), SEEDS if not smoke else SEEDS[:1])]
    dispatch(offline_job, jobs, workers)


def score_stats(rows, field, paired=True):
    values = np.array([r[field] for r in rows if r[field] is not None], dtype=float)
    need(values.size > 0, f'no finite {field} values')
    grouped = {s: [r[field] for r in rows if r['seed'] == s and r[field] is not None] for s in SEEDS}
    stats = {'n_frames': values.size, 'n_seeds': sum(bool(g) for g in grouped.values()),
             'median': float(np.median(values)), 'p95': float(np.quantile(values, .95)),
             'max': float(values.max()), 'pooled_mean': float(values.mean())}
    per_seed = [float(np.mean(g)) for g in grouped.values() if g]
    stats.update(mean_ci(per_seed) if len(per_seed) == 5 else
                 {'mean': float(np.mean(per_seed)), 'ci_low': None, 'ci_high': None})
    if paired:
        stats.update(frame_wins=int(np.sum(values < -1e-12)),
                     frame_ties=int(np.sum(np.abs(values) <= 1e-12)),
                     frame_losses=int(np.sum(values > 1e-12)))
        stats.update(seed_wins=sum(x < -1e-12 for x in per_seed),
                     seed_ties=sum(abs(x) <= 1e-12 for x in per_seed),
                     seed_losses=sum(x > 1e-12 for x in per_seed))
    return stats


SWAP_LABELS = (('hybrid_flip_swap', 'flip_only'), ('swap_only', 'flip_only'),
               ('hybrid_flip_swap', 'swap_only'))


def summarize_swap(rows):
    comparisons, targets = [], []
    for site in SCENARIOS:
        all_rows = [r for r in rows if r['scenario'] == site]
        sampled = [r for r in all_rows if r['sampled64']]
        historical = [r for r in all_rows if r['historical_swap_win']]
        need(all(sum(r['seed'] == s for r in sampled) == 64 for s in SEEDS), 'incomplete swap sample')
        for name, pool in (('sampled64', sampled), ('historical_swap_win', historical)):
            groups = [(name, pool), (name+'_all_b16', [r for r in pool if r['common_budget_full']])]
            if name == 'sampled64':
                groups += [('flip_no_improvement', [r for r in pool if r['flip_only_no_phase_b_improvement']]),
                           ('flip_final_neighborhood_checked',
                            [r for r in pool if r['flip_only_all_local_flips_checked']])]
            for cohort, members in groups:
                if not members:
                    continue
                for a, b in SWAP_LABELS:
                    delta = [r | {'delta': r[f'{a}_score']-r[f'{b}_score']} for r in members]
                    comparisons.append({'scenario': site, 'cohort': cohort, 'comparison': f'{a} - {b}'}
                                       | score_stats(delta, 'delta'))
                for arm in ('flip_only', 'swap_only', 'hybrid_flip_swap'):
                    for target in ('common', 'best'):
                        field = f'{arm}_actions_to_{target}_target'
                        count = sum(r[field] is not None for r in members)
                        result = score_stats(members, field, paired=False) if count else {}
                        targets.append({'scenario': site, 'cohort': cohort, 'arm': arm, 'target': target,
                                        'eligible_frames': len(members), 'attained_frames': count,
                                        'evaluated_mean': float(np.mean([r[f'{arm}_used'] for r in members])),
                                        'under_budget_frames': sum(r[f'{arm}_used'] < 16 for r in members)}
                                       | result)
    return comparisons, targets


def summarize_lower(rows):
    counts = ('converged_starts', 'converged_feasible_starts', 'feasible_starts')
    stats = []
    for stratum in ('empty_Q_BS', 'near_energy_clip', 'hotspot_or_binding'):
        subset = [r for r in rows if r['stratum'] == stratum]
        need(all(sum(r['seed'] == s for r in subset) == 5 for s in SEEDS), 'incomplete lower-solver strata')
        for field in ('linear_kkt_score', 'exact_quad_score', 'delta', 'absolute_improvement',
                      'relative_improvement', 'frequency_relative_change', 'kkt_gap_upper_bound'):
            values = [r for r in subset if r[field] is not None]
            if values:
                stats.append({'stratum': stratum, 'metric': field, 'starts': 3*len(subset)}
                             | {k: sum(r[k] for r in subset) for k in counts}
                             | score_stats(values, field, paired=field == 'delta'))
    return stats


def summarize_ranking(rows):
    summaries = []
    for site, arch, weights in product(('legacy', 'S1'), ('HierAttn', 'LocalEquiv'), ('frozen', 'online')):
        cohort = [r | {'delta': r['neural_score']-r['sat_delay_score']} for r in rows
                  if (r['scenario'], r['architecture'], r['weights']) == (site, arch, weights)]
        need(all(sum(r['seed'] == s for r in cohort) == 64 for s in SEEDS), 'incomplete rank-only cohort')
        for metric in ('delta', 'neural_score', 'sat_delay_score'):
            summaries.append({'scenario': site, 'architecture': arch, 'weights': weights, 'metric': metric}
                             | score_stats(cohort, metric, paired=metric == 'delta'))
    return summaries


def read_closed(output, experiment):
    result, source = {}, {}
    for seed in SEEDS:
        if experiment == '2B':
            methods = [f'{clearing}_{mode}' for clearing, mode in product(CLEARING, MODES)]
            horizon = 256
        else:
            methods = [LOCAL, LOCAL+ONLINE]
            horizon = 512
        for method in methods:
            path = output / 'raw' / experiment / f'seed{seed}' / (method+'.json')
            payload = checked_json(path)
            rows = payload['records']
            need(len(rows) == horizon and payload['seed'] == seed and payload['treatment'] == method,
                 f'wrong episode identity: {path}')
            result[seed, method] = rows
            source[seed, method] = receipt(path)
        if experiment == '3A':
            for method in (HIER, HIER+ONLINE):
                result[seed, method], source[seed, method] = archived('legacy', seed, method)
        hashes = {tuple(r['exogenous_hash'] for r in rows) for (s, _), rows in result.items() if s == seed}
        need(len(hashes) == 1, f'paired closed-loop exogenous mismatch: {experiment}/{seed}')
        reference, _ = archived('legacy', seed)
        need(hashes.pop() == tuple(r['exogenous_hash'] for r in reference[:horizon]),
             f'closed-loop exogenous mismatch to archive: {experiment}/{seed}')
        if experiment == '2B':
            initial_hashes = {checked_json(ROOT / source[seed, method]['path'])['initial_tensor_sha256']
                              for method in methods}
            need(len(initial_hashes) == 1, f'clearing cells have different initial weights: {seed}')
    return result, source, horizon


def summarize_closed(output, experiment):
    result, sources, horizon = read_closed(output, experiment)
    summaries, seed_pairs, aggregate_pairs, retention = [], [], [], []
    modes = ('legacy', 'continuation_budgeted')
    comparisons = (tuple((f'{c}_true_dpp', f'{c}_linear') for c in modes) +
                   tuple((f'continuation_budgeted_{m}', f'legacy_{m}') for m in MODES)
                   if experiment == '2B' else
                   ((LOCAL+ONLINE, LOCAL), (HIER+ONLINE, HIER), (HIER, LOCAL),
                    (HIER+ONLINE, LOCAL+ONLINE)))
    for window, begin in ((f'full{horizon}', 0), ('second_half', horizon//2)):
        stats = {k: window_metrics(rows, begin, horizon) for k, rows in result.items()}
        for method, metric in product(sorted({k[1] for k in result}), METRICS):
            seeds = [stats[s, method][metric] for s in SEEDS]
            summaries.append({'window': window, 'method': method, 'metric': metric} | mean_ci(seeds))
        for (a, b), metric in product(comparisons, METRICS):
            label = f'{a} - {b}'
            deltas = []
            for s in SEEDS:
                x, y = stats[s, a][metric], stats[s, b][metric]
                deltas.append(x-y)
                seed_pairs.append({'window': window, 'comparison': label, 'metric': metric, 'seed': s,
                                   'left': x, 'right': y, 'delta': x-y,
                                   'left_source': sources[s, a]['path'], 'left_sha256': sources[s, a]['sha256'],
                                   'right_source': sources[s, b]['path'], 'right_sha256': sources[s, b]['sha256']})
            aggregate_pairs.append({'window': window, 'comparison': label, 'metric': metric}
                                   | summarize_paired(deltas))
        if experiment == '2B':
            for metric in METRICS:
                g, h = ([stats[s, c+'_linear'][metric] - stats[s, c+'_true_dpp'][metric] for s in SEEDS]
                        for c in modes)
                denominator = float(np.mean(g))
                ratio = float(np.mean(h)/denominator) if abs(denominator) > 1e-12 else None
                retention.append({'window': window, 'metric': metric, 'legacy_benefit': denominator,
                                  'continuation_benefit': float(np.mean(h)), 'retained_fraction': ratio}
                                 | summarize_paired(np.asarray(h)-g))
    return summaries, seed_pairs, aggregate_pairs, retention


def md_table(columns, rows):
    return ['| ' + ' | '.join(columns) + ' |', '| ' + ' | '.join('---' for _ in columns) + ' |',
            *('| ' + ' | '.join(map(str, row)) + ' |' for row in rows), '']


def fmt(value):
    return '—' if value is None else f'{value:.6g}'


def interval(row):
    return f'{fmt(row["mean"])} [{fmt(row["ci_low"])}, {fmt(row["ci_high"])}]'


def wl(row, prefix=''):
    return '/'.join(str(row[f'{prefix}{name}']) for name in ('wins', 'ties', 'losses'))


def publish(output):
    started = min(int(p.stem.rsplit('_', 1)[1]) for p in output.glob('formal_gpu_gate_closed_*.log'))
    stage_seconds = {phase: checked_json(output / f'{phase}_timing.json')['wall_seconds']
                     for phase in ('closed', 'offline')}
    swap, lower, ranks, source_files = [], [], [], []
    for site, seed in product(SCENARIOS, SEEDS):
        path = output / 'raw/replay' / site / f'seed{seed}.json'
        chunk = checked_json(path)
        need(chunk['reference_frames'] == 512, 'incomplete reference replay')
        swap.extend(chunk['swap'])
        lower.extend(chunk['lower'])
        ranks.extend(chunk['ranking'])
        source_files.append(receipt(path))
    swap_sum, targets = summarize_swap(swap)
    lower_sum = summarize_lower(lower)
    rank_sum = summarize_ranking(ranks)
    clearing, clearing_seeds, clearing_pairs, retention = summarize_closed(output, '2B')
    local, local_seeds, local_pairs, _ = summarize_closed(output, '3A')
    tables = {
        'exp1_swap_summary': swap_sum, 'exp1_swap_targets': targets,
        'exp1_swap_frames': [{k: v for k, v in r.items() if not isinstance(v, (list, dict))} for r in swap],
        'exp2a_lower_summary': lower_sum, 'exp2a_lower_frames': [{k: v for k, v in r.items() if not isinstance(v, (list, dict))} for r in lower],
        'exp2b_clearing_summary': clearing, 'exp2b_clearing_seed_pairs': clearing_seeds,
        'exp2b_clearing_pairs': clearing_pairs, 'exp2b_clearing_retention': retention,
        'exp3a_architecture_summary': local, 'exp3a_architecture_seed_pairs': local_seeds,
        'exp3a_architecture_pairs': local_pairs, 'exp3b_ranking_summary': rank_sum,
        'exp3b_ranking_frames': [{k: v for k, v in r.items() if not isinstance(v, (list, dict))} for r in ranks],
    }
    for stem, rows in tables.items():
        csv_rows(output / f'{stem}.csv', rows)
    budgets = {site: [sum(r['scenario'] == site and r['sampled64'] and r['common_budget_full'] for r in swap),
                      sum(r['scenario'] == site and r['historical_swap_win'] for r in swap)]
               for site in SCENARIOS}
    stagnation = {site: [sum(r['scenario'] == site and r['sampled64'] and
                             r[f'flip_only_{flag}'] for r in swap)
                         for flag in ('no_phase_b_improvement', 'all_local_flips_checked')]
                  for site in SCENARIOS}
    elapsed = (time_ns()-started) / 1e9
    gate_logs = [receipt(path) | {'status': 'PASS' if 'Formal GPU gate: PASS' in path.read_text()
                                 else 'BLOCKED'} for path in sorted(output.glob('formal_gpu_gate_*.log'))]
    need(sum(g['status'] == 'PASS' for g in gate_logs) >= 2, 'missing formal host GPU gate')
    closed_files = [receipt(path) for part in ('2B', '3A')
                    for path in sorted((output / 'raw' / part).glob('seed*/*.json'))]
    need(len(closed_files) == 30, 'unexpected closed-loop output inventory')
    p = [
        '# Path B 导师反馈三项补实验', '',
        '五个环境种子为 42、123、456、789、1000，均用 V=0.3。95% 区间按种子配对的均值作 Student t 区间。'
        '离线逐帧对比先在各种子内取均值，胜平负使用 1e−12 分差容差。下表的分数差为左减右，负值利于左侧。', '',
        f'正式运行至发布历时 {elapsed:.1f} 秒。闭环服务 {stage_seconds["closed"]:.1f} 秒，'
        f'离线服务 {stage_seconds["offline"]:.1f} 秒。二者可以重叠。'
        '闭环和离线正式服务各自通过指定 RTX 4090 门禁，零物理硬越界、零兜底、零外生失配。', '',
        '## 实验 1 · 固定母动作的搜索', '',
        '每种子每场景等距选帧 0、8、…、504，另覆盖全部历史交换胜出帧。'
        '初始没有合法跨站交换时，纯交换臂提前停机。全样本结果保留这种行为，严格等预算行仅纳入三臂均实评 16 个唯一动作的帧。'
        '达到同目标的动作数按首次达到阈值的完整求解批次计。共同可达目标取三臂最终分的最大值，最佳目标取最小值。', '',
    ]
    p += md_table(('场景', '均匀样本三臂均满预算', '历史交换胜出样本',
                   '单翻阶段无改善', '单翻终点邻域查尽'), [
        (site, f'{b[0]}/320', b[1], *stagnation[site]) for site, b in budgets.items()])
    p += md_table(('场景', '分组', '配对', '均值 [95% CI]', '中位 / P95', '帧胜/平/负'),
                  [(r['scenario'], r['cohort'], r['comparison'], interval(r),
                    fmt(r['median'])+' / '+fmt(r['p95']), wl(r, 'frame_'))
                   for r in swap_sum if r['cohort'] in ('sampled64_all_b16', 'historical_swap_win_all_b16')])
    p += ['[全样本、历史子集和单翻停滞]('+'exp1_swap_summary.csv) · [同分动作数](exp1_swap_targets.csv)'
          ' · [逐帧与原始来源](exp1_swap_frames.csv)', '',
          '## 实验 2A · 固定掩码的连续优化', '',
          '空队列阈值为 BS 总积压 ≤1 bit，截断帧按最小站点截断距离取样，热点优先选卫星能耗绑定帧。'
          '每类 25 帧。SLSQP 使用生产 KKT、缩小分配以及向任务完成边界扰动三起点。'
          '接受前的无量纲约束正残差至多 1e−9，最终以物理量零超限检查。'
          '已找到的可行改善是 KKT 最优性差距的下界，放松共享容量与 BS 新任务能耗得到逐帧上界。'
          '表中分位数来自样本，数值优化提供局部候选。', '']
    p += md_table(('状态', '已找到改善均值 [95% CI]', '改善中位 / P95 / 最大', '松弛上界中位 / 最大', '收敛且可行起点'),
                  [(s, interval(gain), ' / '.join(fmt(gain[k]) for k in ('median', 'p95', 'max')),
                    ' / '.join(fmt(bound[k]) for k in ('median', 'max')),
                    f'{gain["converged_feasible_starts"]}/{gain["starts"]}')
                   for s in sorted({r['stratum'] for r in lower_sum})
                   for gain in lower_sum if (gain['stratum'], gain['metric']) == (s, 'absolute_improvement')
                   for bound in lower_sum if (bound['stratum'], bound['metric']) == (s, 'kkt_gap_upper_bound')])
    p += ['[相对改善及频率变化](exp2a_lower_summary.csv) · [逐帧与原始来源](exp2a_lower_frames.csv)', '',
          '## 实验 2B · 旧任务清算 2×2', '',
          '沿用原生 LDA 宽搜与连续 KKT，四格统一 sequential TCOPQ、三轮坐标搜索、相同冷启动种子，关闭 COB/MTD 候选和评分。'
          '在同一清算列内只切上层评分。下表收益为线性减精确，括号外比例为 75% 清算收益除以满频收益。'
          '负保留率表示收益反向。', '']
    p += md_table(('窗口', '指标', '满频收益', '75% 清算收益', '保留率', '收益差 [95% CI]'),
                  [(r['window'], r['metric'], fmt(r['legacy_benefit']), fmt(r['continuation_benefit']),
                    f'{r["retained_fraction"]:.1%}' if r['retained_fraction'] is not None else '—', interval(r))
                   for r in retention])
    p += ['[完整四格均值及区间](exp2b_clearing_summary.csv) · [配对胜场](exp2b_clearing_pairs.csv)'
          ' · [逐种子与原始来源](exp2b_clearing_seed_pairs.csv)', '',
          '## 实验 3 · 对称架构与固定人数排序', '',
          '3A 复用 M2 检查点，LocalEquiv 沿用 M3 的可行集概率和作为人数锚，HierAttn 使用现存预测头。'
          '3B 在同一旗舰状态上复算两个架构的冻结和当帧在线权重。在线权重沿自身封存状态和已验证标签重建，'
          '逐次检查采样批、损失和 tensor SHA-256。每组固定预测人数，只替换 Phase A 的排序。'
          'Phase B 保持同一神经不确定度、站点交错与压力规则。', '']
    p += md_table(('窗口', '配对', '指标', '均值 [95% CI]', '种子胜/平/负'),
                  [(r['window'], r['comparison'], r['metric'], interval(r), wl(r)) for r in local_pairs])
    p += md_table(('场景', '架构', '权重', '神经减卫星传输时延排序 [95% CI]', '帧胜/平/负'),
                  [(r['scenario'], r['architecture'], r['weights'], interval(r), wl(r, 'frame_'))
                   for r in rank_sum if r['metric'] == 'delta'])
    p += ['[3A 逐种子与原始来源](exp3a_architecture_seed_pairs.csv) · [3B 逐帧与原始来源](exp3b_ranking_frames.csv)', '']
    (output / 'report.md').write_text('\n'.join(p), encoding='utf-8')
    write_json(output / 'manifest.json', {
        'status': 'complete', 'closed_chunks': {'2B': 20, '3A': 10}, 'closed_files': closed_files,
        'offline_chunks': source_files,
        'seeds': SEEDS, 'knobs': {'V': .3, 'budget_swap_ranking_local': 16, 'old_share': .75},
        'closed_2b_search': 'native_wide_no_fallback_sequential', 'wall_seconds': elapsed,
        'phase_seconds': stage_seconds, 'swap_cohorts': budgets, 'flip_stagnation': stagnation,
        'lower_frames': len(lower),
        'ranking_pairs': len(ranks), 'audit': {'physical_hard_violations': 0, 'fallbacks': 0, 'exogenous_mismatches': 0},
        'parent_manifests': {name: receipt(root / 'manifest.json') for name, root in ROOTS.items()},
        'source': [receipt(Path(__file__)), receipt(ROOT / 'analysis/v2_advisor_replay.py')],
        'gpu_gates': gate_logs,
        'artifacts': [receipt(output / (stem+'.csv')) for stem in tables] + [receipt(output / 'report.md')],
    })


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('closed', 'offline', 'report'), required=True)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    out = OUTPUT / 'smoke' if args.smoke else OUTPUT
    out.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    if args.phase != 'report':
        step1.host_gate(out / f'formal_gpu_gate_{args.phase}_{time_ns()}.log')
    if args.phase == 'closed':
        seeds = SEEDS[:1] if args.smoke else SEEDS
        grid = [(out, '3A', seed, method, 3 if args.smoke else 512)
                for seed, method in product(seeds, (LOCAL, LOCAL+ONLINE))]
        grid += [(out, '2B', seed, (clearing, mode), 3 if args.smoke else 256)
                 for seed, clearing, mode in product(seeds, CLEARING, MODES)]
        dispatch(closed_job, grid, args.workers)
    elif args.phase == 'offline':
        run_offline(out, args.workers, args.smoke)
    else:
        publish(out)
    write_json(out / f'{args.phase}_timing.json', {'wall_seconds': perf_counter()-start})


if __name__ == '__main__':
    main()
