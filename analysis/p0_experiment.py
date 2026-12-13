"""Gated, resumable P0 experiment. Run from the project root with the frozen RF PYTHONPATH."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import fcntl
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import torch

from analysis import run_v2_milestone3_realistic as m3
from analysis import v2_milestone3_policy as policy
from analysis import v2_milestone3_scenarios as sc
from analysis.run_v2_milestone3_realistic import require
from analysis.v2_milestone2_offline import bound_model

ROOT = m3.SOURCE
OLD = ROOT / sc.OUTPUT_RELATIVE
OUT = OLD.with_name('p0_audit_fixes_5seed')
M2 = ROOT / sc.M2_OUTPUT_RELATIVE
STEP2 = ROOT / sc.step2.OUTPUT_RELATIVE
OLD_SHA = '329943c149f9ec552fe711031b0c38ec0ce53dd2f52878ceba9d594ddea101f3'
G1, DPP, C = 'LDA_G1', 'LDA_trueDPP', 'C_trueDPP_b16'
H = 'HierAttn_hybrid_b16'
FAST, ONLINE = H + '_fastSD', H + '_onlineSD'
RF = (G1, DPP, 'MTD', C, H, FAST)
CORE = (ONLINE, C, DPP, G1)
CELLS = {G1: 'LDA_linear_seq', 'LDA_linear_interleaved': 'LDA_linear_interleaved',
         'LDA_trueDPP_seq': 'LDA_trueDPP_seq', DPP: 'LDA_trueDPP_interleaved'}
CROSS = {'LDA_linear_interleaved': G1, 'LDA_trueDPP_seq': DPP}
LEGACY = (*CORE, *CROSS)
CONFIG_KEYS = ('sat_resource_model', 'completion_accounting_mode', 'completion_tolerance_bits',
               'upper_objective_mode', 'coordinate_proposal_order', 'include_baseline_candidates',
               'online_training_enabled', 'eval_budget', 'dnn_device')


def jobs():
    for s in ('S3', 'S1', 'S2'):
        for seed in sc.SEEDS:
            for method in (RF if s == 'S3' else LEGACY):
                yield s, seed, method


def configure(case, method):
    rf = case.scenario == 'S3'
    require(method in (RF if rf else LEGACY), f'unknown method {method}')
    name = CROSS.get(method, method)
    if rf and name in policy.ANCHORS:
        # S3 inherited Step 2 native search (including COB/MTD), not the
        # M3 budgeted, no-fallback native search introduced for S1/S2.
        cfg, order = sc.step2.native_policy(case.cfg, name, 'rf')
        cfg.coordinate_proposal_order = order
        learn = None
    else:
        cfg, learn = policy._configured(case, name, archive=rf and name == H)
        if method in CROSS:
            cfg.coordinate_proposal_order = 'interleaved' if name == G1 else 'sequential'
    cfg.completion_accounting_mode = 'unified'
    cfg.completion_tolerance_bits = 1e-6
    cfg.sat_resource_model = 'single_sat_shared' if rf else 'multi_sat_ledger'
    return name, cfg, learn


class Observer(policy._TaskDelayObserver):
    def observe(self, env, frame, workload, action, routes, plan, where):
        result = super().observe(env, frame, workload, action, routes, plan, where)
        d = action['details']
        result['task_zeroed_events']['old_bs_max_raw_residual_bits'] = float(
            d['raw_l_left_old_bs'][d['zeroed_old_bs']].max(initial=0.))
        result['old_bs_occupied'] = d['old_bs_occupied'].tolist()
        if env.cfg.sat_resource_model == 'single_sat_shared':
            result.update(satellite_id=plan['current_sat_id'], sat_occupied=plan['occupied'],
                          sat_old_service_bits=float(plan['current_sat_old_service'].sum()),
                          sat_new_service_bits=float(d['l_proc_sat'].sum()),
                          sat_old_energy_j=plan['current_sat_old_energy'],
                          sat_new_energy_j=float(d['e_sat_new']))
        return result


def rf_anchor(case, method, cfg):
    """Re-run Step 2 agents and apply the M3 observer and commit checks."""
    base = policy.base
    native = method in policy.NATIVE
    if native:
        base.assert_pinned_cuda(cfg)
        torch.use_deterministic_algorithms(True)
    policy.set_seed(case.seed, use_cuda=native)
    env = policy.make_env(cfg, case.seed)
    agent = base._AGENT_CLASSES[method](cfg)
    np.random.seed(case.seed)
    initial = policy._parameter_hash(agent) if native else None
    observer = Observer()
    rows = []
    for frame in range(len(case.workloads)):
        where = (case.scenario, case.seed, method, frame)
        work, rates, inputs = policy._inputs(case, env, frame, where)
        before, state = policy._state(env)
        agent.scored_candidates, agent.scoring_seconds = 0, 0.
        act = agent.select_action(env, work, *rates, t=frame)
        require(policy._state(env)[1] == state, f'policy mutated state {where}')
        routes = policy._routes(env, work, rates, act, where)
        committed = policy._commit(env, frame, work, act, routes, before, observer, where)
        selected, winner, tie = base._fallback_attribution(act)
        rows.append(dict(**inputs, **committed, scenario='S3', seed=case.seed, frame=frame,
                         method=method, state_hash=state, compute_device=cfg.dnn_device,
                         candidate_count=agent.scored_candidates, fallback_selected=selected,
                         fallback_winner=winner, fallback_score_tie=tie,
                         candidate_audit=act.get('candidate_audit'), search_record=act.get('search_record'),
                         action={k: act[k].tolist() for k in ('b', 'l', 'f_bs', 'f_sat')},
                         online_adaptation_enabled=False, online_updates=0))
    if native:
        rows[0]['initial_parameter_sha256'] = initial
        rows[-1]['final_parameter_sha256'] = policy._parameter_hash(agent)
    return rows


def trajectory(case, method, model):
    name, cfg, learn = configure(case, method)
    if case.scenario == 'S3' and name in policy.ANCHORS:
        return rf_anchor(case, name, cfg)
    # Each worker has one active trajectory. Keep the original M3 loop,
    # replay, deterministic seed setup, and weight checks unchanged.
    with patch.object(policy, '_configured', return_value=(cfg, learn)), \
            patch.object(policy, '_TaskDelayObserver', Observer):
        rows = policy.run_trajectory(case, name, model=model)
    for row in rows:
        row['method'] = method
    return rows


def manifest():
    path = OLD / 'manifest.json'
    require(hashlib.sha256(path.read_bytes()).hexdigest() == OLD_SHA, 'M3 manifest changed')
    return m3.read_sealed(path)


def previous(doc, job):
    scenario, seed, method = job
    key = f'{scenario}/seed{seed}/{CROSS.get(method, method)}'
    ref = (doc['archived_controls'] if key in doc['archived_controls'] else doc['chunks'])[key]
    directory = {'m2': M2, 'step2': STEP2, None: OLD}[ref.get('archive')]
    return directory, ref


def historical(doc, job):
    root, ref = previous(doc, job)
    return json.loads(sc.step2.check_receipt(root, ref['chunk']).read_bytes())['records']


def verify(rows, job, hashes, weight):
    scenario, seed, method = job
    require(len(rows) == len(hashes) == sc.HORIZONS[scenario], f'length {job}')
    native = method in CELLS
    adaptive = method in (ONLINE, FAST) or (native and scenario != 'S3')
    cap = 1 if method == 'MTD' else None if native and scenario == 'S3' else 16
    for i, (row, digest) in enumerate(zip(rows, hashes, strict=True)):
        require((row['scenario'], row['seed'], row['method'], row['frame']) == (*job, i)
                and row['exogenous_hash'] == digest == policy.base.hash_inputs(row)
                and row['candidate_count'] >= 1 and (cap is None or row['candidate_count'] <= cap)
                and not any(row['physical_violations'].values())
                and not any(row['physical_raw_excess'].values())
                and row['online_adaptation_enabled'] == adaptive
                and (adaptive or not row['online_updates'])
                and (not (native or weight) or row['compute_device'].startswith('cuda'))
                and (scenario != 'S3' or row['satellite_id'] == 'ISS_25544')
                and (not i or rows[i-1]['after_state_hash'] == row['state_hash']),
                f'invalid frame {job} {i}')
    if weight:
        policy.verify_initial_weight(rows, weight, job)
    if native or weight:
        require((rows[0]['initial_parameter_sha256'] != rows[-1]['final_parameter_sha256']) == adaptive,
                f'adaptation differs {job}')


def chunk(job):
    s, seed, method = job
    return OUT / 'chunks' / s / f'seed{seed}' / f'{method}.json'


def init_worker(log):
    os.environ['LDA_GPU_GATE_LOG'] = log
    sc.step2.configure_threads()
    policy.base.assert_pinned_cuda(type('Device', (), {'dnn_device': 'cuda:0'}))


def execute(case, method, weight, identity, gate):
    job = (case.scenario, case.seed, method)
    path = chunk(job)
    _, cfg, _ = configure(case, method)
    config = {key: getattr(cfg, key, None) for key in CONFIG_KEYS}
    key = dict(job=list(job), identity=identity, config=config, weight=weight,
               reference=m3.checksum(list(case.hashes)))
    if path.exists():
        doc = m3.read_sealed(path)
        require(all(doc[k] == v for k, v in key.items()), f'stale run {path}')
        rows = doc['records']
        verify(rows, job, case.hashes, weight)
    else:
        model = bound_model(M2, weight) if weight else None
        rows = trajectory(case, method, model)
        verify(rows, job, case.hashes, weight)
        m3.seal(OUT, path, dict(**key, gate=gate, records=policy._archive_comparison_value(rows)))
    return m3.receipt(OUT, path)


def run(workers):
    m3.gpu_environment()
    require(Path.cwd() == ROOT and OUT.resolve() == OUT and 1 <= workers <= 20, 'invalid root/workers')
    invocation = OUT / 'invocations' / uuid4().hex
    gate = m3.run_gate(ROOT, OUT, invocation)
    log = m3.verify_gate(OUT, OUT, gate)
    print(log.read_text(), flush=True)
    old = manifest()
    sources = m3.source_snapshot()
    rf, protocol, evidence = sc.rf_cases(ROOT, sources)
    cases = {(s, seed): rf[seed] if s == 'S3' else sc.legacy_case(s, seed)
             for s in sc.HORIZONS for seed in sc.SEEDS}
    for job in jobs():
        require(m3.checksum(list(cases[job[:2]].hashes)) == previous(old, job)[1]['checks']['inputs_sha256'],
                f'M3 reference differs {job}')
    print('M3 inputs verified for 15 scenarios/seeds', flush=True)
    identity = dict(sources={k: v for k, v in sources.items() if not k.startswith('tests/')
                             and not k.startswith('analysis/p0_report')},
                    m3=OLD_SHA, jobs=list(jobs()), rf=evidence,
                    references={f'{s}/{seed}': list(c.hashes) for (s, seed), c in cases.items()})
    signature = m3.checksum(identity)
    m3.seal(OUT, invocation / 'inputs.json', identity)
    receipts = {}
    failures = []
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('spawn'),
                             initializer=init_worker, initargs=(str(log),)) as pool:
        futures = {}
        for job in jobs():
            s, seed, method = job
            weight = old['identity']['weights'][f'HierAttn/seed{seed}'] if method.startswith(H) else None
            future = pool.submit(execute, cases[s, seed], method, weight, signature, gate)
            futures[future] = job
        for f in as_completed(futures):
            key = '/'.join(map(str, futures[f]))
            try:
                receipts[key] = f.result()
                print('DONE', len(receipts), key, flush=True)
            except Exception as exc:
                import traceback
                traceback.print_exc()
                failures.append((key, str(exc)))
                print('FAILED', key, exc, flush=True)
    require(not failures and len(receipts) == 90, f'incomplete {failures}')
    sc.step2.recheck_rf(protocol)
    m3.seal(OUT, OUT / 'science.json', dict(identity=signature, gate=gate, chunks=receipts,
                                          inputs=m3.receipt(OUT, invocation / 'inputs.json')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=12)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.workers)
