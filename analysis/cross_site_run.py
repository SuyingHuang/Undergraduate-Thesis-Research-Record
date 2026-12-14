"""Closed-loop cross-site attention ablation and matched-state counterfactuals.

The runner owns the GPU gate, the 15 scenario/seed groups, the five closed-loop
arms and the two mother-trajectory replays used for the counterfactual search.
It intentionally returns only sealed raw rows; reporting belongs elsewhere.

Run from the project root with the pinned formal interpreter::

    python -m analysis.cross_site_run
    python -m analysis.cross_site_run --offline
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from dataclasses import replace
import fcntl
import json
import math
import multiprocessing
import os
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import numpy as np

from analysis import p0_experiment as p0
from analysis import run_v2_milestone3_realistic as m3
from analysis import run_v2_physical_v_sweep as step1
from analysis import v2_milestone3_policy as policy
from analysis import v2_milestone3_scenarios as sc
from analysis.v2_milestone3_scenarios import ScenarioCase


ROOT = m3.SOURCE
OUT = ROOT / 'results/v2_physical_scaling_20261205/ablation_cross_site_attn_5seed'
SCHEMA = 'v2-cross-site-attn-ablation-v1'

# ``legacy`` is the V=0.3 baseline episode; S1/S2 are the Milestone 3 legacy
# episodes.  All three use the legacy channel backend and a 512-frame horizon.
SCENARIOS = ('legacy', 'S1', 'S2')
SEEDS = tuple(sc.SEEDS)
FRAMES = 512
HORIZONS = {name: FRAMES for name in SCENARIOS}

ARMS = ('LocalEquiv', 'LocalEquiv_K', 'CrossPool_K', 'HierAttn', 'PressureRule_K4')
HEADED = ('LocalEquiv_K', 'CrossPool_K', 'HierAttn')
PRESSURE = 'PressureRule_K4'

# Phase B is a same-state intervention on the two model mothers.
CF_MOTHERS = ('HierAttn', 'LocalEquiv_K')
CF_RANKERS = ('LocalEquiv_K', 'CrossPool_K', 'HierAttn', 'PressureRule', 'SatDelay')
CF_SNAPSHOTS = ('online', 'frozen')
CF_FRAMES = tuple(range(256, 512, 8))
CF_FRAME_SET = frozenset(CF_FRAMES)
BUDGET = 16

RAW_KEYS = frozenset(('frame', 'anchor', 'snapshot', 'ranker', 'phase_a', 'final'))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def jobs():
    """Yield the 15 scenario/seed groups in the fixed execution order."""
    for scenario in SCENARIOS:
        for seed in SEEDS:
            yield scenario, seed


def raw_path(out, scenario, seed, name):
    require(scenario in SCENARIOS and name in ARMS, f'unknown raw key {(scenario, name)}')
    return Path(out) / 'raw' / f'{scenario}_{seed}_{name}.json'


def case_horizon(case):
    return len(case.workloads)


def expected_cf(scenario):
    return (0 if scenario == 'legacy'
            else len(CF_FRAMES) * len(CF_SNAPSHOTS) * len(CF_RANKERS))


def _readonly(array):
    array.setflags(write=False)
    return array


def _m3_reference(scenario, seed):
    """Return the archived M3 input checksum from the sealed manifest."""
    root = ROOT / sc.OUTPUT_RELATIVE
    path = root / 'manifest.json'
    document = m3.read_sealed(path)
    key = f'{scenario}/seed{seed}/HierAttn_hybrid_b16_onlineSD'
    tables = (document.get('chunks', {}), document.get('archived_controls', {}))
    reference = next((table[key] for table in tables if key in table), None)
    require(reference is not None and 'checks' in reference and 'inputs_sha256' in reference['checks'],
            f'M3 manifest has no input checksum for {key}')
    return reference['checks']['inputs_sha256']


def _verify_m3_case(case):
    require(case.scenario in ('S1', 'S2'), f'not an M3 legacy case: {case.scenario}')
    require(len(case.workloads) == len(case.hashes) == HORIZONS[case.scenario],
            f'M3 case length differs: {(case.scenario, case.seed)}')
    require(all(m3.is_sha(value) for value in case.hashes),
            f'M3 case has a malformed frame hash: {(case.scenario, case.seed)}')
    expected = _m3_reference(case.scenario, case.seed)
    require(m3.checksum(list(case.hashes)) == expected,
            f'M3 reference changed for {(case.scenario, case.seed)}')


def build_case(scenario, seed):
    """Build one frozen 512-frame case and verify its input lineage."""
    require(scenario in SCENARIOS and type(seed) is int and seed in SEEDS,
            f'unknown scenario/seed {(scenario, seed)}')
    if scenario == 'legacy':
        cfg = step1.case_config(sc.BASE_V, FRAMES)
        canonical, hashes, workloads, tape = step1.prepare_case(cfg, seed, FRAMES)
        require(len(canonical) == len(hashes) == len(workloads) == len(tape) == FRAMES,
                f'incomplete legacy case for seed {seed}')
        require(list(hashes) == list(canonical[:FRAMES]),
                f'legacy prepared hashes differ from canonical inputs for seed {seed}')
        workloads = _readonly(np.asarray(workloads, dtype=np.float64))
        tape = tuple(tape)
        for entry in tape:
            for name in ('R_bs', 'R_sat', 'T_prop'):
                _readonly(entry[name])
            _readonly(entry['rng_state'][1])
        return ScenarioCase('legacy', seed, cfg, workloads, tuple(hashes), legacy_tape=tape)
    case = sc.legacy_case(scenario, seed)
    _verify_m3_case(case)
    return case


def configure(case):
    """Use the P0 ONLINE configuration for every arm.

    The legacy baseline is temporarily renamed S1 because ``p0.configure``
    dispatches legacy-style cases by scenario name.  The rename only affects
    the configuration lookup; the returned case keeps its real scenario name.
    """
    source = replace(case, scenario='S1') if case.scenario == 'legacy' else case
    name, cfg, learning = p0.configure(source, p0.ONLINE)
    require(name == p0.ONLINE and learning == 'onlineSD',
            f'P0 ONLINE configuration differs: {(name, learning)}')
    require(cfg.completion_accounting_mode == 'unified'
            and cfg.completion_tolerance_bits == 1e-6
            and cfg.K_p == .3
            and cfg.upper_objective_mode == 'true_dpp'
            and cfg.resource_solver == 'coupled'
            and cfg.old_bs_policy == 'legacy'
            and cfg.channel_backend == 'legacy',
            'P0/ablation physical configuration differs')
    cfg.sim_frames = case_horizon(case)
    return cfg


def _model_hash(model):
    return policy._parameter_hash(SimpleNamespace(actors=model))


def _device_for(model, cfg):
    import torch

    if model is not None:
        parameter = next(model.parameters(), None)
        if parameter is not None:
            return parameter.device
    return torch.device('cuda:0' if str(cfg.dnn_device).startswith('cuda') else 'cpu')


def load_model(out, name, seed):
    """Load the frozen, eval-mode CUDA actor produced by the offline work order."""
    from analysis import cross_site_offline

    model = cross_site_offline.load(Path(out), name, seed)
    require(model is not None, f'offline model missing: {(name, seed)}')
    model.eval()
    return model


def make_agent(cfg, name, model=None, anchor=None):
    """Bind the search work order's Milestone2Agent for one arm or ranker."""
    from analysis import cross_site_search

    if name == 'PressureRule':
        name = PRESSURE
    return cross_site_search.make(cfg, name, model=model, anchor=anchor)


def verify_rows(rows, case, name):
    """Verify every closed-loop frame and the parameter/state chains."""
    require(name in ARMS, f'unknown arm {name}')
    require(isinstance(rows, list) and len(rows) == case_horizon(case)
            == len(case.hashes), f'row count differs: {(case.scenario, case.seed, name)}')
    from analysis.scale_3x10_trajectory import hash_inputs

    adaptive = name != PRESSURE
    for index, row in enumerate(rows):
        where = (case.scenario, case.seed, name, index)
        require((row.get('scenario'), row.get('seed'), row.get('method'), row.get('frame'))
                == (case.scenario, case.seed, name, index), f'invalid row identity {where}')
        require(row.get('exogenous_hash') == case.hashes[index]
                == hash_inputs(row), f'exogenous hash mismatch {where}')
        require(not any(row['physical_violations'].values())
                and not any(row['physical_raw_excess'].values()),
                f'physical hard violation {where}')
        require(row.get('fallback_selected') is False, f'fallback selected {where}')
        audit, search = row['candidate_audit'], row['search_record']
        require(not audit.get('evaluated') and not audit.get('baseline_selected'),
                f'fallback candidate in audit {where}')
        require(int(search.get('reserved_fallback', -1)) == 0
                and int(search.get('fallback_used', -1)) == 0,
                f'reserved fallback capacity {where}')
        count = int(row['candidate_count'])
        require(1 <= count <= BUDGET, f'candidate budget b>16 {where}')
        require(1 <= int(search.get('used', -1)) == count, f'candidate ledger differs {where}')
        require(1 <= int(search.get('budget', -1)) <= BUDGET
                and 1 <= int(search.get('search_limit', -1)) <= BUDGET,
                f'search budget b>16 {where}')
        require(row.get('online_adaptation_enabled') is adaptive,
                f'adaptation flag differs {where}')
        updates = int(row.get('online_updates', -1))
        require(updates == int(row.get('online_updates_shared', -1))
                + sum(int(value) for value in row.get('online_updates_by_bs', [])),
                f'update accounting differs {where}')
        before = row.get('parameter_sha256_before')
        after = row.get('parameter_sha256_after')
        if adaptive:
            require(isinstance(before, str) and isinstance(after, str),
                    f'missing parameter hash {where}')
            require((row.get('online_update') is not None)
                    == bool(row.get('online_update_frame')),
                    f'update record differs {where}')
            if row.get('online_update_frame'):
                require(updates > 0 and after != before, f'update did not change weights {where}')
            else:
                require(updates == 0 and after == before,
                        f'weight changed outside an update {where}')
        else:
            require(updates == 0 and not row.get('online_update_frame')
                    and before is None and after is None
                    and row.get('online_update') is None,
                    f'pressure rule updated parameters {where}')
        require(not index or rows[index - 1]['after_state_hash'] == row['state_hash'],
                f'state chain differs {where}')
        require(not index or rows[index - 1]['parameter_sha256_after'] == before,
                f'weight chain differs {where}')
        action = row['action']
        shape = np.asarray(case.workloads).shape[1:]
        for key in ('b', 'l', 'f_bs', 'f_sat'):
            require(np.asarray(action[key]).shape == shape,
                    f'invalid action shape {where}')
    initial = rows[0].get('initial_parameter_sha256')
    if adaptive:
        require(isinstance(initial, str) and rows[0]['parameter_sha256_before'] == initial,
                f'initial checkpoint hash differs {(case.scenario, case.seed, name)}')
        require(rows[-1].get('final_parameter_sha256') == rows[-1]['parameter_sha256_after'],
                f'final checkpoint hash differs {(case.scenario, case.seed, name)}')
    else:
        require(initial is None and rows[-1].get('final_parameter_sha256') is None,
                f'pressure rule has a checkpoint {(case.scenario, case.seed, name)}')


def _verify_cf_record(record, rows, mother):
    require(isinstance(record, dict) and set(record) == RAW_KEYS,
            f'counterfactual keys differ: {record!r}')
    frame = record['frame']
    require(type(frame) is int and frame in CF_FRAME_SET, f'invalid counterfactual frame {frame!r}')
    require(record['snapshot'] in CF_SNAPSHOTS, f'invalid snapshot {record["snapshot"]!r}')
    require(record['ranker'] in CF_RANKERS, f'invalid ranker {record["ranker"]!r}')
    row = rows[frame]
    search = row['search_record']
    require(type(record['anchor']) is int and record['anchor'] == search.get('forecast_optional_k'),
            f'counterfactual anchor differs at frame {frame}')
    phase_a, final = float(record['phase_a']), float(record['final'])
    require(math.isfinite(phase_a) and math.isfinite(final),
            f'nonfinite counterfactual score at frame {frame}')
    require(final <= phase_a + 1e-9,
            f'counterfactual final score exceeds initial at frame {frame}')
    if record['snapshot'] == 'online' and record['ranker'] == mother:
        require(math.isclose(phase_a, float(search['initial_G1']), rel_tol=0., abs_tol=1e-9),
                f'mother online Phase A score differs at frame {frame}')
        # The committed row stores the true-DPP objective in active_score.
        require(math.isclose(final, float(row['active_score']), rel_tol=0., abs_tol=1e-9),
                f'mother online final score differs at frame {frame}')


def verify_cf(cf, rows, scenario, name):
    """Check the exact Phase B product for a mother or a non-mother arm."""
    require(isinstance(cf, list), f'counterfactual is not a list: {name}')
    expected = expected_cf(scenario)
    if scenario == 'legacy' or name not in CF_MOTHERS:
        require(cf == [], f'unexpected counterfactual records: {(scenario, name)}')
        return
    require(len(rows) == FRAMES, f'counterfactual rows do not cover the horizon: {(scenario, name)}')
    require(len(cf) == expected, f'counterfactual count differs: {(scenario, name, len(cf))}')
    seen = set()
    for record in cf:
        _verify_cf_record(record, rows, name)
        key = (record['frame'], record['snapshot'], record['ranker'])
        require(key not in seen, f'duplicate counterfactual record: {key}')
        seen.add(key)
    require(seen == {(frame, snapshot, ranker) for frame in CF_FRAMES
                     for snapshot in CF_SNAPSHOTS for ranker in CF_RANKERS},
            f'counterfactual product differs: {(scenario, name)}')


def compare_replay(replayed, stored, case, name):
    """Verify a mother replay against the sealed closed-loop trajectory."""
    require(len(replayed) == len(stored) == case_horizon(case),
            f'mother replay length differs {(case.scenario, case.seed, name)}')
    for frame, (actual, expected) in enumerate(zip(replayed, stored)):
        where = (case.scenario, case.seed, name, frame)
        require((actual.get('scenario'), actual.get('seed'), actual.get('method'),
                 actual.get('frame')) == (case.scenario, case.seed, name, frame),
                f'mother replay identity differs {where}')
        for key in ('state_hash', 'after_state_hash', 'exogenous_hash'):
            require(actual.get(key) == expected.get(key), f'mother replay {key} differs {where}')
        for key in ('b', 'l', 'f_bs', 'f_sat'):
            require(np.array_equal(np.asarray(actual['action'][key]),
                                   np.asarray(expected['action'][key])),
                    f'mother replay action {key} differs {where}')
        for key in ('parameter_sha256_before', 'parameter_sha256_after',
                    'initial_parameter_sha256', 'final_parameter_sha256'):
            require(actual.get(key) == expected.get(key), f'mother replay {key} differs {where}')
        require(actual.get('online_updates') == expected.get('online_updates'),
                f'mother replay update count differs {where}')
        for key in ('G1', 'active_score'):
            require(math.isclose(float(actual[key]), float(expected[key]),
                                 rel_tol=0., abs_tol=1e-9),
                    f'mother replay {key} differs {where}')
        require(math.isclose(float(actual['search_record']['initial_G1']),
                             float(expected['search_record']['initial_G1']),
                             rel_tol=0., abs_tol=1e-9),
                f'mother replay initial_G1 differs {where}')
        require(actual['search_record'].get('forecast_optional_k')
                == expected['search_record'].get('forecast_optional_k'),
                f'mother replay anchor differs {where}')


def _cf_record(frame, anchor, snapshot, ranker, action):
    search = action['search_record']
    require('initial_G1' in search, f'missing initial_G1 for ranker {ranker}')
    require(math.isfinite(float(search['initial_G1']))
            and math.isfinite(float(action['G1'])), f'nonfinite ranker score: {ranker}')
    return {'frame': int(frame), 'anchor': int(anchor), 'snapshot': snapshot,
            'ranker': ranker, 'phase_a': float(search['initial_G1']),
            'final': float(action['G1'])}


def _check_cf_selection(agent, action, workload, anchor, where):
    policy._check_search(agent, action, workload, where)
    locked_k = action['search_record'].get('forecast_optional_k')
    require(isinstance(locked_k, (int, np.integer)) and not isinstance(locked_k, bool)
            and locked_k == anchor, f'counterfactual search anchor differs {where}')


def counterfactual(out, case, cfg, mother, rows_by_arm, snapshots):
    """Run the matched-state online/frozen search for one mother trajectory."""
    from analysis.run_search_ablation import make_env, state_summary
    from analysis.v2_hybrid_search import OnlineSelfDistiller
    from core.models.v2_actors import actor_outputs

    require(case.scenario in ('S1', 'S2') and mother in CF_MOTHERS,
            f'invalid counterfactual request {(case.scenario, mother)}')
    rows = rows_by_arm[mother]
    frozen = {name: load_model(out, name, case.seed) for name in HEADED}
    require(_model_hash(frozen[mother]) == rows[0]['initial_parameter_sha256'],
            f'mother checkpoint differs {(case.scenario, case.seed, mother)}')

    policy.set_seed(case.seed, use_cuda=_device_for(frozen[mother], cfg).type == 'cuda')
    agent = make_agent(cfg, mother, model=deepcopy(frozen[mother]), anchor=None)
    require(_model_hash(agent.actors) == rows[0]['initial_parameter_sha256'],
            f'mother working checkpoint differs {(case.scenario, case.seed, mother)}')
    agent.actors.eval().requires_grad_(True)
    device = _device_for(agent.actors, cfg)
    learner = OnlineSelfDistiller(agent.actors,
                                  getattr(agent, 'outputs', None) or actor_outputs,
                                  device, case.seed)
    initial = _model_hash(agent.actors)
    env = make_env(cfg, case.seed)
    records = []
    original = agent.select_action

    def select_action(env, workload, *rates, t=0):
        before_state = state_summary(env)['hash']
        before_weight = _model_hash(agent.actors)
        before_committed = agent.committed_leo_by_bs.copy()
        cf_state = deepcopy(env) if t in CF_FRAME_SET else None
        action = original(env, workload, *rates, t=t)
        require(state_summary(env)['hash'] == before_state,
                f'mother changed state during decision {t}')
        require(_model_hash(agent.actors) == before_weight,
                f'mother changed weights during decision {t}')
        require(np.array_equal(agent.committed_leo_by_bs, before_committed),
                f'mother changed committed links during decision {t}')
        if cf_state is not None:
            anchor = action['search_record'].get('forecast_optional_k')
            require(isinstance(anchor, (int, np.integer)) and not isinstance(anchor, bool),
                    f'mother anchor is not an integer at frame {t}')
            anchor = int(anchor)
            for snapshot in CF_SNAPSHOTS:
                for ranker in CF_RANKERS:
                    if ranker in HEADED:
                        source = snapshots[ranker][t] if snapshot == 'online' else frozen[ranker]
                        model = deepcopy(source).eval().requires_grad_(False)
                        if ranker == mother and snapshot == 'online':
                            require(_model_hash(model) == before_weight,
                                    f'mother online snapshot differs at frame {t}')
                    else:
                        model = None
                    cf_env = deepcopy(cf_state)
                    cf_agent = make_agent(cf_env.cfg, ranker, model=model, anchor=anchor)
                    cf_agent.committed_leo_by_bs = before_committed.copy()
                    cf_action = cf_agent.select_action(
                        cf_env, workload.copy(), *(rate.copy() for rate in rates), t=t)
                    where = (case.scenario, case.seed, mother, t, snapshot, ranker)
                    _check_cf_selection(cf_agent, cf_action, workload, anchor, where)
                    records.append(_cf_record(t, anchor, snapshot, ranker, cf_action))
                    require(state_summary(env)['hash'] == before_state,
                            f'counterfactual changed mother state {t}')
                    require(_model_hash(agent.actors) == before_weight,
                            f'counterfactual changed mother weights {t}')
                    require(np.array_equal(agent.committed_leo_by_bs, before_committed),
                            f'counterfactual changed mother committed links {t}')
        return action

    agent.select_action = select_action
    replay_rows = policy._play(case, mother, cfg, env, agent, device, initial, learner,
                               False, None)
    compare_replay(replay_rows, rows, case, mother)
    verify_cf(records, rows, case.scenario, mother)
    return records


def _write_sealed_replace(root, path, value):
    """Atomically publish (or replace) a sealed JSON document."""
    value = m3.canonical(policy._archive_comparison_value(value))
    payload = dict(value, checksum=m3.checksum(value))
    m3.write_atomic(root, path, json.dumps(payload, sort_keys=True, allow_nan=False).encode() + b'\n')


def write_raw(out, case, identity, name, rows, cf):
    document = {
        'schema': SCHEMA, 'identity': identity, 'scenario': case.scenario,
        'seed': case.seed, 'name': name, 'horizon': len(rows),
        'reference_sha256': m3.checksum(list(case.hashes)), 'rows': rows, 'cf': cf,
    }
    _write_sealed_replace(out, raw_path(out, case.scenario, case.seed, name), document)


def read_raw(out, case, identity, name):
    """Return validated rows/cf, or (None, []) for an incomplete partial file."""
    path = raw_path(out, case.scenario, case.seed, name)
    if not path.is_file():
        return None, []
    try:
        document = m3.read_sealed(path)
    except (OSError, ValueError, TypeError, AttributeError, KeyError, json.JSONDecodeError):
        return None, []
    require(document.get('schema') == SCHEMA
            and document.get('identity') == identity
            and document.get('scenario') == case.scenario
            and document.get('seed') == case.seed
            and document.get('name') == name
            and document.get('horizon') == len(case.workloads)
            and document.get('reference_sha256') == m3.checksum(list(case.hashes)),
            f'stale or mismatched raw run: {path}')
    rows, cf = document.get('rows'), document.get('cf', [])
    require(isinstance(rows, list) and len(rows) == len(case.workloads),
            f'invalid raw rows: {path}')
    require(isinstance(cf, list), f'invalid raw counterfactuals: {path}')
    verify_rows(rows, case, name)
    return rows, cf


def run_arm(out, case, cfg, name, snapshots=None):
    """Run one closed-loop arm and optionally capture its pre-decision actors."""
    import torch

    from analysis.v2_hybrid_search import OnlineSelfDistiller
    from core.models.v2_actors import actor_outputs

    model = None if name == PRESSURE else deepcopy(load_model(out, name, case.seed))
    hint = _device_for(model, cfg) if model is not None else torch.device('cpu')
    policy.set_seed(case.seed, use_cuda=hint.type == 'cuda')
    agent = make_agent(cfg, name, model=model, anchor=None)
    if model is None:
        require(name == PRESSURE, f'pressure-only arm expected: {name}')
        learner, device, initial = None, torch.device('cpu'), None
    else:
        require(getattr(agent, 'actors', None) is not None, f'arm has no actor: {name}')
        agent.actors.eval().requires_grad_(True)
        device = _device_for(agent.actors, cfg)
        learner = OnlineSelfDistiller(agent.actors,
                                      getattr(agent, 'outputs', None) or actor_outputs,
                                      device, case.seed)
        initial = _model_hash(agent.actors)
    if snapshots is not None:
        require(case.scenario in ('S1', 'S2') and name in HEADED,
                f'invalid online snapshot request {(case.scenario, case.seed, name)}')
        original = agent.select_action

        def select_action(env, workload, *rates, t=0):
            if t in CF_FRAME_SET:
                snapshots[t] = deepcopy(agent.actors).eval().requires_grad_(False)
            return original(env, workload, *rates, t=t)

        agent.select_action = select_action
    env = policy.make_env(cfg, case.seed)
    rows = policy._play(case, name, cfg, env, agent, device, initial, learner, False, None)
    if snapshots is not None:
        agent.select_action = original
    verify_rows(rows, case, name)
    if snapshots is not None:
        require(set(snapshots) == CF_FRAME_SET,
                f'incomplete online snapshots {(case.scenario, case.seed, name)}')
        for frame, snapshot in snapshots.items():
            require(_model_hash(snapshot) == rows[frame]['parameter_sha256_before'],
                    f'online snapshot before hash differs {(case.scenario, case.seed, name, frame)}')
    return rows


def execute_group(case, out, identity, gate=None):
    """Execute the five arms and Phase B for one scenario/seed group."""
    import torch

    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        cfg = configure(case)
        rows_by_arm, cf_by_arm = {}, {}
        snapshots = {}
        for name in ARMS:
            rows, cf = read_raw(out, case, identity, name)
            if rows is None:
                if case.scenario in ('S1', 'S2') and name in HEADED:
                    snapshots[name] = {}
                rows = run_arm(out, case, cfg, name, snapshots.get(name))
                cf = []
                write_raw(out, case, identity, name, rows, cf)
            if name not in CF_MOTHERS and cf:
                cf = []
                write_raw(out, case, identity, name, rows, cf)
            rows_by_arm[name], cf_by_arm[name] = rows, cf
        for mother in CF_MOTHERS:
            expected = expected_cf(case.scenario)
            if expected == 0:
                if cf_by_arm[mother]:
                    cf_by_arm[mother] = []
                    write_raw(out, case, identity, mother, rows_by_arm[mother], [])
                continue
            if len(cf_by_arm[mother]) == expected:
                verify_cf(cf_by_arm[mother], rows_by_arm[mother], case.scenario, mother)
            else:
                for name in HEADED:
                    if name not in snapshots:
                        snapshots[name] = {}
                        replayed = run_arm(out, case, cfg, name, snapshots[name])
                        compare_replay(replayed, rows_by_arm[name], case, name)
                cf = counterfactual(out, case, cfg, mother, rows_by_arm, snapshots)
                cf_by_arm[mother] = cf
                write_raw(out, case, identity, mother, rows_by_arm[mother], cf)
        receipts = {}
        for name in ARMS:
            cf = cf_by_arm[name] if name in CF_MOTHERS else []
            verify_cf(cf, rows_by_arm[name], case.scenario, name)
            receipts[name] = m3.receipt(out, raw_path(out, case.scenario, case.seed, name))
        return receipts
    finally:
        torch.use_deterministic_algorithms(previous)


def init_worker(log):
    """Mirror the P0 worker process: one CUDA context per group."""
    os.environ['LDA_GPU_GATE_LOG'] = str(log)
    sc.step2.configure_threads()
    policy.base.assert_pinned_cuda(SimpleNamespace(dnn_device='cuda:0'))


def _summarize(out, cases, identity=None):
    receipts = {}
    checks = {'groups': 0, 'arms': 0, 'rows': 0, 'cf': 0, 'online_updates': 0,
              'max_candidate_count': 0, 'physical_violations': 0,
              'fallback_selected': 0, 'exogenous_mismatches': 0}
    for scenario, seed in jobs():
        case = cases[scenario, seed]
        checks['groups'] += 1
        for name in ARMS:
            if identity is None:
                document = m3.read_sealed(raw_path(out, scenario, seed, name))
                rows, cf = document['rows'], document['cf']
                verify_rows(rows, case, name)
            else:
                rows, cf = read_raw(out, case, identity, name)
                require(rows is not None, f'raw rows are incomplete: {(scenario, seed, name)}')
            verify_cf(cf, rows, scenario, name)
            receipts[f'{scenario}/seed{seed}/{name}'] = m3.receipt(
                out, raw_path(out, scenario, seed, name))
            checks['arms'] += 1
            checks['rows'] += len(rows)
            checks['cf'] += len(cf)
            checks['online_updates'] += sum(int(row['online_updates']) for row in rows)
            checks['max_candidate_count'] = max(checks['max_candidate_count'],
                                                *(int(row['candidate_count']) for row in rows))
    require(checks['groups'] == len(SCENARIOS) * len(SEEDS), 'scenario/seed product differs')
    require(checks['arms'] == checks['groups'] * len(ARMS), 'arm product differs')
    return checks, receipts


def run(out=OUT, workers=15, offline=False):
    """Run the experiment, or delegate the offline phase to its work order.

    ``out`` is supplied by the caller.  The formal command uses ``OUT``.  The
    ``offline`` switch delegates to ``cross_site_offline.run(out)`` after the gate.
    """
    if isinstance(out, int) and not isinstance(out, bool):
        workers, out = out, OUT
    out = Path(out)
    m3.gpu_environment()
    require(Path.cwd() == ROOT and out.is_absolute() and out.resolve() == out
            and (offline or 1 <= workers <= 20), 'invalid root, output path or worker count')
    out.mkdir(parents=True, exist_ok=True)
    invocation = out / 'invocations' / uuid4().hex
    gate = m3.run_gate(ROOT, out, invocation)
    log = m3.verify_gate(out, out, gate)
    print(log.read_text(), flush=True)
    if offline:
        os.environ['LDA_GPU_GATE_LOG'] = str(log)
        from analysis import cross_site_offline

        return cross_site_offline.run(out)

    cases = {(scenario, seed): build_case(scenario, seed)
             for scenario, seed in jobs()}
    sources = m3.source_snapshot()
    try:
        out_name = str(out.relative_to(ROOT))
    except ValueError:
        out_name = str(out)
    identity = {
        'schema': SCHEMA,
        'sources': sources,
        'jobs': [list(job) for job in jobs()],
        'references': {f'{scenario}/{seed}': list(case.hashes)
                       for (scenario, seed), case in cases.items()},
        'out': out_name,
    }
    signature = m3.checksum(identity)
    m3.seal(out, invocation / 'inputs.json', identity)

    failures = []
    receipts = {}
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('spawn'),
                             initializer=init_worker, initargs=(str(log),)) as pool:
        futures = {pool.submit(execute_group, case, out, signature, gate): job
                   for job, case in cases.items()}
        for future in as_completed(futures):
            scenario, seed = futures[future]
            key = f'{scenario}/seed{seed}'
            try:
                receipts[key] = future.result()
                print('DONE', key, flush=True)
            except Exception as exc:
                import traceback

                traceback.print_exc()
                failures.append((key, str(exc)))
                print('FAILED', key, exc, flush=True)
    require(not failures and len(receipts) == len(SCENARIOS) * len(SEEDS),
            f'incomplete experiment: {failures}')
    checks, raw_receipts = _summarize(out, cases, signature)
    require(len(raw_receipts) == len(ARMS) * len(SCENARIOS) * len(SEEDS),
            'raw receipt product differs')
    verification = {'schema': SCHEMA, 'identity': signature, 'gate': gate,
                    'inputs': m3.receipt(out, invocation / 'inputs.json'),
                    'raw': raw_receipts, 'chunks': raw_receipts, 'checks': checks}
    _write_sealed_replace(out, out / 'verification.json', verification)
    return verification


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=15)
    parser.add_argument('--offline', action='store_true')
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args(argv)
    out = args.out
    if args.offline:
        return run(out, workers=args.workers, offline=True)
    out.mkdir(parents=True, exist_ok=True)
    with (out / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run(out, workers=args.workers, offline=False)


if __name__ == '__main__':
    main()
