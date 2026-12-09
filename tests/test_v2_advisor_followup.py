"""Small CPU fixtures for the bounded advisor follow-up."""
from dataclasses import replace

import numpy as np
import pytest

from analysis import run_v2_advisor_followup as run
from analysis import scale_3x10_trajectory as base
from analysis import v2_advisor_replay as replay
from analysis.run_search_ablation import build_exogenous_tape, make_env, state_summary
from analysis.run_v2_physical_v_sweep import case_config
from analysis.scale_3x10_topk_decoder import TopKDecoder
from analysis.v2_milestone3_scenarios import ScenarioCase
from core.agents.lda_agent import LDAAgent


def test_systematic_frames_and_neighbor_support():
    assert replay.sampled_frames(512) == tuple(range(0, 512, 8))
    with pytest.raises(ValueError):
        replay.sampled_frames(2, 3)
    workload = np.full((3, 10), 12e6)
    decoder = TopKDecoder(np.zeros_like(workload), np.zeros_like(workload), workload)
    orders = [list(range(slot, slot + 10)) for slot in range(0, 30, 10)]
    priority = [0, 1, 2], orders, orders
    assert replay._batch(decoder, decoder.prefix(0), priority, {}, 11, 'swap_only', False) == []
    start = decoder.prefix(1)
    flips = replay._batch(decoder, start, priority, {}, 11, 'flip_only', False)
    swaps = replay._batch(decoder, start, priority, {}, 11, 'swap_only', False)
    for batch, expected_bits, kind in ((flips, 1, 'flip'), (swaps, 2, 'swap')):
        assert len(batch) == 10
        assert len({replay._mask_key(b) for b, _ in batch}) == 10
        for mask, actual_kind in batch:
            changed = np.flatnonzero(mask.ravel() != start.ravel())
            assert decoder.is_legal(mask) and len(changed) == expected_bits and actual_kind == kind
            if kind == 'swap':
                assert len(set(changed // 10)) == 2 and mask.sum() == start.sum()
    seen = {replay._mask_key(flips[0][0])}
    assert replay._mask_key(replay._batch(decoder, start, priority, seen, 1, 'flip_only', False)[0][0]) not in seen


def test_attainment_charges_entire_batch_and_keeps_unattained_null():
    scores, ends = [4., 3., 4.1, 2., 1.], [2, 5]
    assert replay._time_to_score(scores, ends, 4.) == 2
    assert replay._time_to_score(scores, ends, 2. - .5e-12) == 5
    assert replay._time_to_score(scores, ends, .9) is None


def test_fixed_k_ranking_same_scores_give_same_sealed_budget():
    cfg = case_config(.3, 1)
    cfg.upper_objective_mode = 'true_dpp'
    env = make_env(cfg, 42)
    work = np.full((3, 10), 12e6)
    rates, _ = base.prepare_inputs(env, work, build_exogenous_tape(cfg, 1, 42)[0])
    before_hash = state_summary(env)['hash']
    logits = -(work / rates[1] + rates[2])
    result = replay.ranking_attribution(
        env, work, rates, frame=0, logits=logits, forecast=5.1, committed_by_bs=[0, 0, 0])
    assert result['anchor_k'] == 5
    assert result['prefix_cardinalities'] == [0, 4, 5, 6, 7]
    assert result['neural_used'] == result['sat_delay_used'] == 16
    assert result['neural_scores'] == result['sat_delay_scores']
    assert state_summary(env)['hash'] == before_hash


def test_replay_validates_full_before_after_state_and_exogenous_references():
    cfg = case_config(.3, 2)
    cfg.upper_objective_mode = 'true_dpp'
    work = np.full((2, 3, 10), 12e6)
    tape = build_exogenous_tape(cfg, len(work), 42)
    env = make_env(cfg, 42)
    scorer = object.__new__(LDAAgent)
    scorer.cfg = cfg
    scorer._configure_paoi_ablation()
    allocation = dict(b=np.ones((3, 10), dtype=np.int8), l=np.zeros((3, 10), dtype=np.int8),
                      f_bs=np.full((3, 10), 3e8), f_sat=np.zeros((3, 10)))
    rows = []
    for frame, (load, input_frame) in enumerate(zip(work, tape, strict=True)):
        rates, inputs = base.prepare_inputs(env, load, input_frame)
        before = state_summary(env)['hash']
        action = replay.fixed_action(scorer, env, load, rates, allocation)
        env.step(action, load)
        rows.append(dict(frame=frame, seed=42, action=allocation, upper_objective_mode='true_dpp',
                         state_hash=before, after_state_hash=state_summary(env)['hash'],
                         active_score=action['G1'], exogenous_hash=inputs['exogenous_hash']))
    hashes = tuple(r['exogenous_hash'] for r in rows)
    case = ScenarioCase('legacy', 42, cfg, work, hashes, tape)
    assert len(list(replay.replay_states(case, rows))) == 2
    with pytest.raises(ValueError, match='exogenous hash'):
        list(replay.replay_states(replace(case, hashes=(hashes[0], 'wrong')), rows))
    with pytest.raises(RuntimeError, match='post-decision state'):
        list(replay.replay_states(case, [rows[0], rows[1] | {'after_state_hash': 'wrong'}]))


def test_paired_intervals_and_score_tie_band():
    assert run.mean_ci([2.] * 5) == {'mean': 2., 'ci_low': 2., 'ci_high': 2.}
    summary = run.summarize_paired([-2., -1e-13, 0., 1e-13, 2.])
    assert [summary[k] for k in ('wins', 'ties', 'losses')] == [1, 3, 1]
    assert summary['ci_low'] < summary['mean'] == 0. < summary['ci_high']
    with pytest.raises(RuntimeError, match='five finite'):
        run.mean_ci([0.] * 4)


def test_lower_selection_uses_five_disjoint_frames_per_seed_and_stratum():
    rows = [
        dict(frame=frame, bs_node_energy_j=[179. + .05 * frame] * 3,
             sat_node_energy_j=[80. if frame >= 8 else 8.],
             sat_node_frequency_hz=[2e9],
             after={'Q_bs_bits': [[0. if frame < 6 else 10. + frame] * 10] * 3,
                    'E_BS_j': [0.] * 3})
        for frame in range(20)
    ]
    selected = run.lower_selection({'legacy': rows, 'S1': rows})
    primary = [item for selection in selected.values() for item in selection.values()]
    assert len(primary) == 15
    for stratum in ('empty_Q_BS', 'near_energy_clip', 'hotspot_or_binding'):
        assert sum(item['stratum'] == stratum for item in primary) == 5
    assert all(item['q_bs_bits'] <= 1. for item in primary if item['stratum'] == 'empty_Q_BS')
    assert all(item['archived_new_sat_energy_j'] == 80.
               for item in primary if item['stratum'] == 'hotspot_or_binding')


def test_exact_lower_keeps_feasible_fixed_routes_and_safe_bounds():
    cfg = case_config(.3, 1)
    cfg.upper_objective_mode = 'true_dpp'
    env = make_env(cfg, 42)
    work = np.full((3, 10), 1e6)
    work[0, :2] = 12e6
    rates, _ = base.prepare_inputs(env, work, build_exogenous_tape(cfg, 1, 42)[0])
    local = (work == 1e6).astype(np.int8)
    route = np.zeros_like(local)
    route[0, 0] = 1
    bs, sat = np.zeros_like(work), np.zeros_like(work)
    bs[0, 0] = sat[0, 1] = 2e8
    fixed = dict(b=route, l=local, f_bs=bs, f_sat=sat)
    result = replay.solve_lower(env, work, rates, fixed)
    assert len(result['starts']) == 3 and result['feasible_starts'] >= 1
    assert 0 < result['absolute_improvement'] <= result['kkt_gap_upper_bound']
    assert np.count_nonzero(result['exact_bs_frequency_hz']) == 1
    assert np.count_nonzero(result['exact_sat_frequency_hz']) == 1
