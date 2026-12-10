"""Parity checks for the explicitly built Path B C++ backend."""
import os
import sysconfig

import numpy as np
import pytest

from analysis.run_search_ablation import make_env
from analysis.run_v2_physical_v_sweep import case_config
from cpp_ext.backend import OUT, engine_for, select_frame
from cpp_ext.parity import SCENARIOS, archive_parity, check_parity


LIBRARY = OUT / 'build' / ('_lda_fast_cpp' + sysconfig.get_config_var('EXT_SUFFIX'))
pytestmark = pytest.mark.skipif(
    os.environ.get('LDA_CPP_PARITY') == '0' or not LIBRARY.is_file(),
    reason='C++ parity is disabled or the optional extension has not been built',
)


def test_archived_solver_and_frame_parity():
    rows = archive_parity(128)
    for scenario in SCENARIOS:
        sample = [row for row in rows if row['scenario'] == scenario]
        assert len(sample) == 128
        assert len({row['frame'] for row in sample}) == 128
        assert all(row['state_hash'] and row['exogenous_hash'] for row in sample)
    check_parity(rows)


@pytest.fixture
def fixed_frame():
    cfg = case_config(.3, 1)
    cfg.upper_objective_mode = 'true_dpp'
    env = make_env(cfg, 42)
    shape = (cfg.I, cfg.J)
    workload = np.full(shape, 12e6)
    rates = (np.full(shape, 10e6), np.full(shape, 100e6), np.full(shape, .01))
    local = np.zeros(shape, dtype=np.uint8)
    logits = np.zeros(shape)
    commitments = np.zeros(cfg.I, dtype=np.int64)
    engine = engine_for(cfg)

    def run(**kwargs):
        return select_frame(engine, env, workload, rates, logits, 4.5, local, commitments, 0, **kwargs)

    return run, logits, local


def test_tied_ranking_and_cache_are_exact(fixed_frame):
    run, logits, _ = fixed_frame
    cached = run(trace_allocations=True)
    uncached = run(cache_enabled=False, trace_allocations=True)
    assert cached['prefixes'].tolist() == [0, 3, 4, 5, 6]
    np.testing.assert_array_equal(cached['rank'], np.arange(logits.size))
    assert cached['masks'].shape == (16, logits.size)
    assert len(np.unique(cached['masks'], axis=0)) == 16
    assert cached['winner'] == uncached['winner']
    for key in ('masks', 'trace', 'scores', 'trace_bs_frequency', 'trace_sat_frequency'):
        np.testing.assert_array_equal(cached[key], uncached[key])
    for result in (cached, uncached):
        assert result['cache_requested'] == (result['cache_hits'] + result['cache_misses']
                                              + result['cache_coalesced']) == 16 * logits.shape[0]
    assert uncached['cache_hits'] == 0 < cached['cache_hits']


def test_malformed_frame_fails_explicitly(fixed_frame):
    run, logits, local = fixed_frame
    impossible = np.zeros_like(local)
    with pytest.raises(ValueError, match='no available offload link'):
        run(bs_ok=impossible, sat_ok=impossible)
    logits[0, 0] = np.nan
    with pytest.raises(ValueError, match='finite workload/logits'):
        run()
