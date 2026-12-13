"""Phase 1.1 candidate-ablation metrics.

Read the sealed Phase 1.1 inventory (``OUT/science.json``), whose six method
groups are assembled from the historical Phase 1 chunks and the new Phase 1.1
chunks, verify every receipt in place, replay the physical ledgers with the P0
implementation, and publish only the CSV tables requested by the Phase 1.1
work order.

The historical chunks are never resealed or rewritten.  The two old
``LoadAware``/``MultiScale_LoadAware`` chunks are evaluated under their
original method names and are relabelled to ``*_DropDuplicate`` only in the
output rows.

Run from the project root with::

    python -B -m analysis.phase11_metrics
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import numbers
import statistics
import sys
from pathlib import Path

from analysis import phase1_candidate_report as v1


PROJECT = Path(__file__).resolve().parents[1]
BASE = PROJECT / 'results/v2_physical_scaling_20261205'
OLD = BASE / 'phase1_candidate_ablation_5seed'
OUT = BASE / 'phase1_candidate_ablation_v2_5seed'
P0 = BASE / 'p0_audit_fixes_5seed'
SCIENCE = OUT / 'science.json'
P0_SCIENCE = P0 / 'science.json'

OLD_SHA256 = 'cd9298372eda0303facb156679cfb37c31df80446993d1d9f151aecb8ba82477'
P0_SHA256 = 'a822bfa7faf872e37c2d7d679e413fe438849e8c009b28e7333208f1981681d6'

METHODS = (
    'Baseline',
    'MultiScale',
    'LoadAware',
    'MultiScale_LoadAware',
    'LoadAware_DropDuplicate',
    'MultiScale_LoadAware_DropDuplicate',
)
FACTORIAL = METHODS[:4]
DROP_PAIRS = (
    ('LoadAware', 'LoadAware_DropDuplicate'),
    ('MultiScale_LoadAware', 'MultiScale_LoadAware_DropDuplicate'),
)
SEEDS = (42, 123, 456, 789, 1000)
SCENARIOS = ('legacy', 'S1', 'S2', 'S3')
FRAMES = {'legacy': 512, 'S1': 512, 'S2': 512, 'S3': 128}
PASS_WINDOW = (34, 108)
TAU = 5.0
ENERGY_SOFT_LIMIT_J = 180.0
T4_975 = 2.7764451051977934

# The old chunks use the old decoder's four method names.  The two old
# LoadAware chunks are displayed as the DropDuplicate controls.
SOURCE_METHODS = {
    'Baseline': ('phase1', 'Baseline'),
    'MultiScale': ('phase1', 'MultiScale'),
    'LoadAware': ('phase11', 'LoadAware'),
    'MultiScale_LoadAware': ('phase11', 'MultiScale_LoadAware'),
    'LoadAware_DropDuplicate': ('phase1', 'LoadAware'),
    'MultiScale_LoadAware_DropDuplicate': ('phase1', 'MultiScale_LoadAware'),
}

WINDOWS = {
    'legacy': (
        ('full512', 0, 512),
        ('cold64', 0, 64),
        ('warm', 128, 512),
        ('second_half', 256, 512),
        ('transition64', 64, 128),
    ),
    'S1': (
        ('full512', 0, 512),
        ('cold64', 0, 64),
        ('warm', 128, 512),
        ('second_half', 256, 512),
        ('transition64', 64, 128),
    ),
    'S2': (
        ('full512', 0, 512),
        ('cold64', 0, 64),
        ('warm', 128, 512),
        ('second_half', 256, 512),
        ('phase_0_BS0', 0, 128),
        ('phase_1_BS1', 128, 256),
        ('phase_2_BS2', 256, 384),
        ('phase_3_BS0_BS1', 384, 512),
        ('phase_1_BS1_first16', 128, 144),
        ('phase_1_BS1_first32', 128, 160),
        ('phase_2_BS2_first16', 256, 272),
        ('phase_2_BS2_first32', 256, 288),
        ('phase_3_BS0_BS1_first16', 384, 400),
        ('phase_3_BS0_BS1_first32', 384, 416),
        ('transition64', 64, 128),
    ),
    'S3': (
        ('pass_window', 34, 108),
        ('continuous_all', 0, 128),
        ('pass_early', 34, 50),
        ('pass_late', 50, 108),
    ),
}

P0_METHODS = ('C_trueDPP_b16', 'LDA_trueDPP', 'HierAttn_hybrid_b16')
P0_JOBS = tuple(
    (scenario, seed, method)
    for scenario in ('S1', 'S2', 'S3')
    for seed in SEEDS
    for method in (('C_trueDPP_b16', 'LDA_trueDPP', 'HierAttn_hybrid_b16')
                   if scenario == 'S3' else ('C_trueDPP_b16', 'LDA_trueDPP'))
)
# The candidate matrix is a budget-16 true-DPP candidate ablation.  S3 is the
# single-satellite arm, where the external architecture control is HierAttn.
# Every formal scenario arm is matched against every P0 reference available
# for that scenario; the old one-method-per-scenario aliasing is wrong.
P0_MATCH = {
    'S1': ('C_trueDPP_b16', 'LDA_trueDPP'),
    'S2': ('C_trueDPP_b16', 'LDA_trueDPP'),
    'S3': ('C_trueDPP_b16', 'LDA_trueDPP', 'HierAttn_hybrid_b16'),
}

P0_METRIC_KEYS = (
    'delay_s', 'backlog_mbit', 'bs_energy_j',
    'same_frame_completion_rate', 'overall_completion_rate',
    'delay_completed_p95_s', 'delay_censored_p95_s',
    'delay_completed_mean_s', 'delay_censored_mean_s',
    'delay_completed_max_s', 'delay_censored_max_s',
    'total_tasks', 'completed_tasks', 'censored_tasks',
    'same_frame_completed_tasks', 'raw_strict_same_rate',
    'timeout_rate_1frame', 'timeout_rate_2frame', 'timeout_rate_3frame',
    'timeout_eligible_rate_1frame', 'timeout_eligible_rate_2frame',
    'timeout_eligible_rate_3frame',
    'zeroed_new_task_count', 'zeroed_old_bs_count', 'zeroed_old_sat_count',
    'zeroed_max_raw_residual_bits', 'ledger_same_rate',
)

SEARCH_METRICS = (
    'predicted_optional_k',
    'actual_optional_users',
    'submitted_optional_k',
    'predicted_submitted_deviation',
    'predicted_submitted_abs_deviation',
    'multiscale_trigger_rate',
    'overlap_rate',
    'overlap_given_multiscale',
    'overlap_given_load',
    'first_round_has_3to5_rate',
    'all_candidates_have_3to5_rate',
    'unique_actions_mean',
    'first_batch_unique_mean',
    'neighborhood_evaluations_mean',
    'neighborhood_success_rate',
    'neighborhood_search_success_rate',
    'neighborhood_move_accept_rate',
    'first_to_final_score_improvement',
    'first_to_final_score_improvement_rate',
    'first_to_final_improvement',
    'first_to_final_improvement_rate',
    'budget_mean',
    'used_mean',
    'at_budget_rate',
)

LOAD_METRICS = (
    'load_frames',
    'load_proposed_count',
    'load_unique_count',
    'load_duplicate_count',
    'load_first_win_count',
    'load_selected_count',
    'load_first_win_defined_count',
    'load_selected_defined_count',
    'load_index_defined_count',
    'load_proposed_rate',
    'load_unique_rate',
    'load_unique_given_proposed',
    'load_duplicate_rate',
    'original_candidate_restored_count',
    'original_candidate_restored_rate',
    'restored_given_duplicate',
    'load_actual_selection_rate',
    'load_first_win_rate',
    'load_first_win_given_unique',
    'load_first_win_given_proposed',
    'load_selected_rate',
    'load_selected_given_unique',
    'load_selected_given_proposed',
    'load_actual_selected_rate',
    'load_priority_hotspot_share',
    'priority_hotspot_share',
    'priority_hotspot_share_given_load',
    'priority_station_share',
)

UPDATE_METRICS = (
    'online_total_updates',
    'online_updated_frames',
    'online_first_update_frame',
    'online_update_rate',
    'online_updates_mean',
    'online_update_count',
    'corrected_label_rate',
    'online_corrected_ratio',
    'online_corrected_frames_rate',
    'online_repeated_ratio',
)

PHYSICAL_METRICS = (
    'physical_hard_violation_frames',
    'physical_hard_violation_entries',
    'physical_hard_violation_rate',
)

STATION_METRICS = (
    'sat_users_mean', 'sat_users_total', 'share',
    'backlog_mbit', 'penalty_s', 'energy_j', 'energy_over_180_rate',
    'delay_mean_s', 'completed_tasks', 'total_tasks',
    'same_frame_completed_tasks', 'cross_frame_completed_tasks',
    'same_frame_completed_users', 'cross_frame_completed_users',
    'completed_users', 'frames',
    'local_positive_mean', 'bs_positive_mean', 'sat_positive_mean',
    'local_positive_total', 'bs_positive_total', 'sat_positive_total',
)

HIGHER_BETTER = {
    'same_frame_completion_rate',
    'overall_completion_rate',
    'raw_strict_same_rate',
    'ledger_same_rate',
    'jain_leo_count',
    'jain_delay',
    'sat_user_coverage',
    'hotspot_share',
    'first_round_has_3to5_rate',
    'all_candidates_have_3to5_rate',
    'neighborhood_success_rate',
    'neighborhood_search_success_rate',
    'neighborhood_move_accept_rate',
    'first_to_final_score_improvement',
    'first_to_final_score_improvement_rate',
    'first_to_final_improvement',
    'first_to_final_improvement_rate',
    'load_unique_rate',
    'load_unique_given_proposed',
    'load_actual_selection_rate',
    'load_actual_selected_rate',
    'load_first_win_rate',
    'load_first_win_given_unique',
    'load_first_win_given_proposed',
    'load_selected_rate',
    'load_selected_given_unique',
    'load_selected_given_proposed',
    'original_candidate_restored_count',
    'original_candidate_restored_rate',
    'restored_given_duplicate',
    'priority_hotspot_share',
    'priority_hotspot_share_given_load',
    'priority_station_share',
}

# Outcome metrics where a smaller value is desirable.  Counts, populations,
# budgets and other descriptive quantities deliberately do not appear here:
# they have no better/worse direction and are reported as descriptive.
LOWER_BETTER = {
    'delay_s', 'backlog_mbit', 'bs_energy_j',
    # Per-BS station outcomes: every one of these is lower-better.
    'BS0_backlog_mbit', 'BS1_backlog_mbit', 'BS2_backlog_mbit',
    'BS0_penalty_s', 'BS1_penalty_s', 'BS2_penalty_s',
    'BS0_energy_j', 'BS1_energy_j', 'BS2_energy_j',
    'BS0_delay_mean_s', 'BS1_delay_mean_s', 'BS2_delay_mean_s',
    'BS0_energy_over_180_rate', 'BS1_energy_over_180_rate',
    'BS2_energy_over_180_rate',
    # Unprefixed station-row spellings of the same outcome metrics.
    'penalty_s', 'energy_j', 'delay_mean_s',
    # Every completed/censored delay quantile is lower-better.
    'delay_completed_p50_s', 'delay_completed_p90_s',
    'delay_completed_p95_s', 'delay_completed_p99_s',
    'delay_censored_p50_s', 'delay_censored_p90_s',
    'delay_censored_p95_s', 'delay_censored_p99_s',
    'delay_completed_mean_s', 'delay_censored_mean_s',
    'delay_completed_max_s', 'delay_censored_max_s',
    'timeout_rate_1frame', 'timeout_rate_2frame', 'timeout_rate_3frame',
    'timeout_eligible_rate_1frame', 'timeout_eligible_rate_2frame',
    'timeout_eligible_rate_3frame',
    'predicted_submitted_abs_deviation',
    'load_duplicate_rate',
    'energy_over_180_rate', 'energy_over_180_any_frame_rate',
    'energy_max_station_j', 'worst_delay_s', 'worst_backlog_mbit',
    'worst_energy_j', 'queue_balance_max_mbit',
    'physical_hard_violation_frames', 'physical_hard_violation_entries',
    'physical_hard_violation_rate',
    'censored_tasks',
}

# Descriptive quantities (counts, populations such as the number of users,
# budgets, update counts, candidate cardinalities, signed deviations).  They
# are reported as direction=descriptive with a blank higher_better flag; their
# paired wins/ties/losses are raw positive/zero/negative counts, not merit.
DESCRIPTIVE_METRICS = {
    'total_tasks', 'completed_tasks', 'same_frame_completed_tasks',
    'cross_frame_completed_tasks', 'same_frame_completed_users',
    'cross_frame_completed_users', 'completed_users',
    'sat_users_mean', 'sat_users_total', 'local_users_mean',
    'local_users_total', 'bs_users_mean', 'bs_users_total',
    'hotspot_sat_users_mean', 'offhotspot_sat_users_mean',
    'positive_tasks_mean', 'positive_tasks_total',
    'local_positive_mean', 'local_positive_total',
    'bs_positive_mean', 'bs_positive_total',
    'sat_positive_mean', 'sat_positive_total',
    'load_frames', 'load_proposed_count', 'load_unique_count',
    'load_duplicate_count', 'load_first_win_count', 'load_selected_count',
    'load_first_win_defined_count', 'load_selected_defined_count',
    'load_index_defined_count',
    'predicted_optional_k', 'actual_optional_users', 'submitted_optional_k',
    # Signed (not absolute) deviation: no better/worse direction.
    'predicted_submitted_deviation',
    'unique_actions_mean', 'first_batch_unique_mean',
    'neighborhood_evaluations_mean', 'budget_mean', 'used_mean',
    'at_budget_rate', 'max_unique_actions',
    'online_total_updates', 'online_updated_frames',
    'online_first_update_frame', 'online_update_rate',
    'online_updates_mean', 'online_update_count',
    'online_corrected_frames_rate', 'online_repeated_ratio',
    'multiscale_trigger_rate', 'overlap_rate', 'overlap_given_multiscale',
    'overlap_given_load',
    'frames', 'share',
    'local_positive_users', 'bs_positive_users', 'sat_positive_users',
}

CATEGORICAL_METRICS = {
    'worst_delay_station', 'worst_backlog_station', 'worst_energy_station',
}

DIAGNOSTIC_METRICS = SEARCH_METRICS + LOAD_METRICS + UPDATE_METRICS + PHYSICAL_METRICS


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _sha(value):
    return isinstance(value, str) and len(value) == 64 and all(
        ch in '0123456789abcdef' for ch in value)


def _file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _m3():
    from analysis import run_v2_milestone3_realistic as module
    return module


def _p0():
    from analysis import p0_report as module
    return module


def _num(value):
    if value is None:
        return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        result = float(value)
    else:
        try:
            result = float(value)
        except (TypeError, ValueError):
            return None
    return result if math.isfinite(result) else None


def _finite(value):
    return _num(value) is not None


def _mean(values):
    values = [float(v) for v in values if _finite(v)]
    return statistics.fmean(values) if values else None


def _stdev(values):
    values = [float(v) for v in values if _finite(v)]
    return statistics.stdev(values) if len(values) >= 2 else None


def _rate(numerator, denominator):
    return float(numerator) / float(denominator) if denominator else None


def _stats(values):
    ordered = [float(v) if _finite(v) else None for v in values]
    finite = [v for v in ordered if v is not None]
    n = len(finite)
    scope = ('undefined' if n == 0 else
             'five_seed' if n == 5 else 'partial_%d_seed' % n)
    if n == 0:
        return {'n': 0, 'n_seeds': 0, 'five_seed': False,
                'mean_scope': scope, 'mean': None, 'std': None,
                'ci95_low': None, 'ci95_high': None}
    mean = statistics.fmean(finite)
    std = statistics.stdev(finite) if n >= 2 else None
    low = high = None
    if n == 5 and std is not None:
        width = T4_975 * std / math.sqrt(5.0)
        low, high = mean - width, mean + width
    return {'n': n, 'n_seeds': n, 'five_seed': n == 5,
            'mean_scope': scope, 'mean': mean, 'std': std,
            'ci95_low': low, 'ci95_high': high}


def _seed_columns(values):
    return {'seed_%d' % seed: (float(values[i]) if i < len(values)
                               and _finite(values[i]) else None)
            for i, seed in enumerate(SEEDS)}


def _direction(metric):
    """Return +1 higher-better, -1 lower-better, 0 descriptive/undefined."""
    if metric in HIGHER_BETTER:
        return 1.0
    if metric in LOWER_BETTER:
        return -1.0
    return 0.0


def _direction_label(metric):
    if metric in CATEGORICAL_METRICS:
        return 'categorical'
    if metric in HIGHER_BETTER:
        return 'higher_better'
    if metric in LOWER_BETTER:
        return 'lower_better'
    return 'descriptive'


def _higher_better(metric):
    """Return 1/0 for directional metrics; blank for descriptive metrics."""
    if metric in HIGHER_BETTER:
        return 1
    if metric in LOWER_BETTER or metric in CATEGORICAL_METRICS:
        return 0
    return None


def _win_tie_loss(differences, metric):
    wins = ties = losses = 0
    direction = _direction(metric)
    for value in differences:
        if not _finite(value):
            continue
        value = float(value)
        if abs(value) <= 1e-12:
            ties += 1
        elif direction == 0.0:
            # Descriptive metrics have no better/worse direction.  Here wins,
            # ties and losses are only the raw sign counts (+/0/-); a positive
            # difference is not a win and a negative one is not a loss.
            if value > 0:
                wins += 1
            else:
                losses += 1
        elif value * direction > 0:
            wins += 1
        else:
            losses += 1
    return wins, ties, losses


def station_key(record):
    """Return the five-key station identity of one flattened station row."""
    return (record['scenario'], int(record['seed']), record['method'],
            record['window'], record['station'])


def load_rates(rows):
    """Return per-frame load-candidate counts and conditional rates.

    Denominators stay explicit and separate: ``frames`` is the all-frame
    denominator, ``proposed`` the proposed denominator, ``unique`` the
    independent unique-proposal denominator, and ``duplicate`` the actual
    backfill denominator.  A zero denominator is None.
    """
    frames = proposed = unique = duplicate = 0
    restored = 0
    first_win = selected = 0
    first_defined = selected_defined = index_defined = 0
    undefined_first = undefined_selected = 0
    for row in rows:
        flags = v1._load_flags(row)
        require(isinstance(flags, dict), 'load flags are not a mapping at frame %r'
                % row.get('frame'))
        require(not flags.get('unique') or flags.get('proposed'),
                'load_unique without load_proposed at frame %r' % row.get('frame'))
        frames += 1
        restored += int(bool(v1._phase1(row).get('original_candidate_restored', False)))
        if flags.get('proposed'):
            proposed += 1
        if flags.get('unique'):
            unique += 1
            value = flags.get('first_win')
            if value is True:
                first_win += 1
            elif value is None:
                undefined_first += 1
            value = flags.get('selected')
            if value is True:
                selected += 1
            elif value is None:
                undefined_selected += 1
        elif flags.get('proposed'):
            duplicate += 1
        if flags.get('first_win') is not None:
            first_defined += 1
        if flags.get('selected') is not None:
            selected_defined += 1
        if flags.get('index_defined'):
            index_defined += 1
    return {
        'load_frames': frames,
        'load_all_frames': frames,
        'all_frames': frames,
        'load_proposed_count': proposed,
        'proposed_count': proposed,
        'load_proposed_frames': proposed,
        'load_unique_count': unique,
        'load_unique_frames': unique,
        'unique_count': unique,
        'load_duplicate_count': duplicate,
        'duplicate_count': duplicate,
        'first_win_count': first_win,
        'selected_count': selected,
        'load_nonunique_count': duplicate,
        'load_first_win_count': first_win,
        'load_selected_count': selected,
        'load_first_win_defined_count': first_defined,
        'load_selected_defined_count': selected_defined,
        'load_index_defined_count': index_defined,
        'load_first_win_undefined_count': undefined_first,
        'load_selected_undefined_count': undefined_selected,
        'load_proposed_rate': _rate(proposed, frames),
        'load_unique_rate': _rate(unique, frames),
        'load_unique_given_proposed': _rate(unique, proposed),
        'load_duplicate_rate': _rate(duplicate, proposed),
        'original_candidate_restored_count': restored,
        'original_candidate_restored_rate': _rate(restored, frames),
        'restored_given_duplicate': _rate(restored, duplicate),
        'load_actual_selection_rate': _rate(selected, unique),
        'load_first_win_rate': _rate(first_win, frames),
        # Corrected denominators: unique load proposals, not *defined* flags.
        'load_first_win_given_unique': _rate(first_win, unique),
        # first_win / proposed keeps the proposed denominator explicit.
        'load_first_win_given_proposed': _rate(first_win, proposed),
        'load_selected_rate': _rate(selected, frames),
        'load_selected_given_unique': _rate(selected, unique),
        'load_selected_given_proposed': _rate(selected, proposed),
        'load_actual_selected_rate': _rate(selected, proposed),
    }


def _read_inputs(root, document):
    binding = document.get('inputs')
    if not isinstance(binding, dict):
        return None
    path = root / binding['path']
    require(path.resolve() == path and root in path.parents,
            'inputs receipt escapes its root: %s' % path)
    _m3().check_receipt(root, binding, path)
    inputs = _m3().read_sealed(path)
    require(isinstance(inputs, dict), 'inputs manifest is not a mapping: %s' % path)
    return inputs


def _input_hashes(inputs, scenario, seed):
    """Return the exogenous tape for one scenario/seed.

    Historical Phase 1 manifests store ``inputs[key] = {'hashes': [...]}``.
    The external P0 manifest was produced by a different writer and stores the
    tape directly as ``references[key] = [sha256, ...]``.  Both layouts are
    valid; a list is never treated as a mapping.
    """
    if not isinstance(inputs, dict):
        return None
    keys = ('%s/%d' % (scenario, seed), '%s/seed%d' % (scenario, seed))
    for table in ('inputs', 'references'):
        records = inputs.get(table)
        if not isinstance(records, dict):
            continue
        for key in keys:
            record = records.get(key)
            if isinstance(record, (list, tuple)):
                if all(_sha(value) for value in record):
                    return list(record)
                continue
            if isinstance(record, dict):
                hashes = record.get('hashes')
                if (isinstance(hashes, (list, tuple))
                        and all(_sha(value) for value in hashes)):
                    return list(hashes)
    return None


def _expected_chunks():
    return [(scenario, seed, method) for scenario in SCENARIOS
            for seed in SEEDS for method in METHODS]


def _validate_rows(rows, scenario, seed, source_method):
    require(len(rows) == FRAMES[scenario],
            'chunk length differs: %r' % ((scenario, seed, source_method),))
    for frame, row in enumerate(rows):
        require(isinstance(row, dict), 'row is not a mapping at frame %d' % frame)
        require((row.get('scenario'), row.get('seed'), row.get('method'),
                 row.get('frame')) == (scenario, seed, source_method, frame),
                'row identity differs: %r frame %d'
                % ((scenario, seed, source_method), frame))
        require(_sha(row.get('exogenous_hash')),
                'exogenous_hash is not a sha256: %r frame %d'
                % ((scenario, seed, source_method), frame))
        if frame:
            require(rows[frame - 1].get('after_state_hash') == row.get('state_hash'),
                    'broken state chain: %r frame %d'
                    % ((scenario, seed, source_method), frame))
        if scenario == 'S3':
            require(row.get('satellite_id') == 'ISS_25544',
                    'S3 row is not the single-satellite ledger: %r frame %d'
                    % ((scenario, seed, source_method), frame))
    return v1.validate_rows(rows, (scenario, seed, source_method))


def _load_experiment():
    require(OLD.is_dir(), 'missing historical experiment directory: %s' % OLD)
    require((OLD / 'science.json').is_file(),
            'missing historical science.json: %s' % (OLD / 'science.json'))
    require(SCIENCE.is_file(), 'missing sealed Phase 1.1 inventory: %s' % SCIENCE)
    require(_file_sha256(OLD / 'science.json') == OLD_SHA256,
            'historical science.json SHA-256 changed')
    old_science = _m3().read_sealed(OLD / 'science.json')
    science = _m3().read_sealed(SCIENCE)
    require(_sha(science.get('identity')), 'science.json identity is not a sha256')
    require(_sha(old_science.get('identity')),
            'historical science.json identity is not a sha256')
    chunks = science.get('chunks')
    require(isinstance(chunks, dict), 'science.json has no chunks mapping')
    expected = {('%s/%d/%s' % key): key for key in _expected_chunks()}
    require(set(chunks) == set(expected),
            'science.json job product differs: missing=%r extra=%r'
            % (sorted(set(expected) - set(chunks))[:5],
               sorted(set(chunks) - set(expected))[:5]))

    old_inputs = _read_inputs(OLD, old_science)
    new_inputs = _read_inputs(OUT, science)
    require(old_inputs is not None, 'historical inputs manifest is missing')
    require(new_inputs is not None, 'Phase 1.1 inputs manifest is missing')
    require(_m3().checksum(old_inputs) == old_science['identity'],
            'historical science identity is not the inputs manifest checksum')
    require(_m3().checksum(new_inputs) == science['identity'],
            'Phase 1.1 science identity is not the inputs manifest checksum')
    records = {}
    validation = []
    hashes = {}
    for scenario in SCENARIOS:
        for seed in SEEDS:
            for method in METHODS:
                key = '%s/%d/%s' % (scenario, seed, method)
                binding = chunks[key]
                require(isinstance(binding, dict), 'chunk binding is not a mapping: %s' % key)
                for field in ('source', 'chunk', 'identity', 'source_method'):
                    require(field in binding, 'chunk binding misses %s: %s' % (field, key))
                source = binding['source']
                source_method = binding['source_method']
                require(source in ('phase1', 'phase11'), 'unknown source: %s' % key)
                require(_sha(binding['identity']), 'chunk identity is not a sha256: %s' % key)
                if source == 'phase1':
                    root = OLD
                    inputs = old_inputs
                    allowed = {v[1] for v in SOURCE_METHODS.values()
                               if v[0] == 'phase1'}
                else:
                    root = OUT
                    inputs = new_inputs
                    allowed = {v[1] for v in SOURCE_METHODS.values()
                               if v[0] == 'phase11'}
                if method.endswith('_DropDuplicate'):
                    allowed = allowed | {method}
                require(source_method in allowed,
                        'source method is not allowed for %s: %r' % (source, source_method))
                expected_source, expected_method = SOURCE_METHODS[method]
                require(source == expected_source,
                        'chunk source differs for %s: %r' % (key, source))
                if method.endswith('_DropDuplicate'):
                    old_name = method[:-len('_DropDuplicate')]
                    require(source_method in (expected_method, old_name),
                            'historical DropDuplicate source method differs: %s' % key)
                else:
                    require(source_method == expected_method,
                            'source method differs for %s: %r' % (key, source_method))

                receipt = binding['chunk']
                path = root / receipt['path']
                require(path.resolve() == path and root in path.parents,
                        'chunk receipt escapes its root: %s' % path)
                _m3().check_receipt(root, receipt, path)
                document = _m3().read_sealed(path)
                require(document.get('job') == [scenario, seed, source_method],
                        'chunk job differs: %s' % path)
                source_identity = (old_science['identity'] if source == 'phase1'
                                   else science['identity'])
                require(binding['identity'] == source_identity,
                        'chunk binding identity differs from its source science: %s' % path)
                require(document.get('identity') == binding['identity'],
                        'chunk identity differs from its binding: %s' % path)
                require(document.get('identity') == source_identity,
                        'chunk identity differs from its source science: %s' % path)
                rows = document.get('records')
                require(isinstance(rows, list), 'chunk records are not a list: %s' % path)
                require(document.get('gate') not in (None, '', {}, []),
                        'missing gate credential: %s' % path)
                _m3().verify_gate(root, root, document['gate'])
                info = _validate_rows(rows, scenario, seed, source_method)
                config = document.get('config')
                if not isinstance(config, dict):
                    config = {}
                if config.get('completion_accounting_mode') != 'unified':
                    raise ValueError('experiment chunk is not unified: %s' % path)
                tolerance = _num(config.get('completion_tolerance_bits'))
                require(tolerance is not None
                        and abs(tolerance - 1e-6) <= 1e-12,
                        'experiment completion tolerance is not 1e-6: %s' % path)
                expected_sat = ('single_sat_shared' if scenario == 'S3'
                                else 'multi_sat_ledger')
                require(config.get('sat_resource_model') == expected_sat,
                        'experiment satellite model differs: %s' % path)
                unified_frames = len(rows)
                expected_hashes = _input_hashes(inputs, scenario, seed)
                row_hashes = [row.get('exogenous_hash') for row in rows]
                if expected_hashes is not None:
                    require(row_hashes == expected_hashes,
                            'exogenous hashes differ from the inputs manifest: %s' % path)
                hashes.setdefault((scenario, seed), {})[method] = row_hashes
                records[(scenario, seed, method)] = {
                    'rows': rows,
                    'source': source,
                    'source_method': source_method,
                    'root': root,
                    'path': path,
                    'document': document,
                    'info': info,
                }
                budget_fields = _budget_fields(config, rows, scenario, method)
                validation.append({
                    'source': source,
                    'scenario': scenario,
                    'seed': seed,
                    'method': method,
                    'source_method': source_method,
                    'path': receipt['path'],
                    'sha256': receipt['sha256'],
                    'identity': binding['identity'],
                    'frames': len(rows),
                    'status': 'verified',
                    'gate_verified': True,
                    'input_sha256': (hashlib.sha256(json.dumps(
                        row_hashes, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
                        if row_hashes else None),
                    'exogenous_verified': bool(expected_hashes is not None
                                               and row_hashes == expected_hashes),
                    'true_dpp_frames': info.get('true_dpp_frames'),
                    'unified_frames': unified_frames,
                    'single_sat_frames': (sum(1 for row in rows
                                              if row.get('satellite_id') == 'ISS_25544')
                                          if scenario == 'S3' else 0),
                    **budget_fields,
                    'physical_hard_violations': info.get('hard_violation_entries'),
                })
    for (scenario, seed), table in hashes.items():
        reference = table[METHODS[0]]
        for method in METHODS[1:]:
            require(table[method] == reference,
                    'exogenous tape differs across methods: %s/%d/%s'
                    % (scenario, seed, method))
    return records, validation


def _budget_value(row):
    search = row.get('search_record') or {}
    value = _num(search.get('budget'))
    if value is None:
        value = _num(row.get('candidate_count'))
    return value


def _budget_fields(config, rows, scenario, method):
    """Annotate configured versus observed budgets without conflating them.

    ``eval_budget`` may legitimately be ``None`` (the native S3 LDA_trueDPP
    reference).  In that case ``candidate_count`` is still reported as the
    actual number of used candidates, but it is explicitly labelled as an
    annotation rather than a configured budget.
    """
    configured = _num(config.get('eval_budget'))
    budgets = [_budget_value(row) for row in rows]
    used = [_num(row.get('candidate_count')) for row in rows]
    observed_budget_mean = _mean(budgets)
    observed_budget_max = max(
        [value for value in budgets if value is not None], default=None)
    observed_used_mean = _mean(used)
    observed_used_max = max(
        [value for value in used if value is not None], default=None)
    if configured is None:
        if scenario == 'S3' and method == 'LDA_trueDPP':
            note = ('S3 LDA_trueDPP eval_budget=None (native RF); '
                    'observed candidate_count is an annotation only, '
                    'not a configured budget')
        else:
            note = ('eval_budget=None; observed candidate_count is an '
                    'annotation only, not a configured budget')
        match = delta = None
    else:
        delta = (observed_budget_mean - configured
                 if observed_budget_mean is not None else None)
        match = (abs(delta) <= 1e-12 if delta is not None else None)
        note = ('configured eval_budget=%r; observed_budget_mean=%r; '
                'observed_used_mean=%r' % (configured,
                                           observed_budget_mean,
                                           observed_used_mean))
    return {
        'eval_budget': configured,
        'config_eval_budget': configured,
        'observed_budget_mean': observed_budget_mean,
        'observed_budget_max': observed_budget_max,
        'observed_used_mean': observed_used_mean,
        'observed_used_max': observed_used_max,
        'observed_used_total': (sum(value for value in used
                                    if value is not None)
                                if any(value is not None for value in used)
                                else None),
        'budget_match': match,
        'budget_delta': delta,
        'budget_note': note,
        'budget_annotation': note,
        'budget_comparison': note,
        'eval_budget_note': note,
    }


def _load_p0(baseline_hashes=None):
    require(P0_SCIENCE.is_file(), 'missing external P0 science.json: %s' % P0_SCIENCE)
    require(_file_sha256(P0_SCIENCE) == P0_SHA256,
            'external P0 science.json SHA-256 changed')
    science = _m3().read_sealed(P0_SCIENCE)
    chunks = science.get('chunks')
    require(isinstance(chunks, dict), 'external P0 science.json has no chunks')
    require(_sha(science.get('identity')), 'external P0 identity is not a sha256')
    inputs = _read_inputs(P0, science)
    require(inputs is not None, 'external P0 inputs manifest is missing')
    require(_m3().checksum(inputs) == science['identity'],
            'external P0 identity is not the inputs manifest checksum')
    metrics = {}
    validation = []
    for job in P0_JOBS:
        scenario, seed, method = job
        key = '%s/%d/%s' % job
        require(key in chunks, 'external P0 chunk is absent: %s' % key)
        receipt = chunks[key]
        path = P0 / receipt['path']
        require(path.resolve() == path and P0 in path.parents,
                'P0 receipt escapes its root: %s' % path)
        _m3().check_receipt(P0, receipt, path)
        document = _m3().read_sealed(path)
        require(document.get('job') == list(job), 'external P0 job differs: %s' % key)
        require(document.get('identity') == science['identity'],
                'external P0 identity differs: %s' % key)
        require(document.get('gate') not in (None, '', {}, []),
                'external P0 gate is missing: %s' % key)
        _m3().verify_gate(P0, P0, document['gate'])
        rows = document.get('records')
        require(isinstance(rows, list) and len(rows) == FRAMES[scenario],
                'external P0 frame count differs: %s' % key)
        config = document.get('config')
        require(isinstance(config, dict), 'external P0 config is missing: %s' % key)
        tolerance = _num(config.get('completion_tolerance_bits'))
        require(config.get('completion_accounting_mode') == 'unified'
                and tolerance is not None
                and abs(tolerance - 1e-6) <= 1e-12,
                'external P0 is not unified: %s' % key)
        require(config.get('upper_objective_mode') == 'true_dpp',
                'external P0 is not true-DPP: %s' % key)
        expected_sat = 'single_sat_shared' if scenario == 'S3' else 'multi_sat_ledger'
        require(config.get('sat_resource_model') == expected_sat,
                'external P0 satellite model differs: %s' % key)
        reference_hashes = _input_hashes(inputs, scenario, seed)
        require(reference_hashes is not None and len(reference_hashes) == len(rows),
                'external P0 reference hashes are missing: %s' % key)
        baseline = None
        if baseline_hashes is not None:
            baseline = baseline_hashes.get((scenario, seed))
            if baseline is None:
                baseline = baseline_hashes.get('%s/%d' % (scenario, seed))
            require(baseline is not None,
                    'experiment Baseline tape is missing: %s/%d' % (scenario, seed))
            require(reference_hashes == baseline,
                    'external P0 reference differs from experiment Baseline: %s/%d'
                    % (scenario, seed))
        if 'reference' in document:
            require(document['reference'] == _m3().checksum(reference_hashes),
                    'external P0 input reference differs: %s' % key)
        true_dpp = unified = single = 0
        for frame, row in enumerate(rows):
            require((row.get('scenario'), row.get('seed'), row.get('method'),
                     row.get('frame')) == (scenario, seed, method, frame),
                    'external P0 row identity differs: %s frame %d' % (key, frame))
            require(row.get('exogenous_hash') == reference_hashes[frame],
                    'external P0 exogenous input differs: %s frame %d' % (key, frame))
            require(row.get('upper_objective_mode') == 'true_dpp',
                    'external P0 frame is not true-DPP: %s frame %d' % (key, frame))
            for field in ('physical_violations', 'physical_raw_excess'):
                ledger = row.get(field)
                require(isinstance(ledger, dict) and not any(ledger.values()),
                        'external P0 hard violation: %s frame %d' % (key, frame))
            if scenario == 'S3':
                require(row.get('satellite_id') == 'ISS_25544',
                        'external P0 is not single-satellite: %s frame %d' % (key, frame))
                single += 1
            true_dpp += 1
            unified += 1
        exact, raw_residual, audit = _p0().reconstruct(
            rows, fixed=True, rf=(scenario == 'S3'))
        for name, start, stop in WINDOWS[scenario]:
            measures = _p0().measures(rows, exact, raw_residual, start, stop, True)
            metrics[(scenario, seed, method, name)] = {
                key_: _num(value) for key_, value in measures.items()
                if _scalar(value)
            }
        budget_fields = _budget_fields(config, rows, scenario, method)
        validation.append({
            'source': 'p0',
            'scenario': scenario,
            'seed': seed,
            'method': method,
            'source_method': method,
            'path': receipt['path'],
            'sha256': receipt['sha256'],
            'identity': science['identity'],
            'frames': len(rows),
            'status': 'verified',
            'gate_verified': True,
            'input_sha256': hashlib.sha256(json.dumps(
                reference_hashes, sort_keys=True, separators=(',', ':')).encode()).hexdigest(),
            'exogenous_verified': True,
            'input_matches_baseline': (True if baseline is not None else None),
            'true_dpp_frames': true_dpp,
            'unified_frames': unified,
            'single_sat_frames': single,
            **budget_fields,
            'physical_hard_violations': 0,
        })
    return metrics, validation


def _scalar(value):
    return value is None or not isinstance(value, (dict, list, tuple, str, bytes))


def _p0_window_metrics(rows, exact, raw_residual, start, stop):
    measures = _p0().measures(rows, exact, raw_residual, start, stop, True)
    result = {key: _num(value) for key, value in measures.items() if _scalar(value)}
    for key in P0_METRIC_KEYS:
        result.setdefault(key, None)
    return result


def _completion_allocations(rows, exact, start, stop):
    np = v1._np()
    subset = rows[start:stop]
    total = len(subset)
    work = np.asarray([row['workload_bits'] for row in subset], dtype=float)
    local = np.asarray([row['action']['l'] for row in subset], dtype=bool)
    b = np.asarray([row['action']['b'] for row in subset], dtype=bool)
    x = np.asarray(exact[start:stop], dtype=float)
    elapsed = (stop - np.arange(start, stop, dtype=float))[:, None, None] * TAU
    valid = work > 0
    done = np.isfinite(x) & (x <= elapsed + 1e-9) & valid
    same = done & (x <= TAU + 1e-9)
    cross = done & ~same
    local_task = valid & local
    nonlocal_task = valid & ~local
    bs_task = nonlocal_task & b
    sat_task = nonlocal_task & ~b

    def frame_mean(mask):
        return float(mask.sum(axis=(1, 2)).mean()) if total else None

    def distinct(mask):
        return int(np.any(mask, axis=0).sum())

    def total_count(mask):
        return int(mask.sum())

    return {
        'positive_tasks_mean': frame_mean(valid),
        'positive_tasks_total': total_count(valid),
        'local_positive_mean': frame_mean(local_task),
        'local_positive_total': total_count(local_task),
        'bs_positive_mean': frame_mean(bs_task),
        'bs_positive_total': total_count(bs_task),
        'sat_positive_mean': frame_mean(sat_task),
        'sat_positive_total': total_count(sat_task),
        'local_positive_users': distinct(local_task),
        'bs_positive_users': distinct(bs_task),
        'sat_positive_users': distinct(sat_task),
        'same_frame_completed_tasks': total_count(same),
        'cross_frame_completed_tasks': total_count(cross),
        'completed_tasks_window': total_count(done),
        'cross_frame_completion_rate': _rate(total_count(cross), total_count(done)),
        'same_frame_completed_task_rate': _rate(total_count(same), total_count(done)),
        'same_frame_completed_users': distinct(same),
        'cross_frame_completed_users': distinct(cross),
        'completed_users': distinct(done),
        'same_frame_completed_users_mean': frame_mean(same),
        'cross_frame_completed_users_mean': frame_mean(cross),
        'completed_users_mean': frame_mean(done),
        'same_frame_completed_tasks_mean': frame_mean(same),
        'cross_frame_completed_tasks_mean': frame_mean(cross),
        'completed_tasks_mean': frame_mean(done),
        '_same': same,
        '_cross': cross,
        '_done': done,
        '_valid': valid,
        '_local': local_task,
        '_bs': bs_task,
        '_sat': sat_task,
    }


def _station_metrics(rows, exact, start, stop, scenario):
    np = v1._np()
    aggregate, stations = v1._station_metrics(
        rows, exact, start, stop, hot=(), scenario=scenario)
    aggregate.pop('total_served_mean', None)
    aggregate.pop('unique_served_users', None)
    alloc = _completion_allocations(rows, exact, start, stop)
    for key, value in alloc.items():
        if not key.startswith('_'):
            aggregate[key] = value
    # Positive-workload route allocation, reported separately for local/BS/sat.
    aggregate['local_users_mean'] = alloc['local_positive_mean']
    aggregate['local_users_total'] = alloc['local_positive_total']
    aggregate['bs_users_mean'] = alloc['bs_positive_mean']
    aggregate['bs_users_total'] = alloc['bs_positive_total']
    aggregate['sat_users_mean'] = alloc['sat_positive_mean']
    aggregate['sat_users_total'] = alloc['sat_positive_total']
    subset = rows[start:stop]
    hard_frames = 0
    hard_entries = 0
    for row in subset:
        violations = row.get('physical_violations') or {}
        excess = row.get('physical_raw_excess') or {}
        entries = sum(1 for value in violations.values() if value)
        entries += sum(1 for value in excess.values() if value)
        hard_entries += entries
        hard_frames += int(bool(entries))
    aggregate['physical_hard_violation_frames'] = hard_frames
    aggregate['physical_hard_violation_entries'] = hard_entries
    aggregate['physical_hard_violation_rate'] = _rate(hard_frames, len(subset))
    energy = np.asarray([row['bs_node_energy_j'] for row in subset], dtype=float)
    energy_mean = energy.mean(axis=0)
    worst_energy = int(np.argmax(energy_mean))
    aggregate['worst_energy_station'] = worst_energy
    aggregate['worst_energy_j'] = _num(energy_mean[worst_energy])

    work = np.asarray([row['workload_bits'] for row in subset], dtype=float)
    local = np.asarray([row['action']['l'] for row in subset], dtype=bool)
    b = np.asarray([row['action']['b'] for row in subset], dtype=bool)
    x = np.asarray(exact[start:stop], dtype=float)
    elapsed = (stop - np.arange(start, stop, dtype=float))[:, None, None] * TAU
    valid = work > 0
    done = np.isfinite(x) & (x <= elapsed + 1e-9) & valid
    same = done & (x <= TAU + 1e-9)
    cross = done & ~same
    local_task = valid & local
    nonlocal_task = valid & ~local
    bs_task = nonlocal_task & b
    sat_task = nonlocal_task & ~b
    for station, record in enumerate(stations):
        record['same_frame_completed_tasks'] = int(same[:, station, :].sum())
        record['cross_frame_completed_tasks'] = int(cross[:, station, :].sum())
        record['completed_tasks'] = int(done[:, station, :].sum())
        record['same_frame_completed_users'] = int(
            np.any(same[:, station, :], axis=0).sum())
        record['cross_frame_completed_users'] = int(
            np.any(cross[:, station, :], axis=0).sum())
        record['completed_users'] = int(np.any(done[:, station, :], axis=0).sum())
        record['local_positive_mean'] = _num(local_task[:, station, :].sum(axis=1).mean())
        record['bs_positive_mean'] = _num(bs_task[:, station, :].sum(axis=1).mean())
        record['sat_positive_mean'] = _num(sat_task[:, station, :].sum(axis=1).mean())
        record['local_positive_total'] = int(local_task[:, station, :].sum())
        record['bs_positive_total'] = int(bs_task[:, station, :].sum())
        record['sat_positive_total'] = int(sat_task[:, station, :].sum())
    return aggregate, stations


def _first_batch_size(row):
    phase1 = v1._phase1(row)
    for key in ('first_kinds', 'first_counts'):
        value = phase1.get(key)
        if isinstance(value, list) and value:
            return len(value)
    search = v1._search(row)
    batches = search.get('evaluated_batches')
    if isinstance(batches, list) and batches:
        return int(batches[0])
    return None


def _mechanism_metrics(rows):
    if not rows:
        return {key: None for key in SEARCH_METRICS + UPDATE_METRICS}
    first_unique = []
    neighborhood = []
    success = []
    accepted = []
    improvement = []
    relative = []
    updated_frames = 0
    total_updates = 0
    corrected = repeated = batch_total = 0
    corrected_frames = 0
    update_frames = 0
    for row in rows:
        search = v1._search(row)
        path = search.get('candidate_path') or v1._phase1(row).get('candidate_path') or []
        size = _first_batch_size(row)
        if path and size:
            unique = len({v1._b_key(item['b']) for item in path[:size]})
            first_unique.append(unique)
        evaluations = _num(search.get('climb_used'))
        if evaluations is None:
            used = _num(search.get('used'))
            if used is not None and size is not None:
                evaluations = max(0.0, used - size)
        if evaluations is not None:
            neighborhood.append(evaluations)
        moves = _num(search.get('successful_moves'))
        if moves is None:
            moves = sum(1 for item in path if item.get('accepted_move'))
        moves = moves or 0.0
        accepted.append(moves)
        success.append(1.0 if moves > 0 else 0.0)
        initial = _num(search.get('initial_G1'))
        final = _num(row.get('active_score'))
        if final is None:
            final = _num(search.get('final_G1'))
        if initial is not None and final is not None:
            delta = initial - final
            improvement.append(delta)
            relative.append(delta / abs(initial) if initial else None)
        updates = int(row.get('online_updates', 0) or 0)
        total_updates += updates
        if updates or row.get('online_update_frame'):
            updated_frames += 1
        update = row.get('online_update')
        if isinstance(update, dict):
            update_frames += 1
            c = int(update.get('corrected_batch_count', 0) or 0)
            corrected += c
            if c:
                corrected_frames += 1
            batch = update.get('batch_frames')
            if isinstance(batch, list):
                batch_total += len(batch)
            repeated_list = update.get('repeated_frames')
            if isinstance(repeated_list, list):
                repeated += len(repeated_list)
    total = len(rows)
    return {
        'first_batch_unique_mean': _mean(first_unique),
        'neighborhood_evaluations_mean': _mean(neighborhood),
        'neighborhood_success_rate': _rate(sum(success), total),
        'neighborhood_search_success_rate': _rate(sum(success), total),
        'neighborhood_move_accept_rate': _rate(sum(accepted), sum(neighborhood)),
        'first_to_final_score_improvement': _mean(improvement),
        'first_to_final_score_improvement_rate': _mean(relative),
        'first_to_final_improvement': _mean(improvement),
        'first_to_final_improvement_rate': _mean(relative),
        'online_update_rate': _rate(updated_frames, total),
        'online_updates_mean': _rate(total_updates, total),
        'online_update_count': total_updates,
        'corrected_label_rate': _rate(sum(success), total),
        # The batch can contain repeated replay frames.  The denominator is the
        # full batch length, never distinct_batch_count.
        'online_corrected_ratio': _rate(corrected, batch_total),
        'online_corrected_frames_rate': _rate(corrected_frames, update_frames),
        'online_repeated_ratio': _rate(repeated, batch_total),
    }


def _search_window_metrics(rows, start, stop, scenario):
    result = v1._search_window_metrics(rows, start, stop, scenario)
    result.update(load_rates(rows[start:stop]))
    result.update(_mechanism_metrics(rows[start:stop]))
    return result


def _s3_audit_metrics(audit, start, stop, prefix):
    return v1._s3_audit_metrics(audit, start, stop, prefix)


def job_metrics(rows, job):
    scenario, seed, method = job
    exact, raw_residual, audit = _p0().reconstruct(
        rows, fixed=True, rf=(scenario == 'S3'))
    result = {}
    station_rows = []
    for name, start, stop in WINDOWS[scenario]:
        subset = rows[start:stop]
        path_max = 0
        for row in subset:
            search = v1._search(row)
            path = search.get('candidate_path') or v1._phase1(row).get('candidate_path') or []
            if path:
                path_max = max(path_max, len({v1._b_key(item['b']) for item in path}))
        metrics = _p0_window_metrics(rows, exact, raw_residual, start, stop)
        metrics.update(v1._update_info(subset))
        metrics['max_unique_actions'] = path_max
        aggregate, stations = _station_metrics(
            rows, exact, start, stop, scenario)
        metrics.update(aggregate)
        metrics.update(_search_window_metrics(rows, start, stop, scenario))
        for key in ('s3_pass_frames', 's3_all_frames', 's3_early_frames',
                    's3_late_frames'):
            metrics.pop(key, None)
        if scenario == 'S3':
            prefixes = {
                'pass_window': 's3_pass_',
                'continuous_all': 's3_all_',
                'pass_early': 's3_early_',
                'pass_late': 's3_late_',
            }
            prefix = prefixes.get(name)
            if prefix:
                metrics.update(_s3_audit_metrics(audit, start, stop, prefix))
        for station in stations:
            for key, value in station.items():
                if key != 'station':
                    metrics['%s_%s' % (station['station'], key)] = value
        result[name] = metrics
        for station in stations:
            station_rows.append({
                'scenario': scenario, 'seed': seed, 'method': method,
                'window': name, **station,
            })
    s3_rows = []
    if scenario == 'S3':
        tag_windows = (
            ('pass', 'pass_window'), ('all', 'continuous_all'),
            ('early', 'pass_early'), ('late', 'pass_late'),
        )
        row = {'scenario': scenario, 'seed': seed, 'method': method}
        for tag, window in tag_windows:
            record = result[window]
            prefix = {'pass': 's3_pass_', 'all': 's3_all_',
                      'early': 's3_early_', 'late': 's3_late_'}[tag]
            for field in ('frames', 'over_100_frames', 'over_100_rate',
                          'over_80_frames', 'over_80_rate',
                          'hard_violation_frames', 'mbit_mean', 'mbit_max',
                          'energy_mean_j', 'energy_max_j',
                          'queue_balance_max_mbit'):
                row['%s_%s' % (tag, field)] = record.get(prefix + field)
            frames = record.get(prefix + 'frames') or 0
            mbit = record.get(prefix + 'mbit_mean')
            energy = record.get(prefix + 'energy_mean_j')
            row['%s_mbit_sum' % tag] = mbit * frames if mbit is not None else None
            row['%s_energy_sum_j' % tag] = energy * frames if energy is not None else None
        s3_rows.append(row)
    return result, station_rows, s3_rows


def _metric_names(metrics):
    preferred = tuple(dict.fromkeys(
        P0_METRIC_KEYS + SEARCH_METRICS + LOAD_METRICS + UPDATE_METRICS +
        PHYSICAL_METRICS + (
            'delay_s', 'backlog_mbit', 'bs_energy_j',
            'jain_leo_count', 'jain_delay', 'worst_delay_station', 'worst_delay_s',
            'worst_backlog_station', 'worst_backlog_mbit',
            'worst_energy_station', 'worst_energy_j',
            'sat_users_mean', 'sat_users_total', 'local_users_mean',
            'local_users_total', 'bs_users_mean', 'bs_users_total',
            'sat_user_coverage', 'energy_max_station_j',
            'energy_over_180_rate', 'energy_over_180_any_frame_rate',
            'hotspot_share', 'hotspot_sat_users_mean',
            'offhotspot_sat_users_mean', 'priority_station_share',
            'positive_tasks_mean', 'positive_tasks_total',
            'local_positive_mean', 'local_positive_total',
            'bs_positive_mean', 'bs_positive_total',
            'sat_positive_mean', 'sat_positive_total',
            'local_positive_users', 'bs_positive_users', 'sat_positive_users',
            'same_frame_completed_tasks', 'cross_frame_completed_tasks',
            'completed_tasks_window', 'cross_frame_completion_rate',
            'same_frame_completed_task_rate', 'same_frame_completed_users',
            'cross_frame_completed_users', 'completed_users',
            'same_frame_completed_users_mean', 'cross_frame_completed_users_mean',
            'completed_users_mean', 'same_frame_completed_tasks_mean',
            'cross_frame_completed_tasks_mean', 'completed_tasks_mean',
            'max_unique_actions', 'budget_mean', 'used_mean', 'at_budget_rate',
        )))
    seen = set(preferred)
    extra = set()
    for record in metrics.values():
        extra.update(record)
    return preferred + tuple(sorted(extra - seen))


def _p0_metric_names(p0_metrics):
    """Metrics actually available in the P0 records (plus the contract keys)."""
    present = set(P0_METRIC_KEYS)
    for record in p0_metrics.values():
        present.update(record)
    return tuple(name for name in _metric_names(p0_metrics) if name in present)


def _scenario_methods(scenario):
    return METHODS + tuple(P0_MATCH.get(scenario, ()))


def build_summary(metrics, metric_names, p0_metrics=None):
    summary = {}
    for scenario in SCENARIOS:
        for window, _, _ in WINDOWS[scenario]:
            for method in METHODS:
                for metric in metric_names:
                    values = [metrics.get((scenario, seed, method, window), {}).get(metric)
                              for seed in SEEDS]
                    record = _stats(values)
                    record['values'] = values
                    summary[(scenario, window, method, metric)] = record
    if p0_metrics:
        p0_metric_names = _p0_metric_names(p0_metrics)
        for scenario in P0_MATCH:
            for window, _, _ in WINDOWS[scenario]:
                for method in P0_MATCH[scenario]:
                    for metric in p0_metric_names:
                        values = [p0_metrics.get(
                            (scenario, seed, method, window), {}).get(metric)
                            for seed in SEEDS]
                        record = _stats(values)
                        record['values'] = values
                        summary[(scenario, window, method, metric)] = record
    return summary


def _paired_record(lhs_values, rhs_values, metric):
    differences = []
    paired_rhs = []
    for lhs, rhs in zip(lhs_values, rhs_values):
        if _finite(lhs) and _finite(rhs):
            differences.append(float(lhs) - float(rhs))
            paired_rhs.append(float(rhs))
        else:
            differences.append(None)
    record = _stats(differences)
    wins, ties, losses = _win_tie_loss(differences, metric)
    # The percentage denominator must come from exactly the same paired,
    # finite seeds as the numerator; never from extra unpaired RHS values.
    rhs_mean = _mean(paired_rhs)
    record.update(wins=wins, ties=ties, losses=losses,
                  relative_pct=(record['mean'] / abs(rhs_mean) * 100.0
                                if record['mean'] is not None and rhs_mean not in (None, 0)
                                else None))
    record['values'] = differences
    return record


def build_paired(metrics, p0_metrics, metric_names):
    paired = []
    p0_names = {key[0] for key in p0_metrics}
    for scenario in SCENARIOS:
        for window, _, _ in WINDOWS[scenario]:
            for metric in metric_names:
                if metric in CATEGORICAL_METRICS:
                    continue
                for lhs, rhs in ((FACTORIAL[j], FACTORIAL[i])
                                 for i in range(len(FACTORIAL))
                                 for j in range(i + 1, len(FACTORIAL))):
                    left = [metrics.get((scenario, seed, lhs, window), {}).get(metric)
                            for seed in SEEDS]
                    right = [metrics.get((scenario, seed, rhs, window), {}).get(metric)
                             for seed in SEEDS]
                    record = _paired_record(left, right, metric)
                    if record['n'] == 0:
                        continue
                    paired.append({'scenario': scenario, 'window': window,
                                   'lhs': lhs, 'rhs': rhs, 'metric': metric, **record})
                for lhs, rhs in DROP_PAIRS:
                    left = [metrics.get((scenario, seed, lhs, window), {}).get(metric)
                            for seed in SEEDS]
                    right = [metrics.get((scenario, seed, rhs, window), {}).get(metric)
                             for seed in SEEDS]
                    record = _paired_record(left, right, metric)
                    if record['n'] == 0:
                        continue
                    paired.append({'scenario': scenario, 'window': window,
                                   'lhs': lhs, 'rhs': rhs, 'metric': metric, **record})
                if scenario in P0_MATCH and scenario in p0_names:
                    for p0_method in P0_MATCH[scenario]:
                        for method in FACTORIAL:
                            left = [metrics.get((scenario, seed, method, window), {}).get(metric)
                                    for seed in SEEDS]
                            right = [p0_metrics.get(
                                (scenario, seed, p0_method, window), {}).get(metric)
                                for seed in SEEDS]
                            record = _paired_record(left, right, metric)
                            if record['n'] == 0:
                                continue
                            paired.append({'scenario': scenario, 'window': window,
                                           'lhs': method,
                                           'rhs': p0_method,
                                           'metric': metric, **record})
    return paired


def build_effects(metrics, metric_names):
    effects_rows = []
    for scenario in SCENARIOS:
        for window, _, _ in WINDOWS[scenario]:
            for metric in metric_names:
                if metric in CATEGORICAL_METRICS:
                    continue
                columns = {
                    method: [metrics.get((scenario, seed, method, window), {}).get(metric)
                             for seed in SEEDS]
                    for method in FACTORIAL
                }
                values = {'MultiScale': [], 'LoadAware': [], 'interaction': []}
                for index in range(len(SEEDS)):
                    a, b, c, d = [columns[method][index] for method in FACTORIAL]
                    if not all(_finite(value) for value in (a, b, c, d)):
                        values['MultiScale'].append(None)
                        values['LoadAware'].append(None)
                        values['interaction'].append(None)
                        continue
                    a, b, c, d = float(a), float(b), float(c), float(d)
                    values['MultiScale'].append((b - a + d - c) / 2.0)
                    values['LoadAware'].append((c - a + d - b) / 2.0)
                    values['interaction'].append((d - c) - (b - a))
                for effect in ('MultiScale', 'LoadAware', 'interaction'):
                    record = _stats(values[effect])
                    if record['n'] == 0:
                        continue
                    sign = None if record['mean'] is None else (
                        '+' if record['mean'] > 0 else '-' if record['mean'] < 0 else '0')
                    effects_rows.append({'scenario': scenario, 'window': window,
                                         'effect': effect, 'metric': metric,
                                         'sign': sign, 'values': values[effect],
                                         **record})
    return effects_rows


def _csv_value(value):
    if value is None:
        return ''
    if isinstance(value, bool) or type(value).__name__ == 'bool_':
        return 'true' if bool(value) else 'false'
    if isinstance(value, numbers.Integral):
        return str(int(value))
    if isinstance(value, numbers.Real):
        number = float(value)
        return '' if not math.isfinite(number) else repr(number)
    if not isinstance(value, (str, bytes)):
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            return str(value)
        return '' if not math.isfinite(number) else repr(number)
    return str(value)


def _write_csv(path, fieldnames, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames,
                                extrasaction='ignore', lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _csv_value(row.get(key)) for key in fieldnames})


def _summary_rows(summary, metric_names):
    rows = []
    for scenario in SCENARIOS:
        for window, _, _ in WINDOWS[scenario]:
            for method in _scenario_methods(scenario):
                for metric in metric_names:
                    record = summary.get((scenario, window, method, metric))
                    if record is None:
                        continue
                    row = {'scenario': scenario, 'window': window,
                           'method': method, 'metric': metric,
                           'direction': _direction_label(metric),
                           'higher_better': _higher_better(metric)}
                    row.update(record)
                    if metric in CATEGORICAL_METRICS:
                        row.update(mean=None, std=None,
                                   ci95_low=None, ci95_high=None)
                    row.update(_seed_columns(record.get('values', [])))
                    rows.append(row)
    return rows


def _paired_rows(paired):
    rows = []
    for record in paired:
        row = {'scenario': record['scenario'], 'window': record['window'],
               'lhs': record['lhs'], 'rhs': record['rhs'],
               'metric': record['metric'],
               'direction': _direction_label(record['metric']),
               'higher_better': _higher_better(record['metric'])}
        row.update(record)
        row.update(_seed_columns(record.get('values', [])))
        rows.append(row)
    return rows


def _effect_rows(effects_rows):
    rows = []
    for record in effects_rows:
        row = {'scenario': record['scenario'], 'window': record['window'],
               'effect': record['effect'], 'metric': record['metric'],
               'direction': _direction_label(record['metric']),
               'higher_better': _higher_better(record['metric'])}
        row.update(record)
        row.update(_seed_columns(record.get('values', [])))
        rows.append(row)
    return rows


def _station_rows(rows):
    result = []
    for row in rows:
        key = station_key(row)
        record = {'scenario': key[0], 'seed': key[1], 'method': key[2],
                  'window': key[3], 'station': key[4], **row}
        result.append(record)
    return result


def _diagnostics(metrics):
    rows = []
    for scenario in SCENARIOS:
        for window, _, _ in WINDOWS[scenario]:
            for method in METHODS:
                for seed in SEEDS:
                    base = metrics.get((scenario, seed, method, window), {})
                    row = {'scenario': scenario, 'seed': seed,
                           'method': method, 'window': window}
                    for metric in DIAGNOSTIC_METRICS:
                        row[metric] = base.get(metric)
                    rows.append(row)
    return rows


def _s3_single_sat_rows(s3_rows):
    return [dict(record) for record in s3_rows]


def _validation_fields(rows):
    preferred = (
        'source', 'scenario', 'seed', 'method', 'source_method', 'path',
        'sha256', 'identity', 'frames', 'status', 'gate_verified',
        'input_sha256', 'exogenous_verified', 'input_matches_baseline',
        'true_dpp_frames', 'unified_frames', 'single_sat_frames',
        'eval_budget', 'config_eval_budget', 'observed_budget_mean',
        'observed_budget_max', 'observed_used_mean', 'observed_used_max',
        'observed_used_total', 'budget_match', 'budget_delta',
        'budget_note', 'budget_annotation', 'budget_comparison',
        'eval_budget_note',
        'physical_hard_violations', 'actual_budget_mean', 'actual_budget_max',
    )
    seen = set(preferred)
    extra = set()
    for row in rows:
        extra.update(row)
    return preferred + tuple(sorted(extra - seen))


def _augment_budget_aliases(rows):
    for row in rows:
        row['actual_budget_mean'] = row.get('observed_budget_mean')
        row['actual_budget_max'] = row.get('observed_budget_max')
    return rows


def _stat_fields():
    return ['n', 'n_seeds', 'five_seed', 'mean_scope']


def _summary_fields():
    return ['scenario', 'window', 'method', 'metric', 'direction',
            'higher_better'] + _stat_fields() + [
        'seed_%d' % seed for seed in SEEDS] + [
        'mean', 'std', 'ci95_low', 'ci95_high']


def _paired_fields():
    return ['scenario', 'window', 'lhs', 'rhs', 'metric', 'direction',
            'higher_better'] + _stat_fields() + [
        'seed_%d' % seed for seed in SEEDS] + [
        'mean', 'std', 'ci95_low', 'ci95_high',
        'wins', 'ties', 'losses', 'relative_pct']


def _effect_fields():
    return ['scenario', 'window', 'effect', 'metric', 'direction',
            'higher_better'] + _stat_fields() + [
        'seed_%d' % seed for seed in SEEDS] + [
        'mean', 'std', 'ci95_low', 'ci95_high', 'sign']


def main(argv=None):
    del argv
    records, validation = _load_experiment()
    baseline_hashes = {
        (scenario, seed): [row['exogenous_hash'] for row in
                           records[(scenario, seed, METHODS[0])]['rows']]
        for scenario in SCENARIOS for seed in SEEDS}
    p0_metrics, p0_validation = _load_p0(baseline_hashes)

    metrics = {}
    station_rows = []
    s3_rows = []
    for scenario in SCENARIOS:
        for seed in SEEDS:
            for method in METHODS:
                rows = records[(scenario, seed, method)]['rows']
                result, stations, s3 = job_metrics(rows, (scenario, seed, method))
                for window, values in result.items():
                    metrics[(scenario, seed, method, window)] = values
                station_rows.extend(stations)
                s3_rows.extend(s3)

    station_rows = _station_rows(station_rows)
    keys = [station_key(row) for row in station_rows]
    require(len(keys) == len(set(keys)), 'station rows are not unique')

    metric_names = _metric_names(metrics)
    p0_metric_names = _p0_metric_names(p0_metrics)
    all_metric_names = tuple(dict.fromkeys(metric_names + p0_metric_names))
    summary = build_summary(metrics, metric_names, p0_metrics)
    paired = build_paired(metrics, p0_metrics, all_metric_names)
    effects_rows = build_effects(metrics, metric_names)
    diagnostics = _diagnostics(metrics)
    validation = _augment_budget_aliases(validation + p0_validation)

    summary_csv = _summary_rows(summary, all_metric_names)
    paired_csv = _paired_rows(paired)
    candidate_csv = [row for row in paired_csv
                     if (row['lhs'], row['rhs']) in DROP_PAIRS]
    effects_csv = _effect_rows(effects_rows)
    validation_csv = validation

    val_fields = _validation_fields(validation_csv)
    station_fields = list(dict.fromkeys(
        ['scenario', 'seed', 'method', 'window', 'station'] +
        [key for row in station_rows for key in row if key not in
         ('scenario', 'seed', 'method', 'window', 'station')]))
    summary_fields = _summary_fields()
    paired_fields = _paired_fields()
    effect_fields = _effect_fields()

    OUT.mkdir(parents=True, exist_ok=True)
    _write_csv(OUT / 'per_seed.csv',
               ['scenario', 'seed', 'method', 'window'] + list(all_metric_names),
               _per_seed_rows(metrics, all_metric_names, p0_metrics))
    _write_csv(OUT / 'stations.csv', station_fields, station_rows)
    _write_csv(OUT / 'diagnostics.csv',
               ['scenario', 'seed', 'method', 'window'] + list(DIAGNOSTIC_METRICS),
               diagnostics)
    s3_fields = list(dict.fromkeys(key for row in s3_rows for key in row))
    if not s3_fields:
        s3_fields = ['scenario', 'seed', 'method']
    _write_csv(OUT / 's3_single_sat.csv', s3_fields,
               _s3_single_sat_rows(s3_rows))
    _write_csv(OUT / 'validation.csv', val_fields, validation_csv)
    _write_csv(OUT / 'summary.csv', summary_fields, summary_csv)
    _write_csv(OUT / 'paired.csv', paired_fields, paired_csv)
    _write_csv(OUT / 'candidate_budget_ablation.csv', paired_fields, candidate_csv)
    _write_csv(OUT / 'effects.csv', effect_fields, effects_csv)

    print('phase11_metrics: verified %d experiment chunks and %d P0 chunks'
          % (len(records), len(P0_JOBS)))
    print('wrote per_seed/stations/diagnostics/s3_single_sat/validation/'
          'summary/paired/candidate_budget_ablation/effects to %s' % OUT)
    print('summary=%d paired=%d candidate=%d effects=%d stations=%d'
          % (len(summary_csv), len(paired_csv), len(candidate_csv),
             len(effects_csv), len(station_rows)))
    return 0


def _per_seed_rows(metrics, metric_names, p0_metrics=None):
    rows = []
    for scenario in SCENARIOS:
        for seed in SEEDS:
            for method in METHODS:
                for window, _, _ in WINDOWS[scenario]:
                    row = {'scenario': scenario, 'seed': seed,
                           'method': method, 'window': window}
                    base = metrics[(scenario, seed, method, window)]
                    for metric in metric_names:
                        row[metric] = base.get(metric)
                    rows.append(row)
    if p0_metrics:
        for scenario in P0_MATCH:
            for seed in SEEDS:
                for method in P0_MATCH[scenario]:
                    for window, _, _ in WINDOWS[scenario]:
                        row = {'scenario': scenario, 'seed': seed,
                               'method': method, 'window': window}
                        base = p0_metrics.get((scenario, seed, method, window), {})
                        for metric in metric_names:
                            row[metric] = base.get(metric)
                        rows.append(row)
    return rows


if __name__ == '__main__':
    sys.exit(main())
