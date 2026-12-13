"""Summarize the sealed Phase 3A counterfactual CSV without replaying it.

The correlation table reports pairwise-complete Pearson coefficients, including
an all-bin row set for each scope. Array positions are separate features. The
small-sample note flags fewer than 30 observations or fewer than 30 non-ties.
"""

from bisect import bisect_right
from collections import defaultdict
import csv
from dataclasses import dataclass
from itertools import chain, product
import json
from math import fsum, isclose, isfinite
from statistics import StatisticsError, correlation, median
from sys import intern

from analysis.phase3a_inputs import OUT, SCENARIOS, binding


SAMPLE_FRAMES = range(7, 512, 8)
BINDINGS = {replicate: binding(replicate) for replicate in range(10)}
TOL = 1e-12
SMALL_SAMPLE = 30
EDGES = ('1', '1.15', '1.30', '1.40', '1.50', '1.60', '1.75', '2.00', '2.50', 'inf')
LOWER_EDGES = tuple(map(float, EDGES[:-1]))
ZERO_BIN = 'zero_denominator'
BINS = tuple(f'[{low},{high})' for low, high in zip(EDGES, EDGES[1:])) + (ZERO_BIN,)
STATIONS = range(3)
REQUIRED = set('''scenario replicate_id model_seed frame state_hash gate_enabled
    rolling_ratio current_ratio off_score on_score delta_j first_delta_j off_gain on_gain
    off_used on_used mother_exact same_action winner gate_correct regret load_unique
    off_bs0 on_bs0 off_bs1 on_bs1 off_bs2 on_bs2 off_mask on_mask'''.split())

SCALARS = tuple('''rolling_ratio current_ratio gate_enabled load_unique forecast_total_leo
    forecast_optional_k eligible_optional_users forced_sat_users prediction_error_history_length
    historical_median_bias topk_load_mask_hamming load_priority_station'''.split())
LISTS = tuple('''previous_prediction_errors ranked_optional_flat_indices ranked_optional_stations
    topk_mask load_mask'''.split())
STATION_FIELDS = tuple('''workload_bits nominal_user_workload_mbit demand_bits rolling_demand_bits
    demand_change_rate physical_bs_backlog_bits energy_virtual_queue_j sat_backlog_bits
    optional_users eligible_sat_users forced_sat_users ranked_optional_users topk_optional_users
    load_optional_users load_pressure_bits'''.split()) + tuple(
    f'{signal}_{stat}' for signal in ('bs_rate_bps', 'sat_rate_bps', 'prop_delay_s')
    for stat in ('min', 'mean', 'max', 'std')
)
SCALARS += tuple(f'bs{station}_{field}' for station in STATIONS for field in STATION_FIELDS)
PREDECISION_FIELDS = tuple('''workload_bits local_mask eligible_sat_mask optional_sat_mask
    forced_sat_mask Q_bs_bits Q_sat_bits E_bs_j T_bs_left_prev_s L_bs_left_prev_bits
    old_bs_backlog_age old_bs_previous_shares sat_ledger_bits R_bs_bps R_sat_bps T_prop_s
    actor_input station_order priority_add_by_bs priority_drop_by_bs committed_leo_users_by_bs
    optional_leo_pressure past_station_demand_bits'''.split())


@dataclass(frozen=True)
class Sample:
    bin: str
    delta_j: float
    regret: float
    winner: str
    gate_correct: int | None
    same_action: int
    load_unique: int
    station_changes: tuple[int, ...]
    evaluations: int
    seconds: float | None
    features: dict[str, float]


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _number(value):
    number = float(value)
    if not isfinite(number):
        raise ValueError(f'non-finite number {value!r}')
    return number


def _flag(row, field):
    _require(row[field] in ('0', '1'), f'{field} must be 0 or 1')
    return int(row[field])


def _bin(value):
    if value == '':
        return ZERO_BIN
    ratio = _number(value)
    _require(ratio >= LOWER_EDGES[0], f'rolling_ratio below 1: {ratio}')
    return BINS[bisect_right(LOWER_EDGES, ratio) - 1]


def _expand(features, name, value):
    if isinstance(value, list):
        for index, item in enumerate(value):
            _expand(features, f'{name}[{index}]', item)
    elif isinstance(value, (int, float)):
        features[intern(name)] = _number(value)


def _features(row, load_unique):
    features = {field: _number(row[field]) for field in SCALARS if row.get(field, '') != ''}
    # The ON decoder determines uniqueness by mask deduplication before scoring.
    features['load_duplicate'] = float(1 - load_unique)
    for field in LISTS:
        if row.get(field):
            _expand(features, field, json.loads(row[field]))
    if row.get('predecision_features'):
        state = json.loads(row['predecision_features'])
        _require(isinstance(state, dict), 'predecision_features must be a JSON object')
        for field in PREDECISION_FIELDS:
            _expand(features, f'predecision_features.{field}', state.get(field))
    return features


def _sample(row):
    _require(row['mother_exact'] == '1', 'mother replay differs')
    _require(row['off_mask'].strip() and row['on_mask'].strip(), 'missing branch mask')
    gate = _flag(row, 'gate_enabled')
    off, on = (_number(row[f'{branch}_score']) for branch in ('off', 'on'))
    delta = _number(row['delta_j'])
    _require(isclose(delta, off - on, rel_tol=TOL, abs_tol=TOL), 'delta_j differs from OFF minus ON')
    winner = 'TIE' if abs(delta) <= TOL else ('ON' if delta > 0 else 'OFF')
    correct = None if winner == 'TIE' else int(winner == ('ON' if gate else 'OFF'))
    _require(row['winner'] == winner and row['gate_correct'] == ('' if correct is None else str(correct)),
             'winner or gate_correct disagrees with delta_j and gate_enabled')
    regret = (on if gate else off) - min(off, on)
    _require(isclose(_number(row['regret']), regret, rel_tol=TOL, abs_tol=TOL),
             'regret differs from the selected score minus the minimum score')

    changes = []
    for station in STATIONS:
        off_count, on_count = (int(row[f'{branch}_bs{station}']) for branch in ('off', 'on'))
        _require(0 <= off_count <= 10 and 0 <= on_count <= 10, 'invalid station user count')
        changes.append(on_count - off_count)
    evaluations = int(row['off_used']) + int(row['on_used'])
    if 'analysis_evaluations' in row:
        _require(int(row['analysis_evaluations']) == evaluations, 'analysis_evaluations differs from branch totals')
    seconds = _number(row['analysis_seconds']) if row.get('analysis_seconds') else None
    load_unique = _flag(row, 'load_unique')
    return Sample(_bin(row['rolling_ratio']), delta, regret, winner, correct,
                  _flag(row, 'same_action'), load_unique, tuple(changes), evaluations,
                  seconds, _features(row, load_unique))


def _read(path):
    expected = set(product(SCENARIOS, BINDINGS, SAMPLE_FRAMES))
    _require(len(expected) == 5120, 'invalid Phase 3A sample inventory')
    rows = {}
    with path.open(newline='', encoding='utf-8') as stream:
        reader = csv.DictReader(stream, strict=True)
        header = reader.fieldnames or []
        missing = REQUIRED.difference(header)
        _require(not missing, f'{path.name}: missing columns {sorted(missing)}')
        _require(len(set(header)) == len(header), f'{path.name}: duplicate column names')
        for row in reader:
            try:
                _require(None not in row and None not in row.values(), 'row width differs from header')
                key = row['scenario'], int(row['replicate_id']), int(row['frame'])
                _require(key in expected and key not in rows, f'unexpected or duplicate sample {key}')
                for field, value in BINDINGS[key[1]].items():
                    if field in row:
                        _require(int(row[field]) == value, f'{field} differs from the binding for {key}')
                for field, value in (('protocol_scenario', 'S1'), ('method', 'Gated_DropDuplicate')):
                    _require(row.get(field, value) == value, f'{field} differs for {key}')
                _require(row['state_hash'].strip(), 'empty state_hash')
                rows[key] = _sample(row)
            except ValueError as error:
                raise ValueError(f'{path.name}:{reader.line_num}: {error}') from error
    missing = expected.difference(rows)
    _require(not missing, f'{path.name}: {len(missing)} missing samples, first: {min(missing, default=None)}')
    names = set(SCALARS).intersection(header) | {name for row in rows.values() for name in row.features}
    return rows, sorted(names)


def _groups(rows):
    pooled, scenarios, replicates = defaultdict(list), defaultdict(list), defaultdict(list)
    for (scenario, replicate, _), sample in sorted(rows.items()):
        pooled[sample.bin].append(sample)
        scenarios[scenario, sample.bin].append(sample)
        replicates[replicate, sample.bin].append(sample)
    blank_binding = dict.fromkeys(BINDINGS[0])
    yield dict(scope='all', scenario=None, **blank_binding), pooled
    for scenario in SCENARIOS:
        yield dict(scope='scenario', scenario=scenario, **blank_binding), {
            bin_name: scenarios[scenario, bin_name] for bin_name in BINS
        }
    for replicate, identity in BINDINGS.items():
        yield dict(scope='replicate', scenario=None, **identity), {
            bin_name: replicates[replicate, bin_name] for bin_name in BINS
        }


def _rate(numerator, denominator):
    return numerator / denominator if denominator else None


def _summary(bin_name, rows, group):
    count = len(rows)
    on = sum(row.winner == 'ON' for row in rows)
    off = sum(row.winner == 'OFF' for row in rows)
    non_ties = on + off
    total_regret = fsum(row.regret for row in rows)
    seconds = [row.seconds for row in rows if row.seconds is not None]
    notes = [f'{label}<{SMALL_SAMPLE}' for label, size in (('count', count), ('non_ties', non_ties))
             if size < SMALL_SAMPLE]
    return dict(
        bin=bin_name, count=count, non_ties=non_ties,
        on_better_rate=_rate(on, non_ties), off_better_rate=_rate(off, non_ties),
        ties=count - non_ties, same_action_rate=_rate(sum(row.same_action for row in rows), count),
        mean_delta_j=_rate(fsum(row.delta_j for row in rows), count),
        median_delta_j=median(row.delta_j for row in rows) if count else None,
        gate_accuracy=_rate(sum(row.gate_correct for row in rows if row.gate_correct is not None), non_ties),
        mean_regret=_rate(total_regret, count), total_regret=total_regret,
        **{f'mean_on_minus_off_bs{station}': _rate(sum(row.station_changes[station] for row in rows), count)
           for station in STATIONS},
        load_unique_rate=_rate(sum(row.load_unique for row in rows), count),
        small_sample_note=', '.join(notes),
        total_analysis_seconds=fsum(seconds) if count and len(seconds) == count else None,
        total_analysis_evaluations=sum(row.evaluations for row in rows), **group,
    )


def _pearson(feature, outcome):
    if all(value == feature[0] for value in feature) or all(value == outcome[0] for value in outcome):
        return None
    try:
        return correlation(feature, outcome)
    except StatisticsError:
        return None


def _correlations(bin_name, rows, group, names):
    pairs = defaultdict(list)
    for row in rows:
        for name, value in row.features.items():
            pairs[name].append((value, row.delta_j))
    for name in names:
        observed = pairs.get(name, ())
        signed = absolute = None
        if len(observed) >= 2:
            values, deltas = zip(*observed)
            signed = _pearson(values, deltas)
            absolute = _pearson(values, tuple(map(abs, deltas)))
        yield dict(bin=bin_name, **group, feature=name, n_pairs=len(observed),
                   pearson_delta_j=signed, pearson_abs_delta_j=absolute)


def _correlation_rows(groups, names):
    for group, bins in groups:
        for name in BINS:
            yield from _correlations(name, bins[name], group, names)
        yield from _correlations('all', chain.from_iterable(bins[name] for name in BINS), group, names)


def _write(path, rows):
    rows = iter(rows)
    first = next(rows)
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(first), lineterminator='\n')
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)


def main():
    rows, names = _read(OUT / 'counterfactual_states.csv')
    groups = list(_groups(rows))
    _write(OUT / 'candidate_value_summary.csv', (
        _summary(name, bins[name], group) for group, bins in groups for name in BINS
    ))
    _write(OUT / 'candidate_value_correlations.csv', _correlation_rows(groups, names))


if __name__ == '__main__':
    main()
