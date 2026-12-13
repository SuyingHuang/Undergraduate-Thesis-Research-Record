"""Check Phase 3D effects, exact p-values, and exposure with synthetic inputs."""

from itertools import combinations
import unittest


def _enumerated_signflip(values):
    total = sum(values)
    extreme = sum(
        abs(total - 2 * sum(flipped)) >= abs(total)
        for size in range(len(values) + 1)
        for flipped in combinations(values, size)
    )
    return extreme / (2 ** len(values))


def _teacher_frame(frame, valid, scores, *, accepted=(), cache_hits=()):
    """Build a teacher ledger from prescribed flip scores and outcomes."""
    plan = [(i, j) for i, eligible in enumerate(valid) for j in eligible]
    initial = [[int(j in eligible) for j in range(10)] for eligible in valid]
    incumbent, incumbent_score = initial, 10
    attempts, remaining = [], 15  # One evaluation was spent on the initial mask.
    for index, score in enumerate(scores):
        i, j = plan[index % len(plan)]
        candidate = [bits.copy() for bits in incumbent]
        candidate[i][j] ^= 1
        cache_hit = index in cache_hits
        scored = score is not None and not cache_hit
        improved = index in accepted
        remaining -= scored
        attempts.append(dict(i=i, j=j, before=incumbent, b=candidate,
                             incumbent_score=incumbent_score, score=score,
                             accepted=improved, cache_hit=cache_hit, scored=scored,
                             remaining=remaining))
        if improved:
            incumbent, incumbent_score = candidate, score

    teacher = dict(station_order=[0, 1, 2], valid=valid, offsets=[0, 0, 0],
                   plan=plan, attempts=attempts)
    return dict(frame=frame, scenario='A0', method='C_trueDPP_b16', replicate_id=0,
                window='warm', search_record=dict(teacher=teacher, initial_b=initial,
                                                  initial_G1=10, used=16 - remaining),
                action=dict(b=incumbent, l=[[1 - bit for bit in bits] for bits in initial]),
                active_score=incumbent_score,
                workload_bits=[[1e6] * 10 for _ in valid],
                task_delay_exact_s=[[None] * 10 for _ in valid], task_delay_resolutions=[],
                leo_users_by_bs=[0, 0, 0])


class Phase3dStatisticsTest(unittest.TestCase):
    def test_teacher_factorial_effects(self):
        from analysis.phase3d_statistics import teacher_effects

        # Rotation lowers the block value by 3 and raises the interleaved value by 5.
        self.assertEqual(teacher_effects((12, 9, 20, 25)),
                         dict(interleave=12, rotate=1, interaction=8))
        self.assertEqual(teacher_effects((9, 12, 25, 20)),
                         dict(interleave=12, rotate=-1, interaction=-8))

    def test_neural_factorial_effects(self):
        from analysis.phase3d_statistics import neural_effects

        # Each level is ordered Global, Uniform, Pressure, Station.
        k0, k4 = (40, 43, 35, 45), (50, 44, 49, 47)
        allocation = dict(uniform_global=-1.5, pressure_global=-3, station_global=1,
                          station_uniform=2.5, station_pressure=4)
        interactions = dict(k4_uniform_global=-9, k4_pressure_global=4, k4_station_global=-8,
                            k4_station_uniform=1, k4_station_pressure=-12)
        self.assertEqual(neural_effects(k0 + k4), dict(k4=6.75, **allocation, **interactions))
        self.assertEqual(neural_effects(k4 + k0),
                         dict(k4=-6.75, **allocation,
                              **{key: -value for key, value in interactions.items()}))

    def test_signflip_matches_independent_two_sided_enumeration(self):
        from analysis.phase3d_statistics import signflip

        samples = ((5, -2, 0, 3, -1), (9, -4, 2, 0, 1, -3, 5, 0, -2, 4))
        for mixed in samples:
            size = len(mixed)
            for values in (mixed, tuple(-v for v in mixed), (1, -1) + (0,) * (size - 2),
                           (0,) * size, (1,) * size):
                with self.subTest(values=values):
                    self.assertEqual(signflip(values), _enumerated_signflip(values))
            self.assertEqual(signflip((1,) * size), 2 / (2 ** size))

    def test_holm_preserves_order_and_adjusts_ties_monotonically(self):
        from analysis.phase3d_statistics import holm

        samples = (
            ((0.50, 0.02, 0.01, 0.03, 0.02), (0.50, 0.08, 0.05, 0.08, 0.08)),
            ((0.60, 0.24, 0.01, 0.24, 0.55), (1.00, 0.96, 0.05, 0.96, 1.00)),
        )
        for values, expected in samples:
            with self.subTest(values=values):
                actual = holm(values)
                self.assertIsInstance(actual, list)
                self.assertEqual(len(actual), len(expected))
                for adjusted, target in zip(actual, expected):
                    self.assertAlmostEqual(adjusted, target)


class Phase3dExposureTest(unittest.TestCase):
    def setUp(self):
        self.rows = [
            # A second pass rescores two users and revisits an already scored action.
            _teacher_frame(0, [[0], [0], [0]], (9, 11, 8, 12, 13, 9),
                           accepted=(0, 2), cache_hits=(5,)),
            # The initial action and 15 fresh flips exhaust the budget before station 2.
            _teacher_frame(1, [list(range(10)), list(range(6)), [0]], (11,) * 15 + (None,)),
            _teacher_frame(2, [[], [], []], ()),
        ]

    def test_visit_rows_preserve_actual_attempts_and_frame_metadata(self):
        from analysis.phase3d_exposure import visit_rows

        visits = list(visit_rows(self.rows))
        self.assertEqual([row['frame'] for row in visits], [0, 1, 2])
        for source, visit in zip(self.rows, visits):
            with self.subTest(frame=source['frame']):
                for key, expected in source['search_record']['teacher'].items():
                    self.assertEqual(visit[key], expected)
                self.assertTrue({'scenario', 'method', 'replicate_id', 'window'}.isdisjoint(visit))

    def test_summary_uses_fresh_flip_counts_and_unique_user_visits(self):
        from analysis.phase3d_exposure import summarize

        overall, station_rows, user_rows = summarize(self.rows, 0, 2)
        self.assertAlmostEqual(overall['exposure_gap'], 0.5)
        self.assertAlmostEqual(overall['visit_jain'], 54 / 79)
        self.assertAlmostEqual(overall['accept_jain'], 2 / 3)
        self.assertAlmostEqual(overall['acceptance_rate'], 2 / 20)
        self.assertEqual(tuple(overall[f'coverage{i}'] for i in range(3)), (1, 6 / 7, 0.5))

        stations = {row['station']: row for row in station_rows}
        self.assertEqual(len(station_rows), 3)
        self.assertEqual(set(stations), {0, 1, 2})
        fields = ('n', 'v', 'a', 'coverage', 'mean_scored', 'attempt_rate', 'miss_rate',
                  'mean_first_position')
        expected = ((11, 11, 1, 1, 6, 1, 0, 2), (7, 6, 0, 6 / 7, 3.5, 1, 0, 7.5),
                    (2, 1, 1, 0.5, 0.5, 0.5, 0.5, 4))
        for i, values in enumerate(expected):
            with self.subTest(station=i):
                self.assertEqual(tuple(stations[i][key] for key in fields), values)

        users = {(row['station'], row['user']): row for row in user_rows}
        self.assertEqual(len(user_rows), 30)
        self.assertEqual(set(users), {(i, j) for i in range(3) for j in range(10)})
        fields = ('eligible_frames', 'attempts', 'visits', 'accepts', 'coverage')
        expected = {(0, 0): (2, 3, 2, 1, 1), (1, 5): (1, 1, 0, 0, 0),
                    (2, 0): (2, 2, 1, 1, 0.5), (2, 9): (0, 0, 0, 0, None)}
        for identity, values in expected.items():
            with self.subTest(user=identity):
                self.assertEqual(tuple(users[identity][key] for key in fields), values)

    def test_window_boundaries_and_undefined_denominators(self):
        from analysis.phase3d_exposure import summarize

        balanced, _, _ = summarize(self.rows, 0, 1)
        self.assertEqual(balanced['visit_jain'], 1)
        self.assertEqual(balanced['exposure_gap'], 0)

        no_accepts, stations, _ = summarize(self.rows, 1, 2)
        missed = next(row for row in stations if row['station'] == 2)
        self.assertEqual(missed['coverage'], 0)
        self.assertEqual(missed['miss_rate'], 1)
        self.assertIsNone(missed['mean_first_position'])
        self.assertEqual(no_accepts['acceptance_rate'], 0)
        self.assertIsNone(no_accepts['accept_jain'])

        for start, stop in ((2, 3), (1, 1)):
            with self.subTest(start=start, stop=stop):
                overall, stations, users = summarize(self.rows, start, stop)
                for key in ('coverage0', 'coverage1', 'coverage2', 'exposure_gap', 'visit_jain',
                            'accept_jain', 'acceptance_rate'):
                    self.assertIsNone(overall[key], key)
                frame_rate = 0 if start < stop else None
                for station in stations:
                    self.assertIsNone(station['coverage'])
                    self.assertIsNone(station['mean_first_position'])
                    for key in ('mean_scored', 'attempt_rate', 'miss_rate'):
                        self.assertEqual(station[key], frame_rate, key)
                self.assertTrue(all(row['coverage'] is None for row in users))


if __name__ == '__main__':
    unittest.main()
