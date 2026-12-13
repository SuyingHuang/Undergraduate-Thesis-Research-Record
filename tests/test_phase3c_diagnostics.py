"""Check Phase 3C agreement and frame boundaries with fixed expectations."""

from math import sqrt
import unittest


COMMON_WINDOWS = (
    ('full512', 0, 512), ('cold64', 0, 64), ('transition64', 64, 128),
    ('warm', 128, 512), ('second_half', 256, 512),
    ('block128_256', 128, 256), ('block256_384', 256, 384), ('block384_512', 384, 512),
    ('curve0', 0, 64), ('curve1', 64, 128), ('curve2', 128, 192), ('curve3', 192, 256),
    ('curve4', 256, 320), ('curve5', 320, 384), ('curve6', 384, 448), ('curve7', 448, 512),
)


class Phase3cDiagnosticsTest(unittest.TestCase):
    def test_agreement(self):
        from analysis.phase3c_diagnostics import agreement

        cases = (
            # Errors are -4, -1, 0, +1, +2. Both unit errors count toward within1.
            ('signed', [0, 1, 0, 3, 7], [4, 2, 0, 2, 5],
             dict(mae=8 / 5, rmse=sqrt(22 / 5), bias=-2 / 5, exact=1 / 5, within1=3 / 5)),
            ('all exact', [1, 4, 10], [1, 4, 10],
             dict(mae=0, rmse=0, bias=0, exact=1, within1=1)),
            ('zero capacity', [0, 0, 0], [0, 0, 0],
             dict(mae=0, rmse=0, bias=0, exact=1, within1=1)),
            ('opposite errors', [0, 10], [10, 0],
             dict(mae=10, rmse=10, bias=0, exact=0, within1=0)),
        )
        for case, predictions, reference, expected in cases:
            with self.subTest(case=case):
                result = agreement(predictions, reference)
                self.assertIsInstance(result, dict)
                self.assertEqual(result.keys(), expected.keys())
                for metric, value in expected.items():
                    self.assertAlmostEqual(result[metric], value, places=6, msg=metric)

    def test_windows(self):
        from analysis.phase3c_inputs import windows

        dynamic = {'B0': [], 'B1': [], 'B2': []}
        for index, middle in enumerate((64, 192, 320, 448)):
            name = f'cycle{index}'
            dynamic['B0'].extend(((name, middle - 64, middle + 64),
                                  (f'{name}_rise', middle - 64, middle),
                                  (f'{name}_fall', middle, middle + 64)))
        for index, (start, stop) in enumerate(((112, 144), (240, 272), (368, 400))):
            name = f'migration{index}'
            dynamic['B1'].extend(((f'{name}_pre16', start - 16, start), (name, start, stop),
                                  (f'{name}_post16', stop, stop + 16),
                                  (f'{name}_post32', stop, stop + 32)))
        bursts = ((16, 20), (80, 88), (144, 160), (208, 240),
                  (272, 304), (336, 352), (400, 408), (464, 468))
        for index, (start, stop) in enumerate(bursts):
            name = f'burst{index}'
            dynamic['B2'].extend(((f'{name}_pre8', start - 8, start), (name, start, stop),
                                  (f'{name}_post8', stop, stop + 8),
                                  (f'{name}_post16', stop, stop + 16)))

        for scenario in ('A0', 'A1', 'A2', 'A3', 'A4', 'B0', 'B1', 'B2'):
            with self.subTest(scenario=scenario):
                self.assertCountEqual(windows(scenario), (*COMMON_WINDOWS, *dynamic.get(scenario, ())))

    def test_boundary_uses_only_committed_updates(self):
        from analysis.phase3c_states import boundary

        # An update after a frame is first visible at the next boundary.
        for frame, expected in ((0, 0), (63, 0), (64, 64), (71, 64),
                                (72, 72), (511, 504), (512, 512)):
            with self.subTest(frame=frame):
                self.assertEqual(boundary(frame), expected)
