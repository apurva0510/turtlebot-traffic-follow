import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location('ground_projection',
    Path(__file__).resolve().parents[1] / 'traffic_lane_follow' / 'ground_projection.py')
try:
    import numpy as np
    projection = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(projection)
    dependencies_available = True
except ImportError:
    dependencies_available = False


@unittest.skipUnless(dependencies_available, 'Requires NumPy and OpenCV')
class ProjectionTests(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros((180, 200), dtype=np.uint8)
        self.mask[:, 49:51] = 255
        self.mask[:, 150:152] = 255
        self.k = np.array([[100., 0, 100], [0, 100, 180], [0, 0, 1]])
        self.rotation = np.array([[0., -1, 0], [-1, 0, 0], [0, 0, -1]])

    def target(self, mask, width=1.0):
        return projection.lane_target(mask, self.k, np.zeros(5), np.array([0., 0, 1]),
                                       self.rotation, 0.6, width, 0.1, 2)

    def test_center_and_offset(self):
        self.assertTrue(np.allclose(self.target(self.mask), (0.6, 0, 0)))
        self.assertTrue(np.allclose(self.target(np.roll(self.mask, 10, axis=1)), (0.6, -0.1, 0)))

    def test_missing_ambiguous_and_wrong_width(self):
        missing = self.mask.copy()
        missing[:, 150:] = 0
        self.assertIsNone(self.target(missing))
        ambiguous = self.mask.copy()
        ambiguous[:, 99:101] = 255
        self.assertIsNone(self.target(ambiguous))
        self.assertIsNone(self.target(self.mask, width=0.5))
        self.assertIsNone(self.target(np.zeros_like(self.mask)))

    def fallback_target(self, mask, **options):
        return projection.lane_target(mask, self.k, np.zeros(5), np.array([0., 0, 1]),
            self.rotation, 0.6, 1.0, 0.1, 2, single_boundary_fallback=True, **options)

    def test_left_and_right_boundary_fallback(self):
        left = self.mask.copy()
        left[:, 150:] = 0
        right = self.mask.copy()
        right[:, :100] = 0
        for boundary in (left, right):
            self.assertTrue(np.allclose(self.fallback_target(boundary), (0.6, 0, 0)))
            shifted = np.roll(boundary, 10, axis=1)
            self.assertTrue(np.allclose(self.fallback_target(shifted), (0.6, -0.1, 0)))

    def test_auto_side_uses_recent_lane_center(self):
        boundary = np.zeros_like(self.mask)
        boundary[:, 80:82] = 255
        # A right boundary can appear left of the robot on a leftward curve.
        self.assertTrue(np.allclose(self.fallback_target(boundary,
            reference_center_y=0.7), (0.6, 0.7, 0)))

    def test_ambiguous_side_requires_hint(self):
        boundary = np.zeros_like(self.mask)
        boundary[:, 99:101] = 255
        self.assertIsNone(self.fallback_target(boundary))
        self.assertTrue(np.allclose(self.fallback_target(boundary,
            fallback_side='left'), (0.6, -0.5, 0)))
        self.assertTrue(np.allclose(self.fallback_target(boundary,
            fallback_side='right'), (0.6, 0.51, 0)))

    def test_two_boundaries_take_priority_and_invalid_width_stops(self):
        self.assertTrue(np.allclose(self.fallback_target(self.mask,
            fallback_side='right'), (0.6, 0, 0)))
        self.assertIsNone(projection.lane_target(self.mask, self.k, np.zeros(5),
            np.array([0., 0, 1]), self.rotation, 0.6, 0.5, 0.1, 2,
            single_boundary_fallback=True))

    def test_fallback_rejects_no_tape_extra_runs_and_short_boundary(self):
        self.assertIsNone(self.fallback_target(np.zeros_like(self.mask)))
        ambiguous = self.mask.copy()
        ambiguous[:, 99:101] = 255
        self.assertIsNone(self.fallback_target(ambiguous))
        short = self.mask.copy()
        short[:, 150:] = 0
        short[:150] = 0
        self.assertIsNone(self.fallback_target(short))

    def test_measured_height_matches_temporary_ground_plane_xy(self):
        tf_origin = np.array([-.032, .002, .246])
        corrected = projection.camera_origin_with_height(tf_origin, .160, 0.)
        self.assertTrue(np.allclose(corrected, [-.032, .002, .160]))
        self.assertEqual(tf_origin[2], .246)
        old, valid_old = projection.project_pixels([[130, 100]], self.k,
            np.zeros(5), tf_origin, self.rotation, .086)
        new, valid_new = projection.project_pixels([[130, 100]], self.k,
            np.zeros(5), corrected, self.rotation, 0.)
        self.assertTrue(valid_old.all() and valid_new.all())
        self.assertTrue(np.allclose(old[:, :2], new[:, :2]))
        self.assertAlmostEqual(new[0, 2], 0.)
        self.assertTrue(np.array_equal(
            projection.camera_origin_with_height(tf_origin, 0., 0.), tf_origin))
        for height in (-.1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                projection.camera_origin_with_height(tf_origin, height, 0.)

    def test_recovers_either_boundary_across_a_short_gap(self):
        forward = np.linspace(.43, .63, 12)
        left = np.column_stack((forward, np.full_like(forward, .5), np.zeros_like(forward)))
        right = left.copy()
        right[:, 1] *= -1
        for columns in (slice(49, 51), slice(150, 152)):
            with self.subTest(columns=columns):
                mask = np.zeros_like(self.mask)
                mask[80:111, columns] = 255
                confirmed, tracked = [], []
                args = (mask, self.k, np.zeros(5), np.array([0., 0, 1]),
                        self.rotation, .8, 1., .1, 0.)
                target = projection.trace_target(*args, [left, right], confirmed, tracked)
                self.assertTrue(np.allclose(target, (.8, 0., 0.), atol=.02))
                self.assertEqual(confirmed, [])
                self.assertEqual(tracked, [])
                self.assertIsNone(projection.trace_target(*args, [], [], []))
                same_side = left if columns.start == 49 else right
                self.assertIsNone(projection.trace_target(*args, [same_side, same_side], [], []))
                retreat = np.array([.15, 0., 0.])
                self.assertIsNone(projection.trace_target(
                    *args, [left - retreat, right - retreat], [], []))

    def test_no_extrapolation_or_backward_ray(self):
        short = self.mask.copy()
        short[:150] = 0
        self.assertIsNone(self.target(short))
        _, valid = projection.project_pixels([[100, 100]], self.k, np.zeros(5),
                                              np.array([0., 0, 1]), np.eye(3))
        self.assertFalse(valid.any())


if __name__ == '__main__':
    unittest.main()
