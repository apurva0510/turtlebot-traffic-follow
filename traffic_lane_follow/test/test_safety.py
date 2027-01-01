from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    import numpy as np
    from traffic_lane_follow.safety import corridor_obstacle
    available = True
except ImportError:
    available = False


@unittest.skipUnless(available, 'Requires NumPy')
class CorridorTests(unittest.TestCase):
    def check(self, ranges, origin=None, rotation=None, maximum=8.0):
        return corridor_obstacle(ranges, -0.2, 0.1, 0.05, maximum,
            np.eye(3) if rotation is None else rotation,
            np.zeros(3) if origin is None else origin, 0.75, 0.23)

    def test_obstacle_and_clearance(self):
        self.assertTrue(self.check([float('inf'), float('inf'), 0.7, float('inf'), float('inf')]))
        self.assertFalse(self.check([float('inf')] * 5))
        self.assertFalse(self.check([1.0] * 5))

    def test_invalid_forward_data(self):
        for value in (float('nan'), float('-inf'), 0.0, 9.0):
            self.assertFalse(self.check([1.0, 1.0, value, 1.0, 1.0]))
            self.assertIsNone(self.check([1.0, value, value, value, 1.0]))
        self.assertIsNone(self.check([float('inf')] * 5, maximum=0.5))
        self.assertIsNone(self.check([]))

    def test_sparse_invalid_returns_do_not_hide_box(self):
        ranges = [float('inf')] * 21
        ranges[0] = 25.0
        def evaluate():
            return corridor_obstacle(ranges, -1.0, 0.1, 0.15, 12.0,
                np.eye(3), np.zeros(3), 0.75, 0.23, corridor_start=0.18)
        self.assertFalse(evaluate())
        ranges[10] = 25.0
        self.assertFalse(evaluate())
        ranges[5:16] = [25.0] * 11
        self.assertIsNone(evaluate())
        ranges[11] = 0.4
        self.assertTrue(evaluate())

    def test_lidar_mount_translation_and_rotation(self):
        self.assertFalse(self.check([0.7] * 5, origin=np.array([0.2, 0., 0.])))
        rotated = np.diag([-1., -1., 1.])
        self.assertIsNone(self.check([0.7] * 5, rotation=rotated))


if __name__ == '__main__':
    unittest.main()
