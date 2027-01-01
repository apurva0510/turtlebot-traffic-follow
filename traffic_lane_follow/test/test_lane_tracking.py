import unittest

try:
    import numpy as np
    from traffic_lane_follow.lane_tracking import LaneTracker, match_target_bearing, tape_chains
    dependencies_available = True
except ImportError:
    dependencies_available = False


@unittest.skipUnless(dependencies_available, 'Requires NumPy and OpenCV')
class LaneTrackingTests(unittest.TestCase):
    def setUp(self):
        self.k = np.array([[100., 0., 100.], [0., 100., 180.], [0., 0., 1.]])
        self.rotation = np.array([[0., -1., 0.], [-1., 0., 0.], [0., 0., -1.]])
        self.pose = (np.eye(3), np.zeros(3))
        self.left = np.zeros((180, 200), np.uint8)
        self.left[:, 64:67] = 255
        self.right = np.fliplr(self.left).copy()

    def estimate(self, tracker, mask, stamp, pose):
        return tracker.estimate(mask, self.k, np.zeros(5), np.array([0., 0., 1.]),
                                self.rotation, 0., stamp, pose, .75, .7, .15, 2)

    def test_single_stripe_dropout_keeps_center_for_either_side(self):
        for stripe in (self.left, self.right):
            tracker = LaneTracker()
            pair = self.estimate(tracker, self.left | self.right, 0, self.pose)
            point = self.estimate(tracker, stripe, 100_000_000, self.pose)
            self.assertIsNotNone(pair)
            self.assertIsNotNone(point)
            self.assertAlmostEqual(point[1], pair[1], delta=.02)

    def test_empty_view_cannot_refresh_boundary_history(self):
        tracker = LaneTracker()
        self.estimate(tracker, self.left | self.right, 0, self.pose)
        point = self.estimate(tracker, np.zeros_like(self.left), 1_000_000_000, self.pose)
        self.assertIsNone(point)
        self.assertEqual(tracker.last_target[0], 0)
        self.assertEqual([entry[0] for entry in tracker.boundaries], [0, 0])

    def test_single_stripe_without_odometry_cannot_steer(self):
        self.assertIsNone(self.estimate(LaneTracker(), self.left, 0, None))

    def test_fresh_bearing_tracks_a_stripe_that_ends_short_of_sixty_cm(self):
        x = np.linspace(.41, .59, 12)
        stripe = np.column_stack((x, np.full_like(x, .35), np.zeros_like(x)))
        target = match_target_bearing([(stripe, stripe)], (.6, 0., 0.), .7)
        self.assertEqual(target, (.59, 0., 0.))
        self.assertIsNone(match_target_bearing([(stripe, stripe)] * 2, (.6, 0., 0.), .7))

    def test_startup_does_not_assign_a_stripe_near_the_robot_footprint(self):
        # A stripe around 17 cm from the robot center cannot be used to
        # establish that a robot with an 18 cm half-width is inside the lane.
        close_stripe = np.zeros_like(self.left)
        close_stripe[:, 82:85] = 255
        tracker = LaneTracker()
        self.assertIsNone(self.estimate(tracker, close_stripe, 0, self.pose))
        self.assertIsNone(tracker.last_target)
        self.assertEqual(tracker.boundaries, [None, None])

    def test_separate_strips_are_not_combined_across_rows(self):
        fragmented = self.left.copy()
        fragmented[110:114] = 0
        chains = tape_chains(fragmented | self.right, 2)
        self.assertGreaterEqual(len(chains), 2)
        for chain in chains:
            self.assertLess(np.ptp(chain[:, 1]), 3)
