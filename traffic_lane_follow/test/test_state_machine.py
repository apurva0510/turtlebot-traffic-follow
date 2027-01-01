"""Transition and scenario tests based on Week 12 slide 27."""
import itertools
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from traffic_lane_follow.state_machine import DrivingFSM, State, World, RULES, step


class StateMachineTests(unittest.TestCase):
    def test_startup_and_recovery_dwell(self):
        fsm = DrivingFSM()
        self.assertEqual(fsm.update(0, False, True, False, False), State.WAITING_FOR_DATA)
        self.assertEqual(fsm.update(1, True, False, False, False), State.WAITING_FOR_DATA)
        self.assertEqual(fsm.update(1.31, True, False, False, False), State.FOLLOW_LANE)
        self.assertEqual(fsm.update(2, True, True, False, False), State.BLOCKED)
        self.assertEqual(fsm.update(3, True, False, False, False), State.BLOCKED)
        self.assertEqual(fsm.update(3.31, True, False, False, False), State.FOLLOW_LANE)

    def test_stop_sign_timer_and_obstacle_overlap(self):
        fsm = DrivingFSM(recovery_wait=0)
        fsm.update(0, True, False, False, False)
        self.assertEqual(fsm.update(1, True, False, True, True), State.STOP_SIGN_WAIT)
        self.assertEqual(fsm.update(3.99, True, True, True, True), State.STOP_SIGN_WAIT)
        self.assertEqual(fsm.update(4, True, True, True, True), State.BLOCKED)
        self.assertEqual(fsm.update(5, True, False, True, True), State.FOLLOW_LANE)
        self.assertEqual(fsm.update(6, True, False, True, True), State.FOLLOW_LANE)

    def test_sensor_loss_does_not_erase_stop_timer(self):
        fsm = DrivingFSM(recovery_wait=0)
        fsm.update(0, True, False, True, True)
        self.assertEqual(fsm.update(1, False, True, False, False), State.BLOCKED)
        self.assertEqual(fsm.update(2, True, False, True, True), State.STOP_SIGN_WAIT)
        self.assertEqual(fsm.update(3, True, False, True, True), State.FOLLOW_LANE)

    def test_rearm_needs_fresh_absence_while_driving(self):
        fsm = DrivingFSM(stop_wait=0, recovery_wait=0)
        fsm.update(0, True, False, True, True)
        self.assertFalse(fsm.sign_armed)
        fsm.update(1, True, False, False, False)
        fsm.update(2, False, True, False, False)
        fsm.update(3, True, False, False, False)
        fsm.update(4.99, True, False, False, False)
        self.assertFalse(fsm.sign_armed)
        fsm.update(5, True, False, False, False)
        self.assertTrue(fsm.sign_armed)

    def test_timeout_fault_and_recovery(self):
        fsm = DrivingFSM(recovery_wait=0)
        fsm.update(0, False, True, False, False)
        self.assertEqual(fsm.update(30, False, True, False, False), State.FAULT)
        self.assertEqual(fsm.update(31, True, False, False, False), State.WAITING_FOR_DATA)
        self.assertEqual(fsm.update(32, True, False, False, False), State.FOLLOW_LANE)
        fsm.update(33, True, True, False, False)
        self.assertEqual(fsm.update(63, True, True, False, False), State.FAULT)

    def test_override_and_terminal_finish(self):
        fsm = DrivingFSM(recovery_wait=0)
        fsm.update(0, True, False, False, False)
        self.assertEqual(fsm.update(1, True, False, False, False, override=True), State.OVERRIDE)
        self.assertEqual(fsm.update(2, True, False, False, False), State.WAITING_FOR_DATA)
        self.assertEqual(fsm.update(3, True, False, False, False, finish=True), State.FINISHED)
        self.assertEqual(fsm.update(4, False, True, False, False, override=True), State.FINISHED)

    def test_every_ordered_rule_can_win(self):
        exercised = set()
        for state in State:
            for flags in itertools.product((False, True), repeat=6):
                for age in (0.0, 30.0):
                    world = World(*flags, age, 30.0)
                    for index, (source, guard, destination, reason) in enumerate(RULES):
                        if (source is None or source == state) and guard(world):
                            exercised.add(index)
                            self.assertEqual(step(state, world), (destination, reason))
                            break
        self.assertEqual(exercised, set(range(len(RULES))))


if __name__ == '__main__':
    unittest.main()
