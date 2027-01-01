"""Ordered transition rules following Week 12 slides 24--28."""
from dataclasses import dataclass
from enum import Enum


class State(Enum):
    WAITING_FOR_DATA = 'WAITING_FOR_DATA'
    FOLLOW_LANE = 'FOLLOW_LANE'
    STOP_SIGN_WAIT = 'STOP_SIGN_WAIT'
    BLOCKED = 'BLOCKED'
    FAULT = 'FAULT'
    OVERRIDE = 'OVERRIDE'
    FINISHED = 'FINISHED'


@dataclass(frozen=True)
class World:
    ready: bool
    blocked: bool
    override: bool
    finish: bool
    stop_timer_active: bool
    recovered: bool
    time_in_state: float
    waiting_timeout: float


# None means any source state. The first matching rule wins.
# Guards only inspect the snapshot; one-time actions live in DrivingFSM.update.
RULES = [
    (State.FINISHED, lambda w: True, State.FINISHED, 'endpoint remains latched'),
    (None, lambda w: w.override, State.OVERRIDE, 'external stop requested'),
    (None, lambda w: w.ready and w.finish, State.FINISHED, 'finish sign reached'),
    (State.OVERRIDE, lambda w: True, State.WAITING_FOR_DATA, 'external stop released'),
    (State.FAULT, lambda w: w.ready and not w.blocked, State.WAITING_FOR_DATA, 'inputs recovered'),
    (State.FAULT, lambda w: True, State.FAULT, 'waiting for valid inputs'),
    (State.WAITING_FOR_DATA, lambda w: w.time_in_state >= w.waiting_timeout,
     State.FAULT, 'startup timeout'),
    (State.BLOCKED, lambda w: w.time_in_state >= w.waiting_timeout,
     State.FAULT, 'blocked timeout'),
    (State.WAITING_FOR_DATA, lambda w: not w.ready, State.WAITING_FOR_DATA, 'waiting for sensors'),
    (None, lambda w: not w.ready, State.BLOCKED, 'invalid or stale inputs'),
    (None, lambda w: w.stop_timer_active, State.STOP_SIGN_WAIT, 'stop-sign timer active'),
    (None, lambda w: w.blocked, State.BLOCKED, 'lane or obstacle blocks motion'),
    (State.WAITING_FOR_DATA, lambda w: not w.recovered,
     State.WAITING_FOR_DATA, 'startup recovery dwell'),
    (None, lambda w: not w.recovered, State.BLOCKED, 'recovery dwell'),
    (None, lambda w: True, State.FOLLOW_LANE, 'all driving guards satisfied'),
]


def step(state, world):
    for source, guard, destination, reason in RULES:
        if (source is None or source == state) and guard(world):
            return destination, reason
    return state, 'no matching rule'


class DrivingFSM:
    def __init__(self, stop_wait=3.0, recovery_wait=0.3, sign_rearm=2.0,
                 waiting_timeout=30.0):
        self.state = State.WAITING_FOR_DATA
        self.stop_wait = stop_wait
        self.recovery_wait = recovery_wait
        self.sign_rearm = sign_rearm
        self.waiting_timeout = waiting_timeout
        self.stop_until = None
        self.sign_armed = True
        self.clear_since = None
        self.absent_since = None
        self.entered = None
        self.reason = 'startup'

    def update(self, now, ready, blocked, sign_visible, near_sign, finish=False,
               override=False):
        if self.entered is None:
            self.entered = now
        if ready and near_sign and self.sign_armed and not override and self.state != State.FINISHED:
            self.sign_armed = False
            self.stop_until = now + self.stop_wait
        stop_active = self.stop_until is not None and now < self.stop_until
        if ready and not blocked and not stop_active and not override:
            if self.clear_since is None:
                self.clear_since = now
        else:
            self.clear_since = None
        recovered = self.clear_since is not None and now - self.clear_since >= self.recovery_wait
        world = World(ready, blocked, override, finish, stop_active, recovered,
                      now - self.entered, self.waiting_timeout)
        destination, self.reason = step(self.state, world)
        if destination != self.state:
            self.entered = now
            self.state = destination
        # Rearm after fresh sign-free observations while following the lane.
        if self.state == State.FOLLOW_LANE and not sign_visible:
            if self.absent_since is None:
                self.absent_since = now
            if now - self.absent_since >= self.sign_rearm:
                self.sign_armed = True
        else:
            self.absent_since = None
        return self.state
