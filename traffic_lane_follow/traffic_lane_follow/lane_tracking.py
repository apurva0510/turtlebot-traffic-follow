"""Keep tape identities in odometry and choose one ground target per frame."""

from dataclasses import dataclass

import numpy as np

from .ground_projection import lane_target, project_pixels, trace_target


@dataclass
class TapeFrame:
    mask: np.ndarray
    intrinsics: np.ndarray
    distortion: np.ndarray
    origin: np.ndarray
    rotation: np.ndarray
    ground_z: float

    def project(self, pixels):
        points, valid = project_pixels(pixels, self.intrinsics, self.distortion,
                                       self.origin, self.rotation, self.ground_z)
        return points[valid]


def tape_chains(mask, min_width):
    """Link nearby tape runs while keeping separate stripes separate."""
    chains = []
    for row in range(mask.shape[0] - 1, mask.shape[0] // 3 - 1, -1):
        columns = np.flatnonzero(mask[row])
        runs = [run for run in np.split(columns, np.flatnonzero(np.diff(columns) > 1) + 1)
                if min_width <= len(run) <= mask.shape[1] // 3]
        assignments = []
        for index, chain in enumerate(chains):
            old_row, left, right = chain[-1]
            gap = old_row - row
            if gap > 4:
                continue
            for run_index, run in enumerate(runs):
                shift = abs((run[0] + run[-1] - left - right) / 2)
                if shift <= 9 + 1.5 * (gap - 1):
                    assignments.append((shift + gap, index, run_index))
        used_chains, used_runs = set(), set()
        for _, index, run_index in sorted(assignments):
            if index in used_chains or run_index in used_runs:
                continue
            run = runs[run_index]
            chains[index].append((row, run[0], run[-1]))
            used_chains.add(index)
            used_runs.add(run_index)
        for index, run in enumerate(runs):
            if index not in used_runs:
                chains.append([(row, run[0], run[-1])])
    return [np.asarray(chain) for chain in chains if len(chain) >= 5]


def ordered(points):
    return points[np.argsort(points[:, 0])]


def target_on_edge(trace, lookahead, side, width, minimum=.6, maximum=1.3):
    low = max(minimum, trace[0, 0])
    high = min(maximum, trace[-1, 0])
    if low > high:
        return None
    x = float(np.clip(lookahead, low, high))
    y = np.interp(x, trace[:, 0], trace[:, 1])
    return x, float(y + (-width / 2 if side == 0 else width / 2)), float(trace[0, 2])


def best_match(matches, margin):
    if not matches:
        return None
    cost, index, side, target, trace = min(matches, key=lambda item: item[0])
    if any((i != index or s != side) and error - cost < margin
           for error, i, s, _, _ in matches):
        return None
    return target, (side, trace)


def track_stripe(traces, memory, lookahead, width):
    matches = []
    for index, sides in enumerate(traces):
        for side, (trace, edge) in enumerate(zip(sides, memory)):
            if edge is None or len(trace) < 5:
                continue
            edge = ordered(edge)
            shared = trace[(trace[:, 0] >= edge[0, 0]) & (trace[:, 0] <= edge[-1, 0])]
            if len(shared) < 4 or np.ptp(shared[:, 0]) < .055:
                continue
            expected = np.interp(shared[:, 0], edge[:, 0], edge[:, 1])
            cost = np.quantile(np.abs(expected - shared[:, 1]), .65)
            target = target_on_edge(trace, lookahead, side, width)
            if target is not None and cost <= .17:
                matches.append((cost, index, side, target, trace))
    return best_match(matches, .07)


def match_target_bearing(traces, expected, width):
    options = []
    for sides in traces:
        for side, trace in enumerate(sides):
            if len(trace) < 5:
                continue
            # A fresh, unique bearing match can use the near end of the
            # visible stripe when a bend clips it below the usual 0.60 m.
            target = target_on_edge(trace, expected[0], side, width, minimum=.55, maximum=1.4)
            if target is not None:
                error = abs(np.arctan2(target[1], target[0]) - np.arctan2(expected[1], expected[0]))
                if error < .10:
                    options.append(target)
    return options[0] if len(options) == 1 else None


def startup_target(center_traces, lookahead, width):
    """Use a single near-straight stripe only if the robot can be inside the lane."""
    candidates = []
    for trace in center_traces:
        trace = trace[(trace[:, 0] >= .40) & (trace[:, 0] <= 1.30)]
        if len(trace) < 9 or trace[0, 0] > .85:
            continue
        near = trace[trace[:, 0] <= trace[0, 0] + .35]
        if len(near) < 8 or np.ptp(near[:, 0]) < .16:
            continue
        slope, intercept = np.polyfit(near[:, 0], near[:, 1], 1)
        if abs(slope) > .40 or np.quantile(abs(near[:, 1] - slope * near[:, 0] - intercept), .9) > .035:
            continue
        signed_distance = intercept / np.hypot(1, slope)
        if not .21 <= abs(signed_distance) <= .49:
            continue
        side = 0 if signed_distance > 0 else 1
        point = target_on_edge(trace, lookahead, side, width)
        if point is not None and abs(point[1]) <= .28:
            candidates.append((point, (side, trace)))
    return candidates[0] if len(candidates) == 1 else None


def match_opposite_stripe(traces, memory, lookahead, width):
    candidates = []
    for old_side, edge in enumerate(memory):
        if edge is None or len(edge) < 6:
            continue
        edge = ordered(edge)
        forward = np.linspace(edge[0, 0], edge[-1, 0], 24)
        if np.ptp(forward) < .15:
            continue
        lateral = np.interp(forward, edge[:, 0], edge[:, 1])
        gradient = np.gradient(lateral, forward)
        shift = (width if old_side == 1 else -width) / np.hypot(1, gradient)
        predicted = np.column_stack((forward - shift * gradient, lateral + shift))
        side = 1 - old_side
        for sides in traces:
            trace = sides[side]
            if len(trace) < 6:
                continue
            distance = np.linalg.norm(trace[:, None, :2] - predicted[None], axis=2).min(axis=1)
            shared = trace[distance <= .12]
            if len(shared) >= 6 and len(shared) >= .55 * len(trace) and np.ptp(shared[:, 0]) >= .12:
                target = target_on_edge(shared, lookahead, side, width)
                if target is not None:
                    candidates.append(target)
    return candidates[0] if len(candidates) == 1 else None


def ground_handoff(center_traces, memory, lookahead, width):
    """Test whether each fragment is the same stripe or one lane-width away."""
    matches = []
    for index, points in enumerate(center_traces):
        trace = points[(points[:, 0] >= .40) & (points[:, 0] <= 1.4)]
        if len(trace) < 6 or np.ptp(trace[:, 0]) < .08:
            continue
        slope, intercept = np.polyfit(trace[:, 0], trace[:, 1], 1)
        if abs(slope) > .9 or np.quantile(abs(trace[:, 1] - slope * trace[:, 0] - intercept), .8) > .04:
            continue
        scale = np.hypot(1, slope)
        for old_side, edge in enumerate(memory):
            if edge is None or len(edge) < 5:
                continue
            local = edge[(edge[:, 0] >= trace[0, 0] - .25) & (edge[:, 0] <= trace[-1, 0] + .25)]
            if len(local) < 5 or np.ptp(local[:, 0]) < .075:
                continue
            old_slope = np.polyfit(local[:, 0], local[:, 1], 1)[0]
            if abs(np.arctan(slope) - np.arctan(old_slope)) > .30:
                continue
            distance = (local[:, 1] - slope * local[:, 0] - intercept) / scale
            hypotheses = ((old_side, 0.), (1 - old_side, width if old_side == 0 else -width))
            for side, expected in hypotheses:
                cost = np.quantile(abs(distance - expected), .8)
                target = target_on_edge(trace, lookahead, side, width * scale, minimum=.42, maximum=1.2)
                if target is not None and cost <= .135:
                    matches.append((cost, index, side, target, trace))
    return best_match(matches, .065)


class LaneTracker:
    def __init__(self):
        self.boundaries = [None, None]
        self.confirmed_pairs = []
        self.last_target = None

    def _recover(self, frame, stamp, basis, offset, memory, lookahead, width, min_width, tolerance):
        chains = tape_chains(frame.mask, min_width)
        traces = [(ordered(frame.project(chain[:, [2, 0]])),
                   ordered(frame.project(chain[:, [1, 0]]))) for chain in chains]
        match = track_stripe(traces, memory, lookahead, width)
        if match is not None:
            point, observation = match
            return point, [], [observation]

        confirmed, tracked = [], []
        point = trace_target(frame.mask, frame.intrinsics, frame.distortion, frame.origin,
                             frame.rotation, lookahead, width, tolerance, frame.ground_z,
                             memory, confirmed, tracked, paired_max_forward=1.45,
                             single_max_forward=1.3, paired_max_gap=.12,
                             projection_max_forward=2.0)
        if point is not None:
            return point, confirmed, tracked

        if self.last_target is not None:
            previous_stamp, world_target, previous_pose = self.last_target
            age = stamp - previous_stamp
            prediction = (world_target - offset) @ basis
            if 0 < age <= 350_000_000 and prediction[0] > .4:
                point = match_target_bearing(traces, prediction, width)
                if point is not None:
                    return point, [], []

        matches = []
        for _, pair, _ in reversed(self.confirmed_pairs[::2]):
            edges = [(edge - offset) @ basis for edge in pair]
            match = track_stripe(traces, edges, lookahead, width)
            if match is not None:
                point, observation = match
                matches.append((point, observation[0]))
        if (matches and len({side for _, side in matches}) == 1
                and np.ptp([p[1] for p, _ in matches]) <= .12):
            return matches[0][0], [], []

        if self.last_target is not None and not self.confirmed_pairs:
            point = match_opposite_stripe(traces, memory, lookahead, width)
            if point is not None:
                return point, [], []

        center_traces = [ordered(frame.project(
            np.column_stack(((chain[:, 1] + chain[:, 2]) / 2, chain[:, 0]))))
            for chain in chains]
        near_last_pose = (self.last_target is not None and age >= 250_000_000
                          and np.linalg.norm((offset - previous_pose)[:2]) <= .12)
        if self.last_target is None or near_last_pose:
            match = startup_target(center_traces, lookahead, width)
            if match is not None:
                point, observation = match
                return point, [], [observation]

        match = ground_handoff(center_traces, memory, lookahead, width)
        if match is not None:
            point, observation = match
            return point, [], [observation]
        return None, [], []

    def estimate(self, mask, intrinsics, distortion, origin, rotation, ground_z, stamp,
                 odom_pose, lookahead, width, tolerance, min_width, diagnostics=None):
        frame = TapeFrame(mask, intrinsics, distortion, origin, rotation, ground_z)
        confirmed, tracked = [], []
        point = lane_target(mask, intrinsics, distortion, origin, rotation,
                            lookahead, width, tolerance, min_width, ground_z,
                            diagnostics=diagnostics, confirmed_edges=confirmed,
                            paired_max_forward=1.45)
        if odom_pose is None:
            return point

        basis, offset = odom_pose
        memory = [None if edge is None or not 0 <= stamp - edge[0] <= 2_000_000_000
                  else (edge[1] - offset) @ basis for edge in self.boundaries]
        self.confirmed_pairs = [
            item for item in self.confirmed_pairs
            if 0 <= stamp - item[0] <= 8_000_000_000
            and np.linalg.norm((offset - item[2])[:2]) <= .3
        ]
        if point is None and mask.any():
            point, confirmed, tracked = self._recover(
                frame, stamp, basis, offset, memory, lookahead, width, min_width, tolerance)

        if confirmed:
            self.confirmed_pairs.append(
                (stamp, [edge @ basis.T + offset for edge in confirmed], offset.copy()))
        if point is not None:
            self.last_target = stamp, np.asarray(point) @ basis.T + offset, offset.copy()
        for side, edge in list(enumerate(confirmed)) or tracked:
            self.boundaries[side] = stamp, edge @ basis.T + offset
        return point
