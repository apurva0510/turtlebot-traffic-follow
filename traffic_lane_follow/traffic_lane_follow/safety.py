"""ROS-independent lidar corridor checks."""
import math
import numpy as np


def corridor_obstacle(ranges, angle_min, angle_increment, range_min, range_max,
                      rotation, origin, distance, half_width, *, corridor_start=0.0):
    """Return blocked/clear, or None when forward coverage is unusable.

    Positive infinity is the lidar's no-return observation. NaN, negative
    infinity, and out-of-range forward observations cannot establish clearance.
    """
    if not len(ranges) or not math.isfinite(angle_increment) or angle_increment == 0:
        return None
    if not (math.isfinite(range_max) and range_max > 0 and
            math.isfinite(range_min) and 0 <= range_min < range_max):
        return None
    origin = np.asarray(origin, dtype=float)
    angles = angle_min + np.arange(len(ranges)) * angle_increment
    rays = np.column_stack((np.cos(angles), np.sin(angles), np.zeros(len(angles)))) @ rotation.T
    ranges = np.asarray(ranges)
    forward = rays[:, 0] > math.cos(math.pi / 3)
    if np.count_nonzero(forward) < 3 or not np.isfinite(rays).all() or not np.isfinite(origin).all():
        return None
    valid = ((np.isfinite(ranges) & (ranges >= range_min) & (ranges <= range_max)) |
             np.isposinf(ranges))
    finite = valid & np.isfinite(ranges)
    points = origin + rays[finite] * ranges[finite, None]
    if np.any((points[:, 0] >= 0) & (points[:, 0] <= distance) &
              (np.abs(points[:, 1]) <= half_width)):
        return True

    # For forward rays, check whether their lateral span overlaps the
    # corridor between the front of the robot and the stopping boundary.
    if corridor_start > origin[0]:
        forward = rays[:, 0] > 1e-9
    slopes = rays[forward, 1] / rays[forward, 0]
    near_y = origin[1] + slopes * max(0.0, corridor_start - origin[0])
    far_y = origin[1] + slopes * max(0.0, distance - origin[0])
    crosses_corridor = ((np.minimum(near_y, far_y) <= half_width) &
                        (np.maximum(near_y, far_y) >= -half_width))
    corridor_beams = np.count_nonzero(crosses_corridor)
    usable_beams = np.count_nonzero(valid[forward] & crosses_corridor)
    # For the lab box demo, tolerate isolated invalid returns while
    # requiring a majority of the corridor beams to be usable.
    if (usable_beams < 3 or 2 * usable_beams <= corridor_beams or
            range_max < distance + np.linalg.norm(origin[:2])):
        return None
    return False
