"""Pure-pursuit geometry reused from Lab 9."""
import math


def pursuit(x, y, speed):
    """Positive y is left in base_footprint; positive yaw turns left."""
    distance2 = x*x + y*y
    if not all(math.isfinite(v) for v in (x, y, speed)) or x <= 0 or distance2 < 1e-8:
        return 0.0, 0.0
    return speed, 2.0 * speed * y / distance2
