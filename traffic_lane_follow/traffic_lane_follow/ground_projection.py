"""Lab 6 ground-ray geometry, extended to two lane boundaries."""
import math
from itertools import combinations
import cv2
import numpy as np


def quaternion_matrix(quaternion):
    """Return a 3x3 rotation matrix for a ROS quaternion."""
    x = quaternion.x
    y = quaternion.y
    z = quaternion.z
    w = quaternion.w
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm == 0.0:
        raise ValueError('Transform contains a zero-length quaternion')
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w),
         2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z),
         2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w),
         1 - 2 * (x * x + y * y)],
    ])



def camera_origin_with_height(origin, height_override_m, ground_z):
    """Apply a measured vertical lens-to-ground height; zero retains TF height."""
    if not math.isfinite(height_override_m) or height_override_m < 0:
        raise ValueError('camera_height_override_m must be finite and nonnegative')
    result = np.array(origin, dtype=float, copy=True)
    if height_override_m > 0:
        result[2] = ground_z + height_override_m
    return result


def project_pixels(pixels, intrinsics, distortion, origin, rotation, ground_z=0.0):
    """Undistort optical rays and intersect them with the ground plane."""
    normalized = cv2.undistortPoints(
        np.asarray(pixels, dtype=float).reshape(-1, 1, 2), intrinsics, distortion
    ).reshape(-1, 2)
    rays = np.column_stack((normalized, np.ones(len(normalized)))) @ rotation.T
    scales = np.full(len(rays), np.nan)
    np.divide(ground_z - origin[2], rays[:, 2], out=scales,
              where=np.abs(rays[:, 2]) > 1e-8)
    points = origin + scales[:, None] * rays
    valid = (scales > 0) & np.isfinite(points).all(axis=1) & (points[:, 0] > 0)
    return points, valid


def lateral_at_lookahead(pixels, intrinsics, distortion, origin, rotation,
                         lookahead, ground_z):
    """Interpolate a boundary only when valid ground samples bracket the target."""
    if len(pixels) < 3:
        return None
    points, valid = project_pixels(pixels, intrinsics, distortion, origin,
                                   rotation, ground_z)
    points = points[valid]
    if len(points) < 3:
        return None
    points = points[np.argsort(points[:, 0])]
    if not points[0, 0] <= lookahead <= points[-1, 0]:
        return None
    return float(np.interp(lookahead, points[:, 0], points[:, 1]))


def lane_target(mask, intrinsics, distortion, origin, rotation,
                lookahead, lane_width, width_tolerance, min_run_pixels, ground_z=0.0,
                single_boundary_fallback=False, fallback_side='auto',
                reference_center_y=0.0, side_separation_m=0.1, diagnostics=None,
                remembered_edges=None, confirmed_edges=None, tracked_edge=None,
                paired_max_forward=1.1):
    """Prefer two boundaries; optionally offset one boundary by half lane width.

    Auto side assignment compares the visible boundary with the last lane center
    at lookahead. Startup assumes the robot is inside the lane, centered on y=0.
    An explicit left/right hint can resolve an ambiguous startup on a curve.
    Existing callers retain two-boundary-only behavior unless fallback is enabled.
    """
    if fallback_side not in ('auto', 'left', 'right'):
        raise ValueError('fallback_side must be auto, left or right')
    paired_left, paired_right, single_left_edge, single_right_edge = [], [], [], []
    for row in range(mask.shape[0] // 3, mask.shape[0]):
        columns = np.flatnonzero(mask[row] > 0)
        runs = np.split(columns, np.flatnonzero(np.diff(columns) > 1) + 1)
        runs = [run for run in runs if len(run) >= min_run_pixels]
        if len(runs) == 2:
            paired_left.append((runs[0][-1], row))
            paired_right.append((runs[1][0], row))
        elif len(runs) == 1:
            # Keep both possible inner edges until the side is identified.
            single_left_edge.append((runs[0][-1], row))
            single_right_edge.append((runs[0][0], row))

    def lateral(pixels, name, target=lookahead):
        value = None if target is None else lateral_at_lookahead(
            pixels, intrinsics, distortion, origin, rotation, target, ground_z)
        if diagnostics is not None:
            detail = f'{name}: {len(pixels)} sampled rows'
            if pixels:
                points, valid = project_pixels(pixels, intrinsics, distortion,
                                               origin, rotation, ground_z)
                points = points[valid]
                detail += f', {len(points)} valid rays'
                if len(points):
                    detail += (f', x={points[:, 0].min():.3f}'
                               f'..{points[:, 0].max():.3f} m')
            detail += ', accepted' if value is not None else ', insufficient samples or lookahead outside range'
            diagnostics.append(detail)
        return value

    # Interpolate at a distance supported by both edges, without extrapolation.
    def supported_target(edges, upper=1.1):
        lower = min(0.6, lookahead)
        for edge in edges:
            if len(edge) < 3:
                return None
            points, valid = project_pixels(edge, intrinsics, distortion,
                                           origin, rotation, ground_z)
            if np.count_nonzero(valid) < 3:
                return None
            forward = points[valid, 0]
            lower = max(lower, float(forward.min()))
            upper = min(upper, float(forward.max()))
        if lower > upper:
            return None
        return max(lower, min(lookahead, upper))

    paired_target = supported_target((paired_left, paired_right), paired_max_forward)
    left = lateral(paired_left, 'paired left', paired_target)
    right = lateral(paired_right, 'paired right', paired_target)
    if left is not None and right is not None:
        width = left - right
        if not math.isfinite(width) or abs(width - lane_width) > width_tolerance:
            if diagnostics is not None:
                diagnostics.append(f'paired width {width:.3f} m rejected; expected {lane_width:.3f} +/- {width_tolerance:.3f} m')
            if fallback_side != 'auto' or remembered_edges is None or len(remembered_edges) != 2:
                return None
        else:
            if confirmed_edges is not None:
                for edge in (paired_left, paired_right):
                    points, valid = project_pixels(edge, intrinsics, distortion,
                                                   origin, rotation, ground_z)
                    confirmed_edges.append(points[valid])
            return paired_target, (left + right) / 2, ground_z
    if not single_boundary_fallback:
        if diagnostics is not None:
            diagnostics.append("single-boundary fallback disabled")
        return None
    single_target = supported_target((single_left_edge, single_right_edge))
    left_edge = lateral(single_left_edge, 'single left edge', single_target)
    right_edge = lateral(single_right_edge, 'single right edge', single_target)
    if left_edge is None or right_edge is None:
        return None
    side = fallback_side
    if side == 'auto' and remembered_edges is not None:
        if len(remembered_edges) != 2:
            if diagnostics is not None:
                diagnostics.append('no recent paired edges in odometry')
            return None
        observations = []
        scores = []
        for pixels, memory in zip((single_left_edge, single_right_edge), remembered_edges):
            points, valid = project_pixels(pixels, intrinsics, distortion, origin, rotation, ground_z)
            points = points[valid]
            observations.append(points)
            if memory is None:
                scores.append(math.inf)
                continue
            order = np.argsort(memory[:, 0])
            forward, indices = np.unique(memory[order, 0], return_index=True)
            shared = points[(points[:, 0] >= forward[0]) & (points[:, 0] <= forward[-1])]
            if len(forward) < 3 or len(shared) < 3 or np.ptp(shared[:, 0]) < 0.05:
                scores.append(math.inf)
                continue
            expected = np.interp(shared[:, 0], forward, memory[order[indices], 1])
            scores.append(float(np.median(np.abs(shared[:, 1] - expected))))
        best = int(np.argmin(scores))
        if scores[best] > lane_width / 4 or scores[1 - best] - scores[best] < side_separation_m:
            if diagnostics is not None:
                diagnostics.append(f'tracked overlap rejected: left={scores[0]:.3f} m, right={scores[1]:.3f} m')
            return None
        side = ('left', 'right')[best]
        if tracked_edge is not None:
            tracked_edge.append((best, observations[best]))
    if side == 'auto':
        offset = (left_edge + right_edge) / 2 - reference_center_y
        if not math.isfinite(offset) or abs(offset) <= side_separation_m:
            if diagnostics is not None:
                diagnostics.append(f'auto side ambiguous: offset {offset:.3f} m, minimum separation {side_separation_m:.3f} m')
            return None
        side = 'left' if offset > 0 else 'right'
    center = left_edge - lane_width / 2 if side == 'left' else right_edge + lane_width / 2
    return single_target, center, ground_z

def stabilize_target(point, previous, elapsed, max_age):
    """Smooth steering across fresh observations while retaining the new lookahead."""
    if previous is None or not 0 < elapsed <= max_age:
        return point
    x, y, z = point
    bearing = math.atan2(y, x)
    old_bearing = math.atan2(previous[1], previous[0])
    weight = 1.0 - math.exp(-elapsed / 0.20)
    return x, x * math.tan(old_bearing + weight * (bearing - old_bearing)), z


def _pair_separated_traces(a, b, width, tolerance, max_forward, max_gap):
    """Estimate a center between nearby tape ends with similar headings."""
    near, far = sorted((a, b), key=lambda trace: trace[0, 0])
    gap = far[0, 0] - near[-1, 0]
    x = (near[-1, 0] + far[0, 0]) / 2
    if not (0 < gap <= max_gap and 0.6 <= x <= max_forward):
        return None

    fits = []
    for end in (near[-4:], far[:4]):
        if np.ptp(end[:, 0]) < 0.05:
            return None
        slope, lateral = np.polyfit(end[:, 0] - x, end[:, 1], 1)
        fits.append((math.atan(slope), lateral))
    (near_heading, near_y), (far_heading, far_y) = fits
    width_error = abs(abs(near_y - far_y) - width)
    if abs(near_heading - far_heading) > math.radians(20) or width_error > tolerance:
        return None
    edges = (near, far) if near_y > far_y else (far, near)
    return width_error, x, (near_y + far_y) / 2, edges


def _trace_continuation_error(a, b):
    """Measure agreement across a short gap between observed boundary ends."""
    near, far = sorted((a, b), key=lambda trace: trace[0, 0])
    gap = far[0, 0] - near[-1, 0]
    if not 0 < gap <= 0.15:
        return math.inf

    slopes = []
    for end in (near[near[:, 0] >= near[-1, 0] - 0.15],
                far[far[:, 0] <= far[0, 0] + 0.15]):
        if len(end) < 3 or np.ptp(end[:, 0]) < 0.05:
            return math.inf
        slopes.append(np.polyfit(end[:, 0] - end[0, 0], end[:, 1], 1)[0])
    if abs(math.atan(slopes[0]) - math.atan(slopes[1])) > math.radians(20):
        return math.inf

    lateral_gap = far[0, 1] - near[-1, 1]
    error = max(abs(lateral_gap - slope * gap) for slope in slopes)
    return error if error <= 0.08 else math.inf


def trace_target(mask, intrinsics, distortion, origin, rotation, lookahead, width, tolerance, ground_z,
                 memory, confirmed, tracked, *, paired_max_forward=1.1,
                 single_max_forward=1.1, paired_max_gap=0.08, projection_max_forward=1.4):
    count, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype('uint8'), connectivity=8)
    traces=[]
    for label in range(1,count):
        if stats[label, cv2.CC_STAT_AREA]<15:
            continue
        rows,cols=np.nonzero(labels==label)
        points,valid=project_pixels(np.column_stack((cols,rows)),intrinsics,distortion,origin,rotation,ground_z)
        p=points[valid]
        p=p[(p[:,0]>=.4)&(p[:,0]<=projection_max_forward)]
        if len(p)<15:
            continue
        bins=np.floor(p[:,0]/.025).astype(int)
        trace=np.array([np.median(p[bins==i],axis=0) for i in np.unique(bins)])
        if len(trace)>=4 and np.ptp(trace[:,0])>=.10:
            traces.append(trace)
    pairs=[]
    separated_pairs = []
    for a,b in combinations(traces,2):
        low=max(.6,a[0,0],b[0,0]); high=min(paired_max_forward,a[-1,0],b[-1,0])
        if high-low<.05:
            pair = _pair_separated_traces(a, b, width, tolerance, paired_max_forward, paired_max_gap)
            if pair is not None:
                separated_pairs.append(pair)
            continue
        xs=np.linspace(low,high,5)
        ys=[np.interp(xs,p[:,0],p[:,1]) for p in (a,b)]
        diff=ys[0]-ys[1]
        if np.any(np.abs(diff-width)>tolerance) and np.any(np.abs(diff+width)>tolerance):
            continue
        x=np.clip(lookahead,low,high)
        y=sum(np.interp(x,p[:,0],p[:,1]) for p in (a,b))/2
        pairs.append((abs(np.median(np.abs(diff))-width),x,y,(a,b) if diff[0]>0 else (b,a)))
    if pairs:
        _,x,y,edges=min(pairs,key=lambda item:item[0])
        confirmed.extend(edges)
        return x,y,ground_z
    if len(separated_pairs) == 1:
        _, x, y, edges = separated_pairs[0]
        confirmed.extend(edges)
        return x, y, ground_z
    matches=[]
    for trace in traces:
        for side,edge in enumerate(memory):
            if edge is None:
                continue
            edge=edge[np.argsort(edge[:,0])]
            common=trace[(trace[:,0]>=edge[0,0])&(trace[:,0]<=edge[-1,0])]
            overlaps = len(common) >= 3 and np.ptp(common[:, 0]) >= 0.05
            if overlaps:
                expected = np.interp(common[:, 0], edge[:, 0], edge[:, 1])
                error = np.median(np.abs(common[:, 1] - expected))
            else:
                error = _trace_continuation_error(edge, trace)
            if error <= width / 4 and min(single_max_forward, trace[-1, 0]) >= max(.6, trace[0, 0]):
                matches.append((error, side, trace, overlaps))
    if not matches:
        return None
    err,side,trace,overlaps=min(matches,key=lambda item:item[0])
    if any(s!=side and error-err<.1 for error,s,_,_ in matches):
        return None
    x=np.clip(lookahead,max(.6,trace[0,0]),min(single_max_forward,trace[-1,0]))
    y=np.interp(x,trace[:,0],trace[:,1])+(-1 if side==0 else 1)*width/2
    # Only refresh history from direct overlap with an observed boundary.
    if overlaps:
        tracked.append((side, trace))
    return x,y,ground_z
