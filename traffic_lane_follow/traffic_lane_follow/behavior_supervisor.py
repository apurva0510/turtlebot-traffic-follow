"""FSM gate for lane commands, calibrated signs and lidar obstacles."""
from collections import deque
import math
import time
import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped, TwistStamped
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, LaserScan
from std_msgs.msg import String, Bool
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException, TransformListener
from vision_msgs.msg import Detection2DArray
from .ground_projection import quaternion_matrix
from .state_machine import DrivingFSM, State
from .safety import corridor_obstacle


class BehaviorSupervisor(Node):
    def __init__(self):
        super().__init__('behavior_supervisor')
        defaults = {
            'output_frame': 'base_footprint', 'sign_tracking_frame': 'odom', 'target_timeout_seconds': 0.5,
            'stop_wait_seconds': 3.0, 'recovery_wait_seconds': 0.3,
            'sign_rearm_seconds': 2.0, 'waiting_timeout_seconds': 30.0, 'sign_height_m': 0.0,
            'camera_focal_length_px': 344.0, 'sign_stop_distance_m': 0.6, 'sign_confidence': 0.5,
            'finish_sign_class': 'do_not_enter', 'finish_distance_m': 0.7,
            'obstacle_clearance_m': 0.5, 'obstacle_release_margin_m': 0.1,
            'robot_front_m': 0.18, 'robot_half_width_m': 0.18,
            'corridor_margin_m': 0.05, 'braking_deceleration_mps2': 0.3,
            'speed_mps': 0.1, 'max_angular_rps': 0.3,
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        for name, value in defaults.items():
            if isinstance(value, float):
                actual = self.get_parameter(name).value
                if not math.isfinite(actual) or actual < 0:
                    raise ValueError(f'{name} must be finite and nonnegative')
        for name in ('target_timeout_seconds', 'braking_deceleration_mps2',
                     'robot_front_m', 'robot_half_width_m', 'max_angular_rps',
                     'waiting_timeout_seconds'):
            if self.value(name) <= 0:
                raise ValueError(f'{name} must be positive')
        if not 0 < self.value('sign_confidence') <= 1:
            raise ValueError('sign_confidence must be in (0, 1]')
        self.fsm = DrivingFSM(self.value('stop_wait_seconds'),
                              self.value('recovery_wait_seconds'),
                              self.value('sign_rearm_seconds'), self.value('waiting_timeout_seconds'))
        self.data = {}
        self.pending_stop = None
        self.scans = deque(maxlen=32)
        self.override = False
        self.reset_requested = False
        self.create_subscription(Bool, 'behavior/override', self.receive_override, 10)
        self.create_service(Trigger, 'behavior/reset', self.reset)
        self.obstacle_blocked = False
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        for topic, kind in [('lane/target', PointStamped), ('cmd_vel_candidate', TwistStamped),
                            ('signs/detections', Detection2DArray), ('scan', LaserScan),
                            ('oakd/rgb/preview/camera_info', CameraInfo)]:
            qos = qos_profile_sensor_data if kind in (LaserScan, CameraInfo) else 10
            self.create_subscription(kind, topic,
                lambda message, key=topic: self.receive(key, message), qos)
        self.commands = self.create_publisher(TwistStamped, 'cmd_vel', 10)
        self.states = self.create_publisher(String, 'behavior/state', 10)
        self.create_timer(0.05, self.update)
        if self.value('sign_height_m') == 0:
            self.get_logger().warning('Set measured sign_height_m before driving; waiting for calibration.')

    def receive_override(self, message):
        self.override = message.data

    def reset(self, request, response):
        self.reset_requested = True
        self.stop()
        response.success = True
        response.message = 'Reset queued for the next tick; robot stopped.'
        return response

    def value(self, name):
        return self.get_parameter(name).value

    def receive(self, key, message):
        sample = (message, time.monotonic())
        if key == 'scan':
            self.scans.append(sample)
        else:
            self.data[key] = sample

    def fresh(self, sample, now):
        if sample is None:
            return False
        message, received = sample
        age = (self.get_clock().now().nanoseconds -
               (message.header.stamp.sec * 10**9 + message.header.stamp.nanosec)) / 1e9
        return (now - received <= self.value('target_timeout_seconds') and
                0 <= age <= self.value('target_timeout_seconds'))

    def stop_position(self, header, optical_point):
        transform = self.tf_buffer.lookup_transform(
            self.value('sign_tracking_frame'), header.frame_id,
            rclpy.time.Time.from_msg(header.stamp)).transform
        t = transform.translation
        return quaternion_matrix(transform.rotation) @ optical_point + [t.x, t.y, t.z]

    def pending_stop_near(self):
        stamped = self.tf_buffer.lookup_transform(
            self.value('output_frame'), self.value('sign_tracking_frame'),
            rclpy.time.Time())
        age = (self.get_clock().now() - rclpy.time.Time.from_msg(
            stamped.header.stamp, clock_type=self.get_clock().clock_type)).nanoseconds / 1e9
        if not 0 <= age <= self.value('target_timeout_seconds'):
            return None
        transform = stamped.transform
        t = transform.translation
        ahead = (quaternion_matrix(transform.rotation) @ self.pending_stop)[0] + t.x
        return bool(ahead <= self.value('sign_stop_distance_m')) if math.isfinite(ahead) else None

    def sign_status(self):
        self.sign_failure = 'sign or camera data invalid'
        info = self.data['oakd/rgb/preview/camera_info'][0]
        detections = self.data['signs/detections'][0]
        focal_override = self.value('camera_focal_length_px')
        if focal_override > 0 and (info.width, info.height) != (250, 250):
            return None
        fy = focal_override if focal_override > 0 else float(info.k[4])
        if info.height <= 0 or fy <= 0 or not math.isfinite(fy):
            return None
        if not info.header.frame_id or detections.header.frame_id != info.header.frame_id:
            return None
        visible, near, finish = False, False, False
        stop_point = None
        for detection in detections.detections:
            height = detection.bbox.size_y
            if not math.isfinite(height) or height <= 0:
                continue
            distance = fy * self.value('sign_height_m') / height
            for result in detection.results:
                hypothesis = result.hypothesis
                if hypothesis.score < self.value('sign_confidence'):
                    continue
                if hypothesis.class_id == 'stop':
                    visible = True
                    if math.isfinite(distance) and (stop_point is None or distance < stop_point[2]):
                        center = detection.bbox.center.position
                        fx = focal_override if focal_override > 0 else float(info.k[0])
                        cx = info.width / 2 if focal_override > 0 else float(info.k[2])
                        cy = info.height / 2 if focal_override > 0 else float(info.k[5])
                        if fx > 0 and all(math.isfinite(v) for v in (fx, cx, cy, center.x, center.y)):
                            stop_point = np.array([(center.x - cx) * distance / fx,
                                                   (center.y - cy) * distance / fy, distance])
                if self.value('finish_sign_class') and hypothesis.class_id == self.value('finish_sign_class'):
                    finish |= distance <= self.value('finish_distance_m')
        if self.fsm.sign_armed and stop_point is not None:
            try:
                position = self.stop_position(detections.header, stop_point)
            except TransformException:
                position = None
            if position is not None and np.isfinite(position).all():
                self.pending_stop = position
            elif self.pending_stop is None:
                self.sign_failure = 'stop sign image-time odometry unavailable'
                return None
        if self.pending_stop is not None:
            try:
                near = self.pending_stop_near()
            except TransformException:
                near = None
            if near is None:
                self.sign_failure = 'pending stop sign needs fresh odometry'
                return None
        return visible, near, finish

    def scan_blocked(self, now):
        # TF can arrive after the scan. Try recent scans without blocking callbacks.
        for sample in reversed(self.scans):
            if not self.fresh(sample, now):
                continue
            scan, _ = sample
            try:
                tf = self.tf_buffer.lookup_transform(self.value('output_frame'),
                    scan.header.frame_id, rclpy.time.Time.from_msg(scan.header.stamp))
            except TransformException:
                continue
            break
        else:
            self.lidar_failure = ('no fresh scan with exact TF'
                                  if self.scans else 'no scans received')
            return None
        rotation = quaternion_matrix(tf.transform.rotation)
        translation = tf.transform.translation
        origin = np.array([translation.x, translation.y, translation.z])
        # Use the configured maximum speed for a conservative stopping envelope.
        speed = self.value('speed_mps')
        braking = speed * speed / (2 * self.value('braking_deceleration_mps2'))
        distance = (self.value('robot_front_m') + self.value('obstacle_clearance_m') +
                    speed * self.value('target_timeout_seconds') + braking)
        if self.obstacle_blocked:
            distance += self.value('obstacle_release_margin_m')
        half_width = self.value('robot_half_width_m') + self.value('corridor_margin_m')
        blocked = corridor_obstacle(scan.ranges, scan.angle_min, scan.angle_increment,
            scan.range_min, scan.range_max, rotation, origin, distance, half_width,
            corridor_start=self.value('robot_front_m'))
        self.lidar_failure = 'scan failed corridor coverage'
        if blocked is not None:
            self.obstacle_blocked = blocked
        return blocked

    def update(self):
        if self.reset_requested:
            self.fsm = DrivingFSM(self.value('stop_wait_seconds'),
                self.value('recovery_wait_seconds'), self.value('sign_rearm_seconds'),
                self.value('waiting_timeout_seconds'))
            self.data.clear()
            self.scans.clear()
            self.pending_stop = None
            self.obstacle_blocked = False
            self.reset_requested = False
            self.get_logger().info('FSM reset to WAITING_FOR_DATA')
        now = time.monotonic()
        sensor_keys = ('lane/target', 'cmd_vel_candidate', 'signs/detections')
        failures = [
            f'{key}: {"stale" if key in self.data else "missing"}'
            for key in sensor_keys if not self.fresh(self.data.get(key), now)
        ]
        if 'oakd/rgb/preview/camera_info' not in self.data:
            failures.append('camera info missing')
        if self.value('sign_height_m') <= 0:
            failures.append('sign height unset')
        ready = not failures
        visible, near, finish, blocked = False, False, False, True
        if ready:
            target = self.data['lane/target'][0]
            candidate = self.data['cmd_vel_candidate'][0]
            point = target.point
            valid_target = (target.header.frame_id == self.value('output_frame') and
                all(math.isfinite(v) for v in (point.x, point.y, point.z)) and point.x > 0)
            valid_command = (candidate.header.frame_id == self.value('output_frame') and
                math.isfinite(candidate.twist.linear.x) and math.isfinite(candidate.twist.angular.z))
            signs = self.sign_status()
            obstacle = self.scan_blocked(now)
            if signs is None:
                failures.append(self.sign_failure)
            if obstacle is None:
                failures.append(f'LiDAR: {self.lidar_failure}')
            if not valid_command:
                failures.append('candidate velocity invalid')
            ready = not failures
            if ready:
                visible, near, finish = signs
                blocked = obstacle or not valid_target
        old_state = self.fsm.state
        state = self.fsm.update(now, ready, blocked, visible, near, finish, self.override)
        if not self.fsm.sign_armed:
            self.pending_stop = None
        command = TwistStamped()
        command.header.stamp = self.get_clock().now().to_msg()
        command.header.frame_id = self.value('output_frame')
        if state == State.FOLLOW_LANE:
            proposed = self.data['cmd_vel_candidate'][0].twist
            command.twist.linear.x = max(0.0, min(self.value('speed_mps'), proposed.linear.x))
            command.twist.angular.z = max(-self.value('max_angular_rps'),
                                          min(self.value('max_angular_rps'), proposed.angular.z))
        self.commands.publish(command)
        self.states.publish(String(data=state.value))
        if state != old_state:
            self.get_logger().info(f'{old_state.value} -> {state.value}: {self.fsm.reason}; '
                                   f'ready={ready}, blocked={blocked}, sign={near}; '
                                   f'failed checks: {", ".join(failures) or "none"}')

    def stop(self):
        command = TwistStamped()
        command.header.stamp = self.get_clock().now().to_msg()
        command.header.frame_id = self.value('output_frame')
        self.commands.publish(command)


def main(args=None):
    rclpy.init(args=args)
    node = BehaviorSupervisor()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node.stop()
        node.destroy_node()
        rclpy.try_shutdown()
