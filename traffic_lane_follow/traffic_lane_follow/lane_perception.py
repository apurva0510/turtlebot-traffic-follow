"""CNN tape segmentation and Lab 6 ground projection.

Set lane_source=mask to test with recorded or manually annotated mono8 masks.
"""
import math
from pathlib import Path
import cv2
import time
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import PointStamped
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data, QoSProfile, HistoryPolicy, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image, CompressedImage
from tf2_ros import Buffer, TransformException, TransformListener
from .ground_projection import quaternion_matrix, project_pixels, camera_origin_with_height, stabilize_target
from .lane_tracking import LaneTracker


from .inference_runtime import limit_inference_threads


class LanePerception(Node):
    def __init__(self):
        super().__init__('lane_perception')
        self.tracker = LaneTracker()
        self.previous_target = None
        defaults = {'lane_source': 'cnn', 'lane_model_path': '',
                    'camera_focal_length_px': 344.0, 'lane_confidence': 0.5, 'lane_image_size': 320, 'lane_device': 'cpu',
                    'output_frame': 'base_footprint', 'ground_z': 0.0,
                    'camera_height_override_m': 0.0, 'inference_cpu_threads': 1,
                    'lookahead_m': 0.6, 'lane_width_m': 1.0,
                    'lane_width_tolerance_m': 0.3, 'min_run_pixels': 2,
                    'target_timeout_seconds': 0.5}
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        for name in ('lookahead_m', 'lane_width_m', 'target_timeout_seconds'):
            value = self.get_parameter(name).value
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be finite and positive')
        height = self.get_parameter('camera_height_override_m').value
        if not math.isfinite(height) or height < 0:
            raise ValueError('camera_height_override_m must be finite and nonnegative')
        tolerance = self.get_parameter('lane_width_tolerance_m').value
        if not math.isfinite(tolerance) or tolerance < 0:
            raise ValueError('lane_width_tolerance_m must be finite and nonnegative')
        if not math.isfinite(self.get_parameter('ground_z').value):
            raise ValueError('ground_z must be finite')
        if self.get_parameter('min_run_pixels').value < 1:
            raise ValueError('min_run_pixels must be positive')
        self.bridge = CvBridge()
        self.info = None
        self.pending = None
        self.pending_mask = None
        self.model = None
        source = self.get_parameter('lane_source').value
        if source not in ('cnn', 'mask'):
            raise ValueError('lane_source must be cnn or mask')
        confidence = self.get_parameter('lane_confidence').value
        if not math.isfinite(confidence) or not 0 < confidence <= 1:
            raise ValueError('lane_confidence must be in (0, 1]')
        if source == 'cnn':
            path = Path(self.get_parameter('lane_model_path').value).expanduser()
            if path.is_file():
                from ultralytics import YOLO
                self.model = YOLO(str(path))
                limit_inference_threads(self.model, self.get_parameter('inference_cpu_threads').value)
                names = self.model.names
                names = names.values() if isinstance(names, dict) else names
                if self.model.task != 'segment' or 'tape' not in names:
                    raise ValueError('Lane model must be a segmentation model with class tape')
            else:
                self.get_logger().error('Set lane_model_path to trained tape segmentation weights.')
        self.received = None
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.targets = self.create_publisher(PointStamped, 'lane/target', 10)
        self.create_subscription(CameraInfo, 'oakd/rgb/preview/camera_info',
                                 self.receive_info, qos_profile_sensor_data)
        if source == 'mask':
            self.create_subscription(Image, 'lane/tape_mask', self.receive_mask,
                                     qos_profile_sensor_data)
        else:
            self.masks = self.create_publisher(Image, 'lane/tape_mask', 10)
            qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1,
                             reliability=ReliabilityPolicy.BEST_EFFORT)
            self.create_subscription(CompressedImage, 'oakd/rgb/preview/image_raw/compressed',
                                     self.receive_image, qos)
            self.create_timer(0.1, self.infer)
        self.create_timer(0.1, self.check_timeout)
        self.create_timer(0.02, self.process_pending_mask)

    def receive_image(self, message):
        self.pending = (message, time.monotonic())

    def infer(self):
        if self.pending is None or self.model is None:
            return
        message, received = self.pending
        self.pending = None
        timeout = self.get_parameter('target_timeout_seconds').value
        age = (self.get_clock().now().nanoseconds -
               (message.header.stamp.sec * 10**9 + message.header.stamp.nanosec)) / 1e9
        if not 0 <= age <= timeout:
            self.publish_invalid(message.header.stamp)
            return
        try:
            image = self.bridge.compressed_imgmsg_to_cv2(message, 'bgr8')
            mask = self.infer_tape_mask(image,
                self.get_parameter('lane_image_size').value,
                self.get_parameter('lane_confidence').value)
            if not mask.any() and time.monotonic() - received < timeout:
                mask = self.infer_tape_mask(image, 416, 0.30)
            if time.monotonic() - received > timeout:
                self.publish_invalid(message.header.stamp)
                return
            output = self.bridge.cv2_to_imgmsg(mask, encoding='mono8')
            output.header = message.header
            self.masks.publish(output)
            self.receive_mask(output)
        except Exception as error:
            self.publish_invalid(message.header.stamp)
            self.get_logger().error(f'Lane inference failed: {error}', throttle_duration_sec=5.0)

    def infer_tape_mask(self, image, size, confidence):
        result = self.model.predict(image, imgsz=size, conf=confidence,
            device=self.get_parameter('lane_device').value, retina_masks=True, verbose=False)[0]
        if result.masks is not None:
            tape_indices = [
                i for i, class_id in enumerate(result.boxes.cls.cpu().tolist())
                if result.names[int(class_id)] == 'tape'
            ]
            if tape_indices:
                return np.any(result.masks.data[tape_indices].cpu().numpy(), axis=0).astype(np.uint8) * 255
        return np.zeros(image.shape[:2], dtype=np.uint8)

    def receive_info(self, info):
        self.info = info

    def publish_invalid(self, stamp=None):
        target = PointStamped()
        target.header.frame_id = self.get_parameter('output_frame').value
        target.header.stamp = stamp or self.get_clock().now().to_msg()
        self.targets.publish(target)

    def check_timeout(self):
        if self.received is None or time.monotonic() - self.received > self.get_parameter('target_timeout_seconds').value:
            self.publish_invalid()

    def receive_mask(self, message):
        # TF may arrive a few milliseconds after the image. Retry on a timer
        # so the single-threaded executor remains free to receive transforms.
        self.pending_mask = message

    def process_pending_mask(self):
        message = self.pending_mask
        if message is None:
            return
        timeout = self.get_parameter('target_timeout_seconds').value
        age = (self.get_clock().now().nanoseconds -
               (message.header.stamp.sec * 10**9 + message.header.stamp.nanosec)) / 1e9
        if not 0 <= age <= timeout:
            self.pending_mask = None
            self.publish_invalid(message.header.stamp)
            return
        if self.info is not None and message.header.frame_id:
            if not self.tf_buffer.can_transform(
                    self.get_parameter('output_frame').value,
                    message.header.frame_id,
                    rclpy.time.Time.from_msg(message.header.stamp)):
                self.get_logger().warning(
                    'Waiting for image-time TF before projecting tape mask.',
                    throttle_duration_sec=5.0)
                return
        self.pending_mask = None
        self.received = time.monotonic()
        target = self.project_mask(message)
        if target is None:
            # Leave the last target's original stamp intact for brief dropouts.
            if self.previous_target is None or (
                    self.get_clock().now().nanoseconds - self.previous_target[0]) > 250_000_000:
                self.publish_invalid(message.header.stamp)
        else:
            self.targets.publish(target)

    def project_mask(self, message):
        info = self.info
        if info is None or message.encoding != 'mono8':
            return
        age = (self.get_clock().now().nanoseconds -
               (message.header.stamp.sec * 10**9 + message.header.stamp.nanosec)) / 1e9
        if not 0 <= age <= self.get_parameter('target_timeout_seconds').value:
            return
        if (message.width, message.height) != (info.width, info.height):
            self.get_logger().warning('Mask and CameraInfo resolution differ.', throttle_duration_sec=5.0)
            return
        if not message.header.frame_id or message.header.frame_id != info.header.frame_id:
            return
        try:
            mask = self.bridge.imgmsg_to_cv2(message, desired_encoding='mono8')
            intrinsics = np.asarray(info.k, dtype=float).reshape(3, 3)
            distortion = np.asarray(info.d, dtype=float)
            focal_override = self.get_parameter('camera_focal_length_px').value
            if focal_override > 0:
                # Week 9 instructor correction for the 250x250 preview stream.
                if (info.width, info.height) != (250, 250):
                    raise ValueError('Focal override is calibrated for 250x250 images')
                intrinsics = np.array([[focal_override, 0., 125.],
                                       [0., focal_override, 125.], [0., 0., 1.]])
                # This is the instructor's pinhole approximation; do not combine
                # its corrected K with the driver's incompatible distortion fit.
                distortion = np.zeros(5)
            elif not math.isfinite(focal_override) or focal_override < 0:
                raise ValueError('camera_focal_length_px must be finite and nonnegative')
            if not np.isfinite(intrinsics).all() or intrinsics[0, 0] <= 0 or intrinsics[1, 1] <= 0:
                return
            if info.distortion_model not in ('', 'plumb_bob', 'rational_polynomial'):
                raise ValueError('Unsupported camera distortion model')
            transform = self.tf_buffer.lookup_transform(
                self.get_parameter('output_frame').value, info.header.frame_id,
                rclpy.time.Time.from_msg(message.header.stamp))
            translation = transform.transform.translation
            origin = np.array([translation.x, translation.y, translation.z])
            origin = camera_origin_with_height(
                origin, self.get_parameter('camera_height_override_m').value,
                self.get_parameter('ground_z').value)
            rotation = quaternion_matrix(transform.transform.rotation)
            diagnostics = []
            odom_pose = None
            stamp = rclpy.time.Time.from_msg(message.header.stamp)
            try:
                odom_tf = self.tf_buffer.lookup_transform(
                    'odom', self.get_parameter('output_frame').value, stamp).transform
                t = odom_tf.translation
                odom_pose = quaternion_matrix(odom_tf.rotation), np.array([t.x, t.y, t.z])
            except TransformException:
                pass
            point = self.tracker.estimate(
                mask, intrinsics, distortion, origin, rotation,
                self.get_parameter('ground_z').value, stamp.nanoseconds, odom_pose,
                self.get_parameter('lookahead_m').value,
                self.get_parameter('lane_width_m').value,
                self.get_parameter('lane_width_tolerance_m').value,
                self.get_parameter('min_run_pixels').value, diagnostics)
            if point is None:
                rows, columns = np.nonzero(mask)
                detail = 'mask has no tape pixels'
                if len(rows):
                    points, valid = project_pixels(
                        np.column_stack((columns, rows)), intrinsics,
                        distortion, origin, rotation,
                        self.get_parameter('ground_z').value)
                    points = points[valid]
                    detail = 'no tape rays intersect the ground ahead'
                    if len(points):
                        detail = (f'tape forward range {points[:, 0].min():.2f}'
                                  f'..{points[:, 0].max():.2f} m; '
                                  f'lookahead {self.get_parameter("lookahead_m").value:.2f} m; '
                                  f'camera height {origin[2]:.3f} m. '
                                  'Boundary samples, lane width, or side assignment rejected.')
                self.get_logger().warning(
                    f'Lane target invalid: {detail} Checks: {"; ".join(diagnostics)}',
                    throttle_duration_sec=5.0)
        except Exception as error:
            # Image decoding, calibration, and TF failures all invalidate the target.
            self.get_logger().warning(f'Ground projection unavailable: {error}', throttle_duration_sec=5.0)
            return
        if point is not None:
            stamp_ns = message.header.stamp.sec * 10**9 + message.header.stamp.nanosec
            if self.previous_target is not None:
                previous_stamp, previous = self.previous_target
                point = stabilize_target(point, previous, (stamp_ns - previous_stamp) / 1e9,
                                         self.get_parameter('target_timeout_seconds').value)
            self.previous_target = stamp_ns, point
            target = PointStamped()
            target.header.stamp = message.header.stamp
            target.header.frame_id = self.get_parameter('output_frame').value
            target.point.x, target.point.y, target.point.z = map(float, point)
            return target
        return None


def main(args=None):
    rclpy.init(args=args)
    node = LanePerception()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
