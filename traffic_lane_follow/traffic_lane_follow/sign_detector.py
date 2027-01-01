# Copyright 2026 aggarw86
# SPDX-License-Identifier: Apache-2.0
"""Lab 7 YOLO image processing adapted to publish detections for the FSM."""
import math
from pathlib import Path
import time
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage, CameraInfo
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose


from .inference_runtime import limit_inference_threads


class SignDetector(Node):
    def __init__(self):
        super().__init__('sign_detector')
        for name, value in {'sign_model_path': '', 'sign_confidence': 0.5,
                            'inference_cpu_threads': 1, 'sign_image_size': 256, 'sign_device': 'cpu',
                            'target_timeout_seconds': 0.5}.items():
            self.declare_parameter(name, value)
        self.info = None
        self.pending = None
        self.bridge = CvBridge()
        self.model = None
        confidence = self.get_parameter('sign_confidence').value
        if not math.isfinite(confidence) or not 0 < confidence <= 1:
            raise ValueError('sign_confidence must be in (0, 1]')
        path = Path(self.get_parameter('sign_model_path').value).expanduser()
        if path.is_file():
            from ultralytics import YOLO
            self.model = YOLO(str(path))
            limit_inference_threads(self.model, self.get_parameter('inference_cpu_threads').value)
            names = self.model.names
            names = names.values() if isinstance(names, dict) else names
            if 'stop' not in names:
                raise ValueError('Sign model must include the stop class')
        else:
            self.get_logger().error('Set sign_model_path to the trained Lab 7 weights; detections disabled.')
        qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1,
                         reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(CompressedImage, 'oakd/rgb/preview/image_raw/compressed',
                                 self.receive_image, qos)
        self.create_subscription(CameraInfo, 'oakd/rgb/preview/camera_info',
                                 self.receive_info, qos)
        self.detections = self.create_publisher(Detection2DArray, 'signs/detections', 10)
        self.create_timer(0.1, self.update)

    def receive_info(self, message):
        self.info = message

    def receive_image(self, message):
        self.pending = (message, time.monotonic())

    def update(self):
        if self.pending is None or self.model is None:
            return
        message, received = self.pending
        self.pending = None
        timeout = self.get_parameter('target_timeout_seconds').value
        age = (self.get_clock().now().nanoseconds -
               (message.header.stamp.sec * 10**9 + message.header.stamp.nanosec)) / 1e9
        if not 0 <= age <= timeout or time.monotonic() - received > timeout:
            return
        try:
            image = self.bridge.compressed_imgmsg_to_cv2(message, 'bgr8')
            if self.info is None or image.shape[:2] != (self.info.height, self.info.width):
                self.get_logger().warning('CameraInfo must match detector image resolution.', throttle_duration_sec=5.0)
                return
            result = self.model.predict(
                image, imgsz=self.get_parameter('sign_image_size').value,
                conf=self.get_parameter('sign_confidence').value,
                device=self.get_parameter('sign_device').value, verbose=False)[0]
            if time.monotonic() - received > timeout:
                return
            output = Detection2DArray()
            output.header = message.header
            for box in result.boxes:
                detection = Detection2D()
                detection.header = message.header
                x, y, width, height = box.xywh[0].cpu().tolist()
                detection.bbox.center.position.x = float(x)
                detection.bbox.center.position.y = float(y)
                detection.bbox.size_x = float(width)
                detection.bbox.size_y = float(height)
                hypothesis = ObjectHypothesisWithPose()
                hypothesis.hypothesis.class_id = result.names[int(box.cls.item())]
                hypothesis.hypothesis.score = float(box.conf.item())
                detection.results.append(hypothesis)
                output.detections.append(detection)
            # A fresh empty array means inference succeeded but found no signs.
            self.detections.publish(output)
        except Exception as error:
            self.get_logger().error(f'Sign inference failed: {error}', throttle_duration_sec=5.0)


def main(args=None):
    rclpy.init(args=args)
    node = SignDetector()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()
