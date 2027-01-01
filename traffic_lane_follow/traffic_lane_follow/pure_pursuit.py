"""Adapt the Lab 9 geometry to a candidate command topic."""
import math
import time
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PointStamped, TwistStamped
from .control import pursuit


class PurePursuit(Node):
    def __init__(self):
        super().__init__('pure_pursuit')
        self.declare_parameter('speed_mps', 0.1)
        self.declare_parameter('output_frame', 'base_footprint')
        self.declare_parameter('target_timeout_seconds', 0.5)
        self.target = None
        self.received = None
        self.create_subscription(PointStamped, 'lane/target', self.receive_target, 10)
        self.commands = self.create_publisher(TwistStamped, 'cmd_vel_candidate', 10)
        self.create_timer(0.05, self.update)

    def receive_target(self, target):
        self.target = target
        self.received = time.monotonic()

    def update(self):
        command = TwistStamped()
        command.header.stamp = self.get_clock().now().to_msg()
        command.header.frame_id = self.get_parameter('output_frame').value
        timeout = self.get_parameter('target_timeout_seconds').value
        if self.received is not None and time.monotonic() - self.received <= timeout:
            target = self.target
            age = (self.get_clock().now().nanoseconds -
                   (target.header.stamp.sec * 10**9 + target.header.stamp.nanosec)) / 1e9
            if target.header.frame_id == self.get_parameter('output_frame').value and 0 <= age <= timeout:
                command.twist.linear.x, command.twist.angular.z = pursuit(
                    target.point.x, target.point.y, self.get_parameter('speed_mps').value)
        self.commands.publish(command)


def main(args=None):
    rclpy.init(args=args)
    node = PurePursuit()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()
