import os
from pathlib import Path
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    config = str(Path(get_package_share_directory('traffic_lane_follow')) / 'config' / 'demo.yaml')
    nodes = ['lane_perception', 'sign_detector', 'pure_pursuit', 'behavior_supervisor']
    return LaunchDescription([
        DeclareLaunchArgument('robot_namespace', default_value=os.environ.get('ROBOT_NAMESPACE', '').strip('/')),
        DeclareLaunchArgument('params_file', default_value=config),
        DeclareLaunchArgument('lane_model_path', default_value=str(
            Path(get_package_share_directory('traffic_lane_follow')) / 'models' / 'lane_best.pt')),
        DeclareLaunchArgument('sign_model_path', default_value=str(
            Path(get_package_share_directory('traffic_lane_follow')) / 'models' / 'sign_best.pt')),
        *[Node(
            package='traffic_lane_follow', executable=name, name=name,
            namespace=LaunchConfiguration('robot_namespace'),
            parameters=[LaunchConfiguration('params_file'),
                        {'sign_model_path': LaunchConfiguration('sign_model_path')},
                        {'lane_model_path': LaunchConfiguration('lane_model_path')}],
            remappings=[('/tf', 'tf'), ('/tf_static', 'tf_static')], output='screen',
        ) for name in nodes],
    ])
