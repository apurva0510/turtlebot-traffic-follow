from glob import glob
from setuptools import find_packages, setup

setup(
    name='traffic_lane_follow', version='0.1.0',
    packages=find_packages(),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/traffic_lane_follow']),
        ('share/traffic_lane_follow', ['package.xml']),
        ('share/traffic_lane_follow/launch', glob('launch/*.launch.py')),
        ('share/traffic_lane_follow/config', glob('config/*.yaml')),
        ('share/traffic_lane_follow/models', glob('models/*.pt')),
    ],
    install_requires=['setuptools'], zip_safe=True,
    maintainer='aggarw86', maintainer_email='aggarw86@msu.edu',
    description='Team 19 TurtleBot 4 traffic-aware lane following.',
    license='Proprietary',
    entry_points={'console_scripts': [
        'lane_perception = traffic_lane_follow.lane_perception:main',
        'sign_detector = traffic_lane_follow.sign_detector:main',
        'pure_pursuit = traffic_lane_follow.pure_pursuit:main',
        'behavior_supervisor = traffic_lane_follow.behavior_supervisor:main',
    ]},
)
