# TurtleBot Traffic Follow

A ROS 2 Jazzy project that drives a TurtleBot 4 along a lane marked by green tape. The robot stops for a sign, waits for obstacles to clear, and uses recent lane observations to recover when a bend hides one boundary.

[Robot demo](demo.mp4) · [Forward telemetry replay](forward-telemetry.mp4)

## How it works

| ROS node | Role |
| --- | --- |
| lane_perception | Segments tape in the camera preview, projects it onto the floor, and publishes a steering target. |
| sign_detector | Publishes sign detections for the supervisor's distance estimate and stop timer. |
| pure_pursuit | Converts the lane target into a candidate velocity. |
| behavior_supervisor | Checks lane validity, sign holds, and LiDAR clearance before sending the final velocity to the base. |

When only one stripe is visible, the lane tracker can use recent boundaries in odometry to identify the stripe and estimate the lane center. The telemetry replay shows the camera detections, tape mask, pursuit target, LiDAR corridor, and recorded command together.

## Robot results

| Practice direction | Course time | Sign hold | Manual steering corrections |
| --- | ---: | ---: | ---: |
| Forward | 44.25 s | 3.05 s | 0 |
| Opposite direction | 46.25 s | 3.00 s | 0 |

Both practice runs reached the end of the tape. During the graded demo, the robot handled the sign and box stops on its own. It lost its lookahead target at the bend and resumed after a manual heading correction.

## Run on a TurtleBot 4

Use ROS 2 Jazzy on a workstation connected to the robot's camera, LiDAR, and TF topics. The launch reads the workstation's robot namespace. The checked-in lane and sign weights ship with the package. The demo config expects a calibrated 250 × 250 RGB preview.

```bash
source /opt/ros/jazzy/setup.bash
colcon build --base-paths traffic_lane_follow --packages-select traffic_lane_follow --symlink-install
source install/setup.bash
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install 'numpy<2' 'opencv-python<5' -r requirements.txt
export PYTHONPATH="$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')${PYTHONPATH:+:$PYTHONPATH}"
ros2 launch traffic_lane_follow demo.launch.py
```

Use a clear test course and place the robot at the start before launching. The robot can move once the driving checks pass. See [demo settings](traffic_lane_follow/config/demo.yaml) for the speed, sign trigger, and obstacle clearance.

## Project materials

- [Lane segmentation dataset](lane_dataset/) and [training script](tools/train_lane.py)

Built by Apurva Aggarwal for Michigan State University's CSE 434.
