# Jackal DreamerV3 Navigation

[中文](README_zh.md)

Jackal DreamerV3 Navigation is a ROS2 + JAX project for continuous multi-target obstacle-avoidance navigation on a Clearpath Jackal UGV. The system is designed for real robot deployment: ROS2 handles sensing, perception, control, and data collection, while JAX/DreamerV3 handles offline training and inference. The open-source repository keeps only the vendored DreamerV3 implementation under `algorithms/dreamerv3`; private algorithm variants, datasets, checkpoints, deployment logs, target-position maps, and model weights are intentionally excluded.

## Demo

Multi-target navigation and obstacle-avoidance examples:

<table>
  <tr>
    <td align="center"><img src="assets/01.gif" width="240" alt="Jackal multi-target navigation demo"><br>Multi-target navigation</td>
    <td align="center"><img src="assets/23.gif" width="380" alt="Jackal obstacle avoidance demo"><br>Narrow passage and obstacle scene</td>
  </tr>
</table>

Sensor views during data collection:

| RGB | Depth | Detection |
| --- | --- | --- |
| <img src="assets/ep0000_rgb.gif" width="260" alt="RGB stream"> | <img src="assets/ep0000_depth.gif" width="260" alt="Depth stream"> | <img src="assets/ep0000_detection.gif" width="260" alt="Detection stream"> |

## Hardware

- Clearpath Jackal UGV
- Jetson Orin NX 16G with JetPack 6.x, or another onboard computer capable of running ROS2 and JAX
- Intel RealSense D435i
- ArUco markers for target localization
- Optional YOLO weights for extra object or obstacle detection; weights are not included in the repository

## Task

The project targets indoor multi-room navigation:

- Multiple targets are arranged across rooms or zones, typically one target per room.
- After reaching one target, the next target may not be visible immediately; the robot may need to rotate or move before it can observe it.
- The robot must avoid static or dynamic obstacles while still making progress toward the current target.
- Targets may disappear temporarily because of corners, occlusion, close-range wall placement, or camera field-of-view limits.

Typical workflow:

- Collect trajectories with keyboard teleoperation on the robot.
- Sync data to a training machine for offline DreamerV3 training.
- Sync the trained checkpoint back to the robot for pure inference deployment.
- Data collection is shared by manual collection and model-driven deployment, so deployment runs can also produce data.

## Architecture

The system uses two processes connected by ZeroMQ:

```text
ROS2 process (.venv_310)          JAX process (.venv_311)
├── RGB/depth/odom/IMU            ├── DreamerV3 model
├── ArUco/YOLO/depth processing ─►├── Inference server
├── Bridge and data collection ◄──└── Action generation
└── Episode data (*.pkl)
```

ZeroMQ ports are configured in `configs/*.yaml`:

- observation: `5555`
- action: `5556`
- control: `5557`

## Repository Layout

```text
Jackal-Dreamer/
├── algorithms/dreamerv3/     # vendored DreamerV3 source
├── assets/                   # README demo GIFs
├── aruco_markers/            # example ArUco marker images
├── colcon_ws/                # ROS2 packages
├── configs/                  # navigation, reward, and example target configs
├── jax_inference/            # JAX inference server and Dreamer policy wrapper
├── scripts/                  # setup, collection, training, deployment, sync scripts
├── shared/                   # ZeroMQ protocol and shared config
├── tools/                    # data processing, analysis, and augmentation tools
└── training/                 # offline data loading and training entrypoints
```

`output/`, `yolo/weights/`, `configs/target_positions.yaml`, checkpoints, logs, videos, and ROS bags are ignored by Git.

## Data Collection

Collected episodes are stored as `nav_episode_xxxx.pkl`. The full records include:

| Category | Fields | Description |
| --- | --- | --- |
| Core | `image`, `depth`, `action`, `reward` | RGB/depth images, action, reward |
| Target | `goal_vector`, `goal_distance` | Direction and distance to the current target |
| State | `position`, `velocity` | Odometry position and velocity |
| IMU | `imu_linear_acc`, `imu_angular_vel` | Linear acceleration and angular velocity |
| ArUco | `aruco_id`, `aruco_corners`, `aruco_distance_raw` | Raw marker detections |
| Other | `timestamp`, `dt`, `reward_breakdown` | Timing and reward diagnostics |

After preprocessing, the training data is reduced to the fields needed by DreamerV3:

| Field | Shape | Description |
| --- | --- | --- |
| `image` | `(N, 64, 64, C)` | Training image, default RGBD uses `C=4` |
| `action` | `(N, 2)` | Linear and angular velocity command |
| `goal_vector` | `(N, 2)` | Normalized target direction |
| `goal_distance` | `(N, 1)` | Normalized target distance |
| `velocity` | `(N, 2)` | Optional velocity input |
| `obstacle` | `(N, 3)` | Optional left/center/right obstacle-distance vector |
| `reward` | `(N,)` | Online reward or offline relabeled reward |
| `is_first`, `is_last`, `is_terminal` | `(N,)` | Episode flags |

## Reward Function

Relevant files:

- Reward configuration: `configs/multi_target_navigation.yaml`, `configs/reward_config_v10.yaml`
- Online reward computation: `colcon_ws/src/jackal_dreamer_ros/jackal_dreamer_ros/utils/multi_target_manager.py`
- Offline reward relabeling: `training/recalculate_rewards.py`

Distance thresholds include the approximate `0.17m` offset from the RealSense camera to the Jackal front bumper. In other words, configured distance thresholds are bumper-space expectations plus the camera offset.

### Reward Terms

| Category | Parameter | Current value | Description |
| --- | --- | --- | --- |
| Goal progress | `distance_scale` | `15.0` | Distance progress reward, `delta_d * scale` |
| Goal progress | `progress_bonus` | `2.0` | Extra reward for significant progress |
| Goal progress | `backtrack_penalty` | `0.5` | Penalty for moving away from the target |
| Arrival | `waypoint_reward` | `50.0` | Intermediate target reward |
| Arrival | `final_goal_reward` | `100.0` | Final target reward |
| Arrival | `all_targets_bonus` | `100.0` | Bonus for completing all targets |
| Arrival | `goal_threshold` | `0.77m` | Approximately `0.60m` bumper distance |
| Heading | `heading_reward_scale` | `2.0` | Reward for facing the target |
| Heading | `heading_suppress_distance` | `0.97m` | Suppresses heading reward near front obstacles |
| Obstacle | `collision_distance` | `0.32m` | Approximately `0.15m` bumper distance |
| Obstacle | `danger_distance` | `0.47m` | Approximately `0.30m` bumper distance |
| Obstacle | `warning_distance` | `0.77m` | Approximately `0.60m` bumper distance |
| Obstacle | `collision_penalty` | `20.0` | Hard penalty in collision zone |
| Time | `time_penalty` | `0.01` | Per-step time penalty |
| Time | `no_target_penalty` | `0.1` | Penalty when the target is not detected |

### Obstacle Penalty

The online and offline reward code supports an exponential obstacle penalty:

```text
penalty = exp_base * exp(-exp_decay * distance)

distance(m)  0.1   0.2   0.3   0.5   0.8   1.0
penalty      36    22    13    5     1     0.4   # typical scale with exp_base=60, exp_decay=5
```

The design keeps a small long-range penalty for early avoidance, grows quickly at close range, and remains smooth enough for learning. Single-step penalties are capped so that obstacle penalties do not completely dominate target rewards.

### Special Mechanisms

- Distance smoothing: EMA smoothing and bounded per-step change reduce depth-noise reward spikes.
- Odometry consistency check: depth changes are compared against robot motion; inconsistent jumps can be treated as depth anomalies, which helps with glass-door depth penetration.
- Arrival condition: a target must be visually detected and closer than the configured threshold.
- Heading suppression: when a front obstacle is too close, target-heading reward is reduced or inverted to avoid rewarding collision-prone motion.
- Near-goal obstacle suppression: obstacle penalties are reduced near wall-mounted targets, while a minimum penalty ratio is preserved.
- 3D projected obstacle detection: depth-gradient edges are projected into horizontal offsets, and only obstacles inside the robot width plus safety margin are considered.
- Adaptive ArUco processing: marker processing adjusts to detection conditions.
- ArUco distance estimation: OpenCV `solvePnP` estimates 3D marker pose from marker size and four image corners, without relying on depth images.

## Target Position Memory

In multi-room tasks, the odometry origin can change across runs, so fixed global target coordinates are brittle. The project stores relative relationships between targets:

- After reaching target A, record the relative distance and angle from A to B.
- When starting from A again, estimate B using the arrival heading at A plus the stored relative angle.
- If B is not visible, the relation provides a temporary estimate; when B is observed again, the relation is refreshed.
- The real `configs/target_positions.yaml` may contain private lab layout information and is ignored by Git. The repository includes `configs/target_positions.example.yaml` only.

Relative-position logging can be enabled with:

```bash
export JACKAL_DREAMER_REL_POS_LOG=1
export JACKAL_DREAMER_REL_POS_LOG_INTERVAL=50
export JACKAL_DREAMER_REL_POS_LOG_INTERVAL_SEC=0
```

## Video Recording

Data collection uses a mixed recording strategy to balance visual quality, runtime overhead, and transfer size:

| Video type | Method | Output resolution | Notes |
| --- | --- | --- | --- |
| Detection | Real-time write | `640x480` | High-resolution annotated ArUco/obstacle view |
| RGB | Real-time write | `640x480` | High-resolution camera image |
| Depth | Buffered then generated offline | `640x480` | Depth rendering is relatively slow, so it is kept off the real-time path |

Training uses compact `64x64` images stored in `.pkl` files. High-resolution videos are for debugging and presentation and are not published as datasets in this repository.

## DreamerV3 Inputs and Outputs

Observation:

| Field | Shape | Type | Description |
| --- | --- | --- | --- |
| `image` | `(64, 64, C)` | `uint8` | Default RGBD uses `C=4`; RGB or other channel counts are supported if training and inference match |
| `goal_vector` | `(2,)` | `float32` | Target direction vector, roughly in `[-1, 1]` |
| `goal_distance` | `(1,)` | `float32` | Normalized target distance in `[0, 1]` |
| `velocity` | `(2,)` | `float32` | Optional velocity input |
| `obstacle` | `(3,)` | `float32` | Optional left/center/right obstacle-distance input |

Action:

| Field | Shape | Type | Description |
| --- | --- | --- | --- |
| `action` | `(2,)` | `float32` | Normalized `[linear_velocity, angular_velocity]`, mapped to robot velocity limits during deployment |

The open-source layout uses `algorithms/dreamerv3`. The local DreamerV3 integration is limited to Jackal observation spaces, RGBD channel support, TensorBoard GIF visualization channel handling, and checkpoint key compatibility. It does not include private algorithm variants.

## Basic Commands

Set up dependencies:

```bash
./scripts/setup_env.sh
./scripts/offline_setup_env.sh
```

Collect data:

```bash
./scripts/launch_collect.sh --targets "0,1" --episodes 5
```

Train DreamerV3 offline:

```bash
./scripts/offline_train.sh --data-dir output/datasets/example --steps 2000000
```

Deploy a trained checkpoint:

```bash
./scripts/launch_deploy.sh \
  --checkpoint output/runs/example_run \
  --targets "0,1"
```

Remote sync is configured through environment variables instead of hard-coded server addresses:

```bash
export SYNC_SERVER=user@example.com:/remote/path/jackal_dreamer
./scripts/sync.sh list remote
```

## Open-Source Notes

- Do not commit real `.env` files, server addresses, passwords, SSH configuration, datasets, checkpoints, YOLO weights, deployment logs, or real `target_positions.yaml` files.
- If publishing from an existing private repository, clean Git history first. Removing files from the current worktree does not remove sensitive content from previous commits.
- DreamerV3 third-party code keeps its original MIT license notice under `algorithms/dreamerv3/LICENSE`.

## License

MIT License. See `LICENSE`.
