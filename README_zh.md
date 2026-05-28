# Jackal DreamerV3 导航

[English](README.md)

基于 DreamerV3 的 Jackal UGV 连续多目标避障导航项目。项目面向真实机器人部署：ROS2 负责传感器、感知、控制和数据采集，JAX/DreamerV3 负责离线训练和推理。开源版本只保留 `algorithms/dreamerv3`，不包含私有实验算法、训练数据、checkpoint、部署日志、真实场地目标坐标或模型权重。

## 演示

多目标导航和避障演示：

<table>
  <tr>
    <td align="center"><img src="assets/01.gif" width="240" alt="Jackal multi-target navigation demo"><br>多目标导航场景</td>
    <td align="center"><img src="assets/23.gif" width="380" alt="Jackal obstacle avoidance demo"><br>窄通道与障碍物场景</td>
  </tr>
</table>

数据采集时的传感器视图：

| RGB | Depth | Detection |
| --- | --- | --- |
| <img src="assets/ep0000_rgb.gif" width="260" alt="RGB stream"> | <img src="assets/ep0000_depth.gif" width="260" alt="Depth stream"> | <img src="assets/ep0000_detection.gif" width="260" alt="Detection stream"> |

## 硬件

- Clearpath Jackal UGV
- Jetson Orin NX 16G + JetPack 6.x，或其他可运行 ROS2/JAX 的车载计算平台
- Intel RealSense D435i
- ArUco markers，用于目标定位
- 可选：YOLO 权重用于额外障碍物/物体检测，权重文件不随仓库发布

## 任务

场景特点：

- 多房间、多目标，每个房间或区域有一个目标点。
- 到达一个目标点后，机器人通常不能直接看到下一个目标点，需要转向或前进一小段后重新观察。
- 路途中有静态或动态障碍物，需要在接近目标的同时保持安全距离。
- 目标点可能在转角、遮挡或近距离贴墙时暂时从相机视野中消失。

典型流程：

- 先用键盘控制小车收集轨迹和环境数据。
- 将数据同步到训练机进行 DreamerV3 离线训练。
- 将训练好的 checkpoint 同步回小车，在真实环境中纯推理部署。
- 数据收集是通用功能，既可以通过键盘人工采集，也可以在模型推理过程中继续采集。

## 架构

项目采用双进程架构，通过 ZeroMQ 通信：

```text
ROS2 process (.venv_310)          JAX process (.venv_311)
├── RGB/depth/odom/IMU            ├── DreamerV3 model
├── ArUco/YOLO/depth processing ─►├── Inference server
├── Bridge and data collection ◄──└── Action generation
└── Episode data (*.pkl)
```

ZeroMQ 端口由 `configs/*.yaml` 配置：

- observation: `5555`
- action: `5556`
- control: `5557`

## 目录结构

```text
Jackal-Dreamer/
├── algorithms/dreamerv3/     # vendored DreamerV3 源码
├── assets/                   # README 演示 GIF
├── aruco_markers/            # 示例 ArUco marker 图片
├── colcon_ws/                # ROS2 功能包
├── configs/                  # 导航、奖励、示例目标位置配置
├── jax_inference/            # JAX 推理服务和 Dreamer policy wrapper
├── scripts/                  # 环境、采集、训练、部署、同步脚本
├── shared/                   # ZeroMQ 协议和共享配置
├── tools/                    # 数据处理、分析和增强工具
└── training/                 # 离线数据加载与训练入口
```

`output/`、`yolo/weights/`、`configs/target_positions.yaml`、checkpoint、日志、视频、ROS bag 等均被 `.gitignore` 排除。

## 数据收集

收集的完整数据文件通常为 `nav_episode_xxxx.pkl`。核心字段如下：

| 类别 | 字段 | 说明 |
| --- | --- | --- |
| 核心 | `image`, `depth`, `action`, `reward` | RGB/深度图、动作、奖励 |
| 目标 | `goal_vector`, `goal_distance` | 目标方向和距离 |
| 状态 | `position`, `velocity` | 里程计位置和速度 |
| IMU | `imu_linear_acc`, `imu_angular_vel` | 加速度、角速度 |
| ArUco | `aruco_id`, `aruco_corners`, `aruco_distance_raw` | marker 检测原始数据 |
| 其他 | `timestamp`, `dt`, `reward_breakdown` | 时间戳、时间间隔、奖励分解 |

预处理后会精简为训练必需字段，例如：

| 字段 | 形状 | 说明 |
| --- | --- | --- |
| `image` | `(N, 64, 64, C)` | 训练图像，默认 RGBD 时 `C=4` |
| `action` | `(N, 2)` | 线速度和角速度命令 |
| `goal_vector` | `(N, 2)` | 归一化目标方向 |
| `goal_distance` | `(N, 1)` | 归一化目标距离 |
| `velocity` | `(N, 2)` | 可选速度输入 |
| `obstacle` | `(N, 3)` | 可选左/中/右障碍物距离向量 |
| `reward` | `(N,)` | 在线或离线重算奖励 |
| `is_first`, `is_last`, `is_terminal` | `(N,)` | episode 标记 |

## 奖励函数

相关文件：

- 奖励参数配置：`configs/multi_target_navigation.yaml`、`configs/reward_config_v10.yaml`
- 在线奖励计算：`colcon_ws/src/jackal_dreamer_ros/jackal_dreamer_ros/utils/multi_target_manager.py`
- 离线奖励重计算：`training/recalculate_rewards.py`

距离阈值说明：RealSense 相机距离 Jackal 前保险杠约 `0.17m`，配置中的距离阈值按“保险杠期望距离 + 0.17m”设置。

### 奖励项

| 类别 | 参数 | 当前值 | 说明 |
| --- | --- | --- | --- |
| 目标进步 | `distance_scale` | `15.0` | 接近目标的距离变化 `delta_d * scale` |
| 目标进步 | `progress_bonus` | `2.0` | 显著进步额外奖励 |
| 目标进步 | `backtrack_penalty` | `0.5` | 远离目标惩罚 |
| 到达奖励 | `waypoint_reward` | `50.0` | 到达中间目标点 |
| 到达奖励 | `final_goal_reward` | `100.0` | 到达最终目标 |
| 到达奖励 | `all_targets_bonus` | `100.0` | 完成全部目标 |
| 到达判定 | `goal_threshold` | `0.77m` | 保险杠距离约 `0.60m` |
| 朝向 | `heading_reward_scale` | `2.0` | 朝向目标方向奖励 |
| 朝向 | `heading_suppress_distance` | `0.97m` | 前方有障碍物时抑制朝向奖励 |
| 障碍物 | `collision_distance` | `0.32m` | 保险杠距离约 `0.15m` |
| 障碍物 | `danger_distance` | `0.47m` | 保险杠距离约 `0.30m` |
| 障碍物 | `warning_distance` | `0.77m` | 保险杠距离约 `0.60m` |
| 障碍物 | `collision_penalty` | `20.0` | 碰撞区硬惩罚 |
| 时间 | `time_penalty` | `0.01` | 每步时间惩罚 |
| 时间 | `no_target_penalty` | `0.1` | 未检测到目标惩罚 |

### 障碍物惩罚

当前在线与离线奖励都支持指数型障碍物惩罚：

```text
penalty = exp_base * exp(-exp_decay * distance)

距离(m)  0.1   0.2   0.3   0.5   0.8   1.0
惩罚     36    22    13    5     1     0.4   # exp_base=60, exp_decay=5 时的量级
```

设计目的：

- 远处给轻微惩罚，引导机器人提前避障。
- 近处惩罚快速增长，形成安全边界。
- 使用平滑函数，避免分段阈值带来的学习不连续。
- 单步惩罚设有上限，避免障碍物惩罚完全压过目标奖励。

### 特殊机制

- 距离平滑：EMA 平滑 + 单步变化限制，降低深度噪声造成的奖励抖动。
- 里程计一致性检查：比较深度测量变化与机器人运动量，当差异过大时判定为深度异常，可用于缓解玻璃门等深度穿透问题。
- 到达判定：视觉检测到目标且距离小于阈值。
- 朝向奖励抑制：前方障碍物过近时降低或反转朝向奖励，避免“为了朝向目标而撞向障碍物”。
- 目标贴墙抑制：目标距离较近时降低障碍物惩罚，但保留最小惩罚比例，避免贴墙目标导致奖励冲突。
- 3D 投影障碍物检测：基于深度梯度检测障碍物边缘，根据实际深度计算水平偏移，只关注车身宽度加安全余量内的障碍物。
- ArUco 自适应检测：根据目标检测情况调整处理策略。
- ArUco 距离估算：使用 OpenCV `solvePnP`，由 marker 物理尺寸和四角点像素坐标估计相机到 marker 的 3D 位姿，不依赖深度图。

## 目标位置记忆

多房间任务中，odom 坐标系原点会随启动位置变化，因此不能长期依赖固定全局坐标。项目使用目标间相对关系来增强跨房间导航：

- 到达目标 A 后，记录 A 到 B 的相对距离和相对角度。
- 下次从 A 出发时，用到达 A 时的朝向加相对角度推算 B 的方向。
- 当 B 不可见时，先使用关系估计；B 再次被视觉观测到后更新关系。
- 真实 `configs/target_positions.yaml` 可能包含实验室布局信息，已被忽略；仓库只提供 `configs/target_positions.example.yaml`。

相关日志可通过环境变量控制：

```bash
export JACKAL_DREAMER_REL_POS_LOG=1
export JACKAL_DREAMER_REL_POS_LOG_INTERVAL=50
export JACKAL_DREAMER_REL_POS_LOG_INTERVAL_SEC=0
```

## 视频录制方案

采集时使用混合策略平衡清晰度、运行时开销和文件体积：

| 视频类型 | 方式 | 输出分辨率 | 说明 |
| --- | --- | --- | --- |
| Detection | 实时写入 | `640x480` | 高清，带 ArUco/障碍物标注 |
| RGB | 实时写入 | `640x480` | 高清原图 |
| Depth | 内存缓冲后离线生成 | `640x480` | 深度渲染较慢，不放在实时主路径 |

训练使用 `.pkl` 中的 `64x64` 图像，便于传输和离线训练；高清视频主要用于调试和论文/展示材料，不随仓库发布。

## DreamerV3 输入输出

Observation：

| 字段 | 形状 | 类型 | 说明 |
| --- | --- | --- | --- |
| `image` | `(64, 64, C)` | `uint8` | 默认 RGBD，`C=4`；也支持 RGB 或其他训练时一致的通道数 |
| `goal_vector` | `(2,)` | `float32` | 目标方向向量，范围约 `[-1, 1]` |
| `goal_distance` | `(1,)` | `float32` | 归一化目标距离，范围 `[0, 1]` |
| `velocity` | `(2,)` | `float32` | 可选速度输入 |
| `obstacle` | `(3,)` | `float32` | 可选左/中/右障碍物距离输入 |

Action：

| 字段 | 形状 | 类型 | 说明 |
| --- | --- | --- | --- |
| `action` | `(2,)` | `float32` | 归一化 `[linear_velocity, angular_velocity]`，部署时映射到机器人速度限制 |

开源版使用 `algorithms/dreamerv3`。本项目对 vendored DreamerV3 的集成主要围绕 Jackal 输入空间、RGBD 图像通道、TensorBoard GIF 可视化通道截取，以及 checkpoint 键名兼容；不包含私有算法变体。

## 常用命令

安装环境：

```bash
./scripts/setup_env.sh
./scripts/offline_setup_env.sh
```

采集数据：

```bash
./scripts/launch_collect.sh --targets "0,1" --episodes 5
```

离线训练：

```bash
./scripts/offline_train.sh --data-dir output/datasets/example --steps 2000000
```

部署 checkpoint：

```bash
./scripts/launch_deploy.sh \
  --checkpoint output/runs/example_run \
  --targets "0,1"
```

远程同步通过环境变量配置，不在脚本中写死服务器地址：

```bash
export SYNC_SERVER=user@example.com:/remote/path/jackal_dreamer
./scripts/sync.sh list remote
```

## 开源发布注意事项

- 不要提交真实 `.env`、服务器地址、密码、SSH 配置、数据集、checkpoint、YOLO 权重、部署日志或真实 `target_positions.yaml`。
- 如果从已有私有仓库公开发布，需要额外清理 Git 历史；删除当前工作区文件并不能移除历史提交中的敏感内容。
- DreamerV3 第三方代码保留原 MIT 许可证说明，详见 `algorithms/dreamerv3/LICENSE`。

## 许可证

MIT License. See `LICENSE`.
