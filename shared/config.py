#!/usr/bin/env python3
"""
共享配置模块

ROS2 进程和 JAX 推理进程共用的配置。
"""

import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, Tuple, Dict, Any, List
import yaml


# ============================================================
# 默认路径配置
# ============================================================

PROJECT_ROOT = Path(__file__).parent.parent
OUTPUT_DIR = PROJECT_ROOT / "output"
DATA_DIR = OUTPUT_DIR / "data" / "navigation"
RUNS_DIR = OUTPUT_DIR / "runs"
CONFIGS_DIR = PROJECT_ROOT / "configs"


def get_project_root() -> Path:
    """获取项目根目录"""
    return PROJECT_ROOT


def get_output_dir() -> Path:
    """获取输出目录"""
    return OUTPUT_DIR


def get_data_dir() -> Path:
    """获取数据目录"""
    return DATA_DIR


def get_runs_dir() -> Path:
    """获取训练运行目录"""
    return RUNS_DIR


# ============================================================
# 配置数据类
# ============================================================

@dataclass
class ZMQConfig:
    """ZeroMQ 通信配置"""
    obs_port: int = 5555           # 观测推送端口
    action_port: int = 5556        # 动作请求端口
    control_port: int = 5557       # 控制消息端口
    host: str = "localhost"        # 主机地址
    timeout_ms: int = 30000        # 超时时间 (ms) - 增加到 30 秒，以应对首次 JIT 编译
    
    @property
    def obs_addr(self) -> str:
        return f"tcp://{self.host}:{self.obs_port}"
    
    @property
    def action_addr(self) -> str:
        return f"tcp://{self.host}:{self.action_port}"
    
    @property
    def control_addr(self) -> str:
        return f"tcp://{self.host}:{self.control_port}"


@dataclass
class RobotConfig:
    """机器人配置"""
    namespace: str = "j100_0000"
    max_linear_vel: float = 0.15      # 降低最大线速度，便于相机清晰捕捉
    max_angular_vel: float = 0.3      # 降低最大角速度
    control_freq: int = 10
    
    # ROS 话题
    @property
    def topic_cmd_vel(self) -> str:
        return f"/{self.namespace}/cmd_vel"
    
    @property
    def topic_image(self) -> str:
        return f"/{self.namespace}/sensors/camera_0/color/image"
    
    @property
    def topic_depth(self) -> str:
        return f"/{self.namespace}/sensors/camera_0/depth/image"
    
    @property
    def topic_odom(self) -> str:
        # 使用 EKF 融合里程计（IMU + 轮式里程计），精度更高
        return f"/{self.namespace}/platform/odom/filtered"
    
    @property
    def topic_imu(self) -> str:
        """IMU 数据话题"""
        return f"/{self.namespace}/sensors/imu_0/data"
    
    @property
    def topic_joint_states(self) -> str:
        """关节状态话题（轮速/编码器）"""
        return f"/{self.namespace}/platform/joint_states"
    
    @property
    def topic_battery(self) -> str:
        """电池状态话题"""
        return f"/{self.namespace}/platform/mcu/status"


@dataclass
class TaskConfig:
    """任务配置"""
    name: str = "navigation"
    goal_position: Tuple[float, float] = (3.5, 3.5)
    start_position: Tuple[float, float] = (-3.5, -3.5)
    goal_threshold: float = 0.8
    max_steps: int = 500
    
    # 多目标导航配置
    multi_target: bool = False                    # 是否启用多目标模式
    target_aruco_ids: Tuple[int, ...] = ()        # ArUco ID 序列，按顺序访问
    loop_targets: bool = False                    # 是否循环访问目标
    max_steps_per_target: int = 200               # 每个目标最大步数
    
    # 目标位置持久化（多房间导航场景）
    positions_file: str = ""                      # 目标位置文件路径，空则使用默认
    auto_save_positions: bool = True              # 视觉检测到目标时自动保存位置
    load_positions_on_reset: bool = True          # 重置时加载预存的目标位置


@dataclass
class RewardConfig:
    """奖励配置 - v10 优化版本（针对目标贴墙场景）"""
    # ============ 距离相关 ============
    distance_scale: float = 5.0           # 距离进步奖励系数 (Δd × scale)
    progress_bonus: float = 0.5           # 显著进步(>5cm)额外奖励
    progress_threshold: float = 0.01      # 进步阈值（归一化空间）
    goal_reward: float = 100.0            # 到达单个目标奖励（单目标模式）
    goal_threshold: float = 0.08          # 到达判定阈值（归一化空间，0.08≈0.8m）
    
    # ============ 多目标奖励（递增式）============
    waypoint_base_reward: float = 100.0   # 第1个目标基础奖励
    waypoint_increment: float = 50.0      # 每个目标递增奖励（100→150→200→...）
    final_goal_bonus: float = 200.0       # 到达最终目标额外奖励
    all_targets_bonus: float = 500.0      # 完成所有目标额外奖励
    
    # 兼容旧代码
    waypoint_reward: float = 100.0        # 兼容：多目标中间点奖励
    final_goal_reward: float = 200.0      # 兼容：最终目标奖励
    
    # ============ 时间/效率惩罚 ============
    time_penalty: float = 0.02            # 每步时间惩罚
    no_target_penalty: float = 0.1        # 未检测到目标的惩罚
    backtrack_penalty: float = 0.5        # 回退惩罚（远离目标）
    
    # ============ 障碍物相关（v11 指数衰减版）============
    # 距离阈值（从近到远）- 扩大范围让小车更早避障
    collision_distance: float = 0.20      # [米] 碰撞距离（真正危险），原0.15
    danger_distance: float = 0.50         # [米] 危险距离（需要立即避让），原0.30
    warning_distance: float = 1.00        # [米] 警告距离（开始注意），原0.60
    min_safe_distance: float = 1.00       # [米] 安全距离阈值（兼容旧代码）
    
    # 惩罚系数（兼容旧代码）
    collision_penalty: float = 80.0       # 碰撞惩罚（硬底线），原50.0
    danger_penalty_scale: float = 10.0    # 危险区惩罚系数（反比例）- 旧模式用
    warning_penalty_scale: float = 2.0    # 警告区惩罚系数（线性）- 旧模式用
    obstacle_penalty_scale: float = 2.0   # 兼容旧代码
    
    # 指数衰减惩罚模式（v11 新增）
    use_exponential_penalty: bool = True  # 启用指数衰减惩罚
    exp_base_penalty: float = 60.0        # 指数衰减基础惩罚强度
    exp_decay_rate: float = 5.0           # 指数衰减速率（越大衰减越快）
    
    # 惩罚控制机制（v11.1 新增，防止累积惩罚过大）
    max_single_step_penalty: float = 15.0   # 单步最大惩罚（封顶）
    consecutive_penalty_decay: float = 0.7  # 连续停留惩罚衰减系数
    min_consecutive_ratio: float = 0.2      # 连续惩罚最低保留比例
    obstacle_distance_tolerance: float = 0.05  # 判定"同一位置"的距离容差(m)
    
    # 目标附近惩罚抑制（解决目标贴墙问题）
    goal_suppress_start: float = 1.0      # [米] 开始抑制惩罚的目标距离
    goal_suppress_min_penalty: float = 0.3  # 最小保留惩罚比例
    
    # ============ 动态障碍物（行人）相关 ============
    person_safe_distance: float = 1.2     # 对行人保持的安全距离 (m)
    person_penalty_scale: float = 5.0     # 接近行人的惩罚系数
    person_collision_penalty: float = 100.0  # 与行人碰撞的惩罚
    person_detected_caution: float = 0.2  # 检测到行人时的谨慎奖励
    
    # ============ 朝向相关 ============
    heading_reward_scale: float = 2.0     # 朝向对齐奖励系数
    smooth_turn_bonus: float = 0.1        # 平滑转向奖励
    turning_toward_target_scale: float = 1.0   # 朝向目标转向奖励
    turning_away_penalty_scale: float = 0.5    # 背离目标转向惩罚
    
    # 【安全机制】前方障碍物时抑制朝向奖励
    heading_suppress_distance: float = 0.8  # [米] 前方障碍物 < 此距离时抑制朝向奖励


@dataclass
class PerceptionConfig:
    """感知配置"""
    # YOLO 检测
    enable_yolo: bool = True
    yolo_model: str = "yolov8n.pt"      # YOLO 模型路径（默认使用预训练模型）
    target_classes: Tuple[str, ...] = ()  # 目标类别（空表示检测所有类别）
    confidence_threshold: float = 0.5
    yolo_device: str = "auto"
    
    # ArUco 标记检测（备选方案）
    enable_aruco: bool = False
    aruco_dictionary: str = "4x4_50"
    aruco_target_ids: Tuple[int, ...] = ()  # 目标标记 ID（空表示检测所有）
    
    # 深度处理
    enable_depth: bool = True
    max_depth_range: float = 10.0
    min_depth_range: float = 0.1
    
    # 图像尺寸
    image_width: int = 640
    image_height: int = 480


@dataclass
class CollectConfig:
    """数据收集配置"""
    save_dir: str = ""
    episodes: int = 20
    max_steps: int = 500
    description: str = ""  # 可选描述，用于数据集命名，如 "indoor", "lab", "outdoor"
    
    def __post_init__(self):
        if not self.save_dir:
            self.save_dir = str(get_data_dir())


@dataclass
class InferenceConfig:
    """推理配置"""
    checkpoint: str = ""              # checkpoint 路径，如 output/runs/xxx/ckpt
    gpu_mem_fraction: float = 0.3
    deterministic: bool = True
    start_paused: bool = True         # 启动时暂停，等待用户命令
    # 动作平滑参数
    enable_smoothing: bool = True     # 是否启用动作平滑
    smooth_alpha: float = 0.3         # EMA 平滑系数 (0.1-0.5)，越小越平滑
    max_linear_acc: float = 0.5       # 最大线加速度 m/s²
    max_angular_acc: float = 1.0      # 最大角加速度 rad/s²


@dataclass
class SharedConfig:
    """共享配置"""
    zmq: ZMQConfig = field(default_factory=ZMQConfig)
    robot: RobotConfig = field(default_factory=RobotConfig)
    task: TaskConfig = field(default_factory=TaskConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    perception: PerceptionConfig = field(default_factory=PerceptionConfig)
    collect: CollectConfig = field(default_factory=CollectConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    
    def update_from_dict(self, data: Dict[str, Any]):
        """从字典更新配置"""
        if 'zmq' in data:
            for k, v in data['zmq'].items():
                if hasattr(self.zmq, k):
                    setattr(self.zmq, k, v)
        
        if 'robot' in data:
            for k, v in data['robot'].items():
                if hasattr(self.robot, k):
                    setattr(self.robot, k, v)
        
        if 'task' in data:
            for k, v in data['task'].items():
                if hasattr(self.task, k):
                    setattr(self.task, k, v)
        
        if 'reward' in data:
            for k, v in data['reward'].items():
                if hasattr(self.reward, k):
                    setattr(self.reward, k, v)
        
        if 'perception' in data:
            for k, v in data['perception'].items():
                if hasattr(self.perception, k):
                    if k == 'target_classes' and isinstance(v, list):
                        v = tuple(v)
                    setattr(self.perception, k, v)
        
        if 'collect' in data:
            for k, v in data['collect'].items():
                if hasattr(self.collect, k):
                    setattr(self.collect, k, v)
        
        if 'inference' in data:
            for k, v in data['inference'].items():
                if hasattr(self.inference, k):
                    setattr(self.inference, k, v)


def load_shared_config(config_path: Optional[str] = None) -> SharedConfig:
    """
    加载共享配置
    
    Args:
        config_path: 配置文件路径，为空时使用默认配置
    
    Returns:
        SharedConfig: 配置对象
    """
    config = SharedConfig()
    
    # 尝试默认配置文件
    if config_path is None:
        default_path = CONFIGS_DIR / "navigation.yaml"
        if default_path.exists():
            config_path = str(default_path)
    
    if config_path and Path(config_path).exists():
        with open(config_path, 'r') as f:
            data = yaml.safe_load(f)
        if data:
            config.update_from_dict(data)
    
    return config


def ensure_dirs():
    """确保必要目录存在"""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
