#!/usr/bin/env python3
"""
ZeroMQ 通信协议

定义 ROS2 进程和 JAX 推理进程之间的消息格式。
使用 msgpack 进行高效序列化。
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Dict, Any
import msgpack
import msgpack_numpy as m

# 注册 numpy 支持
m.patch()


@dataclass
class ObservationMessage:
    """
    观测消息（ROS2 -> JAX）
    
    包含机器人的感知数据和状态信息。
    """
    # 时间戳
    timestamp: float
    
    # 图像数据
    rgb_image: np.ndarray          # (H, W, 3) uint8
    depth_image: np.ndarray        # (H, W) float32, 单位：米
    
    # 目标信息
    goal_distance: float           # 目标距离，-1 表示未知
    goal_vector: np.ndarray        # 归一化的目标方向向量 [x, y]
    heading_to_target: float       # 相对于目标的朝向偏移 [-1, 1]
    target_detected: bool          # YOLO 是否检测到目标
    
    # 障碍物信息
    min_obstacle_distance: float   # 最近障碍物距离
    collision_risk: bool           # 是否有碰撞风险
    
    # 机器人状态
    position: np.ndarray           # [x, y, yaw]
    velocity: np.ndarray           # [linear, angular]
    
    # 回合控制
    is_first: bool = False         # 是否是回合开始
    episode_step: int = 0          # 当前回合步数
    
    # 扩展字段
    extra: Dict[str, Any] = field(default_factory=dict)
    
    def to_bytes(self) -> bytes:
        """序列化为字节"""
        data = {
            'timestamp': self.timestamp,
            'rgb_image': self.rgb_image,
            'depth_image': self.depth_image,
            'goal_distance': self.goal_distance,
            'goal_vector': self.goal_vector,
            'heading_to_target': self.heading_to_target,
            'target_detected': self.target_detected,
            'min_obstacle_distance': self.min_obstacle_distance,
            'collision_risk': self.collision_risk,
            'position': self.position,
            'velocity': self.velocity,
            'is_first': self.is_first,
            'episode_step': self.episode_step,
            'extra': self.extra,
        }
        return msgpack.packb(data)
    
    @classmethod
    def from_bytes(cls, data: bytes) -> 'ObservationMessage':
        """从字节反序列化"""
        d = msgpack.unpackb(data)
        return cls(
            timestamp=d['timestamp'],
            rgb_image=d['rgb_image'],
            depth_image=d['depth_image'],
            goal_distance=d['goal_distance'],
            goal_vector=d['goal_vector'],
            heading_to_target=d['heading_to_target'],
            target_detected=d['target_detected'],
            min_obstacle_distance=d['min_obstacle_distance'],
            collision_risk=d['collision_risk'],
            position=d['position'],
            velocity=d['velocity'],
            is_first=d.get('is_first', False),
            episode_step=d.get('episode_step', 0),
            extra=d.get('extra', {}),
        )


@dataclass
class ActionMessage:
    """
    动作消息（JAX -> ROS2）
    
    包含推理得到的控制命令。
    """
    # 时间戳
    timestamp: float
    
    # 控制命令
    linear_vel: float              # 线速度 [m/s]
    angular_vel: float             # 角速度 [rad/s]
    
    # 可选：原始动作（未缩放）
    raw_action: Optional[np.ndarray] = None

    pre_smooth_action: Optional[np.ndarray] = None
    acc_limited_action: Optional[np.ndarray] = None
    smoothed_action: Optional[np.ndarray] = None

    smooth_dt: float = 0.0
    smooth_alpha: float = 0.0
    max_linear_acc: float = 0.0
    max_angular_acc: float = 0.0
    
    # 推理信息
    inference_time_ms: float = 0.0  # 推理耗时
    
    def to_bytes(self) -> bytes:
        """序列化为字节"""
        data = {
            'timestamp': self.timestamp,
            'linear_vel': self.linear_vel,
            'angular_vel': self.angular_vel,
            'raw_action': self.raw_action,
            'pre_smooth_action': self.pre_smooth_action,
            'acc_limited_action': self.acc_limited_action,
            'smoothed_action': self.smoothed_action,
            'smooth_dt': self.smooth_dt,
            'smooth_alpha': self.smooth_alpha,
            'max_linear_acc': self.max_linear_acc,
            'max_angular_acc': self.max_angular_acc,
            'inference_time_ms': self.inference_time_ms,
        }
        return msgpack.packb(data)
    
    @classmethod
    def from_bytes(cls, data: bytes) -> 'ActionMessage':
        """从字节反序列化"""
        d = msgpack.unpackb(data)
        return cls(
            timestamp=d['timestamp'],
            linear_vel=d['linear_vel'],
            angular_vel=d['angular_vel'],
            raw_action=d.get('raw_action'),
            pre_smooth_action=d.get('pre_smooth_action'),
            acc_limited_action=d.get('acc_limited_action'),
            smoothed_action=d.get('smoothed_action'),
            smooth_dt=d.get('smooth_dt', 0.0),
            smooth_alpha=d.get('smooth_alpha', 0.0),
            max_linear_acc=d.get('max_linear_acc', 0.0),
            max_angular_acc=d.get('max_angular_acc', 0.0),
            inference_time_ms=d.get('inference_time_ms', 0.0),
        )


@dataclass
class ControlMessage:
    """
    控制消息（双向）
    
    用于进程间的控制和同步。
    """
    # 消息类型
    msg_type: str  # "start", "stop", "reset", "status", "shutdown"
    
    # 可选参数
    params: Dict[str, Any] = field(default_factory=dict)
    
    def to_bytes(self) -> bytes:
        """序列化为字节"""
        data = {
            'msg_type': self.msg_type,
            'params': self.params,
        }
        return msgpack.packb(data)
    
    @classmethod
    def from_bytes(cls, data: bytes) -> 'ControlMessage':
        """从字节反序列化"""
        d = msgpack.unpackb(data)
        return cls(
            msg_type=d['msg_type'],
            params=d.get('params', {}),
        )


# 消息类型常量
MSG_OBSERVATION = b'OBS'
MSG_ACTION = b'ACT'
MSG_CONTROL = b'CTL'


def pack_message(msg_type: bytes, payload: bytes) -> bytes:
    """打包消息（添加类型前缀）"""
    return msg_type + payload


def unpack_message(data: bytes):
    """解包消息"""
    msg_type = data[:3]
    payload = data[3:]
    
    if msg_type == MSG_OBSERVATION:
        return ObservationMessage.from_bytes(payload)
    elif msg_type == MSG_ACTION:
        return ActionMessage.from_bytes(payload)
    elif msg_type == MSG_CONTROL:
        return ControlMessage.from_bytes(payload)
    else:
        raise ValueError(f"Unknown message type: {msg_type}")
