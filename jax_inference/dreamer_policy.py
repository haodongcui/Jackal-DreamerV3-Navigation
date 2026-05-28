#!/usr/bin/env python3
"""
DreamerV3 策略封装

封装 DreamerV3 Agent 的推理接口。
"""

import time
import numpy as np
from typing import Dict, Any, Optional, Tuple

import cv2


class DreamerPolicy:
    """
    DreamerV3 策略封装
    
    提供简洁的推理接口，处理观测预处理和动作后处理。
    支持动作平滑，减少小车运动卡顿。
    """
    
    def __init__(
        self,
        agent,
        max_linear_vel: float = 1.2,
        max_angular_vel: float = 2.0,
        deterministic: bool = True,
        image_size: Tuple[int, int] = (64, 64),
        image_channels: int = 4,  # 图像通道数 (3=RGB, 4=RGBD)
        use_velocity: bool = False,  # 是否使用速度输入
        use_obstacle: bool = False,  # 是否使用障碍物距离向量 (3,)
        # 动作平滑参数
        smooth_alpha: float = 0.3,  # EMA 平滑系数，越小越平滑 (0.1-0.5)
        max_linear_acc: float = 0.5,  # 最大线加速度 m/s²
        max_angular_acc: float = 1.0,  # 最大角加速度 rad/s²
        enable_smoothing: bool = True,  # 是否启用平滑
    ):
        """
        初始化策略
        
        Args:
            agent: DreamerV3 Agent 实例
            max_linear_vel: 最大线速度
            max_angular_vel: 最大角速度
            deterministic: 是否使用确定性策略
            image_size: 输入图像尺寸
            image_channels: 图像通道数 (3=RGB, 4=RGBD)
            use_velocity: 是否使用速度作为输入
            smooth_alpha: EMA 平滑系数 (0-1)，越小越平滑
            max_linear_acc: 最大线加速度限制
            max_angular_acc: 最大角加速度限制
            enable_smoothing: 是否启用动作平滑
        """
        self.agent = agent
        self.max_linear_vel = max_linear_vel
        self.max_angular_vel = max_angular_vel
        self.deterministic = deterministic
        self.image_size = image_size
        self.image_channels = image_channels
        self.use_velocity = use_velocity
        self.use_obstacle = use_obstacle
        
        # 动作平滑参数
        self.smooth_alpha = smooth_alpha
        self.max_linear_acc = max_linear_acc
        self.max_angular_acc = max_angular_acc
        self.enable_smoothing = enable_smoothing
        
        # 状态
        self._state = None
        self._step_count = 0

        self.last_obs = None
        self.last_action = None
        
        # 动作平滑状态
        self._last_linear_vel = 0.0
        self._last_angular_vel = 0.0
        self._last_time = None
        
        print(f"DreamerPolicy 初始化: 图像通道数={image_channels}, "
              f"速度输入={'启用' if use_velocity else '禁用'}, "
              f"障碍物输入={'启用' if use_obstacle else '禁用'}, "
              f"动作平滑={'启用' if enable_smoothing else '禁用'}")
    
    def reset(self):
        """重置策略状态"""
        self._state = None
        self._step_count = 0
        self.last_obs = None
        self.last_action = None
        # 重置动作平滑状态
        self._last_linear_vel = 0.0
        self._last_angular_vel = 0.0
        self._last_time = None
    
    def preprocess_image(self, rgb: np.ndarray, depth: np.ndarray = None) -> np.ndarray:
        """
        预处理图像，根据配置生成 RGB (3通道) 或 RGBD (4通道) 图像
        
        Args:
            rgb: RGB 图像 (H, W, 3)
            depth: 深度图 (H, W) float32，单位：米
        
        Returns:
            预处理后的图像 (64, 64, C) uint8，C=3 或 4
        """
        # 缩放 RGB
        if rgb.shape[:2] != self.image_size:
            rgb = cv2.resize(
                rgb, 
                self.image_size, 
                interpolation=cv2.INTER_AREA
            )
        rgb = rgb.astype(np.uint8)
        
        # 如果只需要 RGB (3通道)，直接返回
        if self.image_channels == 3:
            return rgb
        
        # 需要 RGBD (4通道)，处理深度图
        if depth is not None:
            # 缩放深度图
            if depth.shape[:2] != self.image_size:
                depth = cv2.resize(
                    depth,
                    self.image_size,
                    interpolation=cv2.INTER_NEAREST
                )
            
            # 将深度转换为 uint8 [0, 255]
            # 使用 10m 作为最大距离（与数据收集一致）
            max_depth = 10.0
            depth_normalized = np.clip(depth / max_depth, 0, 1)
            depth_uint8 = (depth_normalized * 255).astype(np.uint8)
        else:
            # 无深度时用 0 填充
            depth_uint8 = np.zeros(self.image_size, dtype=np.uint8)
        
        # 拼接为 RGBD (64, 64, 4)
        rgbd = np.concatenate([rgb, depth_uint8[..., None]], axis=-1)
        
        return rgbd
    
    def prepare_observation(
        self,
        rgb_image: np.ndarray,
        depth_image: np.ndarray,
        goal_vector: np.ndarray,
        goal_distance: float,
        velocity: np.ndarray = None,
        obstacle: np.ndarray = None,
        is_first: bool = False
    ) -> Dict[str, np.ndarray]:
        """
        准备观测字典
        
        Args:
            rgb_image: RGB 图像
            depth_image: 深度图 (H, W) float32，单位：米
            goal_vector: 归一化目标方向向量 [x, y]
            goal_distance: 归一化目标距离 [0, 1]
            velocity: 归一化速度 [linear, angular]，范围 [-1, 1]（仅当 use_velocity=True 时使用）
            obstacle: 归一化障碍物距离向量 [left, center, right]，范围 [0, 1]（仅当 use_obstacle=True 时使用）
            is_first: 是否是回合开始
        
        Returns:
            DreamerV3 观测字典
        """
        # 预处理图像（RGB + Depth -> RGBD）
        image = self.preprocess_image(rgb_image, depth_image)
        
        # 构建观测
        obs = {
            'image': image[None],  # 添加 batch 维度, (1, 64, 64, 4)
            'goal_vector': np.array([[goal_vector[0], goal_vector[1]]], dtype=np.float32),
            'goal_distance': np.array([[goal_distance]], dtype=np.float32),
            'is_first': np.array([is_first]),
            'is_last': np.array([False]),
            'is_terminal': np.array([False]),
            'reward': np.array([0.0], dtype=np.float32),  # 推理时 reward 不使用，但 Agent 需要此字段
        }
        
        # 可选：添加速度输入
        if self.use_velocity:
            if velocity is None:
                velocity = np.zeros(2, dtype=np.float32)
            obs['velocity'] = np.array([[velocity[0], velocity[1]]], dtype=np.float32)

        if self.use_obstacle:
            if obstacle is None:
                obstacle = np.ones(3, dtype=np.float32)
            obstacle = np.asarray(obstacle, dtype=np.float32).reshape(3,)
            obs['obstacle'] = np.array([[obstacle[0], obstacle[1], obstacle[2]]], dtype=np.float32)
        
        return obs
    
    def infer(
        self,
        rgb_image: np.ndarray,
        depth_image: np.ndarray,
        goal_vector: np.ndarray,
        goal_distance: float,
        velocity: np.ndarray = None,
        obstacle: np.ndarray = None,
        is_first: bool = False
    ) -> Tuple[float, float, float, Dict[str, Any]]:
        """
        推理动作
        
        Args:
            rgb_image: RGB 图像
            depth_image: 深度图 (H, W) float32，单位：米
            goal_vector: 目标方向向量
            goal_distance: 目标距离
            velocity: 归一化速度 [linear, angular]（仅当 use_velocity=True 时使用）
            obstacle: 归一化障碍物距离向量 [left, center, right]（仅当 use_obstacle=True 时使用）
            is_first: 是否是回合开始
        
        Returns:
            (linear_vel, angular_vel, inference_time_ms, debug_info)
        """
        start_time = time.time()
        
        # 准备观测
        obs = self.prepare_observation(
            rgb_image, depth_image, goal_vector, goal_distance, velocity, obstacle, is_first
        )

        # 为在线适配保存最近一次观测（去掉 batch 维度，按时间步的单帧格式存储）
        try:
            self.last_obs = {
                k: (np.asarray(v)[0] if isinstance(v, np.ndarray) and v.shape[0] == 1 else np.asarray(v))
                for k, v in obs.items()
            }
        except Exception:
            self.last_obs = None
        
        # 推理
        if self._state is None or is_first:
            # 初始化 policy carry（状态）
            self._state = self.agent.init_policy(1)
        
        # 获取动作
        # policy(carry, obs, mode) 返回 (carry, act, out)
        self._state, action, _ = self.agent.policy(
            self._state,
            obs, 
            mode='eval' if self.deterministic else 'train'
        )

        try:
            act_arr = np.asarray(action['action'], dtype=np.float32)
            if act_arr.ndim >= 2:
                self.last_action = act_arr[0]
            else:
                self.last_action = act_arr
        except Exception:
            self.last_action = None
        
        # 提取动作值
        raw_action = np.asarray(action['action'][0], dtype=np.float32)  # 移除 batch 维度
        
        # 缩放到实际速度范围
        linear_vel = float(raw_action[0]) * self.max_linear_vel
        angular_vel = float(raw_action[1]) * self.max_angular_vel
        
        # 裁剪
        linear_vel = np.clip(linear_vel, -self.max_linear_vel, self.max_linear_vel)
        angular_vel = np.clip(angular_vel, -self.max_angular_vel, self.max_angular_vel)

        pre_smooth_action = np.array([linear_vel, angular_vel], dtype=np.float32)
        
        acc_limited_action = None
        smooth_dt = 0.0

        # 动作平滑
        if self.enable_smoothing:
            linear_vel, angular_vel, acc_limited_action, smooth_dt = self._smooth_action(linear_vel, angular_vel)
        
        inference_time_ms = (time.time() - start_time) * 1000
        
        self._step_count += 1

        debug_info = {
            'raw_action': raw_action,
            'pre_smooth_action': pre_smooth_action,
            'acc_limited_action': acc_limited_action,
            'smoothed_action': np.array([linear_vel, angular_vel], dtype=np.float32),
            'smooth_dt': float(smooth_dt),
            'smooth_alpha': float(self.smooth_alpha),
            'max_linear_acc': float(self.max_linear_acc),
            'max_angular_acc': float(self.max_angular_acc),
            'smoothing_enabled': bool(self.enable_smoothing),
        }

        return linear_vel, angular_vel, inference_time_ms, debug_info
    
    def _smooth_action(self, linear_vel: float, angular_vel: float) -> Tuple[float, float, np.ndarray, float]:
        """
        动作平滑 - 使用 EMA + 加速度限制
        
        结合两种方法：
        1. 指数移动平均 (EMA): 平滑动作变化
        2. 加速度限制: 防止动作跳变
        
        Args:
            linear_vel: 原始线速度
            angular_vel: 原始角速度
        
        Returns:
            (linear_vel_smooth, angular_vel_smooth, acc_limited_action, dt)
        """
        current_time = time.time()
        
        # 计算时间间隔
        if self._last_time is not None:
            dt = current_time - self._last_time
            dt = max(dt, 0.01)  # 最小 10ms，防止除零
        else:
            dt = 0.1  # 默认 100ms
        
        # 1. 加速度限制
        max_linear_delta = self.max_linear_acc * dt
        max_angular_delta = self.max_angular_acc * dt
        
        linear_delta = linear_vel - self._last_linear_vel
        angular_delta = angular_vel - self._last_angular_vel
        
        # 限制变化量
        linear_delta = np.clip(linear_delta, -max_linear_delta, max_linear_delta)
        angular_delta = np.clip(angular_delta, -max_angular_delta, max_angular_delta)
        
        linear_vel_acc_limited = self._last_linear_vel + linear_delta
        angular_vel_acc_limited = self._last_angular_vel + angular_delta

        acc_limited_action = np.array([linear_vel_acc_limited, angular_vel_acc_limited], dtype=np.float32)
        
        # 2. EMA 平滑
        # smoothed = alpha * new + (1 - alpha) * old
        linear_vel_smooth = (self.smooth_alpha * linear_vel_acc_limited + 
                            (1 - self.smooth_alpha) * self._last_linear_vel)
        angular_vel_smooth = (self.smooth_alpha * angular_vel_acc_limited + 
                             (1 - self.smooth_alpha) * self._last_angular_vel)
        
        # 更新状态
        self._last_linear_vel = linear_vel_smooth
        self._last_angular_vel = angular_vel_smooth
        self._last_time = current_time

        return linear_vel_smooth, angular_vel_smooth, acc_limited_action, float(dt)
    
    @property
    def step_count(self) -> int:
        return self._step_count
    
    def warmup(self):
        """
        预热推理 - 触发 JIT 编译
        
        在主循环开始前调用，避免第一次推理时的长时间延迟。
        """
        print("预热推理（JIT 编译）...")
        import time
        start = time.time()
        
        # 创建虚拟观测（goal_distance 应为归一化值 [0, 1]）
        dummy_rgb = np.zeros((64, 64, 3), dtype=np.uint8)
        dummy_depth = np.zeros((64, 64), dtype=np.float32)
        dummy_goal_vector = np.array([1.0, 0.0], dtype=np.float32)
        dummy_goal_distance = 0.5  # 归一化值，不是米
        dummy_velocity = np.array([0.0, 0.0], dtype=np.float32) if self.use_velocity else None
        dummy_obstacle = np.array([1.0, 1.0, 1.0], dtype=np.float32) if self.use_obstacle else None
        
        # 运行一次推理触发 JIT 编译
        self.infer(
            rgb_image=dummy_rgb,
            depth_image=dummy_depth,
            goal_vector=dummy_goal_vector,
            goal_distance=dummy_goal_distance,
            velocity=dummy_velocity,
            obstacle=dummy_obstacle,
            is_first=True
        )
        
        # 重置状态（包括动作平滑状态）
        self.reset()
        
        elapsed = time.time() - start
        print(f"✓ 预热完成（耗时 {elapsed:.1f}s）")
        if self.enable_smoothing:
            print(f"  动作平滑: alpha={self.smooth_alpha}, max_acc=({self.max_linear_acc}, {self.max_angular_acc})")
