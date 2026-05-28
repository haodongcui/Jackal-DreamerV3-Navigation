#!/usr/bin/env python3
"""
数据收集器模块

负责收集和保存训练数据。
支持扩展数据：IMU、轮速、电池状态等。
"""

import pickle
import time
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Any


class DataCollector:
    """
    数据收集器
    
    收集机器人运行过程中的数据，用于离线训练。
    支持完整的传感器数据收集。
    
    目录结构:
        save_dir/
        ├── data/           # pkl 数据文件
        │   └── nav_episode_xxxx.pkl
        ├── videos/         # 视频文件（由外部录制）
        │   ├── rgb.mp4
        │   ├── depth.mp4
        │   └── detection.mp4
        └── plots/          # 曲线图（由分析脚本生成）
    """
    
    def __init__(self, save_dir: str, goal_position: tuple = (3.5, 3.5)):
        """
        初始化数据收集器
        
        Args:
            save_dir: 数据保存根目录
            goal_position: 目标位置
        """
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        # 创建子目录结构
        self.data_dir = self.save_dir / "data"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        self.goal_position = goal_position
        
        # 当前回合数据
        self._episode_data: Optional[Dict[str, List]] = None
        self._episode_count = 0
        self._step_count = 0
        self._episode_start_time = 0.0
        
        # 统计信息
        self._total_steps = 0
        self._total_reward = 0.0
        self._successful_episodes = 0
    
    def start_episode(self):
        """开始新回合"""
        self._episode_data = {
            # ============ 核心数据（训练必需）============
            'image': [],               # RGB 图像 (64, 64, 3) uint8
            'action': [],              # 期望动作 (2,) [-1, 1] 归一化后
            'reward': [],              # 奖励 float
            'goal_vector': [],         # 目标方向 (2,) [-1, 1] 归一化后
            'goal_distance': [],       # 目标距离 (1,) [0, 1] 归一化后
            'is_first': [],            # 回合开始标志
            'is_last': [],             # 回合结束标志
            'is_terminal': [],         # 成功终止标志
            
            # ============ 扩展数据（分析/未来使用）============
            'depth': [],               # 深度图 (64, 64, 1) [0, 1] 归一化后
            'position': [],            # 里程计位置 (3,) [x, y, yaw]
            'velocity': [],            # 里程计速度 (2,) [linear, angular] 归一化后
            
            # ============ IMU 数据 ============
            'imu_linear_acc': [],      # 线性加速度 (3,) [ax, ay, az] m/s²
            'imu_angular_vel': [],     # 角速度 (3,) [wx, wy, wz] rad/s
            'imu_orientation': [],     # 姿态四元数 (4,) [x, y, z, w]
            
            # ============ 电机/编码器数据 ============
            'wheel_velocities': [],    # 轮速 (4,) [fl, fr, rl, rr] rad/s
            'wheel_positions': [],     # 轮位置 (4,) rad（累计）
            
            # ============ 系统状态 ============
            'battery_voltage': [],     # 电池电压 (1,) V
            'battery_percentage': [],  # 电池百分比 (1,) %
            
            # ============ 感知信息 ============
            'target_detected': [],     # 是否检测到目标 bool
            'target_pixel_pos': [],    # 目标像素位置 (2,) [u, v]
            'min_obstacle_dist': [],   # 最近障碍物距离 (1,) m
            
            # ============ 时间戳 ============
            'timestamp': [],           # 绝对时间戳 float
            'dt': [],                  # 时间间隔 float
            
            # ============ 【新增】原始数据（用于离线重算）============
            # 原始控制命令（未归一化）
            'cmd_raw': [],             # 原始控制命令 (2,) [linear_m/s, angular_rad/s]
            'velocity_raw': [],        # 原始速度 (2,) [linear_m/s, angular_rad/s]

            # ============ 【新增】动作链路与推理诊断（用于真机分析）============
            'action_model_raw': [],     # 模型输出（归一化）(2,) [-1,1]
            'action_pre_smooth': [],    # 缩放/裁剪后的动作（平滑前）(2,) [m/s, rad/s]
            'action_acc_limited': [],   # 加速度限制后的动作（EMA 前）(2,) [m/s, rad/s]
            'action_smoothed': [],      # 平滑后的动作（推理输出）(2,) [m/s, rad/s]
            'action_sent': [],          # 最终下发到底盘的动作（clip 后）(2,) [m/s, rad/s]
            'inference_time_ms': [],    # 推理耗时 (1,)
            'smoothing_dt': [],         # 平滑内部 dt (1,)
            'smoothing_alpha': [],      # EMA alpha (1,)
            'max_linear_acc': [],       # 最大线加速度 (1,)
            'max_angular_acc': [],      # 最大角加速度 (1,)

            # ============ 【新增】速度/加速度诊断============
            'cmd_acc': [],              # 命令加速度 (2,) [m/s^2, rad/s^2]
            'odom_acc': [],             # 里程计加速度 (2,) [m/s^2, rad/s^2]
            
            # 原始目标检测
            'aruco_id': [],            # 检测到的 ArUco ID (-1 if none)
            'aruco_corners': [],       # ArUco 角点像素坐标 (4, 2) or zeros
            'aruco_center_pixel': [],  # ArUco 中心像素坐标 (2,) [u, v]
            'aruco_distance_raw': [],  # ArUco 原始深度距离 (1,) 米
            'heading_to_target': [],   # 原始 heading [-1, 1] 像素偏移
            
            # 目标位置计算中间值（用于验证/重算）
            'relative_angle': [],      # 相对角度 (1,) rad
            'target_rel_robot': [],    # 目标相对机器人位置 (2,) [x, y] 米
            'target_global': [],       # 目标全局坐标 (2,) [x, y] 米
            'goal_vector_global': [],  # 全局目标向量 (2,) [dx, dy] 米（未归一化）
            'goal_distance_raw': [],   # 原始目标距离 (1,) 米

            # ============ 【新增】多目标任务状态/事件============
            'target_index': [],         # 当前目标索引 (1,)
            'target_id': [],            # 当前目标 ArUco ID (1,)
            'num_targets': [],          # 总目标数 (1,)
            'targets_reached': [],      # 已到达目标数量 (1,)
            'target_reached': [],       # 本步是否到达目标 (bool)
            'target_switched': [],      # 本步是否切换目标 (bool)
            'task_completed': [],       # 本步是否完成任务 (bool)
            'is_estimate': [],          # 距离是否来自估计 (bool)
            'estimate_confidence': [],  # 估计置信度 (1,)
            
            # 深度图原始统计
            'depth_at_target': [],     # 目标区域原始深度 (1,) 米
            'depth_min': [],           # 深度图最小值 (1,) 米
            'depth_mean': [],          # 深度图平均值 (1,) 米
            
            # 奖励分解（用于分析奖励函数）
            'reward_breakdown': [],    # 奖励各分量 dict
            
            # ============ 【新增】障碍物检测详细数据 ============
            'obstacle_path_dist': [],      # 地面透视三角形内障碍物距离
            'obstacle_raw_min': [],        # 整个视野内最近障碍物（原始）
            'obstacle_rect_warning': [],   # 0.77m 矩形内障碍物距离
            'obstacle_rect_danger': [],    # 0.47m 矩形内障碍物距离
            'obstacle_center': [],         # 中央区域障碍物距离
            'obstacle_left': [],           # 左侧区域障碍物距离
            'obstacle_right': [],          # 右侧区域障碍物距离
            
            # ============ 【新增】离线视频生成用 ============
            'detection_thumbnail': [],     # 检测图像缩略图 (64, 64, 3) uint8（用于离线生成视频）
        }
        self._step_count = 0
        self._episode_start_time = time.time()
        self._last_timestamp = self._episode_start_time
    
    def record_step(
        self,
        image: np.ndarray,
        action: np.ndarray,
        reward: float,
        goal_vector: np.ndarray,
        goal_distance: float,
        position: np.ndarray,
        depth: np.ndarray = None,
        velocity: np.ndarray = None,
        # IMU 数据
        imu_linear_acc: np.ndarray = None,
        imu_angular_vel: np.ndarray = None,
        imu_orientation: np.ndarray = None,
        # 电机/编码器数据
        wheel_velocities: np.ndarray = None,
        wheel_positions: np.ndarray = None,
        # 系统状态
        battery_voltage: float = None,
        battery_percentage: float = None,
        # 感知信息
        target_detected: bool = False,
        target_pixel_pos: np.ndarray = None,
        min_obstacle_dist: float = None,
        # 控制标志
        is_first: bool = False,
        is_last: bool = False,
        is_terminal: bool = False,
        # ===== 【新增】原始数据（用于离线重算）=====
        cmd_raw: np.ndarray = None,          # 原始控制命令 [linear_m/s, angular_rad/s]
        velocity_raw: np.ndarray = None,     # 原始速度 [linear_m/s, angular_rad/s]
        aruco_id: int = -1,                  # ArUco ID (-1 if none)
        aruco_corners: np.ndarray = None,    # ArUco 角点 (4, 2)
        aruco_center_pixel: np.ndarray = None,  # ArUco 中心像素 [u, v]
        aruco_distance_raw: float = -1.0,    # ArUco 原始距离 米
        heading_to_target: float = 0.0,      # 原始 heading [-1, 1]
        relative_angle: float = 0.0,         # 相对角度 rad
        target_rel_robot: np.ndarray = None, # 目标相对机器人 [x, y] 米
        target_global: np.ndarray = None,    # 目标全局坐标 [x, y] 米
        goal_vector_global: np.ndarray = None,  # 全局目标向量 [dx, dy] 米
        goal_distance_raw: float = -1.0,     # 原始目标距离 米
        depth_at_target: float = -1.0,       # 目标区域深度 米
        depth_min: float = -1.0,             # 深度最小值 米
        depth_mean: float = -1.0,            # 深度平均值 米
        reward_breakdown: dict = None,       # 奖励分解
        # ===== 【新增】障碍物检测详细数据 =====
        obstacle_path_dist: float = -1.0,    # 地面透视三角形内障碍物距离
        obstacle_raw_min: float = -1.0,      # 整个视野内最近障碍物（原始）
        obstacle_rect_warning: float = -1.0, # 0.77m 矩形内障碍物距离
        obstacle_rect_danger: float = -1.0,  # 0.47m 矩形内障碍物距离
        obstacle_center: float = -1.0,       # 中央区域障碍物距离
        obstacle_left: float = -1.0,         # 左侧区域障碍物距离
        obstacle_right: float = -1.0,        # 右侧区域障碍物距离
        # ===== 【新增】离线视频生成用 =====
        detection_thumbnail: np.ndarray = None,  # 检测图缩略图 (64, 64, 3) uint8

        # ===== 【新增】动作链路与推理诊断 =====
        action_model_raw: np.ndarray = None,      # (2,) 模型输出（归一化）
        action_pre_smooth: np.ndarray = None,     # (2,) 平滑前动作（m/s, rad/s）
        action_acc_limited: np.ndarray = None,    # (2,) 加速度限制后动作
        action_smoothed: np.ndarray = None,       # (2,) 平滑后动作
        action_sent: np.ndarray = None,           # (2,) 最终发送动作
        inference_time_ms: float = 0.0,
        smoothing_dt: float = 0.0,
        smoothing_alpha: float = 0.0,
        max_linear_acc: float = 0.0,
        max_angular_acc: float = 0.0,

        # ===== 【新增】加速度诊断 =====
        cmd_acc: np.ndarray = None,               # (2,) 命令加速度
        odom_acc: np.ndarray = None,              # (2,) 里程计加速度

        # ===== 【新增】多目标状态/事件 =====
        target_index: int = -1,
        target_id: int = -1,
        num_targets: int = -1,
        targets_reached: int = -1,
        target_reached: bool = False,
        target_switched: bool = False,
        task_completed: bool = False,
        is_estimate: bool = False,
        estimate_confidence: float = 0.0,
    ):
        """
        记录一步数据
        
        Args:
            image: 64x64x3 RGB 图像
            action: 2D 动作 [linear, angular]（归一化到 [-1, 1]）
            reward: 奖励
            goal_vector: 目标方向向量 [x, y]（归一化）
            goal_distance: 归一化目标距离 [0, 1]
            position: 机器人位置 [x, y, yaw]
            depth: 64x64x1 深度图（归一化到 [0, 1]）
            velocity: 2D 速度 [linear, angular]（归一化到 [-1, 1]）
            imu_linear_acc: IMU 线性加速度 [ax, ay, az] m/s²
            imu_angular_vel: IMU 角速度 [wx, wy, wz] rad/s
            imu_orientation: IMU 姿态四元数 [x, y, z, w]
            wheel_velocities: 轮速 [fl, fr, rl, rr] rad/s
            wheel_positions: 轮位置 [fl, fr, rl, rr] rad
            battery_voltage: 电池电压 V
            battery_percentage: 电池百分比 %
            target_detected: 是否检测到目标
            target_pixel_pos: 目标在图像中的像素位置 [u, v]
            min_obstacle_dist: 最近障碍物距离 m
            is_first: 是否是回合第一步
            is_last: 是否是回合最后一步
            is_terminal: 是否是终止状态
            
            --- 【新增】原始数据（用于离线重算）---
            cmd_raw: 原始控制命令 [linear_m/s, angular_rad/s]
            velocity_raw: 原始速度 [linear_m/s, angular_rad/s]
            aruco_id: ArUco ID (-1 if none)
            aruco_corners: ArUco 角点像素坐标 (4, 2)
            aruco_center_pixel: ArUco 中心像素坐标 [u, v]
            aruco_distance_raw: ArUco 原始深度距离 米
            heading_to_target: 原始 heading [-1, 1] 像素偏移
            relative_angle: 计算的相对角度 rad
            target_rel_robot: 目标相对机器人位置 [x, y] 米
            target_global: 目标全局坐标 [x, y] 米
            goal_vector_global: 全局目标向量 [dx, dy] 米
            goal_distance_raw: 原始目标距离 米
            depth_at_target: 目标区域原始深度 米
            depth_min: 深度图最小值 米
            depth_mean: 深度图平均值 米
            reward_breakdown: 奖励分解 dict
        """
        if self._episode_data is None:
            raise RuntimeError("Must call start_episode() first")
        
        current_time = time.time()
        dt = current_time - self._last_timestamp
        self._last_timestamp = current_time
        
        # ============ 核心数据 ============
        self._episode_data['image'].append(image.astype(np.uint8))
        self._episode_data['action'].append(action.astype(np.float32))
        self._episode_data['reward'].append(float(reward))
        self._episode_data['goal_vector'].append(goal_vector.astype(np.float32))
        self._episode_data['goal_distance'].append(
            np.array([goal_distance], dtype=np.float32))
        self._episode_data['is_first'].append(is_first)
        self._episode_data['is_last'].append(is_last)
        self._episode_data['is_terminal'].append(is_terminal)
        
        # ============ 扩展数据 ============
        self._episode_data['depth'].append(
            depth.astype(np.float32) if depth is not None 
            else np.zeros((64, 64, 1), dtype=np.float32))
        self._episode_data['position'].append(position.astype(np.float32))
        self._episode_data['velocity'].append(
            velocity.astype(np.float32) if velocity is not None 
            else np.zeros(2, dtype=np.float32))
        
        # ============ IMU 数据 ============
        self._episode_data['imu_linear_acc'].append(
            imu_linear_acc.astype(np.float32) if imu_linear_acc is not None 
            else np.zeros(3, dtype=np.float32))
        self._episode_data['imu_angular_vel'].append(
            imu_angular_vel.astype(np.float32) if imu_angular_vel is not None 
            else np.zeros(3, dtype=np.float32))
        self._episode_data['imu_orientation'].append(
            imu_orientation.astype(np.float32) if imu_orientation is not None 
            else np.array([0, 0, 0, 1], dtype=np.float32))
        
        # ============ 电机/编码器数据 ============
        self._episode_data['wheel_velocities'].append(
            wheel_velocities.astype(np.float32) if wheel_velocities is not None 
            else np.zeros(4, dtype=np.float32))
        self._episode_data['wheel_positions'].append(
            wheel_positions.astype(np.float32) if wheel_positions is not None 
            else np.zeros(4, dtype=np.float32))
        
        # ============ 系统状态 ============
        self._episode_data['battery_voltage'].append(
            np.array([battery_voltage if battery_voltage is not None else 0.0], 
                     dtype=np.float32))
        self._episode_data['battery_percentage'].append(
            np.array([battery_percentage if battery_percentage is not None else 0.0], 
                     dtype=np.float32))
        
        # ============ 感知信息 ============
        self._episode_data['target_detected'].append(target_detected)
        self._episode_data['target_pixel_pos'].append(
            target_pixel_pos.astype(np.float32) if target_pixel_pos is not None 
            else np.array([-1, -1], dtype=np.float32))
        self._episode_data['min_obstacle_dist'].append(
            np.array([min_obstacle_dist if min_obstacle_dist is not None else 10.0], 
                     dtype=np.float32))
        
        # ============ 时间戳 ============
        self._episode_data['timestamp'].append(current_time)
        self._episode_data['dt'].append(dt)
        
        # ============ 【新增】原始数据 ============
        # 原始控制命令
        self._episode_data['cmd_raw'].append(
            cmd_raw.astype(np.float32) if cmd_raw is not None 
            else np.zeros(2, dtype=np.float32))
        self._episode_data['velocity_raw'].append(
            velocity_raw.astype(np.float32) if velocity_raw is not None 
            else np.zeros(2, dtype=np.float32))

        # ============ 【新增】动作链路与推理诊断 ============
        self._episode_data['action_model_raw'].append(
            np.asarray(action_model_raw, dtype=np.float32).reshape(2,) if action_model_raw is not None
            else np.zeros(2, dtype=np.float32))
        self._episode_data['action_pre_smooth'].append(
            np.asarray(action_pre_smooth, dtype=np.float32).reshape(2,) if action_pre_smooth is not None
            else np.zeros(2, dtype=np.float32))
        self._episode_data['action_acc_limited'].append(
            np.asarray(action_acc_limited, dtype=np.float32).reshape(2,) if action_acc_limited is not None
            else np.zeros(2, dtype=np.float32))
        self._episode_data['action_smoothed'].append(
            np.asarray(action_smoothed, dtype=np.float32).reshape(2,) if action_smoothed is not None
            else np.zeros(2, dtype=np.float32))
        self._episode_data['action_sent'].append(
            np.asarray(action_sent, dtype=np.float32).reshape(2,) if action_sent is not None
            else np.zeros(2, dtype=np.float32))
        self._episode_data['inference_time_ms'].append(
            np.array([float(inference_time_ms)], dtype=np.float32))
        self._episode_data['smoothing_dt'].append(
            np.array([float(smoothing_dt)], dtype=np.float32))
        self._episode_data['smoothing_alpha'].append(
            np.array([float(smoothing_alpha)], dtype=np.float32))
        self._episode_data['max_linear_acc'].append(
            np.array([float(max_linear_acc)], dtype=np.float32))
        self._episode_data['max_angular_acc'].append(
            np.array([float(max_angular_acc)], dtype=np.float32))

        # ============ 【新增】加速度诊断 ============
        self._episode_data['cmd_acc'].append(
            np.asarray(cmd_acc, dtype=np.float32).reshape(2,) if cmd_acc is not None
            else np.zeros(2, dtype=np.float32))
        self._episode_data['odom_acc'].append(
            np.asarray(odom_acc, dtype=np.float32).reshape(2,) if odom_acc is not None
            else np.zeros(2, dtype=np.float32))
        
        # ArUco 检测原始数据
        self._episode_data['aruco_id'].append(aruco_id)
        self._episode_data['aruco_corners'].append(
            aruco_corners.astype(np.float32) if aruco_corners is not None 
            else np.zeros((4, 2), dtype=np.float32))
        self._episode_data['aruco_center_pixel'].append(
            aruco_center_pixel.astype(np.float32) if aruco_center_pixel is not None 
            else np.array([-1, -1], dtype=np.float32))
        self._episode_data['aruco_distance_raw'].append(
            np.array([aruco_distance_raw], dtype=np.float32))
        self._episode_data['heading_to_target'].append(
            np.array([heading_to_target], dtype=np.float32))
        
        # 目标位置计算中间值
        self._episode_data['relative_angle'].append(
            np.array([relative_angle], dtype=np.float32))
        self._episode_data['target_rel_robot'].append(
            target_rel_robot.astype(np.float32) if target_rel_robot is not None 
            else np.zeros(2, dtype=np.float32))
        self._episode_data['target_global'].append(
            target_global.astype(np.float32) if target_global is not None 
            else np.zeros(2, dtype=np.float32))
        self._episode_data['goal_vector_global'].append(
            goal_vector_global.astype(np.float32) if goal_vector_global is not None 
            else np.zeros(2, dtype=np.float32))
        self._episode_data['goal_distance_raw'].append(
            np.array([goal_distance_raw], dtype=np.float32))

        # ============ 【新增】多目标任务状态/事件 ============
        self._episode_data['target_index'].append(
            np.array([int(target_index)], dtype=np.int32))
        self._episode_data['target_id'].append(
            np.array([int(target_id)], dtype=np.int32))
        self._episode_data['num_targets'].append(
            np.array([int(num_targets)], dtype=np.int32))
        self._episode_data['targets_reached'].append(
            np.array([int(targets_reached)], dtype=np.int32))
        self._episode_data['target_reached'].append(bool(target_reached))
        self._episode_data['target_switched'].append(bool(target_switched))
        self._episode_data['task_completed'].append(bool(task_completed))
        self._episode_data['is_estimate'].append(bool(is_estimate))
        self._episode_data['estimate_confidence'].append(
            np.array([float(estimate_confidence)], dtype=np.float32))
        
        # 深度统计
        self._episode_data['depth_at_target'].append(
            np.array([depth_at_target], dtype=np.float32))
        self._episode_data['depth_min'].append(
            np.array([depth_min], dtype=np.float32))
        self._episode_data['depth_mean'].append(
            np.array([depth_mean], dtype=np.float32))
        
        # 奖励分解
        self._episode_data['reward_breakdown'].append(
            reward_breakdown if reward_breakdown is not None else {})
        
        # ============ 【新增】障碍物检测详细数据 ============
        self._episode_data['obstacle_path_dist'].append(
            np.array([obstacle_path_dist], dtype=np.float32))
        self._episode_data['obstacle_raw_min'].append(
            np.array([obstacle_raw_min], dtype=np.float32))
        self._episode_data['obstacle_rect_warning'].append(
            np.array([obstacle_rect_warning], dtype=np.float32))
        self._episode_data['obstacle_rect_danger'].append(
            np.array([obstacle_rect_danger], dtype=np.float32))
        self._episode_data['obstacle_center'].append(
            np.array([obstacle_center], dtype=np.float32))
        self._episode_data['obstacle_left'].append(
            np.array([obstacle_left], dtype=np.float32))
        self._episode_data['obstacle_right'].append(
            np.array([obstacle_right], dtype=np.float32))
        
        # 【新增】检测图缩略图（用于离线生成视频）
        if detection_thumbnail is not None:
            self._episode_data['detection_thumbnail'].append(detection_thumbnail)
        
        self._step_count += 1
    
    def end_episode(self, reached_goal: bool = False) -> bool:
        """
        结束回合并保存数据
        
        Args:
            reached_goal: 是否成功到达目标
        
        Returns:
            是否成功保存
        """
        if self._episode_data is None:
            return False
        
        # 检查是否有足够的数据
        if self._step_count < 20:
            self._episode_data = None
            return False
        
        # 标记最后一步
        if self._episode_data['is_last']:
            self._episode_data['is_last'][-1] = True
            self._episode_data['is_terminal'][-1] = reached_goal
        
        # 转换为 numpy 数组
        for key in self._episode_data:
            if key != 'metadata':
                self._episode_data[key] = np.array(self._episode_data[key])
        
        # 计算统计信息
        total_reward = float(self._episode_data['reward'].sum())
        episode_duration = time.time() - self._episode_start_time
        
        # 检查哪些扩展数据有效（非全零）
        has_imu = np.abs(self._episode_data['imu_linear_acc']).max() > 0
        has_wheel = np.abs(self._episode_data['wheel_velocities']).max() > 0
        has_battery = self._episode_data['battery_voltage'].max() > 0
        
        # 添加元数据
        self._episode_data['metadata'] = {
            'goal_position': list(self.goal_position),
            'reached_goal': reached_goal,
            'num_steps': self._step_count,
            'total_reward': total_reward,
            'duration_seconds': episode_duration,
            'collected_at': datetime.now().isoformat(),
            'data_version': 2,  # 版本号，用于兼容性
            'has_imu': has_imu,
            'has_wheel_encoder': has_wheel,
            'has_battery': has_battery,
        }
        
        # 保存文件到 data/ 子目录
        filename = f"nav_episode_{self._episode_count:04d}.pkl"
        filepath = self.data_dir / filename
        
        with open(filepath, 'wb') as f:
            pickle.dump(self._episode_data, f)
        
        # 更新统计
        self._episode_count += 1
        self._total_steps += self._step_count
        self._total_reward += total_reward
        if reached_goal:
            self._successful_episodes += 1
        
        self._episode_data = None
        return True

    def flush_episode(self, partial: bool = True) -> bool:
        if self._episode_data is None:
            return False

        try:
            meta = {}
            try:
                meta = dict(self._episode_data.get('metadata', {}) or {})
            except Exception:
                meta = {}
            meta['partial'] = bool(partial)
            meta['num_steps'] = int(self._step_count)
            meta['flushed_at'] = datetime.now().isoformat()

            data = dict(self._episode_data)
            data['metadata'] = meta

            suffix = "_partial" if partial else ""
            filename = f"nav_episode_{self._episode_count:04d}{suffix}.pkl"
            filepath = self.data_dir / filename
            tmp_path = filepath.with_suffix(filepath.suffix + ".tmp")
            with open(tmp_path, 'wb') as f:
                pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
            tmp_path.replace(filepath)
            return True
        except Exception:
            return False
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            'episode_count': self._episode_count,
            'total_steps': self._total_steps,
            'total_reward': self._total_reward,
            'successful_episodes': self._successful_episodes,
            'success_rate': self._successful_episodes / max(1, self._episode_count),
            'avg_reward': self._total_reward / max(1, self._episode_count),
            'avg_steps': self._total_steps / max(1, self._episode_count),
        }
    
    @property
    def episode_count(self) -> int:
        return self._episode_count
    
    @property
    def current_step(self) -> int:
        return self._step_count


def load_episodes(data_dir: str, verbose: bool = True) -> List[Dict[str, np.ndarray]]:
    """
    加载离线数据
    
    支持 v1 和 v2 数据格式，自动兼容。
    同时支持新旧目录结构：
    - 新结构: data_dir/data/nav_episode_*.pkl
    - 旧结构: data_dir/nav_episode_*.pkl
    
    Args:
        data_dir: 数据目录
        verbose: 是否打印详细信息
    
    Returns:
        回合数据列表
    """
    data_path = Path(data_dir)
    episodes = []
    
    # 尝试新目录结构
    new_data_path = data_path / "data"
    if new_data_path.exists():
        episode_files = sorted(new_data_path.glob('nav_episode_*.pkl'))
    else:
        # 兼容旧目录结构
        episode_files = sorted(data_path.glob('nav_episode_*.pkl'))
    if verbose:
        print(f"找到 {len(episode_files)} 个回合文件")
    
    for ep_file in episode_files:
        with open(ep_file, 'rb') as f:
            episode = pickle.load(f)
        
        n_steps = len(episode['reward'])
        
        # 核心数据（必需）
        converted = {
            'image': episode['image'].astype(np.uint8),
            'action': episode['action'].astype(np.float32),
            'reward': episode['reward'].astype(np.float32),
            'goal_vector': episode['goal_vector'].astype(np.float32),
            'goal_distance': episode['goal_distance'].astype(np.float32),
            'is_first': episode['is_first'].astype(bool),
            'is_last': episode['is_last'].astype(bool),
            'is_terminal': episode['is_terminal'].astype(bool),
        }
        
        # 扩展数据（兼容旧数据，使用占位符）
        def get_or_zeros(key, shape, dtype=np.float32):
            if key in episode and episode[key] is not None:
                return np.array(episode[key]).astype(dtype)
            return np.zeros((n_steps,) + shape, dtype=dtype)
        
        # 深度和速度
        converted['depth'] = get_or_zeros('depth', (64, 64, 1))
        converted['position'] = get_or_zeros('position', (3,))
        converted['velocity'] = get_or_zeros('velocity', (2,))
        
        # IMU 数据
        converted['imu_linear_acc'] = get_or_zeros('imu_linear_acc', (3,))
        converted['imu_angular_vel'] = get_or_zeros('imu_angular_vel', (3,))
        converted['imu_orientation'] = get_or_zeros('imu_orientation', (4,))
        
        # 电机/编码器
        converted['wheel_velocities'] = get_or_zeros('wheel_velocities', (4,))
        converted['wheel_positions'] = get_or_zeros('wheel_positions', (4,))
        
        # 系统状态
        converted['battery_voltage'] = get_or_zeros('battery_voltage', (1,))
        converted['battery_percentage'] = get_or_zeros('battery_percentage', (1,))
        
        # 感知信息
        converted['target_detected'] = get_or_zeros('target_detected', (), dtype=bool)
        converted['target_pixel_pos'] = get_or_zeros('target_pixel_pos', (2,))
        converted['min_obstacle_dist'] = get_or_zeros('min_obstacle_dist', (1,))
        
        # 时间戳
        converted['timestamp'] = get_or_zeros('timestamp', ())
        converted['dt'] = get_or_zeros('dt', ())
        
        # ============ 【新增】原始数据（v3 数据格式）============
        # 原始控制命令
        converted['cmd_raw'] = get_or_zeros('cmd_raw', (2,))
        converted['velocity_raw'] = get_or_zeros('velocity_raw', (2,))

        # ============ 【新增】动作链路与推理诊断 ============
        converted['action_model_raw'] = get_or_zeros('action_model_raw', (2,))
        converted['action_pre_smooth'] = get_or_zeros('action_pre_smooth', (2,))
        converted['action_acc_limited'] = get_or_zeros('action_acc_limited', (2,))
        converted['action_smoothed'] = get_or_zeros('action_smoothed', (2,))
        converted['action_sent'] = get_or_zeros('action_sent', (2,))
        converted['inference_time_ms'] = get_or_zeros('inference_time_ms', (1,))
        converted['smoothing_dt'] = get_or_zeros('smoothing_dt', (1,))
        converted['smoothing_alpha'] = get_or_zeros('smoothing_alpha', (1,))
        converted['max_linear_acc'] = get_or_zeros('max_linear_acc', (1,))
        converted['max_angular_acc'] = get_or_zeros('max_angular_acc', (1,))

        converted['cmd_acc'] = get_or_zeros('cmd_acc', (2,))
        converted['odom_acc'] = get_or_zeros('odom_acc', (2,))
        
        # ArUco 检测原始数据
        converted['aruco_id'] = get_or_zeros('aruco_id', (), dtype=np.int32)
        converted['aruco_corners'] = get_or_zeros('aruco_corners', (4, 2))
        converted['aruco_center_pixel'] = get_or_zeros('aruco_center_pixel', (2,))
        converted['aruco_distance_raw'] = get_or_zeros('aruco_distance_raw', (1,))
        converted['heading_to_target'] = get_or_zeros('heading_to_target', (1,))
        
        # 目标位置计算中间值
        converted['relative_angle'] = get_or_zeros('relative_angle', (1,))
        converted['target_rel_robot'] = get_or_zeros('target_rel_robot', (2,))
        converted['target_global'] = get_or_zeros('target_global', (2,))
        converted['goal_vector_global'] = get_or_zeros('goal_vector_global', (2,))
        converted['goal_distance_raw'] = get_or_zeros('goal_distance_raw', (1,))
        
        # 深度统计
        converted['depth_at_target'] = get_or_zeros('depth_at_target', (1,))
        converted['depth_min'] = get_or_zeros('depth_min', (1,))
        converted['depth_mean'] = get_or_zeros('depth_mean', (1,))
        
        # 奖励分解（保持为 list of dict）
        if 'reward_breakdown' in episode:
            converted['reward_breakdown'] = episode['reward_breakdown']
        else:
            converted['reward_breakdown'] = [{}] * n_steps
        
        # ============ 【新增】障碍物检测详细数据 ============
        converted['obstacle_path_dist'] = get_or_zeros('obstacle_path_dist', (1,))
        converted['obstacle_raw_min'] = get_or_zeros('obstacle_raw_min', (1,))
        converted['obstacle_rect_warning'] = get_or_zeros('obstacle_rect_warning', (1,))
        converted['obstacle_rect_danger'] = get_or_zeros('obstacle_rect_danger', (1,))
        converted['obstacle_center'] = get_or_zeros('obstacle_center', (1,))
        converted['obstacle_left'] = get_or_zeros('obstacle_left', (1,))
        converted['obstacle_right'] = get_or_zeros('obstacle_right', (1,))

        # ============ 【新增】多目标任务状态/事件 ============
        converted['target_index'] = get_or_zeros('target_index', (1,), dtype=np.int32)
        converted['target_id'] = get_or_zeros('target_id', (1,), dtype=np.int32)
        converted['num_targets'] = get_or_zeros('num_targets', (1,), dtype=np.int32)
        converted['targets_reached'] = get_or_zeros('targets_reached', (1,), dtype=np.int32)
        converted['target_reached'] = get_or_zeros('target_reached', (), dtype=bool)
        converted['target_switched'] = get_or_zeros('target_switched', (), dtype=bool)
        converted['task_completed'] = get_or_zeros('task_completed', (), dtype=bool)
        converted['is_estimate'] = get_or_zeros('is_estimate', (), dtype=bool)
        converted['estimate_confidence'] = get_or_zeros('estimate_confidence', (1,))
        
        # 元数据
        if 'metadata' in episode:
            converted['metadata'] = episode['metadata']
        
        episodes.append(converted)
    
    if verbose and episodes:
        total_steps = sum(len(ep['reward']) for ep in episodes)
        total_reward = sum(ep['reward'].sum() for ep in episodes)
        successful = sum(1 for ep in episodes if ep['is_terminal'][-1])
        
        # 检查哪些扩展数据有效
        has_depth = any(ep['depth'].max() > 0 for ep in episodes)
        has_velocity = any(np.abs(ep['velocity']).max() > 0 for ep in episodes)
        has_imu = any(np.abs(ep['imu_linear_acc']).max() > 0 for ep in episodes)
        has_wheel = any(np.abs(ep['wheel_velocities']).max() > 0 for ep in episodes)
        has_battery = any(ep['battery_voltage'].max() > 0 for ep in episodes)
        
        print(f"加载完成:")
        print(f"  - 回合数: {len(episodes)}")
        print(f"  - 成功回合: {successful}")
        print(f"  - 总步数: {total_steps}")
        print(f"  - 平均奖励: {total_reward / len(episodes):.2f}")
        print(f"  - 包含数据:")
        print(f"      深度图: {'✓' if has_depth else '✗'}")
        print(f"      速度: {'✓' if has_velocity else '✗'}")
        print(f"      IMU: {'✓' if has_imu else '✗'}")
        print(f"      轮速: {'✓' if has_wheel else '✗'}")
        print(f"      电池: {'✓' if has_battery else '✗'}")
    
    return episodes
