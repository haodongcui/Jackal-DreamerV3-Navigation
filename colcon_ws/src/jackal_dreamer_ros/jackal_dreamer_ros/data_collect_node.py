#!/usr/bin/env python3
"""
数据收集节点

独立运行的数据收集模式，不需要 JAX 推理进程。
支持键盘控制或其他方式收集数据。
"""

import sys
import time
import threading
import numpy as np
from pathlib import Path

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from cv_bridge import CvBridge
import cv2

from geometry_msgs.msg import Twist, Point
from sensor_msgs.msg import Image, Imu, JointState, BatteryState
from nav_msgs.msg import Odometry
from visualization_msgs.msg import Marker, MarkerArray
from std_msgs.msg import ColorRGBA

# 添加共享模块路径
sys.path.insert(0, str(__file__).replace('/colcon_ws/src/jackal_dreamer_ros/jackal_dreamer_ros/data_collect_node.py', ''))

from shared.config import SharedConfig, load_shared_config, get_data_dir

from jackal_dreamer_ros.perception import PerceptionSystem
from jackal_dreamer_ros.utils import DataCollector


class DataCollectNode(Node):
    """
    数据收集节点
    
    收集键盘控制数据用于离线训练。
    """
    
    def __init__(self, config: SharedConfig):
        super().__init__('data_collect_node')
        
        self.config = config
        self.cv_bridge = CvBridge()
        
        # 数据缓存
        self._data_lock = threading.Lock()
        self._current_rgb = np.zeros((480, 640, 3), dtype=np.uint8)
        self._current_rgb_small = np.zeros((64, 64, 3), dtype=np.uint8)
        self._current_depth = np.zeros((480, 640), dtype=np.float32)
        self._current_position = np.zeros(3, dtype=np.float32)
        self._current_velocity = np.zeros(2, dtype=np.float32)
        
        # IMU 数据缓存
        self._imu_linear_acc = np.zeros(3, dtype=np.float32)  # [ax, ay, az] m/s²
        self._imu_angular_vel = np.zeros(3, dtype=np.float32)  # [wx, wy, wz] rad/s
        self._imu_orientation = np.array([0, 0, 0, 1], dtype=np.float32)  # [x, y, z, w] 四元数
        
        # 电机/编码器数据缓存
        self._wheel_velocities = np.zeros(4, dtype=np.float32)  # [fl, fr, rl, rr] rad/s
        self._wheel_positions = np.zeros(4, dtype=np.float32)  # [fl, fr, rl, rr] rad
        
        # 电池状态缓存
        self._battery_voltage = 0.0
        self._battery_percentage = 0.0
        
        self._rgb_received = False
        self._depth_received = False
        self._odom_received = False
        self._imu_received = False
        self._joint_received = False
        
        # 控制命令缓存（从外部/键盘接收）
        self._current_cmd = np.zeros(2, dtype=np.float32)  # [linear, angular]
        self._cmd_timestamp = 0.0
        
        # QoS 配置 - 匹配 Clearpath/realsense 发布者 (RELIABLE + TRANSIENT_LOCAL)
        from rclpy.qos import DurabilityPolicy
        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )
        
        # ROS2 订阅
        robot = config.robot
        self.sub_rgb = self.create_subscription(
            Image, robot.topic_image, self._cb_rgb, sensor_qos)
        self.sub_depth = self.create_subscription(
            Image, robot.topic_depth, self._cb_depth, sensor_qos)
        self.sub_odom = self.create_subscription(
            Odometry, robot.topic_odom, self._cb_odom, sensor_qos)
        
        # 订阅外部控制命令（如键盘节点发布的）
        self.sub_cmd = self.create_subscription(
            Twist, robot.topic_cmd_vel, self._cb_cmd, 10)
        
        # 订阅 IMU 数据
        self.sub_imu = self.create_subscription(
            Imu, robot.topic_imu, self._cb_imu, sensor_qos)
        
        # 订阅关节状态（轮速/编码器）
        self.sub_joint = self.create_subscription(
            JointState, robot.topic_joint_states, self._cb_joint, sensor_qos)
        
        # 订阅电池状态（可选，某些机器人可能没有）
        try:
            self.sub_battery = self.create_subscription(
                BatteryState, robot.topic_battery, self._cb_battery, sensor_qos)
        except Exception:
            self.sub_battery = None
            self.get_logger().warn("电池状态 topic 不可用，跳过")
        
        # ROS2 发布
        self.pub_cmd = self.create_publisher(Twist, robot.topic_cmd_vel, 10)
        
        # 检测可视化发布（到 RViz）
        self.pub_markers = self.create_publisher(
            MarkerArray, f'/{robot.namespace}/detection_markers', 10)
        self.pub_detection_image = self.create_publisher(
            Image, f'/{robot.namespace}/detection_image', 10)
        # 【新增】梯度检测障碍物可视化话题
        self.pub_obstacle_detection_image = self.create_publisher(
            Image, f'/{robot.namespace}/obstacle_detection_image', 10)
        
        # 感知系统（ArUco 目标检测 + 深度处理 + 地面过滤）
        perception_cfg = config.perception
        self.perception = PerceptionSystem(
            yolo_model=perception_cfg.yolo_model if perception_cfg.enable_yolo else "",
            target_classes=list(perception_cfg.target_classes) if perception_cfg.target_classes else None,
            confidence_threshold=perception_cfg.confidence_threshold,
            yolo_device=perception_cfg.yolo_device,
            min_safe_distance=config.reward.min_safe_distance,
            collision_distance=config.reward.collision_distance,
            max_range=perception_cfg.max_depth_range,
            enable_yolo=perception_cfg.enable_yolo,
            enable_aruco=getattr(perception_cfg, 'enable_aruco', True),  # 默认启用 ArUco
            aruco_target_ids=list(getattr(perception_cfg, 'aruco_target_ids', [0])) or [0],  # 默认检测 ID=0
            aruco_dictionary=getattr(perception_cfg, 'aruco_dictionary', '4x4_50'),
            image_width=perception_cfg.image_width,
            image_height=getattr(perception_cfg, 'image_height', 480),
            # 相机几何参数（用于地面过滤）
            camera_height=getattr(perception_cfg, 'camera_height', 0.35),
            camera_pitch=getattr(perception_cfg, 'camera_pitch', -15.0),
            camera_fov_v=getattr(perception_cfg, 'camera_fov_v', 58.0),
            camera_fov_h=getattr(perception_cfg, 'camera_fov_h', 87.0),
            ground_height_threshold=getattr(perception_cfg, 'ground_height_threshold', 0.15),
            enable_ground_filter=getattr(perception_cfg, 'enable_ground_filter', True)
        )
        
        # 数据收集器
        save_dir = config.collect.save_dir or str(get_data_dir())
        self.collector = DataCollector(
            save_dir=save_dir,
            goal_position=config.task.goal_position
        )
        
        # 目标信息
        self.goal_position = np.array(config.task.goal_position, dtype=np.float32)
        self.goal_threshold = config.task.goal_threshold
        self.max_steps = config.task.max_steps
        
        # ArUco 目标跟踪（当目标不可见时使用里程计维持估计）
        self.aruco_goal_global = None  # ArUco 检测到的目标全局位置
        self.aruco_last_seen_step = -1  # 上次看到 ArUco 的步数
        self.use_aruco_goal = True  # 是否优先使用 ArUco 检测的目标位置
        
        # 回合状态
        self.episode_step = 0
        self.prev_position = None
        self.prev_goal_distance = None
        
        # 收集状态
        self.is_collecting = False
        self.current_episode = 0
        self.target_episodes = config.collect.episodes
        
        # 视频保存配置
        self.save_dir = Path(save_dir)
        self.video_dir = self.save_dir / "videos"
        self.video_dir.mkdir(parents=True, exist_ok=True)
        self.video_writer = None
        self.video_fps = 10  # 与控制频率一致
        self.video_fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        
        self.get_logger().info("Data Collect Node 初始化完成")
        self.get_logger().info(f"  保存目录: {save_dir}")
        self.get_logger().info(f"  视频目录: {self.video_dir}")
        self.get_logger().info(f"  目标回合数: {self.target_episodes}")
    
    def _cb_rgb(self, msg):
        """RGB 图像回调"""
        try:
            cv_img = self.cv_bridge.imgmsg_to_cv2(msg, "rgb8")
            resized = cv2.resize(cv_img, (64, 64), interpolation=cv2.INTER_AREA)
            with self._data_lock:
                self._current_rgb = cv_img.copy()
                self._current_rgb_small = resized
                self._rgb_received = True
        except Exception as e:
            self.get_logger().error(f"RGB 处理错误: {e}")
    
    def _cb_depth(self, msg):
        """深度图回调"""
        try:
            if msg.encoding == "16UC1":
                depth_img = self.cv_bridge.imgmsg_to_cv2(msg, "16UC1")
                depth_meters = depth_img.astype(np.float32) / 1000.0
            elif msg.encoding == "32FC1":
                depth_meters = self.cv_bridge.imgmsg_to_cv2(msg, "32FC1")
            else:
                depth_img = self.cv_bridge.imgmsg_to_cv2(msg, msg.encoding)
                if depth_img.dtype == np.uint16:
                    depth_meters = depth_img.astype(np.float32) / 1000.0
                else:
                    depth_meters = depth_img.astype(np.float32)
            
            with self._data_lock:
                self._current_depth = depth_meters
                self._depth_received = True
        except Exception as e:
            self.get_logger().error(f"深度处理错误: {e}")
    
    def _cb_odom(self, msg):
        """里程计回调"""
        with self._data_lock:
            x = msg.pose.pose.position.x
            y = msg.pose.pose.position.y
            qz = msg.pose.pose.orientation.z
            qw = msg.pose.pose.orientation.w
            yaw = 2.0 * np.arctan2(qz, qw)
            self._current_position = np.array([x, y, yaw], dtype=np.float32)
            
            self._current_velocity = np.array([
                msg.twist.twist.linear.x,
                msg.twist.twist.angular.z
            ], dtype=np.float32)
            
            self._odom_received = True
    
    def _cb_cmd(self, msg):
        """控制命令回调"""
        with self._data_lock:
            self._current_cmd = np.array([
                msg.linear.x,
                msg.angular.z
            ], dtype=np.float32)
            self._cmd_timestamp = time.time()
    
    def _cb_imu(self, msg):
        """IMU 数据回调"""
        with self._data_lock:
            # 线性加速度 (m/s²)
            self._imu_linear_acc = np.array([
                msg.linear_acceleration.x,
                msg.linear_acceleration.y,
                msg.linear_acceleration.z
            ], dtype=np.float32)
            
            # 角速度 (rad/s)
            self._imu_angular_vel = np.array([
                msg.angular_velocity.x,
                msg.angular_velocity.y,
                msg.angular_velocity.z
            ], dtype=np.float32)
            
            # 姿态四元数
            self._imu_orientation = np.array([
                msg.orientation.x,
                msg.orientation.y,
                msg.orientation.z,
                msg.orientation.w
            ], dtype=np.float32)
            
            self._imu_received = True
    
    def _cb_joint(self, msg):
        """关节状态回调（轮速/编码器）"""
        with self._data_lock:
            # Jackal 通常有 4 个轮子: front_left, front_right, rear_left, rear_right
            # JointState 消息中的顺序取决于 URDF 定义
            n_joints = len(msg.name)
            
            if n_joints >= 4:
                # 尝试按名称匹配
                joint_map = {}
                for i, name in enumerate(msg.name):
                    joint_map[name] = i
                
                # 常见的轮子命名模式
                wheel_names = [
                    ['front_left_wheel', 'front_right_wheel', 'rear_left_wheel', 'rear_right_wheel'],
                    ['front_left_wheel_joint', 'front_right_wheel_joint', 'rear_left_wheel_joint', 'rear_right_wheel_joint'],
                    ['wheel_front_left', 'wheel_front_right', 'wheel_rear_left', 'wheel_rear_right'],
                ]
                
                matched = False
                for names in wheel_names:
                    if all(n in joint_map for n in names):
                        indices = [joint_map[n] for n in names]
                        if msg.velocity:
                            self._wheel_velocities = np.array(
                                [msg.velocity[i] for i in indices], dtype=np.float32)
                        if msg.position:
                            self._wheel_positions = np.array(
                                [msg.position[i] for i in indices], dtype=np.float32)
                        matched = True
                        break
                
                # 如果没有匹配到，使用前 4 个
                if not matched:
                    if msg.velocity and len(msg.velocity) >= 4:
                        self._wheel_velocities = np.array(msg.velocity[:4], dtype=np.float32)
                    if msg.position and len(msg.position) >= 4:
                        self._wheel_positions = np.array(msg.position[:4], dtype=np.float32)
            
            self._joint_received = True
    
    def _cb_battery(self, msg):
        """电池状态回调"""
        with self._data_lock:
            self._battery_voltage = float(msg.voltage)
            self._battery_percentage = float(msg.percentage) * 100.0  # 转换为百分比
    
    def is_connected(self) -> bool:
        """检查传感器连接状态"""
        with self._data_lock:
            return self._rgb_received and self._depth_received and self._odom_received
    
    def wait_for_connection(self, timeout: float = 30.0) -> bool:
        """等待传感器连接"""
        start = time.time()
        while time.time() - start < timeout:
            if self.is_connected():
                return True
            rclpy.spin_once(self, timeout_sec=0.1)
        return False
    
    def start_episode(self):
        """开始新回合"""
        self.collector.start_episode()
        self.episode_step = 0
        self.prev_position = None
        self.prev_goal_distance = None
        self.last_reward = 0.0
        self.last_target_dist = -1.0
        self.is_collecting = True
        
        # 重置 ArUco 目标跟踪
        self.aruco_goal_global = None
        self.aruco_last_seen_step = -1
        
        # 【修复】重置命令缓存，防止上一回合的残留命令影响新回合
        with self._data_lock:
            self._current_cmd = np.zeros(2, dtype=np.float32)
        
        # 创建视频写入器
        video_filename = self.video_dir / f"episode_{self.current_episode:04d}.mp4"
        # 获取图像尺寸
        frame_width = self.config.perception.image_width
        frame_height = self.config.perception.image_height
        self.video_writer = cv2.VideoWriter(
            str(video_filename), 
            self.video_fourcc,
            self.video_fps,
            (frame_width, frame_height)
        )
        self.get_logger().info(f"开始回合 {self.current_episode + 1}/{self.target_episodes}")
        self.get_logger().info(f"  视频保存: {video_filename}")
    
    def end_episode(self, reached_goal: bool = False):
        """结束回合"""
        # 释放视频写入器
        if self.video_writer is not None:
            self.video_writer.release()
            self.video_writer = None
        
        if self.collector.end_episode(reached_goal):
            self.current_episode += 1
            status = "✓ 成功" if reached_goal else "× 未完成"
            self.get_logger().info(f"回合结束 {status} (步数: {self.episode_step})")
        else:
            self.get_logger().warn("回合数据不足，未保存")
        
        self.is_collecting = False
    
    def compute_reward(self, position: np.ndarray, perception_result) -> float:
        """计算奖励
        
        基于 ArUco 检测的目标深度和障碍物信息计算奖励
        """
        reward = 0.0
        cfg = self.config.reward
        
        # 使用 ArUco 检测的目标深度作为目标距离
        if perception_result.target_detected and perception_result.target_distance > 0:
            goal_dist = perception_result.target_distance
        else:
            # 未检测到目标时，使用上次的距离或默认值
            goal_dist = self.prev_goal_distance if self.prev_goal_distance else 10.0
        
        # 距离进步奖励（接近目标得正奖励）
        if self.prev_goal_distance is not None and perception_result.target_detected:
            progress = self.prev_goal_distance - goal_dist
            reward += progress * cfg.distance_scale
            
            # 显著进步额外奖励
            if progress > 0.05:
                reward += cfg.progress_bonus
        
        # 到达目标奖励
        if perception_result.target_detected and goal_dist < cfg.goal_threshold:
            reward += cfg.goal_reward
            self.get_logger().info(f"🎯 接近目标！距离: {goal_dist:.2f}m")
        
        # 障碍物惩罚（使用梯度检测+3D投影的障碍物距离）
        gradient_dist = getattr(perception_result.obstacle_info, 'gradient_obstacle_distance', 10.0)
        if gradient_dist < cfg.min_safe_distance:
            danger = 1.0 - (gradient_dist / cfg.min_safe_distance)
            reward -= cfg.obstacle_penalty_scale * (danger ** 2)
        
        # 碰撞惩罚
        if perception_result.collision_risk:
            reward -= cfg.collision_penalty
        
        # 朝向奖励（目标在画面中心得正奖励）
        if perception_result.target_detected:
            # heading_to_target 是归一化的偏移量 [-1, 1]，0 表示正中央
            alignment = 1.0 - abs(perception_result.heading_to_target)
            reward += cfg.heading_reward_scale * alignment
        
        # 未检测到目标的惩罚
        if not perception_result.target_detected:
            reward -= cfg.no_target_penalty
        
        # 时间惩罚
        reward -= cfg.time_penalty
        
        # 更新上次目标距离和当前状态（用于打印）
        if perception_result.target_detected:
            self.prev_goal_distance = goal_dist
            self.last_target_dist = goal_dist
        else:
            self.last_target_dist = -1.0
        
        self.last_reward = reward
        
        return reward
    
    def collect_step(self):
        """收集一步数据"""
        if not self.is_collecting:
            return False
        
        with self._data_lock:
            rgb = self._current_rgb.copy()
            rgb_small = self._current_rgb_small.copy()
            depth = self._current_depth.copy()
            position = self._current_position.copy()
            velocity = self._current_velocity.copy()
            cmd = self._current_cmd.copy()
            
            # IMU 数据
            imu_linear_acc = self._imu_linear_acc.copy()
            imu_angular_vel = self._imu_angular_vel.copy()
            imu_orientation = self._imu_orientation.copy()
            
            # 电机/编码器数据
            wheel_velocities = self._wheel_velocities.copy()
            wheel_positions = self._wheel_positions.copy()
            
            # 电池状态
            battery_voltage = self._battery_voltage
            battery_percentage = self._battery_percentage
        
        # 运行感知（计时）
        t0 = time.time()
        perception_result = self.perception.process(rgb, depth)
        t1 = time.time()
        
        # 每10步打印详细信息
        if self.episode_step % 10 == 0:
            target_info = ""
            if perception_result.target_detected:
                target_info = f", 目标距离: {perception_result.target_distance:.2f}m"
            else:
                target_info = ", 未检测到目标"
            self.get_logger().info(f"感知耗时: {(t1-t0)*1000:.0f}ms{target_info}")
        
        # 发布检测可视化到 RViz
        self.publish_detection_visualization(rgb, perception_result)
        
        # 计算目标信息（使用 ArUco 检测 + 里程计融合）
        pos_2d = position[:2]
        yaw = position[2]  # 机器人朝向
        
        # 初始化中间计算变量（用于记录原始数据）
        relative_angle = 0.0
        target_rel_x = 0.0
        target_rel_y = 0.0
        
        if perception_result.target_detected and perception_result.target_distance > 0:
            # ArUco 检测到目标，更新全局目标位置
            target_dist_aruco = perception_result.target_distance
            
            # 从相机图像计算目标相对于机器人的方向
            # heading_to_target 是目标在图像中的归一化水平偏移 [-1, 1]
            # 将其转换为相对角度
            fov_horizontal = 1.0  # D435i 水平视场角约 87 度，这里用弧度近似
            relative_angle = -perception_result.heading_to_target * fov_horizontal / 2
            
            # 计算目标相对于机器人的位置（机器人坐标系）
            target_rel_x = target_dist_aruco * np.cos(relative_angle)
            target_rel_y = target_dist_aruco * np.sin(relative_angle)
            
            # 转换到全局坐标系
            cos_yaw, sin_yaw = np.cos(yaw), np.sin(yaw)
            target_global_x = pos_2d[0] + cos_yaw * target_rel_x - sin_yaw * target_rel_y
            target_global_y = pos_2d[1] + sin_yaw * target_rel_x + cos_yaw * target_rel_y
            
            self.aruco_goal_global = np.array([target_global_x, target_global_y], dtype=np.float32)
            self.aruco_last_seen_step = self.episode_step
            
            goal_vec = self.aruco_goal_global - pos_2d
            goal_dist = target_dist_aruco  # 使用 ArUco 直接测量的距离
            
        elif self.aruco_goal_global is not None:
            # ArUco 未检测到，但之前检测到过，使用里程计维持估计
            goal_vec = self.aruco_goal_global - pos_2d
            goal_dist = np.linalg.norm(goal_vec)
            
            # 提示：目标不可见，使用里程计估计
            steps_since_seen = self.episode_step - self.aruco_last_seen_step
            if self.episode_step % 20 == 0:
                self.get_logger().warn(
                    f"ArUco 不可见 ({steps_since_seen} 步)，使用里程计估计，距离: {goal_dist:.2f}m"
                )
        else:
            # 从未检测到 ArUco，使用配置的固定目标位置
            goal_vec = self.goal_position - pos_2d
            goal_dist = np.linalg.norm(goal_vec)
        
        # 计算目标方向向量（机器人坐标系）
        if goal_dist > 0.01:
            # 全局目标向量转换到机器人坐标系
            cos_yaw, sin_yaw = np.cos(yaw), np.sin(yaw)
            goal_vec_robot_x = cos_yaw * goal_vec[0] + sin_yaw * goal_vec[1]
            goal_vec_robot_y = -sin_yaw * goal_vec[0] + cos_yaw * goal_vec[1]
            goal_vec_robot = np.array([goal_vec_robot_x, goal_vec_robot_y], dtype=np.float32)
            goal_vec_norm = goal_vec_robot / np.linalg.norm(goal_vec_robot)
        else:
            goal_vec_norm = np.zeros(2, dtype=np.float32)
        
        # 归一化目标距离
        max_dist = 10.0
        goal_dist_norm = min(goal_dist / max_dist, 1.0)
        
        # 保存 goal_vec_y 用于实时方向提示
        self._last_goal_vec_y = goal_vec_norm[1] if len(goal_vec_norm) > 1 else 0.0
        
        # 计算奖励
        reward = self.compute_reward(position, perception_result)
        
        # 归一化动作
        action_norm = np.array([
            cmd[0] / self.config.robot.max_linear_vel,
            cmd[1] / self.config.robot.max_angular_vel
        ], dtype=np.float32)
        action_norm = np.clip(action_norm, -1.0, 1.0)
        
        # 归一化速度（当前实际速度）
        velocity_norm = np.array([
            velocity[0] / self.config.robot.max_linear_vel,
            velocity[1] / self.config.robot.max_angular_vel
        ], dtype=np.float32)
        velocity_norm = np.clip(velocity_norm, -1.0, 1.0)
        
        # 处理深度图：缩放到 64x64 并归一化
        import cv2
        depth_small = cv2.resize(depth, (64, 64), interpolation=cv2.INTER_AREA)
        # 归一化深度到 [0, 1]，最大距离设为 10m
        max_depth = 10.0
        depth_norm = np.clip(depth_small / max_depth, 0.0, 1.0).astype(np.float32)
        depth_norm = depth_norm[:, :, np.newaxis]  # 添加通道维度 (64, 64, 1)
        
        # 检查是否到达目标（基于 ArUco 检测的深度）
        target_dist = perception_result.target_distance if perception_result.target_detected else -1.0
        reached_goal = (target_dist > 0) and (target_dist < self.config.reward.goal_threshold)
        
        # 检查是否超时
        timeout = self.episode_step >= self.max_steps
        
        # 计算目标像素位置 和 ArUco 原始数据
        target_pixel_pos = None
        aruco_id = -1
        aruco_corners = None
        aruco_center_pixel = None
        aruco_distance_raw = -1.0
        
        if perception_result.target_detected:
            # 从 ArUco 检测结果获取中心点
            if perception_result.all_aruco_detections:
                aruco = perception_result.all_aruco_detections[0]
                target_pixel_pos = np.array(aruco.center, dtype=np.float32)
                aruco_id = aruco.marker_id
                aruco_corners = aruco.corners
                aruco_center_pixel = np.array(aruco.center, dtype=np.float32)
                aruco_distance_raw = aruco.distance
            elif perception_result.all_detections:
                det = perception_result.all_detections[0]
                target_pixel_pos = np.array(det.center, dtype=np.float32)
        
        # 深度图统计
        valid_depth = depth[depth > 0.1]  # 过滤无效深度
        depth_min = float(valid_depth.min()) if len(valid_depth) > 0 else -1.0
        depth_mean = float(valid_depth.mean()) if len(valid_depth) > 0 else -1.0
        
        # 目标区域深度
        depth_at_target = -1.0
        if target_pixel_pos is not None:
            u, v = int(target_pixel_pos[0]), int(target_pixel_pos[1])
            # 取目标周围 5x5 区域的深度中值
            h, w = depth.shape
            u = np.clip(u, 2, w - 3)
            v = np.clip(v, 2, h - 3)
            target_region = depth[v-2:v+3, u-2:u+3]
            valid_region = target_region[target_region > 0.1]
            if len(valid_region) > 0:
                depth_at_target = float(np.median(valid_region))
        
        # 准备中间计算值（用于离线验证/重算）
        # 注意：这些变量在上面的 if-elif-else 分支中计算
        calc_relative_angle = relative_angle if perception_result.target_detected else 0.0
        calc_target_rel_robot = np.array([target_rel_x, target_rel_y], dtype=np.float32) \
            if perception_result.target_detected and perception_result.target_distance > 0 else None
        calc_target_global = self.aruco_goal_global
        calc_goal_vector_global = goal_vec  # 全局目标向量（未转换到机器人坐标系）
        
        # 记录数据（包含完整的传感器数据 + 原始数据）
        self.collector.record_step(
            # 核心数据（归一化后）
            image=rgb_small,
            action=action_norm,
            reward=reward,
            goal_vector=goal_vec_norm,
            goal_distance=goal_dist_norm,
            position=position,
            depth=depth_norm,
            velocity=velocity_norm,
            # IMU 数据
            imu_linear_acc=imu_linear_acc,
            imu_angular_vel=imu_angular_vel,
            imu_orientation=imu_orientation,
            # 电机/编码器数据
            wheel_velocities=wheel_velocities,
            wheel_positions=wheel_positions,
            # 系统状态
            battery_voltage=battery_voltage,
            battery_percentage=battery_percentage,
            # 感知信息
            target_detected=perception_result.target_detected,
            target_pixel_pos=target_pixel_pos,
            min_obstacle_dist=getattr(perception_result.obstacle_info, 'gradient_obstacle_distance', 10.0),  # 梯度+3D投影
            # 控制标志
            is_first=(self.episode_step == 0),
            is_last=(reached_goal or timeout),
            is_terminal=reached_goal,
            # ===== 【新增】原始数据（用于离线重算）=====
            cmd_raw=cmd,                                    # 原始控制命令 [m/s, rad/s]
            velocity_raw=velocity,                          # 原始速度 [m/s, rad/s]
            aruco_id=aruco_id,                              # ArUco ID
            aruco_corners=aruco_corners,                    # ArUco 角点像素坐标
            aruco_center_pixel=aruco_center_pixel,          # ArUco 中心像素坐标
            aruco_distance_raw=aruco_distance_raw,          # ArUco 原始深度距离
            heading_to_target=perception_result.heading_to_target,  # 原始 heading
            relative_angle=calc_relative_angle,             # 计算的相对角度
            target_rel_robot=calc_target_rel_robot,         # 目标相对机器人位置
            target_global=calc_target_global,               # 目标全局坐标
            goal_vector_global=calc_goal_vector_global,     # 全局目标向量
            goal_distance_raw=goal_dist,                    # 原始目标距离（米）
            depth_at_target=depth_at_target,                # 目标区域深度
            depth_min=depth_min,                            # 深度最小值
            depth_mean=depth_mean,                          # 深度平均值
        )
        
        self.episode_step += 1
        self.prev_position = position
        
        # 检查回合结束
        if reached_goal:
            self.get_logger().info("🎯 到达目标！")
            self.end_episode(reached_goal=True)
            return True
        
        if timeout:
            self.get_logger().info("⏰ 回合超时")
            self.end_episode(reached_goal=False)
            return True
        
        return False
    
    def publish_detection_visualization(self, rgb: np.ndarray, perception_result):
        """发布检测可视化到 RViz 并保存视频"""
        # 1. 创建带检测框的可视化图像
        vis_img = rgb.copy()
        
        # 添加回合/步数信息
        info_text = f"Episode {self.current_episode + 1} | Step {self.episode_step}"
        cv2.putText(vis_img, info_text, (10, 25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        
        # 添加目标距离信息
        if perception_result.target_detected:
            dist_text = f"Target: {perception_result.target_distance:.2f}m"
            cv2.putText(vis_img, dist_text, (10, 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        else:
            cv2.putText(vis_img, "Target: Not detected", (10, 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        # 添加奖励信息
        reward_text = f"Reward: {self.last_reward:+.2f}"
        cv2.putText(vis_img, reward_text, (10, 75),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # 如果有 YOLO 检测结果，画框（绿色）
        if perception_result.all_detections:
            for det in perception_result.all_detections:
                x1, y1, x2, y2 = det.bbox
                # 画框
                cv2.rectangle(vis_img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                # 画中心点
                cx, cy = det.center
                cv2.circle(vis_img, (cx, cy), 5, (255, 0, 0), -1)
                # 标签
                label = f"{det.class_name}: {det.confidence:.2f}"
                cv2.putText(vis_img, label, (int(x1), int(y1) - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # 如果有 ArUco 检测结果，画框（青色）
        if perception_result.all_aruco_detections:
            for aruco_det in perception_result.all_aruco_detections:
                # 画边框（四边形）
                corners = aruco_det.corners.astype(np.int32)
                cv2.polylines(vis_img, [corners.reshape((-1, 1, 2))], True, (0, 255, 255), 2)
                
                # 画中心点（红色）
                cx, cy = aruco_det.center
                cv2.circle(vis_img, (cx, cy), 8, (255, 0, 0), -1)
                
                # 画十字标记（更醒目）
                cross_size = 15
                cv2.line(vis_img, (cx - cross_size, cy), (cx + cross_size, cy), (255, 255, 0), 2)
                cv2.line(vis_img, (cx, cy - cross_size), (cx, cy + cross_size), (255, 255, 0), 2)
                
                # 标签：ID 和距离
                x1, y1, x2, y2 = aruco_det.bbox
                if aruco_det.distance > 0:
                    label = f"ArUco ID:{aruco_det.marker_id} {aruco_det.distance:.2f}m"
                else:
                    label = f"ArUco ID:{aruco_det.marker_id}"
                
                # 背景框使文字更清晰
                (text_w, text_h), baseline = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(vis_img, (x1, y1 - text_h - 10), (x1 + text_w, y1), (0, 0, 0), -1)
                cv2.putText(vis_img, label, (x1, y1 - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        # 显示检测来源
        if perception_result.detection_source != "none":
            source_text = f"Source: {perception_result.detection_source.upper()}"
            cv2.putText(vis_img, source_text, (10, 100),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # 2. 写入视频帧
        if self.video_writer is not None and self.video_writer.isOpened():
            # OpenCV VideoWriter 需要 BGR 格式
            bgr_frame = cv2.cvtColor(vis_img, cv2.COLOR_RGB2BGR)
            self.video_writer.write(bgr_frame)
        
        # 3. 发布图像到 RViz
        try:
            img_msg = self.cv_bridge.cv2_to_imgmsg(vis_img, "rgb8")
            img_msg.header.stamp = self.get_clock().now().to_msg()
            img_msg.header.frame_id = "camera_0_link"
            self.pub_detection_image.publish(img_msg)
        except Exception as e:
            self.get_logger().error(f"发布检测图像失败: {e}")
        
        # 【新增】发布梯度检测障碍物可视化图像
        try:
            if depth is not None:
                gradient_vis_img = self.perception.depth_processor.visualize_gradient_detection(
                    depth, perception_result.obstacle_info if perception_result else None
                )
                # BGR 转 RGB
                gradient_vis_rgb = cv2.cvtColor(gradient_vis_img, cv2.COLOR_BGR2RGB)
                msg = self.cv_bridge.cv2_to_imgmsg(gradient_vis_rgb, "rgb8")
                msg.header.stamp = self.get_clock().now().to_msg()
                msg.header.frame_id = "camera_0_link"
                self.pub_obstacle_detection_image.publish(msg)
        except Exception as e:
            pass
        
        # 2. 发布 3D Marker（用于在 RViz 3D 视图中显示）
        marker_array = MarkerArray()
        
        # 清除旧标记
        clear_marker = Marker()
        clear_marker.header.stamp = self.get_clock().now().to_msg()
        clear_marker.header.frame_id = "camera_0_link"
        clear_marker.ns = "detections"
        clear_marker.action = Marker.DELETEALL
        marker_array.markers.append(clear_marker)
        
        # 如果检测到目标，在 3D 视图中显示
        if perception_result.target_detected and perception_result.target_distance > 0:
            target_depth = perception_result.target_distance
            cx, cy = perception_result.target_center
            
            # 简化的相机内参（假设 640x480，fx=fy=500）
            fx, fy = 500.0, 500.0
            cx_cam, cy_cam = 320.0, 240.0
            
            x_3d = (cx - cx_cam) * target_depth / fx
            y_3d = (cy - cy_cam) * target_depth / fy
            z_3d = target_depth
            
            # 球体标记（目标点）
            sphere = Marker()
            sphere.header.stamp = self.get_clock().now().to_msg()
            sphere.header.frame_id = "camera_0_link"
            sphere.ns = "detections"
            sphere.id = 0
            sphere.type = Marker.SPHERE
            sphere.action = Marker.ADD
            sphere.pose.position.x = z_3d  # ROS 相机坐标系：z 向前
            sphere.pose.position.y = -x_3d  # x 向右 -> y 向左
            sphere.pose.position.z = -y_3d  # y 向下 -> z 向上
            sphere.pose.orientation.w = 1.0
            sphere.scale.x = 0.15
            sphere.scale.y = 0.15
            sphere.scale.z = 0.15
            sphere.color = ColorRGBA(r=0.0, g=1.0, b=0.0, a=0.8)
            sphere.lifetime.sec = 0
            sphere.lifetime.nanosec = 500000000  # 0.5 秒
            marker_array.markers.append(sphere)
            
            # 文本标记
            text = Marker()
            text.header.stamp = self.get_clock().now().to_msg()
            text.header.frame_id = "camera_0_link"
            text.ns = "detection_labels"
            text.id = 0
            text.type = Marker.TEXT_VIEW_FACING
            text.action = Marker.ADD
            text.pose.position.x = z_3d
            text.pose.position.y = -x_3d
            text.pose.position.z = -y_3d + 0.2
            text.scale.z = 0.1
            text.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=1.0)
            text.text = f"Target: {target_depth:.2f}m"
            text.lifetime.sec = 0
            text.lifetime.nanosec = 500000000
            marker_array.markers.append(text)
        
        self.pub_markers.publish(marker_array)
    
    def run_perception_only(self):
        """
        仅运行感知并发布可视化（不记录数据）
        
        用于回合间隙，方便用户观察新位置是否能检测到目标
        """
        with self._data_lock:
            rgb = self._current_rgb.copy()
            depth = self._current_depth.copy()
        
        # 运行感知
        perception_result = self.perception.process(rgb, depth)
        
        # 发布可视化（但不写入视频）
        self._publish_perception_preview(rgb, depth, perception_result)
        
        return perception_result
    
    def _publish_perception_preview(self, rgb: np.ndarray, depth: np.ndarray, perception_result):
        """发布感知预览（回合间隙使用，不写入视频）"""
        vis_img = rgb.copy()
        
        # 添加"预览模式"提示
        cv2.putText(vis_img, "[PREVIEW MODE - Between Episodes]", (10, 25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        
        # 目标距离信息
        if perception_result.target_detected:
            dist_text = f"Target: {perception_result.target_distance:.2f}m ({perception_result.detection_source})"
            cv2.putText(vis_img, dist_text, (10, 55),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        else:
            cv2.putText(vis_img, "Target: Not detected", (10, 55),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        # ArUco 检测可视化
        if perception_result.all_aruco_detections:
            for aruco_det in perception_result.all_aruco_detections:
                # 画边框
                corners = aruco_det.corners.astype(np.int32)
                cv2.polylines(vis_img, [corners.reshape((-1, 1, 2))], True, (0, 255, 255), 3)
                
                # 画中心点和十字
                cx, cy = aruco_det.center
                cv2.circle(vis_img, (cx, cy), 10, (255, 0, 0), -1)
                cv2.line(vis_img, (cx - 20, cy), (cx + 20, cy), (255, 255, 0), 3)
                cv2.line(vis_img, (cx, cy - 20), (cx, cy + 20), (255, 255, 0), 3)
                
                # 标签
                x1, y1, _, _ = aruco_det.bbox
                if aruco_det.distance > 0:
                    label = f"ArUco ID:{aruco_det.marker_id} {aruco_det.distance:.2f}m"
                else:
                    label = f"ArUco ID:{aruco_det.marker_id}"
                
                (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                cv2.rectangle(vis_img, (x1, y1 - text_h - 10), (x1 + text_w + 5, y1), (0, 0, 0), -1)
                cv2.putText(vis_img, label, (x1, y1 - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        # YOLO 检测可视化
        if perception_result.all_detections:
            for det in perception_result.all_detections:
                x1, y1, x2, y2 = det.bbox
                cv2.rectangle(vis_img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                cx, cy = det.center
                cv2.circle(vis_img, (cx, cy), 5, (255, 0, 0), -1)
                label = f"{det.class_name}: {det.confidence:.2f}"
                cv2.putText(vis_img, label, (int(x1), int(y1) - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # 发布到 RViz
        try:
            img_msg = self.cv_bridge.cv2_to_imgmsg(vis_img, "rgb8")
            img_msg.header.stamp = self.get_clock().now().to_msg()
            img_msg.header.frame_id = "camera_0_link"
            self.pub_detection_image.publish(img_msg)
        except Exception as e:
            self.get_logger().error(f"发布预览图像失败: {e}")
        
        # 【新增】发布梯度检测障碍物可视化图像
        try:
            if depth is not None:
                gradient_vis_img = self.perception.depth_processor.visualize_gradient_detection(
                    depth, perception_result.obstacle_info if perception_result else None
                )
                # BGR 转 RGB
                gradient_vis_rgb = cv2.cvtColor(gradient_vis_img, cv2.COLOR_BGR2RGB)
                msg = self.cv_bridge.cv2_to_imgmsg(gradient_vis_rgb, "rgb8")
                msg.header.stamp = self.get_clock().now().to_msg()
                msg.header.frame_id = "camera_0_link"
                self.pub_obstacle_detection_image.publish(msg)
        except Exception as e:
            pass
    
    def stop(self):
        """停止机器人"""
        self.pub_cmd.publish(Twist())
    
    def print_status(self):
        """打印状态，包含实时方向提示"""
        # 目标距离信息
        if self.last_target_dist > 0:
            dist_str = f"{self.last_target_dist:.2f}m"
        else:
            dist_str = "N/A"
        
        # 获取当前 goal_vector 的 y 分量来判断方向
        with self._data_lock:
            cmd = self._current_cmd.copy()
        
        # 方向提示（帮助操作员正确操作）
        if hasattr(self, '_last_goal_vec_y'):
            goal_y = self._last_goal_vec_y
            if goal_y > 0.15:
                direction_hint = "← 按j左转"
                hint_color = "\033[93m"  # 黄色
            elif goal_y < -0.15:
                direction_hint = "→ 按l右转"
                hint_color = "\033[93m"  # 黄色
            else:
                direction_hint = "↑ 按i直行"
                hint_color = "\033[92m"  # 绿色
            
            # 检查操作是否正确
            angular = cmd[1]
            if goal_y > 0.15 and angular < -0.05:
                direction_hint = "⚠ 应左转!"
                hint_color = "\033[91m"  # 红色
            elif goal_y < -0.15 and angular > 0.05:
                direction_hint = "⚠ 应右转!"
                hint_color = "\033[91m"  # 红色
        else:
            direction_hint = ""
            hint_color = ""
        
        reset_color = "\033[0m" if hint_color else ""
        
        print(f"\r[回合 {self.current_episode}/{self.target_episodes}] "
              f"步数: {self.episode_step} | "
              f"目标: {dist_str} | "
              f"奖励: {self.last_reward:+.2f} | "
              f"{hint_color}{direction_hint}{reset_color}   ", end='', flush=True)


def print_collection_summary(node, config):
    """打印数据收集摘要并保存统计文件"""
    from datetime import datetime
    import pickle
    
    stats = node.collector.get_stats()
    save_dir = node.save_dir
    video_dir = node.video_dir
    
    # 统计保存的文件
    pkl_files = list(save_dir.glob("nav_episode_*.pkl"))
    pkl_size = sum(f.stat().st_size for f in pkl_files) if pkl_files else 0
    
    # 统计视频文件
    video_files = list(video_dir.glob("episode_*.mp4"))
    video_size = sum(f.stat().st_size for f in video_files) if video_files else 0
    
    # 分析每个回合的详细信息
    episode_details = []
    reward_list = []
    steps_list = []
    
    for pkl_file in sorted(pkl_files):
        try:
            with open(pkl_file, 'rb') as f:
                ep_data = pickle.load(f)
            
            metadata = ep_data.get('metadata', {})
            ep_reward = float(ep_data['reward'].sum())
            ep_steps = len(ep_data['reward'])
            ep_success = metadata.get('reached_goal', False)
            
            episode_details.append({
                'file': pkl_file.name,
                'steps': ep_steps,
                'reward': ep_reward,
                'success': ep_success,
            })
            reward_list.append(ep_reward)
            steps_list.append(ep_steps)
        except Exception as e:
            pass
    
    # 计算详细统计
    if reward_list:
        reward_min = min(reward_list)
        reward_max = max(reward_list)
        reward_std = float(np.std(reward_list))
        steps_min = min(steps_list)
        steps_max = max(steps_list)
    else:
        reward_min = reward_max = reward_std = 0
        steps_min = steps_max = 0
    
    # 生成统计文本
    summary_lines = []
    summary_lines.append("=" * 60)
    summary_lines.append("  数据收集统计报告")
    summary_lines.append("=" * 60)
    summary_lines.append("")
    summary_lines.append(f"收集时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    summary_lines.append(f"数据目录: {save_dir}")
    summary_lines.append("")
    summary_lines.append("【回合统计】")
    summary_lines.append(f"  总回合数:       {stats['episode_count']}")
    summary_lines.append(f"  成功回合:       {stats['successful_episodes']}")
    summary_lines.append(f"  成功率:         {stats['success_rate']*100:.1f}%")
    summary_lines.append("")
    summary_lines.append("【步数统计】")
    summary_lines.append(f"  总步数:         {stats['total_steps']}")
    summary_lines.append(f"  平均步数/回合:  {stats['avg_steps']:.1f}")
    summary_lines.append(f"  最少步数:       {steps_min}")
    summary_lines.append(f"  最多步数:       {steps_max}")
    summary_lines.append("")
    summary_lines.append("【奖励统计】")
    summary_lines.append(f"  总奖励:         {stats['total_reward']:.2f}")
    summary_lines.append(f"  平均奖励/回合:  {stats['avg_reward']:.2f}")
    summary_lines.append(f"  最低奖励:       {reward_min:.2f}")
    summary_lines.append(f"  最高奖励:       {reward_max:.2f}")
    summary_lines.append(f"  奖励标准差:     {reward_std:.2f}")
    summary_lines.append("")
    summary_lines.append("【数据文件】")
    summary_lines.append(f"  文件数:         {len(pkl_files)}")
    summary_lines.append(f"  总大小:         {pkl_size / 1024 / 1024:.2f} MB")
    summary_lines.append(f"  平均大小:       {pkl_size / 1024 / max(1, len(pkl_files)):.1f} KB/回合")
    summary_lines.append("")
    summary_lines.append("【视频文件】")
    summary_lines.append(f"  文件数:         {len(video_files)}")
    summary_lines.append(f"  总大小:         {video_size / 1024 / 1024:.2f} MB")
    summary_lines.append("")
    summary_lines.append("【配置信息】")
    summary_lines.append(f"  目标检测:       {'ArUco' if getattr(config.perception, 'enable_aruco', False) else ''}"
                        f"{'+YOLO' if config.perception.enable_yolo else ''}")
    if hasattr(config.perception, 'aruco_target_ids'):
        summary_lines.append(f"  ArUco 目标ID:   {list(config.perception.aruco_target_ids)}")
    summary_lines.append(f"  控制频率:       {config.robot.control_freq} Hz")
    summary_lines.append(f"  最大步数/回合:  {config.task.max_steps}")
    summary_lines.append(f"  目标阈值:       {config.reward.goal_threshold} m")
    summary_lines.append("")
    summary_lines.append("【回合详情】")
    summary_lines.append("-" * 50)
    summary_lines.append(f"{'文件名':<25} {'步数':>6} {'奖励':>10} {'结果':>8}")
    summary_lines.append("-" * 50)
    for ep in episode_details:
        result = "✓ 成功" if ep['success'] else "× 失败"
        summary_lines.append(f"{ep['file']:<25} {ep['steps']:>6} {ep['reward']:>10.2f} {result:>8}")
    summary_lines.append("-" * 50)
    summary_lines.append("")
    summary_lines.append("【数据格式 v2】")
    summary_lines.append("  每个 .pkl 文件包含:")
    summary_lines.append("  [核心数据]")
    summary_lines.append("    - image:           (N, 64, 64, 3) uint8   RGB图像")
    summary_lines.append("    - depth:           (N, 64, 64, 1) float32 深度图(归一化)")
    summary_lines.append("    - action:          (N, 2) float32         期望动作[线,角]")
    summary_lines.append("    - reward:          (N,) float32           奖励")
    summary_lines.append("    - goal_vector:     (N, 2) float32         目标方向")
    summary_lines.append("    - goal_distance:   (N, 1) float32         目标距离(归一化)")
    summary_lines.append("  [里程计数据]")
    summary_lines.append("    - position:        (N, 3) float32         位置[x,y,yaw]")
    summary_lines.append("    - velocity:        (N, 2) float32         实际速度[线,角]")
    summary_lines.append("  [IMU 数据]")
    summary_lines.append("    - imu_linear_acc:  (N, 3) float32         加速度[ax,ay,az]")
    summary_lines.append("    - imu_angular_vel: (N, 3) float32         角速度[wx,wy,wz]")
    summary_lines.append("    - imu_orientation: (N, 4) float32         姿态四元数")
    summary_lines.append("  [编码器数据]")
    summary_lines.append("    - wheel_velocities:(N, 4) float32         轮速[fl,fr,rl,rr]")
    summary_lines.append("    - wheel_positions: (N, 4) float32         轮位置[fl,fr,rl,rr]")
    summary_lines.append("  [系统状态]")
    summary_lines.append("    - battery_voltage: (N, 1) float32         电池电压")
    summary_lines.append("    - battery_percent: (N, 1) float32         电池百分比")
    summary_lines.append("  [感知信息]")
    summary_lines.append("    - target_detected: (N,) bool              是否检测到目标")
    summary_lines.append("    - target_pixel_pos:(N, 2) float32         目标像素位置")
    summary_lines.append("    - min_obstacle_dist:(N, 1) float32        最近障碍物距离")
    summary_lines.append("  [时间戳]")
    summary_lines.append("    - timestamp:       (N,) float             绝对时间戳")
    summary_lines.append("    - dt:              (N,) float             时间间隔")
    summary_lines.append("  [控制标志]")
    summary_lines.append("    - is_first/is_last/is_terminal: bool      回合标志")
    summary_lines.append("    - metadata:        dict                   元数据")
    summary_lines.append("")
    summary_lines.append("=" * 60)
    summary_lines.append("下一步:")
    summary_lines.append(f"  1. 查看视频: vlc {video_dir}/episode_0000.mp4")
    summary_lines.append(f"  2. 训练模型: ./scripts/offline_train.sh --data-dir {save_dir}")
    summary_lines.append("=" * 60)
    
    # 保存统计文件
    summary_file = save_dir / "collection_summary.txt"
    with open(summary_file, 'w', encoding='utf-8') as f:
        f.write('\n'.join(summary_lines))
    
    # 打印到终端
    print("\n")
    for line in summary_lines:
        print(line)
    print()
    print(f"统计报告已保存: {summary_file}")


def main(args=None):
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Data Collect Node')
    parser.add_argument('--config', type=str, default=None,
                       help='配置文件路径')
    parser.add_argument('--episodes', type=int, default=None,
                       help='目标收集回合数')
    parser.add_argument('--save-dir', type=str, default=None,
                       help='数据保存目录')
    
    parsed_args, remaining = parser.parse_known_args()
    
    rclpy.init(args=remaining)
    
    # 加载配置
    config = load_shared_config(parsed_args.config)
    
    # 覆盖配置
    if parsed_args.episodes:
        config.collect.episodes = parsed_args.episodes
    if parsed_args.save_dir:
        config.collect.save_dir = parsed_args.save_dir
    
    # 创建节点
    node = DataCollectNode(config)
    
    try:
        # 等待连接
        print("等待传感器连接...")
        if not node.wait_for_connection(timeout=30.0):
            print("❌ 传感器连接超时")
            return
        print("✓ 传感器连接成功")
        
        # 初始化感知系统
        node.perception.initialize()
        
        print("\n" + "="*50)
        print("  数据收集模式")
        print("="*50)
        print("操作说明:")
        print("  - 使用键盘控制小车移动")
        print("  - 回合结束后按 Enter 继续下一回合")
        print("  - 输入 q 退出数据收集")
        print("  - 按 Ctrl+C 强制退出")
        print("="*50 + "\n")
        
        # 主循环 - 使用简单的时间控制，避免 rate.sleep() 问题
        loop_period = 1.0 / config.robot.control_freq  # 100ms for 10Hz
        
        # 等待用户准备好开始第一个回合
        print("将小车放到起点位置，准备好后按 Enter 开始第一个回合...")
        input()
        node.start_episode()
        
        while rclpy.ok() and node.current_episode < node.target_episodes:
            loop_start = time.time()
            
            # 处理 ROS 回调
            rclpy.spin_once(node, timeout_sec=0.01)
            
            if node.is_collecting:
                episode_done = node.collect_step()
                
                if episode_done and node.current_episode < node.target_episodes:
                    # 回合结束，暂停等待用户
                    node.stop()  # 停止小车
                    print("\n")
                    print("="*50)
                    print(f"  回合 {node.current_episode}/{node.target_episodes} 完成")
                    print("="*50)
                    print("请将小车移回起点位置")
                    print("  检测仍在运行，可在 RViz 中观察目标检测")
                    print("  - 按 Enter 开始下一回合")
                    print("  - 输入 q 退出数据收集")
                    print("="*50)
                    
                    # 使用非阻塞输入，同时继续运行感知
                    import sys
                    import select
                    
                    user_input = ""
                    while True:
                        # 处理 ROS 回调
                        rclpy.spin_once(node, timeout_sec=0.05)
                        
                        # 运行感知并发布可视化（不记录数据）
                        perception_result = node.run_perception_only()
                        
                        # 打印实时检测状态
                        if perception_result.target_detected:
                            status = f"\r[预览] 目标检测到: {perception_result.target_distance:.2f}m ({perception_result.detection_source})   "
                        else:
                            status = "\r[预览] 目标未检测到，请调整位置...   "
                        print(status, end='', flush=True)
                        
                        # 非阻塞检查输入
                        if sys.stdin in select.select([sys.stdin], [], [], 0)[0]:
                            user_input = sys.stdin.readline().strip().lower()
                            break
                        
                        time.sleep(0.1)
                    
                    print()  # 换行
                    
                    if user_input == 'q':
                        print("用户选择退出")
                        break
                    
                    print(f"\n开始回合 {node.current_episode + 1}...")
                    node.start_episode()
            
            node.print_status()
            
            # 简单的时间控制（不使用 rate.sleep()）
            elapsed = time.time() - loop_start
            if elapsed < loop_period:
                time.sleep(loop_period - elapsed)
        
        # 打印收集结果
        print_collection_summary(node, config)
    
    except KeyboardInterrupt:
        print("\n\n收到中断信号，保存数据...")
        if node.is_collecting:
            node.end_episode(reached_goal=False)
        print_collection_summary(node, config)
    finally:
        node.stop()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
