#!/usr/bin/env python3
"""
多目标导航部署桥接节点

使用单导航模型+目标调度器方案进行多目标导航。
与 ros_bridge_node.py 类似，但集成了 MultiTargetManager。
"""

import sys
import time
import threading
import signal
import numpy as np
import os
from pathlib import Path
from datetime import datetime
import pickle

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from cv_bridge import CvBridge
import cv2

from geometry_msgs.msg import Twist
from sensor_msgs.msg import Image
from nav_msgs.msg import Odometry

import zmq

# 提前导入 matplotlib 并设置 Agg 后端，避免退出时动态导入失败
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

# 添加共享模块路径
PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from shared.protocol import (
    ObservationMessage, ActionMessage,
    MSG_OBSERVATION,
    pack_message, unpack_message
)
from shared.config import SharedConfig, load_shared_config

from jackal_dreamer_ros.perception import PerceptionSystem
from jackal_dreamer_ros.utils import MultiTargetManager, DataCollector


class MultiTargetBridgeNode(Node):
    """
    多目标导航部署桥接节点
    
    功能:
    1. 订阅 ROS2 传感器话题
    2. 使用 MultiTargetManager 管理目标序列
    3. 发送观测到 JAX 推理进程
    4. 接收动作并发布到机器人
    5. 自动切换目标
    6. 【新增】保存完整数据用于后续训练
    """
    
    def __init__(self, config: SharedConfig, save_data: bool = True, output_dir: str = None):
        super().__init__('multi_target_bridge_node')
        
        self.config = config
        self.cv_bridge = CvBridge()
        
        # 数据缓存
        self._data_lock = threading.Lock()
        self._current_rgb = None
        self._current_depth = None
        self._robot_position = np.zeros(2, dtype=np.float32)
        self._robot_yaw = 0.0
        self._robot_velocity = np.zeros(2, dtype=np.float32)
        
        self._rgb_received = False
        self._depth_received = False
        self._odom_received = False
        
        # QoS 配置 - 图像传感器
        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )
        
        # QoS 配置 - 里程计（使用 BEST_EFFORT + VOLATILE 兼容 EKF filtered）
        odom_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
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
            Odometry, robot.topic_odom, self._cb_odom, odom_qos)
        
        # ROS2 发布
        self.pub_cmd = self.create_publisher(Twist, robot.topic_cmd_vel, 10)
        
        # 图像发布 - 使用 BEST_EFFORT QoS 避免发布阻塞（RViz 订阅慢时不影响主循环）
        image_pub_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1  # 只保留最新帧，丢弃旧帧
        )
        self.pub_detection_image = self.create_publisher(
            Image, f'/{robot.namespace}/detection_image', image_pub_qos)
        # 【新增】梯度检测障碍物可视化话题
        self.pub_obstacle_detection_image = self.create_publisher(
            Image, f'/{robot.namespace}/obstacle_detection_image', image_pub_qos)
        
        # 感知系统（含地面过滤）
        perception_cfg = config.perception
        self.perception = PerceptionSystem(
            enable_yolo=False,
            enable_aruco=True,
            aruco_target_ids=None,  # 检测所有 ArUco，不限制 ID
            aruco_dictionary=perception_cfg.aruco_dictionary,
            min_safe_distance=config.reward.min_safe_distance,
            collision_distance=config.reward.collision_distance,
            max_range=perception_cfg.max_depth_range,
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
        
        # 多目标管理器
        self.multi_target_mgr = MultiTargetManager(
            target_aruco_ids=list(config.task.target_aruco_ids),
            goal_threshold=config.task.goal_threshold,
            loop_targets=config.task.loop_targets,
            max_steps_per_target=config.task.max_steps_per_target,
        )
        
        # 回合状态
        self.episode_step = 0
        self.is_first = True
        
        # ZeroMQ
        self.zmq_context = zmq.Context()
        self._zmq_initialized = False
        
        # 控制标志
        self._running = True
        self._paused = config.inference.start_paused
        
        # 缓存用于可视化和数据记录
        self._last_goal_dist = 0.0
        self._last_goal_vec = np.zeros(2, dtype=np.float32)
        self._last_is_estimate = False
        self._last_estimate_confidence = 0.0
        self._last_action = np.zeros(2, dtype=np.float32)
        self._last_rgb = None
        self._last_perception_result = None
        self._last_reward = 0.0
        self._last_reward_breakdown = {}
        self._last_obstacle_dist = 10.0
        self._last_step_result = {}

        self._prev_cmd_sent = None
        self._prev_odom_vel = None
        self._prev_acc_time = None
        
        # 奖励记录
        self._reward_history = []
        self._reward_cumsum = []
        self._goal_distance_history = []
        self._targets_reached_history = []
        self._episode_start_time = time.time()
        self._is_cleaning_up = False
        self._cleanup_lock = threading.Lock()
        
        # ============================================================
        # 统一输出目录（由启动脚本通过 --output-dir 传入）
        # ============================================================
        self._save_data = save_data
        self._data_collector = None
        
        if output_dir:
            self._output_dir = Path(output_dir)
        else:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            self._output_dir = PROJECT_ROOT / "output" / "deploy" / f"deploy_{timestamp}"
        self._output_dir.mkdir(parents=True, exist_ok=True)
        
        # 创建子目录
        self._videos_dir = self._output_dir / "videos"
        self._videos_dir.mkdir(parents=True, exist_ok=True)
        self._gif_dir = self._output_dir / "gif"
        self._gif_dir.mkdir(parents=True, exist_ok=True)
        self._data_dir = self._output_dir / "data"
        self._data_dir.mkdir(parents=True, exist_ok=True)
        self._plots_dir = self._output_dir / "plots"
        self._plots_dir.mkdir(parents=True, exist_ok=True)
        
        # 视频录制
        self._video_writers = {}
        self._video_fps = 10
        self._video_size = (640, 480)
        self._current_episode = 0
        self._video_initialized = False
        self._depth_buffer = []

        self._profile_enabled = os.environ.get('BRIDGE_PROFILE', '0') in ('1', 'true', 'True', 'YES', 'yes', 'on', 'ON')
        self._profile_report_interval_s = float(os.environ.get('BRIDGE_PROFILE_INTERVAL', '5'))
        self._profile_last_report_ts = time.time()
        self._slow_loop_threshold_ms = float(os.environ.get('BRIDGE_SLOW_LOOP_MS', '100'))
        self._profile_loop_count = 0
        self._profile_loop_total_ms = 0.0
        self._profile_loop_max_ms = 0.0
        self._profile_write_rgb_total_ms = 0.0
        self._profile_write_rgb_max_ms = 0.0
        self._profile_write_det_total_ms = 0.0
        self._profile_write_det_max_ms = 0.0
        self._profile_depth_cache_total_ms = 0.0
        self._profile_depth_cache_max_ms = 0.0
        self._profile_obs_total_ms = 0.0
        self._profile_obs_max_ms = 0.0
        self._profile_obs_copy_total_ms = 0.0
        self._profile_obs_copy_max_ms = 0.0
        self._profile_obs_perc_total_ms = 0.0
        self._profile_obs_perc_max_ms = 0.0
        self._profile_obs_mt_total_ms = 0.0
        self._profile_obs_mt_max_ms = 0.0
        self._profile_obs_reward_total_ms = 0.0
        self._profile_obs_reward_max_ms = 0.0
        self._profile_obs_pack_total_ms = 0.0
        self._profile_obs_pack_max_ms = 0.0
        self._profile_perc_depth_total_ms = 0.0
        self._profile_perc_depth_max_ms = 0.0
        self._profile_perc_yolo_total_ms = 0.0
        self._profile_perc_yolo_max_ms = 0.0
        self._profile_perc_aruco_total_ms = 0.0
        self._profile_perc_aruco_max_ms = 0.0
        self._slow_loop_warn_every_s = float(os.environ.get('BRIDGE_SLOW_LOOP_WARN_EVERY_S', '2.0'))
        self._last_slow_loop_warn_ts = 0.0

        self._data_flush_every = int(os.environ.get('BRIDGE_DATA_FLUSH_EVERY', '0'))
        self._vis_every = int(os.environ.get('BRIDGE_VIS_EVERY', '1'))
        self._vis_counter = 0
        self._rgb_video_every = int(os.environ.get('BRIDGE_RGB_VIDEO_EVERY', '2'))
        self._det_video_every = int(os.environ.get('BRIDGE_DET_VIDEO_EVERY', '5'))
        self._rgb_video_counter = 0
        self._det_video_counter = 0
        self._draw_overlay = os.environ.get('BRIDGE_DRAW_OVERLAY', '0') in ('1', 'true', 'True', 'YES', 'yes', 'on', 'ON')
        self._draw_overlay_every = int(os.environ.get('BRIDGE_DRAW_OVERLAY_EVERY', '3'))
        self._save_detection_video = self._save_data or (os.environ.get('BRIDGE_SAVE_DETECTION_VIDEO', '0') in ('1', 'true', 'True', 'YES', 'yes', 'on', 'ON'))
        self._action_poll_timeout_ms = int(os.environ.get('BRIDGE_ACTION_POLL_TIMEOUT_MS', '5'))
        self._action_timeout_warn_every_s = float(os.environ.get('BRIDGE_ACTION_TIMEOUT_WARN_EVERY_S', '5.0'))
        self._last_action_timeout_warn_ts = 0.0

        self._obs_drop_warn_every_s = float(os.environ.get('BRIDGE_OBS_DROP_WARN_EVERY_S', '5.0'))
        self._last_obs_drop_warn_ts = 0.0

        self._got_first_action = False
        self._zmq_init_ts = 0.0
        
        # 数据收集
        if save_data:
            self._data_collector = DataCollector(str(self._output_dir))
            self._data_collector.start_episode()
        
        # 信号处理
        signal.signal(signal.SIGUSR1, self._toggle_pause)
        signal.signal(signal.SIGUSR2, self._reset_episode)
        signal.signal(signal.SIGINT, self._handle_exit)
        signal.signal(signal.SIGTERM, self._handle_exit)
        
        self.get_logger().info("="*60)
        self.get_logger().info("多目标导航部署桥接节点 初始化完成")
        self.get_logger().info("="*60)
        self.get_logger().info(f"目标序列: {list(config.task.target_aruco_ids)}")
        self.get_logger().info(f"循环模式: {config.task.loop_targets}")
        self.get_logger().info("="*60)
    
    def _handle_exit(self, signum, frame):
        """处理退出信号"""
        if signum == signal.SIGINT:
            self.get_logger().info("收到 Ctrl+C，准备退出...")
        else:
            self.get_logger().info(f"收到退出信号 ({signum})，准备退出...")
        self._running = False
    
    def _toggle_pause(self, signum, frame):
        """切换暂停状态"""
        self._paused = not self._paused
        state = "暂停" if self._paused else "运行"
        self.get_logger().info(f"[信号] 切换到: {state}")
        if self._paused:
            self.stop()
    
    def _reset_episode(self, signum, frame):
        """重置回合"""
        self.get_logger().info("[信号] 重置回合")
        self.reset_episode()
    
    def _cb_rgb(self, msg):
        try:
            cv_img = self.cv_bridge.imgmsg_to_cv2(msg, "rgb8")
            with self._data_lock:
                self._current_rgb = cv_img
                self._rgb_received = True
        except Exception as e:
            self.get_logger().error(f"RGB 处理错误: {e}")
    
    def _cb_depth(self, msg):
        try:
            if msg.encoding == "16UC1":
                depth_img = self.cv_bridge.imgmsg_to_cv2(msg, "16UC1")
                depth_meters = depth_img.astype(np.float32) / 1000.0
            elif msg.encoding == "32FC1":
                depth_meters = self.cv_bridge.imgmsg_to_cv2(msg, "32FC1")
            else:
                depth_img = self.cv_bridge.imgmsg_to_cv2(msg, msg.encoding)
                depth_meters = depth_img.astype(np.float32) / 1000.0
            
            with self._data_lock:
                self._current_depth = depth_meters
                self._depth_received = True
        except Exception as e:
            self.get_logger().error(f"深度处理错误: {e}")
    
    def _cb_odom(self, msg):
        with self._data_lock:
            self._robot_position = np.array([
                msg.pose.pose.position.x,
                msg.pose.pose.position.y
            ], dtype=np.float32)
            
            qz = msg.pose.pose.orientation.z
            qw = msg.pose.pose.orientation.w
            self._robot_yaw = 2.0 * np.arctan2(qz, qw)
            
            self._robot_velocity = np.array([
                msg.twist.twist.linear.x,
                msg.twist.twist.angular.z
            ], dtype=np.float32)
            
            self._odom_received = True
    
    def is_connected(self) -> bool:
        with self._data_lock:
            return self._rgb_received and self._depth_received and self._odom_received
    
    def wait_for_connection(self, timeout: float = 30.0) -> bool:
        start = time.time()
        self.get_logger().info("等待传感器连接...")
        while time.time() - start < timeout:
            if self.is_connected():
                self.get_logger().info("✓ 传感器已连接")
                return True
            rclpy.spin_once(self, timeout_sec=0.1)
        self.get_logger().error("传感器连接超时")
        return False
    
    def init_zmq(self):
        if self._zmq_initialized:
            return
        
        zmq_cfg = self.config.zmq
        
        self.obs_socket = self.zmq_context.socket(zmq.PUSH)
        self.obs_socket.bind(f"tcp://*:{zmq_cfg.obs_port}")
        self.obs_socket.setsockopt(zmq.SNDHWM, 1)
        self.obs_socket.setsockopt(zmq.SNDTIMEO, 0)
        
        self.action_socket = self.zmq_context.socket(zmq.PULL)
        self.action_socket.bind(f"tcp://*:{zmq_cfg.action_port}")
        self.action_socket.setsockopt(zmq.RCVTIMEO, zmq_cfg.timeout_ms)

        self._action_poller = zmq.Poller()
        self._action_poller.register(self.action_socket, zmq.POLLIN)
        
        self._zmq_initialized = True
        self._zmq_init_ts = time.time()
        self.get_logger().info(f"ZeroMQ 已初始化 (obs:{zmq_cfg.obs_port}, action:{zmq_cfg.action_port})")
    
    def get_observation(self) -> ObservationMessage:
        """获取观测，使用 MultiTargetManager 管理目标"""
        obs_t0 = time.perf_counter() if self._profile_enabled else None
        _t_copy0 = time.perf_counter() if self._profile_enabled else None

        with self._data_lock:
            rgb = self._current_rgb if self._current_rgb is not None else np.zeros((480, 640, 3), dtype=np.uint8)
            depth = self._current_depth if self._current_depth is not None else np.zeros((480, 640), dtype=np.float32)
            robot_pos = self._robot_position.copy()
            robot_yaw = self._robot_yaw
            velocity = self._robot_velocity.copy()

        if self._profile_enabled:
            dt = (time.perf_counter() - _t_copy0) * 1000.0
            self._profile_obs_copy_total_ms += dt
            if dt > self._profile_obs_copy_max_ms:
                self._profile_obs_copy_max_ms = dt
        
        # 运行感知
        _t_perc0 = time.perf_counter() if self._profile_enabled else None
        result = self.perception.process(rgb, depth)
        if self._profile_enabled:
            dt = (time.perf_counter() - _t_perc0) * 1000.0
            self._profile_obs_perc_total_ms += dt
            if dt > self._profile_obs_perc_max_ms:
                self._profile_obs_perc_max_ms = dt
            try:
                d = float(result.timing.get('depth_ms', 0.0))
                self._profile_perc_depth_total_ms += d
                if d > self._profile_perc_depth_max_ms:
                    self._profile_perc_depth_max_ms = d
            except Exception:
                pass
            try:
                y = float(result.timing.get('yolo_ms', 0.0))
                self._profile_perc_yolo_total_ms += y
                if y > self._profile_perc_yolo_max_ms:
                    self._profile_perc_yolo_max_ms = y
            except Exception:
                pass
            try:
                a = float(result.timing.get('aruco_ms', 0.0))
                self._profile_perc_aruco_total_ms += a
                if a > self._profile_perc_aruco_max_ms:
                    self._profile_perc_aruco_max_ms = a
            except Exception:
                pass
        
        # 提取 ArUco 检测结果
        _t_mt0 = time.perf_counter() if self._profile_enabled else None
        detected_ids = []
        detected_distances = {}
        detected_headings = {}
        
        if result.all_aruco_detections:
            for det in result.all_aruco_detections:
                aruco_id = det.marker_id
                detected_ids.append(aruco_id)
                detected_distances[aruco_id] = det.distance
                
                # 计算 heading（从像素位置）
                img_center_x = self.config.perception.image_width // 2
                heading = (det.center[0] - img_center_x) / img_center_x
                detected_headings[aruco_id] = heading
                
                # 更新位置记忆
                self.multi_target_mgr.update_target_position(
                    aruco_id, robot_pos, robot_yaw,
                    det.distance, heading,
                    self.episode_step
                )
        
        # 衰减置信度
        self.multi_target_mgr.decay_position_confidence()
        
        # 获取当前目标信息
        goal_vec, goal_dist, is_estimate, confidence = self.multi_target_mgr.get_goal_info(
            robot_pos, robot_yaw, detected_distances, detected_headings
        )
        
        # 【v12】计算目标方向单位向量（用于里程计一致性检查）
        goal_direction = None
        if goal_vec is not None:
            goal_vec_norm = np.linalg.norm(goal_vec)
            if goal_vec_norm > 0.01:
                # 将目标向量从机器人坐标系转换到全局坐标系
                cos_yaw = np.cos(robot_yaw)
                sin_yaw = np.sin(robot_yaw)
                goal_global_x = cos_yaw * goal_vec[0] - sin_yaw * goal_vec[1]
                goal_global_y = sin_yaw * goal_vec[0] + cos_yaw * goal_vec[1]
                goal_direction = np.array([goal_global_x, goal_global_y], dtype=np.float32)
                goal_direction = goal_direction / np.linalg.norm(goal_direction)
        
        # 执行调度器步进（传递估计距离用于奖励计算，v12: 里程计一致性检查，v14: 相对位置记忆）
        step_result = self.multi_target_mgr.step(
            detected_ids, detected_distances, current_time=time.time(),
            estimated_distance=goal_dist if is_estimate else None,
            robot_position=robot_pos,
            goal_direction=goal_direction,
            robot_yaw=robot_yaw  # 【v14】传递机器人朝向用于相对位置计算
        )

        if self._profile_enabled:
            dt = (time.perf_counter() - _t_mt0) * 1000.0
            self._profile_obs_mt_total_ms += dt
            if dt > self._profile_obs_mt_max_ms:
                self._profile_obs_mt_max_ms = dt
        
        # 处理目标切换
        if step_result['target_reached']:
            prev_idx = self.multi_target_mgr.current_target_index - 1
            if prev_idx < 0:
                prev_idx = self.multi_target_mgr.num_targets - 1
            self.get_logger().info(f"✓ 到达目标 {prev_idx} (ArUco {step_result['target_id']})")
            
            if step_result['task_completed']:
                self.get_logger().info("🎉 所有目标完成！暂停推理...")
                self._paused = True
            else:
                new_id = self.multi_target_mgr.current_target_id
                self.get_logger().info(f"→ 切换到目标 {self.multi_target_mgr.current_target_index} (ArUco {new_id})")
        
        # 归一化：目标不可见（goal_dist <= 0）时使用最大距离，避免 JAX 误判为"到达"
        if goal_dist > 0:
            goal_dist_norm = min(goal_dist / 10.0, 1.0)
        else:
            goal_dist_norm = 1.0  # 未知距离 = 最大距离，防止误触发"到达目标"
        
        # 缓存
        self._last_goal_dist = goal_dist
        self._last_goal_vec = goal_vec
        self._last_is_estimate = is_estimate
        self._last_estimate_confidence = float(confidence)
        self._last_rgb = rgb
        self._last_perception_result = result
        
        # 构建观测（使用梯度检测+3D投影的障碍物距离）
        obstacle_dist = getattr(result.obstacle_info, 'gradient_obstacle_distance', 10.0)
        extra = {}
        try:
            left_d = float(getattr(result.obstacle_info, 'left_distance', obstacle_dist))
            center_d = float(getattr(result.obstacle_info, 'center_distance', obstacle_dist))
            right_d = float(getattr(result.obstacle_info, 'right_distance', obstacle_dist))
            extra['obstacle'] = [left_d, center_d, right_d]
        except Exception:
            pass
        
        # 计算并记录奖励（用于推理评估）
        _t_r0 = time.perf_counter() if self._profile_enabled else None
        self.record_reward(
            step_result=step_result,
            obstacle_distance=obstacle_dist,
            is_estimate=is_estimate,
            confidence=confidence
        )

        if self._profile_enabled:
            dt = (time.perf_counter() - _t_r0) * 1000.0
            self._profile_obs_reward_total_ms += dt
            if dt > self._profile_obs_reward_max_ms:
                self._profile_obs_reward_max_ms = dt

        try:
            extra['reward'] = float(self._last_reward)
        except Exception:
            pass
        try:
            extra['obstacle_distance'] = float(obstacle_dist)
        except Exception:
            pass
        try:
            extra['target_index'] = int(self.multi_target_mgr.current_target_index)
            extra['num_targets'] = int(self.multi_target_mgr.num_targets)
            extra['target_id'] = int(self.multi_target_mgr.current_target_id)
            extra['targets_reached'] = int(self.multi_target_mgr.targets_reached)
        except Exception:
            pass
        try:
            extra['target_reached'] = bool(step_result.get('target_reached', False))
            extra['task_completed'] = bool(step_result.get('task_completed', False))
            extra['target_detected'] = bool(step_result.get('target_detected', False))
        except Exception:
            pass
        try:
            extra['is_estimate'] = bool(is_estimate)
            extra['estimate_confidence'] = float(confidence)
        except Exception:
            pass
        try:
            extra['target_switched'] = bool(step_result.get('target_reached', False)) and (not step_result.get('task_completed', False))
        except Exception:
            pass
        
        _t_p0 = time.perf_counter() if self._profile_enabled else None
        obs = ObservationMessage(
            timestamp=time.time(),
            rgb_image=rgb,
            depth_image=depth,
            goal_distance=goal_dist_norm,
            goal_vector=goal_vec,
            heading_to_target=goal_vec[1],  # 侧向分量作为朝向
            target_detected=step_result['target_detected'],
            min_obstacle_distance=obstacle_dist,
            collision_risk=obstacle_dist < self.config.reward.collision_distance,
            position=np.array([robot_pos[0], robot_pos[1], robot_yaw], dtype=np.float32),
            velocity=velocity,
            is_first=self.is_first,
            episode_step=self.episode_step,
            extra=extra,
        )

        if self._profile_enabled:
            dt = (time.perf_counter() - _t_p0) * 1000.0
            self._profile_obs_pack_total_ms += dt
            if dt > self._profile_obs_pack_max_ms:
                self._profile_obs_pack_max_ms = dt
        
        self.is_first = False
        self.episode_step += 1

        if self._profile_enabled:
            dt = (time.perf_counter() - obs_t0) * 1000.0
            self._profile_obs_total_ms += dt
            if dt > self._profile_obs_max_ms:
                self._profile_obs_max_ms = dt
        
        return obs
    
    def send_observation(self, obs: ObservationMessage):
        data = pack_message(MSG_OBSERVATION, obs.to_bytes())
        try:
            self.obs_socket.send(data, flags=zmq.NOBLOCK)
        except zmq.Again:
            now = time.time()
            should_warn = self._got_first_action or (self._zmq_init_ts > 0 and (now - self._zmq_init_ts) > 10.0)
            if should_warn and (now - self._last_obs_drop_warn_ts >= self._obs_drop_warn_every_s):
                self._last_obs_drop_warn_ts = now
                self.get_logger().warn("观测发送被丢弃（JAX 未连接或发送队列满）")
        except Exception:
            pass
    
    def receive_action(self) -> ActionMessage:
        try:
            events = dict(self._action_poller.poll(self._action_poll_timeout_ms))
            if events.get(self.action_socket) == zmq.POLLIN:
                data = self.action_socket.recv(flags=zmq.NOBLOCK)
                action = unpack_message(data)
                self._got_first_action = True
                return action
            now = time.time()
            if now - self._last_action_timeout_warn_ts >= self._action_timeout_warn_every_s:
                self._last_action_timeout_warn_ts = now
                self.get_logger().warn("动作未就绪，本步发送 0 速度")
            return ActionMessage(timestamp=now, linear_vel=0.0, angular_vel=0.0)
        except zmq.Again:
            self.get_logger().warn("动作接收超时")
            now = time.time()
            return ActionMessage(timestamp=now, linear_vel=0.0, angular_vel=0.0)
        except Exception as e:
            self.get_logger().error(f"动作接收错误: {e}")
            now = time.time()
            return ActionMessage(timestamp=now, linear_vel=0.0, angular_vel=0.0)
    
    def send_command(self, linear: float, angular: float):
        twist = Twist()
        clipped_linear = float(np.clip(
            linear, -self.config.robot.max_linear_vel, self.config.robot.max_linear_vel))
        clipped_angular = float(np.clip(
            angular, -self.config.robot.max_angular_vel, self.config.robot.max_angular_vel))
        twist.linear.x = clipped_linear
        twist.angular.z = clipped_angular
        self.pub_cmd.publish(twist)

        return clipped_linear, clipped_angular
    
    def _draw_robot_path_overlay(self, vis_img: np.ndarray, obstacle_info, depth: np.ndarray = None) -> None:
        """
        在可视化图像上绘制 3D 投影距离标注（基于实际深度）
        
        显示内容：
        1. 动态边界线（车身宽度 ±0.30m 在图像上的投影）
        2. 水平距离标注线（0.5m, 1.0m, 1.5m, 2.0m, 2.5m, 3.0m）
        3. 障碍物距离信息
        
        【优化】：预计算行深度，避免重复遍历
        """
        h, w = vis_img.shape[:2]
        
        # 显示障碍物距离信息
        if obstacle_info is not None:
            gradient_dist = getattr(obstacle_info, 'gradient_obstacle_distance', None)
            if gradient_dist is not None and gradient_dist < 10.0:
                color = (0, 255, 0) if gradient_dist > 1.0 else (0, 255, 255) if gradient_dist > 0.5 else (0, 0, 255)
                status = "SAFE" if gradient_dist > 1.0 else "WARN" if gradient_dist > 0.5 else "DANGER"
                cv2.putText(vis_img, f"Obstacle: {gradient_dist:.2f}m [{status}]", (10, 25),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        # 如果没有深度图，只显示障碍物距离信息
        if depth is None:
            return
        
        # 深度转换为米
        if depth.dtype == np.uint16:
            depth_m = depth.astype(np.float32) / 1000.0
        else:
            depth_m = depth.astype(np.float32)
        
        # 3D 投影参数
        robot_half_width = 0.30
        fov_h_rad = np.radians(87.0)
        center_x = w // 2
        max_display_depth = 3.0
        min_range = 0.1
        max_range = 10.0
        
        # 【优化】一次性预计算所有行的中心深度（每3行采样）
        row_center_start = int(w * 0.4)
        row_center_end = int(w * 0.6)
        y_start = int(h * 0.3)
        y_end = int(h * 0.95)
        
        row_depths_cache = {}  # y -> median_depth
        for y in range(y_start, h, 3):  # 每3行采样
            row_depths = depth_m[y, row_center_start:row_center_end]
            valid_depths = row_depths[(row_depths > min_range) & (row_depths < max_range)]
            if len(valid_depths) > 5:
                row_depths_cache[y] = float(np.median(valid_depths))
        
        # === 动态边界线（3m 内） ===
        left_points = []
        right_points = []
        min_y_boundary = h
        
        for y, row_depth in sorted(row_depths_cache.items()):
            if row_depth <= max_display_depth:
                angle = np.arctan(robot_half_width / max(row_depth, 0.1))
                pixel_offset = int(angle / (fov_h_rad / 2) * (w / 2))
                
                x_left = max(center_x - pixel_offset, 0)
                x_right = min(center_x + pixel_offset, w - 1)
                
                left_points.append((x_left, y))
                right_points.append((x_right, y))
                min_y_boundary = min(min_y_boundary, y)
        
        # 绘制边界曲线（白色）
        if len(left_points) > 1:
            for i in range(len(left_points) - 1):
                cv2.line(vis_img, left_points[i], left_points[i+1], (255, 255, 255), 1)
                cv2.line(vis_img, right_points[i], right_points[i+1], (255, 255, 255), 1)
        
        # === 水平距离标注线（使用预计算的缓存）===
        target_distances = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
        
        for target_d in target_distances:
            best_y = None
            best_diff = float('inf')
            
            # 从缓存中查找最接近目标深度的行
            for y, row_depth in row_depths_cache.items():
                if y < y_end:
                    diff = abs(row_depth - target_d)
                    if diff < best_diff and diff < 0.2:
                        best_diff = diff
                        best_y = y
            
            if best_y is not None:
                angle = np.arctan(robot_half_width / target_d)
                pixel_offset = int(angle / (fov_h_rad / 2) * (w / 2))
                
                x_left = max(center_x - pixel_offset, 0)
                x_right = min(center_x + pixel_offset, w - 1)
                
                if target_d <= 0.5:
                    line_color = (0, 0, 255)
                elif target_d <= 1.0:
                    line_color = (0, 165, 255)
                else:
                    line_color = (0, 255, 0)
                
                cv2.line(vis_img, (x_left, best_y), (x_right, best_y), line_color, 2)
                cv2.putText(vis_img, f"{target_d}m", (x_right + 5, best_y + 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, line_color, 1)
        
        # 绘制中心线
        center_line_top = max(min_y_boundary, h // 2)
        cv2.line(vis_img, (center_x, center_line_top), (center_x, h - 5), (150, 150, 150), 1)
    
    # ============================================================
    # 视频录制方法
    # ============================================================
    
    def start_recording(self):
        """传感器连接成功后调用，启动录制"""
        if not self._video_initialized:
            self._start_video_recording(self._current_episode)
            self._video_initialized = True
    
    def _start_video_recording(self, episode_idx: int):
        """开始视频录制（优化：深度梯度视频回合结束后离线生成）"""
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        prefix = f"ep{episode_idx:04d}_"

        # 深度梯度渲染较慢，运行时只缓存 depth，回合结束后离线生成
        self._depth_buffer = []
        
        names = ['rgb']
        if self._save_detection_video:
            names.append('detection')
        for name in names:
            filepath = self._videos_dir / f"{prefix}{name}.mp4"
            writer = cv2.VideoWriter(str(filepath), fourcc, self._video_fps, self._video_size)
            if writer.isOpened():
                self._video_writers[name] = writer
    
    def _stop_video_recording(self):
        """停止视频录制"""
        for writer in self._video_writers.values():
            if writer is not None:
                writer.release()
        self._video_writers.clear()
    
    def _write_video_frame(self, rgb, detection):
        """写入视频帧（rgb + detection，深度梯度视频回合结束后离线生成）"""
        if not self._video_writers:
            return
        try:
            if 'rgb' in self._video_writers and rgb is not None:
                t0 = time.perf_counter()
                if rgb.shape[0] == self._video_size[1] and rgb.shape[1] == self._video_size[0]:
                    frame = rgb
                else:
                    frame = cv2.resize(rgb, self._video_size)
                self._video_writers['rgb'].write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                if self._profile_enabled:
                    dt = (time.perf_counter() - t0) * 1000.0
                    self._profile_write_rgb_total_ms += dt
                    if dt > self._profile_write_rgb_max_ms:
                        self._profile_write_rgb_max_ms = dt
            if 'detection' in self._video_writers and detection is not None:
                t0 = time.perf_counter()
                if detection.shape[0] == self._video_size[1] and detection.shape[1] == self._video_size[0]:
                    frame = detection
                else:
                    frame = cv2.resize(detection, self._video_size)
                self._video_writers['detection'].write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                if self._profile_enabled:
                    dt = (time.perf_counter() - t0) * 1000.0
                    self._profile_write_det_total_ms += dt
                    if dt > self._profile_write_det_max_ms:
                        self._profile_write_det_max_ms = dt
        except Exception:
            pass
    
    def _generate_depth_gradient_video(self, episode_idx: int):
        """【离线生成】从保存的数据文件生成深度梯度可视化视频"""
        import pickle
        
        data_file = self._data_dir / f"nav_episode_{episode_idx:04d}.pkl"
        depth_data = None
        if data_file.exists():
            try:
                with open(data_file, 'rb') as f:
                    data = pickle.load(f)
                depth_data = data.get('depth', None)
            except Exception:
                depth_data = None
        else:
            # save_data=false 时没有 pkl，使用运行时缓存的深度帧
            if self._depth_buffer:
                depth_data = self._depth_buffer
        
        video_path = self._videos_dir / f"ep{episode_idx:04d}_depth.mp4"
        
        try:
            if depth_data is None:
                return
            
            num_frames = len(depth_data)
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(str(video_path), fourcc, self._video_fps, self._video_size)
            
            if not writer.isOpened():
                return
            
            for i in range(num_frames):
                depth_frame = depth_data[i]
                if hasattr(depth_frame, 'ndim') and depth_frame.ndim == 3:
                    depth_frame = depth_frame[:, :, 0]

                # 两种来源：
                # 1) pkl: depth 是归一化 [0,1] 的 64x64（或类似），需要 *10 还原为米
                # 2) buffer: depth 已经是米单位（来自 _cb_depth），只需 resize
                if hasattr(depth_frame, 'dtype') and depth_frame.dtype.kind in ('f', 'i', 'u'):
                    depth_meters = depth_frame
                    if float(np.nanmax(depth_meters)) <= 1.5:
                        depth_meters = depth_meters * 10.0
                else:
                    depth_meters = depth_frame

                depth_resized = cv2.resize(depth_meters, (640, 480), interpolation=cv2.INTER_LINEAR)
                
                depth_vis = self.perception.depth_processor.visualize_gradient_detection(
                    depth_resized, None
                )
                
                depth_vis_resized = cv2.resize(depth_vis, self._video_size)
                writer.write(depth_vis_resized)
            
            writer.release()
        except Exception:
            pass
        finally:
            # 释放缓存，避免占用内存
            self._depth_buffer = []
    
    def _generate_gif_previews(self, episode_idx: int):
        """生成 GIF 预览"""
        import subprocess
        prefix = f"ep{episode_idx:04d}_"
        for name in ['rgb', 'depth', 'detection']:
            mp4_path = self._videos_dir / f"{prefix}{name}.mp4"
            gif_path = self._gif_dir / f"{prefix}{name}.gif"
            if mp4_path.exists():
                try:
                    subprocess.run([
                        'ffmpeg', '-y', '-i', str(mp4_path),
                        '-vf', 'fps=5,scale=480:-1:flags=lanczos',
                        str(gif_path)
                    ], capture_output=True, timeout=300)
                except Exception:
                    pass
    
    def _generate_plots(self, episode_idx: int):
        """生成曲线图"""
        if not HAS_MATPLOTLIB or not self._reward_history:
            return
        ep_dir = self._plots_dir / f"ep{episode_idx:04d}"
        ep_dir.mkdir(parents=True, exist_ok=True)
        try:
            steps = np.arange(len(self._reward_history))
            fig, axes = plt.subplots(2, 2, figsize=(12, 8))
            
            axes[0, 0].plot(steps, self._reward_history)
            axes[0, 0].set_title('Step Reward')
            axes[0, 0].grid(True, alpha=0.3)
            
            axes[0, 1].plot(steps, self._reward_cumsum, color='green')
            axes[0, 1].set_title('Cumulative Reward')
            axes[0, 1].grid(True, alpha=0.3)
            
            if self._goal_distance_history:
                axes[1, 0].plot(steps[:len(self._goal_distance_history)], 
                               self._goal_distance_history, color='orange')
                axes[1, 0].set_title('Goal Distance')
                axes[1, 0].grid(True, alpha=0.3)
            
            if self._targets_reached_history:
                axes[1, 1].plot(steps[:len(self._targets_reached_history)], 
                               self._targets_reached_history, color='purple')
                axes[1, 1].set_title('Targets Reached')
                axes[1, 1].grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(ep_dir / 'curves.png', dpi=150)
            plt.close()
            
            # 保存摘要
            import json
            summary = {
                'episode': episode_idx,
                'total_steps': len(self._reward_history),
                'total_reward': float(self._reward_cumsum[-1]) if self._reward_cumsum else 0,
                'targets_reached': self.multi_target_mgr.completed_targets,
            }
            with open(ep_dir / 'summary.json', 'w') as f:
                json.dump(summary, f, indent=2)
        except Exception:
            pass
    
    def publish_visualization(self, action_linear: float, action_angular: float):
        """发布可视化图像"""
        if self._last_rgb is None:
            return

        self._vis_counter += 1
        publish_rviz_this_step = (self._vis_every <= 1) or (self._vis_counter % self._vis_every == 0)
        self._rgb_video_counter += 1
        self._det_video_counter += 1
        write_rgb_this_step = (self._rgb_video_every <= 1) or (self._rgb_video_counter % self._rgb_video_every == 0)
        write_det_this_step = (self._det_video_every <= 1) or (self._det_video_counter % self._det_video_every == 0)
        cache_depth_this_step = write_rgb_this_step or write_det_this_step

        if (not publish_rviz_this_step) and (not write_rgb_this_step) and (not write_det_this_step) and (not cache_depth_this_step):
            return
        
        vis_img = None
        should_draw_overlay = self._draw_overlay and (self._draw_overlay_every <= 1 or (self._vis_counter % self._draw_overlay_every == 0))
        if should_draw_overlay and (publish_rviz_this_step or (write_det_this_step and ('detection' in self._video_writers))):
            vis_img = self._last_rgb.copy()
            h, w = vis_img.shape[:2]
        
            # 绘制 3D 投影距离标注
            if self._last_perception_result:
                self._draw_robot_path_overlay(vis_img, self._last_perception_result.obstacle_info, self._current_depth)
        
            # 绘制 ArUco 检测
            if self._last_perception_result and self._last_perception_result.all_aruco_detections:
                for det in self._last_perception_result.all_aruco_detections:
                    corners = det.corners
                    if corners is not None:
                        pts = corners.reshape(-1, 2).astype(int)
                        
                        # 当前目标用绿色，其他用黄色
                        color = (0, 255, 0) if det.marker_id == self.multi_target_mgr.current_target_id else (0, 255, 255)
                        cv2.polylines(vis_img, [pts], True, color, 2)
                        
                        cx, cy = pts.mean(axis=0).astype(int)
                        label = f"ID:{det.marker_id} {det.distance:.1f}m"
                        cv2.putText(vis_img, label, (cx-30, cy-10),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
            # 目标方向指示器
            center_x, center_y = w // 2, h - 50
            arrow_len = 40
            end_x = int(center_x + self._last_goal_vec[1] * arrow_len)
            end_y = int(center_y - self._last_goal_vec[0] * arrow_len)
            
            color = (255, 255, 0) if self._last_is_estimate else (0, 255, 255)
            cv2.arrowedLine(vis_img, (center_x, center_y), (end_x, end_y), color, 3)
            
            # 状态文本
            status = self.multi_target_mgr.get_status_string()
            cv2.putText(vis_img, status, (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            est_str = "(估计)" if self._last_is_estimate else ""
            dist_str = f"距离: {self._last_goal_dist:.2f}m {est_str}"
            cv2.putText(vis_img, dist_str, (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            action_str = f"动作: [{action_linear:+.3f}, {action_angular:+.3f}]"
            cv2.putText(vis_img, action_str, (10, 90),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            state_str = "暂停" if self._paused else "运行"
            cv2.putText(vis_img, f"状态: {state_str}", (10, 120),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # 显示奖励信息
            if self._reward_history:
                last_reward = self._reward_history[-1]
                cumsum = self._reward_cumsum[-1] if self._reward_cumsum else 0.0
                reward_str = f"奖励: {last_reward:+.3f} | 累计: {cumsum:.1f}"
                cv2.putText(vis_img, reward_str, (10, 150),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            
            if publish_rviz_this_step:
                try:
                    msg = self.cv_bridge.cv2_to_imgmsg(vis_img, "rgb8")
                    msg.header.stamp = self.get_clock().now().to_msg()
                    msg.header.frame_id = "camera_0_link"
                    self.pub_detection_image.publish(msg)
                except Exception:
                    pass
        elif publish_rviz_this_step:
            try:
                msg = self.cv_bridge.cv2_to_imgmsg(self._last_rgb, "rgb8")
                msg.header.stamp = self.get_clock().now().to_msg()
                msg.header.frame_id = "camera_0_link"
                self.pub_detection_image.publish(msg)
            except Exception:
                pass
        
        # 【优化】深度梯度可视化改为回合结束后离线生成，运行时不再实时生成
        # 这样可以节省约 60ms/帧，显著提高推理频率
        
        # 写入视频帧（rgb + detection，深度梯度视频回合结束后离线生成）
        if write_rgb_this_step or write_det_this_step:
            rgb_frame = self._last_rgb if write_rgb_this_step else None
            det_frame = None
            if write_det_this_step:
                det_frame = vis_img if vis_img is not None else self._last_rgb
            self._write_video_frame(rgb_frame, det_frame)

        # 缓存 depth 帧用于离线生成梯度检测视频（save_data=false 时也能生成）
        try:
            if cache_depth_this_step and self._video_writers and hasattr(self, '_current_depth') and self._current_depth is not None:
                t0 = time.perf_counter()
                # 降采样缓存，降低内存占用
                depth_small = cv2.resize(self._current_depth, (320, 240), interpolation=cv2.INTER_LINEAR)
                self._depth_buffer.append(depth_small.astype(np.float32, copy=False))
                if self._profile_enabled:
                    dt = (time.perf_counter() - t0) * 1000.0
                    self._profile_depth_cache_total_ms += dt
                    if dt > self._profile_depth_cache_max_ms:
                        self._profile_depth_cache_max_ms = dt
        except Exception:
            pass

    def _profile_tick(self, loop_dt_ms: float):
        if not self._profile_enabled:
            return
        self._profile_loop_count += 1
        self._profile_loop_total_ms += loop_dt_ms
        if loop_dt_ms > self._profile_loop_max_ms:
            self._profile_loop_max_ms = loop_dt_ms

        now = time.time()
        if now - self._profile_last_report_ts < self._profile_report_interval_s:
            return

        n = max(1, self._profile_loop_count)
        avg_loop = self._profile_loop_total_ms / n
        avg_rgb = self._profile_write_rgb_total_ms / n
        avg_det = self._profile_write_det_total_ms / n
        avg_depth = self._profile_depth_cache_total_ms / n
        avg_obs = self._profile_obs_total_ms / n
        avg_obs_copy = self._profile_obs_copy_total_ms / n
        avg_obs_perc = self._profile_obs_perc_total_ms / n
        avg_obs_mt = self._profile_obs_mt_total_ms / n
        avg_obs_reward = self._profile_obs_reward_total_ms / n
        avg_obs_pack = self._profile_obs_pack_total_ms / n
        avg_perc_depth = self._profile_perc_depth_total_ms / n
        avg_perc_yolo = self._profile_perc_yolo_total_ms / n
        avg_perc_aruco = self._profile_perc_aruco_total_ms / n

        print(
            f"[Profile] loop avg={avg_loop:.1f}ms max={self._profile_loop_max_ms:.1f}ms | "
            f"obs avg={avg_obs:.1f}ms max={self._profile_obs_max_ms:.1f}ms | "
            f"obs_breakdown avg(copy={avg_obs_copy:.1f} perc={avg_obs_perc:.1f} mt={avg_obs_mt:.1f} reward={avg_obs_reward:.1f} pack={avg_obs_pack:.1f})ms | "
            f"perc avg(depth={avg_perc_depth:.1f} yolo={avg_perc_yolo:.1f} aruco={avg_perc_aruco:.1f})ms | "
            f"rgb_write avg={avg_rgb:.2f}ms max={self._profile_write_rgb_max_ms:.2f}ms | "
            f"det_write avg={avg_det:.2f}ms max={self._profile_write_det_max_ms:.2f}ms | "
            f"depth_cache avg={avg_depth:.2f}ms max={self._profile_depth_cache_max_ms:.2f}ms | "
            f"n={n}",
            flush=True,
        )

        self._profile_last_report_ts = now
        self._profile_loop_count = 0
        self._profile_loop_total_ms = 0.0
        self._profile_loop_max_ms = 0.0
        self._profile_write_rgb_total_ms = 0.0
        self._profile_write_rgb_max_ms = 0.0
        self._profile_write_det_total_ms = 0.0
        self._profile_write_det_max_ms = 0.0
        self._profile_depth_cache_total_ms = 0.0
        self._profile_depth_cache_max_ms = 0.0
        self._profile_obs_total_ms = 0.0
        self._profile_obs_max_ms = 0.0
        self._profile_obs_copy_total_ms = 0.0
        self._profile_obs_copy_max_ms = 0.0
        self._profile_obs_perc_total_ms = 0.0
        self._profile_obs_perc_max_ms = 0.0
        self._profile_obs_mt_total_ms = 0.0
        self._profile_obs_mt_max_ms = 0.0
        self._profile_obs_reward_total_ms = 0.0
        self._profile_obs_reward_max_ms = 0.0
        self._profile_obs_pack_total_ms = 0.0
        self._profile_obs_pack_max_ms = 0.0
        self._profile_perc_depth_total_ms = 0.0
        self._profile_perc_depth_max_ms = 0.0
        self._profile_perc_yolo_total_ms = 0.0
        self._profile_perc_yolo_max_ms = 0.0
        self._profile_perc_aruco_total_ms = 0.0
        self._profile_perc_aruco_max_ms = 0.0
    
    def stop(self):
        try:
            self.pub_cmd.publish(Twist())
        except Exception:
            pass
    
    def reset_episode(self):
        # 停止当前回合的视频录制
        self._stop_video_recording()
        
        # 生成深度梯度视频、GIF 和曲线图（后台）
        import threading
        ep_idx = self._current_episode
        def _async_gen():
            # 1. 先离线生成深度梯度视频
            self._generate_depth_gradient_video(ep_idx)
            # 2. 然后生成 GIF 预览
            self._generate_gif_previews(ep_idx)
            # 3. 最后生成曲线图
            self._generate_plots(ep_idx)
        threading.Thread(target=_async_gen, daemon=True).start()
        
        # 保存当前回合的数据
        if self._save_data and self._data_collector is not None:
            task_completed = self.multi_target_mgr.is_completed
            self._data_collector.end_episode(reached_goal=task_completed)
            self._data_collector.start_episode()
        
        # 重置奖励记录
        self._reward_history = []
        self._reward_cumsum = []
        self._goal_distance_history = []
        self._targets_reached_history = []
        self._episode_start_time = time.time()
        
        self.episode_step = 0
        self.is_first = True
        self.multi_target_mgr.reset(time.time())
        
        # 开始新回合的视频录制
        self._current_episode += 1
        self._start_video_recording(self._current_episode)
        
        self.get_logger().info("回合已重置")
    
    def record_reward(self, step_result: dict, obstacle_distance: float, is_estimate: bool, confidence: float):
        """计算并记录奖励"""
        # 计算奖励
        reward, breakdown = self.multi_target_mgr.compute_reward(
            step_result=step_result,
            obstacle_distance=obstacle_distance,
            reward_config=self.config.reward,
            is_using_estimate=is_estimate,
            estimate_confidence=confidence,
        )
        
        # 记录评估指标
        self._reward_history.append(reward)
        cumsum = self._reward_history[-1] if len(self._reward_cumsum) == 0 else self._reward_cumsum[-1] + reward
        self._reward_cumsum.append(cumsum)
        self._goal_distance_history.append(step_result.get('target_distance', 0.0))
        self._targets_reached_history.append(self.multi_target_mgr.targets_reached)
        
        # 缓存用于完整数据记录
        self._last_reward = reward
        self._last_reward_breakdown = breakdown
        self._last_obstacle_dist = obstacle_distance
        self._last_step_result = step_result
        
        return reward, breakdown
    
    def record_full_step(self, action: ActionMessage, sent_action: np.ndarray = None):
        """记录完整的一步数据（用于后续训练）"""
        if not self._save_data or self._data_collector is None:
            return
        
        # 获取缓存的数据
        rgb = self._last_rgb
        depth = self._current_depth if hasattr(self, '_current_depth') else None
        
        if rgb is None:
            return
        
        # 缩放图像到 64x64
        rgb_small = cv2.resize(rgb, (64, 64))
        depth_small = None
        if depth is not None:
            depth_small = cv2.resize(depth, (64, 64))
            # 归一化深度到 [0, 1]
            depth_small = np.clip(depth_small / 10.0, 0, 1)
            depth_small = depth_small[:, :, np.newaxis].astype(np.float32)
        
        # 解析动作消息（兼容旧接口：action 可能是 ndarray）
        if isinstance(action, ActionMessage):
            cmd_raw = np.array([action.linear_vel, action.angular_vel], dtype=np.float32)
            action_model_raw = action.raw_action
            action_pre_smooth = action.pre_smooth_action
            action_acc_limited = action.acc_limited_action
            action_smoothed = action.smoothed_action
            inference_time_ms = float(getattr(action, 'inference_time_ms', 0.0))
            smoothing_dt = float(getattr(action, 'smooth_dt', 0.0))
            smoothing_alpha = float(getattr(action, 'smooth_alpha', 0.0))
            max_linear_acc = float(getattr(action, 'max_linear_acc', 0.0))
            max_angular_acc = float(getattr(action, 'max_angular_acc', 0.0))
        else:
            cmd_raw = np.asarray(action, dtype=np.float32).reshape(2,)
            action_model_raw = None
            action_pre_smooth = None
            action_acc_limited = None
            action_smoothed = None
            inference_time_ms = 0.0
            smoothing_dt = 0.0
            smoothing_alpha = 0.0
            max_linear_acc = 0.0
            max_angular_acc = 0.0

        # 最终发送动作（clip 后）
        if sent_action is None:
            action_sent = np.array([
                float(np.clip(cmd_raw[0], -self.config.robot.max_linear_vel, self.config.robot.max_linear_vel)),
                float(np.clip(cmd_raw[1], -self.config.robot.max_angular_vel, self.config.robot.max_angular_vel)),
            ], dtype=np.float32)
        else:
            action_sent = np.asarray(sent_action, dtype=np.float32).reshape(2,)

        # 归一化动作到 [-1, 1]
        action_norm = np.array([
            cmd_raw[0] / self.config.robot.max_linear_vel,
            cmd_raw[1] / self.config.robot.max_angular_vel
        ], dtype=np.float32)
        action_norm = np.clip(action_norm, -1.0, 1.0)
        
        # 获取位置信息
        with self._data_lock:
            position = np.array([
                self._robot_position[0],
                self._robot_position[1],
                self._robot_yaw
            ], dtype=np.float32)
            velocity = self._robot_velocity.copy()

        # 加速度（命令/里程计）
        cmd_acc = np.zeros(2, dtype=np.float32)
        odom_acc = np.zeros(2, dtype=np.float32)
        try:
            now = time.time()
            if self._prev_acc_time is not None:
                dt_acc = max(0.01, now - self._prev_acc_time)
                if self._prev_cmd_sent is not None:
                    cmd_acc = (action_sent - self._prev_cmd_sent) / dt_acc
                if self._prev_odom_vel is not None:
                    odom_acc = (velocity - self._prev_odom_vel) / dt_acc
            self._prev_acc_time = now
            self._prev_cmd_sent = action_sent.copy()
            self._prev_odom_vel = velocity.copy()
        except Exception:
            pass
        
        # 归一化速度
        velocity_norm = np.array([
            velocity[0] / self.config.robot.max_linear_vel,
            velocity[1] / self.config.robot.max_angular_vel
        ], dtype=np.float32)
        velocity_norm = np.clip(velocity_norm, -1.0, 1.0)
        
        # 目标信息
        goal_vec = self._last_goal_vec
        goal_dist = self._last_goal_dist
        goal_dist_norm = min(goal_dist / 10.0, 1.0) if goal_dist > 0 else 1.0

        relative_angle = 0.0
        target_rel_robot = None
        try:
            relative_angle = float(np.arctan2(goal_vec[1], goal_vec[0]))
            target_rel_robot = np.asarray(goal_vec, dtype=np.float32) * float(goal_dist)
        except Exception:
            relative_angle = 0.0
            target_rel_robot = np.zeros(2, dtype=np.float32)

        target_global = None
        try:
            if self.multi_target_mgr._state is not None:
                idx = int(self.multi_target_mgr.current_target_index)
                if 0 <= idx < len(self.multi_target_mgr._state.targets):
                    pos = self.multi_target_mgr._state.targets[idx].global_position
                    if pos is not None:
                        target_global = np.asarray(pos, dtype=np.float32).reshape(2,)
        except Exception:
            target_global = None

        goal_vector_global = None
        try:
            if target_rel_robot is not None:
                cos_yaw = np.cos(self._robot_yaw)
                sin_yaw = np.sin(self._robot_yaw)
                gvx = cos_yaw * target_rel_robot[0] - sin_yaw * target_rel_robot[1]
                gvy = sin_yaw * target_rel_robot[0] + cos_yaw * target_rel_robot[1]
                goal_vector_global = np.array([gvx, gvy], dtype=np.float32)
        except Exception:
            goal_vector_global = None

        # ArUco 检测原始信息（优先当前目标，其次面积最大）
        aruco_id = -1
        aruco_corners = None
        aruco_center_pixel = None
        aruco_distance_raw = -1.0
        heading_to_target = 0.0

        try:
            dets = []
            if self._last_perception_result is not None:
                dets = list(getattr(self._last_perception_result, 'all_aruco_detections', []) or [])
            cur_id = int(self.multi_target_mgr.current_target_id)
            chosen = None
            for det in dets:
                if int(getattr(det, 'marker_id', -999)) == cur_id:
                    chosen = det
                    break
            if chosen is None and dets:
                chosen = dets[0]
            if chosen is not None:
                aruco_id = int(chosen.marker_id)
                aruco_corners = np.asarray(chosen.corners, dtype=np.float32)
                aruco_center_pixel = np.array([float(chosen.center[0]), float(chosen.center[1])], dtype=np.float32)
                aruco_distance_raw = float(getattr(chosen, 'distance', -1.0))
                img_center_x = float(self.config.perception.image_width // 2)
                heading_to_target = float((chosen.center[0] - img_center_x) / img_center_x)
                heading_to_target = float(np.clip(heading_to_target, -1.0, 1.0))
        except Exception:
            pass

        # 障碍物细分
        obstacle_path_dist = -1.0
        obstacle_raw_min = -1.0
        obstacle_rect_warning = -1.0
        obstacle_rect_danger = -1.0
        obstacle_center = -1.0
        obstacle_left = -1.0
        obstacle_right = -1.0
        try:
            oi = getattr(self._last_perception_result, 'obstacle_info', None) if self._last_perception_result is not None else None
            if oi is not None:
                obstacle_raw_min = float(getattr(oi, 'min_distance', -1.0))
                obstacle_center = float(getattr(oi, 'center_distance', -1.0))
                obstacle_left = float(getattr(oi, 'left_distance', -1.0))
                obstacle_right = float(getattr(oi, 'right_distance', -1.0))
                obstacle_path_dist = float(getattr(oi, 'path_min_distance', -1.0))
                obstacle_rect_warning = float(getattr(oi, 'rect_warning_min', -1.0))
                obstacle_rect_danger = float(getattr(oi, 'rect_danger_min', -1.0))
        except Exception:
            pass

        # 多目标状态
        target_index = int(self.multi_target_mgr.current_target_index)
        target_id = int(self.multi_target_mgr.current_target_id)
        num_targets = int(self.multi_target_mgr.num_targets)
        targets_reached = int(self.multi_target_mgr.targets_reached)
        target_reached = bool(self._last_step_result.get('target_reached', False))
        task_completed = bool(self._last_step_result.get('task_completed', False))
        target_switched = bool(target_reached and (not task_completed))
        is_estimate = bool(self._last_is_estimate)
        estimate_confidence = float(self._last_estimate_confidence)
        
        # 记录数据
        self._data_collector.record_step(
            image=rgb_small,
            action=action_norm,
            reward=self._last_reward,
            goal_vector=goal_vec,
            goal_distance=goal_dist_norm,
            position=position,
            depth=depth_small,
            velocity=velocity_norm,
            target_detected=self._last_step_result.get('target_detected', False),
            min_obstacle_dist=self._last_obstacle_dist,
            is_first=(self.episode_step == 1),
            is_last=False,
            is_terminal=False,
            cmd_raw=cmd_raw,
            velocity_raw=velocity,
            goal_distance_raw=goal_dist,
            reward_breakdown=self._last_reward_breakdown,

            action_model_raw=action_model_raw,
            action_pre_smooth=action_pre_smooth,
            action_acc_limited=action_acc_limited,
            action_smoothed=action_smoothed,
            action_sent=action_sent,
            inference_time_ms=inference_time_ms,
            smoothing_dt=smoothing_dt,
            smoothing_alpha=smoothing_alpha,
            max_linear_acc=max_linear_acc,
            max_angular_acc=max_angular_acc,

            cmd_acc=cmd_acc,
            odom_acc=odom_acc,

            aruco_id=aruco_id,
            aruco_corners=aruco_corners,
            aruco_center_pixel=aruco_center_pixel,
            aruco_distance_raw=aruco_distance_raw,
            heading_to_target=heading_to_target,
            relative_angle=relative_angle,
            target_rel_robot=target_rel_robot,
            target_global=target_global,
            goal_vector_global=goal_vector_global,

            obstacle_path_dist=obstacle_path_dist,
            obstacle_raw_min=obstacle_raw_min,
            obstacle_rect_warning=obstacle_rect_warning,
            obstacle_rect_danger=obstacle_rect_danger,
            obstacle_center=obstacle_center,
            obstacle_left=obstacle_left,
            obstacle_right=obstacle_right,

            target_index=target_index,
            target_id=target_id,
            num_targets=num_targets,
            targets_reached=targets_reached,
            target_reached=target_reached,
            target_switched=target_switched,
            task_completed=task_completed,
            is_estimate=is_estimate,
            estimate_confidence=estimate_confidence,
        )

        if self._data_flush_every > 0:
            try:
                if int(self.episode_step) % int(self._data_flush_every) == 0:
                    self._data_collector.flush_episode(partial=True)
            except Exception:
                pass
    
    def save_eval_data(self, is_final: bool = False):
        """保存评估数据（统一保存到 output_dir）"""
        with self._cleanup_lock:
            if is_final:
                if self._is_cleaning_up:
                    return
                self._is_cleaning_up = True
            
            if len(self._reward_history) == 0:
                return
        
        # 保存到 plots 目录下
        ep_dir = self._plots_dir / f"ep{self._current_episode:04d}"
        ep_dir.mkdir(parents=True, exist_ok=True)
        
        data = {
            'reward': np.array(self._reward_history),
            'reward_cumsum': np.array(self._reward_cumsum),
            'goal_distance': np.array(self._goal_distance_history),
            'targets_reached': np.array(self._targets_reached_history),
            'total_steps': len(self._reward_history),
            'final_score': self._reward_cumsum[-1] if self._reward_cumsum else 0.0,
            'targets_completed': self.multi_target_mgr.targets_reached,
            'total_targets': self.multi_target_mgr.num_targets,
            'duration': time.time() - self._episode_start_time,
        }
        
        # 保存 pkl
        with open(ep_dir / "eval_data.pkl", 'wb') as f:
            pickle.dump(data, f)
        
        # 绘制曲线
        self._plot_eval_curves(data, ep_dir)
    
    def _plot_eval_curves(self, data: dict, save_dir: Path):
        """绘制评估曲线"""
        if not HAS_MATPLOTLIB:
            self.get_logger().warn("matplotlib 未安装，跳过绘图")
            return
            
        try:
            steps = np.arange(len(data['reward']))
            
            # 创建 2x2 子图
            fig, axes = plt.subplots(2, 2, figsize=(14, 10))
            
            # 1. 单步奖励
            ax = axes[0, 0]
            ax.plot(steps, data['reward'], 'b-', linewidth=0.5, alpha=0.7)
            ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
            ax.set_xlabel('Step')
            ax.set_ylabel('Reward')
            ax.set_title(f'Step Reward (mean={np.mean(data["reward"]):.4f})')
            ax.grid(True, alpha=0.3)
            
            # 2. 累计奖励
            ax = axes[0, 1]
            ax.plot(steps, data['reward_cumsum'], 'g-', linewidth=1.5)
            ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
            ax.set_xlabel('Step')
            ax.set_ylabel('Cumulative Reward')
            ax.set_title(f'Cumulative Reward (final={data["final_score"]:.2f})')
            ax.grid(True, alpha=0.3)
            
            # 3. 目标距离
            ax = axes[1, 0]
            ax.plot(steps, data['goal_distance'], 'r-', linewidth=0.5, alpha=0.7)
            ax.set_xlabel('Step')
            ax.set_ylabel('Goal Distance (m)')
            ax.set_title('Goal Distance')
            ax.grid(True, alpha=0.3)
            
            # 4. 到达目标数
            ax = axes[1, 1]
            ax.plot(steps, data['targets_reached'], 'm-', linewidth=1.5)
            ax.set_xlabel('Step')
            ax.set_ylabel('Targets Reached')
            ax.set_title(f'Targets Reached ({data["targets_completed"]}/{data["total_targets"]})')
            ax.set_ylim(-0.5, data['total_targets'] + 0.5)
            ax.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(save_dir / 'eval_curves.png', dpi=150)
            plt.close()
            
            self.get_logger().info(f"  曲线已保存: {save_dir / 'eval_curves.png'}")
            
        except ImportError:
            self.get_logger().warn("matplotlib 未安装，跳过绘图")
        except Exception as e:
            self.get_logger().error(f"绘图失败: {e}")
    
    def cleanup(self):
        self.stop()

        self.save_eval_data(is_final=True)

        if self._save_data and self._data_collector is not None:
            task_completed = self.multi_target_mgr.is_completed
            self._data_collector.end_episode(reached_goal=task_completed)
            stats = self._data_collector.get_stats()
            print(f"  数据: {stats['episode_count']} 个回合, {stats['total_steps']} 步")

        if self._video_initialized:
            print(f"\n保存数据到: {self._output_dir}")
            self._stop_video_recording()
            self._generate_depth_gradient_video(self._current_episode)
            self._generate_gif_previews(self._current_episode)
            self._generate_plots(self._current_episode)
        
        if self._zmq_initialized:
            self.obs_socket.close()
            self.action_socket.close()
            self.zmq_context.term()


def main(args=None):
    """主函数"""

    import argparse

    parser = argparse.ArgumentParser(description='多目标导航部署桥接节点')
    parser.add_argument('--config', type=str, default=None, help='配置文件路径')
    parser.add_argument('--no-save-data', action='store_true',
                        help='禁用数据保存（默认保存）')
    parser.add_argument('--latency-only', action='store_true',
                        help='仅测试耗时/延迟（不连接推理服务，不发送控制）')
    parser.add_argument('--latency-seconds', type=float, default=15.0,
                        help='latency-only 模式运行时长（秒）')
    parser.add_argument('--output-dir', type=str, default=None,
                        help='输出目录（由启动脚本传入）')

    parsed_args, remaining = parser.parse_known_args()

    rclpy.init(args=remaining)

    config_path = parsed_args.config
    if config_path is None:
        config_path = str(PROJECT_ROOT / "configs" / "multi_target_navigation.yaml")
    
    config = load_shared_config(config_path)
    
    # 确保多目标模式
    if not config.task.multi_target:
        print("警告: 配置未启用多目标模式，将强制启用")
        config.task.multi_target = True
    
    # 默认保存数据
    save_data = not parsed_args.no_save_data
    node = MultiTargetBridgeNode(config, save_data=save_data, output_dir=parsed_args.output_dir)
    
    try:
        if not node.wait_for_connection():
            print("传感器连接失败")
            return
        
        node.perception.initialize()

        if parsed_args.latency_only:
            loop_period = 1.0 / config.robot.control_freq
            t_end = time.time() + float(parsed_args.latency_seconds)
            stats = {
                'loop_ms': [],
                'spin_ms': [],
                'obs_ms': [],
                'vis_ms': [],
            }
            while rclpy.ok() and node._running and time.time() < t_end:
                loop_start = time.perf_counter()
                
                _t0 = time.perf_counter()
                rclpy.spin_once(node, timeout_sec=0.01)
                t_spin_ms = (time.perf_counter() - _t0) * 1000.0

                _t1 = time.perf_counter()
                _ = node.get_observation()
                t_obs_ms = (time.perf_counter() - _t1) * 1000.0

                _t2 = time.perf_counter()
                node.publish_visualization(0.0, 0.0)
                t_vis_ms = (time.perf_counter() - _t2) * 1000.0

                elapsed_s = time.perf_counter() - loop_start
                elapsed_ms = elapsed_s * 1000.0
                stats['loop_ms'].append(elapsed_ms)
                stats['spin_ms'].append(t_spin_ms)
                stats['obs_ms'].append(t_obs_ms)
                stats['vis_ms'].append(t_vis_ms)

                if loop_period - elapsed_s > 0:
                    time.sleep(loop_period - elapsed_s)

            def _summary(name: str):
                arr = np.array(stats[name], dtype=np.float32)
                if arr.size == 0:
                    return "n=0"
                p95 = float(np.percentile(arr, 95))
                return f"n={arr.size} avg={arr.mean():.1f} p95={p95:.1f} max={arr.max():.1f}"

            print(f"[LatencyOnly] loop  {_summary('loop_ms')}")
            print(f"[LatencyOnly] spin  {_summary('spin_ms')}")
            print(f"[LatencyOnly] obs   {_summary('obs_ms')}")
            print(f"[LatencyOnly] vis   {_summary('vis_ms')}")
            return

        node.init_zmq()
        node.start_recording()  # 启动视频录制
        
        print("\n" + "="*50)
        print(f"  部署节点就绪")
        print("="*50)
        print(f"  目标: {list(config.task.target_aruco_ids)}")
        print(f"  输出: {node._output_dir}")
        print("="*50)
        
        if config.inference.start_paused:
            print("  状态: 暂停中")
        
        loop_period = 1.0 / config.robot.control_freq

        while rclpy.ok() and node._running:
            loop_start = time.perf_counter()
            t_spin_ms = 0.0
            t_obs_ms = 0.0
            t_send_obs_ms = 0.0
            t_recv_action_ms = 0.0
            t_send_cmd_ms = 0.0
            t_vis_ms = 0.0
            t_record_ms = 0.0
            
            _t0 = time.perf_counter()
            rclpy.spin_once(node, timeout_sec=0.01)
            t_spin_ms = (time.perf_counter() - _t0) * 1000.0
            
            if node._paused:
                node.stop()
                node.publish_visualization(0.0, 0.0)
                time.sleep(0.1)
                continue
            
            try:
                _t1 = time.perf_counter()
                obs = node.get_observation()
                t_obs_ms = (time.perf_counter() - _t1) * 1000.0

                _t2 = time.perf_counter()
                node.send_observation(obs)
                t_send_obs_ms = (time.perf_counter() - _t2) * 1000.0

                _t3 = time.perf_counter()
                action = node.receive_action()
                t_recv_action_ms = (time.perf_counter() - _t3) * 1000.0
                
                _t4 = time.perf_counter()
                sent_linear, sent_angular = node.send_command(action.linear_vel, action.angular_vel)
                t_send_cmd_ms = (time.perf_counter() - _t4) * 1000.0

                _t5 = time.perf_counter()
                node.publish_visualization(sent_linear, sent_angular)
                t_vis_ms = (time.perf_counter() - _t5) * 1000.0
                
                sent_action_arr = np.array([sent_linear, sent_angular], dtype=np.float32)
                node._last_action = sent_action_arr
                
                # 记录完整数据（如果启用）
                _t6 = time.perf_counter()
                node.record_full_step(action, sent_action=sent_action_arr)
                t_record_ms = (time.perf_counter() - _t6) * 1000.0
                
            except Exception as e:
                print(f"循环错误: {e}")
                node.stop()
            
            elapsed_s = time.perf_counter() - loop_start
            elapsed_ms = elapsed_s * 1000.0

            if elapsed_ms >= node._slow_loop_threshold_ms:
                now = time.time()
                if now - getattr(node, '_last_slow_loop_warn_ts', 0.0) >= node._slow_loop_warn_every_s:
                    print(
                        f"[SlowLoop] dt={elapsed_ms:.1f}ms >= {node._slow_loop_threshold_ms:.0f}ms | "
                        f"rgb_max={node._profile_write_rgb_max_ms:.2f}ms det_max={node._profile_write_det_max_ms:.2f}ms depth_cache_max={node._profile_depth_cache_max_ms:.2f}ms",
                        flush=True,
                    )
                    print(
                        f"          breakdown(ms): spin={t_spin_ms:.1f} obs={t_obs_ms:.1f} send_obs={t_send_obs_ms:.1f} "
                        f"recv_action={t_recv_action_ms:.1f} cmd={t_send_cmd_ms:.1f} vis={t_vis_ms:.1f} record={t_record_ms:.1f}",
                        flush=True,
                    )
                    node._last_slow_loop_warn_ts = now

            node._profile_tick(elapsed_ms)
            if loop_period - elapsed_s > 0:
                time.sleep(loop_period - elapsed_s)
    
    except KeyboardInterrupt:
        print("\n收到中断信号")
    finally:
        node.cleanup()
        node.destroy_node()
        try:
            rclpy.shutdown()
        except Exception:
            pass


if __name__ == '__main__':
    main()
