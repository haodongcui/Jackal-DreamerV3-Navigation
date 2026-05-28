#!/usr/bin/env python3
"""
多目标导航数据收集节点

专门用于收集单导航模型+目标调度器方案的训练数据。
特点：
1. 使用 MultiTargetManager 管理目标序列
2. 自动记录 ArUco 目标位置（无需手动输入坐标）
3. 计算针对当前目标的奖励
4. 支持目标不可见时的导航（里程计估计）
"""

import sys
import time
import signal
import threading
import numpy as np
from pathlib import Path
from datetime import datetime

# 禁用输出缓冲，确保 print 实时显示（特别是通过 tee 管道时）
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from cv_bridge import CvBridge
import cv2

from geometry_msgs.msg import Twist
from sensor_msgs.msg import Image
from nav_msgs.msg import Odometry
from std_msgs.msg import String

# 添加共享模块路径
PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from shared.config import SharedConfig, load_shared_config, get_data_dir
from jackal_dreamer_ros.perception import PerceptionSystem
from jackal_dreamer_ros.utils import DataCollector, MultiTargetManager


class MultiTargetCollectNode(Node):
    """
    多目标导航数据收集节点
    
    目录结构:
        save_dir/
        ├── data/           # pkl 数据文件
        │   └── nav_episode_xxxx.pkl
        ├── videos/         # 视频文件
        │   ├── rgb.mp4         - 原始 RGB 图像
        │   ├── depth.mp4       - 深度梯度可视化
        │   └── detection.mp4   - 目标检测图（带 overlay）
        └── plots/          # 曲线图（由分析脚本生成）
    """
    
    def __init__(self, config: SharedConfig, verbose: bool = False):
        super().__init__('multi_target_collect_node')
        
        self.config = config
        self.verbose = verbose  # 详细模式：显示更多调试信息
        self.cv_bridge = CvBridge()
        
        # 数据缓存
        self._data_lock = threading.Lock()
        self._current_rgb = None
        self._current_depth = None
        self._robot_position = np.zeros(2, dtype=np.float32)  # [x, y]
        self._robot_yaw = 0.0
        self._robot_velocity = np.zeros(2, dtype=np.float32)  # [linear, angular]
        self._current_cmd = np.zeros(2, dtype=np.float32)
        
        self._rgb_received = False
        self._depth_received = False
        self._odom_received = False
        
        # 视频录制配置
        self._video_fps = getattr(config.robot, 'control_freq', 10.0)
        self._video_size = (640, 480)  # 标准视频尺寸
        self._depth_buffer_size = (320, 240)  # 深度缓冲尺寸（会重新渲染，不需要高分辨率）
        
        # 视频录制器（Detection 和 RGB 实时写入）
        self._detection_writer = None
        self._rgb_writer = None
        
        # 内存缓冲区（仅 Depth 需要缓冲，因为深度梯度渲染太慢无法实时）
        self._depth_buffer = []  # 320x240 深度帧（回合结束后渲染深度梯度）
        
        # 资产生成线程列表（用于退出时等待完成）
        self._asset_threads = []
        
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
        self.sub_cmd = self.create_subscription(
            Twist, robot.topic_cmd_vel, self._cb_cmd, 10)
        
        # 键盘控制话题订阅（支持远程控制）
        self.sub_keyboard = self.create_subscription(
            String, '/keyboard_input', self._cb_keyboard, 10)
        
        # ROS2 发布 - 使用 BEST_EFFORT QoS 避免发布阻塞（RViz 订阅慢时不影响主循环）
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
        
        # 感知系统（ArUco + 深度 + 地面过滤）
        # 注意：检测所有 ArUco 以更新位置，但只导航到指定目标
        perception_cfg = config.perception
        self.perception = PerceptionSystem(
            enable_yolo=False,  # 多目标模式下不使用 YOLO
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
        
        # 多目标管理器（核心！）
        # 支持目标位置持久化，用于多房间导航场景
        positions_file = config.task.positions_file if config.task.positions_file else None
        self.multi_target_mgr = MultiTargetManager(
            target_aruco_ids=list(config.task.target_aruco_ids),
            goal_threshold=config.task.goal_threshold,
            loop_targets=config.task.loop_targets,
            max_steps_per_target=config.task.max_steps_per_target,
            positions_file=positions_file,
            auto_save_positions=getattr(config.task, 'auto_save_positions', True),
        )
        self.load_positions_on_reset = getattr(config.task, 'load_positions_on_reset', True)
        
        # 数据收集器
        # 命名格式: collect_{日期}_{目标序列}[_{描述}]
        # 例如: collect_20260130_a01, collect_20260130_a0123_indoor
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        if config.collect.save_dir:
            save_dir = Path(config.collect.save_dir)
        else:
            # 生成目标序列简写: [0,1,2] -> "a012"
            target_ids = list(config.task.target_aruco_ids)
            target_str = "a" + "".join(str(t) for t in target_ids)
            
            # 检查是否有描述后缀（可选配置）
            description = getattr(config.collect, 'description', '')
            
            if description:
                folder_name = f"collect_{timestamp}_{target_str}_{description}"
            else:
                folder_name = f"collect_{timestamp}_{target_str}"
            
            save_dir = PROJECT_ROOT / "output" / "data" / folder_name
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # 创建数据、视频和GIF目录
        self.data_dir = save_dir / "data"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.videos_dir = save_dir / "videos"
        self.videos_dir.mkdir(parents=True, exist_ok=True)
        self.gif_dir = save_dir / "gif"
        self.gif_dir.mkdir(parents=True, exist_ok=True)
        
        self.collector = DataCollector(
            save_dir=str(save_dir),
            goal_position=(0, 0)  # 多目标模式下不使用固定目标
        )
        self.save_dir = save_dir
        
        # 状态
        self.is_collecting = False
        self.current_episode = 0
        self.target_episodes = config.collect.episodes
        self.episode_step = 0
        self.max_steps = config.task.max_steps
        
        self.prev_goal_distance = None
        self.last_step_time = None
        self._last_perception_result = None
        
        # 控制标志
        self._running = True
        self._paused = True  # 默认暂停，等待用户启动
        
        # 设置信号处理
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
        
        print("="*60)
        print("多目标导航数据收集节点 初始化完成")
        print("="*60)
        print(f"目标序列: {list(config.task.target_aruco_ids)}")
        print(f"保存目录: {save_dir}")
        print(f"目标回合数: {self.target_episodes}")
        print("="*60)
        print("按键控制:")
        print("  S - 开始/继续收集")
        print("  P - 暂停")
        print("  N - 结束当前回合，开始新回合")
        print("  Q - 退出")
        print("="*60)
    
    def _signal_handler(self, signum, frame):
        """信号处理"""
        if not self._running:
            # 第二次收到信号，强制退出
            print("强制退出...")
            import os
            os._exit(0)
        print(f"收到信号 {signum}，准备退出... (再按一次强制退出)")
        self._running = False
    
    def _cb_rgb(self, msg):
        """RGB 图像回调"""
        try:
            cv_img = self.cv_bridge.imgmsg_to_cv2(msg, "rgb8")
            with self._data_lock:
                self._current_rgb = cv_img.copy()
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
                depth_meters = depth_img.astype(np.float32) / 1000.0
            
            with self._data_lock:
                self._current_depth = depth_meters
                self._depth_received = True
        except Exception as e:
            self.get_logger().error(f"深度处理错误: {e}")
    
    def _cb_odom(self, msg):
        """里程计回调"""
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
    
    def _cb_cmd(self, msg):
        """控制命令回调"""
        with self._data_lock:
            self._current_cmd = np.array([
                msg.linear.x,
                msg.angular.z
            ], dtype=np.float32)
    
    def _cb_keyboard(self, msg):
        """键盘控制话题回调（支持远程控制）"""
        key = msg.data.lower().strip()
        if key == 's':
            self.start_collection()
        elif key == 'p':
            self.pause_collection()
        elif key == 'n':
            self.next_episode()
        elif key == 'q':
            self._running = False
    
    def is_connected(self) -> bool:
        """检查传感器连接"""
        with self._data_lock:
            return self._rgb_received and self._depth_received and self._odom_received
    
    def _start_video_recording(self, episode_idx: int):
        """
        开始视频录制
        
        混合方案：
        - Detection 视频：实时写入 640x480（最重要，带标注）
        - RGB/Depth：缓存到内存 320x240，回合结束后生成视频
        """
        self._current_video_episode = episode_idx
        
        # 清空深度缓冲区（RGB 和 Detection 实时写入，不需要缓冲）
        self._depth_buffer = []
        
        prefix = f"ep{episode_idx:04d}_"
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        
        # 创建检测视频写入器（实时写入 640x480）
        detection_path = self.videos_dir / f"{prefix}detection.mp4"
        self._detection_writer = cv2.VideoWriter(
            str(detection_path), fourcc, self._video_fps, self._video_size
        )
        
        # 创建 RGB 视频写入器（实时写入 640x480）
        rgb_path = self.videos_dir / f"{prefix}rgb.mp4"
        self._rgb_writer = cv2.VideoWriter(
            str(rgb_path), fourcc, self._video_fps, self._video_size
        )
        
        if self._detection_writer.isOpened() and self._rgb_writer.isOpened():
            print(f"✓ 实时录制: {detection_path.name}, {rgb_path.name}")
        else:
            print(f"⚠ 视频写入器创建失败")
            if not self._detection_writer.isOpened():
                self._detection_writer = None
            if not self._rgb_writer.isOpened():
                self._rgb_writer = None
        
        print(f"✓ 深度视频将在回合结束后生成（渲染耗时长）")
    
    def _stop_video_recording(self):
        """停止视频录制"""
        if self._detection_writer is not None:
            self._detection_writer.release()
            self._detection_writer = None
        if self._rgb_writer is not None:
            self._rgb_writer.release()
            self._rgb_writer = None
    
    def _generate_all_videos_offline(self, episode_idx: int):
        """
        从内存缓冲区生成深度梯度视频
        
        视频录制方案：
        - Detection 视频：已在运行时实时写入（高清 640x480）
        - RGB 视频：已在运行时实时写入（高清 640x480）
        - Depth 视频：从内存缓冲区生成（深度梯度渲染太慢，无法实时）
        """
        prefix = f"ep{episode_idx:04d}_"
        
        # 生成深度梯度视频（从缓冲区，深度梯度渲染约 60ms/帧，无法实时）
        if self._depth_buffer:
            print(f"  生成深度视频: {len(self._depth_buffer)} 帧...")
            depth_path = self.videos_dir / f"{prefix}depth.mp4"
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(str(depth_path), fourcc, self._video_fps, self._video_size)
            
            if writer.isOpened():
                for depth in self._depth_buffer:
                    # 放大到 640x480
                    depth_resized = cv2.resize(depth, (640, 480), interpolation=cv2.INTER_LINEAR)
                    # 生成深度梯度可视化（耗时约 60ms）
                    depth_vis = self.perception.depth_processor.visualize_gradient_detection(
                        depth_resized, None
                    )
                    depth_vis_resized = cv2.resize(depth_vis, self._video_size)
                    writer.write(depth_vis_resized)
                writer.release()
                print(f"    ✓ 深度视频: {depth_path.name}")
            
            # 清空缓冲区释放内存
            self._depth_buffer = []
        
        print(f"    ✓ RGB/检测视频: 已实时写入")
    
    def _generate_depth_gradient_video(self, episode_idx: int):
        """
        【已废弃】此方法已被 _generate_all_videos_offline 替代
        保留此方法以保持向后兼容
        """
        import pickle
        
        # 数据文件路径
        data_file = self.data_dir / f"nav_episode_{episode_idx:04d}.pkl"
        if not data_file.exists():
            print(f"⚠ 数据文件不存在，跳过深度梯度视频生成: {data_file}")
            return
        
        # 视频输出路径
        prefix = f"ep{episode_idx:04d}_"
        video_path = self.videos_dir / f"{prefix}depth.mp4"
        
        try:
            # 加载数据
            with open(data_file, 'rb') as f:
                data = pickle.load(f)
            
            # 获取深度数据（保存时是归一化的 [0,1] 范围，64x64）
            depth_data = data.get('depth', None)
            if depth_data is None:
                print("⚠ 数据文件中没有深度数据")
                return
            
            num_frames = len(depth_data)
            print(f"  生成深度梯度视频: {num_frames} 帧...")
            
            # 创建视频写入器
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(str(video_path), fourcc, self._video_fps, self._video_size)
            
            if not writer.isOpened():
                print(f"⚠ 无法创建深度视频文件: {video_path}")
                return
            
            # 逐帧生成可视化
            for i in range(num_frames):
                # 深度数据：(64, 64, 1) 归一化 [0, 1] -> 转换为米
                depth_norm = depth_data[i]
                if depth_norm.ndim == 3:
                    depth_norm = depth_norm[:, :, 0]  # 去掉通道维度
                
                # 反归一化：[0,1] -> [0, 10] 米
                depth_meters = depth_norm * 10.0
                
                # 放大到可视化尺寸
                depth_resized = cv2.resize(depth_meters, (640, 480), interpolation=cv2.INTER_LINEAR)
                
                # 生成可视化
                depth_vis = self.perception.depth_processor.visualize_gradient_detection(
                    depth_resized, None  # obstacle_info 为 None，只做可视化
                )
                
                # 调整到视频尺寸并写入
                depth_vis_resized = cv2.resize(depth_vis, self._video_size)
                writer.write(depth_vis_resized)
            
            writer.release()
            print(f"  ✓ 深度梯度视频已生成: {video_path}")
            
        except Exception as e:
            print(f"⚠ 深度梯度视频生成失败: {e}")
            import traceback
            traceback.print_exc()
    
    def _generate_gif_previews(self, episode_idx: int):
        """
        将 MP4 视频转换为 GIF 预览
        
        Args:
            episode_idx: 当前回合索引
        """
        import subprocess
        
        prefix = f"ep{episode_idx:04d}_"
        video_names = ['rgb', 'depth', 'detection']
        
        for name in video_names:
            mp4_path = self.videos_dir / f"{prefix}{name}.mp4"
            gif_path = self.gif_dir / f"{prefix}{name}.gif"
            
            if not mp4_path.exists():
                continue
            
            try:
                # ffmpeg 参数：5fps，宽度480px（保持比例），完整长度
                cmd = [
                    'ffmpeg', '-y', '-i', str(mp4_path),
                    '-vf', 'fps=5,scale=480:-1:flags=lanczos',
                    str(gif_path)
                ]
                subprocess.run(cmd, capture_output=True, timeout=300)  # 超时延长到5分钟
            except Exception as e:
                self.get_logger().warn(f"GIF 生成失败 ({name}): {e}")
        
        print("✓ GIF 预览已生成")
    
    def _generate_plots(self, episode_idx: int):
        """
        生成回合曲线图
        
        Args:
            episode_idx: 当前回合索引
        """
        import pickle
        import matplotlib
        matplotlib.use('Agg')  # 非交互模式
        import matplotlib.pyplot as plt
        
        # 数据文件路径
        pkl_path = self.collector.data_dir / f"nav_episode_{episode_idx:04d}.pkl"
        if not pkl_path.exists():
            return
        
        # 输出目录
        plots_dir = self.save_dir / "plots" / f"nav_episode_{episode_idx:04d}"
        plots_dir.mkdir(parents=True, exist_ok=True)
        
        try:
            with open(pkl_path, 'rb') as f:
                data = pickle.load(f)
            
            episode_name = f"nav_episode_{episode_idx:04d}"
            
            # 绘制 reward 曲线
            if 'reward' in data:
                reward = np.array(data['reward']).flatten()
                steps = np.arange(len(reward))
                
                plt.figure(figsize=(10, 4))
                plt.plot(steps, reward, linewidth=1.2)
                plt.title(f"{episode_name} - reward")
                plt.xlabel("step")
                plt.ylabel("reward")
                plt.tight_layout()
                plt.savefig(plots_dir / f"{episode_name}__reward.png", dpi=160)
                plt.close()
                
                # 累计奖励
                cum_reward = np.cumsum(reward)
                plt.figure(figsize=(10, 4))
                plt.plot(steps, cum_reward, linewidth=1.2)
                plt.title(f"{episode_name} - reward_cumsum")
                plt.xlabel("step")
                plt.ylabel("reward_cumsum")
                plt.tight_layout()
                plt.savefig(plots_dir / f"{episode_name}__reward_cumsum.png", dpi=160)
                plt.close()
            
            # 绘制目标距离曲线
            if 'goal_distance_raw' in data:
                goal_dist = np.array(data['goal_distance_raw']).flatten()
                steps = np.arange(len(goal_dist))
                
                plt.figure(figsize=(10, 4))
                plt.plot(steps, goal_dist, linewidth=1.2)
                plt.title(f"{episode_name} - goal_distance_raw")
                plt.xlabel("step")
                plt.ylabel("goal_distance (m)")
                plt.tight_layout()
                plt.savefig(plots_dir / f"{episode_name}__goal_distance_raw.png", dpi=160)
                plt.close()
            
            # 绘制障碍物距离曲线
            if 'min_obstacle_dist' in data:
                obs_dist = np.array(data['min_obstacle_dist']).flatten()
                steps = np.arange(len(obs_dist))
                
                plt.figure(figsize=(10, 4))
                plt.plot(steps, obs_dist, linewidth=1.2)
                plt.axhline(y=0.77, color='g', linestyle='--', alpha=0.5, label='warning')
                plt.axhline(y=0.47, color='orange', linestyle='--', alpha=0.5, label='danger')
                plt.axhline(y=0.32, color='r', linestyle='--', alpha=0.5, label='collision')
                plt.title(f"{episode_name} - obstacle_distance")
                plt.xlabel("step")
                plt.ylabel("obstacle_distance (m)")
                plt.legend()
                plt.tight_layout()
                plt.savefig(plots_dir / f"{episode_name}__obstacle_distance.png", dpi=160)
                plt.close()
            
            # 保存摘要 JSON
            import json
            summary = {}
            for key in ['reward', 'goal_distance_raw', 'min_obstacle_dist']:
                if key in data:
                    arr = np.array(data[key]).flatten()
                    summary[key] = {
                        'len': int(len(arr)),
                        'min': float(np.min(arr)),
                        'max': float(np.max(arr)),
                        'mean': float(np.mean(arr)),
                        'sum': float(np.sum(arr)),
                    }
            
            with open(plots_dir / f"{episode_name}__summary.json", 'w') as f:
                json.dump(summary, f, indent=2)
            
            print("✓ 曲线图已生成")
            
        except Exception as e:
            print(f"⚠ 曲线图生成失败: {e}")
    
    def _record_video_frame(self, rgb: np.ndarray, detection_img: np.ndarray):
        """
        【优化】此方法已废弃 - 视频帧不再实时写入
        
        所有视频现在在回合结束后由 _generate_all_videos_offline() 离线生成。
        这样可以节省运行时 ~10.5ms/帧 的视频写入开销。
        
        检测图像会被缩小为 64x64 缩略图保存在数据文件中，
        供离线视频生成时使用。
        """
        pass  # 视频写入已移至离线生成
    
    def wait_for_connection(self, timeout: float = 30.0) -> bool:
        """等待传感器连接"""
        start = time.time()
        print("等待传感器连接...")
        while time.time() - start < timeout:
            if self.is_connected():
                print("✓ 传感器已连接")
                return True
            rclpy.spin_once(self, timeout_sec=0.1)
        print("❌ 传感器连接超时")
        return False
    
    def start_episode(self):
        """开始新回合"""
        self.collector.start_episode()
        # 重置多目标管理器，根据配置决定是否加载预存位置
        self.multi_target_mgr.reset(
            start_time=time.time(),
            load_positions=self.load_positions_on_reset
        )
        
        self.episode_step = 0
        self.prev_goal_distance = None
        self.last_step_time = time.time()
        self.is_collecting = True
        
        # 【修复】重置命令缓存，防止上一回合的残留命令影响新回合
        with self._data_lock:
            self._current_cmd = np.zeros(2, dtype=np.float32)
        
        # 开始视频录制
        self._start_video_recording(self.current_episode)
        
        print(f"\n\033[94m{'╔' + '═'*58 + '╗'}\033[0m")
        print(f"\033[1;94m║  ▶ 开始回合 {self.current_episode + 1}/{self.target_episodes:<44}║\033[0m")
        print(f"\033[94m║  目标序列: {str(list(self.config.task.target_aruco_ids)):<45}║\033[0m")
        if self.load_positions_on_reset:
            print(f"\033[94m║  预存目标位置已加载{' '*37}║\033[0m")
        print(f"\033[94m{'╚' + '═'*58 + '╝'}\033[0m")
    
    def end_episode(self, success: bool = False):
        """结束当前回合"""
        if not self.is_collecting:
            return
        
        # 先设置标志，防止重复调用
        self.is_collecting = False
        
        # 停止视频录制
        self._stop_video_recording()
        
        # 保存数据（参数名是 reached_goal）
        self.collector.end_episode(reached_goal=success)
        
        # 【优化】后台离线生成所有视频、GIF 和曲线图（不阻塞）
        # 所有视频（RGB、检测、深度）都在回合结束后从数据文件离线生成
        episode_idx = self.current_episode
        import threading
        
        def generate_assets():
            try:
                # 1. 离线生成所有视频（RGB、检测、深度梯度）
                self._generate_all_videos_offline(episode_idx)
                # 2. 生成 GIF 预览
                self._generate_gif_previews(episode_idx)
                # 3. 生成曲线图
                self._generate_plots(episode_idx)
            except Exception as e:
                print(f"⚠ 资产生成失败: {e}")
                import traceback
                traceback.print_exc()
        
        # 注意：daemon=False 确保退出时等待线程完成
        asset_thread = threading.Thread(target=generate_assets, daemon=False)
        asset_thread.start()
        self._asset_threads.append(asset_thread)
        
        stats = self.multi_target_mgr.get_statistics()
        
        # 根据成功与否选择颜色
        color = "\033[92m" if success else "\033[93m"  # 成功绿色，失败黄色
        result_text = "成功 ✓" if success else "未完成"
        
        print(f"\n{color}{'╔' + '═'*58 + '╗'}\033[0m")
        print(f"{color}║  ■ 回合 {self.current_episode + 1} 结束{' '*44}║\033[0m")
        print(f"{color}║    总步数: {self.episode_step:<46}║\033[0m")
        print(f"{color}║    完成目标: {stats['targets_reached']}/{stats['num_targets']:<43}║\033[0m")
        print(f"\033[1m{color}║    结果: {result_text:<48}║\033[0m")
        print(f"{color}{'╚' + '═'*58 + '╝'}\033[0m")
        
        self.current_episode += 1
        
        if self.current_episode >= self.target_episodes:
            print(f"\n🎉 已完成全部 {self.target_episodes} 个回合！")
            self._running = False
        else:
            # 暂停，等待用户将小车移回起点后手动开始下一回合
            self._paused = True
            print(f"\n\033[1;33m⏳ 请将小车移回起点，然后按 S 开始回合 {self.current_episode + 1}/{self.target_episodes}\033[0m")
    
    def collect_step(self):
        """收集一步数据"""
        if not self.is_collecting:
            return
        
        try:
            step_start = time.time()  # 【调试】记录开始时间
            
            current_time = time.time()
            dt = current_time - self.last_step_time if self.last_step_time else 0.1
            self.last_step_time = current_time
            
            with self._data_lock:
                rgb = self._current_rgb.copy() if self._current_rgb is not None else None
                depth = self._current_depth.copy() if self._current_depth is not None else None
                robot_pos = self._robot_position.copy()
                robot_yaw = self._robot_yaw
                velocity = self._robot_velocity.copy()
                action = self._current_cmd.copy()
            
            if rgb is None:
                print("⚠ RGB 图像为空，跳过本步")
                return
            if depth is None:
                print("⚠ 深度图像为空，跳过本步")
                return
            
            # 【调试】记录各阶段耗时
            t1 = time.time()
            
            # 运行感知系统
            perception_result = self.perception.process(rgb, depth)
            
            t2 = time.time()
            perception_time = (t2 - t1) * 1000
            
            # 提取 ArUco 检测结果
            detected_ids = []
            detected_distances = {}
            detected_headings = {}
            
            if perception_result.all_aruco_detections:
                for det in perception_result.all_aruco_detections:
                    aruco_id = det.marker_id
                    detected_ids.append(aruco_id)
                    detected_distances[aruco_id] = det.distance
                    
                    # 计算 heading（从像素位置）
                    img_center_x = self.config.perception.image_width // 2
                    heading = (det.center[0] - img_center_x) / img_center_x
                    detected_headings[aruco_id] = heading
                    
                    # 更新目标位置记忆
                    self.multi_target_mgr.update_target_position(
                        aruco_id, robot_pos, robot_yaw,
                        det.distance, heading,
                        self.episode_step
                    )
            
            # 衰减位置置信度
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
                    # goal_vec 是机器人坐标系下的 [dx, dy]，转换到全局坐标系
                    goal_global_x = cos_yaw * goal_vec[0] - sin_yaw * goal_vec[1]
                    goal_global_y = sin_yaw * goal_vec[0] + cos_yaw * goal_vec[1]
                    goal_direction = np.array([goal_global_x, goal_global_y], dtype=np.float32)
                    goal_direction = goal_direction / np.linalg.norm(goal_direction)  # 归一化
            
            # 执行调度器步进（传递估计距离用于奖励计算，v12: 里程计一致性检查，v14: 相对位置记忆）
            step_result = self.multi_target_mgr.step(
                detected_ids, detected_distances, current_time=current_time,
                estimated_distance=goal_dist if is_estimate else None,
                robot_position=robot_pos,
                goal_direction=goal_direction,
                robot_yaw=robot_yaw  # 【v14】传递机器人朝向用于相对位置计算
            )
            
            # 计算障碍物距离 - 【只使用梯度检测】
            obs_info = perception_result.obstacle_info
            gradient_dist = getattr(obs_info, 'gradient_obstacle_distance', 10.0)
            obstacle_dist = gradient_dist
            
            # 计算奖励
            reward, reward_breakdown = self.multi_target_mgr.compute_reward(
                step_result, obstacle_dist, self.config.reward,
                is_estimate, confidence
            )
            
            # 准备观测 - 与 data_collect_node.py 保持一致
            image_small = cv2.resize(rgb, (64, 64), interpolation=cv2.INTER_AREA)
            
            # 深度图归一化：缩放到 64x64，归一化到 [0, 1]，添加通道维度
            depth_small = cv2.resize(depth, (64, 64), interpolation=cv2.INTER_AREA)
            max_depth = 10.0
            depth_norm = np.clip(depth_small / max_depth, 0.0, 1.0).astype(np.float32)
            depth_norm = depth_norm[:, :, np.newaxis]  # (64, 64, 1)
            
            # 归一化目标距离
            goal_dist_norm = min(goal_dist / 10.0, 1.0) if goal_dist > 0 else 0.0
            
            # 归一化动作（与 data_collect_node.py 一致）
            action_norm = np.array([
                action[0] / self.config.robot.max_linear_vel,
                action[1] / self.config.robot.max_angular_vel
            ], dtype=np.float32)
            action_norm = np.clip(action_norm, -1.0, 1.0)
            
            # 归一化速度（与 data_collect_node.py 一致）
            velocity_norm = np.array([
                velocity[0] / self.config.robot.max_linear_vel,
                velocity[1] / self.config.robot.max_angular_vel
            ], dtype=np.float32)
            velocity_norm = np.clip(velocity_norm, -1.0, 1.0)
            
            # ========== 【新增】提取原始诊断数据 ==========
            current_target_id = self.multi_target_mgr.current_target_id
            
            # ArUco 检测原始数据
            aruco_id = -1
            aruco_corners = None
            aruco_center_pixel = None
            aruco_distance_raw = -1.0
            heading_to_target = 0.0
            target_pixel_pos = None
            
            # 查找当前目标的检测结果
            if perception_result.all_aruco_detections:
                for det in perception_result.all_aruco_detections:
                    if det.marker_id == current_target_id:
                        aruco_id = det.marker_id
                        aruco_corners = det.corners
                        aruco_center_pixel = np.array(det.center, dtype=np.float32)
                        aruco_distance_raw = det.distance
                        target_pixel_pos = aruco_center_pixel
                        if current_target_id in detected_headings:
                            heading_to_target = detected_headings[current_target_id]
                        break
            
            # 深度图统计
            valid_depth = depth[(depth > 0.1) & (depth < 10.0)]
            depth_min = float(valid_depth.min()) if len(valid_depth) > 0 else -1.0
            depth_mean = float(valid_depth.mean()) if len(valid_depth) > 0 else -1.0
            
            # 目标区域深度
            depth_at_target = -1.0
            if target_pixel_pos is not None:
                u, v = int(target_pixel_pos[0]), int(target_pixel_pos[1])
                h, w = depth.shape[:2]
                if 2 <= u < w - 2 and 2 <= v < h - 2:
                    target_region = depth[v-2:v+3, u-2:u+3]
                    valid_region = target_region[(target_region > 0.1) & (target_region < 10.0)]
                    if len(valid_region) > 0:
                        depth_at_target = float(np.median(valid_region))
            
            # 计算目标相对位置（用于离线验证）
            calc_relative_angle = 0.0
            calc_target_rel_robot = None
            calc_target_global = None
            calc_goal_vector_global = None
            
            if step_result['target_detected'] and current_target_id in detected_headings:
                # 从 heading 计算相对角度
                heading = detected_headings[current_target_id]
                # heading 是 [-1, 1]，转换为角度（假设 FOV=60°）
                fov_rad = np.radians(60)
                calc_relative_angle = heading * (fov_rad / 2)
                
                # 计算目标在机器人坐标系中的位置
                if aruco_distance_raw > 0:
                    target_x = aruco_distance_raw * np.cos(calc_relative_angle)
                    target_y = aruco_distance_raw * np.sin(calc_relative_angle)
                    calc_target_rel_robot = np.array([target_x, target_y], dtype=np.float32)
                    
                    # 计算目标全局坐标
                    cos_yaw = np.cos(robot_yaw)
                    sin_yaw = np.sin(robot_yaw)
                    global_x = robot_pos[0] + cos_yaw * target_x - sin_yaw * target_y
                    global_y = robot_pos[1] + sin_yaw * target_x + cos_yaw * target_y
                    calc_target_global = np.array([global_x, global_y], dtype=np.float32)
                    calc_goal_vector_global = calc_target_global - robot_pos
            
            # 缓存用于可视化
            self._last_perception_result = perception_result
            
            # 发布可视化并获取检测图
            detection_img = self.publish_visualization(
                rgb, depth, perception_result, step_result, 
                goal_vec, goal_dist, reward, is_estimate
            )
            
            # === 视频录制 ===
            # 1. 检测视频：实时写入（640x480 高清）
            if self._detection_writer is not None and self._detection_writer.isOpened():
                detection_bgr = cv2.cvtColor(detection_img, cv2.COLOR_RGB2BGR)
                self._detection_writer.write(detection_bgr)
            
            # 2. RGB 视频：实时写入（640x480 高清）
            if self._rgb_writer is not None and self._rgb_writer.isOpened():
                rgb_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                self._rgb_writer.write(rgb_bgr)
            
            # 3. Depth：缓冲到内存（深度梯度渲染太慢，回合结束后离线生成）
            depth_buffered = cv2.resize(depth, self._depth_buffer_size, interpolation=cv2.INTER_AREA)
            self._depth_buffer.append(depth_buffered)
            
            # 生成检测图缩略图（64x64），用于保存到 pkl
            detection_thumbnail = cv2.resize(detection_img, (64, 64), interpolation=cv2.INTER_AREA)
            
            # 记录数据
            # 将位置和朝向合并为 [x, y, yaw]
            position_with_yaw = np.array([robot_pos[0], robot_pos[1], robot_yaw], dtype=np.float32)
            
            self.collector.record_step(
                image=image_small,
                depth=depth_norm,
                goal_vector=goal_vec,
                goal_distance=np.array([goal_dist_norm], dtype=np.float32),
                action=action_norm,
                reward=reward,
                velocity=velocity_norm,
                position=position_with_yaw,
                # 额外信息
                target_detected=step_result['target_detected'],
                target_pixel_pos=target_pixel_pos,
                min_obstacle_dist=obstacle_dist,  # 行进路径内的障碍物距离（主要指标）
                # 【新增】障碍物详细信息（用于分析透视投影效果）
                obstacle_path_dist=gradient_dist,  # 梯度检测+3D投影的障碍物距离
                obstacle_raw_min=obs_info.min_distance,  # 整个视野内最近障碍物（原始）
                obstacle_rect_warning=getattr(obs_info, 'rect_warning_min', -1.0),  # 0.77m 矩形内障碍物
                obstacle_rect_danger=getattr(obs_info, 'rect_danger_min', -1.0),    # 0.47m 矩形内障碍物
                obstacle_center=getattr(obs_info, 'center_distance', -1.0),  # 中央区域
                obstacle_left=getattr(obs_info, 'left_distance', -1.0),      # 左侧区域
                obstacle_right=getattr(obs_info, 'right_distance', -1.0),    # 右侧区域
                # 标志位
                is_first=(self.episode_step == 0),
                # 【新增】原始控制数据
                cmd_raw=action,  # 原始命令 [m/s, rad/s]
                velocity_raw=velocity,  # 原始速度 [m/s, rad/s]
                # 【新增】ArUco 原始数据
                aruco_id=aruco_id,
                aruco_corners=aruco_corners,
                aruco_center_pixel=aruco_center_pixel,
                aruco_distance_raw=aruco_distance_raw,
                heading_to_target=heading_to_target,
                # 【新增】目标位置计算中间值
                relative_angle=calc_relative_angle,
                target_rel_robot=calc_target_rel_robot,
                target_global=calc_target_global,
                goal_vector_global=calc_goal_vector_global,
                goal_distance_raw=goal_dist,  # 原始距离 (m)
                # 【新增】深度图统计
                depth_at_target=depth_at_target,
                depth_min=depth_min,
                depth_mean=depth_mean,
                # 【新增】奖励分解
                reward_breakdown=reward_breakdown,
                # 【新增】检测图缩略图（用于离线视频生成）
                detection_thumbnail=detection_thumbnail,
            )
            
            self.episode_step += 1
            
            # 检查目标到达
            if step_result['target_reached']:
                prev_idx = self.multi_target_mgr.current_target_index - 1
                if prev_idx < 0:
                    prev_idx = self.multi_target_mgr.num_targets - 1
                
                if not step_result['task_completed']:
                    # 中间目标到达 - 青色
                    print(f"\033[36m{'─'*50}\033[0m")
                    print(f"\033[1;36m✓ 到达目标 {prev_idx} (ArUco {step_result['target_id']})\033[0m")
                    new_id = self.multi_target_mgr.current_target_id
                    print(f"\033[1;33m→ 切换到目标 {self.multi_target_mgr.current_target_index} (ArUco {new_id})\033[0m")
                    print(f"\033[36m{'─'*50}\033[0m")
            
            # 检查任务完成
            if step_result['task_completed']:
                # 所有目标完成 - 绿色/洋红色
                print(f"\033[92m{'═'*50}\033[0m")
                print(f"\033[1;92m✓ 到达最终目标 (ArUco {step_result['target_id']})\033[0m")
                print(f"\033[1;95m🎉 所有目标完成！回合成功！\033[0m")
                print(f"\033[92m{'═'*50}\033[0m")
                self.end_episode(success=True)
                return
            
            # 检查超时
            if self.episode_step >= self.max_steps:
                print("⏰ 回合超时")
                self.end_episode(success=False)
                return
            
            # 计算总耗时
            step_time = (time.time() - step_start) * 1000
            
            # 定期状态输出（每10步输出一次）
            if self.episode_step % 10 == 0:
                # 障碍物状态
                if obstacle_dist < 0.32:
                    obs_status = "碰撞"
                elif obstacle_dist < 0.47:
                    obs_status = "危险"
                elif obstacle_dist < 0.77:
                    obs_status = "警告"
                else:
                    obs_status = "安全"
                
                # 检测状态符号
                detect_sym = "●" if step_result['target_detected'] else "○"
                
                if self.verbose:
                    # 详细模式：完整信息
                    status = self.multi_target_mgr.get_status_string()
                    target_info = "目标可见" if step_result['target_detected'] else "估计位置"
                    aruco_scale = self.perception.aruco.current_scale if self.perception.aruco else 1.0
                    print(
                        f"[{self.episode_step:3d}] {status} | "
                        f"目标:{goal_dist:.2f}m | 障碍:{obstacle_dist:.2f}m({obs_status}) | "
                        f"奖励:{reward:+.2f} | {target_info} | "
                        f"耗时:{step_time:.0f}ms(感知:{perception_time:.0f}ms) scale={aruco_scale}"
                    )
                else:
                    # 简洁模式：紧凑输出
                    tid = self.multi_target_mgr.current_target_id
                    tidx = self.multi_target_mgr.current_target_index + 1
                    total = self.multi_target_mgr.num_targets
                    print(
                        f"[{self.episode_step:3d}] T{tidx}/{total}(#{tid}) {detect_sym} "
                        f"目标:{goal_dist:.1f}m 障碍:{obstacle_dist:.1f}m({obs_status}) "
                        f"R:{reward:+.2f} {step_time:.0f}ms"
                    )
        
        except Exception as e:
            import traceback
            print(f"❌ collect_step 错误: {e}")
            print(traceback.format_exc())
    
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
        robot_half_width = 0.30  # 车身半宽（米）
        fov_h_rad = np.radians(87.0)  # D435i 水平 FOV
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
                
                # 根据距离选择颜色
                if target_d <= 0.5:
                    line_color = (0, 0, 255)  # 红色 - 危险
                elif target_d <= 1.0:
                    line_color = (0, 165, 255)  # 橙色 - 警告
                else:
                    line_color = (0, 255, 0)  # 绿色 - 安全
                
                cv2.line(vis_img, (x_left, best_y), (x_right, best_y), line_color, 2)
                cv2.putText(vis_img, f"{target_d}m", (x_right + 5, best_y + 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, line_color, 1)
        
        # 绘制中心线
        center_line_top = max(min_y_boundary, h // 2)
        cv2.line(vis_img, (center_x, center_line_top), (center_x, h - 5), (150, 150, 150), 1)
    
    def publish_visualization(self, rgb, depth, perception_result, step_result, 
                              goal_vec, goal_dist, reward, is_estimate):
        """
        发布可视化图像（含地面过滤图像）
        
        Returns:
            tuple: (detection_img, depth_vis_bgr) 用于视频录制
        """
        vis_img = rgb.copy()
        h, w = vis_img.shape[:2]
        
        # 绘制 3D 投影距离标注（基于深度）
        self._draw_robot_path_overlay(vis_img, perception_result.obstacle_info, depth)
        
        # 绘制 ArUco 检测
        if perception_result.all_aruco_detections:
            for det in perception_result.all_aruco_detections:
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
        
        # 绘制目标方向指示器
        center_x, center_y = w // 2, h - 50
        arrow_len = 40
        end_x = int(center_x + goal_vec[1] * arrow_len)  # Y is lateral
        end_y = int(center_y - goal_vec[0] * arrow_len)  # X is forward
        
        color = (255, 255, 0) if is_estimate else (0, 255, 255)
        cv2.arrowedLine(vis_img, (center_x, center_y), (end_x, end_y), color, 3)
        
        # 状态文本
        status = self.multi_target_mgr.get_status_string()
        cv2.putText(vis_img, status, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        dist_str = f"Dist: {goal_dist:.2f}m {'(est)' if is_estimate else ''}"
        cv2.putText(vis_img, dist_str, (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        reward_str = f"Reward: {reward:.2f}"
        cv2.putText(vis_img, reward_str, (10, 90),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        step_str = f"Step: {self.episode_step}/{self.max_steps}"
        cv2.putText(vis_img, step_str, (10, 120),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # 发布检测图像
        try:
            msg = self.cv_bridge.cv2_to_imgmsg(vis_img, "rgb8")
            self.pub_detection_image.publish(msg)
        except Exception as e:
            self.get_logger().warn(f"可视化发布错误: {e}")
        
        # 【优化】深度梯度可视化改为回合结束后离线生成，运行时不再实时生成
        # 这样可以节省约 60ms/帧，显著提高运行时频率
        
        return vis_img
    
    def publish_preview(self):
        """暂停时发布预览图像，显示 ArUco 检测结果"""
        with self._data_lock:
            if self._current_rgb is None:
                return
            rgb = self._current_rgb.copy()
            depth = self._current_depth.copy() if self._current_depth is not None else None
        
        if depth is None:
            return
        
        # 运行感知
        try:
            perception_result = self.perception.process(rgb, depth)
        except Exception as e:
            self.get_logger().warn(f"预览感知错误: {e}")
            return
        
        vis_img = rgb.copy()
        h, w = vis_img.shape[:2]
        
        # 绘制 3D 投影距离标注（基于深度）
        self._draw_robot_path_overlay(vis_img, perception_result.obstacle_info, depth)
        
        # 绘制 ArUco 检测
        if perception_result.all_aruco_detections:
            for det in perception_result.all_aruco_detections:
                corners = det.corners
                if corners is not None:
                    pts = corners.reshape(-1, 2).astype(int)
                    
                    # 目标用绿色，其他用黄色
                    is_target = det.marker_id in self.config.task.target_aruco_ids
                    color = (0, 255, 0) if is_target else (0, 255, 255)
                    cv2.polylines(vis_img, [pts], True, color, 2)
                    
                    cx, cy = pts.mean(axis=0).astype(int)
                    label = f"ID:{det.marker_id} {det.distance:.1f}m"
                    cv2.putText(vis_img, label, (cx-30, cy-10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        # 状态文本
        cv2.putText(vis_img, "PREVIEW - Press S to start", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        target_str = f"Targets: {list(self.config.task.target_aruco_ids)}"
        cv2.putText(vis_img, target_str, (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        detected_ids = [d.marker_id for d in perception_result.all_aruco_detections]
        detect_str = f"Detected: {detected_ids}" if detected_ids else "Detected: None"
        cv2.putText(vis_img, detect_str, (10, 90),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        # 发布检测图像
        try:
            msg = self.cv_bridge.cv2_to_imgmsg(vis_img, "rgb8")
            self.pub_detection_image.publish(msg)
        except Exception:
            pass
        
        # 【优化】预览模式下不生成深度梯度可视化（太耗时）
        # 如果需要查看深度梯度图，可以取消下面的注释
        # try:
        #     if depth is not None:
        #         gradient_vis_img = self.perception.depth_processor.visualize_gradient_detection(
        #             depth, perception_result.obstacle_info
        #         )
        #         gradient_vis_rgb = cv2.cvtColor(gradient_vis_img, cv2.COLOR_BGR2RGB)
        #         msg = self.cv_bridge.cv2_to_imgmsg(gradient_vis_rgb, "rgb8")
        #         self.pub_obstacle_detection_image.publish(msg)
        # except Exception:
        #     pass
    
    def run(self):
        """主循环"""
        if not self.wait_for_connection():
            return
        
        # 初始化感知系统（重要！）
        self.perception.initialize()
        
        print("\n准备就绪！按 S 开始收集数据...")
        
        # 使用简单的时间控制，避免 rate.sleep() 的问题
        loop_period = 1.0 / self.config.robot.control_freq
        
        while self._running and rclpy.ok():
            loop_start = time.time()
            
            # 处理 ROS 回调
            try:
                rclpy.spin_once(self, timeout_sec=0.01)
            except Exception:
                break
            
            if not self._running:
                break
            
            if self._paused:
                # 暂停时仍然发布预览图像，方便用户查看检测结果
                self.publish_preview()
                time.sleep(0.05)  # 暂停时降低 CPU 占用
                continue
            
            if not self.is_collecting:
                self.start_episode()
            
            self.collect_step()
            
            # 简单的时间控制
            elapsed = time.time() - loop_start
            if elapsed < loop_period:
                time.sleep(loop_period - elapsed)
        
        # 清理
        if self.is_collecting:
            self.end_episode(success=False)
        
        # 确保视频录制器被释放
        self._stop_video_recording()
        
        # 等待所有资产生成线程完成
        if self._asset_threads:
            print("等待视频/GIF 生成完成...")
            for t in self._asset_threads:
                t.join(timeout=60)  # 最多等待 60 秒
            print("✓ 资产生成完成")
        
        print("数据收集完成")
        print(f"数据保存在: {self.save_dir}")
        print(f"  - 数据文件: {self.save_dir}/data/")
        print(f"  - 视频文件: {self.save_dir}/videos/")
        print(f"  - GIF预览: {self.save_dir}/gif/")
    
    def start_collection(self):
        """开始收集"""
        self._paused = False
        print("▶ 开始收集")
    
    def pause_collection(self):
        """暂停收集"""
        self._paused = True
        print("⏸ 暂停收集")
    
    def next_episode(self):
        """结束当前回合，开始新回合"""
        if self.is_collecting:
            self.end_episode(success=False)
        self._paused = False


def main(args=None):
    """主入口"""
    rclpy.init(args=args)
    
    # 解析配置文件参数
    import argparse
    parser = argparse.ArgumentParser(description='多目标导航数据收集')
    parser.add_argument('--config', type=str, default=None,
                       help='配置文件路径')
    parser.add_argument('--save-dir', type=str, default=None,
                       help='数据保存目录')
    parser.add_argument('--verbose', '-v', action='store_true',
                       help='详细模式：显示更多调试信息')
    
    # 过滤 ROS 参数
    filtered_args = []
    i = 0
    while i < len(sys.argv):
        arg = sys.argv[i]
        if arg.startswith('--ros-args') or arg.startswith('-r') or arg.startswith('__'):
            # 跳过 ROS 参数
            i += 1
            while i < len(sys.argv) and not sys.argv[i].startswith('--'):
                i += 1
        else:
            if arg != sys.argv[0]:  # 跳过脚本名
                filtered_args.append(arg)
            i += 1
    
    parsed_args, _ = parser.parse_known_args(filtered_args)
    
    # 加载配置
    config_path = parsed_args.config
    if config_path is None:
        # 默认使用多目标配置
        config_path = str(PROJECT_ROOT / "configs" / "multi_target_navigation.yaml")
    
    config = load_shared_config(config_path)
    
    # 命令行指定的 save_dir 覆盖配置文件
    if parsed_args.save_dir:
        config.collect.save_dir = parsed_args.save_dir
    
    # 创建节点
    node = MultiTargetCollectNode(config, verbose=parsed_args.verbose)
    
    # 键盘控制线程
    def keyboard_thread():
        import sys
        import termios
        import tty
        
        old_settings = termios.tcgetattr(sys.stdin)
        try:
            tty.setcbreak(sys.stdin.fileno())
            while node._running:
                if sys.stdin in select.select([sys.stdin], [], [], 0.1)[0]:
                    key = sys.stdin.read(1).lower()
                    if key == 's':
                        node.start_collection()
                    elif key == 'p':
                        node.pause_collection()
                    elif key == 'n':
                        node.next_episode()
                    elif key == 'q':
                        node._running = False
        except Exception:
            pass
        finally:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_settings)
    
    import select
    kb_thread = threading.Thread(target=keyboard_thread, daemon=True)
    kb_thread.start()
    
    try:
        node.run()
    except KeyboardInterrupt:
        node._running = False
    except Exception as e:
        print(f"错误: {e}")
    finally:
        print("\n正在清理...")
        try:
            node.destroy_node()
        except:
            pass
        try:
            rclpy.shutdown()
        except:
            pass
        print("清理完成")


if __name__ == '__main__':
    main()
