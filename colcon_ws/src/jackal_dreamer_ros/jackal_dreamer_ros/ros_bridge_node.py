#!/usr/bin/env python3
"""
ROS2 桥接节点

负责：
1. 订阅 ROS2 话题（RGB、深度、里程计）
2. 运行感知系统（YOLO + 深度处理）
3. 通过 ZeroMQ 发送观测到 JAX 推理进程
4. 接收 JAX 推理进程的动作并发布到 ROS2
"""

import sys
import time
import threading
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from cv_bridge import CvBridge
import cv2

from geometry_msgs.msg import Twist
from sensor_msgs.msg import Image
from nav_msgs.msg import Odometry

import zmq

# 添加共享模块路径
sys.path.insert(0, str(__file__).replace('/colcon_ws/src/jackal_dreamer_ros/jackal_dreamer_ros/ros_bridge_node.py', ''))

from shared.protocol import (
    ObservationMessage, ActionMessage, ControlMessage,
    MSG_OBSERVATION, MSG_ACTION, MSG_CONTROL,
    pack_message, unpack_message
)
from shared.config import SharedConfig, load_shared_config

from jackal_dreamer_ros.perception import PerceptionSystem


class ROSBridgeNode(Node):
    """
    ROS2 桥接节点
    
    连接 ROS2 系统和 JAX 推理进程。
    """
    
    def __init__(self, config: SharedConfig):
        super().__init__('ros_bridge_node')
        
        self.config = config
        self.cv_bridge = CvBridge()
        
        # 数据缓存
        self._data_lock = threading.Lock()
        self._current_rgb = np.zeros((480, 640, 3), dtype=np.uint8)
        self._current_depth = np.zeros((480, 640), dtype=np.float32)
        self._current_position = np.zeros(3, dtype=np.float32)
        self._current_velocity = np.zeros(2, dtype=np.float32)
        
        self._rgb_received = False
        self._depth_received = False
        self._odom_received = False
        
        # QoS 配置
        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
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
        
        # ROS2 发布
        self.pub_cmd = self.create_publisher(Twist, robot.topic_cmd_vel, 10)
        self.pub_detection_image = self.create_publisher(
            Image, f'/{robot.namespace}/detection_image', 10)
        
        # 感知系统（含地面过滤）
        perception_cfg = config.perception
        self.perception = PerceptionSystem(
            yolo_model=perception_cfg.yolo_model,
            target_classes=list(perception_cfg.target_classes) if perception_cfg.target_classes else None,
            confidence_threshold=perception_cfg.confidence_threshold,
            yolo_device=perception_cfg.yolo_device,
            min_safe_distance=config.reward.min_safe_distance,
            collision_distance=config.reward.collision_distance,
            max_range=perception_cfg.max_depth_range,
            enable_yolo=perception_cfg.enable_yolo,
            enable_aruco=perception_cfg.enable_aruco,
            aruco_dictionary=perception_cfg.aruco_dictionary,
            aruco_target_ids=list(perception_cfg.aruco_target_ids) if perception_cfg.aruco_target_ids else None,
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
        
        # ArUco 检测到的目标位置（全局坐标系）
        self.aruco_goal_global = None
        self.aruco_last_seen_step = -1
        
        # 目标信息
        self.goal_position = np.array(config.task.goal_position, dtype=np.float32)
        
        # 回合状态
        self.episode_step = 0
        self.is_first = True
        
        # 缓存用于可视化
        self._last_perception_result = None
        self._last_goal_dist = 0.0
        self._last_goal_vec_norm = np.zeros(2, dtype=np.float32)
        self._last_rgb = None
        
        # ZeroMQ 上下文
        self.zmq_context = zmq.Context()
        self._zmq_initialized = False
        
        self.get_logger().info("ROS Bridge Node 初始化完成")
        self.get_logger().info(f"  RGB 话题: {robot.topic_image}")
        self.get_logger().info(f"  深度话题: {robot.topic_depth}")
        self.get_logger().info(f"  里程计话题: {robot.topic_odom}")
        self.get_logger().info(f"  控制话题: {robot.topic_cmd_vel}")
    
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
    
    def init_zmq(self):
        """初始化 ZeroMQ 连接"""
        if self._zmq_initialized:
            return
        
        zmq_cfg = self.config.zmq
        
        # 观测推送 (PUSH)
        self.obs_socket = self.zmq_context.socket(zmq.PUSH)
        self.obs_socket.bind(f"tcp://*:{zmq_cfg.obs_port}")
        
        # 动作接收 (PULL)
        self.action_socket = self.zmq_context.socket(zmq.PULL)
        self.action_socket.bind(f"tcp://*:{zmq_cfg.action_port}")
        self.action_socket.setsockopt(zmq.RCVTIMEO, zmq_cfg.timeout_ms)
        
        # 控制通道 (PUB/SUB)
        self.control_pub = self.zmq_context.socket(zmq.PUB)
        self.control_pub.bind(f"tcp://*:{zmq_cfg.control_port}")
        
        self._zmq_initialized = True
        self.get_logger().info(f"ZeroMQ 绑定完成:")
        self.get_logger().info(f"  观测端口: {zmq_cfg.obs_port}")
        self.get_logger().info(f"  动作端口: {zmq_cfg.action_port}")
        self.get_logger().info(f"  控制端口: {zmq_cfg.control_port}")
    
    def get_observation(self) -> ObservationMessage:
        """获取当前观测"""
        with self._data_lock:
            rgb = self._current_rgb.copy()
            depth = self._current_depth.copy()
            position = self._current_position.copy()
            velocity = self._current_velocity.copy()
        
        # 运行感知（包含 YOLO 和 ArUco 检测）
        result = self.perception.process(rgb, depth)
        
        pos_2d = position[:2]
        yaw = position[2]  # 机器人朝向
        
        # 根据检测结果决定目标信息来源
        if result.target_detected and result.target_distance > 0:
            # ArUco 或 YOLO 检测到目标，使用视觉测量的距离
            goal_dist = result.target_distance
            
            # 使用 heading_to_target 直接作为机器人坐标系下的目标方向
            # heading_to_target: -1 = 左边, 0 = 中心, +1 = 右边
            # 转换为目标向量: [前方距离, 左右偏移]
            heading = result.heading_to_target
            # 简化：假设目标在相机视野内，前方分量为正
            goal_vec_norm = np.array([
                np.sqrt(1 - heading**2),  # x: 前方分量
                -heading  # y: 左侧为正，右侧为负（heading 右正左负，所以取反）
            ], dtype=np.float32)
            
            # 更新 ArUco 检测到的全局目标位置（用于目标暂时不可见时）
            cos_yaw, sin_yaw = np.cos(yaw), np.sin(yaw)
            # 机器人坐标系 -> 全局坐标系
            goal_offset_x = goal_dist * goal_vec_norm[0]
            goal_offset_y = goal_dist * goal_vec_norm[1]
            global_x = pos_2d[0] + cos_yaw * goal_offset_x - sin_yaw * goal_offset_y
            global_y = pos_2d[1] + sin_yaw * goal_offset_x + cos_yaw * goal_offset_y
            self.aruco_goal_global = np.array([global_x, global_y], dtype=np.float32)
            self.aruco_last_seen_step = self.episode_step
            
        elif self.aruco_goal_global is not None:
            # 目标未检测到，但之前检测到过，使用里程计维持估计
            goal_vec_global = self.aruco_goal_global - pos_2d
            goal_dist = np.linalg.norm(goal_vec_global)
        
            if goal_dist > 0.01:
                cos_yaw, sin_yaw = np.cos(yaw), np.sin(yaw)
                goal_vec_robot_x = cos_yaw * goal_vec_global[0] + sin_yaw * goal_vec_global[1]
                goal_vec_robot_y = -sin_yaw * goal_vec_global[0] + cos_yaw * goal_vec_global[1]
                goal_vec_robot = np.array([goal_vec_robot_x, goal_vec_robot_y], dtype=np.float32)
                goal_vec_norm = goal_vec_robot / np.linalg.norm(goal_vec_robot)
            else:
                goal_vec_norm = np.zeros(2, dtype=np.float32)
        else:
            # 从未检测到目标，使用配置的固定目标位置
            goal_vec_global = self.goal_position - pos_2d
            goal_dist = np.linalg.norm(goal_vec_global)
            
            if goal_dist > 0.01:
                cos_yaw, sin_yaw = np.cos(yaw), np.sin(yaw)
                goal_vec_robot_x = cos_yaw * goal_vec_global[0] + sin_yaw * goal_vec_global[1]
                goal_vec_robot_y = -sin_yaw * goal_vec_global[0] + cos_yaw * goal_vec_global[1]
                goal_vec_robot = np.array([goal_vec_robot_x, goal_vec_robot_y], dtype=np.float32)
                goal_vec_norm = goal_vec_robot / np.linalg.norm(goal_vec_robot)
        else:
            goal_vec_norm = np.zeros(2, dtype=np.float32)
        
        # 归一化目标距离（与训练数据保持一致）
        max_dist = 10.0  # 与 data_collect_node.py 保持一致
        goal_dist_norm = min(goal_dist / max_dist, 1.0)
        
        # 目标方向向量（归一化到 [-1, 1]）
        goal_vec_norm = goal_vec_norm
        
        # 缓存
        self._last_goal_dist = goal_dist
        self._last_goal_vec = goal_vec_norm
        self._last_rgb = rgb

        extra = {}
        try:
            obstacle_dist = float(getattr(result.obstacle_info, 'min_distance', 10.0))
            left_d = float(getattr(result.obstacle_info, 'left_distance', obstacle_dist))
            center_d = float(getattr(result.obstacle_info, 'center_distance', obstacle_dist))
            right_d = float(getattr(result.obstacle_info, 'right_distance', obstacle_dist))
            extra['obstacle'] = [left_d, center_d, right_d]
        except Exception:
            pass
        
        # 构建观测消息（使用归一化距离）
        obs = ObservationMessage(
            timestamp=time.time(),
            rgb_image=rgb,
            depth_image=depth,
            goal_distance=goal_dist_norm,
            goal_vector=goal_vec_norm,
            heading_to_target=result.heading_to_target,
            target_detected=result.target_detected,
            min_obstacle_distance=getattr(result.obstacle_info, 'min_distance', 10.0),
            collision_risk=result.collision_risk,
            position=position,
            velocity=velocity,
            is_first=self.is_first,
            episode_step=self.episode_step,
            extra=extra,
        )
        
        self.is_first = False
        self.episode_step += 1
        
        return obs
    
    def send_observation(self, obs: ObservationMessage):
        """发送观测到 JAX 进程"""
        data = pack_message(MSG_OBSERVATION, obs.to_bytes())
        self.obs_socket.send(data)
    
    def receive_action(self) -> ActionMessage:
        """接收 JAX 进程的动作"""
        try:
            data = self.action_socket.recv()
            action = unpack_message(data)
            return action
        except zmq.Again:
            # 超时，返回默认停止动作
            self.get_logger().warn("动作接收超时，发送停止命令")
            return ActionMessage(
                timestamp=time.time(),
                linear_vel=0.0,
                angular_vel=0.0,
            )
        except Exception as e:
            self.get_logger().error(f"动作接收错误: {e}")
            return ActionMessage(
                timestamp=time.time(),
                linear_vel=0.0,
                angular_vel=0.0,
            )
    
    def send_command(self, linear: float, angular: float):
        """发送速度命令"""
        twist = Twist()
        twist.linear.x = float(np.clip(
            linear, 
            -self.config.robot.max_linear_vel, 
            self.config.robot.max_linear_vel
        ))
        twist.angular.z = float(np.clip(
            angular, 
            -self.config.robot.max_angular_vel, 
            self.config.robot.max_angular_vel
        ))
        self.pub_cmd.publish(twist)
    
    def publish_detection_image(self, rgb: np.ndarray, result, goal_dist: float, 
                                   goal_vec_norm: np.ndarray, action_linear: float = 0.0, 
                                   action_angular: float = 0.0):
        """发布带检测标注的图像"""
        try:
            vis_img = rgb.copy()
            
            # 1. 显示目标检测状态
            if result.target_detected:
                dist_text = f"Target: {result.target_distance:.2f}m"
                cv2.putText(vis_img, dist_text, (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            else:
                cv2.putText(vis_img, "Target: Not detected", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            # 2. 显示目标方向和距离（模型输入）
            angle_deg = np.arctan2(goal_vec_norm[1], goal_vec_norm[0]) * 180 / np.pi
            goal_text = f"Goal: {goal_dist:.2f}m @ {angle_deg:+.1f}deg"
            cv2.putText(vis_img, goal_text, (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            
            # 3. 显示动作
            action_text = f"Action: [{action_linear:+.3f}, {action_angular:+.3f}]"
            cv2.putText(vis_img, action_text, (10, 90),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # 4. 画 YOLO 检测框（绿色）
            if hasattr(result, 'all_detections') and result.all_detections:
                for det in result.all_detections:
                    x1, y1, x2, y2 = [int(v) for v in det.bbox]
                    cv2.rectangle(vis_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cx, cy = det.center
                    cv2.circle(vis_img, (cx, cy), 5, (255, 0, 0), -1)
                    label = f"{det.class_name}: {det.confidence:.2f}"
                    cv2.putText(vis_img, label, (x1, y1 - 10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            # 5. 画 ArUco 检测框（青色）
            if hasattr(result, 'all_aruco_detections') and result.all_aruco_detections:
                for aruco_det in result.all_aruco_detections:
                    # 画边框
                    corners = aruco_det.corners.astype(np.int32)
                    cv2.polylines(vis_img, [corners.reshape((-1, 1, 2))], True, (0, 255, 255), 2)
                    
                    # 画中心点和十字
                    cx, cy = aruco_det.center
                    cv2.circle(vis_img, (cx, cy), 8, (255, 0, 0), -1)
                    cross_size = 15
                    cv2.line(vis_img, (cx - cross_size, cy), (cx + cross_size, cy), (255, 255, 0), 2)
                    cv2.line(vis_img, (cx, cy - cross_size), (cx, cy + cross_size), (255, 255, 0), 2)
                    
                    # 标签
                    x1, y1, x2, y2 = aruco_det.bbox
                    if aruco_det.distance > 0:
                        label = f"ArUco ID:{aruco_det.marker_id} {aruco_det.distance:.2f}m"
                    else:
                        label = f"ArUco ID:{aruco_det.marker_id}"
                    cv2.putText(vis_img, label, (x1, y1 - 10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            
            # 6. 显示检测来源
            if hasattr(result, 'detection_source') and result.detection_source != "none":
                source_text = f"Source: {result.detection_source.upper()}"
                cv2.putText(vis_img, source_text, (10, 120),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # 发布图像
            img_msg = self.cv_bridge.cv2_to_imgmsg(vis_img, "rgb8")
            img_msg.header.stamp = self.get_clock().now().to_msg()
            img_msg.header.frame_id = "camera_0_link"
            self.pub_detection_image.publish(img_msg)
            
        except Exception as e:
            self.get_logger().error(f"发布检测图像失败: {e}")
    
    def stop(self):
        """停止机器人"""
        try:
            self.pub_cmd.publish(Twist())
        except Exception:
            pass  # ROS2 上下文可能已关闭，忽略错误
    
    def reset_episode(self):
        """重置回合状态"""
        self.episode_step = 0
        self.is_first = True
    
    def cleanup(self):
        """清理资源"""
        self.stop()
        
        if self._zmq_initialized:
            self.obs_socket.close()
            self.action_socket.close()
            self.control_pub.close()
            self.zmq_context.term()


def main(args=None):
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description='ROS2 Bridge Node')
    parser.add_argument('--config', type=str, default=None,
                       help='配置文件路径')
    parser.add_argument('--mode', type=str, default='deploy',
                       choices=['deploy', 'collect'],
                       help='运行模式')
    
    # 解析 ROS 参数
    parsed_args, remaining = parser.parse_known_args()
    
    rclpy.init(args=remaining)
    
    # 加载配置
    config = load_shared_config(parsed_args.config)
    
    # 创建节点
    node = ROSBridgeNode(config)
    
    try:
        # 等待连接
        print("等待传感器连接...")
        if not node.wait_for_connection(timeout=30.0):
            print("❌ 传感器连接超时")
            return
        print("✓ 传感器连接成功")
        
        # 初始化感知系统
        node.perception.initialize()
        
        # 初始化 ZeroMQ
        node.init_zmq()
        print("✓ ZeroMQ 初始化完成")
        
        print("\n开始运行桥接循环...")
        print("等待 JAX 推理进程连接...")
        
        # 主循环
        loop_period = 1.0 / config.robot.control_freq  # 循环周期
        step_count = 0
        
        print(f"[ROS2] 控制频率: {config.robot.control_freq}Hz, 周期: {loop_period*1000:.1f}ms")
        
        while rclpy.ok():
            loop_start = time.time()
            
            try:
                # 处理 ROS2 回调（获取最新传感器数据）
                rclpy.spin_once(node, timeout_sec=0.01)
                
            # 获取观测
            obs = node.get_observation()
            
            # 发送观测
            node.send_observation(obs)
                
                step_count += 1
            
            # 接收动作
            action = node.receive_action()
            
            # 执行动作
            node.send_command(action.linear_vel, action.angular_vel)
            
                # 发布检测可视化图像（每帧都发布，供 RViz 显示）
                if node._last_perception_result is not None and node._last_rgb is not None:
                    node.publish_detection_image(
                        node._last_rgb,
                        node._last_perception_result,
                        node._last_goal_dist,
                        node._last_goal_vec_norm,
                        action.linear_vel,
                        action.angular_vel
                    )
                
                # 每 50 步打印一次（仅当有动作时）
                if step_count % 50 == 0 and (abs(action.linear_vel) > 0.001 or abs(action.angular_vel) > 0.001):
                    print(f"[ROS2] 步数: {step_count} | 动作: [{action.linear_vel:+.3f}, {action.angular_vel:+.3f}]")
                
            except Exception as e:
                print(f"[ROS2] 循环错误: {e}")
                import traceback
                traceback.print_exc()
                node.stop()
            
            # 简单的频率控制
            elapsed = time.time() - loop_start
            sleep_time = loop_period - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)
    
    except KeyboardInterrupt:
        print("\n收到中断信号，停止...")
    finally:
        try:
            node.cleanup()
            node.destroy_node()
            rclpy.shutdown()
        except Exception:
            pass  # 忽略已关闭的错误


if __name__ == '__main__':
    main()
