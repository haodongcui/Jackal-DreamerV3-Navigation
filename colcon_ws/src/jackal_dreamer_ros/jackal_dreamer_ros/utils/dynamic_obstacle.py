#!/usr/bin/env python3
"""
动态障碍物处理模块

处理动态障碍物（如行人）的检测、跟踪和避障奖励计算。
"""

import numpy as np
from typing import List, Dict, Tuple, Optional, Any
from dataclasses import dataclass
from collections import deque


@dataclass
class PersonDetection:
    """行人检测结果"""
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    center: Tuple[int, int]          # 中心像素坐标
    distance: float                   # 深度距离 (m)
    confidence: float                 # 检测置信度
    velocity_estimate: Optional[np.ndarray] = None  # 估计的运动速度 [vx, vy]


class DynamicObstacleTracker:
    """
    动态障碍物跟踪器
    
    跟踪检测到的行人，估计其运动方向和速度。
    """
    
    def __init__(self, history_length: int = 5, max_track_distance: float = 0.5):
        """
        Args:
            history_length: 保留的历史帧数
            max_track_distance: 最大跟踪关联距离 (m)
        """
        self.history_length = history_length
        self.max_track_distance = max_track_distance
        
        # 跟踪历史: {track_id: deque of (timestamp, position)}
        self._tracks: Dict[int, deque] = {}
        self._next_track_id = 0
        self._last_detections: List[PersonDetection] = []
    
    def update(
        self,
        detections: List[Dict[str, Any]],
        depth_image: np.ndarray,
        timestamp: float,
    ) -> List[PersonDetection]:
        """
        更新跟踪器
        
        Args:
            detections: YOLO 检测结果列表，每个包含 bbox, center, class_name 等
            depth_image: 深度图像
            timestamp: 当前时间戳
        
        Returns:
            处理后的行人检测列表
        """
        person_detections = []
        
        for det in detections:
            # 只处理行人类别
            if det.get('class_name', '').lower() != 'person':
                continue
            
            # 获取深度
            cx, cy = det['center']
            h, w = depth_image.shape[:2]
            
            # 在中心点周围取深度（更稳定）
            region_size = 10
            x1 = max(0, cx - region_size)
            x2 = min(w, cx + region_size)
            y1 = max(0, cy - region_size)
            y2 = min(h, cy + region_size)
            
            depth_region = depth_image[y1:y2, x1:x2]
            valid_depths = depth_region[(depth_region > 0.1) & (depth_region < 10.0)]
            
            if len(valid_depths) > 0:
                distance = np.median(valid_depths)
            else:
                distance = -1.0  # 无效深度
            
            person = PersonDetection(
                bbox=det['bbox'],
                center=(cx, cy),
                distance=distance,
                confidence=det.get('confidence', 0.5),
            )
            
            person_detections.append(person)
        
        # 估计运动速度（简单的帧间差分）
        self._estimate_velocities(person_detections, timestamp)
        
        self._last_detections = person_detections
        return person_detections
    
    def _estimate_velocities(
        self,
        current_detections: List[PersonDetection],
        timestamp: float,
    ):
        """
        估计行人运动速度
        
        简单实现：基于连续帧的位置变化
        """
        # 简化版本：暂时不做复杂跟踪
        # 未来可以添加卡尔曼滤波或 SORT 跟踪
        pass
    
    def get_nearest_person_distance(self) -> float:
        """获取最近行人的距离"""
        if not self._last_detections:
            return float('inf')
        
        valid_distances = [p.distance for p in self._last_detections if p.distance > 0]
        if valid_distances:
            return min(valid_distances)
        return float('inf')
    
    def get_person_in_path(
        self,
        robot_heading: float,
        fov_angle: float = 0.5,
    ) -> Optional[PersonDetection]:
        """
        获取在机器人前进路径上的行人
        
        Args:
            robot_heading: 机器人朝向 (图像中心 = 0)
            fov_angle: 视野角度范围 (rad)
        
        Returns:
            在路径上的最近行人，或 None
        """
        if not self._last_detections:
            return None
        
        path_persons = []
        for person in self._last_detections:
            if person.distance <= 0:
                continue
            
            # 计算行人相对于图像中心的角度
            # 假设图像宽度 640，FOV 约 60 度
            cx = person.center[0]
            image_width = 640  # 假设值
            relative_angle = (cx - image_width / 2) / (image_width / 2) * 0.5
            
            # 检查是否在前进路径上
            if abs(relative_angle - robot_heading) < fov_angle:
                path_persons.append(person)
        
        if path_persons:
            # 返回最近的
            return min(path_persons, key=lambda p: p.distance)
        return None


def compute_person_avoidance_reward(
    person_detections: List[PersonDetection],
    min_obstacle_distance: float,
    reward_config: Any,
) -> Tuple[float, Dict[str, float]]:
    """
    计算行人避障相关的奖励
    
    Args:
        person_detections: 检测到的行人列表
        min_obstacle_distance: 最近静态障碍物距离
        reward_config: 奖励配置
    
    Returns:
        (total_reward, breakdown): 总奖励和分项
    """
    reward = 0.0
    breakdown = {}
    cfg = reward_config
    
    if not person_detections:
        # 没有检测到行人，无额外惩罚
        return 0.0, {}
    
    # 获取最近行人距离
    valid_distances = [p.distance for p in person_detections if p.distance > 0]
    if not valid_distances:
        return 0.0, {}
    
    nearest_person_dist = min(valid_distances)
    
    # 1. 检测到行人 - 鼓励谨慎（轻微负奖励，促使减速）
    if hasattr(cfg, 'person_detected_caution'):
        reward -= cfg.person_detected_caution
        breakdown['person_caution'] = -cfg.person_detected_caution
    
    # 2. 行人距离惩罚（比静态障碍物更重）
    person_safe_dist = getattr(cfg, 'person_safe_distance', 1.2)
    person_penalty_scale = getattr(cfg, 'person_penalty_scale', 5.0)
    
    if nearest_person_dist < person_safe_dist:
        # 二次惩罚
        danger = 1.0 - (nearest_person_dist / person_safe_dist)
        person_penalty = person_penalty_scale * (danger ** 2)
        reward -= person_penalty
        breakdown['person_proximity'] = -person_penalty
    
    # 3. 与行人碰撞惩罚（极重）
    person_collision_dist = getattr(cfg, 'collision_distance', 0.3) + 0.2  # 比静态障碍物更保守
    person_collision_penalty = getattr(cfg, 'person_collision_penalty', 100.0)
    
    if nearest_person_dist < person_collision_dist:
        reward -= person_collision_penalty
        breakdown['person_collision'] = -person_collision_penalty
    
    return reward, breakdown


def should_emergency_stop(
    person_detections: List[PersonDetection],
    min_obstacle_distance: float,
    emergency_distance: float = 0.5,
    person_emergency_distance: float = 0.8,
) -> Tuple[bool, str]:
    """
    判断是否需要紧急停车
    
    Args:
        person_detections: 检测到的行人列表
        min_obstacle_distance: 最近障碍物距离
        emergency_distance: 静态障碍物紧急停车距离
        person_emergency_distance: 行人紧急停车距离
    
    Returns:
        (should_stop, reason): 是否停车和原因
    """
    # 静态障碍物紧急停车
    if min_obstacle_distance < emergency_distance:
        return True, f"静态障碍物过近: {min_obstacle_distance:.2f}m"
    
    # 行人紧急停车（距离更远就停）
    if person_detections:
        valid_distances = [p.distance for p in person_detections if p.distance > 0]
        if valid_distances:
            nearest_person = min(valid_distances)
            if nearest_person < person_emergency_distance:
                return True, f"行人过近: {nearest_person:.2f}m"
    
    return False, ""


class SafetyMonitor:
    """
    安全监控器
    
    在推理时监控安全状态，必要时覆盖模型输出。
    """
    
    def __init__(
        self,
        emergency_stop_distance: float = 0.4,
        person_stop_distance: float = 0.7,
        max_speed_near_person: float = 0.1,
        person_detection_distance: float = 2.0,
    ):
        """
        Args:
            emergency_stop_distance: 紧急停车距离
            person_stop_distance: 检测到行人时的停车距离
            max_speed_near_person: 靠近行人时的最大速度
            person_detection_distance: 检测到行人时的注意距离
        """
        self.emergency_stop_distance = emergency_stop_distance
        self.person_stop_distance = person_stop_distance
        self.max_speed_near_person = max_speed_near_person
        self.person_detection_distance = person_detection_distance
    
    def filter_action(
        self,
        linear_vel: float,
        angular_vel: float,
        min_obstacle_distance: float,
        person_detections: List[PersonDetection],
    ) -> Tuple[float, float, str]:
        """
        过滤/修正模型输出的动作
        
        确保安全性，必要时覆盖模型决策。
        
        Args:
            linear_vel: 模型输出的线速度
            angular_vel: 模型输出的角速度
            min_obstacle_distance: 最近障碍物距离
            person_detections: 检测到的行人
        
        Returns:
            (filtered_linear, filtered_angular, status):
            过滤后的速度和状态说明
        """
        status = "normal"
        
        # 获取最近行人距离
        nearest_person = float('inf')
        if person_detections:
            valid = [p.distance for p in person_detections if p.distance > 0]
            if valid:
                nearest_person = min(valid)
        
        # 1. 紧急停车检查
        if min_obstacle_distance < self.emergency_stop_distance:
            return 0.0, 0.0, "emergency_stop_obstacle"
        
        if nearest_person < self.person_stop_distance:
            return 0.0, 0.0, "emergency_stop_person"
        
        # 2. 靠近行人时限速
        if nearest_person < self.person_detection_distance:
            # 限制前进速度
            if linear_vel > self.max_speed_near_person:
                linear_vel = self.max_speed_near_person
                status = "speed_limited_person"
        
        # 3. 靠近障碍物时限速
        if min_obstacle_distance < 0.8:
            max_speed = min_obstacle_distance * 0.3  # 线性减速
            if linear_vel > max_speed:
                linear_vel = max_speed
                status = "speed_limited_obstacle" if status == "normal" else status
        
        # 4. 不允许向障碍物方向前进
        if min_obstacle_distance < 0.5 and linear_vel > 0:
            linear_vel = 0.0
            status = "blocked_obstacle"
        
        return linear_vel, angular_vel, status
