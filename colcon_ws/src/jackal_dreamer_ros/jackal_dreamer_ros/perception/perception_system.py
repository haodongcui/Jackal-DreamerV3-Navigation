#!/usr/bin/env python3
"""
统一感知系统

整合 YOLO 目标检测、ArUco 标记检测和深度处理，提供完整的感知功能。
支持 YOLO + ArUco 混合检测模式。
"""

import numpy as np
import time
from dataclasses import dataclass, field
from typing import Optional, Tuple, List

from .yolo_detector import YOLODetector, Detection
from .depth_processor import DepthProcessor, ObstacleInfo


@dataclass
class PerceptionResult:
    """感知结果"""
    # 目标检测
    target_detected: bool
    target_distance: float
    target_center: Tuple[int, int]
    target_bbox: Optional[Tuple[int, int, int, int]]
    target_confidence: float
    
    # 障碍物信息
    obstacle_info: ObstacleInfo
    
    # 计算奖励用的信息
    heading_to_target: float
    collision_risk: bool
    
    # 调试信息
    all_detections: List[Detection]  # YOLO 检测结果
    all_aruco_detections: List = field(default_factory=list)  # ArUco 检测结果
    
    # 检测来源
    detection_source: str = "none"  # "yolo", "aruco", "none"

    timing: dict = field(default_factory=dict)


class PerceptionSystem:
    """
    统一感知系统
    
    整合 YOLO、ArUco 和深度处理，用于：
    - 检测目标点（YOLO 或 ArUco）
    - 获取目标距离（使用深度图）
    - 检测障碍物（使用深度图）
    - 计算朝向偏差
    
    检测优先级：YOLO > ArUco（可配置）
    """
    
    def __init__(
        self,
        yolo_model: str = "yolov8n.pt",
        target_classes: Optional[List[str]] = None,
        confidence_threshold: float = 0.5,
        yolo_device: str = "auto",
        min_safe_distance: float = 0.5,
        collision_distance: float = 0.3,
        max_range: float = 10.0,
        enable_yolo: bool = True,
        enable_aruco: bool = False,
        aruco_target_ids: Optional[List[int]] = None,
        aruco_dictionary: str = "4x4_50",
        image_width: int = 640,
        image_height: int = 480,
        # 【新增】相机几何参数 - 用于地面过滤
        camera_height: float = 0.35,
        camera_pitch: float = -15.0,
        camera_fov_v: float = 58.0,
        camera_fov_h: float = 87.0,
        ground_height_threshold: float = 0.15,
        enable_ground_filter: bool = True
    ):
        self.enable_yolo = enable_yolo
        self.enable_aruco = enable_aruco
        self.image_width = image_width
        self.image_height = image_height
        
        # YOLO 检测器
        if enable_yolo:
            self.yolo = YOLODetector(
                model_path=yolo_model,
                target_classes=target_classes,
                confidence_threshold=confidence_threshold,
                device=yolo_device
            )
        else:
            self.yolo = None
        
        # ArUco 检测器（默认启用自适应分辨率）
        self.aruco = None
        if enable_aruco:
            try:
                from .aruco_detector import ArucoDetector
                self.aruco = ArucoDetector(
                    dictionary=aruco_dictionary,
                    target_ids=aruco_target_ids,
                    adaptive=True  # 自适应分辨率：近距离低分辨率快速检测，远距离高分辨率
                )
                print(f"✓ ArUco 检测器已启用 (字典: {aruco_dictionary}, 目标ID: {aruco_target_ids}, 自适应分辨率)")
            except Exception as e:
                print(f"⚠ ArUco 初始化失败: {e}")
                self.enable_aruco = False
        
        # 深度处理器（含地面过滤）
        self.depth_processor = DepthProcessor(
            min_safe_distance=min_safe_distance,
            collision_distance=collision_distance,
            max_range=max_range,
            image_width=image_width,
            image_height=image_height,
            camera_height=camera_height,
            camera_pitch=camera_pitch,
            camera_fov_v=camera_fov_v,
            camera_fov_h=camera_fov_h,
            ground_height_threshold=ground_height_threshold,
            enable_ground_filter=enable_ground_filter
        )
        
        # 打印地面过滤配置
        if enable_ground_filter:
            print(f"✓ 地面过滤已启用: 相机高度={camera_height}m, 俯仰角={camera_pitch}°, "
                  f"地面阈值={ground_height_threshold}m")
        
        self._initialized = False
    
    def initialize(self) -> bool:
        """初始化感知系统"""
        if self._initialized:
            return True
        
        success = True
        
        if self.enable_yolo and self.yolo:
            if not self.yolo.initialize():
                print("⚠ YOLO 初始化失败，将只使用深度检测")
                self.enable_yolo = False
                success = False
        
        self._initialized = True
        print("✓ 感知系统初始化完成")
        return success
    
    def process(
        self,
        rgb_image: np.ndarray,
        depth_image: np.ndarray
    ) -> PerceptionResult:
        """
        处理 RGB 和深度图像
        
        检测优先级: YOLO > ArUco
        如果 YOLO 检测失败，自动尝试 ArUco
        
        Args:
            rgb_image: RGB 图像 (H, W, 3)
            depth_image: 深度图 (H, W)
        
        Returns:
            PerceptionResult: 感知结果
        """
        if not self._initialized:
            self.initialize()
        
        timing = {}

        t0 = time.perf_counter()
        obstacle_info = self.depth_processor.process_depth(depth_image)
        timing['depth_ms'] = (time.perf_counter() - t0) * 1000.0
        
        # 2. 初始化结果变量
        target_detected = False
        target_distance = -1.0
        target_center = (self.image_width // 2, rgb_image.shape[0] // 2)
        target_bbox = None
        target_confidence = 0.0
        heading_to_target = 0.0
        all_detections = []
        all_aruco_detections = []
        detection_source = "none"
        
        # 3. 尝试 YOLO 检测
        if self.enable_yolo and self.yolo:
            t0 = time.perf_counter()
            all_detections = self.yolo.detect(rgb_image)
            timing['yolo_ms'] = (time.perf_counter() - t0) * 1000.0
            best_target = None
            if all_detections:
                best_target = max(all_detections, key=lambda d: d.area * d.confidence)
            
            if best_target:
                target_detected = True
                target_center = best_target.center
                target_bbox = best_target.bbox
                target_confidence = best_target.confidence
                detection_source = "yolo"
                
                t0 = time.perf_counter()
                target_distance = self.depth_processor.get_bbox_depth(
                    depth_image, best_target.bbox, use_center=True
                )
                timing['bbox_depth_ms'] = (time.perf_counter() - t0) * 1000.0
        
        # 4. ArUco 检测（总是执行，用于可视化）
        if self.enable_aruco and self.aruco:
            t0 = time.perf_counter()
            all_aruco_detections = self.aruco.detect(rgb_image, depth_image)
            timing['aruco_ms'] = (time.perf_counter() - t0) * 1000.0
            
            # 如果 YOLO 未检测到目标，使用 ArUco 结果
            if not target_detected and all_aruco_detections:
                aruco_target = all_aruco_detections[0]  # 取面积最大的
                target_detected = True
                target_center = aruco_target.center
                target_bbox = aruco_target.bbox
                target_confidence = 1.0  # ArUco 检测置信度很高
                target_distance = aruco_target.distance
                detection_source = "aruco"
                
                # 如果 ArUco 没有返回距离，从深度图获取
                if target_distance <= 0:
                    target_distance = self.depth_processor.get_bbox_depth(
                        depth_image, aruco_target.bbox, use_center=True
                    )
        
        # 5. 计算朝向偏差
        if target_detected:
            image_center_x = self.image_width // 2
            heading_to_target = (target_center[0] - image_center_x) / image_center_x
            heading_to_target = np.clip(heading_to_target, -1.0, 1.0)
        
        return PerceptionResult(
            target_detected=target_detected,
            target_distance=target_distance,
            target_center=target_center,
            target_bbox=target_bbox,
            target_confidence=target_confidence,
            obstacle_info=obstacle_info,
            heading_to_target=heading_to_target,
            collision_risk=obstacle_info.is_collision_risk,
            all_detections=all_detections,
            all_aruco_detections=all_aruco_detections,
            detection_source=detection_source,
            timing=timing,
        )
    
    def process_depth_only(self, depth_image: np.ndarray) -> ObstacleInfo:
        """仅处理深度图"""
        return self.depth_processor.process_depth(depth_image)
    
    def compute_reward_components(
        self,
        result: PerceptionResult,
        prev_target_distance: float,
        config
    ) -> dict:
        """计算奖励组件"""
        rewards = {}
        
        # 1. 距离奖励
        if result.target_detected and result.target_distance > 0:
            if prev_target_distance > 0:
                distance_change = prev_target_distance - result.target_distance
                rewards['distance'] = distance_change * config.distance_scale
                rewards['progress'] = config.progress_bonus if distance_change > 0.05 else 0.0
            else:
                rewards['distance'] = 0.0
                rewards['progress'] = 0.0
        else:
            rewards['distance'] = 0.0
            rewards['progress'] = 0.0
        
        # 2. 障碍物惩罚
        rewards['obstacle'] = self.depth_processor.compute_obstacle_penalty(
            result.obstacle_info, config.obstacle_penalty_scale
        )
        
        # 3. 碰撞惩罚
        rewards['collision'] = -config.collision_penalty if result.collision_risk else 0.0
        
        # 4. 朝向奖励
        if result.target_detected:
            alignment = 1.0 - abs(result.heading_to_target)
            rewards['heading'] = config.heading_reward_scale * alignment
        else:
            rewards['heading'] = 0.0
        
        # 5. 时间惩罚
        rewards['time'] = -config.time_penalty
        
        # 总奖励
        rewards['total'] = sum(rewards.values())
        
        return rewards
    
    @property
    def is_initialized(self) -> bool:
        return self._initialized
