#!/usr/bin/env python3
"""
ArUco 标记检测器

使用 OpenCV 内置的 ArUco 检测，无需训练，检测距离远、稳定可靠。
【v13】使用 solvePnP 姿态估算距离，完全不依赖深度传感器，解决玻璃穿透问题。
"""

import cv2
import numpy as np
from dataclasses import dataclass
from typing import List, Optional, Tuple


@dataclass
class ArucoDetection:
    """ArUco 检测结果"""
    marker_id: int          # 标记 ID
    corners: np.ndarray     # 四个角点 (4, 2)
    center: Tuple[int, int] # 中心点
    area: int               # 面积（像素）
    distance: float         # 估算距离（通过 solvePnP 姿态估算）
    
    @property
    def bbox(self) -> Tuple[int, int, int, int]:
        """获取边界框 (x1, y1, x2, y2)"""
        x1 = int(self.corners[:, 0].min())
        y1 = int(self.corners[:, 1].min())
        x2 = int(self.corners[:, 0].max())
        y2 = int(self.corners[:, 1].max())
        return (x1, y1, x2, y2)


class ArucoDetector:
    """
    ArUco 标记检测器
    
    优势：
    - 检测距离远（5-10米）
    - 不需要训练
    - 支持多种标记字典
    - 可以获取精确的3D位姿
    
    使用方法：
        detector = ArucoDetector(target_ids=[0, 1, 2])
        detections = detector.detect(rgb_image, depth_image)
    """
    
    # 支持的 ArUco 字典
    DICT_MAPPING = {
        "4x4_50": cv2.aruco.DICT_4X4_50,
        "4x4_100": cv2.aruco.DICT_4X4_100,
        "4x4_250": cv2.aruco.DICT_4X4_250,
        "5x5_50": cv2.aruco.DICT_5X5_50,
        "5x5_100": cv2.aruco.DICT_5X5_100,
        "6x6_50": cv2.aruco.DICT_6X6_50,
        "6x6_100": cv2.aruco.DICT_6X6_100,
        "original": cv2.aruco.DICT_ARUCO_ORIGINAL,
    }
    
    # 自适应分辨率配置
    ADAPTIVE_SCALES = {
        'close': (0.5, 4.0),    # scale=0.5 (320x240), 距离 < 4m
        'medium': (0.75, 6.0),  # scale=0.75 (480x360), 距离 4-6m
        'far': (1.0, float('inf')),  # scale=1.0 (640x480), 距离 > 6m 或目标丢失
    }
    
    # RealSense D435i RGB 相机默认内参 (640x480)
    # 这些值可以通过 rs-enumerate-devices 或 ROS topic 获取精确值
    DEFAULT_CAMERA_MATRIX = np.array([
        [615.0,   0.0, 320.0],
        [  0.0, 615.0, 240.0],
        [  0.0,   0.0,   1.0]
    ], dtype=np.float32)
    DEFAULT_DIST_COEFFS = np.zeros(5, dtype=np.float32)  # RealSense RGB 已校正
    
    def __init__(
        self,
        dictionary: str = "4x4_50",
        target_ids: Optional[List[int]] = None,
        marker_size_m: float = 0.15,  # 【v13】标记实际大小（米），用于 solvePnP
        detection_scale: float = 0.5,
        adaptive: bool = True,
        camera_matrix: Optional[np.ndarray] = None,
        dist_coeffs: Optional[np.ndarray] = None,
    ):
        """
        初始化 ArUco 检测器
        
        Args:
            dictionary: ArUco 字典类型 ("4x4_50", "5x5_100", etc.)
            target_ids: 目标标记 ID 列表（None 表示检测所有）
            marker_size_m: 标记实际大小（米），用于 solvePnP 距离估算
            detection_scale: 检测时的图像缩放比例（自适应模式下作为初始值）
            adaptive: 是否启用自适应分辨率
            camera_matrix: 相机内参矩阵 3x3（可选，默认使用 D435i 参数）
            dist_coeffs: 畸变系数（可选，默认为 0）
        """
        self.target_ids = target_ids
        self.marker_size_m = marker_size_m
        self.detection_scale = detection_scale
        self.adaptive = adaptive
        
        # 【v13】相机内参（用于 solvePnP 姿态估算）
        self.camera_matrix = camera_matrix if camera_matrix is not None else self.DEFAULT_CAMERA_MATRIX.copy()
        self.dist_coeffs = dist_coeffs if dist_coeffs is not None else self.DEFAULT_DIST_COEFFS.copy()
        
        # 【自适应】记录上次检测状态
        self._last_detected_distance: float = -1.0
        self._consecutive_misses: int = 0
        self._current_scale: float = 1.0 if adaptive else detection_scale
        
        # 加载 ArUco 字典
        dict_type = self.DICT_MAPPING.get(dictionary, cv2.aruco.DICT_4X4_50)
        self.aruco_dict = cv2.aruco.getPredefinedDictionary(dict_type)
        self.aruco_params = cv2.aruco.DetectorParameters()
        self.detector = cv2.aruco.ArucoDetector(self.aruco_dict, self.aruco_params)
    
    def _get_adaptive_scale(self) -> float:
        """
        【自适应】根据上次检测状态决定当前使用的分辨率
        
        策略：
        - 目标丢失 3 次以上：使用最高分辨率 (1.0)
        - 距离 > 6m：使用最高分辨率 (1.0)
        - 距离 4-6m：使用中等分辨率 (0.75)
        - 距离 < 4m：使用最低分辨率 (0.5)
        """
        if not self.adaptive:
            return self.detection_scale
        
        # 如果连续丢失目标，使用最高分辨率尝试重新检测
        if self._consecutive_misses >= 3 or self._last_detected_distance < 0:
            return 1.0
        
        # 根据上次检测距离选择分辨率
        dist = self._last_detected_distance
        if dist < 4.0:
            return 0.5   # 近距离，低分辨率快速检测
        elif dist < 6.0:
            return 0.75  # 中等距离
        else:
            return 1.0   # 远距离，需要高分辨率
    
    def detect(
        self, 
        rgb: np.ndarray, 
        depth: Optional[np.ndarray] = None
    ) -> List[ArucoDetection]:
        """
        检测图像中的 ArUco 标记
        
        【v13】使用 solvePnP 姿态估算距离，完全不依赖深度传感器。
        解决玻璃穿透等深度传感器异常问题。
        
        Args:
            rgb: RGB 图像 (H, W, 3)
            depth: 深度图（可选，v13 后不再用于距离估算，保留参数兼容性）
            
        Returns:
            检测结果列表
        """
        orig_h, orig_w = rgb.shape[:2]
        
        # 【自适应】获取当前应使用的分辨率
        self._current_scale = self._get_adaptive_scale()
        
        # 缩放图像用于检测
        if self._current_scale < 1.0:
            new_w = int(orig_w * self._current_scale)
            new_h = int(orig_h * self._current_scale)
            rgb_small = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
            scale_factor = 1.0 / self._current_scale
        else:
            rgb_small = rgb
            scale_factor = 1.0
        
        # 转换为灰度图
        if len(rgb_small.shape) == 3:
            gray = cv2.cvtColor(rgb_small, cv2.COLOR_RGB2GRAY)
        else:
            gray = rgb_small
        
        # 检测标记
        corners, ids, rejected = self.detector.detectMarkers(gray)
        
        if ids is None:
            if self.adaptive:
                self._consecutive_misses += 1
            return []
        
        detections = []
        
        # 【v13】准备缩放后的相机内参（如果检测使用了缩放）
        if self._current_scale < 1.0:
            # 调整相机内参以匹配缩放后的图像
            scaled_camera_matrix = self.camera_matrix.copy()
            scaled_camera_matrix[0, 0] *= self._current_scale  # fx
            scaled_camera_matrix[1, 1] *= self._current_scale  # fy
            scaled_camera_matrix[0, 2] *= self._current_scale  # cx
            scaled_camera_matrix[1, 2] *= self._current_scale  # cy
        else:
            scaled_camera_matrix = self.camera_matrix
        
        for i, marker_id in enumerate(ids.flatten()):
            # 如果指定了目标ID，只保留目标
            if self.target_ids is not None and marker_id not in self.target_ids:
                continue
            
            # 获取角点（在缩放图像上的坐标）
            marker_corners_small = corners[i][0]  # (4, 2)
            
            # 【v13】使用 solvePnP 估算姿态和距离
            distance = self._estimate_distance_solvepnp(
                marker_corners_small, scaled_camera_matrix
            )
            
            # 将坐标映射回原始分辨率
            marker_corners = marker_corners_small * scale_factor
            
            # 计算中心点（在原始分辨率上）
            cx = int(marker_corners[:, 0].mean())
            cy = int(marker_corners[:, 1].mean())
            
            # 计算面积
            area = cv2.contourArea(marker_corners.astype(np.float32))
            
            detection = ArucoDetection(
                marker_id=int(marker_id),
                corners=marker_corners,
                center=(cx, cy),
                area=int(area),
                distance=distance
            )
            detections.append(detection)
        
        # 按面积排序（最大的在前）
        detections.sort(key=lambda d: d.area, reverse=True)
        
        # 【自适应】更新检测状态
        if self.adaptive and len(detections) > 0:
            self._consecutive_misses = 0
            closest_with_distance = [d for d in detections if d.distance > 0]
            if closest_with_distance:
                self._last_detected_distance = min(d.distance for d in closest_with_distance)
        
        return detections
    
    def _estimate_distance_solvepnp(
        self, 
        corners: np.ndarray,
        camera_matrix: np.ndarray
    ) -> float:
        """
        【v13】使用 solvePnP 估算 ArUco marker 到相机的距离
        
        原理：已知 marker 的物理尺寸和 4 个角点在图像中的位置，
        通过 PnP（Perspective-n-Point）算法求解相机到 marker 的 3D 位姿。
        
        优点：不依赖深度传感器，完全免疫玻璃穿透问题。
        
        Args:
            corners: marker 的 4 个角点坐标 (4, 2)
            camera_matrix: 相机内参矩阵 3x3
            
        Returns:
            距离（米），-1.0 表示估算失败
        """
        # 定义 marker 在物体坐标系中的 3D 点（假设 marker 中心在原点，平面 z=0）
        half_size = self.marker_size_m / 2.0
        object_points = np.array([
            [-half_size,  half_size, 0],  # 左上
            [ half_size,  half_size, 0],  # 右上
            [ half_size, -half_size, 0],  # 右下
            [-half_size, -half_size, 0],  # 左下
        ], dtype=np.float32)
        
        # 图像点
        image_points = corners.astype(np.float32)
        
        # 使用 solvePnP 求解姿态
        success, rvec, tvec = cv2.solvePnP(
            object_points,
            image_points,
            camera_matrix,
            self.dist_coeffs,
            flags=cv2.SOLVEPNP_IPPE_SQUARE  # 针对正方形 marker 的优化算法
        )
        
        if not success:
            return -1.0
        
        # tvec 是相机到 marker 的平移向量 [x, y, z]
        # 距离 = ||tvec||
        distance = float(np.linalg.norm(tvec))
        
        return distance
    
    def detect_target(
        self, 
        rgb: np.ndarray, 
        depth: Optional[np.ndarray] = None
    ) -> Optional[ArucoDetection]:
        """检测最大的目标标记"""
        detections = self.detect(rgb, depth)
        return detections[0] if detections else None
    
    @property
    def current_scale(self) -> float:
        """获取当前使用的分辨率缩放比例"""
        return self._current_scale
    
    @property
    def adaptive_status(self) -> dict:
        """获取自适应状态信息（用于调试）"""
        return {
            'adaptive': self.adaptive,
            'current_scale': self._current_scale,
            'last_distance': self._last_detected_distance,
            'consecutive_misses': self._consecutive_misses,
            'resolution': f"{int(640 * self._current_scale)}x{int(480 * self._current_scale)}"
        }
    
    def reset_adaptive_state(self):
        """重置自适应状态（在回合开始时调用）"""
        self._last_detected_distance = -1.0
        self._consecutive_misses = 0
        self._current_scale = 1.0  # 重置为最高分辨率，确保首次检测成功
    
    def draw_detections(
        self,
        image: np.ndarray,
        detections: List[ArucoDetection],
        color: Tuple[int, int, int] = (0, 255, 0)
    ) -> np.ndarray:
        """在图像上绘制检测结果"""
        result = image.copy()
        
        for det in detections:
            # 画边框
            pts = det.corners.astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(result, [pts], True, color, 2)
            
            # 画中心点
            cv2.circle(result, det.center, 5, (255, 0, 0), -1)
            
            # 标签
            label = f"ID:{det.marker_id}"
            if det.distance > 0:
                label += f" {det.distance:.2f}m"
            
            x1, y1, _, _ = det.bbox
            cv2.putText(result, label, (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        return result


def generate_aruco_marker(
    marker_id: int = 0,
    dictionary: str = "4x4_50",
    size_pixels: int = 200,
    output_path: Optional[str] = None
) -> np.ndarray:
    """
    生成 ArUco 标记图像
    
    Args:
        marker_id: 标记 ID
        dictionary: ArUco 字典类型
        size_pixels: 输出图像大小（像素）
        output_path: 保存路径（可选）
        
    Returns:
        标记图像 (size, size)
    """
    dict_type = ArucoDetector.DICT_MAPPING.get(dictionary, cv2.aruco.DICT_4X4_50)
    aruco_dict = cv2.aruco.getPredefinedDictionary(dict_type)
    
    marker_image = cv2.aruco.generateImageMarker(aruco_dict, marker_id, size_pixels)
    
    if output_path:
        cv2.imwrite(output_path, marker_image)
        print(f"ArUco 标记已保存: {output_path}")
    
    return marker_image


if __name__ == "__main__":
    # 生成测试标记
    import os
    
    output_dir = "aruco_markers"
    os.makedirs(output_dir, exist_ok=True)
    
    print("生成 ArUco 标记...")
    for i in range(5):
        path = f"{output_dir}/aruco_4x4_id{i}.png"
        generate_aruco_marker(i, "4x4_50", 400, path)
    
    print(f"\n标记已保存到 {output_dir}/ 目录")
    print("打印标记并贴在目标物体上即可使用")
