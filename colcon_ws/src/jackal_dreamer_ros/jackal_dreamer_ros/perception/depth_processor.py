#!/usr/bin/env python3
"""
深度图处理模块

处理 D435i 深度图像，提取障碍物信息和目标距离。
"""

import numpy as np
from dataclasses import dataclass
from typing import Tuple, Optional


@dataclass
class ObstacleInfo:
    """障碍物信息"""
    min_distance: float      # 最近障碍物距离 (m) - 整个视野
    mean_distance: float     # 平均障碍物距离 (m)
    is_collision_risk: bool  # 是否存在碰撞风险
    obstacle_ratio: float    # 障碍物占比 [0, 1]
    
    # 分区障碍物距离（传统三分法）
    left_distance: float     # 左侧最近距离
    center_distance: float   # 中央最近距离
    right_distance: float    # 右侧最近距离
    
    # 【新增】基于透视投影的行进路径障碍物检测
    path_min_distance: float = 10.0    # 行进路径内最近障碍物（真正危险的）
    path_obstacle_ratio: float = 0.0   # 行进路径内障碍物占比
    
    # 【新增】矩形区域障碍物检测（检测任意高度的障碍物）
    rect_warning_min: float = 10.0     # 0.77m 矩形内最近障碍物
    rect_danger_min: float = 10.0      # 0.47m 矩形内最近障碍物
    
    # 通道/狭窄空间检测
    is_corridor: bool = False       # 是否处于通道中（两侧近、前方远）
    is_narrow: bool = False         # 是否处于狭窄空间
    corridor_width: float = 10.0    # 估计的通道宽度 (m)
    
    # 【新增】基于深度梯度的障碍物检测（适用于斜坡等复杂环境）
    gradient_obstacle_distance: float = 10.0  # 梯度检测的最近障碍物距离
    gradient_obstacle_ratio: float = 0.0      # 梯度检测的障碍物像素占比
    
    def get_weighted_min_distance(self, center_weight: float = 1.0, 
                                   side_weight: float = 0.3) -> float:
        """
        获取方向加权的最小障碍物距离
        
        中央方向权重高，侧面权重低。
        这样在狭窄通道中，只要前方可通行，就不会过度惩罚。
        
        Args:
            center_weight: 中央方向权重 (默认 1.0)
            side_weight: 侧面方向权重 (默认 0.3)
        
        Returns:
            加权后的"有效最小距离"
        """
        # 如果是通道模式，侧面障碍物影响更小
        if self.is_corridor:
            side_weight = 0.1
        
        # 计算加权距离（距离越小越危险，所以用倒数加权）
        # weighted = 1 / (w_center/d_center + w_left/d_left + w_right/d_right)
        epsilon = 0.01
        
        center_danger = center_weight / max(self.center_distance, epsilon)
        left_danger = side_weight / max(self.left_distance, epsilon)
        right_danger = side_weight / max(self.right_distance, epsilon)
        
        total_danger = center_danger + left_danger + right_danger
        total_weight = center_weight + side_weight * 2
        
        # 转换回"有效距离"
        weighted_distance = total_weight / total_danger
        
        return weighted_distance


class DepthProcessor:
    """
    深度图处理器
    
    功能：
    - 障碍物检测与距离估计
    - 目标点距离获取
    - 碰撞风险评估
    - 【核心】基于相机几何的地面过滤
    """
    
    def __init__(
        self,
        min_safe_distance: float = 0.5,
        collision_distance: float = 0.3,
        max_range: float = 10.0,
        min_range: float = 0.1,
        roi_height_ratio: float = 0.5,
        obstacle_threshold: float = 2.0,
        ground_filter_height: float = 0.7,
        # 透视投影参数
        robot_width: float = 0.50,         # 机器人宽度 (m)，含安全余量
        camera_fov_h: float = 87.0,        # D435i 水平视场角 (度)
        image_width: int = 640,            # 图像宽度 (像素)
        image_height: int = 480,           # 图像高度 (像素)
        # 【新增】相机几何参数 - 用于地面过滤
        camera_height: float = 0.35,       # 相机距地面高度 (m)
        camera_pitch: float = -15.0,       # 相机俯仰角 (度)，向下为负
        camera_fov_v: float = 58.0,        # 垂直视场角 (度)
        ground_height_threshold: float = 0.10,  # 地面高度阈值 (m)，降低以检测更矮障碍物
        enable_ground_filter: bool = True, # 是否启用地面过滤
    ):
        """
        初始化深度处理器
        
        Args:
            min_safe_distance: 安全距离阈值 (m)
            collision_distance: 碰撞判定距离 (m)
            max_range: 最大有效距离 (m)
            min_range: 最小有效距离 (m)
            roi_height_ratio: 感兴趣区域高度比例
            obstacle_threshold: 障碍物判定距离阈值 (m)
            ground_filter_height: 地面过滤高度阈值 (m)（旧参数，保留兼容）
            robot_width: 机器人宽度 (m)，用于透视投影计算
            camera_fov_h: 相机水平视场角 (度)
            image_width: 图像宽度 (像素)
            image_height: 图像高度 (像素)
            camera_height: 相机距地面高度 (m)
            camera_pitch: 相机俯仰角 (度)，向下为负
            camera_fov_v: 垂直视场角 (度)
            ground_height_threshold: 地面高度阈值 (m)，低于此高度认为是地面
            enable_ground_filter: 是否启用基于几何的地面过滤
        """
        self.min_safe_distance = min_safe_distance
        self.collision_distance = collision_distance
        self.max_range = max_range
        self.min_range = min_range
        self.roi_height_ratio = roi_height_ratio
        self.obstacle_threshold = obstacle_threshold
        self.ground_filter_height = ground_filter_height
        
        # 透视投影参数
        self.robot_width = robot_width
        self.camera_fov_h = camera_fov_h
        self.image_width = image_width
        self.image_height = image_height
        
        # 【新增】相机几何参数
        self.camera_height = camera_height
        self.camera_pitch = camera_pitch
        self.camera_fov_v = camera_fov_v
        self.ground_height_threshold = ground_height_threshold
        self.enable_ground_filter = enable_ground_filter
        
        # 预计算：视野半角的正切值（用于计算视野宽度）
        self.fov_half_tan = np.tan(np.radians(camera_fov_h / 2))
        
        # 预计算地面掩码查找表（加速运行时计算）
        self._ground_mask_lut = None
        self._lut_shape = None
    
    def _compute_pixel_angles(self, H: int) -> np.ndarray:
        """
        计算每行像素对应的垂直角度
        
        Args:
            H: 图像高度
        
        Returns:
            pixel_angles: (H,) 数组，每行像素的垂直角度 (弧度)
        """
        # 像素行号 (0 是图像顶部，H-1 是底部)
        v = np.arange(H)
        
        # 每个像素对应的角度偏移
        # 图像中心 (H/2) 对应相机光轴，即 pitch 角度
        # 向上（v 减小）角度增加，向下（v 增大）角度减小
        angle_per_pixel = self.camera_fov_v / H  # 度/像素
        
        # 计算每行的垂直角度 (弧度)
        # v=0 (顶部): pitch + fov_v/2
        # v=H/2 (中心): pitch
        # v=H-1 (底部): pitch - fov_v/2
        pixel_angle_deg = self.camera_pitch + (H / 2 - v) * angle_per_pixel
        pixel_angle_rad = np.deg2rad(pixel_angle_deg)
        
        return pixel_angle_rad
    
    def _compute_expected_ground_depth(self, H: int) -> np.ndarray:
        """
        计算每行像素对应的期望地面深度
        
        如果实际深度显著小于期望地面深度，则认为是障碍物
        
        Args:
            H: 图像高度
        
        Returns:
            expected_depth: (H,) 数组，每行的期望地面深度 (m)
        """
        pixel_angles = self._compute_pixel_angles(H)
        
        # 期望地面深度 = camera_height / sin(|pixel_angle|)
        # 只有向下看的像素（pixel_angle < 0）才能看到地面
        expected_depth = np.full(H, np.inf)
        
        # 向下看的像素（角度为负）
        looking_down = pixel_angles < 0
        sin_angles = np.abs(np.sin(pixel_angles[looking_down]))
        
        # 避免除零
        sin_angles = np.maximum(sin_angles, 0.01)
        expected_depth[looking_down] = self.camera_height / sin_angles
        
        return expected_depth
    
    def compute_ground_mask(self, depth: np.ndarray) -> np.ndarray:
        """
        基于相机几何计算地面掩码
        
        核心思想：
        1. 根据相机参数，计算每个深度像素对应的 3D 点的实际高度
        2. 高度低于阈值（如 15cm）的点认为是地面
        
        Args:
            depth: 深度图 (H, W)，单位米
        
        Returns:
            ground_mask: 布尔掩码 (H, W)，True 表示该像素是地面
        """
        H, W = depth.shape
        
        # 计算每行像素的垂直角度
        pixel_angles = self._compute_pixel_angles(H)  # (H,)
        
        # 扩展为 (H, 1) 以便广播
        pixel_angles = pixel_angles.reshape(-1, 1)
        
        # 计算每个像素对应的 3D 点高度
        # 当 pixel_angle < 0（向下看）时，sin < 0
        # height_3d = camera_height + depth * sin(pixel_angle)
        # 例如：向下看 -29°，距离 0.5m → 高度 = 0.25 + 0.5*sin(-29°) = 0.25 - 0.24 = 0.01m（接近地面）
        height_3d = self.camera_height + depth * np.sin(pixel_angles)
        
        # 低于阈值的点认为是地面
        ground_mask = height_3d < self.ground_height_threshold
        
        # 额外过滤：只有有效深度范围内的点才参与
        valid_mask = (depth > self.min_range) & (depth < self.max_range)
        ground_mask = ground_mask & valid_mask
        
        return ground_mask
    
    def compute_obstacle_mask(self, depth: np.ndarray) -> np.ndarray:
        """
        计算障碍物掩码（过滤掉地面后的有效深度点）
        
        Args:
            depth: 深度图 (H, W)，单位米
        
        Returns:
            obstacle_mask: 布尔掩码 (H, W)，True 表示该像素是障碍物
        """
        # 有效深度范围
        valid_mask = (depth > self.min_range) & (depth < self.max_range)
        
        if self.enable_ground_filter:
            # 计算地面掩码
            ground_mask = self.compute_ground_mask(depth)
            # 障碍物 = 有效深度 & 非地面
            obstacle_mask = valid_mask & (~ground_mask)
        else:
            # 不启用地面过滤时，所有有效深度都是潜在障碍物
            obstacle_mask = valid_mask
        
        return obstacle_mask
    
    def get_obstacle_min_distance(self, depth: np.ndarray, percentile: float = 1.0) -> float:
        """
        获取障碍物的最小距离（已过滤地面）
        
        Args:
            depth: 深度图 (H, W)，单位米
            percentile: 使用的分位数，默认 1%（避免噪声）
        
        Returns:
            min_distance: 最近障碍物距离 (m)
        """
        obstacle_mask = self.compute_obstacle_mask(depth)
        obstacle_depths = depth[obstacle_mask]
        
        if len(obstacle_depths) == 0:
            return self.max_range
        
        return float(np.percentile(obstacle_depths, percentile))
    
    # ============================================================
    # 【新增】基于深度梯度的障碍物检测（适用于斜坡等复杂环境）
    # ============================================================
    
    def compute_gradient_obstacle_mask(
        self, 
        depth: np.ndarray, 
        gradient_threshold_y: float = 0.05,
        gradient_threshold_x: float = 0.15,
        expand_iterations: int = 2
    ) -> np.ndarray:
        """
        基于深度梯度检测障碍物（垂直+水平方向）
        
        原理：
        - 地面（包括斜坡）的深度变化是平滑的
        - 障碍物会导致深度突然变近（梯度剧烈变化）
        - 垂直梯度检测水平障碍物边缘（如箱子顶部）
        - 水平梯度检测垂直障碍物边缘（如箱子侧边、墙壁）
        
        Args:
            depth: 深度图 (H, W)，单位米
            gradient_threshold_y: 垂直梯度阈值（检测水平边缘）
            gradient_threshold_x: 水平梯度阈值（检测垂直边缘，需要更大阈值过滤噪声）
            expand_iterations: 边缘扩展迭代次数
        
        Returns:
            obstacle_mask: 布尔掩码，True = 障碍物
        """
        from scipy.ndimage import binary_dilation
        
        H, W = depth.shape
        
        # 1. 计算垂直和水平方向的深度梯度
        grad_y = np.gradient(depth, axis=0)  # 垂直梯度
        grad_x = np.gradient(depth, axis=1)  # 水平梯度
        
        # 2. 检测障碍物边缘
        # 垂直边缘：深度从上往下突然变近（水平障碍物的顶部边缘）
        # 只检测负梯度（深度变近），正梯度是地面的正常透视
        edge_vertical = grad_y < -gradient_threshold_y
        
        # 水平边缘：深度突然变近（垂直障碍物的侧边）
        # 使用更大阈值过滤地面噪声，且只检测深度变近的方向
        # 左边缘：从左到右深度突然变近（grad_x 大负值）
        # 右边缘：从左到右深度突然变远（grad_x 大正值）后的区域
        edge_horizontal = np.abs(grad_x) > gradient_threshold_x
        
        # 合并：任一方向检测到边缘
        obstacle_edge = edge_vertical | edge_horizontal
        
        # 3. 排除图像下方 20% 区域（主要是地面）
        ground_cutoff = int(H * 0.8)
        obstacle_edge[ground_cutoff:, :] = False
        
        # 4. 扩展边缘区域得到完整障碍物（少量扩展）
        obstacle_mask = binary_dilation(obstacle_edge, iterations=expand_iterations)
        
        # 5. 只保留有效深度范围内的点
        valid_mask = (depth > self.min_range) & (depth < self.max_range)
        obstacle_mask = obstacle_mask & valid_mask
        
        return obstacle_mask
    
    def get_gradient_obstacle_distance(
        self, 
        depth: np.ndarray,
        percentile: float = 5.0
    ) -> Tuple[float, float, np.ndarray]:
        """
        基于梯度检测获取障碍物距离（使用 3D 投影检测区域）
        
        3D 投影原理：
        - 根据深度和像素位置计算每个点的实际 3D 水平偏移
        - 只检测在车身宽度内的障碍物（真正会碰撞的）
        
        Args:
            depth: 深度图 (H, W)，单位米
            percentile: 距离计算使用的分位数
        
        Returns:
            (min_distance, obstacle_ratio, obstacle_mask)
        """
        H, W = depth.shape
        
        # 1. 梯度检测障碍物边缘
        obstacle_mask = self.compute_gradient_obstacle_mask(depth)
        
        # 2. 基于 3D 投影计算车身宽度内的区域
        # 车身半宽（Jackal 约 0.43m 宽，增加安全裕度防止擦边）
        # 原 0.30m 改为 0.38m，预留 8cm 安全余量
        robot_half_width = 0.38  # 米
        
        # 计算每个像素的水平角度（相对于图像中心）
        # 假设水平 FOV = 87 度（D435i）
        fov_h_rad = np.radians(self.camera_fov_h)
        
        # 每个像素的水平角度
        x_coords = np.arange(W)
        # 像素 x 相对于中心的偏移，归一化到 [-0.5, 0.5]
        x_norm = (x_coords - W / 2) / W
        # 水平角度（弧度）
        horizontal_angles = x_norm * fov_h_rad  # (W,)
        
        # 扩展为 (H, W)
        horizontal_angles = horizontal_angles.reshape(1, -1)  # (1, W)
        
        # 计算每个像素的实际水平偏移（米）
        # x_offset = depth * tan(horizontal_angle)
        x_offset_3d = depth * np.tan(horizontal_angles)  # (H, W)
        
        # 3. 车身宽度内的掩码
        in_robot_path = np.abs(x_offset_3d) < robot_half_width
        
        # 4. 有效深度掩码
        valid_mask = (depth > self.min_range) & (depth < self.max_range)
        
        # 5. 最终检测区域：障碍物边缘 & 在车身宽度内 & 有效深度
        path_obstacle_mask = obstacle_mask & in_robot_path & valid_mask
        obstacle_depths = depth[path_obstacle_mask]
        
        # 6. 计算距离和比例
        if len(obstacle_depths) > 10:
            min_distance = float(np.percentile(obstacle_depths, percentile))
            # 比例：相对于车身路径内的总有效像素
            total_in_path = np.sum(in_robot_path & valid_mask)
            obstacle_ratio = np.sum(path_obstacle_mask) / max(total_in_path, 1)
        else:
            min_distance = self.max_range
            obstacle_ratio = 0.0
        
        return min_distance, obstacle_ratio, obstacle_mask
    
    def process_depth(self, depth_image: np.ndarray) -> ObstacleInfo:
        """
        处理深度图，提取障碍物信息
        
        【核心改进】基于相机几何的地面过滤：
        1. 根据相机高度、俯仰角计算每个像素的 3D 高度
        2. 过滤掉低于阈值（如 15cm）的地面点
        3. 只检测真正的障碍物
        
        Args:
            depth_image: 深度图 (H, W)，单位：米
        
        Returns:
            ObstacleInfo: 障碍物信息
        """
        depth = self._convert_to_meters(depth_image)
        
        H, W = depth.shape
        
        # ============================================================
        # 【核心改进】基于相机几何的地面过滤
        # ============================================================
        # 计算障碍物掩码（自动过滤地面）
        obstacle_mask_full = self.compute_obstacle_mask(depth)
        
        # ROI：主要检测区域（图像中下部分）
        roi_top = int(H * 0.25)    # 从 25% 开始（排除天空等）
        roi_bottom = int(H * 0.98)  # 接近底部
        roi = depth[roi_top:roi_bottom, :]
        roi_obstacle_mask = obstacle_mask_full[roi_top:roi_bottom, :]
        roi_h, roi_w = roi.shape
        
        # 有效掩码（在 ROI 区域内的障碍物）
        valid_mask = roi_obstacle_mask
        
        # ============================================================
        # 行进路径检测（基于透视）
        # ============================================================
        path_mask = self._compute_path_mask(roi, roi_w)
        
        # 行进路径内的障碍物检测（已过滤地面）
        path_valid_mask = valid_mask & path_mask
        path_valid = roi[path_valid_mask]
        
        if len(path_valid) > 0:
            path_min_distance = self._safe_percentile(path_valid, 1)
            path_obstacle_mask = path_valid_mask & (roi < self.obstacle_threshold)
            path_obstacle_ratio = np.sum(path_obstacle_mask) / max(np.sum(path_valid_mask), 1)
        else:
            path_min_distance = self.max_range
            path_obstacle_ratio = 0.0
        
        # ============================================================
        # 三分区检测（已过滤地面）
        # ============================================================
        third_w = roi_w // 3
        
        left_mask = valid_mask[:, :third_w]
        center_mask = valid_mask[:, third_w:2*third_w]
        right_mask = valid_mask[:, 2*third_w:]
        
        left_roi = roi[:, :third_w]
        center_roi = roi[:, third_w:2*third_w]
        right_roi = roi[:, 2*third_w:]
        
        left_valid = left_roi[left_mask]
        center_valid = center_roi[center_mask]
        right_valid = right_roi[right_mask]
        
        left_distance = self._safe_percentile(left_valid, 1)
        center_distance = self._safe_percentile(center_valid, 1)
        right_distance = self._safe_percentile(right_valid, 1)
        
        # 全局指标（整个 ROI，已过滤地面）
        all_valid = roi[valid_mask]
        min_distance = self._safe_percentile(all_valid, 1)
        mean_distance = np.mean(all_valid) if len(all_valid) > 0 else self.max_range
        
        # 障碍物占比（近距离障碍物）
        close_obstacle_mask = valid_mask & (roi < self.obstacle_threshold)
        total_valid = np.sum(valid_mask)
        obstacle_ratio = np.sum(close_obstacle_mask) / max(total_valid, 1)
        
        # ============================================================
        # 矩形区域障碍物检测（使用地面过滤后的掩码）
        # ============================================================
        rect_warning_min, rect_danger_min = self._compute_rect_obstacle_distance_filtered(
            depth, obstacle_mask_full
        )
        
        # ============================================================
        # 【新增】基于深度梯度的障碍物检测（适用于斜坡等复杂环境）
        # ============================================================
        gradient_obs_dist, gradient_obs_ratio, _ = self.get_gradient_obstacle_distance(depth)
        
        # 碰撞风险 - 综合判断（加入梯度检测结果）
        effective_min = min(path_min_distance, rect_danger_min, min_distance, gradient_obs_dist)
        is_collision_risk = effective_min < self.collision_distance
        
        # 通道/狭窄空间检测
        is_corridor, is_narrow, corridor_width = self._detect_corridor(
            left_distance, center_distance, right_distance
        )
        
        return ObstacleInfo(
            min_distance=min_distance,
            mean_distance=mean_distance,
            is_collision_risk=is_collision_risk,
            obstacle_ratio=obstacle_ratio,
            left_distance=left_distance,
            center_distance=center_distance,
            right_distance=right_distance,
            path_min_distance=path_min_distance,
            path_obstacle_ratio=path_obstacle_ratio,
            rect_warning_min=rect_warning_min,
            rect_danger_min=rect_danger_min,
            is_corridor=is_corridor,
            is_narrow=is_narrow,
            corridor_width=corridor_width,
            gradient_obstacle_distance=gradient_obs_dist,
            gradient_obstacle_ratio=gradient_obs_ratio
        )
    
    def _compute_path_mask(self, depth_roi: np.ndarray, width: int) -> np.ndarray:
        """
        计算行进路径掩码：地面透视三角形
        
        车身宽度沿地面往前的透视：
        - 顶部（远处/消失点）：收敛到一点（宽度 0）
        - 底部（近处）：50% 宽度
        - 中心线向右偏移 5%
        
        这是一个三角形区域，表示小车如果直行会经过的地面区域。
        
        Args:
            depth_roi: 深度图 ROI (H, W)
            width: 图像宽度
        
        Returns:
            布尔掩码，True 表示该像素在行进路径内
        """
        h, w = depth_roi.shape
        
        # 中心线（稍微偏右，与可视化一致）
        center_x = w / 2 + w * 0.05  # 往右偏移 5%
        
        # 三角形透视：
        # 顶部（y=0，远处）：半宽 = 0（收敛到消失点）
        # 底部（y=h-1，近处）：半宽 = 25%（即 50% 总宽度）
        # 【改进】顶部不收敛到 0，保持一定宽度以检测高障碍物
        top_half_width = w * 0.15     # 顶部 30% 宽度（检测高障碍物）
        bottom_half_width = w * 0.25  # 底部 50% 宽度
        
        # 创建坐标网格
        y_coords, x_coords = np.mgrid[0:h, 0:w]
        
        # 计算每个像素到中心线的水平距离
        x_offset = np.abs(x_coords - center_x)
        
        # 计算每行的路径半宽（线性插值）
        # y = 0 时，半宽 = 0（消失点）
        # y = h-1 时，半宽 = bottom_half_width
        t = y_coords / max(h - 1, 1)  # 0 到 1 的插值因子
        path_half_width = top_half_width + t * (bottom_half_width - top_half_width)
        
        # 判断：像素到中心的距离 <= 该行的路径半宽 → 在行进路径内
        path_mask = x_offset <= path_half_width
        
        return path_mask
    
    def _compute_rect_obstacle_distance(self, depth: np.ndarray) -> Tuple[float, float]:
        """
        计算矩形区域内的障碍物距离
        
        两个矩形（与可视化一致）：
        - 0.77m 警告矩形：上横线 32%，下横线 72%，宽度基于透视
        - 0.47m 危险矩形：上横线 17%，下横线 87%，宽度基于透视
        
        Args:
            depth: 完整深度图 (H, W)，单位：米
        
        Returns:
            (rect_warning_min, rect_danger_min): 两个矩形内的最近障碍物距离
        """
        H, W = depth.shape
        
        # 透视参数（与可视化一致）
        vanish_x = int(W // 2 + W * 0.05)  # 往右偏移 5%
        vanish_y = int(H * 0.53)           # 消失点 y
        bottom_y = H - 1
        bottom_half_width = int(W * 0.25)  # 底部 50% 宽度
        
        # ============ 0.77m 警告矩形 ============
        warning_top_y = int(H * 0.32)
        warning_bottom_y = int(H * 0.72)
        # 根据透视计算宽度（下横线在透视线上）
        t_warning = (warning_bottom_y - vanish_y) / (bottom_y - vanish_y) if bottom_y != vanish_y else 0
        warning_half_width = int(bottom_half_width * t_warning)
        warning_half_width = max(warning_half_width, 10)  # 最小宽度
        
        warning_left = max(0, vanish_x - warning_half_width)
        warning_right = min(W, vanish_x + warning_half_width)
        
        # 提取警告矩形区域
        warning_rect = depth[warning_top_y:warning_bottom_y, warning_left:warning_right]
        warning_valid = warning_rect[(warning_rect > self.min_range) & (warning_rect < self.max_range)]
        rect_warning_min = self._safe_percentile(warning_valid, 1)
        
        # ============ 0.47m 危险矩形 ============
        danger_top_y = int(H * 0.17)  # 0.82 - 0.65 = 0.17
        danger_bottom_y = int(H * 0.87)  # 0.82 + 0.05 = 0.87
        danger_y_center = int(H * 0.82)
        # 根据透视计算宽度
        t_danger = (danger_bottom_y - vanish_y) / (bottom_y - vanish_y) if bottom_y != vanish_y else 0
        danger_half_width = int(bottom_half_width * t_danger)
        danger_half_width = max(danger_half_width, 10)  # 最小宽度
        
        danger_left = max(0, vanish_x - danger_half_width)
        danger_right = min(W, vanish_x + danger_half_width)
        
        # 提取危险矩形区域
        danger_rect = depth[danger_top_y:danger_bottom_y, danger_left:danger_right]
        danger_valid = danger_rect[(danger_rect > self.min_range) & (danger_rect < self.max_range)]
        rect_danger_min = self._safe_percentile(danger_valid, 1)
        
        return rect_warning_min, rect_danger_min
    
    def _compute_rect_obstacle_distance_filtered(
        self, 
        depth: np.ndarray, 
        obstacle_mask: np.ndarray
    ) -> Tuple[float, float]:
        """
        计算矩形区域内的障碍物距离（使用地面过滤后的掩码）
        
        与 _compute_rect_obstacle_distance 类似，但使用预先计算好的障碍物掩码，
        已经过滤掉了地面点。
        
        Args:
            depth: 完整深度图 (H, W)，单位：米
            obstacle_mask: 障碍物掩码 (H, W)，True 表示是障碍物（非地面）
        
        Returns:
            (rect_warning_min, rect_danger_min): 两个矩形内的最近障碍物距离
        """
        H, W = depth.shape
        
        # 透视参数（与可视化一致）
        vanish_x = int(W // 2 + W * 0.05)  # 往右偏移 5%
        vanish_y = int(H * 0.53)           # 消失点 y
        bottom_y = H - 1
        bottom_half_width = int(W * 0.25)  # 底部 50% 宽度
        
        # ============ 0.77m 警告矩形 ============
        warning_top_y = int(H * 0.32)
        warning_bottom_y = int(H * 0.72)
        t_warning = (warning_bottom_y - vanish_y) / (bottom_y - vanish_y) if bottom_y != vanish_y else 0
        warning_half_width = int(bottom_half_width * t_warning)
        warning_half_width = max(warning_half_width, 10)
        
        warning_left = max(0, vanish_x - warning_half_width)
        warning_right = min(W, vanish_x + warning_half_width)
        
        # 提取警告矩形区域（使用过滤后的掩码）
        warning_rect = depth[warning_top_y:warning_bottom_y, warning_left:warning_right]
        warning_mask = obstacle_mask[warning_top_y:warning_bottom_y, warning_left:warning_right]
        warning_valid = warning_rect[warning_mask]
        rect_warning_min = self._safe_percentile(warning_valid, 1)
        
        # ============ 0.47m 危险矩形 ============
        danger_top_y = int(H * 0.17)
        danger_bottom_y = int(H * 0.87)
        t_danger = (danger_bottom_y - vanish_y) / (bottom_y - vanish_y) if bottom_y != vanish_y else 0
        danger_half_width = int(bottom_half_width * t_danger)
        danger_half_width = max(danger_half_width, 10)
        
        danger_left = max(0, vanish_x - danger_half_width)
        danger_right = min(W, vanish_x + danger_half_width)
        
        # 提取危险矩形区域（使用过滤后的掩码）
        danger_rect = depth[danger_top_y:danger_bottom_y, danger_left:danger_right]
        danger_mask = obstacle_mask[danger_top_y:danger_bottom_y, danger_left:danger_right]
        danger_valid = danger_rect[danger_mask]
        rect_danger_min = self._safe_percentile(danger_valid, 1)
        
        return rect_warning_min, rect_danger_min
    
    def _detect_corridor(
        self, 
        left_dist: float, 
        center_dist: float, 
        right_dist: float
    ) -> Tuple[bool, bool, float]:
        """
        检测是否处于通道/狭窄空间
        
        通道特征：
        - 中央可通行（距离较远）
        - 两侧有墙（距离较近）
        
        狭窄空间特征：
        - 任意方向距离 < 狭窄阈值
        
        Returns:
            (is_corridor, is_narrow, corridor_width)
        """
        narrow_threshold = 0.8  # 狭窄空间阈值
        corridor_ratio = 1.5    # 中央距离是侧面的1.5倍以上认为是通道
        
        # 估计通道宽度（左+右距离的近似）
        corridor_width = left_dist + right_dist
        
        # 狭窄空间检测
        is_narrow = min(left_dist, center_dist, right_dist) < narrow_threshold
        
        # 通道检测：中央远，两侧近
        side_min = min(left_dist, right_dist)
        is_corridor = (center_dist > side_min * corridor_ratio and 
                       side_min < 1.5 and  # 两侧确实有墙
                       center_dist > 0.5)   # 但前方可以走
        
        return is_corridor, is_narrow, corridor_width
    
    def get_point_depth(
        self, 
        depth_image: np.ndarray, 
        point: Tuple[int, int],
        window_size: int = 11
    ) -> float:
        """获取指定点的深度值"""
        depth = self._convert_to_meters(depth_image)
        H, W = depth.shape
        
        x, y = point
        half = window_size // 2
        
        x1 = max(0, x - half)
        x2 = min(W, x + half + 1)
        y1 = max(0, y - half)
        y2 = min(H, y + half + 1)
        
        window = depth[y1:y2, x1:x2]
        valid = window[(window > self.min_range) & (window < self.max_range)]
        
        if len(valid) > 0:
            return float(np.median(valid))
        return -1.0
    
    def get_bbox_depth(
        self,
        depth_image: np.ndarray,
        bbox: Tuple[int, int, int, int],
        use_center: bool = True
    ) -> float:
        """获取边界框区域的深度"""
        if use_center:
            cx = (bbox[0] + bbox[2]) // 2
            cy = (bbox[1] + bbox[3]) // 2
            return self.get_point_depth(depth_image, (cx, cy))
        
        depth = self._convert_to_meters(depth_image)
        x1, y1, x2, y2 = bbox
        
        H, W = depth.shape
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(W, x2)
        y2 = min(H, y2)
        
        region = depth[y1:y2, x1:x2]
        valid = region[(region > self.min_range) & (region < self.max_range)]
        
        if len(valid) > 0:
            return float(np.percentile(valid, 20))
        return -1.0
    
    def compute_obstacle_penalty(
        self, 
        obstacle_info: ObstacleInfo,
        penalty_scale: float = 2.0
    ) -> float:
        """计算障碍物惩罚值"""
        if obstacle_info.min_distance >= self.min_safe_distance:
            return 0.0
        
        danger_ratio = 1.0 - (obstacle_info.min_distance / self.min_safe_distance)
        danger_ratio = np.clip(danger_ratio, 0.0, 1.0)
        
        return -penalty_scale * (danger_ratio ** 2)
    
    def get_free_direction(self, obstacle_info: ObstacleInfo) -> str:
        """获取相对安全的行驶方向"""
        distances = {
            'left': obstacle_info.left_distance,
            'center': obstacle_info.center_distance,
            'right': obstacle_info.right_distance
        }
        
        if max(distances.values()) < self.collision_distance:
            return "stop"
        
        return max(distances, key=distances.get)
    
    def _convert_to_meters(self, depth: np.ndarray) -> np.ndarray:
        """将深度图转换为米"""
        if depth.dtype == np.uint16:
            return depth.astype(np.float32) / 1000.0
        return depth.astype(np.float32)
    
    def _safe_percentile(self, arr: np.ndarray, percentile: float) -> float:
        """安全计算分位数"""
        if len(arr) == 0:
            return self.max_range
        return float(np.percentile(arr, percentile))
    
    def visualize_depth(
        self, 
        depth_image: np.ndarray,
        obstacle_info: Optional[ObstacleInfo] = None
    ) -> np.ndarray:
        """可视化深度图"""
        import cv2
        
        depth = self._convert_to_meters(depth_image)
        
        depth_clipped = np.clip(depth, 0, self.max_range)
        depth_norm = (depth_clipped / self.max_range * 255).astype(np.uint8)
        
        depth_color = cv2.applyColorMap(depth_norm, cv2.COLORMAP_JET)
        
        invalid_mask = (depth < self.min_range) | (depth > self.max_range)
        depth_color[invalid_mask] = [0, 0, 0]
        
        if obstacle_info:
            info_text = [
                f"Min: {obstacle_info.min_distance:.2f}m",
                f"Risk: {'YES' if obstacle_info.is_collision_risk else 'NO'}",
            ]
            
            color = (0, 0, 255) if obstacle_info.is_collision_risk else (0, 255, 0)
            for i, text in enumerate(info_text):
                cv2.putText(depth_color, text, (10, 20 + i * 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        return depth_color
    
    def visualize_ground_filter(
        self, 
        depth_image: np.ndarray,
        obstacle_info: Optional[ObstacleInfo] = None
    ) -> np.ndarray:
        """
        可视化地面过滤效果
        
        生成一张显示地面/障碍物分类的图像：
        - 绿色: 被识别为地面的点（已过滤）
        - 红色: 被识别为障碍物的点
        - 黑色: 无效深度
        
        Args:
            depth_image: 深度图 (H, W)
            obstacle_info: 障碍物信息（可选，用于显示统计）
        
        Returns:
            可视化图像 (H, W, 3) BGR 格式
        """
        import cv2
        
        depth = self._convert_to_meters(depth_image)
        H, W = depth.shape
        
        # 调试：检查深度值范围
        non_zero_depth = depth[depth > 0]
        depth_stats = {
            'min': float(non_zero_depth.min()) if len(non_zero_depth) > 0 else 0,
            'max': float(non_zero_depth.max()) if len(non_zero_depth) > 0 else 0,
            'mean': float(non_zero_depth.mean()) if len(non_zero_depth) > 0 else 0,
            'non_zero_count': len(non_zero_depth),
            'total_pixels': H * W,
        }
        
        # 创建可视化图像
        vis_img = np.zeros((H, W, 3), dtype=np.uint8)
        
        # 有效深度范围
        valid_mask = (depth > self.min_range) & (depth < self.max_range)
        valid_count = np.sum(valid_mask)
        
        if self.enable_ground_filter:
            # 计算地面掩码
            ground_mask = self.compute_ground_mask(depth)
            obstacle_mask = valid_mask & (~ground_mask)
            
            # 绿色 = 地面
            vis_img[ground_mask] = [0, 180, 0]  # BGR: 绿色
            
            # 红色 = 障碍物，颜色深浅表示距离
            obstacle_depths = depth[obstacle_mask]
            if len(obstacle_depths) > 0:
                # 归一化障碍物深度到颜色强度
                depth_norm = np.zeros_like(depth)
                depth_norm[obstacle_mask] = 1.0 - (depth[obstacle_mask] / self.max_range)
                depth_norm = np.clip(depth_norm, 0, 1)
                
                # 红色通道强度（近的更亮）
                vis_img[obstacle_mask, 2] = (50 + 205 * depth_norm[obstacle_mask]).astype(np.uint8)
                vis_img[obstacle_mask, 1] = 0
                vis_img[obstacle_mask, 0] = 0
        else:
            # 不启用地面过滤时，所有有效点显示为深度热图
            depth_norm = np.clip(depth / self.max_range, 0, 1)
            vis_img[valid_mask] = (255 * (1 - depth_norm[valid_mask])).astype(np.uint8)[:, np.newaxis] * np.array([0, 0, 1])
        
        # 叠加深度图轮廓（边缘检测）
        if np.any(valid_mask):
            depth_8bit = ((1 - np.clip(depth / self.max_range, 0, 1)) * 255).astype(np.uint8)
            edges = cv2.Canny(depth_8bit, 50, 150)
            vis_img[edges > 0] = [255, 255, 255]  # 白色边缘
        
        # 添加文字信息
        info_lines = [
            f"Ground Filter: {'ON' if self.enable_ground_filter else 'OFF'}",
            f"Cam H: {self.camera_height:.2f}m, Pitch: {self.camera_pitch:.1f}deg",
            f"Ground Thresh: {self.ground_height_threshold:.2f}m",
            f"Valid pixels: {valid_count}/{H*W} ({100*valid_count/(H*W):.1f}%)",
            f"Depth range: {depth_stats['min']:.2f}-{depth_stats['max']:.2f}m",
        ]
        
        if obstacle_info:
            info_lines.extend([
                f"Obstacle Min: {obstacle_info.min_distance:.2f}m",
                f"Path Min: {obstacle_info.path_min_distance:.2f}m",
                f"Risk: {'YES' if obstacle_info.is_collision_risk else 'NO'}",
            ])
        
        for i, text in enumerate(info_lines):
            cv2.putText(vis_img, text, (10, 20 + i * 18),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # 添加图例
        legend_y = H - 60
        cv2.rectangle(vis_img, (10, legend_y), (30, legend_y + 15), (0, 180, 0), -1)
        cv2.putText(vis_img, "Ground (filtered)", (35, legend_y + 12),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        
        cv2.rectangle(vis_img, (10, legend_y + 20), (30, legend_y + 35), (0, 0, 200), -1)
        cv2.putText(vis_img, "Obstacle", (35, legend_y + 32),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        
        return vis_img
    
    def get_ground_filter_stats(self, depth_image: np.ndarray) -> dict:
        """
        获取地面过滤统计信息
        
        用于调试和参数调整。
        
        Args:
            depth_image: 深度图
        
        Returns:
            统计信息字典
        """
        depth = self._convert_to_meters(depth_image)
        
        valid_mask = (depth > self.min_range) & (depth < self.max_range)
        total_valid = np.sum(valid_mask)
        
        if self.enable_ground_filter and total_valid > 0:
            ground_mask = self.compute_ground_mask(depth)
            obstacle_mask = valid_mask & (~ground_mask)
            
            ground_count = np.sum(ground_mask)
            obstacle_count = np.sum(obstacle_mask)
            
            # 计算障碍物最小距离
            obstacle_depths = depth[obstacle_mask]
            obstacle_min = float(np.percentile(obstacle_depths, 1)) if len(obstacle_depths) > 0 else self.max_range
            
            # 计算原始最小距离（不过滤地面）
            all_depths = depth[valid_mask]
            raw_min = float(np.percentile(all_depths, 1)) if len(all_depths) > 0 else self.max_range
            
            return {
                'enable_ground_filter': True,
                'total_valid_pixels': int(total_valid),
                'ground_pixels': int(ground_count),
                'obstacle_pixels': int(obstacle_count),
                'ground_ratio': float(ground_count / total_valid),
                'obstacle_ratio': float(obstacle_count / total_valid),
                'raw_min_distance': raw_min,
                'filtered_min_distance': obstacle_min,
                'distance_improvement': raw_min - obstacle_min if obstacle_min < raw_min else 0,
            }
        else:
            return {
                'enable_ground_filter': False,
                'total_valid_pixels': int(total_valid),
            }
    
    def visualize_gradient_detection(
        self, 
        depth_image: np.ndarray,
        obstacle_info: Optional[ObstacleInfo] = None
    ) -> np.ndarray:
        """
        可视化深度梯度障碍物检测效果
        
        生成一张显示梯度检测结果的图像：
        - 红色: 障碍物边缘（深度突变点）
        - 黄色: 障碍物区域（边缘扩展后）
        - 绿色: 平滑区域（地面/斜坡）
        - 蓝色深浅: 其他有效深度（表示距离）
        
        Args:
            depth_image: 深度图 (H, W)
            obstacle_info: 障碍物信息（可选，用于显示统计）
        
        Returns:
            可视化图像 (H, W, 3) BGR 格式
        """
        import cv2
        
        depth = self._convert_to_meters(depth_image)
        H, W = depth.shape
        
        # 1. 计算垂直和水平梯度
        grad_y = np.gradient(depth, axis=0)  # 垂直梯度
        grad_x = np.gradient(depth, axis=1)  # 水平梯度
        
        # 2. 有效深度掩码
        valid_mask = (depth > self.min_range) & (depth < self.max_range)
        
        # 【优化】梯度统计使用采样近似（节省约20ms）
        # 只在有效区域采样 1000 个点计算统计
        sample_size = min(1000, np.sum(valid_mask))
        if sample_size > 100:
            # 随机采样索引
            valid_indices = np.where(valid_mask.ravel())[0]
            sample_idx = np.random.choice(valid_indices, sample_size, replace=False)
            grad_y_sample = grad_y.ravel()[sample_idx]
            grad_x_sample = grad_x.ravel()[sample_idx]
            grad_y_min, grad_y_max = float(np.min(grad_y_sample)), float(np.max(grad_y_sample))
            grad_x_min, grad_x_max = float(np.min(grad_x_sample)), float(np.max(grad_x_sample))
        else:
            grad_y_min, grad_y_max = 0, 0
            grad_x_min, grad_x_max = 0, 0
        
        # 3. 障碍物边缘（深度突变）- 检测任一方向的深度突变
        gradient_threshold_y = 0.05  # 垂直阈值
        gradient_threshold_x = 0.15  # 水平阈值（更大，过滤噪声）
        
        # 垂直边缘：深度从上往下突然变近（检测水平障碍物的顶部）
        edge_vertical = (grad_y < -gradient_threshold_y) & valid_mask
        # 水平边缘：深度左右方向突然变化（检测垂直障碍物的侧边）
        edge_horizontal = (np.abs(grad_x) > gradient_threshold_x) & valid_mask
        
        # 排除图像下方 20% 区域（主要是地面）
        ground_cutoff = int(H * 0.8)
        edge_vertical[ground_cutoff:, :] = False
        edge_horizontal[ground_cutoff:, :] = False
        
        # 合并：任一方向检测到边缘
        obstacle_edge = edge_vertical | edge_horizontal
        
        # 4. 扩展后的障碍物区域 - 【优化】使用 cv2.dilate 替代 scipy（更快）
        kernel = np.ones((5, 5), np.uint8)
        obstacle_edge_uint8 = obstacle_edge.astype(np.uint8) * 255
        obstacle_region = cv2.dilate(obstacle_edge_uint8, kernel, iterations=1) > 0
        obstacle_region = obstacle_region & valid_mask
        
        # 5. 创建深度热图 - 使用 JET colormap 显示深度差异
        # 【优化】使用固定范围替代 np.percentile（节省约 5ms）
        depth_norm = np.zeros_like(depth, dtype=np.uint8)
        if np.any(valid_mask):
            # 使用固定的显示范围 [0.3m, 5m]，避免每帧计算 percentile
            d_min, d_max = 0.3, 5.0
            depth_scaled = (depth - d_min) / (d_max - d_min)
            depth_scaled = np.clip(depth_scaled, 0, 1)
            depth_norm = (depth_scaled * 255).astype(np.uint8)
        
        # 应用 JET colormap（蓝=近，红=远）
        vis_img = cv2.applyColorMap(depth_norm, cv2.COLORMAP_JET)
        
        # 无效区域设为黑色
        vis_img[~valid_mask] = [0, 0, 0]
        
        # 6. 在障碍物位置叠加高亮 - 【优化】使用 cv2.dilate
        # 用品红色边框标记障碍物边缘
        kernel_small = np.ones((3, 3), np.uint8)
        edge_dilated = cv2.dilate(obstacle_edge_uint8, kernel_small, iterations=1) > 0
        edge_outline = edge_dilated & (~obstacle_edge)
        vis_img[obstacle_edge] = [255, 0, 255]  # 品红色 = 障碍物边缘
        vis_img[edge_outline] = [255, 255, 0]   # 青色 = 边缘轮廓
        
        # 7. 绘制 3D 投影区域（动态边界线 + 水平距离标注，限制在 3m 内）
        # 【优化】：预计算行深度，避免重复遍历
        # 【v11.1】车身半宽增加安全裕度：0.30 → 0.38m
        robot_half_width = 0.38  # 米（与 get_gradient_obstacle_distance 保持一致）
        fov_h_rad = np.radians(87.0)  # D435i 水平 FOV
        center_x = W // 2
        max_display_depth = 3.0  # 最大显示深度
        
        # 【优化】一次性预计算所有行的中心深度（每3行采样）
        row_center_start = int(W * 0.4)
        row_center_end = int(W * 0.6)
        y_start = int(H * 0.3)
        y_end = int(H * 0.95)
        
        row_depths_cache = {}  # y -> median_depth
        for y in range(y_start, H, 3):  # 每3行采样
            row_depths = depth[y, row_center_start:row_center_end]
            valid_depths_row = row_depths[(row_depths > self.min_range) & (row_depths < self.max_range)]
            if len(valid_depths_row) > 5:
                row_depths_cache[y] = float(np.median(valid_depths_row))
        
        # === 动态边界线（3m 内） ===
        left_points = []
        right_points = []
        min_y_boundary = H  # 记录边界线最高的 y 坐标（最远深度）
        
        for y, row_depth in sorted(row_depths_cache.items()):
            if row_depth <= max_display_depth:
                angle = np.arctan(robot_half_width / max(row_depth, 0.1))
                pixel_offset = int(angle / (fov_h_rad / 2) * (W / 2))
                
                x_left = max(center_x - pixel_offset, 0)
                x_right = min(center_x + pixel_offset, W - 1)
                
                left_points.append((x_left, y))
                right_points.append((x_right, y))
                min_y_boundary = min(min_y_boundary, y)
        
        # 绘制边界曲线（半透明白色）
        if len(left_points) > 1:
            for i in range(len(left_points) - 1):
                cv2.line(vis_img, left_points[i], left_points[i+1], (180, 180, 180), 1)
                cv2.line(vis_img, right_points[i], right_points[i+1], (180, 180, 180), 1)
        
        # === 水平距离标注线（使用预计算的缓存） ===
        target_distances = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
        
        for target_d in target_distances:
            best_y = None
            best_diff = float('inf')
            
            # 从缓存中查找最接近目标深度的行
            for y, row_depth in row_depths_cache.items():
                if y < y_end:
                    diff = abs(row_depth - target_d)
                    if diff < best_diff and diff < 0.2:  # 允许 0.2m 误差
                        best_diff = diff
                        best_y = y
            
            if best_y is not None:
                angle = np.arctan(robot_half_width / target_d)
                pixel_offset = int(angle / (fov_h_rad / 2) * (W / 2))
                
                x_left = max(center_x - pixel_offset, 0)
                x_right = min(center_x + pixel_offset, W - 1)
                
                # 绘制水平线（白色，较粗）
                cv2.line(vis_img, (x_left, best_y), (x_right, best_y), (255, 255, 255), 2)
                cv2.putText(vis_img, f"{target_d}m", (x_right + 5, best_y + 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        
        # 绘制中心线（跟随边界线长度，但不超过中心高度）
        center_line_top = max(min_y_boundary, H // 2)
        cv2.line(vis_img, (center_x, center_line_top), (center_x, H - 5), (150, 150, 150), 1)
        
        # 添加文字信息
        edge_v_count = np.sum(edge_vertical)
        edge_h_count = np.sum(edge_horizontal)
        edge_count = np.sum(obstacle_edge)
        
        info_lines = [
            "Gradient Obstacle Detection",
            f"Grad Y: [{grad_y_min:.3f}, {grad_y_max:.3f}] thr:{gradient_threshold_y}",
            f"Grad X: [{grad_x_min:.3f}, {grad_x_max:.3f}] thr:{gradient_threshold_x}",
            f"V-edge: {edge_v_count}, H-edge: {edge_h_count}",
        ]
        
        if obstacle_info:
            info_lines.extend([
                f"Obstacle Dist: {obstacle_info.gradient_obstacle_distance:.2f}m",
                f"Risk: {'YES' if obstacle_info.is_collision_risk else 'NO'}",
            ])
        
        for i, text in enumerate(info_lines):
            cv2.putText(vis_img, text, (10, 20 + i * 18),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # 添加深度范围色条
        colorbar_x = W - 30
        for i in range(100):
            y = H - 120 + i
            val = int(255 * (1 - i / 100))
            color = cv2.applyColorMap(np.array([[val]], dtype=np.uint8), cv2.COLORMAP_JET)[0, 0].tolist()
            cv2.line(vis_img, (colorbar_x, y), (colorbar_x + 15, y), color, 1)
        cv2.putText(vis_img, "Far", (colorbar_x - 2, H - 125), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
        cv2.putText(vis_img, "Near", (colorbar_x - 5, H - 15), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
        
        # 添加图例
        legend_y = H - 50
        cv2.rectangle(vis_img, (10, legend_y), (25, legend_y + 12), (255, 0, 255), -1)
        cv2.putText(vis_img, "Obstacle Edge", (30, legend_y + 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
        
        cv2.rectangle(vis_img, (10, legend_y + 16), (25, legend_y + 28), (255, 255, 0), -1)
        cv2.putText(vis_img, "Edge Outline", (30, legend_y + 26),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
        
        return vis_img
