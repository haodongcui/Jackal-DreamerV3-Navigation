#!/usr/bin/env python3
"""
帧堆叠模块

将多帧图像堆叠成单个观测，让模型能够直接"看到"运动信息。
"""

import numpy as np
from collections import deque
from typing import Tuple, Optional
import cv2


class FrameStack:
    """
    帧堆叠器
    
    将最近 N 帧图像堆叠在一起，作为模型的输入。
    这样模型可以直接从输入中感知运动。
    
    示例：
        stack_size=3, include_depth=False: (H, W, 3*3) = (H, W, 9)  # RGB 堆叠
        stack_size=3, include_depth=True:  (H, W, 4*3) = (H, W, 12) # RGBD 堆叠
    """
    
    def __init__(
        self,
        stack_size: int = 3,
        image_size: Tuple[int, int] = (64, 64),
        grayscale: bool = False,
        include_depth: bool = False,
        max_depth: float = 10.0,
    ):
        """
        Args:
            stack_size: 堆叠的帧数
            image_size: 图像尺寸 (H, W)
            grayscale: 是否转为灰度图（减少通道数）
            include_depth: 是否包含深度图通道
            max_depth: 深度归一化的最大值（米）
        """
        self.stack_size = stack_size
        self.image_size = image_size
        self.grayscale = grayscale
        self.include_depth = include_depth
        self.max_depth = max_depth
        
        # 计算每帧通道数
        if grayscale:
            self.rgb_channels = 1
        else:
            self.rgb_channels = 3
        
        if include_depth:
            self.channels_per_frame = self.rgb_channels + 1  # RGB/Gray + Depth
        else:
            self.channels_per_frame = self.rgb_channels
        
        self.total_channels = stack_size * self.channels_per_frame
        
        # 帧缓冲区
        self._buffer: deque = deque(maxlen=stack_size)
        self._initialized = False
    
    def reset(self):
        """重置帧缓冲区"""
        self._buffer.clear()
        self._initialized = False
    
    def _preprocess_rgb(self, frame: np.ndarray) -> np.ndarray:
        """预处理 RGB 图像"""
        # 调整尺寸
        if frame.shape[:2] != self.image_size:
            frame = cv2.resize(frame, self.image_size[::-1], interpolation=cv2.INTER_AREA)
        
        # 转灰度
        if self.grayscale and len(frame.shape) == 3 and frame.shape[2] == 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
            frame = frame[:, :, np.newaxis]
        
        return frame.astype(np.uint8)
    
    def _preprocess_depth(self, depth: np.ndarray) -> np.ndarray:
        """
        预处理深度图
        
        将 float32 深度图（单位：米）转换为 uint8
        """
        # 调整尺寸
        if depth.shape[:2] != self.image_size:
            depth = cv2.resize(depth, self.image_size[::-1], interpolation=cv2.INTER_NEAREST)
        
        # 处理无效值（NaN, Inf）
        depth = np.nan_to_num(depth, nan=0.0, posinf=self.max_depth, neginf=0.0)
        
        # 归一化到 [0, 255]
        depth_normalized = np.clip(depth / self.max_depth, 0.0, 1.0)
        depth_uint8 = (depth_normalized * 255).astype(np.uint8)
        
        # 确保形状为 (H, W, 1)
        if len(depth_uint8.shape) == 2:
            depth_uint8 = depth_uint8[:, :, np.newaxis]
        
        return depth_uint8
    
    def add_frame(
        self,
        frame: np.ndarray,
        depth: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        添加新帧并返回堆叠结果
        
        Args:
            frame: RGB 图像 (H, W, 3) 或灰度图 (H, W)
            depth: 深度图 (H, W)，float32，单位米。仅当 include_depth=True 时需要
        
        Returns:
            堆叠后的图像 (H, W, stack_size * channels_per_frame)
        """
        rgb_processed = self._preprocess_rgb(frame)
        
        if self.include_depth:
            if depth is None:
                # 如果未提供深度图，使用零填充
                depth_processed = np.zeros((*self.image_size, 1), dtype=np.uint8)
            else:
                depth_processed = self._preprocess_depth(depth)
            # 拼接 RGB 和深度
            combined = np.concatenate([rgb_processed, depth_processed], axis=-1)
        else:
            combined = rgb_processed
        
        # 初始化时用同一帧填充
        if not self._initialized:
            for _ in range(self.stack_size):
                self._buffer.append(combined.copy())
            self._initialized = True
        else:
            self._buffer.append(combined)
        
        # 堆叠所有帧
        stacked = np.concatenate(list(self._buffer), axis=-1)
        return stacked
    
    def get_stacked(self) -> Optional[np.ndarray]:
        """获取当前堆叠结果（不添加新帧）"""
        if not self._initialized:
            return None
        return np.concatenate(list(self._buffer), axis=-1)
    
    @property
    def output_shape(self) -> Tuple[int, int, int]:
        """输出形状"""
        return (*self.image_size, self.total_channels)
    
    def get_channel_info(self) -> str:
        """获取通道信息描述"""
        if self.include_depth:
            if self.grayscale:
                return f"{self.stack_size} 帧 × (Gray+Depth) = {self.total_channels} 通道"
            else:
                return f"{self.stack_size} 帧 × (RGB+Depth) = {self.total_channels} 通道"
        else:
            if self.grayscale:
                return f"{self.stack_size} 帧 × Gray = {self.total_channels} 通道"
            else:
                return f"{self.stack_size} 帧 × RGB = {self.total_channels} 通道"


class MotionAwareObservation:
    """
    运动感知观测生成器
    
    生成包含运动信息的观测：
    1. 当前帧 RGB
    2. 帧差图（运动区域）
    3. 可选：光流
    """
    
    def __init__(
        self,
        image_size: Tuple[int, int] = (64, 64),
        include_flow: bool = False,
        include_diff: bool = True,
        diff_threshold: int = 10,
    ):
        """
        Args:
            image_size: 图像尺寸
            include_flow: 是否包含光流
            include_diff: 是否包含帧差图
            diff_threshold: 帧差阈值
        """
        self.image_size = image_size
        self.include_flow = include_flow
        self.include_diff = include_diff
        self.diff_threshold = diff_threshold
        
        self._prev_frame: Optional[np.ndarray] = None
        self._prev_gray: Optional[np.ndarray] = None
    
    def reset(self):
        """重置状态"""
        self._prev_frame = None
        self._prev_gray = None
    
    def process(self, frame: np.ndarray) -> dict:
        """
        处理一帧，生成运动感知观测
        
        Args:
            frame: RGB 图像 (H, W, 3)
        
        Returns:
            字典包含:
            - 'image': 当前帧 (64, 64, 3)
            - 'motion_diff': 帧差图 (64, 64, 1)，如果启用
            - 'optical_flow': 光流 (64, 64, 2)，如果启用
        """
        # 调整尺寸
        if frame.shape[:2] != self.image_size:
            frame = cv2.resize(frame, self.image_size[::-1], interpolation=cv2.INTER_AREA)
        
        result = {'image': frame.astype(np.uint8)}
        
        # 转灰度（用于计算运动）
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        
        # 帧差图
        if self.include_diff:
            if self._prev_gray is not None:
                diff = cv2.absdiff(gray, self._prev_gray)
                # 阈值化
                _, diff_thresh = cv2.threshold(diff, self.diff_threshold, 255, cv2.THRESH_BINARY)
                # 归一化到 [0, 1]
                diff_norm = diff_thresh.astype(np.float32) / 255.0
                result['motion_diff'] = diff_norm[:, :, np.newaxis]
            else:
                result['motion_diff'] = np.zeros((*self.image_size, 1), dtype=np.float32)
        
        # 光流
        if self.include_flow:
            if self._prev_gray is not None:
                flow = cv2.calcOpticalFlowFarneback(
                    self._prev_gray, gray,
                    None,
                    pyr_scale=0.5, levels=3, winsize=15,
                    iterations=3, poly_n=5, poly_sigma=1.2,
                    flags=0
                )
                # 归一化光流（假设最大运动 20 像素）
                flow_norm = np.clip(flow / 20.0, -1.0, 1.0).astype(np.float32)
                result['optical_flow'] = flow_norm
            else:
                result['optical_flow'] = np.zeros((*self.image_size, 2), dtype=np.float32)
        
        # 更新前一帧
        self._prev_frame = frame.copy()
        self._prev_gray = gray.copy()
        
        return result


class TemporalObservationBuilder:
    """
    时序观测构建器
    
    组合多种时序信息，构建丰富的观测空间。
    
    观测空间设计（推荐配置）：
    
    方案 1 - 单帧 RGB（基础）:
        image: (64, 64, 3)
    
    方案 2 - 单帧 RGBD（深度感知）:
        image: (64, 64, 4)  # RGB + Depth
    
    方案 3 - 帧堆叠 RGB（运动感知）:
        image: (64, 64, 9)  # 3 帧 RGB 堆叠
    
    方案 4 - 帧堆叠 RGBD（完整感知）:
        image: (64, 64, 12) # 3 帧 RGBD 堆叠
        
    方案 5 - RGB + 运动差分（轻量运动）:
        image: (64, 64, 3)       # 当前帧
        motion_diff: (64, 64, 1) # 帧差图
    """
    
    def __init__(
        self,
        mode: str = "frame_stack",
        stack_size: int = 3,
        image_size: Tuple[int, int] = (64, 64),
        include_depth: bool = False,
        max_depth: float = 10.0,
    ):
        """
        Args:
            mode: 观测模式
                - "single": 单帧（原始模式）
                - "frame_stack": 帧堆叠
                - "rgb_motion": RGB + 运动差分
                - "full": 帧堆叠 + 运动差分
            stack_size: 堆叠帧数（仅 frame_stack 和 full 模式）
            image_size: 图像尺寸
            include_depth: 是否包含深度图
            max_depth: 深度归一化最大值（米）
        """
        self.mode = mode
        self.stack_size = stack_size
        self.image_size = image_size
        self.include_depth = include_depth
        self.max_depth = max_depth
        
        # 初始化组件
        if mode in ["frame_stack", "full"]:
            self.frame_stacker = FrameStack(
                stack_size=stack_size,
                image_size=image_size,
                grayscale=False,
                include_depth=include_depth,
                max_depth=max_depth,
            )
        elif mode == "single" and include_depth:
            # 单帧 RGBD 模式也需要帧堆叠器（stack_size=1）
            self.frame_stacker = FrameStack(
                stack_size=1,
                image_size=image_size,
                grayscale=False,
                include_depth=True,
                max_depth=max_depth,
            )
        else:
            self.frame_stacker = None
        
        if mode in ["rgb_motion", "full"]:
            self.motion_processor = MotionAwareObservation(
                image_size=image_size,
                include_flow=False,
                include_diff=True,
            )
        else:
            self.motion_processor = None
    
    def reset(self):
        """重置所有组件"""
        if self.frame_stacker:
            self.frame_stacker.reset()
        if self.motion_processor:
            self.motion_processor.reset()
    
    def process(
        self,
        frame: np.ndarray,
        depth: Optional[np.ndarray] = None,
    ) -> dict:
        """
        处理一帧，生成观测
        
        Args:
            frame: RGB 图像 (H, W, 3)
            depth: 深度图 (H, W)，float32，单位米。仅当 include_depth=True 时需要
        
        Returns:
            观测字典
        """
        result = {}
        
        if self.mode == "single":
            if self.include_depth and self.frame_stacker:
                # 单帧 RGBD 模式
                stacked = self.frame_stacker.add_frame(frame, depth)
                result['image'] = stacked
            else:
                # 单帧 RGB 模式
                if frame.shape[:2] != self.image_size:
                    frame = cv2.resize(frame, self.image_size[::-1], interpolation=cv2.INTER_AREA)
                result['image'] = frame.astype(np.uint8)
        
        elif self.mode == "frame_stack":
            # 帧堆叠模式（RGB 或 RGBD）
            stacked = self.frame_stacker.add_frame(frame, depth)
            result['image'] = stacked
        
        elif self.mode == "rgb_motion":
            # RGB + 运动模式
            motion_obs = self.motion_processor.process(frame)
            result['image'] = motion_obs['image']
            result['motion_diff'] = motion_obs['motion_diff']
        
        elif self.mode == "full":
            # 完整模式（帧堆叠 + 运动差分）
            stacked = self.frame_stacker.add_frame(frame, depth)
            motion_obs = self.motion_processor.process(frame)
            result['image'] = stacked
            result['motion_diff'] = motion_obs['motion_diff']
        
        return result
    
    def get_observation_space(self) -> dict:
        """获取观测空间定义（用于模型配置）"""
        space = {}
        
        # 计算每帧通道数
        if self.include_depth:
            channels_per_frame = 4  # RGB + Depth
        else:
            channels_per_frame = 3  # RGB only
        
        if self.mode == "single":
            space['image'] = ('uint8', (*self.image_size, channels_per_frame))
        
        elif self.mode == "frame_stack":
            total_channels = self.stack_size * channels_per_frame
            space['image'] = ('uint8', (*self.image_size, total_channels))
        
        elif self.mode == "rgb_motion":
            space['image'] = ('uint8', (*self.image_size, 3))
            space['motion_diff'] = ('float32', (*self.image_size, 1))
        
        elif self.mode == "full":
            total_channels = self.stack_size * channels_per_frame
            space['image'] = ('uint8', (*self.image_size, total_channels))
            space['motion_diff'] = ('float32', (*self.image_size, 1))
        
        return space
    
    def get_channel_description(self) -> str:
        """获取通道配置描述"""
        if self.include_depth:
            base = "RGBD (4 通道/帧)"
        else:
            base = "RGB (3 通道/帧)"
        
        if self.mode == "single":
            return f"单帧 {base}"
        elif self.mode == "frame_stack":
            total = self.stack_size * (4 if self.include_depth else 3)
            return f"{self.stack_size} 帧堆叠 {base} = {total} 总通道"
        elif self.mode == "rgb_motion":
            return f"RGB + 运动差分 = 4 总通道"
        elif self.mode == "full":
            total = self.stack_size * (4 if self.include_depth else 3) + 1
            return f"{self.stack_size} 帧堆叠 {base} + 运动差分 = {total} 总通道"
        return "未知模式"
