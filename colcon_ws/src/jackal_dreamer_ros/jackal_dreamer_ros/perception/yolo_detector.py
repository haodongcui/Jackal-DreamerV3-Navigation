#!/usr/bin/env python3
"""
YOLO 目标检测器

使用 YOLOv8/v11 进行目标检测，支持自定义目标类别。
用于检测导航目标点（如标记物、锥桶等）。
"""

import numpy as np
from dataclasses import dataclass
from typing import List, Optional, Tuple
from pathlib import Path


@dataclass
class Detection:
    """检测结果"""
    class_id: int           # 类别ID
    class_name: str         # 类别名称
    confidence: float       # 置信度 [0, 1]
    bbox: Tuple[int, int, int, int]  # 边界框 (x1, y1, x2, y2)
    center: Tuple[int, int] # 中心点 (cx, cy)
    area: int               # 面积 (像素)
    
    @property
    def width(self) -> int:
        return self.bbox[2] - self.bbox[0]
    
    @property
    def height(self) -> int:
        return self.bbox[3] - self.bbox[1]


class YOLODetector:
    """
    YOLO 目标检测器
    
    支持：
    - YOLOv8/v11 模型
    - 自定义目标类别过滤
    - GPU/CPU 推理
    """
    
    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        target_classes: Optional[List[str]] = None,
        confidence_threshold: float = 0.5,
        device: str = "auto",
        img_size: int = 640
    ):
        """
        初始化 YOLO 检测器
        
        Args:
            model_path: YOLO 模型路径（.pt 文件）
            target_classes: 目标类别列表（None 表示检测所有类别）
            confidence_threshold: 置信度阈值
            device: 推理设备 ("auto", "cuda", "cpu")
            img_size: 推理图像大小
        """
        self.model_path = model_path
        self.target_classes = target_classes
        self.confidence_threshold = confidence_threshold
        self.img_size = img_size
        self.device = device
        
        self.model = None
        self._class_names = {}
        self._target_class_ids = None
        self._initialized = False
    
    def _resolve_model_path(self, model_path: str) -> Optional[Path]:
        """
        解析模型路径，支持相对路径和绝对路径
        
        Args:
            model_path: 模型路径（可以是相对路径或绝对路径）
            
        Returns:
            解析后的路径，如果文件不存在返回 None
        """
        path = Path(model_path)
        
        # 如果是绝对路径且存在，直接返回
        if path.is_absolute():
            return path if path.exists() else None
        
        # 尝试多个基础目录
        project_root = None
        for parent in Path(__file__).resolve().parents:
            if (parent / "configs").exists() and (parent / "scripts").exists():
                project_root = parent
                break

        search_paths = [
            # 当前工作目录
            Path.cwd() / model_path,
        ]
        if project_root is not None:
            search_paths.append(project_root / model_path)
            search_paths.append(project_root / "yolo" / "weights" / model_path)
        
        for search_path in search_paths:
            if search_path.exists():
                print(f"找到模型文件: {search_path}")
                return search_path
        
        # 如果是标准预训练模型名称（如 yolov8n.pt），让 ultralytics 自动下载
        if model_path in ["yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "yolov8l.pt", "yolov8x.pt",
                         "yolov11n.pt", "yolov11s.pt", "yolov11m.pt", "yolov11l.pt", "yolov11x.pt"]:
            return Path(model_path)  # 返回原路径，让 ultralytics 处理
        
        return None
        
    def initialize(self) -> bool:
        """
        初始化模型（延迟加载）
        
        Returns:
            是否初始化成功
        """
        if self._initialized:
            return True
            
        try:
            from ultralytics import YOLO
            
            # 解析模型路径
            model_file = self._resolve_model_path(self.model_path)
            if model_file is None:
                print(f"模型文件不存在: {self.model_path}")
                print("尝试使用预训练模型: yolov8n.pt")
                self.model_path = "yolov8n.pt"
            else:
                self.model_path = str(model_file)
            
            # 加载模型
            print(f"加载 YOLO 模型: {self.model_path}")
            self.model = YOLO(self.model_path)
            
            # 设置设备
            if self.device == "auto":
                import torch
                self.device = "cuda" if torch.cuda.is_available() else "cpu"
            
            print(f"YOLO 设备: {self.device}")
            
            # 获取类别名称
            self._class_names = self.model.names
            print(f"支持的类别: {list(self._class_names.values())}")
            
            # 映射目标类别到ID
            if self.target_classes:
                self._target_class_ids = []
                for class_name in self.target_classes:
                    for class_id, name in self._class_names.items():
                        if name.lower() == class_name.lower():
                            self._target_class_ids.append(class_id)
                            break
                
                if self._target_class_ids:
                    print(f"目标类别: {self.target_classes} -> IDs: {self._target_class_ids}")
                else:
                    print(f"⚠ 未找到目标类别 {self.target_classes}，将检测所有类别")
                    self._target_class_ids = None
            
            # 预热：运行一次推理以编译 CUDA kernel
            print("预热 YOLO 模型（首次推理较慢）...")
            import numpy as np
            dummy_img = np.zeros((480, 640, 3), dtype=np.uint8)
            _ = self.model(dummy_img, device=self.device, imgsz=self.img_size, verbose=False)
            print("✓ YOLO 预热完成")
            
            self._initialized = True
            return True
            
        except ImportError:
            print("❌ ultralytics 未安装！")
            print("请运行: pip install ultralytics")
            return False
        except Exception as e:
            print(f"❌ YOLO 初始化失败: {e}")
            return False
    
    def detect(self, image: np.ndarray, verbose: bool = False) -> List[Detection]:
        """
        检测图像中的目标
        
        Args:
            image: RGB 图像 (H, W, 3)
            verbose: 是否打印详细信息
        
        Returns:
            检测结果列表
        """
        if not self._initialized:
            if not self.initialize():
                return []
        
        # 运行推理
        results = self.model(
            image,
            conf=self.confidence_threshold,
            device=self.device,
            imgsz=self.img_size,
            verbose=verbose,
            classes=self._target_class_ids
        )
        
        detections = []
        
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
                
            for i in range(len(boxes)):
                # 获取边界框
                xyxy = boxes.xyxy[i].cpu().numpy().astype(int)
                x1, y1, x2, y2 = xyxy
                
                # 获取类别和置信度
                class_id = int(boxes.cls[i].cpu().numpy())
                confidence = float(boxes.conf[i].cpu().numpy())
                class_name = self._class_names.get(class_id, f"class_{class_id}")
                
                # 计算中心点
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                
                # 计算面积
                area = (x2 - x1) * (y2 - y1)
                
                detection = Detection(
                    class_id=class_id,
                    class_name=class_name,
                    confidence=confidence,
                    bbox=(x1, y1, x2, y2),
                    center=(cx, cy),
                    area=area
                )
                detections.append(detection)
        
        # 按面积排序
        detections.sort(key=lambda d: d.area, reverse=True)
        
        return detections
    
    def detect_target(self, image: np.ndarray) -> Optional[Detection]:
        """
        检测最可能的目标点
        
        策略：选择面积最大（最近）且置信度最高的目标
        """
        detections = self.detect(image)
        
        if not detections:
            return None
        
        detections.sort(key=lambda d: d.area * d.confidence, reverse=True)
        return detections[0]
    
    def draw_detections(
        self, 
        image: np.ndarray, 
        detections: List[Detection],
        color: Tuple[int, int, int] = (0, 255, 0),
        thickness: int = 2
    ) -> np.ndarray:
        """在图像上绘制检测结果"""
        import cv2
        
        result = image.copy()
        
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            cx, cy = det.center
            
            cv2.rectangle(result, (x1, y1), (x2, y2), color, thickness)
            cv2.circle(result, (cx, cy), 5, (255, 0, 0), -1)
            
            label = f"{det.class_name}: {det.confidence:.2f}"
            cv2.putText(result, label, (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        return result
    
    @property
    def is_initialized(self) -> bool:
        return self._initialized
    
    @property
    def class_names(self) -> dict:
        return self._class_names.copy()
