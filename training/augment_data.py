#!/usr/bin/env python3
"""
数据增强脚本 - 镜像翻转

通过水平翻转图像并翻转方向，将数据量翻倍。
这是一种有效的数据增强方式，不会引入重复数据。

原理：
- 图像水平翻转
- goal_vector[1] 取反（左变右，右变左）
- action[1] 取反（左转变右转）

使用方法:
    python training/augment_data.py input_dir output_dir
"""

import sys
import pickle
import numpy as np
from pathlib import Path
from tqdm import tqdm
import shutil


def augment_episode(data: dict) -> dict:
    """
    对回合数据进行镜像翻转增强
    
    Args:
        data: 原始回合数据
        
    Returns:
        翻转后的回合数据
    """
    augmented = {}
    
    for key, value in data.items():
        if key == 'image':
            # 水平翻转图像 [:, :, ::-1, :]
            # 图像形状: (N, H, W, C)
            augmented[key] = np.flip(value, axis=2).copy()
            
        elif key == 'depth':
            # 深度图也水平翻转
            # 形状: (N, H, W, 1)
            augmented[key] = np.flip(value, axis=2).copy()
            
        elif key == 'goal_vector':
            # 翻转 y 分量（左右方向）
            # 形状: (N, 2) -> [x, y]
            flipped = value.copy()
            flipped[:, 1] = -flipped[:, 1]  # y 取反
            augmented[key] = flipped
            
        elif key == 'action':
            # 翻转角速度（第二个分量）
            # 形状: (N, 2) -> [linear, angular]
            flipped = value.copy()
            flipped[:, 1] = -flipped[:, 1]  # angular 取反
            augmented[key] = flipped
            
        elif key == 'velocity':
            # 翻转角速度
            if value is not None and len(value.shape) == 2 and value.shape[1] >= 2:
                flipped = value.copy()
                flipped[:, 1] = -flipped[:, 1]
                augmented[key] = flipped
            else:
                augmented[key] = value
                
        elif key == 'cmd_raw':
            # 翻转原始角速度
            if value is not None and len(value.shape) == 2 and value.shape[1] >= 2:
                flipped = value.copy()
                flipped[:, 1] = -flipped[:, 1]
                augmented[key] = flipped
            else:
                augmented[key] = value
                
        elif key == 'velocity_raw':
            # 翻转原始角速度
            if value is not None and len(value.shape) == 2 and value.shape[1] >= 2:
                flipped = value.copy()
                flipped[:, 1] = -flipped[:, 1]
                augmented[key] = flipped
            else:
                augmented[key] = value
                
        elif key == 'heading_to_target':
            # 翻转 heading
            if value is not None:
                augmented[key] = -value
            else:
                augmented[key] = value
                
        elif key == 'goal_vector_global':
            # 全局目标向量的 y 分量翻转
            if value is not None and len(value.shape) == 2 and value.shape[1] >= 2:
                flipped = value.copy()
                flipped[:, 1] = -flipped[:, 1]
                augmented[key] = flipped
            else:
                augmented[key] = value
                
        elif key == 'target_pixel_pos':
            # 翻转像素位置的 x 坐标
            if value is not None and len(value.shape) == 2 and value.shape[1] >= 2:
                flipped = value.copy()
                # 假设图像宽度为 640（或从 image 推断）
                img_width = 640
                flipped[:, 0] = img_width - flipped[:, 0]
                augmented[key] = flipped
            else:
                augmented[key] = value
                
        elif key == 'aruco_center_pixel':
            # 翻转 ArUco 中心像素位置
            if value is not None and len(value.shape) == 2 and value.shape[1] >= 2:
                flipped = value.copy()
                img_width = 640
                flipped[:, 0] = img_width - flipped[:, 0]
                augmented[key] = flipped
            else:
                augmented[key] = value
                
        elif key == 'metadata':
            # 更新元数据
            if isinstance(value, dict):
                augmented[key] = value.copy()
                augmented[key]['augmented'] = 'mirror_flip'
            else:
                augmented[key] = value
                
        else:
            # 其他字段直接复制
            if isinstance(value, np.ndarray):
                augmented[key] = value.copy()
            else:
                augmented[key] = value
    
    return augmented


def augment_dataset(input_dir: str, output_dir: str):
    """
    对整个数据集进行增强
    
    Args:
        input_dir: 输入数据目录
        output_dir: 输出数据目录
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    
    if not input_path.exists():
        print(f"❌ 输入目录不存在: {input_path}")
        return
    
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 收集所有 pkl 文件
    episode_files = sorted(input_path.glob("nav_episode_*.pkl"))
    
    if not episode_files:
        print(f"❌ 未找到 pkl 文件")
        return
    
    print(f"输入目录: {input_path}")
    print(f"输出目录: {output_path}")
    print(f"原始回合数: {len(episode_files)}")
    print()
    
    total_original = 0
    total_augmented = 0
    
    # 处理每个回合
    for i, pkl_file in enumerate(tqdm(episode_files, desc="增强数据")):
        with open(pkl_file, 'rb') as f:
            data = pickle.load(f)
        
        steps = len(data.get('reward', []))
        total_original += steps
        
        # 保存原始数据（重新编号）
        original_idx = i * 2
        original_file = output_path / f"nav_episode_{original_idx:04d}.pkl"
        with open(original_file, 'wb') as f:
            pickle.dump(data, f)
        
        # 生成增强数据
        augmented = augment_episode(data)
        augmented_idx = i * 2 + 1
        augmented_file = output_path / f"nav_episode_{augmented_idx:04d}.pkl"
        with open(augmented_file, 'wb') as f:
            pickle.dump(augmented, f)
        
        total_augmented += steps * 2
    
    print()
    print("=" * 60)
    print("✓ 数据增强完成!")
    print("=" * 60)
    print(f"  原始回合数: {len(episode_files)}")
    print(f"  增强后回合数: {len(episode_files) * 2}")
    print(f"  原始步数: {total_original}")
    print(f"  增强后步数: {total_augmented}")
    print(f"  输出目录: {output_path}")
    print()
    print("下一步：验证增强后的数据")
    print(f"  python training/analyze_data.py {output_path}")


if __name__ == '__main__':
    if len(sys.argv) < 3:
        print("用法: python training/augment_data.py <输入目录> <输出目录>")
        print()
        print("示例:")
        print("  python training/augment_data.py output/data/nav_filtered output/data/nav_augmented")
    else:
        augment_dataset(sys.argv[1], sys.argv[2])
