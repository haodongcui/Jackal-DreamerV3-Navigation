#!/usr/bin/env python3
"""
数据增强脚本

对导航数据进行增强，主要包括：
1. 水平镜像翻转（左右翻转）
   - 图像水平翻转
   - angular_vel 取反
   - goal_vector 的 y 分量取反
   
使用方法：
    python scripts/augment_data.py --input output/data/multi_xxx --output output/data/multi_xxx_aug
"""

import argparse
import pickle
import numpy as np
from pathlib import Path
from typing import Dict, Any
import shutil


def horizontal_flip_episode(episode: Dict[str, Any]) -> Dict[str, Any]:
    """
    对单个回合进行水平镜像翻转
    
    Args:
        episode: 原始回合数据
        
    Returns:
        flipped: 翻转后的回合数据
    """
    flipped = {}
    
    for key, value in episode.items():
        if not isinstance(value, np.ndarray):
            # 非数组数据直接复制
            flipped[key] = value
            continue
            
        # 图像类数据：水平翻转
        if key in ['image', 'depth']:
            # shape: (N, H, W, C) -> 沿 W 轴翻转
            flipped[key] = np.flip(value, axis=2).copy()
            
        # 动作：angular_vel (第二个分量) 取反
        elif key == 'action':
            flipped[key] = value.copy()
            flipped[key][:, 1] = -value[:, 1]  # 角速度取反
            
        # cmd_raw 同样处理
        elif key == 'cmd_raw':
            flipped[key] = value.copy()
            flipped[key][:, 1] = -value[:, 1]
            
        # goal_vector: y 分量取反（机器人坐标系中左右翻转）
        elif key == 'goal_vector':
            flipped[key] = value.copy()
            flipped[key][:, 1] = -value[:, 1]  # y 分量取反
            
        # goal_vector_global: y 分量取反
        elif key == 'goal_vector_global':
            flipped[key] = value.copy()
            flipped[key][:, 1] = -value[:, 1]
            
        # target_rel_robot: y 分量取反
        elif key == 'target_rel_robot':
            flipped[key] = value.copy()
            flipped[key][:, 1] = -value[:, 1]
            
        # heading_to_target / relative_angle: 取反
        elif key in ['heading_to_target', 'relative_angle']:
            flipped[key] = -value.copy()
            
        # velocity: angular (第二个分量) 取反
        elif key in ['velocity', 'velocity_raw']:
            flipped[key] = value.copy()
            flipped[key][:, 1] = -value[:, 1]
            
        # IMU angular velocity: y, z 分量取反（绕 x 轴镜像）
        elif key == 'imu_angular_vel':
            flipped[key] = value.copy()
            flipped[key][:, 1] = -value[:, 1]  # y
            flipped[key][:, 2] = -value[:, 2]  # z (yaw rate)
            
        # target_pixel_pos: x 分量翻转 (图像宽度 - x)
        elif key == 'target_pixel_pos':
            flipped[key] = value.copy()
            # 假设图像宽度为 64
            flipped[key][:, 0] = 63 - value[:, 0]
            
        # aruco_center_pixel: 同上
        elif key == 'aruco_center_pixel':
            flipped[key] = value.copy()
            flipped[key][:, 0] = 63 - value[:, 0]
            
        # aruco_corners: 所有角点 x 坐标翻转
        elif key == 'aruco_corners':
            flipped[key] = value.copy()
            flipped[key][:, :, 0] = 63 - value[:, :, 0]
            
        # 障碍物左右信息交换
        elif key == 'obstacle_left':
            flipped[key] = episode.get('obstacle_right', value).copy()
        elif key == 'obstacle_right':
            flipped[key] = episode.get('obstacle_left', value).copy()
            
        # 其他数据直接复制
        else:
            flipped[key] = value.copy() if isinstance(value, np.ndarray) else value
    
    return flipped


def brightness_augment_episode(episode: Dict[str, Any], factor: float = 0.8) -> Dict[str, Any]:
    """
    对单个回合进行亮度调整
    
    Args:
        episode: 原始回合数据
        factor: 亮度因子 (0.8 = 变暗, 1.2 = 变亮)
        
    Returns:
        augmented: 亮度调整后的回合数据
    """
    augmented = {}
    
    for key, value in episode.items():
        if key == 'image' and isinstance(value, np.ndarray):
            # 调整图像亮度
            img = value.astype(np.float32) * factor
            augmented[key] = np.clip(img, 0, 255).astype(np.uint8)
        elif isinstance(value, np.ndarray):
            augmented[key] = value.copy()
        else:
            augmented[key] = value
    
    return augmented


def noise_augment_episode(episode: Dict[str, Any], noise_std: float = 5.0) -> Dict[str, Any]:
    """
    对单个回合添加轻微噪声
    
    Args:
        episode: 原始回合数据
        noise_std: 噪声标准差
        
    Returns:
        augmented: 添加噪声后的回合数据
    """
    augmented = {}
    
    for key, value in episode.items():
        if key == 'image' and isinstance(value, np.ndarray):
            # 添加高斯噪声
            noise = np.random.normal(0, noise_std, value.shape)
            img = value.astype(np.float32) + noise
            augmented[key] = np.clip(img, 0, 255).astype(np.uint8)
        elif isinstance(value, np.ndarray):
            augmented[key] = value.copy()
        else:
            augmented[key] = value
    
    return augmented


def augment_dataset(
    input_dir: str,
    output_dir: str,
    flip: bool = True,
    brightness: bool = True,
    verbose: bool = True,
) -> None:
    """
    对数据集进行增强
    
    Args:
        input_dir: 输入数据目录
        output_dir: 输出数据目录
        flip: 是否进行水平翻转
        verbose: 是否打印详细信息
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    
    # 查找数据文件
    # 支持两种目录结构：直接在根目录或在 data/ 子目录
    data_subdir = input_path / 'data'
    if data_subdir.exists():
        pkl_files = sorted(data_subdir.glob('nav_episode_*.pkl'))
        output_data_dir = output_path / 'data'
    else:
        pkl_files = sorted(input_path.glob('nav_episode_*.pkl'))
        output_data_dir = output_path
    
    if not pkl_files:
        print(f"❌ 在 {input_dir} 中未找到 nav_episode_*.pkl 文件")
        return
    
    # 创建输出目录
    output_data_dir.mkdir(parents=True, exist_ok=True)
    
    aug_methods = []
    if flip:
        aug_methods.append('水平翻转')
    if brightness:
        aug_methods.append('亮度变化')
    
    if verbose:
        print(f"输入目录: {input_dir}")
        print(f"输出目录: {output_dir}")
        print(f"找到 {len(pkl_files)} 个原始数据文件")
        print(f"增强方式: {', '.join(aug_methods) if aug_methods else '无'}")
        print()
    
    original_steps = 0
    augmented_steps = 0
    output_idx = 0
    
    for pkl_file in pkl_files:
        # 加载原始数据
        with open(pkl_file, 'rb') as f:
            episode = pickle.load(f)
        
        n_steps = len(episode['reward'])
        original_steps += n_steps
        
        # 保存原始数据
        output_file = output_data_dir / f'nav_episode_{output_idx:04d}.pkl'
        with open(output_file, 'wb') as f:
            pickle.dump(episode, f)
        augmented_steps += n_steps
        output_idx += 1
        
        if verbose:
            print(f"  [原始] {pkl_file.name} -> nav_episode_{output_idx-1:04d}.pkl ({n_steps} 步)")
        
        # 水平翻转增强
        if flip:
            flipped = horizontal_flip_episode(episode)
            output_file = output_data_dir / f'nav_episode_{output_idx:04d}.pkl'
            with open(output_file, 'wb') as f:
                pickle.dump(flipped, f)
            augmented_steps += n_steps
            output_idx += 1
            
            if verbose:
                print(f"  [翻转] {pkl_file.name} -> nav_episode_{output_idx-1:04d}.pkl ({n_steps} 步)")
        
        # 亮度变暗增强
        if brightness:
            dark = brightness_augment_episode(episode, factor=0.7)
            output_file = output_data_dir / f'nav_episode_{output_idx:04d}.pkl'
            with open(output_file, 'wb') as f:
                pickle.dump(dark, f)
            augmented_steps += n_steps
            output_idx += 1
            
            if verbose:
                print(f"  [暗化] {pkl_file.name} -> nav_episode_{output_idx-1:04d}.pkl ({n_steps} 步)")
            
            # 翻转 + 变暗
            if flip:
                dark_flipped = horizontal_flip_episode(dark)
                output_file = output_data_dir / f'nav_episode_{output_idx:04d}.pkl'
                with open(output_file, 'wb') as f:
                    pickle.dump(dark_flipped, f)
                augmented_steps += n_steps
                output_idx += 1
                
                if verbose:
                    print(f"  [暗+翻] {pkl_file.name} -> nav_episode_{output_idx-1:04d}.pkl ({n_steps} 步)")
    
    print()
    print("=" * 50)
    print(f"数据增强完成！")
    print(f"  原始回合数: {len(pkl_files)}")
    print(f"  增强后回合数: {output_idx}")
    print(f"  原始步数: {original_steps}")
    print(f"  增强后步数: {augmented_steps}")
    print(f"  数据量增加: {augmented_steps / original_steps:.1f}x")
    print(f"  输出目录: {output_data_dir}")
    print("=" * 50)


def main():
    parser = argparse.ArgumentParser(description='数据增强脚本')
    parser.add_argument('--input', '-i', required=True, help='输入数据目录')
    parser.add_argument('--output', '-o', required=True, help='输出数据目录')
    parser.add_argument('--no-flip', action='store_true', help='禁用水平翻转')
    parser.add_argument('--no-brightness', action='store_true', help='禁用亮度变化')
    parser.add_argument('--quiet', '-q', action='store_true', help='静默模式')
    
    args = parser.parse_args()
    
    augment_dataset(
        input_dir=args.input,
        output_dir=args.output,
        flip=not args.no_flip,
        brightness=not args.no_brightness,
        verbose=not args.quiet,
    )


if __name__ == '__main__':
    main()
