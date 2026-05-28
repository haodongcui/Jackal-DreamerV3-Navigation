#!/usr/bin/env python3
"""
数据管理工具：合并、筛选、增强
用法:
    python scripts/data_manager.py merge --input output/good_data --output output/data/merged_xxx
    python scripts/data_manager.py merge --input output/good_data --output output/data/merged_xxx --augment
    python scripts/data_manager.py merge --input output/good_data --output output/data/merged_xxx --augment --exclude deploy_xxx
"""

import argparse
import pickle
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Optional
import shutil
from datetime import datetime
import copy


def load_episode(pkl_path: Path) -> Dict[str, Any]:
    """加载单个回合数据"""
    with open(pkl_path, 'rb') as f:
        return pickle.load(f)


def save_episode(episode: Dict[str, Any], pkl_path: Path):
    """保存单个回合数据"""
    with open(pkl_path, 'wb') as f:
        pickle.dump(episode, f)


def horizontal_flip(episode: Dict[str, Any]) -> Dict[str, Any]:
    """
    水平翻转数据增强
    - 图像/深度图水平翻转
    - 角速度取反
    - 目标向量 y 分量取反
    - 其他方向相关字段取反
    """
    aug = {}
    
    for key, value in episode.items():
        if key == 'image':
            # RGB 图像水平翻转
            aug[key] = np.flip(value, axis=2).copy()
        elif key == 'depth':
            # 深度图水平翻转
            aug[key] = np.flip(value, axis=2).copy()
        elif key == 'action':
            # 动作: [linear_vel, angular_vel], 角速度取反
            aug[key] = value.copy()
            aug[key][:, 1] = -value[:, 1]
        elif key == 'goal_vector':
            # 目标向量: [x, y], y 分量取反
            aug[key] = value.copy()
            aug[key][:, 1] = -value[:, 1]
        elif key == 'goal_vector_global':
            aug[key] = value.copy()
            aug[key][:, 1] = -value[:, 1]
        elif key == 'target_rel_robot':
            aug[key] = value.copy()
            aug[key][:, 1] = -value[:, 1]
        elif key == 'heading_to_target':
            aug[key] = -value.copy()
        elif key == 'relative_angle':
            aug[key] = -value.copy()
        elif key == 'cmd_raw':
            aug[key] = value.copy()
            aug[key][:, 1] = -value[:, 1]
        elif key == 'velocity':
            # [linear, angular]
            aug[key] = value.copy()
            aug[key][:, 1] = -value[:, 1]
        elif key == 'velocity_raw':
            aug[key] = value.copy()
            aug[key][:, 1] = -value[:, 1]
        elif key == 'imu_angular_vel':
            # IMU 角速度 [x, y, z], z 取反 (yaw)
            aug[key] = value.copy()
            aug[key][:, 2] = -value[:, 2]
        elif key == 'aruco_center_pixel':
            # ArUco 中心像素 [u, v], u 取反 (水平位置)
            aug[key] = value.copy()
            aug[key][:, 0] = 63 - value[:, 0]  # 假设图像宽度 64
        elif key == 'aruco_corners':
            # ArUco 角点 [4, 2], u 坐标取反
            aug[key] = value.copy()
            aug[key][:, :, 0] = 63 - value[:, :, 0]
        elif key == 'target_pixel_pos':
            aug[key] = value.copy()
            aug[key][:, 0] = 63 - value[:, 0]
        elif key == 'obstacle_left':
            # 左右障碍物距离交换
            aug[key] = episode.get('obstacle_right', value).copy()
        elif key == 'obstacle_right':
            aug[key] = episode.get('obstacle_left', value).copy()
        elif key == 'metadata':
            # 元数据标记为增强
            aug[key] = copy.deepcopy(value)
            aug[key]['augmented'] = 'horizontal_flip'
        elif key == 'reward_breakdown':
            # object 类型，直接复制
            aug[key] = value.copy()
        else:
            # 其他字段直接复制
            if isinstance(value, np.ndarray):
                aug[key] = value.copy()
            else:
                aug[key] = copy.deepcopy(value)
    
    return aug


def brightness_contrast(episode: Dict[str, Any], 
                        brightness_range: tuple = (-0.1, 0.1),
                        contrast_range: tuple = (0.9, 1.1)) -> Dict[str, Any]:
    """
    亮度和对比度调整
    """
    aug = {}
    
    brightness = np.random.uniform(*brightness_range)
    contrast = np.random.uniform(*contrast_range)
    
    for key, value in episode.items():
        if key == 'image':
            # 转换为 float 进行处理
            img = value.astype(np.float32) / 255.0
            # 对比度调整 (以 0.5 为中心)
            img = (img - 0.5) * contrast + 0.5
            # 亮度调整
            img = img + brightness
            # 裁剪到 [0, 1] 并转回 uint8
            img = np.clip(img, 0, 1)
            aug[key] = (img * 255).astype(np.uint8)
        elif key == 'metadata':
            aug[key] = copy.deepcopy(value)
            aug[key]['augmented'] = f'brightness_contrast(b={brightness:.2f},c={contrast:.2f})'
        elif key == 'reward_breakdown':
            aug[key] = value.copy()
        else:
            if isinstance(value, np.ndarray):
                aug[key] = value.copy()
            else:
                aug[key] = copy.deepcopy(value)
    
    return aug


def add_noise(episode: Dict[str, Any], noise_std: float = 0.02) -> Dict[str, Any]:
    """
    添加高斯噪声
    """
    aug = {}
    
    for key, value in episode.items():
        if key == 'image':
            img = value.astype(np.float32) / 255.0
            noise = np.random.normal(0, noise_std, img.shape).astype(np.float32)
            img = np.clip(img + noise, 0, 1)
            aug[key] = (img * 255).astype(np.uint8)
        elif key == 'depth':
            # 深度图也可以加噪声
            depth = value.copy()
            noise = np.random.normal(0, noise_std * 0.5, depth.shape).astype(np.float32)
            aug[key] = np.clip(depth + noise, 0, 1).astype(np.float32)
        elif key == 'metadata':
            aug[key] = copy.deepcopy(value)
            aug[key]['augmented'] = f'noise(std={noise_std})'
        elif key == 'reward_breakdown':
            aug[key] = value.copy()
        else:
            if isinstance(value, np.ndarray):
                aug[key] = value.copy()
            else:
                aug[key] = copy.deepcopy(value)
    
    return aug


def evaluate_episode_quality(episode: Dict[str, Any]) -> Dict[str, Any]:
    """评估回合质量"""
    rewards = episode['reward']
    total_reward = float(np.sum(rewards))
    steps = len(rewards)
    
    # 检查是否成功到达
    goal_dist = episode['goal_distance']
    success = bool(episode['is_terminal'].any() and goal_dist[-1, 0, 0] < 0.1)
    
    # 检查连续惩罚
    consecutive = 0
    max_consecutive = 0
    for r in rewards:
        if r < -5:
            consecutive += 1
            max_consecutive = max(max_consecutive, consecutive)
        else:
            consecutive = 0
    
    return {
        'steps': steps,
        'total_reward': total_reward,
        'success': success,
        'max_consecutive_penalty': max_consecutive,
        'negative_ratio': float(np.sum(rewards < 0) / len(rewards)),
    }


def merge_datasets(input_dirs: List[Path], 
                   output_dir: Path,
                   exclude_patterns: List[str] = None,
                   min_reward: float = None,
                   require_success: bool = False,
                   augment: bool = False,
                   augment_flip: bool = True,
                   augment_brightness: bool = True,
                   augment_noise: bool = False,
                   verbose: bool = True):
    """
    合并多个数据集
    
    Args:
        input_dirs: 输入目录列表
        output_dir: 输出目录
        exclude_patterns: 排除的数据集名称模式
        min_reward: 最小总奖励阈值
        require_success: 是否要求成功到达目标
        augment: 是否进行数据增强
        augment_flip: 水平翻转增强
        augment_brightness: 亮度对比度增强
        augment_noise: 噪声增强
        verbose: 是否打印详细信息
    """
    exclude_patterns = exclude_patterns or []
    
    # 收集所有 pkl 文件
    all_episodes = []
    
    for input_dir in input_dirs:
        if not input_dir.exists():
            print(f"警告: 目录不存在 {input_dir}")
            continue
            
        # 遍历子目录
        for dataset_dir in sorted(input_dir.iterdir()):
            if not dataset_dir.is_dir():
                continue
            
            # 检查排除模式
            excluded = False
            for pattern in exclude_patterns:
                if pattern in dataset_dir.name:
                    if verbose:
                        print(f"  排除: {dataset_dir.name}")
                    excluded = True
                    break
            if excluded:
                continue
            
            data_dir = dataset_dir / "data"
            if not data_dir.exists():
                continue
            
            for pkl_file in sorted(data_dir.glob("*.pkl")):
                episode = load_episode(pkl_file)
                quality = evaluate_episode_quality(episode)
                
                # 质量筛选
                if min_reward is not None and quality['total_reward'] < min_reward:
                    if verbose:
                        print(f"  跳过 (奖励过低): {pkl_file.name}, reward={quality['total_reward']:.1f}")
                    continue
                
                if require_success and not quality['success']:
                    if verbose:
                        print(f"  跳过 (未成功): {pkl_file.name}")
                    continue
                
                # 排除连续惩罚过长的回合（可能卡住了）
                if quality['max_consecutive_penalty'] > 30:
                    if verbose:
                        print(f"  跳过 (连续惩罚): {pkl_file.name}, consecutive={quality['max_consecutive_penalty']}")
                    continue
                
                all_episodes.append({
                    'source': str(pkl_file),
                    'episode': episode,
                    'quality': quality
                })
                
                if verbose:
                    print(f"  添加: {dataset_dir.name}/{pkl_file.name} "
                          f"(steps={quality['steps']}, reward={quality['total_reward']:.1f})")
    
    if not all_episodes:
        print("错误: 没有找到有效的回合数据")
        return
    
    # 创建输出目录
    output_data_dir = output_dir / "data"
    output_data_dir.mkdir(parents=True, exist_ok=True)
    
    # 统计
    total_original = len(all_episodes)
    total_steps_original = sum(ep['quality']['steps'] for ep in all_episodes)
    
    # 保存原始数据 (使用 nav_episode_*.pkl 格式以兼容 data_loader.py)
    episode_idx = 0
    for ep_info in all_episodes:
        output_file = output_data_dir / f"nav_episode_{episode_idx:04d}.pkl"
        save_episode(ep_info['episode'], output_file)
        episode_idx += 1
    
    # 数据增强
    augmented_count = 0
    if augment:
        print("\n进行数据增强...")
        
        for ep_info in all_episodes:
            episode = ep_info['episode']
            
            # 水平翻转
            if augment_flip:
                aug_ep = horizontal_flip(episode)
                output_file = output_data_dir / f"nav_episode_{episode_idx:04d}.pkl"
                save_episode(aug_ep, output_file)
                episode_idx += 1
                augmented_count += 1
            
            # 亮度对比度 (只对原始数据)
            if augment_brightness:
                aug_ep = brightness_contrast(episode)
                output_file = output_data_dir / f"nav_episode_{episode_idx:04d}.pkl"
                save_episode(aug_ep, output_file)
                episode_idx += 1
                augmented_count += 1
            
            # 噪声 (可选)
            if augment_noise:
                aug_ep = add_noise(episode)
                output_file = output_data_dir / f"nav_episode_{episode_idx:04d}.pkl"
                save_episode(aug_ep, output_file)
                episode_idx += 1
                augmented_count += 1
    
    # 计算总步数
    total_episodes = episode_idx
    total_steps = total_steps_original * (1 + (augmented_count // total_original) if augment else 1)
    
    # 打印统计
    print("\n" + "=" * 60)
    print("合并完成")
    print("=" * 60)
    print(f"输出目录: {output_dir}")
    print(f"原始回合: {total_original}")
    print(f"原始步数: {total_steps_original:,}")
    if augment:
        print(f"增强回合: {augmented_count}")
        print(f"总回合数: {total_episodes}")
        print(f"总步数: ~{total_steps:,}")
    print(f"\n数据文件: {output_data_dir}")


def main():
    parser = argparse.ArgumentParser(description="数据管理工具")
    subparsers = parser.add_subparsers(dest='command', help='命令')
    
    # merge 命令
    merge_parser = subparsers.add_parser('merge', help='合并数据集')
    merge_parser.add_argument('--input', '-i', type=str, nargs='+', required=True,
                              help='输入目录 (可多个)')
    merge_parser.add_argument('--output', '-o', type=str, required=True,
                              help='输出目录')
    merge_parser.add_argument('--exclude', '-e', type=str, nargs='*', default=[],
                              help='排除的数据集名称模式')
    merge_parser.add_argument('--min-reward', type=float, default=None,
                              help='最小总奖励阈值')
    merge_parser.add_argument('--require-success', action='store_true',
                              help='只保留成功到达目标的回合')
    merge_parser.add_argument('--augment', '-a', action='store_true',
                              help='进行数据增强')
    merge_parser.add_argument('--no-flip', action='store_true',
                              help='禁用水平翻转增强')
    merge_parser.add_argument('--no-brightness', action='store_true',
                              help='禁用亮度对比度增强')
    merge_parser.add_argument('--add-noise', action='store_true',
                              help='启用噪声增强')
    merge_parser.add_argument('--quiet', '-q', action='store_true',
                              help='安静模式')
    
    args = parser.parse_args()
    
    if args.command == 'merge':
        input_dirs = [Path(p) for p in args.input]
        output_dir = Path(args.output)
        
        merge_datasets(
            input_dirs=input_dirs,
            output_dir=output_dir,
            exclude_patterns=args.exclude,
            min_reward=args.min_reward,
            require_success=args.require_success,
            augment=args.augment,
            augment_flip=not args.no_flip,
            augment_brightness=not args.no_brightness,
            augment_noise=args.add_noise,
            verbose=not args.quiet
        )
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
