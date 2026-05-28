#!/usr/bin/env python3
"""
数据镜像增强脚本

通过水平翻转图像和动作来增强数据集，
解决数据中左右转向不平衡的问题。

增强策略：
- 图像水平翻转
- goal_vector[1]（侧向分量）取反
- action[1]（角速度）取反
- depth 水平翻转
- 其他相关字段相应调整

使用方法:
    python training/augment_mirror.py --input output/data/multi_xxx --output output/data/multi_xxx_enhanced
"""

import argparse
import pickle
import shutil
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


def mirror_episode(data: Dict, verbose: bool = False) -> Dict:
    """
    镜像翻转单个 episode 的数据
    
    Args:
        data: 原始 episode 数据
        verbose: 是否打印详细信息
    
    Returns:
        镜像后的数据
    """
    mirrored = {}
    n_steps = len(data['action'])
    
    for key, value in data.items():
        if key == 'metadata':
            # 元数据直接复制
            mirrored[key] = value.copy() if isinstance(value, dict) else value
            continue
        
        if not isinstance(value, np.ndarray):
            mirrored[key] = value
            continue
        
        value = np.array(value)
        
        # 图像水平翻转
        if key == 'image':
            # shape: (N, H, W, C) 或 (N, H, W)
            if value.ndim == 4:
                mirrored[key] = np.flip(value, axis=2).copy()  # 沿 W 轴翻转
            elif value.ndim == 3:
                mirrored[key] = np.flip(value, axis=1).copy()
            else:
                mirrored[key] = value
        
        # 深度图水平翻转
        elif key == 'depth':
            if value.ndim == 4:
                mirrored[key] = np.flip(value, axis=2).copy()
            elif value.ndim == 3:
                mirrored[key] = np.flip(value, axis=1).copy()
            else:
                mirrored[key] = value
        
        # 动作：角速度取反
        elif key == 'action':
            # shape: (N, 2) [linear, angular]
            mirrored_action = value.copy()
            if value.ndim == 2 and value.shape[1] >= 2:
                mirrored_action[:, 1] = -mirrored_action[:, 1]  # 角速度取反
            mirrored[key] = mirrored_action
        
        # 原始控制命令：角速度取反
        elif key == 'cmd_raw':
            mirrored_cmd = value.copy()
            if value.ndim == 2 and value.shape[1] >= 2:
                mirrored_cmd[:, 1] = -mirrored_cmd[:, 1]
            mirrored[key] = mirrored_cmd
        
        # 目标向量：侧向分量取反
        elif key == 'goal_vector':
            # shape: (N, 2) [forward, lateral]
            mirrored_gv = value.copy()
            if value.ndim == 2 and value.shape[1] >= 2:
                mirrored_gv[:, 1] = -mirrored_gv[:, 1]  # 侧向分量取反
            mirrored[key] = mirrored_gv
        
        # 目标像素位置：水平坐标镜像
        elif key in ['target_pixel_pos', 'aruco_center_pixel']:
            mirrored_pos = value.copy()
            if value.ndim == 2 and value.shape[1] >= 2:
                # 假设图像宽度 64
                img_width = 64
                mirrored_pos[:, 0] = img_width - 1 - mirrored_pos[:, 0]
            mirrored[key] = mirrored_pos
        
        # heading_to_target：取反
        elif key == 'heading_to_target':
            mirrored[key] = -value.copy()
        
        # 速度：角速度取反
        elif key in ['velocity', 'velocity_raw']:
            mirrored_vel = value.copy()
            if value.ndim == 2 and value.shape[1] >= 2:
                mirrored_vel[:, 1] = -mirrored_vel[:, 1]
            mirrored[key] = mirrored_vel
        
        # IMU 角速度：取反相关分量
        elif key == 'imu_angular_vel':
            mirrored_imu = value.copy()
            if value.ndim == 2 and value.shape[1] >= 3:
                # yaw 角速度取反 (通常是第3个分量)
                mirrored_imu[:, 2] = -mirrored_imu[:, 2]
            mirrored[key] = mirrored_imu
        
        # 位置：yaw 取反（可选，这里不改）
        # 目标全局位置等：不改（保持原样）
        
        # 其他字段直接复制
        else:
            mirrored[key] = value.copy() if isinstance(value, np.ndarray) else value
    
    # 更新元数据
    if 'metadata' in mirrored and isinstance(mirrored['metadata'], dict):
        mirrored['metadata']['augmented'] = True
        mirrored['metadata']['augment_type'] = 'mirror'
    
    if verbose:
        print(f"  镜像增强: action[:,1] 从 {value.mean():.4f} 变为 {mirrored['action'][:,1].mean():.4f}")
    
    return mirrored


def augment_dataset(
    input_dir: str,
    output_dir: str,
    include_original: bool = True,
    verbose: bool = True
) -> None:
    """
    对整个数据集进行镜像增强
    
    Args:
        input_dir: 输入数据目录
        output_dir: 输出数据目录
        include_original: 是否包含原始数据（True=增强后数据量翻倍）
        verbose: 是否打印详细信息
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    
    episode_files = sorted(input_path.glob('nav_episode_*.pkl'))
    
    if not episode_files:
        print(f"错误: 在 {input_dir} 中未找到 episode 文件")
        return
    
    output_path.mkdir(parents=True, exist_ok=True)
    
    print("=" * 70)
    print("数据镜像增强")
    print("=" * 70)
    print(f"输入目录: {input_dir}")
    print(f"输出目录: {output_dir}")
    print(f"Episode 数量: {len(episode_files)}")
    print(f"包含原始数据: {include_original}")
    print("=" * 70)
    
    all_original_actions = []
    all_mirrored_actions = []
    output_idx = 0
    
    for ep_file in episode_files:
        ep_name = ep_file.name
        print(f"\n处理 {ep_name}...")
        
        with open(ep_file, 'rb') as f:
            data = pickle.load(f)
        
        # 收集统计
        all_original_actions.extend(data['action'])
        
        # 保存原始数据（如果需要）
        if include_original:
            out_file = output_path / f"nav_episode_{output_idx:04d}.pkl"
            with open(out_file, 'wb') as f:
                pickle.dump(data, f)
            print(f"  原始 -> {out_file.name}")
            output_idx += 1
        
        # 生成镜像数据
        mirrored_data = mirror_episode(data, verbose=verbose)
        all_mirrored_actions.extend(mirrored_data['action'])
        
        out_file = output_path / f"nav_episode_{output_idx:04d}.pkl"
        with open(out_file, 'wb') as f:
            pickle.dump(mirrored_data, f)
        print(f"  镜像 -> {out_file.name}")
        output_idx += 1
    
    # 汇总统计
    all_original_actions = np.array(all_original_actions)
    all_mirrored_actions = np.array(all_mirrored_actions)
    
    print("\n" + "=" * 70)
    print("汇总统计")
    print("=" * 70)
    print(f"输出 Episode 数量: {output_idx}")
    print(f"原始数据 angular 均值: {all_original_actions[:, 1].mean():.4f}")
    print(f"镜像数据 angular 均值: {all_mirrored_actions[:, 1].mean():.4f}")
    
    # 合并后的统计
    if include_original:
        all_actions = np.concatenate([all_original_actions, all_mirrored_actions])
    else:
        all_actions = all_mirrored_actions
    
    print(f"合并后 angular 均值: {all_actions[:, 1].mean():.4f}")
    
    # 转向一致性分析
    print("\n【转向一致性分析（合并后）】")
    
    # 需要重新加载数据来分析
    all_goal_vec = []
    all_act = []
    
    for f in sorted(output_path.glob('nav_episode_*.pkl')):
        with open(f, 'rb') as fp:
            ep = pickle.load(fp)
        all_goal_vec.extend(ep['goal_vector'])
        all_act.extend(ep['action'])
    
    all_goal_vec = np.array(all_goal_vec)
    all_act = np.array(all_act)
    
    lateral = all_goal_vec[:, 1]
    angular = all_act[:, 1]
    
    right_target_right_turn = (lateral > 0.1) & (angular < -0.1)
    right_target_left_turn = (lateral > 0.1) & (angular > 0.1)
    left_target_left_turn = (lateral < -0.1) & (angular > 0.1)
    left_target_right_turn = (lateral < -0.1) & (angular < -0.1)
    
    correct_turns = right_target_right_turn.sum() + left_target_left_turn.sum()
    wrong_turns = right_target_left_turn.sum() + left_target_right_turn.sum()
    
    print(f"  目标在右时右转（正确）: {right_target_right_turn.sum()}")
    print(f"  目标在右时左转（错误）: {right_target_left_turn.sum()}")
    print(f"  目标在左时左转（正确）: {left_target_left_turn.sum()}")
    print(f"  目标在左时右转（错误）: {left_target_right_turn.sum()}")
    print(f"  正确转向总数: {correct_turns}, 错误转向总数: {wrong_turns}")
    
    if correct_turns + wrong_turns > 0:
        correct_ratio = correct_turns / (correct_turns + wrong_turns)
        print(f"  正确率: {correct_ratio:.1%}")
        
        if correct_ratio > 0.48:
            print("  ✓ 数据增强后转向分布更均衡！")
        else:
            print("  ⚠️ 仍有偏差，可能需要检查增强逻辑")
    
    print(f"\n✓ 完成！增强后的数据保存在: {output_dir}")


def main():
    parser = argparse.ArgumentParser(
        description='数据镜像增强',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument('--input', '-i', type=str, required=True,
                        help='输入数据目录')
    parser.add_argument('--output', '-o', type=str, required=True,
                        help='输出数据目录')
    parser.add_argument('--no-original', action='store_true',
                        help='不包含原始数据（只输出镜像数据）')
    
    args = parser.parse_args()
    
    augment_dataset(
        input_dir=args.input,
        output_dir=args.output,
        include_original=not args.no_original,
        verbose=True
    )


if __name__ == '__main__':
    main()
