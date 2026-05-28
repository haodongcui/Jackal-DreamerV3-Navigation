#!/usr/bin/env python3
"""
数据预处理脚本

在离线训练之前运行，用于：
1. 合成 RGBD 图像 (RGB + Depth → 4通道)
2. 数据验证和统计
3. 生成精简的训练数据（只保留训练必需字段）

使用方法:
    # 原地添加 RGBD 字段
    python training/preprocess_data.py <数据目录>
    
    # 生成精简训练数据到新目录
    python training/preprocess_data.py <数据目录> --output <输出目录>
    
    # 只检查不修改
    python training/preprocess_data.py <数据目录> --check-only
"""

import pickle
import numpy as np
from pathlib import Path
import argparse
from tqdm import tqdm
from typing import Dict, Tuple, List, Optional
import shutil


# ============================================================
# 训练必需字段（精简模式只保留这些）
# ============================================================
TRAINING_FIELDS = {
    # 核心输入
    'rgbd',           # RGBD 图像 (64, 64, 4) uint8
    'action',         # 动作 (2,) float32
    'reward',         # 奖励 float32
    
    # 目标信息
    'goal_vector',    # 目标方向 (2,) float32
    'goal_distance',  # 目标距离 (1,) float32
    
    # Episode 边界标记
    'is_first',       # 是否首帧 bool
    'is_last',        # 是否末帧 bool
    'is_terminal',    # 是否终止 bool
}

# 可选保留字段（用于分析但不影响训练）
OPTIONAL_FIELDS = {
    'image',          # 原始 RGB（备用）
    'depth',          # 原始深度（备用）
    'velocity',       # 速度信息
    'position',       # 位置信息
}


def extract_training_data(episode: dict, keep_optional: bool = False) -> dict:
    """
    从完整 episode 中提取训练必需的数据
    
    Args:
        episode: 完整的 episode 数据（包含所有收集的字段）
        keep_optional: 是否保留可选字段
        
    Returns:
        精简后的 episode，只包含训练必需字段
    """
    training_ep = {}
    
    # 提取训练必需字段
    for field in TRAINING_FIELDS:
        if field in episode:
            data = episode[field]
            
            # 修正 goal_distance 形状：(N, 1, 1) -> (N, 1)
            if field == 'goal_distance' and data.ndim == 3:
                data = data.reshape(-1, 1)
            
            training_ep[field] = data
        elif field == 'rgbd':
            # 如果没有 rgbd，从 image + depth 合成
            if 'image' in episode and 'depth' in episode:
                rgb = episode['image']
                depth = episode['depth']
                if depth.ndim == 3:
                    depth = depth[:, :, :, np.newaxis]
                depth_uint8 = np.clip(depth * 255, 0, 255).astype(np.uint8)
                training_ep['rgbd'] = np.concatenate([rgb, depth_uint8], axis=-1)
    
    # 可选保留字段
    if keep_optional:
        for field in OPTIONAL_FIELDS:
            if field in episode:
                training_ep[field] = episode[field]
    
    return training_ep


def add_rgbd_to_episode(episode: dict) -> dict:
    """
    为单个 episode 添加 RGBD 字段
    
    将 RGB (3通道) 和 Depth (1通道) 合并为 RGBD (4通道)
    
    Args:
        episode: 包含 'image' (RGB) 和 'depth' 的 episode 数据
        
    Returns:
        更新后的 episode，包含 'rgbd' 字段
    """
    # 获取 RGB 图像
    rgb = episode['image']  # (N, H, W, 3) uint8
    
    # 获取深度图
    depth = episode['depth']  # (N, H, W, 1) float32
    
    # 确保深度图形状正确
    if depth.ndim == 3:
        depth = depth[:, :, :, np.newaxis]
    
    # 将深度图从 float32 [0, 1] 转换为 uint8 [0, 255]
    depth_uint8 = np.clip(depth * 255, 0, 255).astype(np.uint8)
    
    # 合并 RGB + D = RGBD
    rgbd = np.concatenate([rgb, depth_uint8], axis=-1)  # (N, H, W, 4) uint8
    
    # 添加到 episode
    episode['rgbd'] = rgbd
    
    return episode


def validate_episode(episode: dict, filename: str) -> Tuple[bool, List[str]]:
    """
    验证 episode 数据完整性
    
    Returns:
        (is_valid, warnings): 是否有效，警告列表
    """
    warnings = []
    required_fields = ['image', 'action', 'reward', 'goal_vector', 'goal_distance']
    
    # 检查必需字段
    for field in required_fields:
        if field not in episode:
            warnings.append(f"缺少必需字段: {field}")
    
    if warnings:
        return False, warnings
    
    # 检查数据长度一致性
    n_steps = len(episode['reward'])
    for field in ['image', 'action', 'goal_vector']:
        if len(episode[field]) != n_steps:
            warnings.append(f"{field} 长度不一致: {len(episode[field])} vs {n_steps}")
    
    # 检查图像形状
    img_shape = episode['image'].shape
    if len(img_shape) != 4 or img_shape[1:3] != (64, 64):
        warnings.append(f"图像形状异常: {img_shape}")
    
    # 检查深度图
    if 'depth' in episode:
        depth_shape = episode['depth'].shape
        if len(depth_shape) < 3:
            warnings.append(f"深度图形状异常: {depth_shape}")
    else:
        warnings.append("缺少 depth 字段（RGBD 合成需要）")
    
    # 检查动作范围
    actions = episode['action']
    if np.abs(actions).max() > 1.5:
        warnings.append(f"动作值超出范围: max={np.abs(actions).max():.2f}")
    
    return len(warnings) == 0, warnings


def get_dataset_stats(episodes: List[dict]) -> Dict:
    """计算数据集统计信息"""
    total_steps = sum(len(ep['reward']) for ep in episodes)
    total_reward = sum(ep['reward'].sum() for ep in episodes)
    
    # 检查字段
    sample = episodes[0]
    has_rgbd = 'rgbd' in sample
    has_depth = 'depth' in sample
    
    return {
        'num_episodes': len(episodes),
        'total_steps': total_steps,
        'avg_reward': total_reward / len(episodes),
        'avg_steps_per_episode': total_steps / len(episodes),
        'has_rgbd': has_rgbd,
        'has_depth': has_depth,
        'image_shape': list(sample['image'].shape[1:]),
        'rgbd_shape': list(sample['rgbd'].shape[1:]) if has_rgbd else None,
    }


def preprocess_dataset(
    data_dir: str,
    output_dir: Optional[str] = None,
    check_only: bool = False,
    force: bool = False,
    keep_optional: bool = False,
):
    """
    预处理数据集
    
    Args:
        data_dir: 数据集目录
        output_dir: 输出目录（如果指定，生成精简训练数据到新目录）
        check_only: 只检查不修改
        force: 强制重新生成（即使 RGBD 已存在）
        keep_optional: 精简模式下是否保留可选字段
    """
    data_path = Path(data_dir)
    pkl_files = sorted(data_path.glob('nav_episode_*.pkl'))
    
    if not pkl_files:
        print(f"❌ 在 {data_dir} 中未找到 nav_episode_*.pkl 文件")
        return False
    
    # 确定处理模式
    slim_mode = output_dir is not None
    
    print("=" * 60)
    print("数据预处理" + (" (精简模式)" if slim_mode else ""))
    print("=" * 60)
    print(f"数据目录: {data_path}")
    print(f"数据文件: {len(pkl_files)} 个")
    if slim_mode:
        print(f"输出目录: {output_dir}")
        print(f"保留字段: {len(TRAINING_FIELDS)} 个训练必需" + 
              (f" + {len(OPTIONAL_FIELDS)} 个可选" if keep_optional else ""))
    print()
    
    # ========== 阶段 1: 验证数据 ==========
    print("[1/3] 验证数据完整性...")
    
    episodes = []
    validation_errors = []
    
    for pkl_file in tqdm(pkl_files, desc="验证"):
        try:
            with open(pkl_file, 'rb') as f:
                episode = pickle.load(f)
            
            is_valid, warnings = validate_episode(episode, pkl_file.name)
            if not is_valid:
                validation_errors.append((pkl_file.name, warnings))
            
            episodes.append((pkl_file, episode))
            
        except Exception as e:
            validation_errors.append((pkl_file.name, [f"加载失败: {e}"]))
    
    if validation_errors:
        print(f"\n⚠️  发现 {len(validation_errors)} 个问题:")
        for fname, warnings in validation_errors[:5]:
            print(f"  {fname}:")
            for w in warnings:
                print(f"    - {w}")
        if len(validation_errors) > 5:
            print(f"  ... 还有 {len(validation_errors) - 5} 个")
    else:
        print("  ✓ 所有数据验证通过")
    
    # ========== 阶段 2: 检查 RGBD 状态 ==========
    print("\n[2/3] 检查 RGBD 状态...")
    
    sample_episode = episodes[0][1]
    has_rgbd = 'rgbd' in sample_episode
    has_depth = 'depth' in sample_episode
    
    print(f"  RGB (image): ✓ {sample_episode['image'].shape}")
    print(f"  Depth: {'✓ ' + str(sample_episode['depth'].shape) if has_depth else '✗ 缺失'}")
    print(f"  RGBD: {'✓ ' + str(sample_episode['rgbd'].shape) if has_rgbd else '✗ 未生成'}")
    
    if check_only:
        print("\n=== 检查模式，不修改文件 ===")
        stats = get_dataset_stats([ep for _, ep in episodes])
        print(f"\n数据集统计:")
        print(f"  回合数: {stats['num_episodes']}")
        print(f"  总步数: {stats['total_steps']:,}")
        print(f"  平均奖励: {stats['avg_reward']:.2f}")
        print(f"  平均步数/回合: {stats['avg_steps_per_episode']:.0f}")
        return True
    
    # ========== 阶段 3: 处理数据 ==========
    if not has_depth:
        print("\n❌ 缺少 depth 字段，无法生成 RGBD")
        return False
    
    if slim_mode:
        # 精简模式：提取训练数据到新目录
        print(f"\n[3/3] 生成精简训练数据...")
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        total_original_size = 0
        total_slim_size = 0
        
        for pkl_file, episode in tqdm(episodes, desc="提取训练数据"):
            try:
                # 先添加 RGBD（如果没有）
                if 'rgbd' not in episode:
                    episode = add_rgbd_to_episode(episode)
                
                # 提取训练必需字段
                slim_episode = extract_training_data(episode, keep_optional)
                
                # 计算大小
                original_size = sum(v.nbytes for v in episode.values() if hasattr(v, 'nbytes'))
                slim_size = sum(v.nbytes for v in slim_episode.values() if hasattr(v, 'nbytes'))
                total_original_size += original_size
                total_slim_size += slim_size
                
                # 保存到新目录
                output_file = output_path / pkl_file.name
                with open(output_file, 'wb') as f:
                    pickle.dump(slim_episode, f)
                    
            except Exception as e:
                print(f"\n❌ 处理 {pkl_file.name} 失败: {e}")
                return False
        
        compression_ratio = (1 - total_slim_size / total_original_size) * 100
        print(f"  ✓ 已生成 {len(episodes)} 个精简文件")
        print(f"  原始大小: {total_original_size / 1024 / 1024:.1f} MB")
        print(f"  精简大小: {total_slim_size / 1024 / 1024:.1f} MB")
        print(f"  压缩率: {compression_ratio:.1f}%")
        
        final_output_dir = output_dir
        
    else:
        # 原地模式：只添加 RGBD 字段
        if has_rgbd and not force:
            print("\n✓ RGBD 已存在，跳过生成（使用 --force 强制重新生成）")
        else:
            print(f"\n[3/3] 生成 RGBD...")
            
            for pkl_file, episode in tqdm(episodes, desc="生成 RGBD"):
                try:
                    # 添加 RGBD
                    episode = add_rgbd_to_episode(episode)
                    
                    # 保存
                    with open(pkl_file, 'wb') as f:
                        pickle.dump(episode, f)
                        
                except Exception as e:
                    print(f"\n❌ 处理 {pkl_file.name} 失败: {e}")
                    return False
            
            print(f"  ✓ 已为 {len(episodes)} 个文件生成 RGBD")
        
        final_output_dir = data_dir
    
    # ========== 最终统计 ==========
    print("\n" + "=" * 60)
    print("预处理完成")
    print("=" * 60)
    
    # 重新加载验证
    if slim_mode:
        verify_file = Path(output_dir) / pkl_files[0].name
    else:
        verify_file = pkl_files[0]
    
    with open(verify_file, 'rb') as f:
        verified = pickle.load(f)
    
    print(f"数据格式:")
    for field in sorted(verified.keys()):
        v = verified[field]
        if hasattr(v, 'shape'):
            print(f"  {field:15s} {str(v.shape):20s} {str(v.dtype)}")
    
    print(f"\n下一步: 开始训练")
    print(f"  ./scripts/offline_train.sh --data-dir {final_output_dir}")
    
    return True


def main():
    parser = argparse.ArgumentParser(
        description='数据预处理脚本',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
    # 原地添加 RGBD 字段（保留所有原始数据）
    python training/preprocess_data.py output/data/multi_20260125_v9_enhanced
    
    # 生成精简训练数据到新目录（只保留训练必需字段）
    python training/preprocess_data.py output/data/xxx --output output/data/xxx_slim
    
    # 只检查数据，不修改
    python training/preprocess_data.py output/data/xxx --check-only
    
    # 强制重新生成
    python training/preprocess_data.py output/data/xxx --force

训练必需字段:
    rgbd, action, reward, goal_vector, goal_distance, is_first, is_last, is_terminal
        """
    )
    parser.add_argument('data_dir', type=str, help='数据集目录')
    parser.add_argument('--output', '-o', type=str, default=None,
                        help='输出目录（指定后生成精简数据）')
    parser.add_argument('--check-only', action='store_true', help='只检查数据，不修改文件')
    parser.add_argument('--force', action='store_true', help='强制重新生成（即使已存在）')
    parser.add_argument('--keep-optional', action='store_true', 
                        help='精简模式下保留可选字段（image, depth, velocity, position）')
    
    args = parser.parse_args()
    
    success = preprocess_dataset(
        args.data_dir,
        output_dir=args.output,
        check_only=args.check_only,
        force=args.force,
        keep_optional=args.keep_optional,
    )
    
    exit(0 if success else 1)


if __name__ == '__main__':
    main()
