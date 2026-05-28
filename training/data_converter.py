#!/usr/bin/env python3
"""
数据转换器

将单帧数据转换为多帧堆叠数据，支持多种时序观测模式。
保持原始数据不变，生成新的数据集。
"""

import os
import sys
import pickle
import argparse
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from tqdm import tqdm

# 添加项目路径
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def stack_frames(
    images: np.ndarray,
    stack_size: int = 3,
    depth: Optional[np.ndarray] = None,
    max_depth: float = 10.0,
) -> np.ndarray:
    """
    将单帧图像序列转换为堆叠帧序列
    
    Args:
        images: 原始 RGB 图像序列 (N, H, W, 3)
        stack_size: 堆叠帧数
        depth: 深度图序列 (N, H, W) 或 (N, H, W, 1)，可选
        max_depth: 深度归一化最大值（米）
    
    Returns:
        堆叠后的图像序列
        - 无深度: (N, H, W, stack_size * 3)
        - 有深度: (N, H, W, stack_size * 4)
    """
    N, H, W, C = images.shape
    assert C == 3, f"输入图像应为 3 通道 RGB，实际为 {C} 通道"
    
    # 处理深度图
    if depth is not None:
        # 确保形状正确
        if len(depth.shape) == 3:
            depth = depth[:, :, :, np.newaxis]  # (N, H, W) -> (N, H, W, 1)
        
        # 归一化深度图到 uint8
        depth_normalized = np.clip(depth / max_depth, 0.0, 1.0)
        depth_uint8 = (depth_normalized * 255).astype(np.uint8)
        
        # 合并 RGB 和 Depth
        rgbd = np.concatenate([images, depth_uint8], axis=-1)  # (N, H, W, 4)
        channels_per_frame = 4
    else:
        rgbd = images
        channels_per_frame = 3
    
    # 输出通道数
    out_channels = stack_size * channels_per_frame
    stacked = np.zeros((N, H, W, out_channels), dtype=np.uint8)
    
    for i in range(N):
        frames = []
        for j in range(stack_size):
            # 获取过去的帧，如果不存在则复制当前帧
            idx = max(0, i - (stack_size - 1 - j))
            frames.append(rgbd[idx])
        
        # 堆叠
        stacked[i] = np.concatenate(frames, axis=-1)
    
    return stacked


def merge_rgb_depth(
    images: np.ndarray,
    depth: np.ndarray,
    max_depth: float = 10.0,
) -> np.ndarray:
    """
    合并 RGB 和深度图为 RGBD
    
    Args:
        images: RGB 图像序列 (N, H, W, 3)
        depth: 深度图序列 (N, H, W) 或 (N, H, W, 1)
        max_depth: 深度归一化最大值（米）
    
    Returns:
        RGBD 图像序列 (N, H, W, 4)
    """
    N, H, W, C = images.shape
    assert C == 3, f"输入图像应为 3 通道 RGB，实际为 {C} 通道"
    
    # 确保深度图形状正确
    if len(depth.shape) == 3:
        depth = depth[:, :, :, np.newaxis]
    
    # 归一化深度图到 uint8
    depth_normalized = np.clip(depth / max_depth, 0.0, 1.0)
    depth_uint8 = (depth_normalized * 255).astype(np.uint8)
    
    # 合并
    rgbd = np.concatenate([images, depth_uint8], axis=-1)
    return rgbd


def compute_motion_diff(
    images: np.ndarray,
    threshold: int = 10,
) -> np.ndarray:
    """
    计算帧差图（运动区域）
    
    Args:
        images: RGB 图像序列 (N, H, W, 3)
        threshold: 差分阈值
    
    Returns:
        帧差图序列 (N, H, W, 1)
    """
    import cv2
    
    N, H, W, C = images.shape
    motion_diff = np.zeros((N, H, W, 1), dtype=np.float32)
    
    for i in range(N):
        if i == 0:
            # 第一帧没有前一帧，差分为 0
            continue
        
        # 转灰度
        curr_gray = cv2.cvtColor(images[i], cv2.COLOR_RGB2GRAY)
        prev_gray = cv2.cvtColor(images[i-1], cv2.COLOR_RGB2GRAY)
        
        # 计算差分
        diff = cv2.absdiff(curr_gray, prev_gray)
        _, diff_thresh = cv2.threshold(diff, threshold, 255, cv2.THRESH_BINARY)
        
        # 归一化到 [0, 1]
        motion_diff[i, :, :, 0] = diff_thresh.astype(np.float32) / 255.0
    
    return motion_diff


def convert_episode(
    episode: Dict[str, np.ndarray],
    mode: str = "frame_stack",
    stack_size: int = 3,
    include_depth: bool = False,
    max_depth: float = 10.0,
) -> Dict[str, np.ndarray]:
    """
    转换单个回合的数据
    
    Args:
        episode: 原始回合数据
        mode: 转换模式
            - "single": 单帧（可选合并深度）
            - "frame_stack": 帧堆叠
            - "rgb_motion": RGB + 运动差分
            - "full": 帧堆叠 + 运动差分
        stack_size: 堆叠帧数
        include_depth: 是否包含深度图
        max_depth: 深度归一化最大值（米）
    
    Returns:
        转换后的回合数据
    """
    converted = episode.copy()
    images = episode['image']
    
    # 获取深度图（如果存在且需要）
    depth = None
    if include_depth and 'depth' in episode:
        depth = episode['depth']
    
    if mode == "single":
        if include_depth and depth is not None:
            # 单帧 RGBD
            converted['image'] = merge_rgb_depth(images, depth, max_depth)
        else:
            # 单帧 RGB（保持原样）
            converted['image'] = images
        
    elif mode == "frame_stack":
        # 帧堆叠（RGB 或 RGBD）
        converted['image'] = stack_frames(images, stack_size, depth, max_depth)
        
    elif mode == "rgb_motion":
        # RGB + 运动差分（不支持深度）
        converted['image'] = images
        converted['motion_diff'] = compute_motion_diff(images)
        
    elif mode == "full":
        # 帧堆叠 + 运动差分
        converted['image'] = stack_frames(images, stack_size, depth, max_depth)
        converted['motion_diff'] = compute_motion_diff(images)
    
    else:
        raise ValueError(f"未知模式: {mode}")
    
    # 移除原始深度图（已合并到 image 中）
    if include_depth and 'depth' in converted:
        del converted['depth']
    
    # 更新元数据
    metadata = converted.get('metadata', {})
    if not isinstance(metadata, dict):
        metadata = {}
    metadata = metadata.copy()
    
    metadata['temporal_mode'] = mode
    metadata['stack_size'] = stack_size if 'stack' in mode else 1
    metadata['include_depth'] = include_depth
    metadata['image_channels'] = converted['image'].shape[-1]
    converted['metadata'] = metadata
    
    return converted


def convert_dataset(
    input_dir: str,
    output_dir: str,
    mode: str = "frame_stack",
    stack_size: int = 3,
    include_depth: bool = False,
    max_depth: float = 10.0,
    overwrite: bool = False,
):
    """
    转换整个数据集
    
    Args:
        input_dir: 输入数据目录（单帧数据）
        output_dir: 输出数据目录（转换后数据）
        mode: 转换模式
        stack_size: 堆叠帧数
        include_depth: 是否包含深度图
        max_depth: 深度归一化最大值（米）
        overwrite: 是否覆盖已存在的输出
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    
    if not input_path.exists():
        raise FileNotFoundError(f"输入目录不存在: {input_dir}")
    
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"输出目录已存在: {output_dir}，使用 --overwrite 覆盖")
    
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 查找所有回合文件
    episode_files = sorted(input_path.glob("nav_episode_*.pkl"))
    
    if not episode_files:
        print(f"警告: 在 {input_dir} 中未找到回合文件")
        return
    
    # 检查第一个文件是否包含深度图
    with open(episode_files[0], 'rb') as f:
        first_episode = pickle.load(f)
    has_depth = 'depth' in first_episode
    
    if include_depth and not has_depth:
        print(f"警告: 数据集中没有深度图，将忽略 --include-depth 选项")
        include_depth = False
    
    # 计算预期通道数
    if mode == "single":
        expected_channels = 4 if include_depth else 3
    elif mode == "frame_stack":
        expected_channels = stack_size * (4 if include_depth else 3)
    elif mode == "rgb_motion":
        expected_channels = 3  # + motion_diff 单独存储
    elif mode == "full":
        expected_channels = stack_size * (4 if include_depth else 3)  # + motion_diff
    
    print(f"=" * 60)
    print(f"数据转换")
    print(f"=" * 60)
    print(f"  输入目录: {input_dir}")
    print(f"  输出目录: {output_dir}")
    print(f"  转换模式: {mode}")
    print(f"  堆叠帧数: {stack_size}")
    print(f"  包含深度: {include_depth}")
    print(f"  最大深度: {max_depth} 米")
    print(f"  回合数量: {len(episode_files)}")
    print(f"  预期通道: {expected_channels}")
    print()
    
    total_steps = 0
    converted = None
    
    for ep_file in tqdm(episode_files, desc="转换中"):
        # 加载原始数据
        with open(ep_file, 'rb') as f:
            episode = pickle.load(f)
        
        # 检查是否已经是多帧数据
        orig_channels = episode['image'].shape[-1]
        if orig_channels != 3:
            print(f"  跳过 {ep_file.name}: 已是多帧数据 (channels={orig_channels})")
            continue
        
        # 转换
        converted = convert_episode(
            episode,
            mode=mode,
            stack_size=stack_size,
            include_depth=include_depth,
            max_depth=max_depth,
        )
        
        # 保存
        output_file = output_path / ep_file.name
        with open(output_file, 'wb') as f:
            pickle.dump(converted, f)
        
        total_steps += len(episode['reward'])
    
    # 复制视频文件夹（如果存在）
    video_dir = input_path / "videos"
    if video_dir.exists():
        import shutil
        output_video_dir = output_path / "videos"
        if output_video_dir.exists():
            shutil.rmtree(output_video_dir)
        shutil.copytree(video_dir, output_video_dir)
        print(f"已复制视频文件夹")
    
    print()
    print(f"=" * 60)
    print(f"转换完成!")
    print(f"=" * 60)
    print(f"  总步数: {total_steps}")
    print(f"  输出通道数: {converted['image'].shape[-1] if converted else '未知'}")
    print(f"  输出目录: {output_dir}")
    
    # 生成数据集信息文件
    info = {
        'source_dir': str(input_dir),
        'temporal_mode': mode,
        'stack_size': stack_size,
        'include_depth': include_depth,
        'max_depth': max_depth,
        'num_episodes': len(episode_files),
        'total_steps': total_steps,
        'image_shape': list(converted['image'].shape[1:]) if converted else None,
        'image_channels': converted['image'].shape[-1] if converted else None,
    }
    
    info_file = output_path / "dataset_info.txt"
    with open(info_file, 'w') as f:
        f.write("数据集信息\n")
        f.write("=" * 40 + "\n")
        for k, v in info.items():
            f.write(f"{k}: {v}\n")
    
    print(f"  信息文件: {info_file}")
    
    return info


def print_help_examples():
    """打印使用示例"""
    print("""
使用示例:
=========

1. RGB 帧堆叠（3帧 → 9通道）:
   python data_converter.py input_data output_rgb_stack --mode frame_stack --stack-size 3

2. RGBD 帧堆叠（3帧 → 12通道，推荐用于动态避障）:
   python data_converter.py input_data output_rgbd_stack --mode frame_stack --stack-size 3 --include-depth

3. 单帧 RGBD（4通道）:
   python data_converter.py input_data output_rgbd --mode single --include-depth

4. RGB + 运动差分:
   python data_converter.py input_data output_motion --mode rgb_motion

5. 完整模式（帧堆叠 + 运动差分）:
   python data_converter.py input_data output_full --mode full --stack-size 3 --include-depth

输出通道数参考:
==============
  单帧 RGB:        3 通道
  单帧 RGBD:       4 通道
  3帧 RGB 堆叠:    9 通道
  3帧 RGBD 堆叠:  12 通道
  4帧 RGB 堆叠:   12 通道
  4帧 RGBD 堆叠:  16 通道
""")


def main():
    parser = argparse.ArgumentParser(
        description="将单帧数据转换为多帧堆叠数据（支持 RGB、RGBD、帧堆叠等多种模式）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # RGB 帧堆叠（9通道）
  %(prog)s input_data output_data --mode frame_stack --stack-size 3
  
  # RGBD 帧堆叠（12通道，推荐）
  %(prog)s input_data output_data --mode frame_stack --stack-size 3 --include-depth
  
  # 单帧 RGBD（4通道）
  %(prog)s input_data output_data --mode single --include-depth
"""
    )
    parser.add_argument("input_dir", help="输入数据目录（单帧 RGB + 深度数据）")
    parser.add_argument("output_dir", help="输出数据目录")
    parser.add_argument("--mode", default="frame_stack",
                       choices=["single", "frame_stack", "rgb_motion", "full"],
                       help="转换模式: single(单帧), frame_stack(帧堆叠), rgb_motion(RGB+运动差分), full(帧堆叠+运动差分)")
    parser.add_argument("--stack-size", type=int, default=3,
                       help="堆叠帧数（默认: 3）")
    parser.add_argument("--include-depth", action="store_true",
                       help="包含深度图（合并为 RGBD）")
    parser.add_argument("--max-depth", type=float, default=10.0,
                       help="深度归一化最大值，单位米（默认: 10.0）")
    parser.add_argument("--overwrite", action="store_true",
                       help="覆盖已存在的输出目录")
    parser.add_argument("--examples", action="store_true",
                       help="显示详细使用示例")
    
    args = parser.parse_args()
    
    if args.examples:
        print_help_examples()
        return
    
    convert_dataset(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        mode=args.mode,
        stack_size=args.stack_size,
        include_depth=args.include_depth,
        max_depth=args.max_depth,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
