#!/usr/bin/env python3
"""
合并多个数据集目录中的 pkl 文件为统一的训练数据集

用法:
    python scripts/merge_datasets.py --input-dir output/good_data --output-dir output/merged_data
"""

import argparse
import pickle
from pathlib import Path
import numpy as np
from datetime import datetime


def find_pkl_files(input_dir: Path) -> list:
    """递归查找所有 pkl 文件"""
    pkl_files = sorted(input_dir.rglob("*.pkl"))
    return pkl_files


def load_episode(pkl_path: Path) -> dict:
    """加载单个 episode 数据"""
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)
    return data


def merge_episodes(pkl_files: list, output_dir: Path) -> dict:
    """
    合并所有 episode 数据
    
    两种合并策略:
    1. 保持独立 episode: 将每个 pkl 重新编号后复制到输出目录
    2. 合并为连续数据: 将所有数据沿时间轴拼接（保持 is_first/is_last 边界）
    
    这里使用策略 1，因为 DreamerV3 需要 episode 边界信息
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    data_dir = output_dir / "data"
    data_dir.mkdir(exist_ok=True)
    
    total_steps = 0
    episode_info = []
    
    for i, pkl_path in enumerate(pkl_files):
        print(f"[{i+1}/{len(pkl_files)}] 处理: {pkl_path}")
        
        # 加载数据
        data = load_episode(pkl_path)
        
        # 获取 episode 长度
        episode_len = len(data['reward'])
        total_steps += episode_len
        
        # 记录信息
        source_dir = pkl_path.parent.parent.name  # multi_xxx
        episode_info.append({
            'source': str(pkl_path),
            'source_dir': source_dir,
            'new_index': i,
            'length': episode_len,
            'total_reward': float(np.sum(data['reward'])),
        })
        
        # 保存为新编号的文件
        new_path = data_dir / f"nav_episode_{i:04d}.pkl"
        with open(new_path, 'wb') as f:
            pickle.dump(data, f)
        
        print(f"    -> {new_path.name} (steps: {episode_len}, reward: {episode_info[-1]['total_reward']:.2f})")
    
    return {
        'total_episodes': len(pkl_files),
        'total_steps': total_steps,
        'episodes': episode_info,
    }


def main():
    parser = argparse.ArgumentParser(description="合并数据集")
    parser.add_argument('--input-dir', type=str, required=True,
                        help='输入目录（包含多个子目录的数据）')
    parser.add_argument('--output-dir', type=str, default=None,
                        help='输出目录（默认: output/merged_YYYYMMDD_HHMMSS）')
    args = parser.parse_args()
    
    input_dir = Path(args.input_dir)
    if not input_dir.exists():
        print(f"❌ 输入目录不存在: {input_dir}")
        return 1
    
    # 生成输出目录名
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = Path("output") / f"merged_{timestamp}"
    
    print("=" * 50)
    print("  数据集合并工具")
    print("=" * 50)
    print(f"  输入目录: {input_dir}")
    print(f"  输出目录: {output_dir}")
    print("=" * 50)
    
    # 查找所有 pkl 文件
    pkl_files = find_pkl_files(input_dir)
    print(f"\n找到 {len(pkl_files)} 个 pkl 文件:")
    for f in pkl_files:
        print(f"  - {f.relative_to(input_dir)}")
    
    if not pkl_files:
        print("❌ 未找到任何 pkl 文件")
        return 1
    
    # 合并数据
    print("\n开始合并...")
    summary = merge_episodes(pkl_files, output_dir)
    
    # 保存合并信息
    info_path = output_dir / "merge_info.pkl"
    with open(info_path, 'wb') as f:
        pickle.dump(summary, f)
    
    # 打印汇总
    print("\n" + "=" * 50)
    print("  合并完成!")
    print("=" * 50)
    print(f"  总 episode 数: {summary['total_episodes']}")
    print(f"  总 step 数: {summary['total_steps']}")
    print(f"  输出目录: {output_dir}")
    print(f"  数据目录: {output_dir / 'data'}")
    print("=" * 50)
    print("\n使用方法:")
    print(f"  ./scripts/offline_train.sh --data-dir {output_dir}")
    
    return 0


if __name__ == "__main__":
    exit(main())
