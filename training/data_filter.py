#!/usr/bin/env python3
"""
数据筛选脚本 - 过滤低质量的训练数据

筛选标准:
1. 目标在前方时，前进动作占比 > 阈值
2. Episode 长度在合理范围内
3. 可选：只保留成功到达目标的 episode

使用方法:
    python training/filter_data.py --input output/data/nav_xxx --output output/data/nav_xxx_filtered
    python training/filter_data.py --input output/data/nav_xxx --analyze  # 仅分析，不筛选
"""

import argparse
import glob
import os
import pickle
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


def analyze_episode(data: Dict) -> Dict:
    """
    分析单个 episode 的质量
    
    返回:
        分析结果字典
    """
    actions = data['action']
    goal_vec = data['goal_vector']
    goal_dist = data.get('goal_distance', None)
    
    total_steps = len(actions)
    
    # 目标在前方的时刻 (goal_vector[0] > 0.5 表示目标大致在前方)
    front_mask = goal_vec[:, 0] > 0.5
    front_steps = front_mask.sum()
    
    # 目标在侧面的时刻
    side_mask = np.abs(goal_vec[:, 1]) > 0.5
    side_steps = side_mask.sum()
    
    result = {
        'total_steps': total_steps,
        'front_steps': int(front_steps),
        'side_steps': int(side_steps),
    }
    
    # 计算目标在前方时的动作分布
    if front_steps >= 10:
        front_actions = actions[front_mask, 0]  # 线速度
        result['front_forward_ratio'] = float((front_actions > 0).mean())
        result['front_backward_ratio'] = float((front_actions < 0).mean())
        result['front_zero_ratio'] = float((front_actions == 0).mean())
        result['front_avg_linear'] = float(front_actions.mean())
    else:
        result['front_forward_ratio'] = None
        result['front_backward_ratio'] = None
        result['front_zero_ratio'] = None
        result['front_avg_linear'] = None
    
    # 计算目标在侧面时的转向情况
    if side_steps >= 10:
        # 目标在左侧 (goal_vec[1] > 0) 应该左转 (angular > 0)
        left_mask = goal_vec[:, 1] > 0.3
        right_mask = goal_vec[:, 1] < -0.3
        
        if left_mask.sum() >= 5:
            result['left_turn_correct'] = float((actions[left_mask, 1] > 0).mean())
        else:
            result['left_turn_correct'] = None
            
        if right_mask.sum() >= 5:
            result['right_turn_correct'] = float((actions[right_mask, 1] < 0).mean())
        else:
            result['right_turn_correct'] = None
    else:
        result['left_turn_correct'] = None
        result['right_turn_correct'] = None
    
    # 计算最终距离（判断是否到达目标）
    if goal_dist is not None and len(goal_dist) > 0:
        result['initial_distance'] = float(goal_dist[0])
        result['final_distance'] = float(goal_dist[-1])
        result['reached_target'] = goal_dist[-1] < 0.5  # 小于 0.5m 认为到达
    else:
        result['initial_distance'] = None
        result['final_distance'] = None
        result['reached_target'] = None
    
    return result


def filter_episodes(
    input_dir: str,
    output_dir: str,
    min_forward_ratio: float = 0.6,
    min_steps: int = 50,
    max_steps: int = 2000,
    require_success: bool = False,
    copy_videos: bool = True,
    dry_run: bool = False
) -> Tuple[List[str], List[str]]:
    """
    筛选 episode 数据
    
    参数:
        input_dir: 输入数据目录
        output_dir: 输出数据目录
        min_forward_ratio: 目标在前方时，前进动作的最小占比
        min_steps: 最小步数
        max_steps: 最大步数
        require_success: 是否要求成功到达目标
        copy_videos: 是否复制对应的视频文件
        dry_run: 仅分析，不实际复制文件
    
    返回:
        (保留的文件列表, 过滤掉的文件列表)
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    
    episode_files = sorted(glob.glob(str(input_path / 'nav_episode_*.pkl')))
    
    if not episode_files:
        print(f"错误: 在 {input_dir} 中未找到 episode 文件")
        return [], []
    
    kept_files = []
    filtered_files = []
    
    print(f"\n{'='*70}")
    print(f"数据筛选分析")
    print(f"{'='*70}")
    print(f"输入目录: {input_dir}")
    print(f"Episode 数量: {len(episode_files)}")
    print(f"筛选条件:")
    print(f"  - 目标在前方时前进比例 >= {min_forward_ratio*100:.0f}%")
    print(f"  - 步数范围: {min_steps} - {max_steps}")
    if require_success:
        print(f"  - 要求成功到达目标")
    print(f"{'='*70}\n")
    
    print(f"{'Episode':<25} {'步数':>6} {'前方步':>6} {'前进%':>7} {'后退%':>7} {'结果':<10}")
    print("-" * 70)
    
    for ep_file in episode_files:
        with open(ep_file, 'rb') as f:
            data = pickle.load(f)
        
        analysis = analyze_episode(data)
        ep_name = os.path.basename(ep_file)
        
        # 检查筛选条件
        reasons = []
        
        # 条件1: 步数范围
        if analysis['total_steps'] < min_steps:
            reasons.append(f"步数过少({analysis['total_steps']})")
        if analysis['total_steps'] > max_steps:
            reasons.append(f"步数过多({analysis['total_steps']})")
        
        # 条件2: 前进比例
        if analysis['front_forward_ratio'] is not None:
            if analysis['front_forward_ratio'] < min_forward_ratio:
                reasons.append(f"前进比例低({analysis['front_forward_ratio']*100:.0f}%)")
        elif analysis['front_steps'] < 10:
            # 目标在前方的步数太少，可能是特殊情况，保留
            pass
        
        # 条件3: 成功到达（可选）
        if require_success and analysis['reached_target'] is not None:
            if not analysis['reached_target']:
                reasons.append("未到达目标")
        
        # 判断是否保留
        keep = len(reasons) == 0
        
        # 打印结果
        forward_str = f"{analysis['front_forward_ratio']*100:.1f}" if analysis['front_forward_ratio'] else "N/A"
        backward_str = f"{analysis['front_backward_ratio']*100:.1f}" if analysis['front_backward_ratio'] else "N/A"
        
        if keep:
            status = "✓ 保留"
            kept_files.append(ep_file)
        else:
            status = f"✗ {reasons[0]}"
            filtered_files.append(ep_file)
        
        print(f"{ep_name:<25} {analysis['total_steps']:>6} {analysis['front_steps']:>6} "
              f"{forward_str:>7} {backward_str:>7} {status:<10}")
    
    # 统计
    print("-" * 70)
    kept_steps = 0
    filtered_steps = 0
    
    for f in kept_files:
        with open(f, 'rb') as file:
            data = pickle.load(file)
        kept_steps += len(data['action'])
    
    for f in filtered_files:
        with open(f, 'rb') as file:
            data = pickle.load(file)
        filtered_steps += len(data['action'])
    
    print(f"\n{'='*70}")
    print(f"筛选结果汇总")
    print(f"{'='*70}")
    print(f"保留: {len(kept_files)} 个 episode, {kept_steps} 步")
    print(f"过滤: {len(filtered_files)} 个 episode, {filtered_steps} 步")
    print(f"保留比例: {len(kept_files)}/{len(episode_files)} ({len(kept_files)/len(episode_files)*100:.1f}%)")
    print(f"步数保留比例: {kept_steps}/{kept_steps+filtered_steps} ({kept_steps/(kept_steps+filtered_steps)*100:.1f}%)")
    
    # 复制文件
    if not dry_run and kept_files:
        print(f"\n正在复制文件到 {output_dir}...")
        output_path.mkdir(parents=True, exist_ok=True)
        
        # 复制 episode 文件，重新编号
        for i, src_file in enumerate(kept_files):
            dst_file = output_path / f"nav_episode_{i:04d}.pkl"
            shutil.copy2(src_file, dst_file)
            print(f"  {os.path.basename(src_file)} -> {dst_file.name}")
        
        # 复制视频文件（如果存在）
        if copy_videos:
            video_dir = input_path / 'videos'
            if video_dir.exists():
                out_video_dir = output_path / 'videos'
                out_video_dir.mkdir(exist_ok=True)
                
                for i, src_file in enumerate(kept_files):
                    # 从 pkl 文件名推断视频文件名
                    ep_idx = os.path.basename(src_file).replace('nav_episode_', '').replace('.pkl', '')
                    src_video = video_dir / f"episode_{ep_idx}.mp4"
                    if src_video.exists():
                        dst_video = out_video_dir / f"episode_{i:04d}.mp4"
                        shutil.copy2(src_video, dst_video)
        
        print(f"\n✓ 筛选完成! 输出目录: {output_dir}")
    elif dry_run:
        print(f"\n[Dry Run] 未实际复制文件")
    
    return kept_files, filtered_files


def main():
    parser = argparse.ArgumentParser(
        description='筛选训练数据',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 仅分析数据质量
  python training/filter_data.py --input output/data/nav_xxx --analyze
  
  # 筛选数据到新目录
  python training/filter_data.py --input output/data/nav_xxx --output output/data/nav_xxx_filtered
  
  # 使用更严格的筛选条件
  python training/filter_data.py --input output/data/nav_xxx --output output/data/nav_filtered \\
      --min-forward-ratio 0.7 --require-success
        """
    )
    
    parser.add_argument('--input', '-i', type=str, required=True,
                        help='输入数据目录')
    parser.add_argument('--output', '-o', type=str, default=None,
                        help='输出数据目录 (不指定则自动命名为 input_filtered)')
    parser.add_argument('--analyze', '-a', action='store_true',
                        help='仅分析，不筛选复制')
    parser.add_argument('--min-forward-ratio', type=float, default=0.6,
                        help='目标在前方时前进动作的最小占比 (默认: 0.6)')
    parser.add_argument('--min-steps', type=int, default=50,
                        help='Episode 最小步数 (默认: 50)')
    parser.add_argument('--max-steps', type=int, default=2000,
                        help='Episode 最大步数 (默认: 2000)')
    parser.add_argument('--require-success', action='store_true',
                        help='只保留成功到达目标的 episode')
    parser.add_argument('--no-videos', action='store_true',
                        help='不复制视频文件')
    
    args = parser.parse_args()
    
    # 确定输出目录
    if args.output is None:
        args.output = args.input.rstrip('/') + '_filtered'
    
    # 执行筛选
    filter_episodes(
        input_dir=args.input,
        output_dir=args.output,
        min_forward_ratio=args.min_forward_ratio,
        min_steps=args.min_steps,
        max_steps=args.max_steps,
        require_success=args.require_success,
        copy_videos=not args.no_videos,
        dry_run=args.analyze
    )


if __name__ == '__main__':
    main()
