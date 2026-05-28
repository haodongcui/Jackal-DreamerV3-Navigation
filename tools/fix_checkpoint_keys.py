#!/usr/bin/env python3
"""
修复 checkpoint 中键名不一致的问题

问题描述：
  - 主参数使用: goal_distance, goal_vector (带下划线)
  - 优化器状态使用: goaldistance, goalvector (无下划线)
  
这会导致 chex.assert_trees_all_equal_shapes 检查失败。

此脚本会规范化所有键名，确保一致性。
"""

import pickle
import re
import shutil
from pathlib import Path
import argparse


def normalize_key(key: str, add_underscore: bool = True) -> str:
    """
    规范化键名
    
    Args:
        key: 原始键名
        add_underscore: True 添加下划线，False 移除下划线
    
    Returns:
        规范化后的键名
    """
    if add_underscore:
        # goaldistance -> goal_distance, goalvector -> goal_vector
        key = re.sub(r'goaldistance', 'goal_distance', key)
        key = re.sub(r'goalvector', 'goal_vector', key)
    else:
        # goal_distance -> goaldistance, goal_vector -> goalvector
        key = re.sub(r'goal_distance', 'goaldistance', key)
        key = re.sub(r'goal_vector', 'goalvector', key)
    return key


def fix_checkpoint(ckpt_path: Path, output_path: Path = None, backup: bool = True):
    """
    修复 checkpoint 中的键名
    
    Args:
        ckpt_path: checkpoint 目录路径
        output_path: 输出路径（如果为 None，则原地修复）
        backup: 是否备份原文件
    """
    ckpt_path = Path(ckpt_path)
    
    # 找到 agent.pkl 文件
    if ckpt_path.is_file():
        agent_file = ckpt_path
        ckpt_dir = ckpt_path.parent
    else:
        # 查找 ckpt 目录
        if (ckpt_path / 'ckpt').exists():
            ckpt_dir = ckpt_path / 'ckpt'
        else:
            ckpt_dir = ckpt_path
        
        # 读取 latest 文件
        latest_file = ckpt_dir / 'latest'
        if latest_file.exists():
            latest = latest_file.read_text().strip()
            agent_file = ckpt_dir / latest / 'agent.pkl'
        else:
            # 找到最新的子目录
            subdirs = [d for d in ckpt_dir.iterdir() if d.is_dir()]
            if subdirs:
                subdirs.sort(key=lambda x: x.stat().st_mtime, reverse=True)
                agent_file = subdirs[0] / 'agent.pkl'
            else:
                print(f"❌ 在 {ckpt_dir} 中找不到 checkpoint 文件")
                return False
    
    if not agent_file.exists():
        print(f"❌ 文件不存在: {agent_file}")
        return False
    
    print(f"读取 checkpoint: {agent_file}")
    
    # 备份
    if backup:
        backup_file = agent_file.with_suffix('.pkl.bak')
        if not backup_file.exists():
            shutil.copy(agent_file, backup_file)
            print(f"✓ 备份到: {backup_file}")
    
    # 读取数据
    with open(agent_file, 'rb') as f:
        data = pickle.load(f)
    
    if 'params' not in data:
        print("❌ checkpoint 中没有 'params' 键")
        return False
    
    params = data['params']
    
    # 检查是否需要修复
    inconsistent_keys = []
    for key in params.keys():
        if 'goalvector' in key or 'goaldistance' in key:
            inconsistent_keys.append(key)
    
    if not inconsistent_keys:
        print("✓ checkpoint 键名已一致，无需修复")
        return True
    
    print(f"发现 {len(inconsistent_keys)} 个不一致的键名:")
    for k in inconsistent_keys[:5]:
        print(f"  {k}")
    if len(inconsistent_keys) > 5:
        print(f"  ... 还有 {len(inconsistent_keys) - 5} 个")
    
    # 规范化键名
    new_params = {}
    fixed_count = 0
    for key, value in params.items():
        new_key = normalize_key(key, add_underscore=True)
        if new_key != key:
            fixed_count += 1
        new_params[new_key] = value
    
    print(f"修复了 {fixed_count} 个键名")
    
    # 更新数据
    data['params'] = new_params
    
    # 确定输出路径
    if output_path:
        output_file = Path(output_path)
        if output_file.is_dir():
            output_file = output_file / 'agent.pkl'
        output_file.parent.mkdir(parents=True, exist_ok=True)
    else:
        output_file = agent_file
    
    # 保存
    with open(output_file, 'wb') as f:
        pickle.dump(data, f)
    
    print(f"✓ 已保存到: {output_file}")
    return True


def verify_checkpoint(ckpt_path: Path):
    """验证 checkpoint 键名一致性"""
    ckpt_path = Path(ckpt_path)
    
    # 找到 agent.pkl 文件
    if ckpt_path.is_file():
        agent_file = ckpt_path
    else:
        if (ckpt_path / 'ckpt').exists():
            ckpt_dir = ckpt_path / 'ckpt'
        else:
            ckpt_dir = ckpt_path
        
        latest_file = ckpt_dir / 'latest'
        if latest_file.exists():
            latest = latest_file.read_text().strip()
            agent_file = ckpt_dir / latest / 'agent.pkl'
        else:
            subdirs = [d for d in ckpt_dir.iterdir() if d.is_dir()]
            if subdirs:
                subdirs.sort(key=lambda x: x.stat().st_mtime, reverse=True)
                agent_file = subdirs[0] / 'agent.pkl'
            else:
                print(f"❌ 在 {ckpt_dir} 中找不到 checkpoint 文件")
                return
    
    print(f"验证 checkpoint: {agent_file}")
    
    with open(agent_file, 'rb') as f:
        data = pickle.load(f)
    
    params = data.get('params', {})
    
    # 统计键名
    with_underscore = []
    without_underscore = []
    
    for key in params.keys():
        if 'goal_distance' in key or 'goal_vector' in key:
            with_underscore.append(key)
        elif 'goaldistance' in key or 'goalvector' in key:
            without_underscore.append(key)
    
    print(f"\n键名统计:")
    print(f"  带下划线 (goal_distance/goal_vector): {len(with_underscore)} 个")
    print(f"  无下划线 (goaldistance/goalvector): {len(without_underscore)} 个")
    
    if with_underscore and without_underscore:
        print(f"\n⚠️  键名不一致！需要修复")
        print(f"\n带下划线的键 (示例):")
        for k in with_underscore[:3]:
            print(f"  {k}")
        print(f"\n无下划线的键 (示例):")
        for k in without_underscore[:3]:
            print(f"  {k}")
    elif without_underscore:
        print(f"\n⚠️  所有键都没有下划线，可能需要添加下划线")
    else:
        print(f"\n✓ 键名一致")


def main():
    parser = argparse.ArgumentParser(description='修复 checkpoint 键名')
    parser.add_argument('checkpoint', type=str, help='checkpoint 路径')
    parser.add_argument('--output', '-o', type=str, default=None,
                       help='输出路径（不指定则原地修复）')
    parser.add_argument('--no-backup', action='store_true',
                       help='不备份原文件')
    parser.add_argument('--verify', '-v', action='store_true',
                       help='只验证，不修复')
    
    args = parser.parse_args()
    
    ckpt_path = Path(args.checkpoint)
    
    if args.verify:
        verify_checkpoint(ckpt_path)
    else:
        output_path = Path(args.output) if args.output else None
        fix_checkpoint(ckpt_path, output_path, backup=not args.no_backup)


if __name__ == '__main__':
    main()
