#!/usr/bin/env python3
"""
DreamerV3 离线训练入口脚本

使用方法:
    python -m training.train --data-dir output/data/nav_xxx --logdir output/runs/xxx
    
    # 或者直接运行
    python training/train.py --data-dir output/data/nav_xxx
"""

import argparse
import sys
import os
import re
import functools
from pathlib import Path
from datetime import datetime

# 确保项目根目录在路径中
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# ============================================================
# 抑制 ninjax 的调试输出（层名称刷屏）
# ============================================================
def _patch_ninjax_verbose():
    """修补 ninjax.flatten 函数，去掉调试 print"""
    try:
        import ninjax
        import jax
        
        def patched_flatten(tree):
            items, treedef = jax.tree_util.tree_flatten_with_path(tree)
            # 处理空树的情况
            if not items:
                return {}, ([], treedef)  # 关键修复：必须返回 (keys, treedef) 元组！
            paths, values = zip(*items)
            def tostr(key):
                key = key.key if hasattr(key, 'key') else key
                # 原代码这里有 print(str(key))，已移除
                key = re.sub(r'[^a-z0-9-_/]+', '_', str(key).lower()).replace('_/', '').replace('_', '')
                return key
            spaths = [[tostr(x) for x in path] for path in paths]
            keys = ['/'.join(x for x in spath if x) for spath in spaths]
            if len(set(keys)) < len(keys):
                raise ValueError(
                    'Cannot flatten PyTree to dict because paths are ambiguous '
                    'after converting them to string keys.\n'
                    f'Paths: {paths}\nKeys: {keys}')
            items_dict = dict(sorted(list(zip(keys, values)), key=lambda x: x[0]))
            # 关键修复：treedef 必须是 (keys, treedef) 元组，供 unflatten 使用！
            return items_dict, (keys, treedef)
        
        # 替换原函数
        ninjax.ninjax.flatten = patched_flatten
    except Exception:
        pass  # 如果修补失败，继续运行

_patch_ninjax_verbose()
# ============================================================

from training.trainer import OfflineTrainer
from training.configs import JACKAL_CONFIGS


def format_steps(steps: int) -> str:
    """格式化步数为易读格式，如 10w, 200w, 2000w"""
    if steps >= 10000:
        return f"{steps // 10000}w"
    elif steps >= 1000:
        return f"{steps // 1000}k"
    else:
        return str(steps)


def parse_args():
    parser = argparse.ArgumentParser(
        description='DreamerV3 离线训练',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
    # 基础训练
    python training/train.py --data-dir output/data/nav_xxx
    
    # 指定模型大小和步数
    python training/train.py --data-dir output/data/nav_xxx --size 50m --steps 100000
    
    # 多 GPU 训练
    python training/train.py --data-dir output/data/nav_xxx --gpus 0,1,2,3
    
    # 继续训练
    python training/train.py --data-dir output/data/nav_xxx --checkpoint output/runs/xxx/ckpt
        """
    )
    
    # 必需参数
    parser.add_argument('--data-dir', type=str, required=True,
                        help='数据目录路径')
    
    # 可选参数
    parser.add_argument('--logdir', type=str, default='',
                        help='日志目录 (默认: 自动生成)')
    parser.add_argument('--config', type=str, default='jackal',
                        choices=['jackal', 'jackal_multigpu', 'jackal_smalldata', 'jackal_debug'],
                        help='配置名称 (默认: jackal)')
    parser.add_argument('--size', type=str, default='50m',
                        choices=['12m', '25m', '50m', '100m', '200m'],
                        help='模型大小 (默认: 50m)')
    parser.add_argument('--steps', type=int, default=None,
                        help='训练步数 (覆盖配置)')
    parser.add_argument('--save-every-steps', type=int, default=None,
                        help='每隔多少步保存一次 checkpoint')
    parser.add_argument('--batch-size', type=int, default=None,
                        help='批量大小 (覆盖配置)')
    parser.add_argument('--batch-length', type=int, default=None,
                        help='序列长度 (覆盖配置)')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='继续训练的 checkpoint 路径')
    parser.add_argument('--gpus', type=str, default=None,
                        help='使用的 GPU 设备，逗号分隔 (如: 0,1,2,3)')
    parser.add_argument('--name', type=str, default=None,
                        help='自定义训练名称 (用于输出目录命名)')
    parser.add_argument('--use-rgbd', action='store_true',
                        help='使用 RGBD 融合输入 (RGB + Depth = 4 通道)')
    parser.add_argument('--use-velocity', action='store_true',
                        help='使用速度作为额外输入 (linear, angular)')
    parser.add_argument('--use-obstacle', action='store_true',
                        help='使用障碍物距离向量 (左/中/右 3 通道)')
    parser.add_argument('--debug', action='store_true',
                        help='调试模式')
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    # 显示 banner
    print("""
    ╔═══════════════════════════════════════════════════════════╗
    ║                                                           ║
    ║         DreamerV3 离线训练 - Jackal Navigation           ║
    ║                                                           ║
    ╚═══════════════════════════════════════════════════════════╝
    """)
    
    # 转换数据目录为绝对路径
    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute():
        data_dir = PROJECT_ROOT / data_dir
    
    if not data_dir.exists():
        print(f"❌ 数据目录不存在: {data_dir}")
        sys.exit(1)
    
    # 生成日志目录
    if args.logdir:
        logdir = Path(args.logdir)
        if not logdir.is_absolute():
            logdir = PROJECT_ROOT / logdir
    else:
        # 使用自定义名称或数据目录名
        name_part = args.name if args.name else data_dir.name
        date_short = datetime.now().strftime('%m%d')  # 简短日期 MMDD
        
        # 获取训练步数（命令行参数优先，否则从配置获取）
        cfg = JACKAL_CONFIGS.get(args.config, JACKAL_CONFIGS['jackal'])
        steps = args.steps if args.steps else cfg['run']['steps']
        steps_str = format_steps(steps)
        
        # 格式：run_{日期}_{名称}_{步数}，如果不是 50m 则追加模型大小
        if args.size == '50m':
            logdir = PROJECT_ROOT / 'output' / 'runs' / f'run_{date_short}_{name_part}_{steps_str}'
        else:
            logdir = PROJECT_ROOT / 'output' / 'runs' / f'run_{date_short}_{name_part}_{steps_str}_{args.size}'
    
    # 解析 GPU 设备
    gpu_devices = None
    if args.gpus:
        gpu_devices = [int(x.strip()) for x in args.gpus.split(',')]
    
    # 调试模式
    config_name = args.config
    if args.debug:
        config_name = 'jackal_debug'
    
    # 打印配置
    print(f"配置:")
    print(f"  数据目录: {data_dir}")
    print(f"  日志目录: {logdir}")
    print(f"  配置: {config_name}")
    print(f"  模型大小: {args.size}")
    if args.use_rgbd:
        print(f"  输入模式: RGBD (4 通道)")
    if args.use_velocity:
        print(f"  速度输入: 启用")
    if args.use_obstacle:
        print(f"  障碍物输入: 启用 (左/中/右)")
    if args.steps:
        print(f"  训练步数: {args.steps}")
    if args.save_every_steps:
        print(f"  保存间隔: 每 {args.save_every_steps:,} 步")
    if args.batch_size:
        print(f"  批量大小: {args.batch_size}")
    if gpu_devices:
        print(f"  GPU 设备: {gpu_devices}")
    if args.checkpoint:
        print(f"  继续训练: {args.checkpoint}")
    print()
    
    # 创建训练器
    trainer = OfflineTrainer(
        data_dir=str(data_dir),
        logdir=str(logdir),
        config_name=config_name,
        model_size=args.size,
        batch_size=args.batch_size,
        batch_length=args.batch_length,
        steps=args.steps,
        save_every_steps=args.save_every_steps,
        checkpoint=args.checkpoint,
        gpu_devices=gpu_devices,
        use_rgbd=args.use_rgbd,
        use_velocity=args.use_velocity,
        use_obstacle=args.use_obstacle,
    )
    
    # 开始训练
    checkpoint_path = trainer.train()
    
    print(f"\n完成！Checkpoint 保存在: {checkpoint_path}")
    print(f"\n后续步骤:")
    print(f"  # 查看训练曲线")
    print(f"  tensorboard --logdir {logdir}")
    print(f"\n  # 同步 checkpoint（可选）")
    print(f"  SYNC_SERVER=user@host:~/jackal_dreamer ./scripts/sync.sh push {checkpoint_path}")


if __name__ == '__main__':
    main()
