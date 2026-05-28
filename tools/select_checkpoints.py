#!/usr/bin/env python3
"""
Checkpoint 选择工具：从训练运行中提取推荐的模型权重用于部署

用法:
    # 自动推荐并提取权重 (默认提取 50%, 75%, 100% 训练进度的 checkpoint)
    python tools/select_checkpoints.py --run output/runs/run_xxx
    
    # 指定输出目录名
    python tools/select_checkpoints.py --run output/runs/run_xxx --output output/runs/run_xxx_selected
    
    # 手动指定要提取的步数 (单位: M, 即百万步)
    python tools/select_checkpoints.py --run output/runs/run_xxx --steps 100 150 200
    
    # 查看所有可用的 checkpoint 而不提取
    python tools/select_checkpoints.py --run output/runs/run_xxx --list
    
    # 提取所有 checkpoint
    python tools/select_checkpoints.py --run output/runs/run_xxx --all
"""

import argparse
import pickle
import json
import shutil
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime


def load_step(ckpt_dir: Path) -> int:
    """从 checkpoint 目录加载训练步数"""
    step_file = ckpt_dir / "step.pkl"
    if step_file.exists():
        with open(step_file, 'rb') as f:
            return pickle.load(f)
    return 0


def get_checkpoint_info(run_dir: Path) -> List[Dict[str, Any]]:
    """获取所有 checkpoint 的信息"""
    ckpt_dir = run_dir / "ckpt"
    if not ckpt_dir.exists():
        raise FileNotFoundError(f"Checkpoint 目录不存在: {ckpt_dir}")
    
    checkpoints = []
    for ckpt in sorted(ckpt_dir.iterdir()):
        if ckpt.is_dir() and ckpt.name.startswith('2'):  # 时间戳格式
            step = load_step(ckpt)
            agent_file = ckpt / "agent.pkl"
            size_mb = agent_file.stat().st_size / (1024 * 1024) if agent_file.exists() else 0
            
            checkpoints.append({
                'name': ckpt.name,
                'path': ckpt,
                'step': step,
                'step_m': step / 1_000_000,
                'size_mb': size_mb,
            })
    
    return checkpoints


def analyze_training_metrics(run_dir: Path) -> Dict[str, Any]:
    """分析训练指标"""
    metrics_file = run_dir / "metrics.jsonl"
    if not metrics_file.exists():
        return {}
    
    # 收集关键指标
    milestones = {}
    last_data = None
    
    with open(metrics_file, 'r') as f:
        for line in f:
            try:
                data = json.loads(line)
                step = data.get('step', 0)
                step_m = step / 1_000_000
                
                # 记录关键里程碑 (每 25M)
                milestone_key = int(step_m / 25) * 25
                if milestone_key not in milestones or abs(step_m - milestone_key) < abs(milestones[milestone_key]['step_m'] - milestone_key):
                    milestones[milestone_key] = {
                        'step': step,
                        'step_m': step_m,
                        'image_loss': data.get('train/loss/image'),
                        'dyn_loss': data.get('train/loss/dyn'),
                        'goal_vector_loss': data.get('train/loss/goal_vector'),
                        'goal_distance_loss': data.get('train/loss/goal_distance'),
                        'reward': data.get('train/rew'),
                    }
                last_data = data
            except:
                pass
    
    return {
        'milestones': milestones,
        'final_step': last_data.get('step', 0) if last_data else 0,
    }


def recommend_checkpoints(checkpoints: List[Dict], 
                          num_recommendations: int = 3) -> List[Dict]:
    """
    推荐部署用的 checkpoint
    
    策略: 
    - 对于长训练 (>100M步)，选择后半段的 checkpoint (75%, 87.5%, 100%)
    - 这是因为模型在训练后期通常更成熟，但最终模型不一定最好（可能过拟合）
    - 选择几个不同阶段的模型便于对比测试
    """
    if not checkpoints:
        return []
    
    # 按步数排序
    sorted_ckpts = sorted(checkpoints, key=lambda x: x['step'])
    min_step = sorted_ckpts[0]['step']
    max_step = sorted_ckpts[-1]['step']
    step_range = max_step - min_step
    
    # 根据训练时长选择策略
    if step_range > 50_000_000:  # 训练超过 50M 步
        # 选择后半段: 75%, 87.5%, 100% 的位置
        target_percentages = [0.75, 0.875, 1.0]
    else:
        # 较短训练: 50%, 75%, 100%
        target_percentages = [0.5, 0.75, 1.0]
    
    recommendations = []
    for pct in target_percentages[:num_recommendations]:
        target_step = min_step + int(step_range * pct)
        # 找到最接近的 checkpoint
        closest = min(sorted_ckpts, key=lambda x: abs(x['step'] - target_step))
        if closest not in recommendations:
            recommendations.append(closest)
    
    # 如果推荐数量不足，从后往前补充
    if len(recommendations) < num_recommendations:
        for ckpt in reversed(sorted_ckpts):
            if ckpt not in recommendations:
                recommendations.append(ckpt)
                if len(recommendations) >= num_recommendations:
                    break
    
    return sorted(recommendations, key=lambda x: x['step'])


def find_checkpoint_by_step(checkpoints: List[Dict], 
                            target_step_m: float) -> Optional[Dict]:
    """根据步数(百万)找到最接近的 checkpoint"""
    target_step = int(target_step_m * 1_000_000)
    closest = min(checkpoints, key=lambda x: abs(x['step'] - target_step))
    return closest


def copy_checkpoint(ckpt: Dict, output_dir: Path, name_suffix: str):
    """复制 checkpoint 到目标目录"""
    step_m = int(ckpt['step_m'])
    dest_name = f"{name_suffix}_{step_m}M"
    dest_dir = output_dir / dest_name
    
    dest_dir.mkdir(parents=True, exist_ok=True)
    
    # 复制所有文件
    for file in ckpt['path'].iterdir():
        shutil.copy2(file, dest_dir / file.name)
    
    return dest_dir


def print_checkpoints_table(checkpoints: List[Dict], 
                            metrics: Optional[Dict] = None,
                            highlight: List[Dict] = None):
    """打印 checkpoint 表格"""
    highlight_steps = {c['step'] for c in (highlight or [])}
    
    print("\n" + "=" * 80)
    print("可用的 Checkpoint")
    print("=" * 80)
    print(f"{'序号':>4} | {'步数(M)':>10} | {'大小':>8} | {'Checkpoint 名称':>25} | 推荐")
    print("-" * 80)
    
    for i, ckpt in enumerate(checkpoints, 1):
        is_recommended = "  ★" if ckpt['step'] in highlight_steps else ""
        print(f"{i:>4} | {ckpt['step_m']:>10.1f} | {ckpt['size_mb']:>6.0f}MB | {ckpt['name']:>25} |{is_recommended}")
    
    # 打印训练指标摘要
    if metrics and metrics.get('milestones'):
        print("\n" + "-" * 80)
        print("训练指标摘要")
        print("-" * 80)
        print(f"{'步数(M)':>10} | {'Image Loss':>12} | {'Dyn Loss':>10} | {'Goal Vec':>10} | {'Reward':>8}")
        print("-" * 80)
        
        for step_m in sorted(metrics['milestones'].keys()):
            m = metrics['milestones'][step_m]
            img = f"{m['image_loss']:.2f}" if m['image_loss'] else "N/A"
            dyn = f"{m['dyn_loss']:.3f}" if m['dyn_loss'] else "N/A"
            gv = f"{m['goal_vector_loss']:.6f}" if m['goal_vector_loss'] else "N/A"
            rew = f"{m['reward']:.4f}" if m['reward'] else "N/A"
            print(f"{m['step_m']:>10.1f} | {img:>12} | {dyn:>10} | {gv:>10} | {rew:>8}")


def main():
    parser = argparse.ArgumentParser(
        description="从训练运行中选择和提取 checkpoint 用于部署",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
    # 自动推荐并提取
    python tools/select_checkpoints.py --run output/runs/run_0131_xxx
    
    # 查看所有可用的 checkpoint
    python tools/select_checkpoints.py --run output/runs/run_0131_xxx --list
    
    # 手动指定步数 (单位 M)
    python tools/select_checkpoints.py --run output/runs/run_0131_xxx --steps 150 175 200
    
    # 提取所有 checkpoint
    python tools/select_checkpoints.py --run output/runs/run_0131_xxx --all
        """
    )
    
    parser.add_argument('--run', '-r', type=str, required=True,
                        help='训练运行目录路径')
    parser.add_argument('--output', '-o', type=str, default=None,
                        help='输出目录 (默认: {run_dir}_selected)')
    parser.add_argument('--steps', '-s', type=float, nargs='+', default=None,
                        help='手动指定要提取的步数 (单位: M, 百万步)')
    parser.add_argument('--list', '-l', action='store_true',
                        help='仅列出可用的 checkpoint, 不进行提取')
    parser.add_argument('--all', '-a', action='store_true',
                        help='提取所有 checkpoint')
    parser.add_argument('--num', '-n', type=int, default=3,
                        help='自动推荐时提取的 checkpoint 数量 (默认: 3)')
    parser.add_argument('--quiet', '-q', action='store_true',
                        help='安静模式')
    
    args = parser.parse_args()
    
    # 解析路径
    run_dir = Path(args.run)
    if not run_dir.exists():
        print(f"错误: 训练运行目录不存在: {run_dir}")
        return 1
    
    # 获取 checkpoint 信息
    try:
        checkpoints = get_checkpoint_info(run_dir)
    except FileNotFoundError as e:
        print(f"错误: {e}")
        return 1
    
    if not checkpoints:
        print("错误: 未找到任何 checkpoint")
        return 1
    
    # 分析训练指标
    metrics = analyze_training_metrics(run_dir)
    
    # 确定要提取的 checkpoint
    if args.list:
        # 仅列出
        recommendations = recommend_checkpoints(checkpoints, args.num)
        print_checkpoints_table(checkpoints, metrics, highlight=recommendations)
        print(f"\n提示: 使用 --steps 参数手动选择, 或省略 --list 自动提取推荐的 checkpoint")
        return 0
    
    if args.all:
        # 提取所有
        selected = checkpoints
    elif args.steps:
        # 手动指定步数
        selected = []
        for step_m in args.steps:
            ckpt = find_checkpoint_by_step(checkpoints, step_m)
            if ckpt and ckpt not in selected:
                selected.append(ckpt)
    else:
        # 自动推荐
        selected = recommend_checkpoints(checkpoints, args.num)
    
    # 显示选择
    if not args.quiet:
        print_checkpoints_table(checkpoints, metrics, highlight=selected)
    
    if not selected:
        print("错误: 未选择任何 checkpoint")
        return 1
    
    # 确定输出目录
    if args.output:
        output_dir = Path(args.output)
    else:
        # 默认: {run_dir}_selected
        output_dir = run_dir.parent / f"{run_dir.name}_selected"
    
    # 从运行名称提取前缀
    run_name = run_dir.name
    # 移除 _all 后缀 (如果有)
    name_prefix = run_name.replace('_all', '').rstrip('_')
    
    # 复制选中的 checkpoint
    print(f"\n正在提取 {len(selected)} 个 checkpoint 到: {output_dir}")
    print("-" * 60)
    
    output_dir.mkdir(parents=True, exist_ok=True)

    # 复制 run 级别元数据（推理侧需要用于自动检测输入结构）
    for meta_name in ('config.yaml', 'train_meta.json'):
        src = run_dir / meta_name
        if src.exists():
            shutil.copy2(src, output_dir / meta_name)
    
    for ckpt in sorted(selected, key=lambda x: x['step']):
        dest = copy_checkpoint(ckpt, output_dir, name_prefix)
        step_m = int(ckpt['step_m'])
        print(f"  ✓ {step_m}M 步 -> {dest.name}")
    
    print("-" * 60)
    print(f"完成! 共提取 {len(selected)} 个 checkpoint")
    print(f"输出目录: {output_dir}")
    
    # 显示部署建议
    print("\n部署建议:")
    sorted_selected = sorted(selected, key=lambda x: x['step'])
    for i, ckpt in enumerate(sorted_selected):
        step_m = int(ckpt['step_m'])
        if i == 0:
            print(f"  1. {step_m}M - 推荐首先测试 (泛化能力通常更好)")
        elif i == len(sorted_selected) - 1:
            print(f"  {i+1}. {step_m}M - 最终模型 (Loss 最低)")
        else:
            print(f"  {i+1}. {step_m}M - 性能与泛化的平衡点")
    
    return 0


if __name__ == '__main__':
    exit(main())
