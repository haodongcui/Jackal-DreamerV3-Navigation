#!/usr/bin/env python3
"""
分析训练数据，检查 goal_vector 和 action 的关系
"""

import sys
import pickle
import numpy as np
from pathlib import Path

def analyze_data(data_dir: str):
    """分析训练数据"""
    data_path = Path(data_dir)
    
    if not data_path.exists():
        print(f"❌ 目录不存在: {data_path}")
        return
    
    # 收集所有回合数据
    all_goal_vec_y = []  # goal_vector 的 y 分量（左右方向）
    all_action_angular = []  # action 的角速度分量
    all_rewards = []
    
    episode_files = sorted(data_path.glob("*.pkl"))
    if not episode_files:
        episode_files = sorted(data_path.glob("*/*.pkl"))
    
    if not episode_files:
        print(f"❌ 未找到 .pkl 文件在: {data_path}")
        return
    
    print(f"找到 {len(episode_files)} 个回合文件")
    print()
    
    for pkl_file in episode_files:
        try:
            with open(pkl_file, 'rb') as f:
                data = pickle.load(f)
            
            if 'goal_vector' in data and 'action' in data:
                goal_vec = data['goal_vector']
                action = data['action']
                reward = data.get('reward', np.zeros(len(goal_vec)))
                
                # goal_vector: [N, 2] -> y 分量是第二列
                # action: [N, 2] -> 角速度是第二列
                if len(goal_vec.shape) == 2 and goal_vec.shape[1] >= 2:
                    all_goal_vec_y.extend(goal_vec[:, 1].tolist())
                if len(action.shape) == 2 and action.shape[1] >= 2:
                    all_action_angular.extend(action[:, 1].tolist())
                all_rewards.extend(reward.tolist())
        except Exception as e:
            print(f"  ⚠ 无法读取 {pkl_file.name}: {e}")
    
    if not all_goal_vec_y or not all_action_angular:
        print("❌ 数据为空或格式错误")
        return
    
    # 转换为 numpy 数组
    goal_y = np.array(all_goal_vec_y)
    action_ang = np.array(all_action_angular)
    rewards = np.array(all_rewards)
    
    # 基础统计
    print("=" * 60)
    print("  训练数据分析报告")
    print("=" * 60)
    print()
    print(f"总步数: {len(goal_y)}")
    print()
    
    # goal_vector[1] 统计 (y 分量：正=左，负=右)
    print("【目标方向 (goal_vector[1])】")
    print(f"  范围: [{goal_y.min():.3f}, {goal_y.max():.3f}]")
    print(f"  均值: {goal_y.mean():.3f}")
    print(f"  标准差: {goal_y.std():.3f}")
    print(f"  目标在左边的比例: {(goal_y > 0).mean()*100:.1f}%")
    print(f"  目标在右边的比例: {(goal_y < 0).mean()*100:.1f}%")
    print(f"  目标在中间的比例: {(np.abs(goal_y) < 0.1).mean()*100:.1f}%")
    print()
    
    # action[1] 统计 (角速度：正=左转，负=右转)
    print("【动作角速度 (action[1])】")
    print(f"  范围: [{action_ang.min():.3f}, {action_ang.max():.3f}]")
    print(f"  均值: {action_ang.mean():.3f}")
    print(f"  标准差: {action_ang.std():.3f}")
    print(f"  向左转的比例: {(action_ang > 0).mean()*100:.1f}%")
    print(f"  向右转的比例: {(action_ang < 0).mean()*100:.1f}%")
    print(f"  直行的比例: {(np.abs(action_ang) < 0.1).mean()*100:.1f}%")
    print()
    
    # 关键：goal_vector[1] 和 action[1] 的相关性
    # 正确的行为应该是正相关：目标在左边 → 向左转
    correlation = np.corrcoef(goal_y, action_ang)[0, 1]
    print("【关键指标：目标方向 vs 角速度的相关性】")
    print(f"  相关系数: {correlation:.3f}")
    if correlation > 0.3:
        print(f"  ✓ 正相关：数据中目标方向和转向基本一致")
    elif correlation < -0.3:
        print(f"  ✗ 负相关：数据中目标方向和转向相反！这是问题！")
    else:
        print(f"  ⚠ 弱相关：数据中目标方向和转向关系不明确")
    print()
    
    # 分类分析
    print("【分类分析：当目标在不同方向时的动作】")
    
    # 目标在左边时（goal_y > 0.1）
    left_mask = goal_y > 0.1
    if left_mask.sum() > 0:
        left_actions = action_ang[left_mask]
        print(f"  目标在左边 (goal_y > 0.1): {left_mask.sum()} 步")
        print(f"    角速度均值: {left_actions.mean():.3f} {'(向左转 ✓)' if left_actions.mean() > 0 else '(向右转 ✗)'}")
        print(f"    向左转比例: {(left_actions > 0).mean()*100:.1f}%")
    
    # 目标在右边时（goal_y < -0.1）
    right_mask = goal_y < -0.1
    if right_mask.sum() > 0:
        right_actions = action_ang[right_mask]
        print(f"  目标在右边 (goal_y < -0.1): {right_mask.sum()} 步")
        print(f"    角速度均值: {right_actions.mean():.3f} {'(向右转 ✓)' if right_actions.mean() < 0 else '(向左转 ✗)'}")
        print(f"    向右转比例: {(right_actions < 0).mean()*100:.1f}%")
    
    # 目标在中间时
    center_mask = np.abs(goal_y) <= 0.1
    if center_mask.sum() > 0:
        center_actions = action_ang[center_mask]
        print(f"  目标在中间 (|goal_y| <= 0.1): {center_mask.sum()} 步")
        print(f"    角速度均值: {center_actions.mean():.3f}")
    
    print()
    print("=" * 60)
    print("【诊断结论】")
    print("=" * 60)
    
    if correlation < 0:
        print("❌ 问题发现：数据中目标方向和转向动作是负相关的！")
        print("   这意味着训练数据本身存在问题，模型学到了错误的行为。")
        print()
        print("可能的原因：")
        print("1. 数据收集时，goal_vector 或 action 的符号被反转了")
        print("2. 键盘控制的角速度方向与 ROS 标准不一致")
        print("3. 数据收集过程中出现了某种系统性错误")
    elif correlation < 0.3:
        print("⚠ 问题发现：数据中目标方向和转向动作关系不明确。")
        print("   模型可能无法从数据中学到正确的导航行为。")
        print()
        print("可能的原因：")
        print("1. 数据收集时的操作太随意，没有明确的目标追踪行为")
        print("2. 训练数据不足")
        print("3. 环境中有太多干扰（障碍物绕行等）")
    else:
        print("✓ 数据看起来正常，目标方向和转向有正相关关系。")
        print("   问题可能出在模型训练或部署配置上。")
    
    print()
    print("建议：")
    print("1. 如果相关性为负，需要检查数据收集代码的符号")
    print("2. 如果相关性弱，需要收集更多高质量的数据")
    print("3. 确保键盘控制的方向与 ROS 标准一致")


if __name__ == '__main__':
    if len(sys.argv) < 2:
        # 默认检查最新的数据目录
        data_root = Path(__file__).parent.parent / "output" / "data"
        if data_root.exists():
            # 找到最新的数据目录
            dirs = [d for d in data_root.iterdir() if d.is_dir()]
            if dirs:
                latest = max(dirs, key=lambda d: d.stat().st_mtime)
                print(f"使用最新数据目录: {latest}")
                analyze_data(str(latest))
            else:
                print(f"用法: python {sys.argv[0]} <数据目录>")
                print(f"示例: python {sys.argv[0]} output/data/nav_20260124_120000")
        else:
            print(f"用法: python {sys.argv[0]} <数据目录>")
    else:
        analyze_data(sys.argv[1])
