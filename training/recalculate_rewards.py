#!/usr/bin/env python3
"""
重新计算数据集中的奖励

离线 RL 的优势：可以用新的奖励参数重新标注已收集的数据，
无需重新收集。

使用方法:
    # 预览新奖励（不修改文件）
    python training/recalculate_rewards.py --input output/data/nav_xxx --preview
    
    # 应用新奖励到新目录
    python training/recalculate_rewards.py --input output/data/nav_xxx --output output/data/nav_xxx_relabeled
    
    # 使用自定义参数
    python training/recalculate_rewards.py --input output/data/nav_xxx --output output/data/nav_relabeled \
        --distance-scale 100.0 --progress-threshold 0.001 --obstacle-scale 1.0
"""

import argparse
import glob
import os
import pickle
import shutil
from pathlib import Path
from typing import Dict, Optional
from dataclasses import dataclass

import numpy as np


@dataclass
class RewardConfig:
    """奖励参数配置 - v12 同步版本（与在线 compute_reward 完全一致）"""
    # === 距离相关 ===
    distance_scale: float = 15.0          # 距离进步奖励系数 (Δd × scale)
    progress_bonus: float = 2.0           # 显著进步(>5cm)额外奖励
    max_delta_for_reward: float = 0.3     # 【v12】单步最大距离变化 (m)
    max_progress_reward: float = 5.0      # 【v12】单步最大进步奖励
    backtrack_penalty: float = 0.5        # 回退惩罚（远离目标 > 2cm）
    
    # === 多目标奖励（与在线版本一致）===
    waypoint_reward: float = 50.0         # 【v12】到达中间目标奖励
    final_goal_reward: float = 100.0      # 【v12】到达最终目标奖励
    all_targets_bonus: float = 100.0      # 完成所有目标额外奖励
    goal_threshold: float = 0.077         # 到达判定阈值（0.77m 归一化后）
    
    # === 障碍物相关（v10 分段惩罚）===
    # 距离阈值（从近到远）
    collision_distance: float = 0.32      # [米] 碰撞距离（保险杠~0.15m）
    danger_distance: float = 0.47         # [米] 危险距离（保险杠~0.30m）
    warning_distance: float = 0.77        # [米] 警告距离（保险杠~0.60m）
    min_safe_distance: float = 0.77       # [米] 安全距离阈值（兼容旧代码）
    
    # 惩罚系数
    collision_penalty: float = 20.0       # 碰撞惩罚
    danger_penalty_scale: float = 3.0     # 危险区惩罚系数（反比例）
    warning_penalty_scale: float = 0.5    # 警告区惩罚系数（线性）
    obstacle_penalty_scale: float = 0.5   # 兼容旧代码
    
    # 目标附近惩罚抑制（解决目标贴墙问题）
    goal_suppress_start: float = 1.17     # [米] 开始抑制惩罚的目标距离
    goal_suppress_min_penalty: float = 0.3  # 最小保留惩罚比例
    
    # === 朝向相关 ===
    heading_reward_scale: float = 2.0     # 朝向对齐奖励系数
    
    # 【v10 安全机制】前方障碍物时抑制朝向奖励
    heading_suppress_distance: float = 0.97  # [米] 前方障碍物 < 此距离时抑制朝向奖励


def _to_scalar(value: object, default: float = 0.0) -> float:
    """将可能是数组/列表的值转换为标量浮点数。"""
    try:
        arr = np.asarray(value)
        if arr.size == 0:
            return float(default)
        return float(arr.reshape(-1)[0])
    except Exception:
        try:
            return float(value)
        except Exception:
            return float(default)


def compute_obstacle_penalty_from_depth(
    depth: np.ndarray, 
    config: 'RewardConfig',
    max_range: float = 10.0,
    prev_distance: float = None,
    consecutive_steps: int = 0
) -> tuple:
    """
    从深度图计算障碍物惩罚（v11.1 支持指数衰减+惩罚控制）
    
    Args:
        depth: 深度图
        config: 奖励配置
        max_range: 最大深度范围
        prev_distance: 上一帧的障碍物距离（用于连续惩罚衰减）
        consecutive_steps: 连续受惩罚步数（用于连续惩罚衰减）
    
    返回: (min_distance, obstacle_penalty, is_collision, new_consecutive_steps)
    """
    import math
    
    if depth is None or depth.size == 0:
        return max_range, 0.0, False, 0
    
    # 深度图是归一化的 [0, 1]，转换为实际距离
    depth_meters = depth * max_range
    
    # 只看前方中心区域（避免边缘噪声）
    # 使用与3D投影类似的车身宽度检测区域
    h, w = depth.shape[:2]
    # 车身宽度约占图像中心 60%（对应 robot_half_width=0.38m 的投影）
    left_bound = int(w * 0.2)
    right_bound = int(w * 0.8)
    center_region = depth_meters[h//4:3*h//4, left_bound:right_bound]
    
    if center_region.size == 0:
        return max_range, 0.0, False, 0
    
    # 找最近障碍物
    valid_depths = center_region[center_region > 0.1]  # 过滤无效值
    if valid_depths.size == 0:
        return max_range, 0.0, False, 0
    
    min_distance = float(np.min(valid_depths))
    
    # 距离阈值
    collision_dist = config.collision_distance
    danger_dist = config.danger_distance
    warning_dist = config.warning_distance
    
    obstacle_penalty = 0.0
    is_collision = False
    
    # 检查是否使用指数衰减模式（v11）
    use_exponential = getattr(config, 'use_exponential_penalty', False)
    
    if use_exponential:
        # ============ v11 指数衰减惩罚 ============
        # penalty = base * exp(-decay_rate * distance)
        exp_base = getattr(config, 'exp_base_penalty', 60.0)
        exp_decay = getattr(config, 'exp_decay_rate', 5.0)
        
        obstacle_penalty = exp_base * math.exp(-exp_decay * min_distance)
        
        # 碰撞区仍然使用硬底线惩罚
        if min_distance < collision_dist:
            obstacle_penalty = max(obstacle_penalty, config.collision_penalty)
            is_collision = True
    else:
        # ============ v10 分段惩罚（兼容旧模式）============
        if min_distance < collision_dist:
            # 碰撞区：固定大惩罚
            obstacle_penalty = config.collision_penalty
            is_collision = True
        elif min_distance < danger_dist:
            # 危险区：反比例惩罚（急剧增加）
            epsilon = 0.05
            obstacle_penalty = config.danger_penalty_scale / (min_distance - collision_dist + epsilon)
            obstacle_penalty = min(obstacle_penalty, config.collision_penalty * 0.8)
        elif min_distance < warning_dist:
            # 警告区：线性惩罚（缓慢增加）
            ratio = (warning_dist - min_distance) / (warning_dist - danger_dist)
            obstacle_penalty = config.warning_penalty_scale * ratio
        # else: 安全区，惩罚 = 0
    
    # ============ v11.1 惩罚控制机制 ============
    # 1. 单步惩罚封顶
    max_single_penalty = getattr(config, 'max_single_step_penalty', 15.0)
    obstacle_penalty = min(obstacle_penalty, max_single_penalty)
    
    # 2. 连续惩罚衰减
    new_consecutive_steps = consecutive_steps
    dist_tolerance = getattr(config, 'obstacle_distance_tolerance', 0.05)
    decay_factor = getattr(config, 'consecutive_penalty_decay', 0.7)
    min_ratio = getattr(config, 'min_consecutive_ratio', 0.2)
    
    if prev_distance is not None:
        dist_change = abs(min_distance - prev_distance)
        if dist_change < dist_tolerance and obstacle_penalty > 0:
            # 距离几乎没变，说明在原地停留
            new_consecutive_steps = consecutive_steps + 1
            consecutive_factor = max(min_ratio, decay_factor ** new_consecutive_steps)
            obstacle_penalty *= consecutive_factor
        else:
            # 位置变化了，重置计数
            new_consecutive_steps = 0
    
    return min_distance, obstacle_penalty, is_collision, new_consecutive_steps


def recalculate_episode_rewards(
    data: Dict,
    config: RewardConfig,
    verbose: bool = False,
    num_targets: int = 2,  # 【v12】总目标数量，用于判断最终目标
) -> Dict:
    """
    重新计算单个 episode 的奖励
    
    【v12】与在线 compute_reward 完全一致的逻辑
    
    返回: 更新后的数据字典
    """
    n_steps = len(data['action'])
    new_rewards = np.zeros(n_steps, dtype=np.float32)
    
    goal_distances = data['goal_distance']
    goal_vectors = data['goal_vector']
    depths = data.get('depth', [None] * n_steps)
    
    reward_breakdown = {
        'progress': [],       # 距离进步奖励
        'progress_bonus': [], # 显著进步额外奖励
        'backtrack': [],      # 【v12】回退惩罚
        'obstacle': [],
        'collision': [],
        'heading': [],
        'waypoint': [],       # 【v12】中间目标奖励
        'final_goal': [],     # 【v12】最终目标奖励
        'all_targets': [],    # 【v12】任务完成奖励
    }
    
    goal_reached = False  # 标记是否已到达过当前目标（防止波动导致多次触发）
    targets_reached_count = 0  # 已到达的目标数量
    task_completed = False  # 任务是否完成
    
    # v11.1 连续惩罚衰减跟踪
    prev_obstacle_distance = None
    consecutive_penalty_steps = 0
    
    for i in range(n_steps):
        reward = 0.0
        
        # 获取当前距离（处理不同格式）
        curr_dist = _to_scalar(goal_distances[i], default=0.0)
        
        # 获取前一步距离
        if i > 0:
            prev_dist = _to_scalar(goal_distances[i - 1], default=curr_dist)
        else:
            prev_dist = curr_dist
        
        # ============================================================
        # 1. 距离进步奖励【v12 与在线一致】
        # ============================================================
        delta = prev_dist - curr_dist  # 正值 = 接近目标
        
        # 【v12】限制单步距离变化（与在线 compute_reward 一致）
        max_delta = config.max_delta_for_reward
        clamped_delta = np.clip(delta, -max_delta, max_delta)
        
        # 计算进步奖励
        progress_reward = clamped_delta * config.distance_scale
        
        # 【v12】限制单步最大奖励（与在线 compute_reward 一致）
        max_reward = config.max_progress_reward
        progress_reward = np.clip(progress_reward, -max_reward * 2, max_reward)
        
        reward += progress_reward
        reward_breakdown['progress'].append(progress_reward)
        
        # ============================================================
        # 2. 显著进步额外奖励【v12 阈值改为 0.05】
        # ============================================================
        if clamped_delta > 0.05:
            reward += config.progress_bonus
            reward_breakdown['progress_bonus'].append(config.progress_bonus)
        else:
            reward_breakdown['progress_bonus'].append(0.0)
        
        # ============================================================
        # 3. 回退惩罚【v12 新增】
        # ============================================================
        if clamped_delta < -0.02:
            reward -= config.backtrack_penalty
            reward_breakdown['backtrack'].append(-config.backtrack_penalty)
        else:
            reward_breakdown['backtrack'].append(0.0)
        
        # ============================================================
        # 4. 到达目标奖励【v12 区分中间/最终目标】
        # ============================================================
        # 检测目标切换：距离突然增大超过 0.3 表示切换到新目标
        if i > 0:
            if (curr_dist - prev_dist) > 0.3:
                goal_reached = False  # 切换到新目标，重置标记
            elif prev_dist < 0.01 and curr_dist > 0.02:
                goal_reached = False  # 从 0 变成非零，新目标出现
        
        waypoint_given = 0.0
        final_goal_given = 0.0
        all_targets_given = 0.0
        
        if not goal_reached and curr_dist < config.goal_threshold and not task_completed:
            goal_reached = True
            targets_reached_count += 1
            
            # 判断是中间目标还是最终目标
            is_final = (targets_reached_count >= num_targets)
            
            if is_final:
                # 最终目标奖励
                reward += config.final_goal_reward
                final_goal_given = config.final_goal_reward
                
                # 任务完成额外奖励
                reward += config.all_targets_bonus
                all_targets_given = config.all_targets_bonus
                task_completed = True
            else:
                # 中间目标奖励
                reward += config.waypoint_reward
                waypoint_given = config.waypoint_reward
        
        reward_breakdown['waypoint'].append(waypoint_given)
        reward_breakdown['final_goal'].append(final_goal_given)
        reward_breakdown['all_targets'].append(all_targets_given)
        
        # ============================================================
        # 5. 障碍物惩罚（保持不变）
        # ============================================================
        depth = depths[i] if i < len(depths) else None
        obstacle_dist = 10.0  # 默认安全距离
        
        if depth is not None and isinstance(depth, np.ndarray) and depth.size > 0:
            obstacle_dist, obstacle_penalty, is_collision, consecutive_penalty_steps = compute_obstacle_penalty_from_depth(
                depth, config, 
                prev_distance=prev_obstacle_distance,
                consecutive_steps=consecutive_penalty_steps
            )
            prev_obstacle_distance = obstacle_dist
            
            # 目标附近惩罚抑制
            suppress_factor = 1.0
            if curr_dist > 0 and curr_dist < config.goal_suppress_start:
                suppress_factor = curr_dist / config.goal_suppress_start
                if is_collision:
                    suppress_factor = max(suppress_factor, config.goal_suppress_min_penalty)
                else:
                    suppress_factor = max(suppress_factor, 0.1)
            
            final_penalty = obstacle_penalty * suppress_factor
            
            reward -= final_penalty
            reward_breakdown['obstacle'].append(-final_penalty)
            
            if is_collision:
                reward_breakdown['collision'].append(-config.collision_penalty * suppress_factor)
            else:
                reward_breakdown['collision'].append(0.0)
        else:
            reward_breakdown['obstacle'].append(0.0)
            reward_breakdown['collision'].append(0.0)
            consecutive_penalty_steps = 0
            prev_obstacle_distance = None
        
        # ============================================================
        # 6. 朝向奖励（保持不变）
        # ============================================================
        goal_vec = goal_vectors[i]
        gv = np.asarray(goal_vec).reshape(-1)
        forward = _to_scalar(gv[0] if gv.size > 0 else 0.0, default=0.0)
        
        if forward > 0:  # 目标在前方才给朝向奖励
            alignment = forward
            heading_reward = config.heading_reward_scale * alignment
            
            # 前方有障碍物时抑制朝向奖励
            if obstacle_dist < config.heading_suppress_distance:
                suppress_ratio = obstacle_dist / config.heading_suppress_distance
                heading_reward *= suppress_ratio
                
                if obstacle_dist < 0.4:
                    heading_reward = -abs(heading_reward) * 0.5
            
            reward += heading_reward
            reward_breakdown['heading'].append(heading_reward)
        else:
            reward_breakdown['heading'].append(0.0)
        
        # 【v12】已移除：转向奖励（在线版本没有）
        # 【v12】已移除：时间惩罚（在线版本没有）
        
        new_rewards[i] = reward
    
    # 更新数据
    data_copy = data.copy()
    data_copy['reward'] = new_rewards
    data_copy['reward_old'] = np.array(data['reward'])  # 保存旧奖励供对比
    
    if verbose:
        print(f"  原奖励范围: [{np.min(data['reward']):.2f}, {np.max(data['reward']):.2f}], 均值: {np.mean(data['reward']):.2f}")
        print(f"  新奖励范围: [{np.min(new_rewards):.2f}, {np.max(new_rewards):.2f}], 均值: {np.mean(new_rewards):.2f}")
        print(f"  奖励组成:")
        for key, values in reward_breakdown.items():
            values = np.array(values)
            if np.any(values != 0):
                print(f"    {key}: 均值={values.mean():.3f}, 范围=[{values.min():.3f}, {values.max():.3f}]")
    
    return data_copy


def recalculate_dataset(
    input_dir: str,
    output_dir: Optional[str],
    config: RewardConfig,
    preview_only: bool = False,
    num_targets: int = 2,
) -> None:
    """
    重新计算整个数据集的奖励
    """
    input_path = Path(input_dir)
    episode_files = sorted(glob.glob(str(input_path / 'nav_episode_*.pkl')))
    
    if not episode_files:
        print(f"错误: 在 {input_dir} 中未找到 episode 文件")
        return
    
    print("=" * 70)
    print("奖励重新计算 (v12 - 与在线 compute_reward 同步)")
    print("=" * 70)
    print(f"输入目录: {input_dir}")
    print(f"Episode 数量: {len(episode_files)}")
    print()
    print("新奖励参数 (v12 - 与在线 compute_reward 同步):")
    print(f"  [距离进步]")
    print(f"    distance_scale: {config.distance_scale}")
    print(f"    max_delta_for_reward: {config.max_delta_for_reward}m")
    print(f"    max_progress_reward: {config.max_progress_reward}")
    print(f"    progress_bonus: {config.progress_bonus} (阈值: 0.05m)")
    print(f"    backtrack_penalty: {config.backtrack_penalty} (阈值: -0.02m)")
    print(f"  [多目标奖励]")
    print(f"    waypoint_reward: {config.waypoint_reward}")
    print(f"    final_goal_reward: {config.final_goal_reward}")
    print(f"    all_targets_bonus: {config.all_targets_bonus}")
    print(f"    goal_threshold: {config.goal_threshold}")
    print(f"  [障碍物惩罚]")
    print(f"    collision_distance: {config.collision_distance}m")
    print(f"    danger_distance: {config.danger_distance}m")
    print(f"    warning_distance: {config.warning_distance}m")
    print(f"    collision_penalty: {config.collision_penalty}")
    print(f"  [目标附近惩罚抑制]")
    print(f"    goal_suppress_start: {config.goal_suppress_start}m")
    print(f"    goal_suppress_min_penalty: {config.goal_suppress_min_penalty}")
    print(f"  [朝向奖励]")
    print(f"    heading_reward_scale: {config.heading_reward_scale}")
    print(f"    heading_suppress_distance: {config.heading_suppress_distance}m")
    print(f"  [已移除: 转向奖励、时间惩罚]")
    print("=" * 70)
    
    all_old_rewards = []
    all_new_rewards = []
    processed_data = []
    
    for ep_file in episode_files:
        ep_name = os.path.basename(ep_file)
        print(f"\n处理 {ep_name}...")
        
        with open(ep_file, 'rb') as f:
            data = pickle.load(f)
        
        all_old_rewards.extend(data['reward'])
        
        # 重新计算奖励
        new_data = recalculate_episode_rewards(data, config, verbose=True, num_targets=num_targets)
        all_new_rewards.extend(new_data['reward'])
        processed_data.append((ep_name, new_data))
    
    # 汇总统计
    all_old_rewards = np.array(all_old_rewards)
    all_new_rewards = np.array(all_new_rewards)
    
    print("\n" + "=" * 70)
    print("汇总统计")
    print("=" * 70)
    print(f"原奖励: 均值={all_old_rewards.mean():.3f}, 标准差={all_old_rewards.std():.3f}")
    print(f"新奖励: 均值={all_new_rewards.mean():.3f}, 标准差={all_new_rewards.std():.3f}")
    
    # 分析新奖励下前进 vs 后退的区别
    print("\n【新奖励下的动作区分度】")
    all_actions = []
    all_goal_vec = []
    for _, data in processed_data:
        all_actions.extend(data['action'])
        all_goal_vec.extend(data['goal_vector'])
    
    all_actions = np.array(all_actions)
    all_goal_vec = np.array(all_goal_vec)
    
    front_mask = all_goal_vec[:, 0] > 0.5
    forward_mask = all_actions[:, 0] > 0
    backward_mask = all_actions[:, 0] < 0
    
    if (front_mask & forward_mask).sum() > 0 and (front_mask & backward_mask).sum() > 0:
        fwd_reward = all_new_rewards[front_mask & forward_mask].mean()
        bwd_reward = all_new_rewards[front_mask & backward_mask].mean()
        print(f"  目标在前方时:")
        print(f"    前进奖励均值: {fwd_reward:.3f}")
        print(f"    后退奖励均值: {bwd_reward:.3f}")
        print(f"    差异: {fwd_reward - bwd_reward:+.3f}")
        
        if fwd_reward > bwd_reward:
            print("  ✓ 前进获得更高奖励，符合预期！")
        else:
            print("  ⚠️ 后退奖励仍然更高，需要进一步调整参数")
    
    # 【v12】后退分析（替代之前的转向分析）
    print("\n【v12：后退行为分析】")
    backward_mask = all_actions[:, 0] < 0
    backward_count = backward_mask.sum()
    total_count = len(all_actions)
    backward_ratio = backward_count / total_count if total_count > 0 else 0
    
    print(f"  后退步数: {backward_count} / {total_count} ({backward_ratio:.1%})")
    
    if backward_ratio < 0.05:
        print(f"  ✓ 后退比例 < 5%，数据质量良好")
    elif backward_ratio < 0.10:
        print(f"  ⚠️ 后退比例 5-10%，可接受但建议减少")
    else:
        print(f"  ❌ 后退比例 > 10%，建议收集更多直走数据稀释")
    
    # 保存文件
    if not preview_only and output_dir:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        print(f"\n保存到 {output_dir}...")
        
        for i, (ep_name, data) in enumerate(processed_data):
            out_file = output_path / f"nav_episode_{i:04d}.pkl"
            with open(out_file, 'wb') as f:
                pickle.dump(data, f)
            print(f"  {ep_name} -> {out_file.name}")
        
        # 复制视频文件
        video_dir = input_path / 'videos'
        if video_dir.exists():
            out_video_dir = output_path / 'videos'
            shutil.copytree(video_dir, out_video_dir, dirs_exist_ok=True)
            print(f"  视频文件已复制")
        
        print(f"\n✓ 完成！新数据保存在: {output_dir}")
    else:
        print("\n[预览模式] 未保存文件")


def main():
    parser = argparse.ArgumentParser(
        description='重新计算数据集奖励',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument('--input', '-i', type=str, required=True,
                        help='输入数据目录')
    parser.add_argument('--output', '-o', type=str, default=None,
                        help='输出数据目录')
    parser.add_argument('--preview', '-p', action='store_true',
                        help='仅预览，不保存')
    
    # 奖励参数 (v12 - 与在线 compute_reward 同步)
    parser.add_argument('--distance-scale', type=float, default=15.0,
                        help='距离奖励系数 (默认: 15.0)')
    parser.add_argument('--progress-bonus', type=float, default=2.0,
                        help='进步奖励 (默认: 2.0)')
    parser.add_argument('--backtrack-penalty', type=float, default=0.5,
                        help='回退惩罚 (默认: 0.5)')
    parser.add_argument('--goal-threshold', type=float, default=0.077,
                        help='到达判定阈值 (默认: 0.077, 约0.77m)')
    
    # 多目标奖励参数
    parser.add_argument('--waypoint-reward', type=float, default=50.0,
                        help='中间目标奖励 (默认: 50.0)')
    parser.add_argument('--final-goal-reward', type=float, default=100.0,
                        help='最终目标奖励 (默认: 100.0)')
    parser.add_argument('--all-targets-bonus', type=float, default=100.0,
                        help='完成所有目标额外奖励 (默认: 100.0)')
    parser.add_argument('--num-targets', type=int, default=2,
                        help='总目标数量 (默认: 2)')
    
    # 障碍物参数
    parser.add_argument('--collision-distance', type=float, default=0.32,
                        help='碰撞距离 (默认: 0.32m)')
    parser.add_argument('--danger-distance', type=float, default=0.47,
                        help='危险距离 (默认: 0.47m)')
    parser.add_argument('--warning-distance', type=float, default=0.77,
                        help='警告距离 (默认: 0.77m)')
    parser.add_argument('--collision-penalty', type=float, default=20.0,
                        help='碰撞惩罚 (默认: 20.0)')
    parser.add_argument('--danger-penalty-scale', type=float, default=3.0,
                        help='危险区惩罚系数 (默认: 3.0)')
    parser.add_argument('--warning-penalty-scale', type=float, default=0.5,
                        help='警告区惩罚系数 (默认: 0.5)')
    
    # 目标抑制参数
    parser.add_argument('--goal-suppress-start', type=float, default=1.17,
                        help='开始抑制惩罚的目标距离 (默认: 1.17m)')
    parser.add_argument('--goal-suppress-min', type=float, default=0.3,
                        help='最小保留惩罚比例 (默认: 0.3)')
    
    # 朝向参数
    parser.add_argument('--heading-scale', type=float, default=2.0,
                        help='朝向奖励系数 (默认: 2.0)')
    parser.add_argument('--heading-suppress-distance', type=float, default=0.97,
                        help='朝向抑制距离 (默认: 0.97m)')
    
    args = parser.parse_args()
    
    # 创建配置 (v12)
    config = RewardConfig(
        distance_scale=args.distance_scale,
        progress_bonus=args.progress_bonus,
        backtrack_penalty=args.backtrack_penalty,
        goal_threshold=args.goal_threshold,
        # 多目标奖励
        waypoint_reward=args.waypoint_reward,
        final_goal_reward=args.final_goal_reward,
        all_targets_bonus=args.all_targets_bonus,
        # 障碍物参数
        collision_distance=args.collision_distance,
        danger_distance=args.danger_distance,
        warning_distance=args.warning_distance,
        min_safe_distance=args.warning_distance,
        collision_penalty=args.collision_penalty,
        danger_penalty_scale=args.danger_penalty_scale,
        warning_penalty_scale=args.warning_penalty_scale,
        # 目标抑制
        goal_suppress_start=args.goal_suppress_start,
        goal_suppress_min_penalty=args.goal_suppress_min,
        # 朝向参数
        heading_reward_scale=args.heading_scale,
        heading_suppress_distance=args.heading_suppress_distance,
    )
    
    # 保存 num_targets 供后续使用
    num_targets = args.num_targets
    
    # 确定输出目录
    if args.output is None and not args.preview:
        args.output = args.input.rstrip('/') + '_relabeled'
    
    recalculate_dataset(
        input_dir=args.input,
        output_dir=args.output,
        config=config,
        preview_only=args.preview,
        num_targets=num_targets,
    )


if __name__ == '__main__':
    main()
