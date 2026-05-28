#!/usr/bin/env python3
"""
离线重新计算 goal_vector

使用保存的原始数据，可以：
1. 验证原来的计算是否正确
2. 使用不同的参数（如 FOV）重新计算
3. 修复计算错误后重新生成训练数据

使用方法:
    python scripts/recalculate_goal_vector.py input_dir [output_dir] [--fov 1.0]

示例:
    # 验证计算（不保存）
    python scripts/recalculate_goal_vector.py output/data/nav_20260124 --verify-only
    
    # 使用新 FOV 重新计算并保存
    python scripts/recalculate_goal_vector.py output/data/nav_20260124 output/data/nav_recalc --fov 0.87
"""

import sys
import pickle
import argparse
import numpy as np
from pathlib import Path
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


def recalculate_goal_vector(
    position: np.ndarray,          # [x, y, yaw]
    heading_to_target: float,      # [-1, 1] 像素偏移
    aruco_distance: float,         # 米
    target_global_prev: np.ndarray,  # 上次计算的全局位置（用于目标不可见时）
    target_detected: bool,
    fov_horizontal: float = 1.0,   # 视场角（弧度）
):
    """
    重新计算 goal_vector
    
    这是 data_collect_node.py 中计算逻辑的独立实现，
    方便验证和调整参数。
    
    返回:
        goal_vector: 归一化的目标方向向量 [x, y] 在机器人坐标系中
        goal_distance: 归一化的目标距离 [0, 1]
        target_global: 更新后的目标全局位置
        intermediates: 中间计算值（用于调试）
    """
    pos_2d = position[:2]
    yaw = position[2]
    
    intermediates = {}
    
    if target_detected and aruco_distance > 0:
        # ArUco 检测到目标
        # 计算相对角度
        relative_angle = -heading_to_target * fov_horizontal / 2
        intermediates['relative_angle'] = relative_angle
        
        # 目标相对于机器人的位置（机器人坐标系）
        target_rel_x = aruco_distance * np.cos(relative_angle)
        target_rel_y = aruco_distance * np.sin(relative_angle)
        intermediates['target_rel_robot'] = np.array([target_rel_x, target_rel_y])
        
        # 转换到全局坐标系
        cos_yaw, sin_yaw = np.cos(yaw), np.sin(yaw)
        target_global_x = pos_2d[0] + cos_yaw * target_rel_x - sin_yaw * target_rel_y
        target_global_y = pos_2d[1] + sin_yaw * target_rel_x + cos_yaw * target_rel_y
        target_global = np.array([target_global_x, target_global_y], dtype=np.float32)
        
        goal_vec_global = target_global - pos_2d
        goal_dist = aruco_distance
        
    elif target_global_prev is not None and np.linalg.norm(target_global_prev) > 0:
        # 使用里程计估计
        target_global = target_global_prev
        goal_vec_global = target_global - pos_2d
        goal_dist = np.linalg.norm(goal_vec_global)
        
    else:
        # 无目标信息
        target_global = np.zeros(2, dtype=np.float32)
        goal_vec_global = np.zeros(2, dtype=np.float32)
        goal_dist = 10.0  # 默认最大距离
    
    intermediates['goal_vec_global'] = goal_vec_global
    intermediates['goal_distance_raw'] = goal_dist
    
    # 转换到机器人坐标系
    if goal_dist > 0.01:
        cos_yaw, sin_yaw = np.cos(yaw), np.sin(yaw)
        goal_vec_robot_x = cos_yaw * goal_vec_global[0] + sin_yaw * goal_vec_global[1]
        goal_vec_robot_y = -sin_yaw * goal_vec_global[0] + cos_yaw * goal_vec_global[1]
        goal_vec_robot = np.array([goal_vec_robot_x, goal_vec_robot_y], dtype=np.float32)
        goal_vector = goal_vec_robot / np.linalg.norm(goal_vec_robot)
    else:
        goal_vector = np.zeros(2, dtype=np.float32)
    
    # 归一化距离
    goal_distance = min(goal_dist / 10.0, 1.0)
    
    return goal_vector, goal_distance, target_global, intermediates


def verify_episode(episode: dict, fov: float = 1.0, tolerance: float = 0.01):
    """
    验证回合数据中的 goal_vector 计算是否正确
    
    返回:
        errors: 计算误差列表
        max_error: 最大误差
    """
    n_steps = len(episode['position'])
    errors = []
    
    target_global_prev = None
    
    for i in range(n_steps):
        # 提取原始数据
        position = episode['position'][i]
        
        # 检查是否有新格式的原始数据
        if 'heading_to_target' in episode and len(episode['heading_to_target']) > 0:
            heading = float(episode['heading_to_target'][i])
            aruco_dist = float(episode['aruco_distance_raw'][i])
        else:
            # 旧格式数据，无法重算
            continue
        
        target_detected = bool(episode['target_detected'][i])
        
        # 重新计算
        goal_vec_new, goal_dist_new, target_global_prev, _ = recalculate_goal_vector(
            position, heading, aruco_dist, target_global_prev, target_detected, fov
        )
        
        # 比较
        goal_vec_orig = episode['goal_vector'][i]
        error = np.linalg.norm(goal_vec_new - goal_vec_orig)
        errors.append(error)
    
    if errors:
        return errors, max(errors)
    return [], 0.0


def recalculate_episode(episode: dict, fov: float = 1.0):
    """
    使用新参数重新计算整个回合的 goal_vector
    
    返回:
        new_episode: 更新后的回合数据
    """
    new_episode = {}
    for key, value in episode.items():
        if isinstance(value, np.ndarray):
            new_episode[key] = value.copy()
        elif isinstance(value, list):
            new_episode[key] = value.copy()
        else:
            new_episode[key] = value
    
    n_steps = len(episode['position'])
    target_global_prev = None
    
    # 检查是否有原始数据
    has_raw_data = 'heading_to_target' in episode and len(episode['heading_to_target']) > 0
    
    if not has_raw_data:
        print("  警告: 没有原始数据，无法重新计算")
        return new_episode
    
    for i in range(n_steps):
        position = episode['position'][i]
        heading = float(episode['heading_to_target'][i])
        aruco_dist = float(episode['aruco_distance_raw'][i])
        target_detected = bool(episode['target_detected'][i])
        
        goal_vec_new, goal_dist_new, target_global_prev, _ = recalculate_goal_vector(
            position, heading, aruco_dist, target_global_prev, target_detected, fov
        )
        
        new_episode['goal_vector'][i] = goal_vec_new
        new_episode['goal_distance'][i] = np.array([goal_dist_new], dtype=np.float32)
    
    return new_episode


def main():
    parser = argparse.ArgumentParser(description='离线重新计算 goal_vector')
    parser.add_argument('input_dir', type=str, help='输入数据目录')
    parser.add_argument('output_dir', type=str, nargs='?', default=None,
                       help='输出数据目录（不指定则不保存）')
    parser.add_argument('--fov', type=float, default=1.0,
                       help='水平视场角（弧度），默认 1.0')
    parser.add_argument('--verify-only', action='store_true',
                       help='仅验证，不重新计算')
    args = parser.parse_args()
    
    input_dir = Path(args.input_dir)
    pkl_files = sorted(input_dir.glob('nav_episode_*.pkl'))
    
    if not pkl_files:
        print(f"错误: 在 {input_dir} 中未找到 pkl 文件")
        return
    
    print(f"找到 {len(pkl_files)} 个回合文件")
    print(f"使用 FOV: {args.fov} rad ({np.degrees(args.fov):.1f}°)")
    print()
    
    if args.verify_only:
        # 仅验证模式
        print("=" * 60)
        print("  验证模式：检查 goal_vector 计算")
        print("=" * 60)
        
        total_errors = []
        for pkl_file in tqdm(pkl_files, desc="验证"):
            with open(pkl_file, 'rb') as f:
                episode = pickle.load(f)
            
            errors, max_error = verify_episode(episode, args.fov)
            
            if errors:
                total_errors.extend(errors)
                if max_error > 0.1:
                    print(f"\n  {pkl_file.name}: 最大误差 {max_error:.4f}")
        
        if total_errors:
            print()
            print(f"统计:")
            print(f"  总步数: {len(total_errors)}")
            print(f"  平均误差: {np.mean(total_errors):.6f}")
            print(f"  最大误差: {np.max(total_errors):.6f}")
            print(f"  误差>0.01 步数: {sum(e > 0.01 for e in total_errors)}")
            print(f"  误差>0.1 步数: {sum(e > 0.1 for e in total_errors)}")
        else:
            print("无法验证（数据中没有原始数据字段）")
    
    else:
        # 重新计算模式
        if args.output_dir is None:
            print("错误: 需要指定输出目录")
            return
        
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        print("=" * 60)
        print(f"  重新计算 goal_vector")
        print(f"  输出目录: {output_dir}")
        print("=" * 60)
        
        for pkl_file in tqdm(pkl_files, desc="处理"):
            with open(pkl_file, 'rb') as f:
                episode = pickle.load(f)
            
            new_episode = recalculate_episode(episode, args.fov)
            
            # 更新元数据
            if 'metadata' not in new_episode:
                new_episode['metadata'] = {}
            new_episode['metadata']['recalculated_fov'] = args.fov
            new_episode['metadata']['original_file'] = str(pkl_file)
            
            # 保存
            output_file = output_dir / pkl_file.name
            with open(output_file, 'wb') as f:
                pickle.dump(new_episode, f)
        
        print()
        print(f"完成！新数据保存在: {output_dir}")


if __name__ == '__main__':
    main()
