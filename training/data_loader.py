"""
离线数据加载器

从收集的 .pkl 文件加载数据，转换为 DreamerV3 格式。
支持单帧和多帧（帧堆叠）两种模式。
"""

import pickle
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional, Any, Tuple


def load_offline_data(
    data_dir: str,
    verbose: bool = True,
    temporal_mode: str = "auto",
    stack_size: int = 3,
    use_rgbd: bool = False,
) -> Tuple[List[Dict[str, np.ndarray]], Dict[str, Any]]:
    """
    加载离线数据，支持单帧和多帧模式
    
    Args:
        data_dir: 数据目录路径
        verbose: 是否打印详细信息
        temporal_mode: 时序模式
            - "auto": 自动检测（保持原始格式）
            - "single": 强制单帧 (3 通道)
            - "frame_stack": 帧堆叠（如果原始是单帧则在线转换）
            - "rgb_motion": RGB + 运动差分
        stack_size: 堆叠帧数（仅 frame_stack 模式）
        use_rgbd: 是否使用 RGBD 融合 (RGB + Depth = 4 通道)
        
    Returns:
        (episodes, info): 回合数据列表和数据集信息
    """
    data_path = Path(data_dir)
    episodes = []
    
    # 查找所有 .pkl 文件
    pkl_files = sorted(data_path.glob('*.pkl'))
    pkl_files = [f for f in pkl_files if f.name.startswith('nav_episode_')]
    
    if not pkl_files:
        # 尝试递归查找
        pkl_files = sorted(data_path.glob('**/nav_episode_*.pkl'))
    
    if not pkl_files:
        raise FileNotFoundError(f"在 {data_dir} 中未找到 nav_episode_*.pkl 文件")
    
    if verbose:
        print(f"找到 {len(pkl_files)} 个数据文件")
    
    total_steps = 0
    total_reward = 0.0
    failed_files = []
    detected_channels = None
    
    for pkl_file in pkl_files:
        try:
            with open(pkl_file, 'rb') as f:
                episode = pickle.load(f)
            
            # 检测图像通道数（支持精简数据）
            if detected_channels is None:
                if 'rgbd' in episode:
                    detected_channels = episode['rgbd'].shape[-1]
                elif 'image' in episode:
                    detected_channels = episode['image'].shape[-1]
                if verbose and detected_channels:
                    print(f"检测到图像通道数: {detected_channels}")
            
            # 转换为 DreamerV3 格式
            converted = convert_episode(
                episode,
                temporal_mode=temporal_mode,
                stack_size=stack_size,
                use_rgbd=use_rgbd,
            )
            if converted is not None:
                episodes.append(converted)
                total_steps += len(converted['reward'])
                total_reward += float(converted['reward'].sum())
        except Exception as e:
            failed_files.append((pkl_file.name, str(e)))
            continue
    
    # 确定最终的图像通道数
    if episodes:
        final_channels = episodes[0]['image'].shape[-1]
    else:
        final_channels = detected_channels or 3
    
    # 数据集信息
    info = {
        'num_episodes': len(episodes),
        'total_steps': total_steps,
        'avg_reward': total_reward / max(1, len(episodes)),
        'original_channels': detected_channels,
        'final_channels': final_channels,
        'temporal_mode': temporal_mode,
        'stack_size': stack_size if temporal_mode == "frame_stack" else 1,
        'image_shape': list(episodes[0]['image'].shape[1:]) if episodes else None,
        'use_rgbd': use_rgbd,
    }
    
    if verbose:
        print(f"成功加载 {len(episodes)} 个回合")
        print(f"总步数: {total_steps}")
        if episodes:
            print(f"平均奖励: {total_reward / len(episodes):.2f}")
            print(f"图像形状: {info['image_shape']}")
            print(f"时序模式: {temporal_mode}")
        if failed_files:
            print(f"加载失败: {len(failed_files)} 个文件")
            for fname, err in failed_files[:3]:
                print(f"  - {fname}: {err}")
    
    return episodes, info


def convert_episode(
    episode: Dict[str, Any],
    temporal_mode: str = "auto",
    stack_size: int = 3,
    use_rgbd: bool = False,
) -> Optional[Dict[str, np.ndarray]]:
    """
    将收集的数据转换为 DreamerV3 格式
    
    Args:
        episode: 原始回合数据
        temporal_mode: 时序模式 ("auto", "single", "frame_stack", "rgb_motion")
        stack_size: 堆叠帧数
        use_rgbd: 是否使用 RGBD 融合 (RGB + Depth = 4 通道)
        
    Returns:
        converted: 转换后的数据，如果转换失败返回 None
    """
    try:
        # 检查必需字段（支持精简数据：rgbd 可替代 image）
        required_keys = ['action', 'reward']
        for key in required_keys:
            if key not in episode:
                return None
        
        # 检查图像字段：必须有 image 或 rgbd
        if 'image' not in episode and 'rgbd' not in episode:
            return None
        
        # 获取步数
        if isinstance(episode['reward'], np.ndarray):
            n_steps = len(episode['reward'])
        else:
            n_steps = len(episode['reward'])
        
        if n_steps < 2:
            return None
        
        # 处理图像（根据时序模式和 RGBD 设置）
        # 支持精简数据（只有 rgbd 没有 image）
        if 'image' in episode:
            images = _ensure_array(episode['image'], np.uint8)
            original_channels = images.shape[-1]
        elif 'rgbd' in episode:
            # 精简数据：直接使用 rgbd
            images = _ensure_array(episode['rgbd'], np.uint8)
            original_channels = images.shape[-1]
        else:
            return None
        
        # RGBD 融合：将 RGB 和 Depth 合并为 4 通道
        if use_rgbd:
            # 优先使用预合并的 rgbd 字段（如果存在）
            if 'rgbd' in episode:
                images = _ensure_array(episode['rgbd'], np.uint8)
            elif 'image' not in episode:
                # 精简数据已经是 rgbd，无需处理
                pass
            else:
                # 动态合并 RGB + Depth
                # 确保 RGB 是 3 通道
                if original_channels > 3:
                    images = images[..., :3]  # 只取前 3 通道 (RGB)
                
                # 获取深度图并转换为 uint8
                if 'depth' in episode:
                    depth = _ensure_array(episode['depth'], np.float32)
                    # 深度图可能是 (N, H, W) 或 (N, H, W, 1)
                    if depth.ndim == 3:
                        depth = depth[:, :, :, np.newaxis]
                    elif depth.ndim == 4 and depth.shape[-1] == 1:
                        pass  # 已经是正确格式
                    else:
                        depth = depth[..., :1]  # 只取第一通道
                    
                    # 归一化深度到 [0, 255] uint8
                    # 假设深度值在 [0, 1] 范围内（已归一化）
                    depth_uint8 = np.clip(depth * 255, 0, 255).astype(np.uint8)
                    
                    # 确保形状匹配
                    if depth_uint8.shape[1:3] != images.shape[1:3]:
                        # 如果尺寸不匹配，跳过该回合
                        print(f"警告: 深度图尺寸 {depth_uint8.shape[1:3]} 与 RGB 尺寸 {images.shape[1:3]} 不匹配")
                        return None
                    
                    # 拼接 RGB + D = RGBD (4 通道)
                    images = np.concatenate([images, depth_uint8], axis=-1)
                else:
                    # 没有深度图，用零填充第4通道
                    zeros = np.zeros((*images.shape[:-1], 1), dtype=np.uint8)
                    images = np.concatenate([images, zeros], axis=-1)
        else:
            # 非 RGBD 模式，按原有逻辑处理
            if temporal_mode == "auto":
                # 自动模式：保持原始格式
                pass
            elif temporal_mode == "single":
                # 单帧模式：如果是多帧数据，只取最后一帧
                if original_channels > 3:
                    images = images[..., -3:]  # 取最后 3 通道
            elif temporal_mode == "frame_stack":
                # 帧堆叠模式：如果是单帧数据，进行堆叠
                if original_channels == 3:
                    images = _stack_frames(images, stack_size)
            elif temporal_mode == "rgb_motion":
                # RGB + 运动模式
                if original_channels == 3:
                    # 需要在这里添加运动差分，但为了简单起见暂时跳过
                    pass
        
        # 转换基本字段
        converted = {
            'image': images,
            'action': _ensure_array(episode['action'], np.float32),
            'reward': _ensure_array(episode['reward'], np.float32).flatten(),
        }
        
        # 处理 is_first
        if 'is_first' in episode:
            converted['is_first'] = _ensure_array(episode['is_first'], bool).flatten()
        else:
            converted['is_first'] = np.zeros(n_steps, dtype=bool)
        converted['is_first'][0] = True
        
        # 处理 is_last
        if 'is_last' in episode:
            converted['is_last'] = _ensure_array(episode['is_last'], bool).flatten()
        else:
            converted['is_last'] = np.zeros(n_steps, dtype=bool)
        converted['is_last'][-1] = True
        
        # 处理 is_terminal
        if 'is_terminal' in episode:
            converted['is_terminal'] = _ensure_array(episode['is_terminal'], bool).flatten()
        else:
            converted['is_terminal'] = converted['is_last'].copy()
        
        # 处理可选字段：goal_vector
        if 'goal_vector' in episode:
            converted['goal_vector'] = _ensure_array(episode['goal_vector'], np.float32)
            if converted['goal_vector'].ndim == 1:
                converted['goal_vector'] = converted['goal_vector'].reshape(-1, 2)
        else:
            converted['goal_vector'] = np.zeros((n_steps, 2), dtype=np.float32)
        
        # 处理可选字段：goal_distance
        if 'goal_distance' in episode:
            gd = _ensure_array(episode['goal_distance'], np.float32)
            # 统一为 (N, 1) 形状
            if gd.ndim == 1:
                gd = gd.reshape(-1, 1)
            elif gd.ndim == 3:  # (N, 1, 1) -> (N, 1)
                gd = gd.reshape(-1, 1)
            converted['goal_distance'] = gd
        else:
            converted['goal_distance'] = np.zeros((n_steps, 1), dtype=np.float32)
        
        # 处理可选字段：depth（深度图）
        if 'depth' in episode:
            depth = _ensure_array(episode['depth'], np.float32)
            if depth.ndim == 3:
                depth = depth[:, :, :, np.newaxis]  # 添加通道维度
            converted['depth'] = depth
        else:
            converted['depth'] = np.zeros((n_steps, 64, 64, 1), dtype=np.float32)
        
        # 处理可选字段：velocity（当前速度）
        if 'velocity' in episode:
            converted['velocity'] = _ensure_array(episode['velocity'], np.float32)
            if converted['velocity'].ndim == 1:
                converted['velocity'] = converted['velocity'].reshape(-1, 2)
        else:
            converted['velocity'] = np.zeros((n_steps, 2), dtype=np.float32)
        
        # 处理可选字段：obstacle（左/中/右障碍物距离向量）
        # 从 obstacle_left, obstacle_center, obstacle_right 合并
        # 归一化到 [0, 1]，使用 max_depth=10.0 米
        max_obstacle_dist = 10.0
        if all(k in episode for k in ['obstacle_left', 'obstacle_center', 'obstacle_right']):
            obs_left = _ensure_array(episode['obstacle_left'], np.float32).flatten()
            obs_center = _ensure_array(episode['obstacle_center'], np.float32).flatten()
            obs_right = _ensure_array(episode['obstacle_right'], np.float32).flatten()
            # 归一化并裁剪到 [0, 1]
            obs_left = np.clip(obs_left / max_obstacle_dist, 0.0, 1.0)
            obs_center = np.clip(obs_center / max_obstacle_dist, 0.0, 1.0)
            obs_right = np.clip(obs_right / max_obstacle_dist, 0.0, 1.0)
            # 合并为 (N, 3)
            converted['obstacle'] = np.stack([obs_left, obs_center, obs_right], axis=-1)
        else:
            # 没有障碍物数据，默认为最大距离 (安全)
            converted['obstacle'] = np.ones((n_steps, 3), dtype=np.float32)
        
        # 验证形状一致性
        for key, value in converted.items():
            if len(value) != n_steps:
                print(f"警告: {key} 长度不匹配 ({len(value)} vs {n_steps})")
                return None
        
        return converted
        
    except Exception as e:
        print(f"转换失败: {e}")
        return None


def _ensure_array(data: Any, dtype: np.dtype) -> np.ndarray:
    """确保数据是 numpy 数组"""
    if isinstance(data, np.ndarray):
        return data.astype(dtype)
    return np.asarray(data, dtype=dtype)


def _stack_frames(images: np.ndarray, stack_size: int = 3) -> np.ndarray:
    """
    将单帧图像序列转换为帧堆叠序列
    
    Args:
        images: (N, H, W, 3) 单帧图像序列
        stack_size: 堆叠帧数
    
    Returns:
        stacked: (N, H, W, stack_size * 3) 堆叠图像序列
    """
    N, H, W, C = images.shape
    if C != 3:
        return images  # 已经是多帧数据
    
    out_channels = stack_size * C
    stacked = np.zeros((N, H, W, out_channels), dtype=images.dtype)
    
    for i in range(N):
        frames = []
        for j in range(stack_size):
            # 获取历史帧，不足时用当前帧填充
            idx = max(0, i - (stack_size - 1 - j))
            frames.append(images[idx])
        stacked[i] = np.concatenate(frames, axis=-1)
    
    return stacked


def _compute_motion_diff(images: np.ndarray, threshold: int = 10) -> np.ndarray:
    """
    计算帧差图
    
    Args:
        images: (N, H, W, 3) RGB 图像序列
        threshold: 差分阈值
    
    Returns:
        motion: (N, H, W, 1) 运动差分图
    """
    import cv2
    
    N, H, W, C = images.shape
    motion = np.zeros((N, H, W, 1), dtype=np.float32)
    
    for i in range(1, N):
        curr_gray = cv2.cvtColor(images[i], cv2.COLOR_RGB2GRAY)
        prev_gray = cv2.cvtColor(images[i-1], cv2.COLOR_RGB2GRAY)
        diff = cv2.absdiff(curr_gray, prev_gray)
        _, diff_thresh = cv2.threshold(diff, threshold, 255, cv2.THRESH_BINARY)
        motion[i, :, :, 0] = diff_thresh.astype(np.float32) / 255.0
    
    return motion


def episodes_to_transitions(episodes: List[Dict[str, np.ndarray]]) -> List[Dict[str, Any]]:
    """
    将回合数据展开为单步转换列表
    
    Args:
        episodes: 回合数据列表
        
    Returns:
        transitions: 单步转换列表
    """
    transitions = []
    
    for ep_idx, episode in enumerate(episodes):
        n_steps = len(episode['reward'])
        
        for t in range(n_steps):
            step = {}
            for key, value in episode.items():
                if isinstance(value, np.ndarray):
                    step[key] = value[t]
                else:
                    step[key] = value
            step['episode_id'] = ep_idx
            step['step_id'] = t
            transitions.append(step)
    
    return transitions


def get_data_stats(episodes: List[Dict[str, np.ndarray]]) -> Dict[str, Any]:
    """
    获取数据统计信息
    
    Args:
        episodes: 回合数据列表
        
    Returns:
        stats: 统计信息字典
    """
    if not episodes:
        return {'num_episodes': 0}
    
    total_steps = sum(len(ep['reward']) for ep in episodes)
    total_reward = sum(ep['reward'].sum() for ep in episodes)
    episode_lengths = [len(ep['reward']) for ep in episodes]
    episode_rewards = [ep['reward'].sum() for ep in episodes]
    
    # 统计成功回合
    successful = sum(1 for ep in episodes if ep['is_terminal'][-1])
    
    stats = {
        'num_episodes': len(episodes),
        'total_steps': total_steps,
        'total_reward': float(total_reward),
        'avg_reward': float(total_reward / len(episodes)),
        'avg_length': float(np.mean(episode_lengths)),
        'min_length': int(np.min(episode_lengths)),
        'max_length': int(np.max(episode_lengths)),
        'successful_episodes': successful,
        'success_rate': successful / len(episodes),
        'reward_std': float(np.std(episode_rewards)),
    }
    
    return stats
