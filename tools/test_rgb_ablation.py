#!/usr/bin/env python3
"""
测试 RGB 图像消融实验

测试模型在不同 RGB 输入条件下的行为：
1. 黑色图像（全0）
2. 白色图像（全255）
3. 随机噪声
4. 灰色图像（中间值）

观察当目标点在前方时，小车是否会往前走。
"""

import os
import sys
import pickle
import numpy as np
from pathlib import Path
import argparse

# 设置路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# 添加 jax_inference 路径
jax_inference_path = str(project_root / 'jax_inference')
if jax_inference_path not in sys.path:
    sys.path.insert(0, jax_inference_path)

DREAMER_PATH = str(project_root / 'algorithms' / 'dreamerv3')
if DREAMER_PATH not in sys.path:
    sys.path.insert(0, DREAMER_PATH)


def load_model(checkpoint_dir: str, use_gpu: bool = True):
    """加载模型"""
    import json
    import re
    import io
    import contextlib
    import elements
    from ruamel.yaml import YAML
    from dreamerv3.agent import Agent
    
    ckpt_dir = Path(checkpoint_dir)
    
    # 如果传入的是 ckpt 子目录，回到父目录
    if ckpt_dir.name == 'ckpt':
        ckpt_dir = ckpt_dir.parent
    
    print(f"\n加载模型目录: {ckpt_dir}")
    
    # 1. 读取 train_meta.json 获取图像通道数
    meta_file = ckpt_dir / 'train_meta.json'
    if meta_file.exists():
        with open(meta_file) as f:
            train_meta = json.load(f)
        image_channels = train_meta.get('image_channels', 4)
        print(f"✓ 从 train_meta.json 读取图像通道数: {image_channels}")
    else:
        image_channels = 4
        print(f"  使用默认图像通道数: {image_channels}")
    
    # 2. 加载配置
    yaml_loader = YAML(typ='safe')
    config_path = Path(DREAMER_PATH) / 'dreamerv3' / 'configs.yaml'
    with open(config_path, 'r') as f:
        configs = yaml_loader.load(f)
    # 使用 defaults + size50m 配置（与训练一致）
    config = elements.Config(configs['defaults'])
    config = config.update(configs['size50m'])
    
    # 3. 定义空间
    obs_space = {
        'image': elements.Space(np.uint8, (64, 64, image_channels)),
        'goal_vector': elements.Space(np.float32, (2,), -1.0, 1.0),
        'goal_distance': elements.Space(np.float32, (1,), 0.0, 1.0),
        'reward': elements.Space(np.float32),
        'is_first': elements.Space(bool),
        'is_last': elements.Space(bool),
        'is_terminal': elements.Space(bool),
    }
    act_space = {
        'action': elements.Space(np.float32, (2,), -1.0, 1.0),
    }
    
    # 4. JAX 配置
    jax_config = {
        'platform': 'cuda' if use_gpu else 'cpu',
        'prealloc': False,
    }
    
    # 5. 创建 Agent
    logdir = elements.Path('/tmp/test_rgb_ablation')
    logdir.mkdir()
    
    print("创建 Agent...")
    with contextlib.redirect_stdout(io.StringIO()):
        agent = Agent(obs_space, act_space, elements.Config(
            **config.agent,
            logdir=str(logdir),
            seed=42,
            jax=jax_config,
            batch_size=2,
            batch_length=16,
            replay_context=0,
            report_length=16,
            replica=0,
            replicas=1,
        ))
    print("✓ Agent 初始化完成")
    
    # 6. 查找 agent.pkl
    ckpt_subdir = ckpt_dir / 'ckpt'
    if not ckpt_subdir.exists():
        ckpt_subdir = ckpt_dir
    
    # 找到 latest 或最新的 checkpoint
    latest_file = ckpt_subdir / 'latest'
    if latest_file.exists():
        with open(latest_file) as f:
            actual_name = f.read().strip()
        agent_pkl = ckpt_subdir / actual_name / 'agent.pkl'
    else:
        # 查找最新的子目录
        subdirs = [d for d in ckpt_subdir.iterdir() if d.is_dir()]
        if subdirs:
            subdirs.sort(key=lambda x: x.stat().st_mtime, reverse=True)
            agent_pkl = subdirs[0] / 'agent.pkl'
        else:
            raise FileNotFoundError(f"未找到 checkpoint: {ckpt_subdir}")
    
    print(f"加载 checkpoint: {agent_pkl}")
    
    # 7. 加载并修复键名
    with open(agent_pkl, 'rb') as f:
        ckpt_data = pickle.load(f)
    
    # 检查 agent 的键名格式
    agent_keys = set(agent.params.keys()) if agent.params else set()
    agent_has_underscore = any('goal_distance' in k or 'goal_vector' in k for k in agent_keys)
    
    def normalize_keys(key: str, to_underscore: bool) -> str:
        if to_underscore:
            key = re.sub(r'(?<!_)goaldistance(?!_)', 'goal_distance', key)
            key = re.sub(r'(?<!_)goalvector(?!_)', 'goal_vector', key)
        else:
            key = key.replace('goal_distance', 'goaldistance')
            key = key.replace('goal_vector', 'goalvector')
        return key
    
    # 转换 checkpoint 键名
    new_params = {}
    for key, val in ckpt_data.get('params', {}).items():
        new_key = normalize_keys(key, to_underscore=agent_has_underscore)
        new_params[new_key] = val
    ckpt_data['params'] = new_params
    
    # 加载权重
    agent.load(ckpt_data)
    print("✓ 模型加载完成")
    
    return agent, image_channels


def test_with_image(agent, image: np.ndarray, goal_vector: np.ndarray, 
                    goal_distance: float, num_steps: int = 20, 
                    description: str = "测试", image_channels: int = 4):
    """
    使用指定图像测试模型输出
    
    Args:
        agent: DreamerV3 agent
        image: RGB/RGBD 图像 (64, 64, C) uint8
        goal_vector: 目标方向 [x, y]
        goal_distance: 目标距离（归一化 0-1）
        num_steps: 测试步数
        description: 测试描述
        image_channels: 图像通道数
    
    Returns:
        actions: 动作列表
    """
    import jax
    
    print(f"\n{'='*60}")
    print(f"  {description}")
    print(f"  目标向量: [{goal_vector[0]:.2f}, {goal_vector[1]:.2f}], 距离: {goal_distance:.2f}")
    print(f"  图像形状: {image.shape}")
    print(f"{'='*60}")
    
    # 确保图像通道数正确
    if image.shape[-1] != image_channels:
        if image.shape[-1] == 3 and image_channels == 4:
            # 添加深度通道 (用 0 填充表示无深度信息)
            depth = np.zeros((64, 64, 1), dtype=np.uint8)
            image = np.concatenate([image, depth], axis=-1)
        else:
            raise ValueError(f"图像通道数不匹配: {image.shape[-1]} vs {image_channels}")
    
    # 初始化策略状态
    policy_state = agent.init_policy(batch_size=1)
    
    actions = []
    
    for i in range(num_steps):
        # 创建观测
        obs = {
            'image': image[None],  # (1, 64, 64, C)
            'goal_vector': np.array([[goal_vector[0], goal_vector[1]]], dtype=np.float32),
            'goal_distance': np.array([[goal_distance]], dtype=np.float32),
            'reward': np.array([0.0], dtype=np.float32),
            'is_first': np.array([i == 0]),
            'is_last': np.array([False]),
            'is_terminal': np.array([False]),
        }
        
        # 转换为 JAX 数组
        obs = jax.tree.map(lambda x: jax.device_put(x), obs)
        
        # 推理
        policy_state, action_dict, _ = agent.policy(policy_state, obs, mode='eval')
        
        action = np.array(action_dict['action'][0])
        actions.append(action)
        
        linear = action[0]
        angular = action[1]
        
        # 判断动作方向
        direction = ""
        if linear > 0.1:
            direction += "前进"
        elif linear < -0.1:
            direction += "后退"
        else:
            direction += "静止"
        
        if angular > 0.1:
            direction += "+左转"
        elif angular < -0.1:
            direction += "+右转"
        
        print(f"  步骤 {i+1:2d}: linear={linear:+.3f}, angular={angular:+.3f}  [{direction}]")
    
    # 统计
    actions = np.array(actions)
    avg_linear = np.mean(actions[:, 0])
    avg_angular = np.mean(actions[:, 1])
    
    print(f"\n  平均动作: linear={avg_linear:+.3f}, angular={avg_angular:+.3f}")
    
    # 判断整体行为
    if avg_linear > 0.1:
        print(f"  结论: ✓ 小车会往前走 (平均线速度 {avg_linear:.3f})")
    elif avg_linear < -0.1:
        print(f"  结论: ✗ 小车会后退 (平均线速度 {avg_linear:.3f})")
    else:
        print(f"  结论: ~ 小车基本静止 (平均线速度 {avg_linear:.3f})")
    
    return actions


def main():
    parser = argparse.ArgumentParser(description='RGB 图像消融实验')
    parser.add_argument('--checkpoint', '-c', type=str, required=True,
                        help='Checkpoint 目录路径')
    parser.add_argument('--cpu', action='store_true', help='使用 CPU')
    parser.add_argument('--steps', type=int, default=20, help='每个测试的步数')
    args = parser.parse_args()
    
    # 处理 checkpoint 路径（直接传入目录）
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.is_absolute():
        ckpt_path = project_root / ckpt_path
    
    print(f"\nCheckpoint 目录: {ckpt_path}")
    
    # 加载模型
    agent, image_channels = load_model(str(ckpt_path), use_gpu=not args.cpu)
    
    # 预热（JIT 编译）
    print("\n预热推理（JIT 编译）...")
    import jax
    dummy_obs = {
        'image': np.zeros((1, 64, 64, image_channels), dtype=np.uint8),
        'goal_vector': np.array([[1.0, 0.0]], dtype=np.float32),
        'goal_distance': np.array([[0.5]], dtype=np.float32),
        'reward': np.array([0.0], dtype=np.float32),
        'is_first': np.array([True]),
        'is_last': np.array([False]),
        'is_terminal': np.array([False]),
    }
    dummy_obs = jax.tree.map(lambda x: jax.device_put(x), dummy_obs)
    state = agent.init_policy(1)
    agent.policy(state, dummy_obs, mode='eval')
    print("✓ 预热完成\n")
    
    # 目标在正前方
    goal_vector_forward = np.array([1.0, 0.0], dtype=np.float32)
    goal_distance = 0.5  # 中等距离
    
    num_steps = args.steps
    
    print(f"图像通道数: {image_channels} ({'RGBD' if image_channels == 4 else 'RGB'})")
    print(f"深度通道将填充为 0（无深度信息）\n")
    
    # 1. 黑色图像（全0）- RGB部分全黑，深度为0
    black_image = np.zeros((64, 64, 3), dtype=np.uint8)
    test_with_image(agent, black_image, goal_vector_forward, goal_distance, 
                   num_steps, "测试1: 黑色RGB + 目标在正前方", image_channels)
    
    # 2. 白色图像（全255）
    white_image = np.ones((64, 64, 3), dtype=np.uint8) * 255
    test_with_image(agent, white_image, goal_vector_forward, goal_distance, 
                   num_steps, "测试2: 白色RGB + 目标在正前方", image_channels)
    
    # 3. 灰色图像（中间值）
    gray_image = np.ones((64, 64, 3), dtype=np.uint8) * 128
    test_with_image(agent, gray_image, goal_vector_forward, goal_distance, 
                   num_steps, "测试3: 灰色RGB + 目标在正前方", image_channels)
    
    # 4. 随机噪声
    np.random.seed(42)
    noise_image = np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)
    test_with_image(agent, noise_image, goal_vector_forward, goal_distance, 
                   num_steps, "测试4: 随机噪声RGB + 目标在正前方", image_channels)
    
    # 5. 随机噪声（不同种子）
    np.random.seed(123)
    noise_image2 = np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)
    test_with_image(agent, noise_image2, goal_vector_forward, goal_distance, 
                   num_steps, "测试5: 随机噪声RGB（种子2）+ 目标在正前方", image_channels)
    
    # 6. 对比：目标在左边 + 黑色图像
    goal_vector_left = np.array([0.0, 1.0], dtype=np.float32)
    test_with_image(agent, black_image, goal_vector_left, goal_distance, 
                   num_steps, "测试6: 黑色RGB + 目标在左边", image_channels)
    
    # 7. 对比：目标在右边 + 黑色图像
    goal_vector_right = np.array([0.0, -1.0], dtype=np.float32)
    test_with_image(agent, black_image, goal_vector_right, goal_distance, 
                   num_steps, "测试7: 黑色RGB + 目标在右边", image_channels)
    
    # 8. 对比：目标在后方 + 黑色图像
    goal_vector_back = np.array([-1.0, 0.0], dtype=np.float32)
    test_with_image(agent, black_image, goal_vector_back, goal_distance, 
                   num_steps, "测试8: 黑色RGB + 目标在后方", image_channels)
    
    print(f"\n{'='*60}")
    print("  测试完成！")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
