#!/usr/bin/env python3
"""
模型加载器

负责加载 DreamerV3 checkpoint 和初始化模型。
"""

import os
import sys
import io
import contextlib
from pathlib import Path
from typing import Optional, Dict, Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def find_latest_checkpoint(search_dir: str) -> Optional[str]:
    """
    查找最新的 checkpoint
    
    Args:
        search_dir: 搜索目录
    
    Returns:
        最新 checkpoint 路径，未找到返回 None
    """
    search_path = Path(search_dir)
    
    if not search_path.exists():
        return None
    
    candidates = []
    
    # 兼容 elements.Checkpoint 结构: <run_dir>/ckpt/latest (文本文件指向最新子目录)
    for latest in search_path.glob('**/ckpt/latest'):
        try:
            run_dir = latest.parent.parent
            if run_dir.exists():
                candidates.append(run_dir)
        except Exception:
            pass
    
    # 兼容旧格式: final.pkl / step_*.pkl
    for ckpt in search_path.glob('**/ckpt/final.pkl'):
        candidates.append(ckpt)
    for ckpt in search_path.glob('**/ckpt/step_*.pkl'):
        candidates.append(ckpt)
    
    if not candidates:
        return None
    
    # 按修改时间排序
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return str(candidates[0])


class DreamerModelLoader:
    """
    DreamerV3 模型加载器
    """
    
    def __init__(
        self,
        dreamer_path: str = None,
        checkpoint_path: str = None,
        gpu_mem_fraction: float = 0.3,
        image_channels_override: Optional[int] = None,
        strict_load: bool = True,
    ):
        """
        初始化模型加载器
        
        Args:
            dreamer_path: DreamerV3 代码路径
            checkpoint_path: Checkpoint 文件路径
            gpu_mem_fraction: GPU 内存占用比例
        """
        # 设置 DreamerV3 路径
        if dreamer_path is None:
            dreamer_path = os.environ.get(
                'DREAMER_PATH',
                str(PROJECT_ROOT / 'algorithms' / 'dreamerv3')
            )
        self.dreamer_path = Path(dreamer_path)
        
        self.checkpoint_path = checkpoint_path
        self.gpu_mem_fraction = gpu_mem_fraction
        self.image_channels_override = image_channels_override
        self.strict_load = strict_load
        
        self.agent = None
        self.config = None
        self._initialized = False
    
    def _setup_jax(self):
        """配置 JAX"""
        # 限制 GPU 内存
        os.environ['XLA_PYTHON_CLIENT_MEM_FRACTION'] = str(self.gpu_mem_fraction)
        
        # 导入 JAX
        import jax
        print(f"JAX 设备: {jax.devices()}")
        
        return jax
    
    def _setup_dreamer_path(self):
        """设置 DreamerV3 导入路径"""
        dreamer_str = str(self.dreamer_path)
        if dreamer_str not in sys.path:
            sys.path.insert(0, dreamer_str)
    
    def initialize(self) -> bool:
        """
        初始化模型
        
        Returns:
            是否初始化成功
        """
        if self._initialized:
            return True
        
        try:
            # 配置 JAX
            jax = self._setup_jax()
            
            # 设置路径
            self._setup_dreamer_path()
            
            # 导入 DreamerV3
            import dreamerv3
            from dreamerv3 import agent as dreamer_agent
            import embodied
            import elements
            import ruamel.yaml as yaml
            
            # 加载 checkpoint
            if self.checkpoint_path is None:
                # 自动查找
                runs_dir = PROJECT_ROOT / "output" / "runs"
                self.checkpoint_path = find_latest_checkpoint(str(runs_dir))
            
            if self.checkpoint_path is None:
                print("❌ 未找到 checkpoint")
                return False
            
            print(f"加载 checkpoint: {self.checkpoint_path}")
            
            # 确定训练配置/metadata 所在目录。
            # 注意：一些导出格式会把权重放在子目录（例如 run_xxx_18M/agent.pkl），
            # 而把 config.yaml / train_meta.json 放在父目录（例如 run_xxx_selected/）。
            ckpt_path = Path(self.checkpoint_path)
            run_root_dir = None
            if ckpt_path.is_dir():
                if (ckpt_path / "config.yaml").exists() or (ckpt_path / "train_meta.json").exists():
                    run_root_dir = ckpt_path
                elif (ckpt_path.parent / "config.yaml").exists() or (ckpt_path.parent / "train_meta.json").exists():
                    run_root_dir = ckpt_path.parent
                elif (ckpt_path.parent.parent / "config.yaml").exists() or (ckpt_path.parent.parent / "train_meta.json").exists():
                    run_root_dir = ckpt_path.parent.parent
                else:
                    run_root_dir = ckpt_path
            else:
                if (ckpt_path.parent / "config.yaml").exists() or (ckpt_path.parent / "train_meta.json").exists():
                    run_root_dir = ckpt_path.parent
                elif (ckpt_path.parent.parent / "config.yaml").exists() or (ckpt_path.parent.parent / "train_meta.json").exists():
                    run_root_dir = ckpt_path.parent.parent
                else:
                    run_root_dir = ckpt_path.parent
            
            config_file = run_root_dir / "config.yaml"
            
            if config_file.exists():
                import ruamel.yaml as yaml
                with open(config_file) as f:
                    saved_config = yaml.YAML().load(f)
                print("✓ 加载训练配置")
            else:
                saved_config = {}
                print("⚠ 未找到训练配置，使用默认值")
            
            # 加载 DreamerV3 默认配置
            configs_file = self.dreamer_path / "dreamerv3" / "configs.yaml"
            configs_text = elements.Path(configs_file).read()
            all_configs = yaml.YAML(typ='safe').load(configs_text)
            
            # 创建完整配置（用于提取 agent 配置）
            full_config = elements.Config(all_configs['defaults'])
            full_config = full_config.update(all_configs['size50m'])  # 使用 50m 模型
            
            # 如果有保存的训练配置，合并进来
            if saved_config:
                cfg_patch = saved_config
                for _ in range(200):
                    try:
                        full_config = full_config.update(cfg_patch)
                        break
                    except KeyError as e:
                        keypath = str(e).strip("'")
                        parts = keypath.split('.') if keypath else []
                        if not parts:
                            raise
                        cur = cfg_patch
                        for part in parts[:-1]:
                            if not isinstance(cur, dict) or part not in cur:
                                cur = None
                                break
                            cur = cur[part]
                        if not isinstance(cur, dict) or parts[-1] not in cur:
                            raise
                        cur.pop(parts[-1], None)
                else:
                    full_config = full_config.update(cfg_patch)
            
            # 从保存的配置中获取图像通道数
            # 优先级：train_meta.json > config.yaml > 默认值
            image_channels = 4  # 默认 RGBD
            base_channels = 4  # 基础通道数
            use_velocity = False  # 默认不使用速度
            use_obstacle = False
            temporal_mode = None  # 时序模式
            stack_size = 1  # 帧堆叠数量
            
            # 1. 尝试读取 train_meta.json（最可靠）
            import json
            meta_file = run_root_dir / 'train_meta.json'
            if meta_file.exists():
                with open(str(meta_file)) as f:
                    train_meta = json.load(f)
                
                # 注意：DreamerV3 通过 RSSM 世界模型处理时序，不需要显式帧堆叠
                # train_meta 中的 temporal_mode/stack_size 是数据采集配置，不影响模型结构
                # 模型输入始终是单帧图像
                image_channels = train_meta.get('image_channels', 4)
                use_velocity = train_meta.get('use_velocity', False)
                use_obstacle = train_meta.get('use_obstacle', False)
                temporal_mode = train_meta.get('temporal_mode', None)
                stack_size = train_meta.get('stack_size', 1)
                
                print(f"✓ 从 train_meta.json 读取配置:")
                print(f"    图像通道数: {image_channels}")
                if temporal_mode:
                    print(f"    时序模式: {temporal_mode} (由 RSSM 世界模型处理)")
                print(f"    速度输入: {'启用' if use_velocity else '禁用'}")
                print(f"    障碍物输入: {'启用' if use_obstacle else '禁用'}")
            elif saved_config:
                # 2. 尝试从 config.yaml 推断
                if 'obs_space' in saved_config and 'image' in saved_config['obs_space']:
                    image_channels = saved_config['obs_space']['image'][-1]
                elif 'image_channels' in saved_config:
                    image_channels = saved_config['image_channels']
                else:
                    # 尝试从 logdir 的命名推断
                    logdir_name = str(run_root_dir)
                    if 'rgbd' in logdir_name.lower() or '4ch' in logdir_name.lower():
                        image_channels = 4
                    else:
                        image_channels = 4  # 默认 RGBD
                print(f"  从 config.yaml 推断图像通道数: {image_channels}")
            else:
                print(f"  使用默认图像通道数: {image_channels}")

            # 允许命令行覆盖（当 metadata 缺失或需要强制对齐时使用）
            if self.image_channels_override is not None:
                image_channels = int(self.image_channels_override)
                print(f"  使用命令行覆盖图像通道数: {image_channels}")
            
            print(f"图像通道数: {image_channels}")
            
            # 设置观测空间
            obs_space = {
                'image': elements.Space(np.uint8, (64, 64, image_channels)),
                'goal_vector': elements.Space(np.float32, (2,)),
                'goal_distance': elements.Space(np.float32, (1,)),
                'reward': elements.Space(np.float32, ()),
                'is_first': elements.Space(bool, ()),
                'is_last': elements.Space(bool, ()),
                'is_terminal': elements.Space(bool, ()),
            }
            
            # 可选：添加速度输入
            if use_velocity:
                obs_space['velocity'] = elements.Space(np.float32, (2,))

            if use_obstacle:
                obs_space['obstacle'] = elements.Space(np.float32, (3,))
            
            # 保存配置供 DreamerPolicy 使用
            # 注意：DreamerV3 不需要显式帧堆叠，RSSM 世界模型自动处理时序
            self.image_channels = image_channels
            self.use_velocity = use_velocity
            self.use_obstacle = use_obstacle
            
            # 动作空间（不包含 'reset'，Agent 内部不需要）
            act_space = {
                'action': elements.Space(np.float32, (2,), -1.0, 1.0),
            }
            
            # 创建 Agent 配置（参考 main.py 的 make_agent 函数）
            # 重要：禁用 precompile 以节省 GPU 内存（只用于推理）
            # 将 jax 配置转为字典并添加 precompile=False
            jax_dict = dict(full_config.jax)
            jax_dict['precompile'] = False  # 禁用 train/report 预编译，节省内存
            
            # 推理时强制使用单设备配置（避免多 GPU 训练配置冲突）
            jax_dict['train_devices'] = [0]  # 单 GPU 推理
            jax_dict['policy_devices'] = [0]

            agent_config = elements.Config(
                **full_config.agent,
                logdir=str(run_root_dir),
                seed=full_config.seed,
                jax=jax_dict,  # 使用修改后的 JAX 配置
                batch_size=full_config.batch_size,
                batch_length=full_config.batch_length,
                replay_context=full_config.replay_context,
                report_length=full_config.report_length,
                replica=0,  # 推理时固定为 replica 0
                replicas=1,  # 推理时只用 1 个 replica
            )
            
            # 创建 Agent（只需要 3 个参数）
            # 抑制 Agent 初始化时的详细输出（参数名列表）
            print("初始化 Agent...")
            with contextlib.redirect_stdout(io.StringIO()):
                self.agent = dreamer_agent.Agent(obs_space, act_space, agent_config)
            print("✓ Agent 初始化完成")
            
            # 确定 checkpoint 目录
            ckpt_path = Path(self.checkpoint_path)
            if ckpt_path.is_dir():
                # 如果是目录，查找 ckpt 子目录
                if (ckpt_path / 'ckpt').exists():
                    ckpt_dir = ckpt_path / 'ckpt'
                else:
                    ckpt_dir = ckpt_path
            else:
                # 如果是文件，使用其父目录
                ckpt_dir = ckpt_path.parent
            
            # 使用 elements.Checkpoint 加载权重
            print(f"从 {ckpt_dir} 加载 checkpoint...")
            
            # 手动加载并修复键名不匹配问题
            # 原因：不同版本的 ninjax/elements 对观测空间键名处理不同
            # checkpoint 中: goal_distance, goal_vector (带下划线)
            # 新版 elements: goaldistance, goalvector (不带下划线)
            import re
            import pickle
            
            def _apply_goal_key_style(key: str, underscore: bool) -> str:
                if underscore:
                    key = re.sub(r'(?<!_)goaldistance(?!_)', 'goal_distance', key)
                    key = re.sub(r'(?<!_)goalvector(?!_)', 'goal_vector', key)
                else:
                    key = key.replace('goal_distance', 'goaldistance')
                    key = key.replace('goal_vector', 'goalvector')
                return key

            def normalize_key_to_agent(key: str, agent_key_set: set) -> str:
                """对单个 key 生成多种风格变体，优先选择能命中 agent 参数树的那个。"""
                # 先保留原始 key（最优先）
                if key in agent_key_set:
                    return key

                # 推断 agent 更偏好的风格（仅用于 fallback，不作为强制规则）
                agent_goal_underscore = any(('goal_distance' in k) or ('goal_vector' in k) for k in agent_key_set)

                # 尝试 goal 风格差异（goal_distance vs goaldistance）。
                variants = []
                for goal_u in (agent_goal_underscore, not agent_goal_underscore):
                    variants.append(_apply_goal_key_style(key, goal_u))

                for goal_u in (True, False):
                    variants.append(_apply_goal_key_style(key, goal_u))

                for cand in variants:
                    if cand in agent_key_set:
                        return cand

                # 如果 agent 里没有这个 key（可能是新/旧结构差异），返回“偏好风格”的候选，便于后续 diff 打印
                return _apply_goal_key_style(key, agent_goal_underscore)
            
            # 读取 agent checkpoint
            agent_pkl = None
            
            # 1. 优先检查根目录下的 agent.pkl（select_checkpoints 导出的格式）
            if (ckpt_dir / 'agent.pkl').exists():
                agent_pkl = ckpt_dir / 'agent.pkl'
            # 2. 检查 latest 子目录
            elif (ckpt_dir / 'latest' / 'agent.pkl').exists():
                agent_pkl = ckpt_dir / 'latest' / 'agent.pkl'
            # 3. 查找最新的 checkpoint 子目录
            else:
                ckpt_subdirs = [d for d in ckpt_dir.iterdir() if d.is_dir() and d.name != 'latest']
                if ckpt_subdirs:
                    ckpt_subdirs.sort(key=lambda x: x.stat().st_mtime, reverse=True)
                    agent_pkl = ckpt_subdirs[0] / 'agent.pkl'
            
            if agent_pkl and agent_pkl.exists():
                print(f"  加载 agent 参数: {agent_pkl}")
                with open(agent_pkl, 'rb') as f:
                    ckpt_data = pickle.load(f)
                
                agent_keys = set(self.agent.params.keys()) if self.agent.params else set()
                
                # 将所有 checkpoint 键名转换为 agent 期望的格式（逐 key 匹配）
                print(f"  统一键名格式... (逐 key 匹配 agent 参数树)")
                new_params = {}
                converted_count = 0
                for key, val in ckpt_data.get('params', {}).items():
                    new_key = normalize_key_to_agent(key, agent_keys)
                    if new_key != key:
                        converted_count += 1
                    new_params[new_key] = val
                ckpt_data['params'] = new_params
                print(f"  已转换 {converted_count} 个键名")
                
                agent_params = self.agent.params
                if agent_params:
                    missing_keys = set(agent_params.keys()) - set(new_params.keys())
                    extra_keys = set(new_params.keys()) - set(agent_params.keys())
                    shape_mismatch = []
                    common = set(agent_params.keys()) & set(new_params.keys())
                    for k in common:
                        a = agent_params[k]
                        b = new_params[k]
                        try:
                            if hasattr(a, 'shape') and hasattr(b, 'shape') and a.shape != b.shape:
                                shape_mismatch.append((k, getattr(a, 'shape', None), getattr(b, 'shape', None)))
                        except Exception:
                            shape_mismatch.append((k, getattr(a, 'shape', None), getattr(b, 'shape', None)))

                    if missing_keys or extra_keys or shape_mismatch:
                        print("  ❌ Checkpoint 参数与当前推理模型不匹配")
                        if missing_keys:
                            mk = sorted(list(missing_keys))
                            print(f"  缺失参数: {len(mk)}")
                            print(f"    示例: {mk[:10]}")
                        if extra_keys:
                            ek = sorted(list(extra_keys))
                            print(f"  多余参数: {len(ek)}")
                            print(f"    示例: {ek[:10]}")
                        if shape_mismatch:
                            print(f"  形状不匹配: {len(shape_mismatch)}")
                            for item in shape_mismatch[:10]:
                                k, a_shape, b_shape = item
                                print(f"    {k}: agent{a_shape} vs ckpt{b_shape}")
                        if self.strict_load:
                            raise ValueError("Checkpoint parameters do not match current inference model.")

                    def _to_host(x):
                        try:
                            import jax
                            return jax.device_get(x)
                        except Exception:
                            return x

                    aligned = {}
                    loaded = 0
                    for k, agent_v in agent_params.items():
                        v = new_params.get(k, agent_v)
                        aligned[k] = _to_host(v)
                        if k in new_params:
                            loaded += 1
                    ckpt_data['params'] = aligned
                    print(f"  ✓ 已加载 {loaded} 个匹配参数")
                
                # 手动加载参数到 agent
                self.agent.load(ckpt_data)
                print("✓ 模型权重加载完成（已修复键名）")
            else:
                # 回退到标准加载方式
                print("  使用标准 Checkpoint 加载...")
                cp = elements.Checkpoint(str(ckpt_dir))
                cp.agent = self.agent
                with contextlib.redirect_stdout(io.StringIO()):
                    cp.load()
                print("✓ 模型权重加载完成")
            
            self.config = agent_config
            self._initialized = True
            return True
            
        except Exception as e:
            print(f"❌ 模型初始化失败: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def get_agent(self):
        """获取 Agent 实例"""
        if not self._initialized:
            if not self.initialize():
                return None
        return self.agent
    
    @property
    def is_initialized(self) -> bool:
        return self._initialized
