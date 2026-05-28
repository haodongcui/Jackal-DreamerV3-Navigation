"""
DreamerV3 离线训练器

独立的训练器类，通过导入 DreamerV3 组件实现离线训练。
"""

import sys
import pathlib
from pathlib import Path
from functools import partial as bind
from typing import Dict, List, Any, Optional

import math
import numpy as np

# 添加 dreamerv3 到路径
PROJECT_ROOT = pathlib.Path(__file__).parent.parent
DREAMERV3_PATH = PROJECT_ROOT / 'algorithms' / 'dreamerv3'
sys.path.insert(0, str(DREAMERV3_PATH))

import elements
import embodied
import ruamel.yaml as yaml

from .data_loader import load_offline_data, get_data_stats
from .configs import JACKAL_CONFIGS, MODEL_SIZE_CONFIGS


class OfflineTrainer:
    """
    DreamerV3 离线训练器
    
    从收集的数据进行纯离线训练，不需要环境交互。
    """
    
    def __init__(
        self,
        data_dir: str,
        logdir: str,
        config_name: str = 'jackal',
        model_size: str = '50m',
        batch_size: Optional[int] = None,
        batch_length: Optional[int] = None,
        steps: Optional[int] = None,
        save_every_steps: Optional[int] = None,
        checkpoint: Optional[str] = None,
        gpu_devices: Optional[List[int]] = None,
        image_channels: int = 3,
        temporal_mode: str = "auto",
        stack_size: int = 3,
        use_rgbd: bool = False,
        use_velocity: bool = False,
        use_obstacle: bool = False,
    ):
        """
        初始化训练器
        
        Args:
            data_dir: 数据目录
            logdir: 日志/checkpoint 保存目录
            config_name: 配置名称
            model_size: 模型大小
            batch_size: 批量大小 (覆盖配置)
            batch_length: 序列长度 (覆盖配置)
            steps: 训练步数 (覆盖配置)
            checkpoint: 继续训练的 checkpoint 路径
            gpu_devices: GPU 设备列表
            image_channels: 图像通道数 (3=RGB, 4=RGBD, 9=3帧堆叠, 12=4帧堆叠)
            temporal_mode: 数据加载时序模式 ("auto", "single", "frame_stack")
            stack_size: 帧堆叠数量
            use_rgbd: 是否使用 RGBD 融合 (RGB + Depth = 4 通道)
            use_velocity: 是否使用速度作为额外输入
            use_obstacle: 是否使用障碍物距离向量 (左/中/右 3 通道)
        """
        self.image_channels = image_channels
        self.temporal_mode = temporal_mode
        self.stack_size = stack_size
        self.use_rgbd = use_rgbd
        self.use_velocity = use_velocity
        self.use_obstacle = use_obstacle
        
        # 如果启用 RGBD，强制设置图像通道为 4
        if use_rgbd:
            self.image_channels = 4
        
        self.data_dir = pathlib.Path(data_dir)
        self.logdir = elements.Path(logdir)
        self.checkpoint_path = checkpoint
        self.save_every_steps = save_every_steps
        
        # 加载 DreamerV3 默认配置
        configs_path = DREAMERV3_PATH / 'dreamerv3' / 'configs.yaml'
        with open(configs_path) as f:
            dreamer_configs = yaml.YAML(typ='safe').load(f)
        
        # 从默认配置开始
        self.config = elements.Config(dreamer_configs['defaults'])
        
        # 应用 Jackal 配置
        jackal_config = JACKAL_CONFIGS.get(config_name, JACKAL_CONFIGS['jackal'])
        self.config = self._deep_update(self.config, jackal_config)
        
        # 应用模型大小配置
        size_config = MODEL_SIZE_CONFIGS.get(model_size, MODEL_SIZE_CONFIGS['50m'])
        self.config = self._deep_update(self.config, size_config)
        
        # 覆盖参数
        overrides = {}
        if batch_size is not None:
            overrides['batch_size'] = batch_size
        if batch_length is not None:
            overrides['batch_length'] = batch_length
        if steps is not None:
            overrides['run'] = {'steps': steps}
        
        if overrides:
            self.config = self._deep_update(self.config, overrides)
        
        # 设置 logdir
        self.config = self.config.update(logdir=str(self.logdir))
        
        # 设置 GPU 设备
        # 注意: 当设置 CUDA_VISIBLE_DEVICES 后，JAX 会将可见的 GPU 重新编号为 0 到 N-1
        # 所以不管用户传入什么 GPU ID (如 [4,5,6,7])，对 JAX 来说都是 [0,1,2,3]
        if gpu_devices is not None:
            num_gpus = len(gpu_devices)
            jax_devices = list(range(num_gpus))  # [0, 1, 2, ...] 始终从 0 开始
            
            if num_gpus > 1:
                # 使用所有 GPU 进行训练，batch_size 需要能被 GPU 数量整除
                self.config = self.config.update(jax={
                    'policy_devices': [0],
                    'train_devices': jax_devices,
                })
            else:
                self.config = self.config.update(jax={
                    'policy_devices': jax_devices,
                    'train_devices': jax_devices,
                })
        
        # 定义观测和动作空间
        # 图像通道数可配置：
        #   - 3 通道: 单帧 RGB
        #   - 9 通道: 3 帧堆叠 (用于动态障碍物感知)
        #   - 12 通道: 4 帧堆叠 (更强的时序感知)
        # 
        # DreamerV3 对图像通道数没有限制，只需要保证训练和推理时一致
        self.obs_space = {
            'image': elements.Space(np.uint8, (64, 64, self.image_channels)),
            'goal_vector': elements.Space(np.float32, (2,), -1.0, 1.0),
            'goal_distance': elements.Space(np.float32, (1,), 0.0, 1.0),
            'reward': elements.Space(np.float32),
            'is_first': elements.Space(bool),
            'is_last': elements.Space(bool),
            'is_terminal': elements.Space(bool),
        }
        
        # 可选：添加速度输入
        if self.use_velocity:
            self.obs_space['velocity'] = elements.Space(np.float32, (2,), -1.0, 1.0)
        
        # 可选：添加障碍物距离向量 (左/中/右)
        if self.use_obstacle:
            # 归一化到 [0, 1]，0 表示最近，1 表示最远
            self.obs_space['obstacle'] = elements.Space(np.float32, (3,), 0.0, 1.0)
        
        print(f"观测空间配置:")
        print(f"  图像: (64, 64, {self.image_channels})")
        print(f"  速度输入: {'启用' if self.use_velocity else '禁用'}")
        print(f"  障碍物输入: {'启用' if self.use_obstacle else '禁用'}")
        if self.use_rgbd:
            print(f"  模式: RGBD (RGB + Depth)")
        else:
            print(f"  时序模式: {self.temporal_mode}")
            if self.image_channels > 3:
                print(f"  帧堆叠: {self.image_channels // 3} 帧")
        
        self.act_space = {
            'action': elements.Space(np.float32, (2,), -1.0, 1.0),
        }
        
        # 组件（延迟初始化）
        self.agent = None
        self.replay = None
        self.logger = None
        self.episodes = None
    
    def _fix_checkpoint_keys(self, checkpoint_dir: Path):
        """
        修复 checkpoint 中优化器状态键名不一致的问题
        
        问题描述：某些版本的 ninjax 会将优化器状态中的键名下划线移除
        例如：goal_distance -> goaldistance
        
        此方法会在保存 checkpoint 后自动检查并修复
        """
        import pickle
        import re
        
        # 找到最新的 checkpoint
        ckpt_dir = checkpoint_dir / 'ckpt'
        if not ckpt_dir.exists():
            return
        
        latest_file = ckpt_dir / 'latest'
        if not latest_file.exists():
            return
        
        latest = latest_file.read_text().strip()
        agent_file = ckpt_dir / latest / 'agent.pkl'
        
        if not agent_file.exists():
            return
        
        # 读取 checkpoint
        with open(agent_file, 'rb') as f:
            data = pickle.load(f)
        
        if 'params' not in data:
            return
        
        params = data['params']
        
        # 检查是否需要修复
        needs_fix = False
        for key in params.keys():
            if 'goalvector' in key or 'goaldistance' in key:
                needs_fix = True
                break
        
        if not needs_fix:
            return
        
        # 修复键名
        def normalize_key(key: str) -> str:
            key = re.sub(r'goaldistance', 'goal_distance', key)
            key = re.sub(r'goalvector', 'goal_vector', key)
            return key
        
        new_params = {}
        fixed_count = 0
        for key, value in params.items():
            new_key = normalize_key(key)
            if new_key != key:
                fixed_count += 1
            new_params[new_key] = value
        
        if fixed_count > 0:
            data['params'] = new_params
            with open(agent_file, 'wb') as f:
                pickle.dump(data, f)
            print(f"  [自动修复] 修正了 {fixed_count} 个优化器状态键名")
    
    def _deep_update(self, config, updates):
        """深度更新配置"""
        if isinstance(updates, dict):
            for key, value in updates.items():
                if isinstance(value, dict) and hasattr(config, key):
                    current = getattr(config, key, {})
                    if isinstance(current, dict):
                        merged = {**current, **value}
                        config = config.update(**{key: merged})
                    else:
                        config = config.update(**{key: value})
                else:
                    config = config.update(**{key: value})
        return config
    
    def setup(self):
        """初始化训练组件"""
        print("\n" + "="*60)
        print("初始化 DreamerV3 离线训练器")
        print("="*60)
        
        # 创建日志目录
        self.logdir.mkdir()
        
        # 保存配置（包含图像通道数等元信息）
        self.config.save(self.logdir / 'config.yaml')
        
        # 额外保存训练元信息（供推理时读取）
        import json
        train_meta = {
            'image_channels': self.image_channels,
            'use_rgbd': self.use_rgbd,
            'temporal_mode': self.temporal_mode,
            'stack_size': self.stack_size,
            'use_velocity': self.use_velocity,
            'use_obstacle': self.use_obstacle,
        }
        meta_file = self.logdir / 'train_meta.json'
        with open(str(meta_file), 'w') as f:
            json.dump(train_meta, f, indent=2)
        print(f"  训练元信息已保存: {meta_file}")
        
        # 加载数据（支持单帧、多帧和 RGBD 模式）
        print("\n[1/4] 加载离线数据...")
        self.episodes, data_info = load_offline_data(
            str(self.data_dir),
            temporal_mode=self.temporal_mode,
            stack_size=self.stack_size,
            use_rgbd=self.use_rgbd,
        )
        
        if not self.episodes:
            raise ValueError("没有可用的训练数据")
        
        # 验证图像通道数匹配
        actual_channels = self.episodes[0]['image'].shape[-1]
        if actual_channels != self.image_channels:
            print(f"  警告: 数据通道数 ({actual_channels}) 与配置 ({self.image_channels}) 不匹配")
            print(f"  自动调整为数据通道数: {actual_channels}")
            self.image_channels = actual_channels
            # 更新观测空间
            self.obs_space['image'] = elements.Space(np.uint8, (64, 64, actual_channels))
        
        stats = get_data_stats(self.episodes)
        print(f"  回合数: {stats['num_episodes']}")
        print(f"  总步数: {stats['total_steps']}")
        print(f"  平均奖励: {stats['avg_reward']:.2f}")
        print(f"  成功率: {stats['success_rate']*100:.1f}%")
        print(f"  图像形状: {data_info['image_shape']}")
        
        # 创建 Agent
        print("\n[2/4] 创建 Agent...")
        self.agent = self._make_agent()
        
        # 创建 Replay Buffer
        print("\n[3/4] 创建 Replay Buffer...")
        self.replay = self._make_replay()
        
        # 填充 Replay Buffer
        print("\n[4/4] 填充 Replay Buffer...")
        self._fill_replay()
        
        # 创建 Logger
        self.logger = self._make_logger()
        
        print("\n" + "="*60)
        print("初始化完成！")
        print(f"  Replay 大小: {len(self.replay)}")
        print(f"  Batch 大小: {self.config.batch_size}")
        print(f"  序列长度: {self.config.batch_length}")
        print("="*60)
    
    def _make_agent(self):
        """创建 DreamerV3 Agent"""
        from dreamerv3.agent import Agent
        
        return Agent(self.obs_space, self.act_space, elements.Config(
            **self.config.agent,
            logdir=str(self.logdir),
            seed=self.config.seed,
            jax=self.config.jax,
            batch_size=self.config.batch_size,
            batch_length=self.config.batch_length,
            replay_context=self.config.replay_context,
            report_length=self.config.report_length,
            replica=0,
            replicas=1,
        ))
    
    def _make_replay(self):
        """创建 Replay Buffer"""
        length = self.config.batch_length + self.config.replay_context
        capacity = int(self.config.replay.size)
        
        return embodied.replay.Replay(
            length=length,
            capacity=capacity,
            directory=self.logdir / 'replay',
            chunksize=self.config.replay.chunksize,
            online=False,
        )
    
    def _make_logger(self):
        """创建 Logger"""
        step = elements.Counter()
        outputs = []
        outputs.append(elements.logger.TerminalOutput(
            self.config.logger.filter, 'Agent'))
        
        for output in self.config.logger.outputs:
            if output == 'jsonl':
                outputs.append(elements.logger.JSONLOutput(
                    str(self.logdir), 'metrics.jsonl'))
            elif output == 'tensorboard':
                outputs.append(elements.logger.TensorBoardOutput(
                    str(self.logdir), self.config.logger.fps))
            elif output == 'scope':
                outputs.append(elements.logger.ScopeOutput(self.logdir))
        
        return elements.Logger(step, outputs, multiplier=1)
    
    def _fill_replay(self):
        """将数据填充到 Replay Buffer"""
        total_steps = 0
        
        for ep_idx, episode in enumerate(self.episodes):
            n_steps = len(episode['reward'])
            
            for t in range(n_steps):
                # 处理 goal_distance 形状兼容性
                # 旧数据: (N, 1), 新数据: (N, 1, 1) -> 统一转为 (1,)
                goal_dist = episode['goal_distance'][t]
                goal_dist = np.asarray(goal_dist).flatten()[:1]  # 确保形状为 (1,)
                
                step = {
                    'image': episode['image'][t],
                    'action': episode['action'][t],
                    'reward': float(episode['reward'][t]),  # 确保是标量
                    'goal_vector': episode['goal_vector'][t],
                    'goal_distance': goal_dist,
                    'is_first': bool(episode['is_first'][t]),
                    'is_last': bool(episode['is_last'][t]),
                    'is_terminal': bool(episode['is_terminal'][t]),
                }
                
                # 可选：添加速度输入
                if self.use_velocity:
                    if 'velocity' in episode:
                        step['velocity'] = episode['velocity'][t]
                    else:
                        # 数据中没有 velocity，使用零值
                        step['velocity'] = np.zeros(2, dtype=np.float32)
                
                # 可选：添加障碍物距离向量 (左/中/右)
                if self.use_obstacle:
                    if 'obstacle' in episode:
                        step['obstacle'] = episode['obstacle'][t]
                    else:
                        # 数据中没有合并的 obstacle，使用默认值 (最大距离)
                        step['obstacle'] = np.ones(3, dtype=np.float32)
                
                # 注意：depth 暂时禁用，避免 DreamerV3 report 函数的多图像 bug
                # 未来可以考虑将 depth 融合到 image 中（如 RGBD 拼接）
                
                self.replay.add(step, worker=ep_idx % 16)
                total_steps += 1
            
            if (ep_idx + 1) % 20 == 0:
                print(f"  已加载 {ep_idx + 1}/{len(self.episodes)} 回合")
        
        print(f"  总计加载 {total_steps} 步")
    
    def _make_stream(self, mode='train'):
        """创建数据流"""
        fn = bind(self.replay.sample, self.config.batch_size, mode)
        stream = embodied.streams.Stateless(fn)
        
        length = (self.config.batch_length if mode == 'train' 
                  else self.config.report_length)
        consec = (self.config.consec_train if mode == 'train'
                  else self.config.consec_report)
        
        stream = embodied.streams.Consec(
            stream,
            length=length,
            consec=consec,
            prefix=self.config.replay_context,
            strict=(mode == 'train'),
            contiguous=True,
        )
        return stream

    def _sanitize_video_metrics(self, metrics: Dict[str, Any]) -> Dict[str, Any]:
        result = {}
        for key, value in metrics.items():
            try:
                shape = getattr(value, 'shape', None)
                if isinstance(shape, tuple) and len(shape) >= 4 and shape[-1] == 4:
                    value = value[..., :3]
            except Exception:
                pass
            result[key] = value
        return result

    def _sanitize_scalar_metrics(self, metrics: Dict[str, Any]) -> Dict[str, Any]:
        result = {}
        for key, value in metrics.items():
            if isinstance(value, bool):
                result[key] = value
                continue
            if isinstance(value, (int, float, np.number)):
                v = float(value)
                if math.isnan(v) or math.isinf(v):
                    continue
                result[key] = v
                continue
            result[key] = value
        return result
    
    def train(self):
        """执行训练"""
        if self.agent is None:
            self.setup()
        
        # 检查数据是否足够
        min_steps = self.config.batch_size * self.config.batch_length
        if len(self.replay) < min_steps:
            raise ValueError(
                f"数据不足: 需要至少 {min_steps} 步, 只有 {len(self.replay)} 步"
            )
        
        # 创建数据流
        stream_train = iter(self.agent.stream(self._make_stream('train')))
        stream_report = iter(self.agent.stream(self._make_stream('report')))
        
        # 训练状态
        step = self.logger.step
        batch_steps = self.config.batch_size * self.config.batch_length
        
        should_log = embodied.LocalClock(self.config.run.log_every)
        should_report = embodied.LocalClock(self.config.run.report_every)
        should_save = None
        if self.save_every_steps is None:
            should_save = embodied.LocalClock(self.config.run.save_every)
        last_save_step = int(step)
        
        train_agg = elements.Agg()
        train_fps = elements.FPS()
        usage = elements.Usage(**self.config.run.usage)
        
        carry_train = [self.agent.init_train(self.config.batch_size)]
        carry_report = self.agent.init_report(self.config.batch_size)
        
        # Checkpoint
        # keep: 保留的 checkpoint 数量
        # 设置为 None 或很大的数表示保留所有 checkpoint
        if self.save_every_steps is not None:
            total_steps = int(self.config.run.steps)
            estimated_saves = total_steps // self.save_every_steps + 1
            keep_checkpoints = estimated_saves + 5  # 保留所有 checkpoint，额外留 5 个余量
        else:
            keep_checkpoints = 100  # 默认保留足够多
        
        cp = elements.Checkpoint(self.logdir / 'ckpt', keep=keep_checkpoints)
        cp.step = step
        cp.agent = self.agent
        cp_best = elements.Checkpoint(self.logdir / 'ckpt_best', keep=3)  # 保留 3 个最佳
        cp_best.step = step
        cp_best.agent = self.agent
        best_ret = float('-inf')
        print(f"  Checkpoint 保留数量: {keep_checkpoints}")
        
        # 加载 checkpoint
        if self.checkpoint_path:
            print(f"\n从 checkpoint 恢复: {self.checkpoint_path}")
            elements.checkpoint.load(
                self.checkpoint_path, 
                dict(agent=self.agent.load)
            )
        cp.load_or_save()
        
        # 训练循环
        total_steps = int(self.config.run.steps)
        print("\n" + "="*60)
        print("开始训练")
        print(f"  总步数: {total_steps}")
        print(f"  当前步数: {int(step)}")
        print("="*60 + "\n")
        
        try:
            while step < total_steps:
                # 训练一步
                with elements.timer.section('stream_next'):
                    batch = next(stream_train)
                
                carry_train[0], outs, mets = self.agent.train(carry_train[0], batch)
                train_fps.step(batch_steps)
                step.increment(batch_steps)
                
                if 'replay' in outs:
                    self.replay.update(outs['replay'])
                
                train_agg.add(mets, prefix='train')
                
                # Report
                if should_report(step):
                    agg = elements.Agg()
                    for _ in range(self.config.consec_report * 
                                   self.config.run.report_batches):
                        carry_report, mets = self.agent.report(
                            carry_report, next(stream_report))
                        agg.add(mets)
                    report_metrics = agg.result()
                    report_metrics = self._sanitize_video_metrics(report_metrics)
                    report_metrics = self._sanitize_scalar_metrics(report_metrics)
                    self.logger.add(report_metrics, prefix='report')
                    if 'ret' in report_metrics:
                        current_ret = float(report_metrics['ret'])
                        if current_ret > best_ret:
                            best_ret = current_ret
                            cp_best.save()
                            print(f"[Step {int(step):,}] Best checkpoint 已保存 (ret={best_ret:.6f})")
                
                # Log
                if should_log(step):
                    self.logger.add(self._sanitize_scalar_metrics(train_agg.result()))
                    self.logger.add(self._sanitize_scalar_metrics(self.replay.stats()), prefix='replay')
                    self.logger.add(self._sanitize_scalar_metrics(usage.stats()), prefix='usage')
                    self.logger.add(self._sanitize_scalar_metrics({'fps/train': train_fps.result()}))
                    self.logger.add(self._sanitize_scalar_metrics({'timer': elements.timer.stats()['summary']}))
                    self.logger.write()
                
                # Save
                if self.save_every_steps is not None:
                    if int(step) - last_save_step >= self.save_every_steps:
                        cp.save()
                        last_save_step = int(step)
                        print(f"[Step {int(step):,}] Checkpoint 已保存")
                elif should_save(step):
                    cp.save()
                    print(f"[Step {int(step):,}] Checkpoint 已保存")
        
        except KeyboardInterrupt:
            print("\n训练被中断")
        
        finally:
            # 最终保存
            cp.save()
            self.logger.close()
        
        print("\n" + "="*60)
        print("训练完成！")
        print(f"  最终步数: {int(step):,}")
        print(f"  Checkpoint: {self.logdir / 'ckpt'}")
        print("="*60)
        
        return str(self.logdir / 'ckpt')
