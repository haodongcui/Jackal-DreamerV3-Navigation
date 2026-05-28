#!/usr/bin/env python3
"""
JAX 推理服务器

通过 ZeroMQ 接收观测，执行 DreamerV3 推理，返回动作。
运行在 Python 3.11 环境。
"""

import os
import sys
import time
import argparse
from pathlib import Path

import numpy as np
import zmq

# 添加项目路径
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from shared.protocol import (
    ObservationMessage, ActionMessage, ControlMessage,
    MSG_OBSERVATION, MSG_ACTION, MSG_CONTROL,
    pack_message, unpack_message
)
from shared.config import SharedConfig, load_shared_config

from jax_inference.model_loader import DreamerModelLoader
from jax_inference.dreamer_policy import DreamerPolicy


class InferenceServer:
    """
    JAX 推理服务器
    
    接收 ROS2 桥接进程的观测，执行模型推理，返回动作。
    支持暂停/恢复控制。
    """
    
    def __init__(
        self,
        config: SharedConfig,
        checkpoint: str = None,
        image_channels: int = None,
        print_every: int = 10,
    ):
        """
        初始化推理服务器
        
        Args:
            config: 共享配置
            checkpoint: Checkpoint 路径
        """
        self.config = config
        
        # 模型加载器
        self.model_loader = DreamerModelLoader(
            checkpoint_path=checkpoint,
            gpu_mem_fraction=config.inference.gpu_mem_fraction,
            image_channels_override=image_channels,
            strict_load=True,
        )
        
        # 策略
        self.policy = None
        
        # ZeroMQ
        self.zmq_context = zmq.Context()
        self._zmq_initialized = False
        
        # 统计
        self.total_inferences = 0
        self.total_inference_time = 0.0
        
        # 暂停控制
        self._paused = getattr(config.inference, 'start_paused', True)
        self._running = True

        try:
            self.print_every = max(1, int(print_every))
        except Exception:
            self.print_every = 10
        self._last_print_step = -1
        
        # 立即设置信号处理器（避免在模型加载期间收到信号导致进程终止）
        self._setup_early_signal_handlers()
    
    def _setup_early_signal_handlers(self):
        """设置信号处理器"""
        import signal
        
        def toggle_pause(signum, frame):
            self._paused = not self._paused
            if self._paused:
                print(f"\n\n{'='*40}")
                print(f"  [已暂停] 小车停止移动")
                print(f"  按空格或p恢复推理")
                print(f"{'='*40}\n")
            else:
                print(f"\n\n{'='*40}")
                print(f"  [恢复推理] 小车即将移动!")
                print(f"{'='*40}\n")
        
        def reset_episode(signum, frame):
            if self.policy:
                self.policy.reset()
                print(f"\n[回合已重置]\n")
            else:
                print(f"\n[模型尚未加载，无法重置]")
        
        signal.signal(signal.SIGUSR1, toggle_pause)
        signal.signal(signal.SIGUSR2, reset_episode)
        # 忽略常见的终止信号，让 Ctrl+C 正常工作
        # signal.signal(signal.SIGTERM, signal.SIG_IGN)  # 不要忽略 SIGTERM
    
    def initialize(self) -> bool:
        """初始化服务器"""
        print("="*50)
        print("  JAX 推理服务器")
        print("="*50)
        
        # 初始化模型
        print("\n初始化 DreamerV3 模型...")
        if not self.model_loader.initialize():
            print("❌ 模型初始化失败")
            return False
        
        # 创建策略（根据模型自动选择通道数）
        # 注意：DreamerV3 通过 RSSM 世界模型处理时序，不需要显式帧堆叠
        image_channels = getattr(self.model_loader, 'image_channels', 4)
        use_velocity = getattr(self.model_loader, 'use_velocity', False)
        use_obstacle = getattr(self.model_loader, 'use_obstacle', False)
        
        # 动作平滑参数（从配置或默认值）
        smooth_alpha = getattr(self.config.inference, 'smooth_alpha', 0.3)
        max_linear_acc = getattr(self.config.inference, 'max_linear_acc', 0.5)
        max_angular_acc = getattr(self.config.inference, 'max_angular_acc', 1.0)
        enable_smoothing = getattr(self.config.inference, 'enable_smoothing', True)
        
        self.policy = DreamerPolicy(
            agent=self.model_loader.get_agent(),
            max_linear_vel=self.config.robot.max_linear_vel,
            max_angular_vel=self.config.robot.max_angular_vel,
            deterministic=self.config.inference.deterministic,
            image_channels=image_channels,
            use_velocity=use_velocity,
            use_obstacle=use_obstacle,
            smooth_alpha=smooth_alpha,
            max_linear_acc=max_linear_acc,
            max_angular_acc=max_angular_acc,
            enable_smoothing=enable_smoothing,
        )
        
        # 保存 use_velocity 供 process_observation 使用
        self.use_velocity = use_velocity
        self.use_obstacle = use_obstacle
        
        print("✓ 策略初始化完成")
        
        # 预热推理（触发 JIT 编译）
        self.policy.warmup()

        return True
    
    def init_zmq(self):
        """初始化 ZeroMQ 连接"""
        if self._zmq_initialized:
            return
        
        zmq_cfg = self.config.zmq
        
        # 观测接收 (PULL)
        self.obs_socket = self.zmq_context.socket(zmq.PULL)
        self.obs_socket.connect(f"tcp://{zmq_cfg.host}:{zmq_cfg.obs_port}")
        self.obs_socket.setsockopt(zmq.RCVTIMEO, zmq_cfg.timeout_ms)
        
        # 动作发送 (PUSH)
        self.action_socket = self.zmq_context.socket(zmq.PUSH)
        self.action_socket.connect(f"tcp://{zmq_cfg.host}:{zmq_cfg.action_port}")
        
        # 控制通道 (SUB)
        self.control_sub = self.zmq_context.socket(zmq.SUB)
        self.control_sub.connect(f"tcp://{zmq_cfg.host}:{zmq_cfg.control_port}")
        self.control_sub.setsockopt_string(zmq.SUBSCRIBE, "")
        self.control_sub.setsockopt(zmq.RCVTIMEO, 100)  # 短超时
        
        self._zmq_initialized = True
        print(f"\nZeroMQ 连接完成:")
        print(f"  观测端口: {zmq_cfg.obs_port}")
        print(f"  动作端口: {zmq_cfg.action_port}")
        print(f"  控制端口: {zmq_cfg.control_port}")
    
    def receive_observation(self) -> ObservationMessage:
        """接收观测"""
        try:
            data = self.obs_socket.recv()
            return unpack_message(data)
        except zmq.Again:
            return None
    
    def send_action(self, action: ActionMessage):
        """发送动作"""
        data = pack_message(MSG_ACTION, action.to_bytes())
        self.action_socket.send(data)
    
    def process_observation(self, obs: ObservationMessage) -> ActionMessage:
        """处理观测，返回动作"""
        try:
            # 计算归一化速度（仅当模型需要时）
            velocity = None
            if self.use_velocity and hasattr(obs, 'velocity') and obs.velocity is not None:
                # obs.velocity 是原始速度 [m/s, rad/s]，需要归一化
                velocity = np.array([
                    obs.velocity[0] / self.config.robot.max_linear_vel,
                    obs.velocity[1] / self.config.robot.max_angular_vel
                ], dtype=np.float32)
                velocity = np.clip(velocity, -1.0, 1.0)

            obstacle = None
            if self.use_obstacle:
                obstacle_vec = None
                if hasattr(obs, 'extra') and isinstance(obs.extra, dict):
                    obstacle_vec = obs.extra.get('obstacle', None)
                if obstacle_vec is None:
                    dist = float(getattr(obs, 'min_obstacle_distance', 10.0))
                    obstacle_vec = np.array([dist, dist, dist], dtype=np.float32)
                obstacle_vec = np.asarray(obstacle_vec, dtype=np.float32).reshape(3,)
                obstacle = np.clip(obstacle_vec / 10.0, 0.0, 1.0)
            
            # 执行推理（使用 RGBD 输入 + 可选的 velocity）
            linear_vel, angular_vel, inference_time, debug_info = self.policy.infer(
                rgb_image=obs.rgb_image,
                depth_image=obs.depth_image,
                goal_vector=obs.goal_vector,
                goal_distance=obs.goal_distance,
                velocity=velocity,
                obstacle=obstacle,
                is_first=obs.is_first
            )
            
            # 更新统计
            self.total_inferences += 1
            self.total_inference_time += inference_time
            
            # 构建动作消息
            return ActionMessage(
                timestamp=time.time(),
                linear_vel=linear_vel,
                angular_vel=angular_vel,
                raw_action=(debug_info.get('raw_action') if isinstance(debug_info, dict) else None),
                pre_smooth_action=(debug_info.get('pre_smooth_action') if isinstance(debug_info, dict) else None),
                acc_limited_action=(debug_info.get('acc_limited_action') if isinstance(debug_info, dict) else None),
                smoothed_action=(debug_info.get('smoothed_action') if isinstance(debug_info, dict) else None),
                smooth_dt=(debug_info.get('smooth_dt', 0.0) if isinstance(debug_info, dict) else 0.0),
                smooth_alpha=(debug_info.get('smooth_alpha', 0.0) if isinstance(debug_info, dict) else 0.0),
                max_linear_acc=(debug_info.get('max_linear_acc', 0.0) if isinstance(debug_info, dict) else 0.0),
                max_angular_acc=(debug_info.get('max_angular_acc', 0.0) if isinstance(debug_info, dict) else 0.0),
                inference_time_ms=inference_time
            )
        except Exception as e:
            print(f"\n[错误] 推理失败: {e}")
            import traceback
            traceback.print_exc()
            # 返回停止动作
            return ActionMessage(
                timestamp=time.time(),
                linear_vel=0.0,
                angular_vel=0.0,
                inference_time_ms=0.0
            )
    
    def print_controls(self):
        """打印控制说明"""
        print("\n" + "="*50)
        print("  ✓ 系统就绪")
        print("="*50)
        print("")
        print("  控制键 (在 launch_deploy.sh 终端):")
        print("    空格 / p  - 暂停/恢复推理")
        print("    r         - 重置回合")
        print("    q         - 退出")
        print("")
        print("  或使用信号控制:")
        print(f"    kill -SIGUSR1 {os.getpid()}  - 暂停/恢复")
        print(f"    kill -SIGUSR2 {os.getpid()}  - 重置回合")
        print("="*50)
    
    def setup_signal_handlers(self):
        """信号处理器已在 __init__ 中设置，此方法保留兼容性"""
        pass  # 信号处理器已在 _setup_early_signal_handlers 中统一设置
    
    def run(self):
        """运行推理循环"""
        print("\n开始推理循环...")
        print("等待 ROS2 桥接进程连接...")
        
        # 设置信号处理器
        self.setup_signal_handlers()
        
        # 打印控制说明
        self.print_controls()
        
        if self._paused:
            print(f"\n[初始状态: 暂停] 按 空格 或 p 开始推理\n")
        
        try:
            obs_count = 0
            timeout_count = 0
            while self._running:
                # 接收观测
                obs = self.receive_observation()
                
                if obs is None:
                    # 超时，继续等待
                    timeout_count += 1
                    if timeout_count % 10 == 0:
                        print(f"\r[等待观测...] 超时 {timeout_count} 次   ", end='', flush=True)
                    continue
                
                timeout_count = 0  # 收到观测，重置超时计数
                obs_count += 1
                
                # 检查回合重置
                if obs.is_first:
                    self.policy.reset()
                    print(f"\n[新回合开始]")
                
                # 如果暂停，发送零动作（静默）
                if self._paused:
                    action = ActionMessage(
                        timestamp=time.time(),
                        linear_vel=0.0,
                        angular_vel=0.0,
                        inference_time_ms=0.0
                    )
                    self.send_action(action)
                    continue
                
                # 处理观测（运行中状态）
                action = self.process_observation(obs)
                
                # 计算目标距离（obs.goal_distance 是归一化值 [0,1]，乘以 10 得到米）
                goal_dist_meters = obs.goal_distance * 10.0
                goal_angle = np.arctan2(obs.goal_vector[1], obs.goal_vector[0]) * 180 / np.pi
                
                # 到达目标检测（距离 < 0.3m 且目标可见时自动暂停）
                if goal_dist_meters < 0.3 and obs.target_detected:
                    print(f"\n\n{'='*50}")
                    print(f"  🎯 到达目标！距离: {goal_dist_meters:.2f}m")
                    print(f"  自动暂停，按 空格/p 继续")
                    print(f"{'='*50}\n")
                    self._paused = True
                    # 发送零动作停止机器人
                    action = ActionMessage(
                        timestamp=time.time(),
                        linear_vel=0.0,
                        angular_vel=0.0,
                        inference_time_ms=0.0
                    )
                    self.send_action(action)
                    continue
                
                # 发送动作
                self.send_action(action)

                extra = obs.extra if hasattr(obs, 'extra') and isinstance(obs.extra, dict) else {}
                step = int(getattr(self.policy, 'step_count', obs.episode_step))
                force_print = False

                try:
                    target_visible = bool(getattr(obs, 'target_detected', False))
                except Exception:
                    try:
                        target_visible = bool(extra.get('target_detected', False))
                    except Exception:
                        target_visible = False

                try:
                    if obs.is_first:
                        force_print = True
                except Exception:
                    pass

                try:
                    if bool(extra.get('target_reached', False)) or bool(extra.get('target_switched', False)) or bool(extra.get('task_completed', False)):
                        force_print = True
                except Exception:
                    pass

                try:
                    if bool(getattr(obs, 'collision_risk', False)):
                        force_print = True
                except Exception:
                    pass

                if force_print or (step % self.print_every == 0 and step != self._last_print_step):
                    self._last_print_step = step

                    reward = extra.get('reward', None)
                    obs_dist = extra.get('obstacle_distance', None)
                    target_index = extra.get('target_index', None)
                    num_targets = extra.get('num_targets', None)
                    target_id = extra.get('target_id', None)
                    targets_reached = extra.get('targets_reached', None)
                    is_estimate = extra.get('is_estimate', None)

                    est_str = "" if not is_estimate else " (est)"

                    parts = []
                    parts.append(f"步数:{step:4d}")
                    parts.append(f"目标距:{goal_dist_meters:5.2f}m{est_str}")
                    parts.append(f"方向:{goal_angle:+6.1f}°")
                    parts.append(f"动作:[{action.linear_vel:+.3f},{action.angular_vel:+.3f}]")

                    if reward is not None:
                        try:
                            parts.append(f"R:{float(reward):+.3f}")
                        except Exception:
                            pass
                    if obs_dist is not None:
                        try:
                            parts.append(f"障碍:{float(obs_dist):.2f}m")
                        except Exception:
                            pass

                    if target_index is not None and num_targets is not None:
                        try:
                            ti = int(target_index) + 1
                            nt = int(num_targets)
                            vis = "●" if target_visible else "○"
                            if target_id is not None:
                                parts.append(f"目标:{vis}{ti}/{nt}(ID:{int(target_id)})")
                            else:
                                parts.append(f"目标:{vis}{ti}/{nt}")
                        except Exception:
                            pass
                    if targets_reached is not None:
                        try:
                            parts.append(f"已达:{int(targets_reached)}")
                        except Exception:
                            pass

                    prefix = ""
                    if bool(extra.get('task_completed', False)):
                        prefix = "[完成] "
                    elif bool(extra.get('target_reached', False)):
                        prefix = "[到达] "
                    elif bool(getattr(obs, 'collision_risk', False)):
                        prefix = "[风险] "

                    print(prefix + " | ".join(parts), flush=True)

        except KeyboardInterrupt:
            print("\n\n收到中断信号")
        
        finally:
            self.cleanup()
    
    # ...
    def cleanup(self):
        """清理资源"""
        print("清理资源...")
        
        if self._zmq_initialized:
            self.obs_socket.close()
            self.action_socket.close()
            self.control_sub.close()
            self.zmq_context.term()
        
        # 打印统计
        if self.total_inferences > 0:
            avg_time = self.total_inference_time / self.total_inferences
            print(f"\n统计:")
            print(f"  总推理次数: {self.total_inferences}")
            print(f"  平均推理时间: {avg_time:.2f}ms")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='JAX Inference Server')
    parser.add_argument('--config', type=str, default=None,
                       help='配置文件路径')
    parser.add_argument('--checkpoint', type=str, default=None,
                       help='Checkpoint 文件路径')
    parser.add_argument('--gpu-mem', type=float, default=0.3,
                       help='GPU 内存占用比例')
    parser.add_argument('--image-channels', type=int, default=None,
                       help='图像通道数 (3=RGB, 4=RGBD, 9=3帧RGB, 12=3帧RGBD等)')
    parser.add_argument('--print-every', type=int, default=10,
                       help='终端状态打印频率（每 N 步打印一次）')

    args = parser.parse_args()
    
    # 加载配置
    config = load_shared_config(args.config)
    
    # 覆盖配置
    if args.gpu_mem:
        config.inference.gpu_mem_fraction = args.gpu_mem
    
    if args.image_channels:
        # 更新观测空间配置
        print(f"使用指定的图像通道数: {args.image_channels}")
        # 注意：这里假设 DreamerPolicy 会根据检查点自动适配
        # 如果需要，可以在这里更新配置
    
    # 创建服务器
    server = InferenceServer(
        config,
        checkpoint=args.checkpoint,
        image_channels=args.image_channels,
        print_every=args.print_every,
    )
    
    # 初始化
    if not server.initialize():
        print("❌ 服务器初始化失败")
        return
    
    # 初始化 ZeroMQ
    server.init_zmq()
    
    # 运行
    server.run()


if __name__ == '__main__':
    main()
