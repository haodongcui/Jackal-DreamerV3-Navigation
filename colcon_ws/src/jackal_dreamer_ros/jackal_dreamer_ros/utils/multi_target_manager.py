#!/usr/bin/env python3
"""
多目标导航管理器

管理多目标导航任务中的目标序列、状态跟踪和奖励计算。
支持目标位置的持久化保存和加载。
"""

import numpy as np
import yaml
import os
import time
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Any
from dataclasses import dataclass, field


@dataclass
class TargetState:
    """单个目标的状态"""
    aruco_id: int                     # ArUco 标记 ID
    reached: bool = False             # 是否已到达
    reach_step: int = -1              # 到达时的步数
    reach_time: float = -1.0          # 到达时的时间
    min_distance: float = float('inf')  # 历史最小距离
    
    # 位置记忆（用于目标不可见时的导航）
    global_position: Optional[np.ndarray] = None  # 全局坐标 [x, y]
    last_seen_step: int = -1                      # 上次看到的步数
    position_confidence: float = 0.0              # 位置估计置信度 [0, 1]
    
    # 持久化相关
    position_from_file: bool = False              # 位置是否来自文件（预存）
    position_from_estimate: bool = False          # 位置是否来自估计（非视觉）
    has_visual_observation: bool = False          # 是否至少一次来自真实视觉观测


@dataclass
class TargetRelation:
    """
    两个目标之间的相对关系
    
    存储的是相对于"到达起点目标时机器人朝向"的角度和距离，
    这样即使 odom 坐标系原点变化，只要到达起点目标后朝向类似，
    就能正确估计下一个目标的方向。
    """
    from_id: int                      # 起点目标 ID
    to_id: int                        # 终点目标 ID
    distance: float                   # 直线距离 (m)
    angle_from_arrival: float         # 相对于到达方向的角度 (rad)，正值=左转
    last_updated: str = ""            # 最后更新时间
    confidence: float = 0.5           # 置信度 [0, 1]
    sample_count: int = 1             # 采样次数（用于加权平均）


@dataclass
class MultiTargetState:
    """多目标任务状态"""
    targets: List[TargetState] = field(default_factory=list)
    current_index: int = 0            # 当前目标索引
    total_steps: int = 0              # 总步数
    start_time: float = 0.0           # 任务开始时间
    completed: bool = False           # 是否全部完成


class MultiTargetManager:
    """
    多目标导航管理器
    
    功能：
    1. 管理目标序列和当前活跃目标
    2. 判断目标到达并自动切换
    3. 计算多目标奖励
    4. 跟踪任务进度
    5. 【新增】目标位置的持久化保存和加载
    """
    
    def __init__(
        self,
        target_aruco_ids: List[int],
        goal_threshold: float = 0.5,
        loop_targets: bool = False,
        max_steps_per_target: int = 200,
        positions_file: Optional[str] = None,
        auto_save_positions: bool = True,
    ):
        """
        初始化多目标管理器
        
        Args:
            target_aruco_ids: ArUco 标记 ID 列表，按访问顺序
            goal_threshold: 到达目标的距离阈值 (m)
            loop_targets: 是否循环访问目标
            max_steps_per_target: 每个目标的最大步数
            positions_file: 目标位置持久化文件路径（None则使用默认路径）
            auto_save_positions: 是否在视觉检测到目标时自动保存位置
        """
        self.target_aruco_ids = list(target_aruco_ids)
        self.goal_threshold = goal_threshold
        self.loop_targets = loop_targets
        self.max_steps_per_target = max_steps_per_target
        self.auto_save_positions = auto_save_positions
        
        # 持久化文件路径
        if positions_file is None:
            # 默认路径：configs/target_positions.yaml
            project_root = Path(__file__).resolve().parents[5]
            self.positions_file = project_root / "configs" / "target_positions.yaml"
        else:
            self.positions_file = Path(positions_file)
        
        self._state: Optional[MultiTargetState] = None
        self._steps_on_current_target = 0
        self._prev_distance = None

        self._enable_relpos_log = os.environ.get("JACKAL_DREAMER_REL_POS_LOG", "0") == "1"
        self._relpos_log_interval_steps = int(os.environ.get("JACKAL_DREAMER_REL_POS_LOG_INTERVAL", "50"))
        self._relpos_last_log_step = -10**9
        self._relpos_log_interval_sec = float(os.environ.get("JACKAL_DREAMER_REL_POS_LOG_INTERVAL_SEC", "0"))
        self._relpos_last_log_time = 0.0

        self._relpos_relation_update_max_dist = float(
            os.environ.get("JACKAL_DREAMER_REL_POS_RELATION_UPDATE_MAX_DIST", "20.0")
        )

        self._relpos_relation_update_max_samples = int(
            os.environ.get("JACKAL_DREAMER_REL_POS_RELATION_UPDATE_MAX_SAMPLES", "10")
        )
        
        # 缓存的位置数据（从文件加载）
        self._cached_positions: Dict[int, np.ndarray] = {}
        
        # 【v14 新增】目标间相对位置记忆（独立于 odom 坐标系原点）
        self._target_relations: Dict[str, TargetRelation] = {}  # "from_id->to_id" -> relation
        self._arrival_yaw: Optional[float] = None  # 到达当前目标时的机器人朝向
        self._last_robot_yaw: float = 0.0  # 最近的机器人朝向（用于记录到达时朝向）

        self._pending_relation_from_id: Optional[int] = None
        self._pending_relation_to_id: Optional[int] = None
        self._pending_relation_from_position: Optional[np.ndarray] = None
        self._pending_relation_arrival_yaw: Optional[float] = None

        self._relpos_relation_update_confirm_frames = int(
            os.environ.get("JACKAL_DREAMER_REL_POS_RELATION_UPDATE_CONFIRM_FRAMES", "3")
        )
        self._relpos_relation_update_max_dist_range = float(
            os.environ.get("JACKAL_DREAMER_REL_POS_RELATION_UPDATE_MAX_DIST_RANGE", "0.5")
        )
        self._relpos_relation_update_max_heading_range = float(
            os.environ.get("JACKAL_DREAMER_REL_POS_RELATION_UPDATE_MAX_HEADING_RANGE", "0.2")
        )

        self._relpos_relation_update_finalize_max_to_dist = float(
            os.environ.get("JACKAL_DREAMER_REL_POS_RELATION_UPDATE_FINALIZE_MAX_TO_DIST", "4.0")
        )
        self._relpos_relation_update_to_pos_max_age_steps = int(
            os.environ.get("JACKAL_DREAMER_REL_POS_RELATION_UPDATE_TO_POS_MAX_AGE_STEPS", "5")
        )

        self._relpos_prefer_recent_visual_pos_steps = int(
            os.environ.get("JACKAL_DREAMER_REL_POS_PREFER_RECENT_VISUAL_POS_STEPS", "80")
        )

        self._relpos_disable_relation_after_visual = (
            os.environ.get("JACKAL_DREAMER_REL_POS_DISABLE_RELATION_AFTER_VISUAL", "0") == "1"
        )
        self._pending_relation_to_obs: List[Tuple[float, float, np.ndarray]] = []
        
        # 【新增】距离平滑和到达确认机制（v11 增强平滑）
        self._smoothed_distance = None          # 平滑后的距离
        self._max_distance_change = 0.8         # 单步最大距离变化 (m)【0.5→0.8，减少限制触发频率】
        self._distance_smooth_alpha = 0.7       # EMA 平滑系数【0.3→0.7，更快响应】
        self._last_detection_mode = None        # 上一帧的检测模式 ('visual'/'estimate')
        
        # 【新增 v12】里程计一致性检查 - 用于过滤玻璃穿透等深度异常
        self._prev_robot_position = None        # 上一帧机器人位置 [x, y]
        self._prev_goal_direction = None        # 上一帧目标方向（单位向量）
        self._odom_consistency_threshold = 1.5  # 里程计一致性阈值 (m)，超过此值视为异常
        self._consecutive_anomaly_count = 0     # 连续异常帧计数
        self._max_anomaly_bridge_frames = 10    # 最大桥接帧数，超过后强制接受深度测量
        
        # 【新增 v11.1】连续惩罚衰减跟踪（防止累积惩罚过大）
        self._prev_obstacle_distance = None     # 上一帧的障碍物距离
        self._consecutive_penalty_steps = 0     # 连续受惩罚的步数

    def _relpos_print(self, msg: str):
        if not self._enable_relpos_log:
            return

        if self._relpos_log_interval_sec > 0:
            now = time.time()
            if (now - self._relpos_last_log_time) < self._relpos_log_interval_sec:
                return
            self._relpos_last_log_time = now

        if self._state is not None:
            step = int(self._state.total_steps)
            if (step - self._relpos_last_log_step) < self._relpos_log_interval_steps:
                return
            self._relpos_last_log_step = step

        print(msg)
    
    @property
    def num_targets(self) -> int:
        return len(self.target_aruco_ids)
    
    @property
    def current_target_id(self) -> int:
        """当前目标的 ArUco ID"""
        if self._state is None or self._state.completed:
            return -1
        return self.target_aruco_ids[self._state.current_index]
    
    @property
    def current_target_index(self) -> int:
        """当前目标索引 (0-based)"""
        return self._state.current_index if self._state else 0
    
    @property
    def targets_reached(self) -> int:
        """已到达的目标数量"""
        if self._state is None:
            return 0
        return sum(1 for t in self._state.targets if t.reached)
    
    @property
    def is_completed(self) -> bool:
        """是否完成所有目标"""
        return self._state.completed if self._state else False
    
    @property
    def progress(self) -> float:
        """任务进度 [0, 1]"""
        return self.targets_reached / max(1, self.num_targets)
    
    # ============================================================
    # 目标位置持久化方法
    # ============================================================
    
    def load_target_positions(self) -> Dict[int, np.ndarray]:
        """
        从文件加载目标位置
        
        Returns:
            Dict[int, np.ndarray]: ArUco ID -> 全局位置 [x, y]
        """
        positions = {}
        
        if not self.positions_file.exists():
            return positions
        
        try:
            with open(self.positions_file, 'r') as f:
                data = yaml.safe_load(f)
            
            if data and 'targets' in data:
                for aruco_id_str, target_data in data['targets'].items():
                    aruco_id = int(aruco_id_str)
                    if 'position' in target_data:
                        pos = target_data['position']
                        positions[aruco_id] = np.array(pos, dtype=np.float32)
            
            print(f"[MultiTargetManager] 从 {self.positions_file} 加载了 {len(positions)} 个目标位置")
            for aid, pos in positions.items():
                print(f"  ArUco {aid}: [{pos[0]:.2f}, {pos[1]:.2f}]")
                
        except Exception as e:
            print(f"[MultiTargetManager] 加载目标位置失败: {e}")
        
        return positions
    
    def save_target_positions(self, positions: Dict[int, np.ndarray] = None):
        """
        保存目标位置到文件
        
        Args:
            positions: 要保存的位置，None 则保存当前所有已知位置
        """
        if positions is None:
            # 收集当前所有已知位置
            positions = {}
            if self._state:
                for target in self._state.targets:
                    if target.global_position is not None:
                        positions[target.aruco_id] = target.global_position
        
        if not positions:
            return
        
        # 读取现有数据（合并更新）
        existing_data = {'targets': {}, 'meta': {}}
        if self.positions_file.exists():
            try:
                with open(self.positions_file, 'r') as f:
                    existing_data = yaml.safe_load(f) or {'targets': {}, 'meta': {}}
            except Exception:
                pass
        
        # 更新位置
        if 'targets' not in existing_data:
            existing_data['targets'] = {}
        
        for aruco_id, pos in positions.items():
            existing_data['targets'][aruco_id] = {
                'position': [float(pos[0]), float(pos[1])],
                'last_updated': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
        
        # 更新元信息
        existing_data['meta'] = {
            'coordinate_frame': 'odom',
            'auto_update': self.auto_save_positions,
            'last_modified': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        
        # 确保目录存在
        self.positions_file.parent.mkdir(parents=True, exist_ok=True)
        
        # 保存（静默，只在失败时输出）
        try:
            with open(self.positions_file, 'w') as f:
                yaml.dump(existing_data, f, default_flow_style=False, allow_unicode=True)
        except Exception as e:
            print(f"[MultiTargetManager] 保存目标位置失败: {e}")
    
    def save_single_target_position(self, aruco_id: int, position: np.ndarray):
        """
        保存单个目标的位置（增量更新）
        
        Args:
            aruco_id: ArUco ID
            position: 全局位置 [x, y]
        """
        self.save_target_positions({aruco_id: position})
    
    # ============================================================
    # 【v14】目标间相对位置记忆
    # ============================================================
    
    def _get_relation_key(self, from_id: int, to_id: int) -> str:
        """生成相对位置关系的键"""
        return f"{from_id}->{to_id}"
    
    def load_target_relations(self) -> Dict[str, TargetRelation]:
        """
        从文件加载目标间相对位置关系
        
        Returns:
            Dict[str, TargetRelation]: 关系键 -> 相对关系
        """
        relations = {}
        
        if not self.positions_file.exists():
            return relations
        
        try:
            with open(self.positions_file, 'r') as f:
                data = yaml.safe_load(f)
            
            if data and 'relations' in data:
                for key, rel_data in data['relations'].items():
                    relations[key] = TargetRelation(
                        from_id=rel_data['from_id'],
                        to_id=rel_data['to_id'],
                        distance=rel_data['distance'],
                        angle_from_arrival=rel_data['angle_from_arrival'],
                        last_updated=rel_data.get('last_updated', ''),
                        confidence=rel_data.get('confidence', 0.5),
                        sample_count=rel_data.get('sample_count', 1),
                    )
            
            if relations:
                print(f"[MultiTargetManager] 加载了 {len(relations)} 个目标间相对关系")
                for key, rel in relations.items():
                    print(f"  {key}: 距离={rel.distance:.2f}m, 角度={np.degrees(rel.angle_from_arrival):.1f}°")
                
        except Exception as e:
            print(f"[MultiTargetManager] 加载目标相对关系失败: {e}")
        
        return relations
    
    def save_target_relations(self, relations: Dict[str, TargetRelation] = None):
        """
        保存目标间相对位置关系到文件
        
        Args:
            relations: 要保存的关系，None 则保存当前所有关系
        """
        if relations is None:
            relations = self._target_relations
        
        if not relations:
            return
        
        # 读取现有数据
        existing_data = {'targets': {}, 'relations': {}, 'meta': {}}
        if self.positions_file.exists():
            try:
                with open(self.positions_file, 'r') as f:
                    existing_data = yaml.safe_load(f) or {'targets': {}, 'relations': {}, 'meta': {}}
            except Exception:
                pass
        
        # 更新相对关系
        if 'relations' not in existing_data:
            existing_data['relations'] = {}
        
        for key, rel in relations.items():
            existing_data['relations'][key] = {
                'from_id': rel.from_id,
                'to_id': rel.to_id,
                'distance': float(rel.distance),
                'angle_from_arrival': float(rel.angle_from_arrival),
                'last_updated': rel.last_updated or datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                'confidence': float(rel.confidence),
                'sample_count': int(rel.sample_count),
            }
        
        # 更新元信息
        existing_data['meta']['last_modified'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        # 保存
        try:
            with open(self.positions_file, 'w') as f:
                yaml.dump(existing_data, f, default_flow_style=False, allow_unicode=True)
        except Exception as e:
            print(f"[MultiTargetManager] 保存目标相对关系失败: {e}")
    
    def update_target_relation(
        self,
        from_id: int,
        to_id: int,
        from_position: np.ndarray,
        to_position: np.ndarray,
        arrival_yaw: float,
    ):
        """
        更新两个目标之间的相对关系
        
        Args:
            from_id: 起点目标 ID
            to_id: 终点目标 ID
            from_position: 起点目标的全局位置 [x, y]
            to_position: 终点目标的全局位置 [x, y]
            arrival_yaw: 到达起点目标时机器人的朝向 (rad)
        """
        # 计算从起点到终点的向量（全局坐标系）
        delta = to_position - from_position
        distance = np.linalg.norm(delta)
        
        if distance < 0.1:  # 距离太近，忽略
            return
        
        # 计算目标方向相对于到达朝向的角度
        # 全局坐标系中的目标方向
        global_angle = np.arctan2(delta[1], delta[0])
        # 相对于到达时朝向的角度
        angle_from_arrival = global_angle - arrival_yaw
        # 归一化到 [-π, π]
        angle_from_arrival = np.arctan2(np.sin(angle_from_arrival), np.cos(angle_from_arrival))
        
        key = self._get_relation_key(from_id, to_id)
        
        # 如果已有记录，进行加权平均
        if key in self._target_relations:
            old_rel = self._target_relations[key]
            n = old_rel.sample_count
            n_eff = min(n, self._relpos_relation_update_max_samples)
            
            # 距离加权平均
            new_distance = (old_rel.distance * n_eff + distance) / (n_eff + 1)
            
            # 角度加权平均（使用单位向量避免角度跳变）
            old_vec = np.array([np.cos(old_rel.angle_from_arrival), np.sin(old_rel.angle_from_arrival)])
            new_vec = np.array([np.cos(angle_from_arrival), np.sin(angle_from_arrival)])
            avg_vec = (old_vec * n_eff + new_vec) / (n_eff + 1)
            new_angle = np.arctan2(avg_vec[1], avg_vec[0])

            new_sample_count = min(n + 1, self._relpos_relation_update_max_samples)
            
            self._target_relations[key] = TargetRelation(
                from_id=from_id,
                to_id=to_id,
                distance=new_distance,
                angle_from_arrival=new_angle,
                last_updated=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                confidence=min(0.95, 0.5 + 0.1 * new_sample_count),  # 采样越多越可信
                sample_count=new_sample_count,
            )
            self._relpos_print(
                f"[RelPos] 更新关系 {key}: 距离={new_distance:.2f}m (旧{old_rel.distance:.2f}m), "
                f"角度={np.degrees(new_angle):.1f}° (旧{np.degrees(old_rel.angle_from_arrival):.1f}°), "
                f"采样数={new_sample_count}"
            )
        else:
            # 新记录
            self._target_relations[key] = TargetRelation(
                from_id=from_id,
                to_id=to_id,
                distance=distance,
                angle_from_arrival=angle_from_arrival,
                last_updated=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                confidence=0.5,
                sample_count=1,
            )
            self._relpos_print(
                f"[RelPos] 新建关系 {key}: 距离={distance:.2f}m, "
                f"角度={np.degrees(angle_from_arrival):.1f}° (相对到达朝向)"
            )
        
        # 自动保存
        if self.auto_save_positions:
            self.save_target_relations({key: self._target_relations[key]})
    
    def estimate_target_from_relation(
        self,
        to_id: int,
        current_robot_position: np.ndarray,
        current_robot_yaw: float,
    ) -> Tuple[Optional[np.ndarray], float, float]:
        """
        使用相对位置关系估计目标位置
        
        原理：
        1. 找到从某个已知位置目标到 to_id 的关系
        2. 如果我们刚从该目标出发（有 arrival_yaw），使用相对角度计算方向
        3. 结合距离估计目标位置
        
        Args:
            to_id: 目标 ID
            current_robot_position: 机器人当前位置 [x, y]
            current_robot_yaw: 机器人当前朝向 (rad)
        
        Returns:
            (estimated_position, distance, confidence):
            - estimated_position: 估计的目标位置 [x, y]，None 表示无法估计
            - distance: 估计的距离
            - confidence: 置信度
        """
        # 找到以当前状态可用的最佳关系
        # 优先使用"刚离开的目标 -> to_id"的关系
        best_relation = None
        best_from_position = None
        
        if self._state is None:
            return None, -1.0, 0.0
        
        # 检查是否有从上一个目标到当前目标的关系
        prev_index = self._state.current_index - 1
        if prev_index >= 0:
            prev_target = self._state.targets[prev_index]
            key = self._get_relation_key(prev_target.aruco_id, to_id)
            
            if key in self._target_relations and prev_target.global_position is not None:
                best_relation = self._target_relations[key]
                best_from_position = prev_target.global_position
        
        if best_relation is None or best_from_position is None:
            return None, -1.0, 0.0
        
        # 使用相对关系计算目标位置
        # 如果有到达时的朝向记录，使用它来计算绝对方向
        if self._arrival_yaw is not None:
            # 计算全局坐标系中的目标方向
            global_angle = self._arrival_yaw + best_relation.angle_from_arrival
        else:
            # 没有到达朝向记录，使用当前朝向作为近似
            # （假设机器人大致朝向目标方向行进）
            global_angle = current_robot_yaw + best_relation.angle_from_arrival
        
        # 从上一个目标位置出发，沿着相对方向，走 distance 距离
        estimated_position = best_from_position + best_relation.distance * np.array([
            np.cos(global_angle),
            np.sin(global_angle)
        ], dtype=np.float32)
        
        return estimated_position, best_relation.distance, best_relation.confidence
    
    # ============================================================
    # 核心方法
    # ============================================================
    
    def reset(self, start_time: float = 0.0, load_positions: bool = True):
        """
        重置多目标任务状态
        
        Args:
            start_time: 任务开始时间
            load_positions: 是否从文件加载预存的目标位置
        """
        targets = [TargetState(aruco_id=aid) for aid in self.target_aruco_ids]
        self._state = MultiTargetState(
            targets=targets,
            current_index=0,
            total_steps=0,
            start_time=start_time,
            completed=False
        )
        self._steps_on_current_target = 0
        self._prev_distance = None
        
        # 重置连续惩罚跟踪（v11.1）
        self._prev_obstacle_distance = None
        self._consecutive_penalty_steps = 0
        
        # 【v14】重置相对位置相关状态
        self._arrival_yaw = None
        self._last_robot_yaw = 0.0

        self._pending_relation_from_id = None
        self._pending_relation_to_id = None
        self._pending_relation_from_position = None
        self._pending_relation_arrival_yaw = None
        self._pending_relation_to_obs = []
        
        # 加载预存的目标位置
        if load_positions:
            self._cached_positions = self.load_target_positions()
            
            # 应用预存位置到目标状态
            # 注意：绝对位置在坐标系变化后可能不准确，置信度设低
            for target in self._state.targets:
                if target.aruco_id in self._cached_positions:
                    target.global_position = self._cached_positions[target.aruco_id].copy()
                    target.position_confidence = 0.3  # 【v14】降低预存绝对位置的置信度
                    target.position_from_file = True
                    print(f"[MultiTargetManager] ArUco {target.aruco_id} 预存位置（低置信度）: "
                          f"[{target.global_position[0]:.2f}, {target.global_position[1]:.2f}]")
            
            # 【v14】加载目标间相对关系（这个更可靠）
            self._target_relations = self.load_target_relations()
    
    def step(
        self,
        detected_aruco_ids: List[int],
        detected_distances: Dict[int, float],
        detected_positions: Dict[int, Tuple[float, float]] = None,
        current_time: float = 0.0,
        estimated_distance: float = None,
        robot_position: np.ndarray = None,
        goal_direction: np.ndarray = None,
        robot_yaw: float = None,  # 【v14】机器人朝向（用于相对位置计算）
    ) -> Dict[str, Any]:
        """
        执行一步更新
        
        Args:
            detected_aruco_ids: 当前帧检测到的 ArUco ID 列表
            detected_distances: ArUco ID -> 距离的映射
            detected_positions: ArUco ID -> 像素位置的映射（可选）
            current_time: 当前时间戳
            estimated_distance: 估计距离（当目标不可见但有位置记忆时使用）
            robot_position: 机器人当前位置 [x, y]（用于里程计一致性检查）
            goal_direction: 目标方向单位向量 [dx, dy]（用于里程计一致性检查）
            robot_yaw: 机器人当前朝向 (rad)（用于相对位置计算）
        
        Returns:
            字典，包含：
            - target_id: 当前目标 ID
            - target_distance: 当前目标距离 (-1 如果未检测到)
            - target_reached: 是否刚刚到达目标
            - task_completed: 是否完成所有目标
            - reward_info: 奖励相关信息
        """
        if self._state is None:
            self.reset(current_time)
        
        # 【v14】记录机器人朝向（用于目标到达时记录）
        if robot_yaw is not None:
            self._last_robot_yaw = robot_yaw
        
        self._state.total_steps += 1
        self._steps_on_current_target += 1
        
        result = {
            'target_id': self.current_target_id,
            'target_index': self.current_target_index,
            'target_distance': -1.0,
            'target_detected': False,
            'target_reached': False,
            'task_completed': False,
            'timeout_current': False,
            'reward_info': {}
        }
        
        if self._state.completed:
            result['task_completed'] = True
            return result
        
        current_id = self.current_target_id
        
        # 检查当前目标是否被检测到（必须有有效距离 > 0）
        raw_distance = detected_distances.get(current_id, -1.0)
        if current_id in detected_aruco_ids and raw_distance > 0:
            result['target_detected'] = True
            result['reward_info']['raw_distance'] = raw_distance
            
            # 【改进1】距离平滑处理 - 过滤深度噪声（v12: 增加里程计一致性检查）
            smoothed_distance = self._smooth_distance(
                raw_distance, is_visual=True,
                robot_position=robot_position, goal_direction=goal_direction
            )
            result['target_distance'] = smoothed_distance
            result['reward_info']['smoothed_distance'] = smoothed_distance
            
            # 更新最小距离
            target = self._state.targets[self._state.current_index]
            target.min_distance = min(target.min_distance, smoothed_distance)
            
            # 计算距离变化（用于奖励）- 使用平滑后的距离
            if self._prev_distance is not None:
                result['reward_info']['distance_delta'] = self._prev_distance - smoothed_distance
            self._prev_distance = smoothed_distance
            
            # 到达判定：视觉检测到目标 + 距离有效且小于阈值
            # 距离已通过深度+面积双重验证，无需多帧确认
            if smoothed_distance > 0 and smoothed_distance < self.goal_threshold:
                print(f"[DEBUG] 到达判定触发! ArUco {current_id}, "
                      f"原始距离={raw_distance:.3f}m, 平滑距离={smoothed_distance:.3f}m, "
                      f"阈值={self.goal_threshold}m")
                result['target_reached'] = True
                self._on_target_reached(current_time, robot_yaw)
                
                # 检查是否全部完成
                if self._state.completed:
                    result['task_completed'] = True
        else:
            # 未检测到当前目标
            result['reward_info']['target_lost'] = True
            
            # 【新增】使用估计距离计算 distance_delta（用于奖励）
            if estimated_distance is not None and estimated_distance > 0:
                result['target_distance'] = estimated_distance
                result['reward_info']['estimated_distance'] = estimated_distance
                
                # 使用估计距离计算距离变化
                if self._prev_distance is not None:
                    result['reward_info']['distance_delta'] = self._prev_distance - estimated_distance
                self._prev_distance = estimated_distance
        
        # 检查当前目标是否超时
        if self._steps_on_current_target >= self.max_steps_per_target:
            result['timeout_current'] = True
        
        return result
    
    def _on_target_reached(self, current_time: float, robot_yaw: float = None):
        """
        处理目标到达事件
        
        Args:
            current_time: 当前时间
            robot_yaw: 机器人当前朝向（用于记录到达时的朝向）
        """
        if self._state is None or self._state.completed:
            return
        
        # 标记当前目标已到达
        reached_target = self._state.targets[self._state.current_index]
        reached_target.reached = True
        reached_target.reach_step = self._state.total_steps
        reached_target.reach_time = current_time
        
        # 【v14】记录到达时的朝向（用于相对位置计算）
        arrival_yaw = robot_yaw if robot_yaw is not None else self._last_robot_yaw
        
        # 切换到下一个目标
        next_index = self._state.current_index + 1
        
        if next_index >= self.num_targets:
            if self.loop_targets:
                # 循环模式：回到第一个目标
                self._state.current_index = 0
                # 重置所有目标状态
                for t in self._state.targets:
                    t.reached = False
                    t.reach_step = -1
                    t.reach_time = -1.0
            else:
                # 非循环模式：任务完成
                self._state.completed = True
        else:
            self._state.current_index = next_index
            
            # 【v14】计算并保存目标间相对关系
            next_target = self._state.targets[next_index]

            if reached_target.global_position is not None:
                self._pending_relation_from_id = reached_target.aruco_id
                self._pending_relation_to_id = next_target.aruco_id
                self._pending_relation_from_position = reached_target.global_position.copy()
                self._pending_relation_arrival_yaw = arrival_yaw
                self._pending_relation_to_obs = []

            if (
                reached_target.global_position is not None
                and next_target.global_position is not None
                and not next_target.position_from_file
                and not next_target.position_from_estimate
                and next_target.last_seen_step >= 0
                and (self._state.total_steps - next_target.last_seen_step) <= self._relpos_relation_update_to_pos_max_age_steps
            ):  # 只有视觉测量的位置才可信
                self.update_target_relation(
                    from_id=reached_target.aruco_id,
                    to_id=next_target.aruco_id,
                    from_position=reached_target.global_position,
                    to_position=next_target.global_position,
                    arrival_yaw=arrival_yaw,
                )
                self._pending_relation_from_id = None
                self._pending_relation_to_id = None
                self._pending_relation_from_position = None
                self._pending_relation_arrival_yaw = None
        
        # 【v14】记录到达时的朝向，供后续导航使用
        self._arrival_yaw = arrival_yaw
        
        # 重置计数器
        self._steps_on_current_target = 0
        
        # 【重要】重置距离平滑状态，避免旧目标的历史影响新目标
        self._smoothed_distance = None
        self._prev_distance = None
        self._last_detection_mode = None
        
        # 【v12 新增】重置里程计一致性检查状态
        self._prev_robot_position = None
        self._prev_goal_direction = None
        self._consecutive_anomaly_count = 0
    
    def _smooth_distance(
        self, 
        raw_distance: float, 
        is_visual: bool = True,
        robot_position: np.ndarray = None,
        goal_direction: np.ndarray = None,
    ) -> float:
        """
        平滑距离测量，过滤深度噪声
        
        【v12 升级】增加里程计一致性检查，用于过滤玻璃穿透等深度异常：
        1. 计算机器人移动量在目标方向上的投影（预期距离变化）
        2. 比较深度测量变化与预期变化
        3. 如果不一致，使用里程计估计代替深度测量
        4. 深度稳定时重置基准，防止里程计漂移累积
        
        Args:
            raw_distance: 原始测量距离 (m)
            is_visual: 是否是视觉检测（True）还是里程计估计（False）
            robot_position: 机器人当前位置 [x, y]（用于里程计一致性检查）
            goal_direction: 目标方向单位向量 [dx, dy]（用于里程计一致性检查）
        
        Returns:
            平滑后的距离 (m)
        """
        current_mode = 'visual' if is_visual else 'estimate'
        
        # 模式切换检测
        mode_switched = (self._last_detection_mode is not None and 
                        self._last_detection_mode != current_mode)
        self._last_detection_mode = current_mode
        
        # 如果是第一次测量或刚切换目标
        if self._smoothed_distance is None:
            self._smoothed_distance = raw_distance
            # 初始化里程计基准
            if robot_position is not None:
                self._prev_robot_position = robot_position.copy()
            if goal_direction is not None:
                self._prev_goal_direction = goal_direction.copy()
            self._consecutive_anomaly_count = 0
            return raw_distance
        
        # 【关键】模式切换时的平滑过渡
        if mode_switched:
            transition_alpha = 0.3
            self._smoothed_distance = (transition_alpha * raw_distance + 
                                       (1 - transition_alpha) * self._smoothed_distance)
            # 重置里程计基准
            if robot_position is not None:
                self._prev_robot_position = robot_position.copy()
            if goal_direction is not None:
                self._prev_goal_direction = goal_direction.copy()
            self._consecutive_anomaly_count = 0
            return self._smoothed_distance
        
        # ============================================================
        # 【v12 新增】里程计一致性检查
        # ============================================================
        use_odom_estimate = False
        odom_estimated_distance = None
        
        if (robot_position is not None and 
            self._prev_robot_position is not None and 
            self._prev_goal_direction is not None):
            
            # 计算机器人移动向量
            robot_movement = robot_position - self._prev_robot_position
            movement_magnitude = np.linalg.norm(robot_movement)
            
            # 只在机器人有明显移动时检查（避免静止时的噪声）
            if movement_magnitude > 0.01:  # 移动超过1cm才检查
                # 计算移动在目标方向上的投影（正值表示靠近目标）
                # goal_direction 指向目标，所以投影为正表示靠近
                expected_distance_change = -np.dot(robot_movement, self._prev_goal_direction)
                
                # 预期的新距离
                odom_estimated_distance = self._smoothed_distance + expected_distance_change
                
                # 实际深度测量的距离变化
                actual_distance_change = raw_distance - self._smoothed_distance
                
                # 一致性检查：深度变化与里程计预期的差异
                inconsistency = abs(actual_distance_change - expected_distance_change)
                
                if inconsistency > self._odom_consistency_threshold:
                    # 深度测量异常（可能是玻璃穿透）
                    self._consecutive_anomaly_count += 1
                    
                    if self._consecutive_anomaly_count <= self._max_anomaly_bridge_frames:
                        # 使用里程计估计桥接
                        use_odom_estimate = True
                        print(f"[ODOM] 深度异常检测! 不一致={inconsistency:.2f}m, "
                              f"深度测量={raw_distance:.2f}m, 里程计估计={odom_estimated_distance:.2f}m, "
                              f"连续异常帧={self._consecutive_anomaly_count}")
                    else:
                        # 超过最大桥接帧数，强制接受深度（可能是真实的距离变化）
                        print(f"[ODOM] 超过最大桥接帧数({self._max_anomaly_bridge_frames})，强制接受深度测量")
                        self._consecutive_anomaly_count = 0
                else:
                    # 深度测量与里程计一致，重置异常计数
                    if self._consecutive_anomaly_count > 0:
                        print(f"[ODOM] 深度恢复正常，重置异常计数 (原计数={self._consecutive_anomaly_count})")
                    self._consecutive_anomaly_count = 0
        
        # 更新里程计基准（每帧都更新，保持短时一致性）
        if robot_position is not None:
            self._prev_robot_position = robot_position.copy()
        if goal_direction is not None:
            self._prev_goal_direction = goal_direction.copy()
        
        # ============================================================
        # 选择使用哪个距离值
        # ============================================================
        if use_odom_estimate and odom_estimated_distance is not None:
            # 使用里程计估计
            effective_distance = max(0.1, odom_estimated_distance)  # 确保距离为正
        else:
            # 使用深度测量（应用原有的变化限制）
            distance_change = raw_distance - self._smoothed_distance
            if abs(distance_change) > self._max_distance_change:
                effective_distance = self._smoothed_distance + np.sign(distance_change) * self._max_distance_change
                print(f"[DEBUG] 距离变化过大被限制: 原始变化={distance_change:.3f}m, "
                      f"限制后={effective_distance:.3f}m")
            else:
                effective_distance = raw_distance
        
        # EMA 平滑
        self._smoothed_distance = (self._distance_smooth_alpha * effective_distance + 
                                   (1 - self._distance_smooth_alpha) * self._smoothed_distance)
        
        return self._smoothed_distance
    
    def update_target_position(
        self,
        aruco_id: int,
        robot_position: np.ndarray,
        robot_yaw: float,
        target_distance: float,
        target_heading: float,
        current_step: int,
        force_save: bool = False,
    ):
        """
        更新目标的全局位置（当目标被检测到时调用）
        
        Args:
            aruco_id: 检测到的 ArUco ID
            robot_position: 机器人当前位置 [x, y]
            robot_yaw: 机器人当前朝向 (rad)
            target_distance: 目标距离 (m)
            target_heading: 目标在图像中的朝向偏移 [-1, 1]
            current_step: 当前步数
            force_save: 强制保存到文件（即使 auto_save_positions=False）
        """
        if self._state is None:
            return
        
        # 找到对应的目标
        for target in self._state.targets:
            if target.aruco_id == aruco_id:
                # 计算目标在机器人坐标系中的位置
                # heading: -1=左, 0=中, 1=右
                fov_half = 0.5  # 假设 FOV 约 60 度，半角 0.5 rad
                relative_angle = -target_heading * fov_half
                
                # 机器人坐标系中的目标位置
                target_rel_x = target_distance * np.cos(relative_angle)
                target_rel_y = target_distance * np.sin(relative_angle)
                
                # 转换到全局坐标系
                cos_yaw = np.cos(robot_yaw)
                sin_yaw = np.sin(robot_yaw)
                target_global_x = robot_position[0] + cos_yaw * target_rel_x - sin_yaw * target_rel_y
                target_global_y = robot_position[1] + sin_yaw * target_rel_x + cos_yaw * target_rel_y
                
                new_position = np.array([target_global_x, target_global_y], dtype=np.float32)
                
                # 检查位置是否有显著变化（避免频繁保存）
                position_changed = False
                if target.global_position is None:
                    position_changed = True
                    target.global_position = new_position
                else:
                    distance_diff = np.linalg.norm(new_position - target.global_position)
                    position_changed = distance_diff > 0.1  # 位置变化超过 10cm 才认为有变化
                    
                    # 【里程计漂移缓解】使用加权融合而非直接替换
                    # 近距离观测更可信（深度精度更高），给予更大权重
                    if target_distance < 1.0:
                        alpha = 0.8  # 近距离：新观测权重高
                    elif target_distance < 2.0:
                        alpha = 0.5  # 中距离：平衡
                    else:
                        alpha = 0.3  # 远距离：保守更新
                    
                    # 如果位置差异过大（>1m），可能是里程计严重漂移，打印警告但仍融合
                    if distance_diff > 1.0:
                        print(f"[WARN] ArUco {aruco_id} 位置漂移较大: {distance_diff:.2f}m "
                              f"(旧={target.global_position}, 新={new_position})")
                        alpha = 0.3  # 大漂移时保守更新
                    
                    # 加权融合
                    target.global_position = alpha * new_position + (1 - alpha) * target.global_position
                target.last_seen_step = current_step
                target.position_confidence = 1.0  # 刚看到，置信度最高
                target.position_from_file = False  # 现在是视觉测量的位置
                target.position_from_estimate = False
                target.has_visual_observation = True

                if (
                    self._pending_relation_from_id is not None
                    and self._pending_relation_to_id is not None
                    and self._pending_relation_from_position is not None
                    and self._pending_relation_arrival_yaw is not None
                    and aruco_id == self._pending_relation_to_id
                ):
                    if (
                        target_distance <= self._relpos_relation_update_max_dist
                        and target_distance <= self._relpos_relation_update_finalize_max_to_dist
                    ):
                        self._pending_relation_to_obs.append((target_distance, target_heading, new_position.copy()))
                        if len(self._pending_relation_to_obs) > self._relpos_relation_update_confirm_frames:
                            self._pending_relation_to_obs.pop(0)

                        if len(self._pending_relation_to_obs) >= self._relpos_relation_update_confirm_frames:
                            ds = [d for d, _, _ in self._pending_relation_to_obs]
                            hs = [h for _, h, _ in self._pending_relation_to_obs]
                            d_range = max(ds) - min(ds)
                            h_range = max(hs) - min(hs)

                            if (
                                d_range <= self._relpos_relation_update_max_dist_range
                                and h_range <= self._relpos_relation_update_max_heading_range
                            ):
                                pos_stack = np.stack([p for _, _, p in self._pending_relation_to_obs], axis=0)
                                to_position = np.mean(pos_stack, axis=0)

                                self.update_target_relation(
                                    from_id=self._pending_relation_from_id,
                                    to_id=self._pending_relation_to_id,
                                    from_position=self._pending_relation_from_position,
                                    to_position=to_position,
                                    arrival_yaw=self._pending_relation_arrival_yaw,
                                )

                                self._pending_relation_from_id = None
                                self._pending_relation_to_id = None
                                self._pending_relation_from_position = None
                                self._pending_relation_arrival_yaw = None
                                self._pending_relation_to_obs = []
                
                # 自动保存到文件（首次看到或位置显著变化时）
                if (self.auto_save_positions or force_save) and position_changed:
                    self.save_single_target_position(aruco_id, new_position)
                
                break
    
    def decay_position_confidence(self, decay_rate: float = 0.995):
        """
        衰减所有目标的位置置信度（每步调用）
        
        长时间未看到的目标，其位置估计的可靠性下降
        """
        if self._state is None:
            return
        
        for target in self._state.targets:
            if target.position_confidence > 0:
                target.position_confidence *= decay_rate
    
    def get_goal_info(
        self,
        robot_position: np.ndarray,
        robot_yaw: float,
        detected_distances: Dict[int, float],
        detected_headings: Dict[int, float] = None,
    ) -> Tuple[np.ndarray, float, bool, float]:
        """
        获取当前目标的导航信息（机器人坐标系）
        
        支持两种模式：
        1. 目标可见：使用视觉测量（精确）
        2. 目标不可见：使用记忆的位置 + 里程计（估计）
        
        Args:
            robot_position: 机器人位置 [x, y]
            robot_yaw: 机器人朝向 (rad)
            detected_distances: ArUco ID -> 距离的映射
            detected_headings: ArUco ID -> 朝向偏移的映射（可选）
        
        Returns:
            (goal_vector, goal_distance, is_estimate, confidence):
            - goal_vector: 归一化目标方向向量 [x, y]（机器人坐标系）
            - goal_distance: 目标距离 (m)，-1 表示完全未知
            - is_estimate: 是否是估计值（True=里程计估计，False=视觉测量）
            - confidence: 置信度 [0, 1]
        """
        current_id = self.current_target_id
        
        if current_id < 0 or self._state is None:
            # 任务完成或未初始化
            return np.zeros(2, dtype=np.float32), 0.0, False, 0.0
        
        current_target = self._state.targets[self._state.current_index]
        
        # 情况 1: 目标可见 - 使用视觉测量
        if current_id in detected_distances:
            distance = detected_distances[current_id]
            
            # 更新目标位置记忆（先更新，后面用）
            if detected_headings and current_id in detected_headings:
                self.update_target_position(
                    current_id, robot_position, robot_yaw, 
                    distance, detected_headings[current_id],
                    self._state.total_steps
                )
            
            # 使用与数据收集相同的方式计算方向：全局位置差 → 机器人坐标系
            # 这样确保训练和部署的一致性
            if current_target.global_position is not None:
                # 计算从机器人到目标的全局向量
                goal_vec_global = current_target.global_position - robot_position
                
                # 转换到机器人坐标系（与 data_collect_node.py 一致）
                cos_yaw = np.cos(robot_yaw)
                sin_yaw = np.sin(robot_yaw)
                goal_vec_robot_x = cos_yaw * goal_vec_global[0] + sin_yaw * goal_vec_global[1]
                goal_vec_robot_y = -sin_yaw * goal_vec_global[0] + cos_yaw * goal_vec_global[1]
                
                # 归一化
                goal_vec_robot = np.array([goal_vec_robot_x, goal_vec_robot_y], dtype=np.float32)
                norm = np.linalg.norm(goal_vec_robot)
                if norm > 0.01:
                    goal_vector = goal_vec_robot / norm
                else:
                    goal_vector = np.array([1.0, 0.0], dtype=np.float32)
            else:
                # 位置还未记录，使用默认正前方
                goal_vector = np.array([1.0, 0.0], dtype=np.float32)
            
            return goal_vector, distance, False, 1.0

        if (
            current_target.global_position is not None
            and not current_target.position_from_file
            and not current_target.position_from_estimate
            and current_target.last_seen_step >= 0
            and (self._state.total_steps - current_target.last_seen_step) <= self._relpos_prefer_recent_visual_pos_steps
        ):
            goal_vec_global = current_target.global_position - robot_position
            goal_distance = np.linalg.norm(goal_vec_global)

            if goal_distance > 0.01:
                cos_yaw = np.cos(robot_yaw)
                sin_yaw = np.sin(robot_yaw)
                goal_vec_robot_x = cos_yaw * goal_vec_global[0] + sin_yaw * goal_vec_global[1]
                goal_vec_robot_y = -sin_yaw * goal_vec_global[0] + cos_yaw * goal_vec_global[1]

                goal_vector = np.array([goal_vec_robot_x, goal_vec_robot_y], dtype=np.float32)
                goal_vector = goal_vector / np.linalg.norm(goal_vector)
            else:
                goal_vector = np.array([1.0, 0.0], dtype=np.float32)

            return goal_vector, goal_distance, True, min(0.9, float(current_target.position_confidence))

        if (
            self._relpos_disable_relation_after_visual
            and current_target.has_visual_observation
            and current_target.global_position is not None
            and current_target.position_confidence > 0.1
        ):
            goal_vec_global = current_target.global_position - robot_position
            goal_distance = np.linalg.norm(goal_vec_global)

            if goal_distance > 0.01:
                cos_yaw = np.cos(robot_yaw)
                sin_yaw = np.sin(robot_yaw)
                goal_vec_robot_x = cos_yaw * goal_vec_global[0] + sin_yaw * goal_vec_global[1]
                goal_vec_robot_y = -sin_yaw * goal_vec_global[0] + cos_yaw * goal_vec_global[1]

                goal_vector = np.array([goal_vec_robot_x, goal_vec_robot_y], dtype=np.float32)
                goal_vector = goal_vector / np.linalg.norm(goal_vector)
            else:
                goal_vector = np.array([1.0, 0.0], dtype=np.float32)

            return goal_vector, goal_distance, True, float(current_target.position_confidence)

        # 情况 2: 目标不可见但有相对位置关系 - 【v14 优先】使用相对位置估计
        estimated_pos, rel_distance, rel_confidence = self.estimate_target_from_relation(
            current_id, robot_position, robot_yaw
        )
        
        if estimated_pos is not None and rel_confidence > 0.3:
            # 使用相对位置估计的目标位置
            goal_vec_global = estimated_pos - robot_position
            goal_distance = np.linalg.norm(goal_vec_global)
            
            if goal_distance > 0.01:
                cos_yaw = np.cos(robot_yaw)
                sin_yaw = np.sin(robot_yaw)
                goal_vec_robot_x = cos_yaw * goal_vec_global[0] + sin_yaw * goal_vec_global[1]
                goal_vec_robot_y = -sin_yaw * goal_vec_global[0] + cos_yaw * goal_vec_global[1]
                
                goal_vector = np.array([goal_vec_robot_x, goal_vec_robot_y], dtype=np.float32)
                goal_vector = goal_vector / np.linalg.norm(goal_vector)
            else:
                goal_vector = np.array([1.0, 0.0], dtype=np.float32)
            
            # 更新当前目标的全局位置估计（供后续使用）
            if current_target.global_position is None or current_target.position_from_file:
                current_target.global_position = estimated_pos
                current_target.position_confidence = rel_confidence * 0.8
                current_target.position_from_estimate = True
                self._relpos_print(
                    f"[RelPos] 使用相对位置估计 ArUco {current_id}: "
                    f"位置=[{estimated_pos[0]:.2f}, {estimated_pos[1]:.2f}], "
                    f"距离={goal_distance:.2f}m, 置信度={rel_confidence:.2f}"
                )
            
            return goal_vector, goal_distance, True, rel_confidence
        
        # 情况 3: 目标不可见但有绝对位置记忆 - 使用里程计估计（作为备选）
        if current_target.global_position is not None and current_target.position_confidence > 0.1:
            # 计算从机器人到记忆位置的向量（全局坐标系）
            goal_vec_global = current_target.global_position - robot_position
            goal_distance = np.linalg.norm(goal_vec_global)
            
            if goal_distance > 0.01:
                # 转换到机器人坐标系
                cos_yaw = np.cos(robot_yaw)
                sin_yaw = np.sin(robot_yaw)
                goal_vec_robot_x = cos_yaw * goal_vec_global[0] + sin_yaw * goal_vec_global[1]
                goal_vec_robot_y = -sin_yaw * goal_vec_global[0] + cos_yaw * goal_vec_global[1]
                
                goal_vector = np.array([goal_vec_robot_x, goal_vec_robot_y], dtype=np.float32)
                goal_vector = goal_vector / np.linalg.norm(goal_vector)  # 归一化
            else:
                goal_vector = np.array([1.0, 0.0], dtype=np.float32)
            
            # 【改进】当置信度较低时，添加探索偏移
            # 这样即使预存位置有误差，机器人也会边走边扫描
            if current_target.position_confidence < 0.5:
                # 增加搜索行为：给方向加一个周期性偏移
                # 这会让机器人在前进时有轻微的左右扫视
                search_phase = (self._state.total_steps % 40) / 40 * 2 * np.pi
                search_offset = 0.2 * np.sin(search_phase)  # ±0.2 的侧向偏移
                goal_vector[1] += search_offset * (1 - current_target.position_confidence)
                # 重新归一化
                norm = np.linalg.norm(goal_vector)
                if norm > 0.01:
                    goal_vector = goal_vector / norm
            
            return goal_vector, goal_distance, True, current_target.position_confidence
        
        # 情况 4: 目标不可见且无位置记忆 - 探索模式
        # 【改进】不是简单返回正前方，而是执行旋转搜索
        return self._exploration_goal_vector(), -1.0, True, 0.0
    
    def _exploration_goal_vector(self) -> np.ndarray:
        """
        生成探索模式的目标方向
        
        当目标完全未知时，执行旋转扫描策略：
        1. 先原地旋转扫描（寻找目标）
        2. 如果长时间找不到，缓慢前进
        """
        if self._state is None:
            return np.array([1.0, 0.0], dtype=np.float32)
        
        steps_without_target = self._steps_on_current_target
        
        # 阶段1: 原地旋转扫描（前30步）
        if steps_without_target < 30:
            # 缓慢右转扫描
            return np.array([0.1, -0.8], dtype=np.float32)  # 小前进 + 大右转
        
        # 阶段2: 左转扫描（30-60步）
        elif steps_without_target < 60:
            return np.array([0.1, 0.8], dtype=np.float32)   # 小前进 + 大左转
        
        # 阶段3: 直行探索（60步后）
        else:
            # 前进并周期性转向
            phase = ((steps_without_target - 60) % 50) / 50 * 2 * np.pi
            turn = 0.3 * np.sin(phase)
            return np.array([0.8, turn], dtype=np.float32)
    
    def _get_front_obstacle_distance(self, obstacle_distance: Any) -> float:
        """
        获取前方障碍物距离
        
        用于朝向奖励的安全抑制：如果前方有障碍物，不应该鼓励面向它。
        
        Args:
            obstacle_distance: float 或 ObstacleInfo 对象
        
        Returns:
            行进路径内最近障碍物距离 (m)
        """
        if hasattr(obstacle_distance, 'gradient_obstacle_distance'):
            # 【v11.1】优先使用3D投影检测的障碍物距离（更精确）
            gradient_min = obstacle_distance.gradient_obstacle_distance
            if gradient_min is not None and gradient_min < 10.0:
                return gradient_min
        if hasattr(obstacle_distance, 'center_distance'):
            # ObstacleInfo 对象，使用中央区域距离
            return obstacle_distance.center_distance
        elif hasattr(obstacle_distance, 'min_distance'):
            # ObstacleInfo 但没有 center_distance
            return obstacle_distance.min_distance
        else:
            # 简单的 float 值
            return float(obstacle_distance)
    
    def compute_reward(
        self,
        step_result: Dict[str, Any],
        obstacle_distance: Any,  # float 或 ObstacleInfo 对象
        reward_config: Any,
        is_using_estimate: bool = False,
        estimate_confidence: float = 0.0,
    ) -> Tuple[float, Dict[str, float]]:
        """
        计算多目标导航奖励（v10 增强版：支持方向感知和通道模式）
        
        支持目标可见和不可见两种情况：
        - 目标可见：正常奖励
        - 目标不可见但有位置记忆：基于里程计估计的奖励（打折）
        
        Args:
            step_result: step() 返回的结果
            obstacle_distance: 最近障碍物距离（float）或 ObstacleInfo 对象
            reward_config: 奖励配置对象
            is_using_estimate: 是否使用里程计估计
            estimate_confidence: 估计置信度 [0, 1]
        
        Returns:
            (total_reward, reward_breakdown):
            - total_reward: 总奖励
            - reward_breakdown: 各项奖励分解
        """
        reward = 0.0
        breakdown = {}
        cfg = reward_config
        
        # 置信度系数：估计值的奖励会打折
        confidence_factor = 1.0 if not is_using_estimate else max(0.3, estimate_confidence)
        
        # 1. 距离进步奖励
        # 【改进】添加奖励跳变限制，防止模式切换导致的异常奖励
        if 'distance_delta' in step_result.get('reward_info', {}):
            delta = step_result['reward_info']['distance_delta']
            
            # 【关键】限制单步距离变化用于奖励计算
            # 即使平滑后仍有异常，这里再次保护
            max_delta_for_reward = 0.3  # 最大允许的距离变化 (m)
            clamped_delta = np.clip(delta, -max_delta_for_reward, max_delta_for_reward)
            
            if abs(delta) > max_delta_for_reward:
                breakdown['delta_clamped'] = True
                breakdown['raw_delta'] = delta
            
            progress_reward = clamped_delta * cfg.distance_scale * confidence_factor
            
            # 【改进】限制单步最大奖励，防止奖励跳变
            max_progress_reward = 5.0  # 单步最大进步奖励
            progress_reward = np.clip(progress_reward, -max_progress_reward * 2, max_progress_reward)
            
            reward += progress_reward
            breakdown['progress'] = progress_reward
            
            # 显著进步额外奖励（使用限制后的 delta）
            if clamped_delta > 0.05:
                bonus = cfg.progress_bonus * confidence_factor
                reward += bonus
                breakdown['progress_bonus'] = bonus
            
            # 回退惩罚（不受置信度影响，使用限制后的 delta）
            if clamped_delta < -0.02:
                penalty = cfg.backtrack_penalty
                reward -= penalty
                breakdown['backtrack'] = -penalty
        
        # 2. 朝向奖励（条件化：仅当前方安全时才给）
        # 【关键安全机制】避免朝向奖励导致机器人撞向障碍物
        if step_result.get('target_detected', False):
            if 'heading_alignment' in step_result.get('reward_info', {}):
                alignment = step_result['reward_info']['heading_alignment']
                heading_reward = alignment * cfg.heading_reward_scale
                
                # 检查前方是否有障碍物
                # 如果前方有障碍物，抑制朝向奖励
                front_obstacle_dist = self._get_front_obstacle_distance(obstacle_distance)
                heading_suppress_dist = getattr(cfg, 'heading_suppress_distance', 0.8)
                
                if front_obstacle_dist < heading_suppress_dist:
                    # 前方有障碍物时，线性抑制朝向奖励
                    # 障碍物越近，朝向奖励越小（甚至变负）
                    suppress_ratio = front_obstacle_dist / heading_suppress_dist
                    heading_reward *= suppress_ratio
                    
                    # 如果障碍物很近（<0.4m），完全取消朝向奖励
                    # 甚至给予负奖励（鼓励转向避障）
                    if front_obstacle_dist < 0.4:
                        heading_reward = -abs(heading_reward) * 0.5  # 惩罚面向障碍物
                
                reward += heading_reward
                breakdown['heading'] = heading_reward
        
        # 3. 到达目标奖励
        if step_result.get('target_reached', False):
            is_final = (self.current_target_index == self.num_targets - 1 or 
                       step_result.get('task_completed', False))
            
            if is_final:
                # 到达最终目标
                reward += cfg.final_goal_reward
                breakdown['final_goal'] = cfg.final_goal_reward
            else:
                # 到达中间目标
                reward += cfg.waypoint_reward
                breakdown['waypoint'] = cfg.waypoint_reward
        
        # 4. 完成所有目标额外奖励
        if step_result.get('task_completed', False):
            reward += cfg.all_targets_bonus
            breakdown['all_targets'] = cfg.all_targets_bonus
        
        # 注：目标不可见惩罚已移除，因为距离进步奖励通过 confidence_factor 
        # 打折已经区分了目标可见和不可见的情况
        
        # 5. 探索奖励（目标完全未知时，鼓励前进探索）
        if is_using_estimate and estimate_confidence < 0.1:
            # 给予小的前进奖励，鼓励探索
            if 'is_moving_forward' in step_result.get('reward_info', {}):
                if step_result['reward_info']['is_moving_forward']:
                    explore_reward = 0.1
                    reward += explore_reward
                    breakdown['explore'] = explore_reward
        
        # 6. 障碍物惩罚（v10 改进版：分段函数 + 目标感知抑制 + 方向感知 + 通道模式）
        target_distance = step_result.get('target_distance', -1.0)
        
        # 获取配置参数（兼容新旧配置）
        collision_dist = getattr(cfg, 'collision_distance', 0.15)
        danger_dist = getattr(cfg, 'danger_distance', 0.30)
        warning_dist = getattr(cfg, 'warning_distance', 0.60)
        goal_suppress_start = getattr(cfg, 'goal_suppress_start', 1.0)
        goal_suppress_min = getattr(cfg, 'goal_suppress_min_penalty', 0.3)
        
        # 解析障碍物信息（支持 float 或 ObstacleInfo）
        is_corridor = False
        is_narrow = False
        corridor_width = 10.0
        
        if hasattr(obstacle_distance, 'min_distance'):
            # 传入的是 ObstacleInfo 对象
            obs_info = obstacle_distance
            is_corridor = getattr(obs_info, 'is_corridor', False)
            is_narrow = getattr(obs_info, 'is_narrow', False)
            corridor_width = getattr(obs_info, 'corridor_width', 10.0)
            
            # 【v11.1 简化】只使用3D投影检测（更精确）
            # - 基于深度梯度检测障碍物边缘
            # - 根据实际深度计算3D水平偏移，只检测车身宽度内的障碍物
            gradient_min = getattr(obs_info, 'gradient_obstacle_distance', None)
            
            # 使用3D投影距离作为主要检测结果
            if gradient_min is not None and gradient_min < 10.0:
                effective_distance = gradient_min
                # 在通道模式下，可以进一步放宽
                if is_corridor and corridor_width > 0.6:
                    effective_distance = min(effective_distance * 1.1, obs_info.min_distance)
            elif is_corridor:
                # 没有有效检测，使用旧的方向加权方法
                effective_distance = obs_info.get_weighted_min_distance(
                    center_weight=1.0, side_weight=0.1
                )
            elif is_narrow:
                effective_distance = obs_info.get_weighted_min_distance(
                    center_weight=1.0, side_weight=0.3
                )
            else:
                # 正常情况：使用整体最小距离
                effective_distance = obs_info.min_distance
        else:
            # 传入的是简单的 float
            effective_distance = float(obstacle_distance)
        
        # 计算基础障碍物惩罚
        obstacle_penalty = 0.0
        is_collision = False
        
        # 检查是否使用指数衰减模式（v11）
        use_exponential = getattr(cfg, 'use_exponential_penalty', False)
        
        if use_exponential:
            # ============ v11 指数衰减惩罚 ============
            # 优点：远处有轻微惩罚引导提前避障，近处惩罚快速增长，梯度平滑
            # penalty = base * exp(-decay_rate * distance)
            exp_base = getattr(cfg, 'exp_base_penalty', 60.0)
            exp_decay = getattr(cfg, 'exp_decay_rate', 5.0)
            
            import math
            obstacle_penalty = exp_base * math.exp(-exp_decay * effective_distance)
            
            # 碰撞区仍然使用硬底线惩罚（安全保障）
            if effective_distance < collision_dist:
                obstacle_penalty = max(obstacle_penalty, cfg.collision_penalty)
                is_collision = True
        else:
            # ============ v10 分段惩罚（兼容旧模式）============
            if effective_distance < collision_dist:
                # 碰撞区：固定大惩罚
                obstacle_penalty = cfg.collision_penalty
                is_collision = True
            elif effective_distance < danger_dist:
                # 危险区：反比例惩罚（急剧增加）
                epsilon = 0.05
                danger_scale = getattr(cfg, 'danger_penalty_scale', 10.0)
                obstacle_penalty = danger_scale / (effective_distance - collision_dist + epsilon)
                obstacle_penalty = min(obstacle_penalty, cfg.collision_penalty * 0.8)
            elif effective_distance < warning_dist:
                # 警告区：线性惩罚（缓慢增加）
                warning_scale = getattr(cfg, 'warning_penalty_scale', 2.0)
                ratio = (warning_dist - effective_distance) / (warning_dist - danger_dist)
                obstacle_penalty = warning_scale * ratio
            # else: 安全区，惩罚 = 0
        
        # 通道模式额外减免：在通道中，只要能通过就减少惩罚
        corridor_factor = 1.0
        if is_corridor and corridor_width > 0.5:  # 通道宽度足够让机器人通过
            # 通道越宽，惩罚减免越多
            corridor_factor = min(1.0, 0.3 + 0.7 * (corridor_width - 0.5) / 1.0)
            obstacle_penalty *= corridor_factor
        
        # ============ v11.1 惩罚控制机制（防止累积惩罚过大）============
        # 1. 单步惩罚封顶
        max_single_penalty = getattr(cfg, 'max_single_step_penalty', 15.0)
        obstacle_penalty = min(obstacle_penalty, max_single_penalty)
        
        # 2. 连续惩罚衰减（停留在同一位置时惩罚递减）
        dist_tolerance = getattr(cfg, 'obstacle_distance_tolerance', 0.05)
        decay_factor = getattr(cfg, 'consecutive_penalty_decay', 0.7)
        min_ratio = getattr(cfg, 'min_consecutive_ratio', 0.2)
        
        if self._prev_obstacle_distance is not None:
            dist_change = abs(effective_distance - self._prev_obstacle_distance)
            if dist_change < dist_tolerance and obstacle_penalty > 0:
                # 距离几乎没变，说明在原地停留
                self._consecutive_penalty_steps += 1
                # 惩罚递减：第1步100%，第2步70%，第3步49%...直到最低20%
                consecutive_factor = max(min_ratio, decay_factor ** self._consecutive_penalty_steps)
                obstacle_penalty *= consecutive_factor
                breakdown['consecutive_decay'] = consecutive_factor
            else:
                # 位置变化了，重置计数
                self._consecutive_penalty_steps = 0
        
        self._prev_obstacle_distance = effective_distance
        
        # 目标感知抑制：接近目标时减少障碍物惩罚
        # 这解决了"目标贴在墙上"的问题
        suppress_factor = 1.0
        if target_distance > 0 and target_distance < goal_suppress_start:
            # 线性抑制：目标越近，惩罚越小
            suppress_factor = target_distance / goal_suppress_start
            # 但保留最低惩罚（碰撞风险仍然要惩罚）
            if is_collision:
                suppress_factor = max(suppress_factor, goal_suppress_min)
            else:
                suppress_factor = max(suppress_factor, 0.1)  # 非碰撞情况可以抑制更多
        
        # 【已移除】目标切换保护期机制
        # 原因：拐角场景需要模型学习"转弯时也要保持安全距离"
        # 保护期会让模型学到"到达后可以无视障碍物"的坏习惯
        
        # 应用抑制因子后的惩罚（不再有 grace_period_factor）
        final_obstacle_penalty = obstacle_penalty * suppress_factor
        
        if final_obstacle_penalty > 0:
            reward -= final_obstacle_penalty
            breakdown['obstacle'] = -final_obstacle_penalty
        else:
            breakdown['obstacle'] = 0.0
        
        # 记录通道模式信息
        if is_corridor:
            breakdown['corridor_mode'] = True
            breakdown['corridor_width'] = corridor_width
        
        # 碰撞标记（用于回合终止判断等）
        if is_collision and suppress_factor > 0.5:  # 只有在惩罚足够大时才标记碰撞
            breakdown['collision'] = -cfg.collision_penalty * suppress_factor
        else:
            breakdown['collision'] = 0.0
        
        # 9. 时间惩罚
        reward -= cfg.time_penalty
        breakdown['time'] = -cfg.time_penalty
        
        return reward, breakdown
    
    def get_status_string(self) -> str:
        """获取状态字符串（用于显示，使用英文避免乱码）"""
        if self._state is None:
            return "Not initialized"
        
        if self._state.completed:
            return f"Done! {self.targets_reached}/{self.num_targets} targets"
        
        return (f"Target {self.current_target_index + 1}/{self.num_targets} "
                f"(ID:{self.current_target_id}) | "
                f"Completed: {self.targets_reached}")
    
    def get_statistics(self) -> Dict[str, Any]:
        """获取任务统计信息"""
        if self._state is None:
            return {}
        
        return {
            'num_targets': self.num_targets,
            'targets_reached': self.targets_reached,
            'current_index': self.current_target_index,
            'total_steps': self._state.total_steps,
            'completed': self._state.completed,
            'progress': self.progress,
            'per_target_stats': [
                {
                    'aruco_id': t.aruco_id,
                    'reached': t.reached,
                    'reach_step': t.reach_step,
                    'min_distance': t.min_distance if t.min_distance < float('inf') else -1,
                }
                for t in self._state.targets
            ]
        }
