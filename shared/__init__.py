"""
共享模块

包含 ROS2 进程和 JAX 推理进程共用的代码。
"""

# 只导入 config（不需要额外依赖）
from .config import SharedConfig, load_shared_config

# protocol 模块需要 msgpack，延迟导入
# 使用时请直接: from shared.protocol import ...

__all__ = [
    'SharedConfig',
    'load_shared_config',
]
