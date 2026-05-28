"""
Jackal DreamerV3 离线训练模块

独立于 DreamerV3 源码的自定义训练代码。
"""

from .data_loader import load_offline_data, convert_episode
from .trainer import OfflineTrainer
from .configs import JACKAL_CONFIGS

__all__ = [
    'load_offline_data',
    'convert_episode', 
    'OfflineTrainer',
    'JACKAL_CONFIGS',
]
