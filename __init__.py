"""
KD-RANEH: Knowledge Distillation enhanced Radial Adaptive Node Embedding Hashing
基于知识蒸馏增强的径向自适应跨模态哈希方法

本项目实现了融合RANEH与LCDH优势的跨模态哈希框架
"""

__version__ = "1.0.0"
__author__ = "KD-RANEH Research Team"

from .fastkan import FastKAN, FastKANLayer
from .teacher import TeacherNetwork
from .student import StudentNetwork
from .losses import KDRAneHLoss
from .dataset import CrossModalDataset
from .trainer import Trainer

__all__ = [
    "FastKAN",
    "FastKANLayer",
    "TeacherNetwork",
    "StudentNetwork",
    "KDRAneHLoss",
    "CrossModalDataset",
    "Trainer",
]