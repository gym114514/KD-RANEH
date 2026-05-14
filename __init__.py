"""
KD-RANEH: Knowledge Distillation enhanced Radial Adaptive Node Embedding Hashing
基于知识蒸馏增强的径向自适应跨模态哈希方法

本项目实现了融合RANEH与LCDH优势的跨模态哈希框架
"""

__version__ = "1.0.0"
__author__ = "KD-RANEH Research Team"

from .models.fastkan import FastKAN, FastKANLayer
from .models.teacher import TeacherNetwork
from .models.student import StudentNetwork
from .models.losses import KDRAneHLoss
from .data.dataset import CrossModalDataset
from .utils.trainer import KD_RANEHTrainer as Trainer

__all__ = [
    "FastKAN",
    "FastKANLayer",
    "TeacherNetwork",
    "StudentNetwork",
    "KDRAneHLoss",
    "CrossModalDataset",
    "Trainer",
]