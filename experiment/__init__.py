"""
实验框架：MB-Guided MF Update 模型评估

模块：
- models: 模型实现（Hybrid 和 Moran）
- data_loader: 数据加载器
- utils: 工具函数
- experiment_1_recovery: 模型恢复实验
- experiment_2_behavior: 行为比较实验
- experiment_3_fitting: 真实数据拟合实验
"""

__version__ = '1.0.0'
__author__ = 'Your Name'

from . import models
from . import data_loader
from . import utils

__all__ = ['models', 'data_loader', 'utils']





