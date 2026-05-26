"""
配置文件：所有训练参数集中管理。

使用方式：
    from config import Config
    cfg = Config()
    cfg.epochs = 200
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Config:
    """晶圆缺陷分类训练的全部配置参数。"""

    # ── 数据 ──
    data_dir: str = "dataset"
    output_dir: str = "output"
    image_size: int = 224
    num_workers: int = 4

    # ── 模型 ──
    model_name: str = "efficientnet-b4"
    attention: str = "cbam"            # cbam / eca / none
    pretrained: bool = True
    dropout: float = 0.3
    num_classes: int = 0               # 自动检测

    # ── 训练 ──
    epochs: int = 100
    batch_size: int = 32
    lr: float = 1e-4
    weight_decay: float = 1e-4
    focal_gamma: float = 2.0
    center_loss_weight: float = 0.1

    # ── 学习率调度 ──
    scheduler: str = "cosine"          # cosine / step / none

    # ── 早停 ──
    early_stopping: bool = True
    patience: int = 15                 # 连续 N 个 epoch 无改善则停止

    # ── 聚类分组划分 ──
    use_cluster_split: bool = True
    n_clusters: int = 5

    # ── SegMix 增强 ──
    use_segmix: bool = False
    segmix_per_class: int = 200

    # ── 梯度裁剪 ──
    grad_clip: float = 1.0

    # ── 随机种子 ──
    seed: int = 42
