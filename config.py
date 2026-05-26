"""
配置模块：训练参数集中管理。
Configuration module: centralized training parameters.

所有超参数和路径配置统一在此定义，避免散落在各文件中。
All hyperparameters and path configurations are defined here
to avoid scattering across files.

使用方式 / Usage:
    from config import Config
    cfg = Config()
    cfg.epochs = 200
"""

from dataclasses import dataclass
from typing import Optional


@dataclass
class Config:
    """
    晶圆缺陷分类训练的全部配置参数。
    All configuration parameters for wafer defect classification training.

    Attributes:
        data_dir:          数据集根目录路径 / Root directory of the dataset.
        output_dir:        模型和日志输出目录 / Output directory for models and logs.
        image_size:        输入图片尺寸 / Input image size (square).
        num_workers:       DataLoader 工作进程数 / Number of DataLoader worker processes.
        model_name:        EfficientNet 版本 / EfficientNet variant (b0~b7).
        attention:         注意力模块类型 / Attention module type (cbam / eca / none).
        pretrained:        是否使用 ImageNet 预训练权重 / Whether to use ImageNet pretrained weights.
        dropout:           分类头 Dropout 概率 / Dropout probability for the classifier head.
        num_classes:       类别数量，0 表示自动检测 / Number of classes; 0 means auto-detect.
        epochs:            训练轮数 / Number of training epochs.
        batch_size:        批大小 / Batch size.
        lr:                初始学习率 / Initial learning rate.
        weight_decay:      权重衰减 / Weight decay (L2 regularization).
        focal_gamma:       Focal Loss 的 gamma 参数 / Gamma parameter for Focal Loss.
        center_loss_weight:Center Loss 权重 / Weight for Center Loss.
        scheduler:         学习率调度策略 / Learning rate scheduler type (cosine / step / none).
        early_stopping:    是否启用早停 / Whether to enable early stopping.
        patience:          早停耐心值 / Early stopping patience (epochs without improvement).
        use_cluster_split: 是否使用聚类划分 / Whether to use cluster-based train/val split.
        n_clusters:        聚类数 / Number of clusters for cluster-based split.
        use_segmix:        是否使用 SegMix 增强 / Whether to use SegMix augmentation.
        segmix_per_class:  每类增强图片数 / Number of augmented images per class for SegMix.
        grad_clip:         梯度裁剪阈值 / Gradient clipping max norm (0 = disabled).
        seed:              随机种子 / Random seed for reproducibility.
    """

    # ── 数据 / Data ──
    data_dir: str = "dataset"
    output_dir: str = "output"
    image_size: int = 224
    num_workers: int = 4

    # ── 模型 / Model ──
    model_name: str = "efficientnet-b4"
    attention: str = "cbam"                # cbam / eca / none
    pretrained: bool = True
    dropout: float = 0.3
    num_classes: int = 0                   # 自动检测 / auto-detect

    # ── 训练 / Training ──
    epochs: int = 100
    batch_size: int = 32
    lr: float = 1e-4
    weight_decay: float = 1e-4
    focal_gamma: float = 2.0
    center_loss_weight: float = 0.1

    # ── 学习率调度 / LR Scheduler ──
    scheduler: str = "cosine"              # cosine / step / none

    # ── 早停 / Early Stopping ──
    early_stopping: bool = True
    patience: int = 15

    # ── 聚类分组划分 / Cluster Split ──
    use_cluster_split: bool = True
    n_clusters: int = 5

    # ── SegMix 增强 / SegMix Augmentation ──
    use_segmix: bool = False
    segmix_per_class: int = 200

    # ── 梯度裁剪 / Gradient Clipping ──
    grad_clip: float = 1.0

    # ── 随机种子 / Random Seed ──
    seed: int = 42
