"""
损失函数模块：FocalLoss + CenterLoss。
Loss functions module: FocalLoss + CenterLoss.

FocalLoss 用于解决类别不平衡问题，让模型聚焦困难样本。
CenterLoss 用于缩小同类样本在特征空间中的距离。

FocalLoss addresses class imbalance by focusing on hard examples.
CenterLoss reduces intra-class variance in feature space.

使用方式 / Usage:
    from losses import FocalLoss, CenterLoss
    focal = FocalLoss(gamma=2.0)
    center = CenterLoss(num_classes=9, feat_dim=1792)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """
    Focal Loss — 聚焦困难样本的损失函数。
    Focal Loss — Loss function that focuses on hard-to-classify examples.

    对置信度高的样本（简单样本）降低权重，对置信度低的样本（困难样本）保持高权重。
    gamma 越大，对困难样本的聚焦越强，简单样本的权重衰减越快。

    Down-weights well-classified (easy) examples and keeps high weights
    on poorly-classified (hard) examples. Larger gamma increases focus
    on hard examples.

    论文 / Paper: Lin et al., "Focal Loss for Dense Object Detection" (2017).

    Args:
        gamma: 聚焦参数，默认 2.0 / Focusing parameter, default 2.0.
               gamma=0 时退化为标准交叉熵 / Reduces to standard CE when gamma=0.

    Inputs:
        logits:  模型输出 (N, C)，未经 softmax / Raw model outputs (N, C).
        targets: 目标类别 (N,) / Ground-truth class indices (N,).

    Returns:
        标量损失值 / Scalar loss value.
    """

    def __init__(self, gamma: float = 2.0) -> None:
        super().__init__()
        self.gamma: float = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        前向传播：计算 Focal Loss。
        Forward pass: compute Focal Loss.

        Args:
            logits:  模型原始输出 (N, C) / Raw logits (N, C).
            targets: 目标标签 (N,) / Target labels (N,).

        Returns:
            平均损失 / Mean loss.
        """
        ce: torch.Tensor = F.cross_entropy(logits, targets, reduction="none")
        pt: torch.Tensor = torch.exp(-ce)
        focal_weight: torch.Tensor = (1 - pt) ** self.gamma
        return (focal_weight * ce).mean()


class CenterLoss(nn.Module):
    """
    Center Loss — 特征空间类内聚集损失。
    Center Loss — Intra-class compactness loss in feature space.

    为每个类别维护一个可学习的中心向量，训练时将同类样本的特征
    拉向该类的中心，配合交叉熵或 FocalLoss 使用可以实现"分类准
    + 特征分得开"的双重目标。

    Maintains a learnable center vector per class. During training,
    pulls same-class sample features toward their class center.
    Combined with FocalLoss, achieves both accurate classification
    and discriminative features.

    论文 / Paper: Wen et al., "A Discriminative Feature Learning Approach
    for Deep Face Recognition" (ECCV 2016).

    Args:
        num_classes: 类别数量 / Number of classes.
        feat_dim:    特征向量维度 / Feature vector dimensionality.

    Inputs:
        features: 样本特征 (N, feat_dim) / Sample features (N, feat_dim).
        targets:  目标类别 (N,) / Ground-truth class indices (N,).

    Returns:
        标量损失值 / Scalar loss value.
    """

    def __init__(self, num_classes: int, feat_dim: int) -> None:
        super().__init__()
        self.num_classes: int = num_classes
        self.feat_dim: int = feat_dim
        self.centers: nn.Parameter = nn.Parameter(
            torch.randn(num_classes, feat_dim),
        )

    def forward(
        self, features: torch.Tensor, targets: torch.Tensor,
    ) -> torch.Tensor:
        """
        前向传播：计算 Center Loss。
        Forward pass: compute Center Loss.

        Args:
            features: 样本特征向量 (N, feat_dim) / Feature vectors (N, feat_dim).
            targets:  目标标签 (N,) / Target labels (N,).

        Returns:
            特征到类中心的均方误差 / MSE between features and class centers.
        """
        centers: torch.Tensor = self.centers[targets]
        return F.mse_loss(features, centers.detach())
