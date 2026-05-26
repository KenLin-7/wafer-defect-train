"""
损失函数：FocalLoss + CenterLoss。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """
    Focal Loss — 聚焦困难样本。

    对置信度高的样本（简单）降低权重，对置信度低的样本（困难）保持高权重。
    gamma 越大，对困难样本的聚焦越强。

    Args:
        gamma: 聚焦参数，默认 2.0。
    """

    def __init__(self, gamma: float = 2.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce)
        return ((1 - pt) ** self.gamma * ce).mean()


class CenterLoss(nn.Module):
    """
    Center Loss — 特征空间类内聚集。

    为每个类别维护一个中心向量，训练时将样本特征拉向自己的类中心。
    配合 FocalLoss 使用，实现"分类准 + 特征分得开"的双重目标。

    Args:
        num_classes: 类别数量。
        feat_dim:    特征向量维度。
    """

    def __init__(self, num_classes: int, feat_dim: int):
        super().__init__()
        self.centers = nn.Parameter(torch.randn(num_classes, feat_dim))

    def forward(self, features: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        centers = self.centers[targets]
        return F.mse_loss(features, centers.detach())
