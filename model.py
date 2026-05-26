"""
模型定义模块：注意力机制 + EfficientNet 分类器。
Model definition module: attention mechanisms + EfficientNet classifier.

包含 CBAM、ECA 注意力模块和基于 EfficientNet 的晶圆缺陷分类模型。
Contains CBAM, ECA attention modules and an EfficientNet-based wafer defect classifier.

结构概览 / Architecture overview:
    图片 / Image
      → EfficientNet 骨干 / Backbone
      → 注意力模块 / Attention Module (CBAM / ECA)
      → 全局平均池化 / Global Average Pooling
      → Dropout + 全连接分类头 / Dropout + FC Classifier Head

使用方式 / Usage:
    from model import WaferClassifier
    model = WaferClassifier(num_classes=9, model_name="efficientnet-b4", attention="cbam")
"""

import math
import logging
from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger("wafer")


# ═══════════════════════════════════════════════════════════
#  注意力模块 / Attention Modules
# ═══════════════════════════════════════════════════════════

class CBAM(nn.Module):
    """
    CBAM：通道注意力 + 空间注意力模块。
    CBAM: Convolutional Block Attention Module (Channel + Spatial).

    通道注意力学习"看什么特征"（哪些通道重要），
    空间注意力学习"看哪个位置"（图片哪块区域重要），
    所有权重在训练过程中自动学习。

    Channel attention learns "what features to look at" (which channels matter).
    Spatial attention learns "where to look" (which spatial regions matter).
    All weights are learned automatically during training.

    论文 / Paper: Woo et al., "CBAM: Convolutional Block Attention Module" (ECCV 2018).

    Args:
        channels:  输入特征通道数 / Number of input feature channels.
        reduction: 通道注意力的降维比例 / Channel reduction ratio.
    """

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        mid: int = max(channels // reduction, 8)
        self.channel_mlp: nn.Sequential = nn.Sequential(
            nn.Linear(channels, mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels, bias=False),
        )
        self.spatial_conv: nn.Conv2d = nn.Conv2d(
            2, 1, kernel_size=7, padding=3, bias=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播：依次应用通道注意力和空间注意力。
        Forward: apply channel attention then spatial attention.

        Args:
            x: 输入特征图 (B, C, H, W) / Input feature map.

        Returns:
            注意力加权后的特征图 / Attention-weighted feature map.
        """
        b: int
        c: int
        h: int
        w: int
        b, c, h, w = x.shape

        # 通道注意力 / Channel attention
        avg_c: torch.Tensor = F.adaptive_avg_pool2d(x, 1).view(b, c)
        max_c: torch.Tensor = x.amax(dim=(2, 3))
        ch_att: torch.Tensor = torch.sigmoid(
            self.channel_mlp(avg_c) + self.channel_mlp(max_c),
        ).view(b, c, 1, 1)
        x = x * ch_att

        # 空间注意力 / Spatial attention
        avg_s: torch.Tensor = x.mean(dim=1, keepdim=True)
        max_s: torch.Tensor = x.amax(dim=1, keepdim=True)
        sp_att: torch.Tensor = torch.sigmoid(
            self.spatial_conv(torch.cat([avg_s, max_s], dim=1)),
        )
        x = x * sp_att
        return x


class ECA(nn.Module):
    """
    ECA：高效通道注意力模块，无降维。
    ECA: Efficient Channel Attention, no dimensionality reduction.

    通过 1D 卷积捕获跨通道交互，比 SE 模块更轻量。
    Uses 1D convolution for cross-channel interaction,
    lighter than SE blocks.

    论文 / Paper: Wang et al., "ECA-Net: Efficient Channel Attention" (CVPR 2020).

    Args:
        channels: 输入通道数 / Number of input channels.
        gamma:    核大小计算参数 / Kernel size calculation parameter.
        b:        核大小计算偏移 / Kernel size calculation bias.
    """

    def __init__(self, channels: int, gamma: int = 2, b: int = 1) -> None:
        super().__init__()
        k: int = int(abs((math.log2(channels) + b) / gamma))
        k = k if k % 2 else k + 1
        self.conv: nn.Conv1d = nn.Conv1d(
            1, 1, kernel_size=k, padding=k // 2, bias=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播：高效通道注意力加权。
        Forward: efficient channel attention weighting.

        Args:
            x: 输入特征图 (B, C, H, W) / Input feature map.

        Returns:
            注意力加权后的特征图 / Attention-weighted feature map.
        """
        y: torch.Tensor = (
            F.adaptive_avg_pool2d(x, 1).squeeze(-1).transpose(-1, -2)
        )
        y = torch.sigmoid(self.conv(y)).transpose(-1, -2).unsqueeze(-1)
        return x * y


def build_attention(name: str, channels: int) -> nn.Module:
    """
    根据名称创建注意力模块。
    Create an attention module by name.

    Args:
        name:     注意力类型 (cbam / eca / none) / Attention type.
        channels: 输入通道数 / Number of input channels.

    Returns:
        对应的注意力模块 / Corresponding attention module.
    """
    if name == "cbam":
        return CBAM(channels)
    elif name == "eca":
        return ECA(channels)
    return nn.Identity()


# ═══════════════════════════════════════════════════════════
#  主模型 / Main Model
# ═══════════════════════════════════════════════════════════

class WaferClassifier(nn.Module):
    """
    基于 EfficientNet 的晶圆缺陷分类模型。
    EfficientNet-based wafer defect classification model.

    结构 / Architecture:
        图片 / Image
          → EfficientNet 骨干特征提取 / Backbone feature extraction
          → 注意力模块 / Attention module
          → 全局平均池化 / Global average pooling
          → Dropout + 线性分类 / Dropout + Linear classification

    支持 return_features=True 返回特征向量，用于 Center Loss。
    Supports return_features=True to return feature vectors for Center Loss.

    Args:
        num_classes: 类别数量 / Number of output classes.
        model_name:  EfficientNet 版本 (b0~b7) / EfficientNet variant.
        attention:   注意力类型 (cbam / eca / none) / Attention type.
        pretrained:  是否加载 ImageNet 预训练权重 / Use ImageNet pretrained weights.
        dropout:     分类头 Dropout 概率 / Dropout probability.

    Example::

        model = WaferClassifier(num_classes=9, attention="cbam")
        logits = model(images)                        # 仅分类 / Classification only
        logits, feats = model(images, return_features=True)  # 分类 + 特征 / Classification + features
    """

    def __init__(
        self,
        num_classes: int,
        model_name: str = "efficientnet-b4",
        attention: str = "cbam",
        pretrained: bool = True,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        from efficientnet_pytorch import EfficientNet

        self.model_name: str = model_name
        self.attention_name: str = attention

        # 骨干网络 / Backbone
        if pretrained:
            self.backbone = EfficientNet.from_pretrained(model_name)
        else:
            self.backbone = EfficientNet.from_name(model_name)

        feat_dim: int = self.backbone._fc.in_features
        self.feat_dim: int = feat_dim

        # 注意力 / Attention
        self.attention: nn.Module = build_attention(attention, feat_dim)

        # 分类头 / Classifier head
        self.classifier: nn.Sequential = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(feat_dim, num_classes),
        )

    def forward(
        self,
        x: torch.Tensor,
        return_features: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        前向传播。
        Forward pass.

        Args:
            x:               输入图片张量 (B, 3, H, W) / Input image tensor.
            return_features: 是否同时返回特征向量 / Whether to return feature vectors.

        Returns:
            若 return_features=False: logits (B, num_classes)
            若 return_features=True:  (logits, features)
            --
            If return_features=False: logits (B, num_classes).
            If return_features=True:  (logits, features).
        """
        feat_map: torch.Tensor = self.backbone.extract_features(x)
        feat_map = self.attention(feat_map)
        features: torch.Tensor = F.adaptive_avg_pool2d(feat_map, 1).flatten(1)
        logits: torch.Tensor = self.classifier(features)

        if return_features:
            return logits, features
        return logits
