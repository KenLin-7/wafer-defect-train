"""
模型定义：注意力模块 + EfficientNet 分类器。
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


# ═══════════════════════════════════════
#  注意力模块
# ═══════════════════════════════════════

class CBAM(nn.Module):
    """
    CBAM：通道注意力 + 空间注意力。

    通道注意力 → 学"看什么特征"（哪些通道重要）。
    空间注意力 → 学"看哪个位置"（图片哪块区域重要）。
    所有权重训练过程中自动学习。

    Args:
        channels:  输入特征通道数。
        reduction: 通道注意力的降维比例。
    """

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        mid = max(channels // reduction, 8)
        self.channel_mlp = nn.Sequential(
            nn.Linear(channels, mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels, bias=False),
        )
        self.spatial_conv = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape

        # 通道注意力
        avg_c = F.adaptive_avg_pool2d(x, 1).view(b, c)
        max_c = x.amax(dim=(2, 3))
        ch_att = torch.sigmoid(
            self.channel_mlp(avg_c) + self.channel_mlp(max_c)
        ).view(b, c, 1, 1)
        x = x * ch_att

        # 空间注意力
        avg_s = x.mean(dim=1, keepdim=True)
        max_s = x.amax(dim=1, keepdim=True)
        sp_att = torch.sigmoid(
            self.spatial_conv(torch.cat([avg_s, max_s], dim=1))
        )
        x = x * sp_att
        return x


class ECA(nn.Module):
    """
    ECA：高效通道注意力，无降维。
    """

    def __init__(self, channels: int, gamma: int = 2, b: int = 1):
        super().__init__()
        k = int(abs((math.log2(channels) + b) / gamma))
        k = k if k % 2 else k + 1
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=k // 2, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.adaptive_avg_pool2d(x, 1).squeeze(-1).transpose(-1, -2)
        y = torch.sigmoid(self.conv(y)).transpose(-1, -2).unsqueeze(-1)
        return x * y


def build_attention(name: str, channels: int) -> nn.Module:
    """根据名称创建注意力模块。"""
    if name == "cbam":
        return CBAM(channels)
    elif name == "eca":
        return ECA(channels)
    return nn.Identity()


# ═══════════════════════════════════════
#  主模型
# ═══════════════════════════════════════

class WaferClassifier(nn.Module):
    """
    EfficientNet + 注意力 + 分类头。

    结构：图片 → EfficientNet骨干 → 注意力模块 → 池化 → 分类

    Args:
        num_classes: 类别数量。
        model_name:  EfficientNet 版本 (b0~b7)。
        attention:   注意力类型 (cbam / eca / none)。
        pretrained:  是否加载 ImageNet 预训练权重。
        dropout:     分类头 Dropout 概率。
    """

    def __init__(
        self,
        num_classes: int,
        model_name: str = "efficientnet-b4",
        attention: str = "cbam",
        pretrained: bool = True,
        dropout: float = 0.3,
    ):
        super().__init__()
        from efficientnet_pytorch import EfficientNet

        self.backbone = (
            EfficientNet.from_pretrained(model_name)
            if pretrained
            else EfficientNet.from_name(model_name)
        )
        feat_dim = self.backbone._fc.in_features
        self.attention = build_attention(attention, feat_dim)
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(feat_dim, num_classes),
        )
        self.feat_dim = feat_dim

    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        feat_map = self.backbone.extract_features(x)
        feat_map = self.attention(feat_map)
        features = F.adaptive_avg_pool2d(feat_map, 1).flatten(1)
        logits = self.classifier(features)
        return (logits, features) if return_features else logits
