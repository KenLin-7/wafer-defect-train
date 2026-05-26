"""
================================================================
 晶圆缺陷分类训练框架 v2
 EfficientNet + 注意力机制 + Focal Loss + 聚类分组 + SegMix增强
================================================================

 解决的问题：
   1. 训练准确率高但实际使用低 → 聚类分组划分，防止数据泄露
   2. 两种缺陷太相似 → CBAM注意力 + Focal Loss 聚焦困难样本
   3. 换晶圆就不认识 → SegMix 把缺陷贴到不同背景训练

 使用方式：
   python train.py --data_dir your_data/

 数据目录结构：
   your_data/
   ├── scratch/         # 划痕缺陷
   │   ├── 001.jpg
   │   └── ...
   ├── particle/        # 颗粒缺陷
   │   └── ...
   └── stain/           # 污渍缺陷
       └── ...
================================================================
"""

import os
import math
import random
import argparse
import numpy as np
import cv2
from pathlib import Path
from tqdm import tqdm
from collections import Counter

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split


# ╔══════════════════════════════════════════════════════════╗
# ║  第一部分：注意力模块                                      ║
# ║  让模型学会"看哪里"和"看什么"                               ║
# ╚══════════════════════════════════════════════════════════╝

class CBAM(nn.Module):
    """
    CBAM 注意力 = 通道注意力 + 空间注意力

    通道注意力：学"看什么特征"
      - 每个特征通道得到一个 0~1 的重要程度分数
      - 重要的通道被放大，不重要的被抑制

    空间注意力：学"看图片的哪个位置"
      - 每个空间位置得到一个 0~1 的重要程度分数
      - 缺陷区域被放大，背景被抑制

    所有权重都是模型在训练中自动学出来的，不需要手动指定
    """

    def __init__(self, channels, reduction=16):
        super().__init__()
        # 通道注意力
        self.channel_pool = nn.AdaptiveAvgPool2d(1)  # 压缩到 1x1
        self.channel_mlp = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
        )
        # 空间注意力
        self.spatial_conv = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)

    def forward(self, x):
        b, c, h, w = x.shape

        # --- 通道注意力 ---
        avg_pool = self.channel_pool(x).view(b, c)       # (B, C)
        max_pool = x.amax(dim=(2, 3))                     # (B, C)
        ch_att = torch.sigmoid(
            self.channel_mlp(avg_pool) + self.channel_mlp(max_pool)
        ).view(b, c, 1, 1)                                 # (B, C, 1, 1)
        x = x * ch_att

        # --- 空间注意力 ---
        avg_spatial = x.mean(dim=1, keepdim=True)          # (B, 1, H, W)
        max_spatial = x.amax(dim=1, keepdim=True)          # (B, 1, H, W)
        sp_att = torch.sigmoid(
            self.spatial_conv(torch.cat([avg_spatial, max_spatial], dim=1))
        )                                                   # (B, 1, H, W)
        x = x * sp_att

        return x


class ECA(nn.Module):
    """轻量级通道注意力，无降维，只加几行代码"""
    def __init__(self, channels, gamma=2, b=1):
        super().__init__()
        k = int(abs((math.log2(channels) + b) / gamma))
        k = k if k % 2 else k + 1
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=k // 2, bias=False)

    def forward(self, x):
        y = F.adaptive_avg_pool2d(x, 1).squeeze(-1).transpose(-1, -2)  # (B,1,C)
        y = torch.sigmoid(self.conv(y)).transpose(-1, -2).unsqueeze(-1) # (B,C,1,1)
        return x * y


# ╔══════════════════════════════════════════════════════════╗
# ║  第二部分：主模型                                          ║
# ║  EfficientNet 骨干 + 注意力 + 分类头                       ║
# ╚══════════════════════════════════════════════════════════╝

class WaferClassifier(nn.Module):
    """
    完整模型结构：

    输入图片
        ↓
    EfficientNet 骨干（预训练权重）
        ↓ 提取特征图 (B, C, H, W)
    CBAM 注意力（聚焦缺陷区域）
        ↓
    全局平均池化 → 展平
        ↓
    Dropout → 全连接层
        ↓
    输出：各类别的分数
    """

    def __init__(self, num_classes, model_name='efficientnet-b4',
                 attention='cbam', pretrained=True):
        super().__init__()

        from efficientnet_pytorch import EfficientNet

        # 加载骨干网络
        if pretrained:
            self.backbone = EfficientNet.from_pretrained(model_name)
        else:
            self.backbone = EfficientNet.from_name(model_name)

        # 获取最后一层特征通道数
        feat_dim = self.backbone._fc.in_features

        # 注意力模块
        if attention == 'cbam':
            self.attention = CBAM(feat_dim)
        elif attention == 'eca':
            self.attention = ECA(feat_dim)
        else:
            self.attention = nn.Identity()

        # 分类头
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(feat_dim, num_classes),
        )

        self.feat_dim = feat_dim

    def forward(self, x, return_features=False):
        # 1. 骨干网络提取特征
        feat_map = self.backbone.extract_features(x)       # (B, C, H, W)

        # 2. 注意力
        feat_map = self.attention(feat_map)

        # 3. 全局池化
        features = F.adaptive_avg_pool2d(feat_map, 1).flatten(1)  # (B, C)

        # 4. 分类
        logits = self.classifier(features)

        if return_features:
            return logits, features
        return logits


# ╔══════════════════════════════════════════════════════════╗
# ║  第三部分：损失函数                                        ║
# ╚══════════════════════════════════════════════════════════╝

class FocalLoss(nn.Module):
    """
    Focal Loss：让模型聚焦"分不清的样本"

    原理：
      - 普通交叉熵：所有样本一视同仁
      - Focal Loss：
          模型对某样本很确定（pt接近1）→ loss权重接近0 → 不学了
          模型对某样本很犹豫（pt接近0）→ loss权重接近1 → 重点学
      - 效果：两种相似缺陷总是分错 → Focal Loss 自动加大这些样本的梯度
    """

    def __init__(self, gamma=2.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, logits, targets):
        ce = F.cross_entropy(logits, targets, reduction='none')
        pt = torch.exp(-ce)  # 模型对正确类别的置信度
        focal_weight = (1 - pt) ** self.gamma  # 越不确定权重越大
        return (focal_weight * ce).mean()


class CenterLoss(nn.Module):
    """
    Center Loss：让同类缺陷在特征空间中聚集，不同类推开

    原理：
      - 为每个类别维护一个"中心点"
      - 训练时把每个样本的特征往自己的类中心拉
      - 效果：两种相似缺陷在特征空间中被分开
    """

    def __init__(self, num_classes, feat_dim):
        super().__init__()
        self.centers = nn.Parameter(torch.randn(num_classes, feat_dim))

    def forward(self, features, targets):
        batch_centers = self.centers[targets]
        return F.mse_loss(features, batch_centers.detach())


# ╔══════════════════════════════════════════════════════════╗
# ║  第四部分：数据集                                          ║
# ╚══════════════════════════════════════════════════════════╝

class WaferDataset(Dataset):
    """晶圆缺陷图片数据集"""

    def __init__(self, image_paths, labels, transform=None):
        self.paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, self.labels[idx]


def build_transforms(mode='train', img_size=224):
    """
    训练时的数据增强（强）
      - 大幅随机裁剪：逼模型关注缺陷而非背景
      - 旋转/翻转：晶圆缺陷没有固定方向
      - 颜色抖动：模拟不同照明条件
      - 随机擦除：防止模型记住背景
    """
    if mode == 'train':
        return transforms.Compose([
            transforms.RandomResizedCrop(img_size, scale=(0.5, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(180),
            transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3),
            transforms.GaussianBlur(kernel_size=3),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            transforms.RandomErasing(p=0.2, scale=(0.02, 0.15)),
        ])
    else:
        return transforms.Compose([
            transforms.Resize(img_size),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])


# ╔══════════════════════════════════════════════════════════╗
# ║  第五部分：聚类分组划分（解决数据泄露）                      ║
# ╚══════════════════════════════════════════════════════════╝

def cluster_based_split(image_paths, labels, n_clusters=5, val_ratio=0.2):
    """
    按图片特征聚类划分训练/验证集

    为什么要聚类划分？
      - 如果同一张晶圆的图片同时出现在训练集和验证集
      - 模型会记住晶圆背景，而不是学会识别缺陷
      - 聚类分组后，相似背景的图片归到同一组
      - 训练集和验证集使用不同的组 → 真正验证泛化能力

    流程：
      所有图片 → 预训练模型提取特征 → PCA降维 → K-Means聚类
      → 按组划分：80%组训练，20%组验证
    """
    print("\n" + "─" * 50)
    print("🔍 聚类分组划分训练/验证集")
    print("─" * 50)

    # 用轻量模型提取特征（不需要GPU，CPU就行）
    from efficientnet_pytorch import EfficientNet
    feat_extractor = EfficientNet.from_pretrained('efficientnet-b0')
    feat_extractor.eval()

    feat_transform = transforms.Compose([
        transforms.Resize(224),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    print("  提取图片特征...")
    all_features = []
    with torch.no_grad():
        for path in tqdm(image_paths, desc="  特征提取"):
            img = Image.open(path).convert('RGB')
            tensor = feat_transform(img).unsqueeze(0)
            feat = feat_extractor(tensor).numpy().flatten()
            all_features.append(feat)

    features = np.array(all_features)

    # PCA 降维
    n_comp = min(100, features.shape[1], features.shape[0])
    reduced = PCA(n_components=n_comp, random_state=42).fit_transform(features)

    # K-Means 聚类
    n_cl = min(n_clusters, len(set(labels)) * 2, len(image_paths))
    cluster_ids = KMeans(n_clusters=n_cl, random_state=42, n_init=10).fit_predict(reduced)

    # 按组划分
    unique_groups = np.unique(cluster_ids)
    train_groups = set(random.sample(list(unique_groups), k=int(len(unique_groups) * (1 - val_ratio))))

    train_idx = [i for i, g in enumerate(cluster_ids) if g in train_groups]
    val_idx   = [i for i, g in enumerate(cluster_ids) if g not in train_groups]

    # 如果验证集为空，退回随机划分
    if len(val_idx) < 5:
        print("  ⚠️ 聚类分组后验证集太小，回退到随机划分")
        train_idx, val_idx = train_test_split(
            range(len(image_paths)), test_size=val_ratio,
            random_state=42, stratify=labels
        )

    train_paths = [image_paths[i] for i in train_idx]
    train_labels = [labels[i] for i in train_idx]
    val_paths   = [image_paths[i] for i in val_idx]
    val_labels  = [labels[i] for i in val_idx]

    print(f"  ✅ 完成：训练集 {len(train_paths)} 张 ({len(train_groups)} 组) "
          f"| 验证集 {len(val_paths)} 张 ({n_cl - len(train_groups)} 组)")
    print("─" * 50)

    return train_paths, train_labels, val_paths, val_labels


# ╔══════════════════════════════════════════════════════════╗
# ║  第六部分：SegMix 数据增强（解决换晶圆不认识）               ║
# ╚══════════════════════════════════════════════════════════╝

def segmix_augment(train_paths, train_labels, num_classes, aug_per_class=200, output_dir="segmix_output"):
    """
    SegMix 增强：从缺陷图中抠出缺陷，贴到不同背景上

    流程：
      1. 读取缺陷图片
      2. 用边缘检测 + 形态学操作找到缺陷区域 mask
      3. 抠出缺陷（带边缘模糊过渡）
      4. 随机选一张其他图片作为背景
      5. 把缺陷贴到背景的随机位置（随机缩放、旋转）
      6. 平滑混合保存

    效果：
      - 模型见过各种背景上的缺陷 → 换晶圆也能识别
      - 增加每个类别的样本量 → 缓解长尾分布
    """
    print("\n" + "─" * 50)
    print("🔄 SegMix 数据增强")
    print("─" * 50)

    # 按类别分组
    by_class = {c: [] for c in range(num_classes)}
    for p, l in zip(train_paths, train_labels):
        by_class[l].append(p)

    aug_paths = []
    aug_labels = []

    for cls_id in range(num_classes):
        cls_dir = os.path.join(output_dir, str(cls_id))
        os.makedirs(cls_dir, exist_ok=True)

        src_list = by_class[cls_id]
        if len(src_list) == 0:
            continue

        # 其他类图片作为背景池
        bg_pool = []
        for c in range(num_classes):
            if c != cls_id:
                bg_pool.extend(by_class[c])
        if not bg_pool:
            bg_pool = src_list

        n_aug = min(aug_per_class, max(len(v) for v in by_class.values()) if by_class else 100)

        for i in tqdm(range(n_aug), desc=f"  类别 {cls_id}"):
            # 随机选缺陷图和背景图
            defect_path = random.choice(src_list)
            bg_path = random.choice(bg_pool)

            defect_img = cv2.imread(defect_path)
            bg_img = cv2.imread(bg_path)

            if defect_img is None or bg_img is None:
                continue

            # 统一尺寸
            target_h, target_w = defect_img.shape[:2]
            bg_img = cv2.resize(bg_img, (target_w, target_h))

            # 提取缺陷 mask
            gray = cv2.cvtColor(defect_img, cv2.COLOR_BGR2GRAY)
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)

            # 用自适应阈值找缺陷区域
            mask = cv2.adaptiveThreshold(
                blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY_INV, 11, 2
            )

            # 形态学操作：闭运算填补空洞，膨胀扩大区域
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
            mask = cv2.dilate(mask, kernel, iterations=1)

            # 如果没找到明显的缺陷区域，跳过
            if mask.sum() < 100:
                continue

            # 找到缺陷 bounding box
            ys, xs = np.where(mask > 0)
            y1, y2 = max(0, ys.min() - 5), min(target_h, ys.max() + 5)
            x1, x2 = max(0, xs.min() - 5), min(target_w, xs.max() + 5)

            # 抠出缺陷
            defect_crop = defect_img[y1:y2, x1:x2].copy()
            mask_crop = mask[y1:y2, x1:x2].astype(np.float32) / 255.0

            # 随机缩放 (0.5x ~ 1.5x)
            scale = random.uniform(0.5, 1.5)
            new_h = int(defect_crop.shape[0] * scale)
            new_w = int(defect_crop.shape[1] * scale)
            if new_h < 10 or new_w < 10:
                continue
            defect_crop = cv2.resize(defect_crop, (new_w, new_h))
            mask_crop = cv2.resize(mask_crop, (new_w, new_h))

            # 随机旋转
            angle = random.choice([0, 90, 180, 270])
            if angle != 0:
                center = (new_w // 2, new_h // 2)
                M = cv2.getRotationMatrix2D(center, angle, 1.0)
                defect_crop = cv2.warpAffine(defect_crop, M, (new_w, new_h))
                mask_crop = cv2.warpAffine(mask_crop, M, (new_w, new_h))

            # 缺陷太大放不下就跳过
            if new_h >= target_h or new_w >= target_w:
                continue

            # 随机位置
            py = random.randint(0, target_h - new_h)
            px = random.randint(0, target_w - new_w)

            # 平滑混合：mask 边缘做高斯模糊
            mask_3ch = np.stack([mask_crop] * 3, axis=-1)
            mask_3ch = cv2.GaussianBlur(mask_3ch, (3, 3), 0)

            # 贴到背景上
            result = bg_img.copy()
            roi = result[py:py+new_h, px:px+new_w].astype(np.float32)
            blended = roi * (1 - mask_3ch) + defect_crop.astype(np.float32) * mask_3ch
            result[py:py+new_h, px:px+new_w] = blended.astype(np.uint8)

            # 保存
            save_path = os.path.join(cls_dir, f"segmix_{i:04d}.jpg")
            cv2.imwrite(save_path, result)
            aug_paths.append(save_path)
            aug_labels.append(cls_id)

    print(f"  ✅ 生成 {len(aug_paths)} 张增强图片")
    print("─" * 50)
    return aug_paths, aug_labels


# ╔══════════════════════════════════════════════════════════╗
# ║  第七部分：训练主循环                                      ║
# ╚══════════════════════════════════════════════════════════╝

def load_data(data_dir):
    """
    从文件夹加载数据

    data_dir/
    ├── 缺陷A/
    │   ├── 001.jpg
    │   └── ...
    ├── 缺陷B/
    └── 缺陷C/
    """
    paths = []
    labels = []
    class_names = sorted([
        d for d in os.listdir(data_dir)
        if os.path.isdir(os.path.join(data_dir, d))
    ])

    for cls_id, cls_name in enumerate(class_names):
        cls_dir = os.path.join(data_dir, cls_name)
        count = 0
        for fname in os.listdir(cls_dir):
            if fname.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')):
                paths.append(os.path.join(cls_dir, fname))
                labels.append(cls_id)
                count += 1
        print(f"  {cls_name} → 类别 {cls_id}: {count} 张")

    return paths, labels, class_names


def train_one_epoch(model, loader, optimizer, criterion_focal, criterion_center,
                    device, center_weight):
    """训练一个 epoch"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(loader, desc="  训练")
    for images, labels in pbar:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        # 前向传播（同时获取特征向量用于 Center Loss）
        logits, features = model(images, return_features=True)

        # 双重损失驱动
        loss_focal  = criterion_focal(logits, labels)          # 分类要准
        loss_center = criterion_center(features, labels)        # 特征要分得开
        loss = loss_focal + center_weight * loss_center

        # 反向传播 → 注意力模块的权重在这个过程中自动更新
        loss.backward()
        optimizer.step()

        # 统计
        running_loss += loss.item()
        _, predicted = logits.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)

        pbar.set_postfix(loss=f'{loss.item():.4f}', acc=f'{100.*correct/total:.1f}%')

    return running_loss / len(loader), 100. * correct / total


@torch.no_grad()
def evaluate(model, loader, device):
    """验证"""
    model.eval()
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        logits = model(images)
        _, predicted = logits.max(1)

        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    acc = 100. * correct / total

    # 打印混淆矩阵
    if len(set(all_labels)) > 1:
        from sklearn.metrics import confusion_matrix
        cm = confusion_matrix(all_labels, all_preds)
        print("\n  混淆矩阵：")
        print("  " + str(cm).replace("\n", "\n  "))

    return acc, all_preds, all_labels


def main():
    # ─── 参数解析 ───
    parser = argparse.ArgumentParser(description='晶圆缺陷分类训练')
    parser.add_argument('--data_dir', type=str, required=True, help='数据目录')
    parser.add_argument('--output_dir', type=str, default='output', help='输出目录')
    parser.add_argument('--model', type=str, default='efficientnet-b4', help='模型: b0~b7')
    parser.add_argument('--attention', type=str, default='cbam', help='注意力: cbam/eca/none')
    parser.add_argument('--epochs', type=int, default=100, help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=32, help='批大小')
    parser.add_argument('--lr', type=float, default=1e-4, help='学习率')
    parser.add_argument('--n_clusters', type=int, default=5, help='聚类分组数')
    parser.add_argument('--use_segmix', action='store_true', help='启用SegMix增强')
    parser.add_argument('--no_cluster', action='store_true', help='不用聚类划分')
    parser.add_argument('--center_weight', type=float, default=0.1, help='Center Loss权重')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # ─── 1. 加载数据 ───
    print("=" * 60)
    print("📦 第1步：加载数据")
    print("=" * 60)
    image_paths, labels, class_names = load_data(args.data_dir)
    num_classes = len(class_names)
    print(f"  总计：{len(image_paths)} 张图片，{num_classes} 个类别")

    # ─── 2. 划分训练/验证集 ───
    print("\n" + "=" * 60)
    print("📂 第2步：划分训练/验证集")
    print("=" * 60)

    if not args.no_cluster:
        train_paths, train_labels, val_paths, val_labels = cluster_based_split(
            image_paths, labels, n_clusters=args.n_clusters
        )
    else:
        train_paths, val_paths, train_labels, val_labels = train_test_split(
            image_paths, labels, test_size=0.2, random_state=42, stratify=labels
        )
        print(f"  随机划分：训练 {len(train_paths)} | 验证 {len(val_paths)}")

    # ─── 3. SegMix 增强（可选）───
    if args.use_segmix:
        aug_dir = os.path.join(args.output_dir, "segmix_cache")
        aug_paths, aug_labels = segmix_augment(
            train_paths, train_labels, num_classes,
            aug_per_class=200, output_dir=aug_dir
        )
        train_paths = train_paths + aug_paths
        train_labels = train_labels + aug_labels
        print(f"  增强后训练集：{len(train_paths)} 张")

    # ─── 4. 创建 DataLoader ───
    train_dataset = WaferDataset(train_paths, train_labels, build_transforms('train'))
    val_dataset   = WaferDataset(val_paths, val_labels, build_transforms('val'))

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                              shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    val_loader   = DataLoader(val_dataset, batch_size=args.batch_size,
                              shuffle=False, num_workers=4, pin_memory=True)

    # ─── 5. 创建模型 ───
    print("\n" + "=" * 60)
    print("🧠 第3步：创建模型")
    print("=" * 60)
    model = WaferClassifier(
        num_classes=num_classes,
        model_name=args.model,
        attention=args.attention,
        pretrained=True,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  模型：{args.model} + {args.attention}")
    print(f"  总参数：{total_params/1e6:.1f}M，可训练：{trainable_params/1e6:.1f}M")
    print(f"  设备：{device}")

    # ─── 6. 损失函数 & 优化器 ───
    criterion_focal  = FocalLoss(gamma=2.0)
    criterion_center = CenterLoss(num_classes, model.feat_dim).to(device)

    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(criterion_center.parameters()),
        lr=args.lr, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # ─── 7. 训练 ───
    print("\n" + "=" * 60)
    print("🚀 第4步：开始训练")
    print("=" * 60)

    best_acc = 0.0
    os.makedirs(args.output_dir, exist_ok=True)

    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs} (LR: {scheduler.get_last_lr()[0]:.6f})")

        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer,
            criterion_focal, criterion_center,
            device, args.center_weight
        )

        val_acc, _, _ = evaluate(model, val_loader, device)

        scheduler.step()

        print(f"  📊 Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.1f}% | Val Acc: {val_acc:.1f}%")

        # 保存最佳模型
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({
                'epoch': epoch,
                'model_state': model.state_dict(),
                'center_state': criterion_center.state_dict(),
                'val_acc': val_acc,
                'class_names': class_names,
            }, os.path.join(args.output_dir, 'best_model.pth'))
            print(f"  ✅ 新最佳! Val Acc: {val_acc:.1f}%")

    # ─── 8. 最终结果 ───
    print("\n" + "=" * 60)
    print(f"🎉 训练完成! 最佳验证准确率: {best_acc:.1f}%")
    print(f"   模型保存位置: {os.path.join(args.output_dir, 'best_model.pth')}")
    print("=" * 60)


if __name__ == "__main__":
    main()
