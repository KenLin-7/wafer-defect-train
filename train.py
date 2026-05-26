# EfficientNet 晶圆缺陷分类训练框架
# 融合 WaferDC 核心思路：特征聚类分组 + SegMix增强 + CBAM注意力 + Focal Loss
# 适配 PyTorch，直接可运行

import os
import random
import math
import copy
import shutil
import argparse
import numpy as np
import cv2
from pathlib import Path
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split

# ============================================================
# 配置
# ============================================================
class Config:
    # 数据
    data_dir = "dataset"                    # 数据根目录
    output_dir = "output"                   # 输出目录
    
    # 模型
    model_name = "efficientnet-b4"          # EfficientNet 版本
    num_classes = 10                        # 缺陷类别数
    pretrained = True                       # 使用预训练权重
    
    # 注意力
    attention_type = "cbam"                 # cbam / eca / coord / none
    
    # 训练
    batch_size = 32
    epochs = 100
    lr = 1e-4
    weight_decay = 1e-4
    num_workers = 4
    image_size = 224
    
    # 损失函数
    focal_gamma = 2.0                       # Focal Loss gamma
    center_loss_weight = 0.1                # Center Loss 权重
    
    # 数据增强
    use_segmix = True                       # 是否使用 SegMix 增强
    segmix_ratio = 0.3                      # SegMix 增强比例
    
    # 聚类分组
    n_clusters = 5                          # K-Means 聚类数
    use_cluster_split = True                # 按聚类分组划分训练/验证

cfg = Config()


# ============================================================
# 1. 注意力模块
# ============================================================
class ChannelAttention(nn.Module):
    def __init__(self, in_channels, ratio=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // ratio, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // ratio, in_channels, 1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        return x * self.sigmoid(self.fc(self.avg_pool(x)) + self.fc(self.max_pool(x)))


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        return x * self.sigmoid(self.conv(torch.cat([avg_out, max_out], dim=1)))


class CBAM(nn.Module):
    def __init__(self, in_channels, ratio=16, kernel_size=7):
        super().__init__()
        self.channel_att = ChannelAttention(in_channels, ratio)
        self.spatial_att = SpatialAttention(kernel_size)

    def forward(self, x):
        return self.spatial_att(self.channel_att(x))


class ECA(nn.Module):
    def __init__(self, in_channels, gamma=2, b=1):
        super().__init__()
        k = int(abs((math.log2(in_channels) + b) / gamma))
        k = k if k % 2 else k + 1
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, k, padding=k // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        y = self.avg_pool(x).squeeze(-1).transpose(-1, -2)
        y = self.sigmoid(self.conv(y)).transpose(-1, -2).unsqueeze(-1)
        return x * y.expand_as(x)


class CoordAtt(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super().__init__()
        mid = max(8, in_channels // reduction)
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        self.conv1 = nn.Conv2d(in_channels, mid, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid)
        self.conv_h = nn.Conv2d(mid, in_channels, 1, bias=False)
        self.conv_w = nn.Conv2d(mid, in_channels, 1, bias=False)

    def forward(self, x):
        n, c, h, w = x.shape
        x_h = self.pool_h(x)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)
        y = F.relu(self.bn1(self.conv1(torch.cat([x_h, x_w], dim=2))))
        x_h, x_w = torch.split(y, [h, w], dim=2)
        return x * self.conv_h(x_h).sigmoid() * self.conv_w(x_w.permute(0, 1, 3, 2)).sigmoid()


def build_attention(attention_type, in_channels):
    if attention_type == "cbam":
        return CBAM(in_channels)
    elif attention_type == "eca":
        return ECA(in_channels)
    elif attention_type == "coord":
        return CoordAtt(in_channels)
    else:
        return nn.Identity()


# ============================================================
# 2. 主模型：EfficientNet + 注意力
# ============================================================
class WaferDefectModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        from efficientnet_pytorch import EfficientNet
        
        # 加载预训练 EfficientNet
        if cfg.pretrained:
            self.backbone = EfficientNet.from_pretrained(cfg.model_name)
        else:
            self.backbone = EfficientNet.from_name(cfg.model_name)
        
        out_channels = self.backbone._fc.in_features
        
        # 注意力模块
        self.attention = build_attention(cfg.attention_type, out_channels)
        
        # 分类头
        self.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(out_channels, cfg.num_classes),
        )
        
        self.out_channels = out_channels

    def forward(self, x, return_features=False):
        # 提取特征
        features = self.backbone.extract_features(x)
        
        # 注意力
        features = self.attention(features)
        
        # 全局池化
        pooled = F.adaptive_avg_pool2d(features, 1).flatten(1)
        
        # 分类
        logits = self.fc(pooled)
        
        if return_features:
            return logits, pooled
        return logits


# ============================================================
# 3. 损失函数
# ============================================================
class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=None):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha  # 可选：为每个类别设不同权重

    def forward(self, logits, targets):
        ce = F.cross_entropy(logits, targets, reduction='none')
        pt = torch.exp(-ce)
        focal = ((1 - pt) ** self.gamma) * ce
        if self.alpha is not None:
            focal = self.alpha[targets] * focal
        return focal.mean()


class CenterLoss(nn.Module):
    def __init__(self, num_classes, feat_dim):
        super().__init__()
        self.centers = nn.Parameter(torch.randn(num_classes, feat_dim))

    def forward(self, features, targets):
        centers = self.centers[targets]
        return F.mse_loss(features, centers.detach())


# ============================================================
# 4. 数据集
# ============================================================
class WaferDefectDataset(Dataset):
    """晶圆缺陷图片数据集"""
    
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        
        img = Image.open(img_path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, label


def get_train_transform(image_size=224):
    return transforms.Compose([
        transforms.RandomResizedCrop(image_size, scale=(0.5, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(180),
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3),
        transforms.GaussianBlur(kernel_size=3),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.2),
    ])


def get_val_transform(image_size=224):
    return transforms.Compose([
        transforms.Resize(image_size),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


# ============================================================
# 5. 特征聚类分组（解决数据泄露问题）
# ============================================================
def extract_features_for_clustering(image_paths, batch_size=32):
    """用预训练 EfficientNet 提取特征用于聚类"""
    from efficientnet_pytorch import EfficientNet
    
    print("提取特征用于聚类...")
    backbone = EfficientNet.from_pretrained('efficientnet-b0')
    backbone.eval()
    
    transform = transforms.Compose([
        transforms.Resize(224),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    
    all_features = []
    
    with torch.no_grad():
        for path in tqdm(image_paths):
            img = Image.open(path).convert('RGB')
            tensor = transform(img).unsqueeze(0)
            feat = backbone(tensor)
            all_features.append(feat.numpy().flatten())
    
    return np.array(all_features)


def cluster_based_split(image_paths, labels, n_clusters=5, val_ratio=0.2):
    """基于特征聚类划分训练/验证集，防止数据泄露"""
    print(f"执行聚类分组划分 (n_clusters={n_clusters})...")
    
    # 提取特征
    features = extract_features_for_clustering(image_paths)
    
    # PCA 降维
    n_components = min(100, features.shape[1], features.shape[0])
    pca = PCA(n_components=n_components)
    reduced = pca.fit_transform(features)
    
    # K-Means 聚类
    kmeans = KMeans(n_clusters=min(n_clusters, len(image_paths)), random_state=42)
    cluster_labels = kmeans.fit_predict(reduced)
    
    # 按聚类组划分：80%组训练，20%组验证
    unique_clusters = np.unique(cluster_labels)
    train_clusters, val_clusters = train_test_split(
        unique_clusters, test_size=val_ratio, random_state=42
    )
    
    train_indices = [i for i, c in enumerate(cluster_labels) if c in train_clusters]
    val_indices = [i for i, c in enumerate(cluster_labels) if c in val_clusters]
    
    train_paths = [image_paths[i] for i in train_indices]
    train_labels = [labels[i] for i in train_indices]
    val_paths = [image_paths[i] for i in val_indices]
    val_labels = [labels[i] for i in val_indices]
    
    print(f"聚类划分完成：训练集 {len(train_paths)} 张 ({len(train_clusters)} 组)，"
          f"验证集 {len(val_paths)} 张 ({len(val_clusters)} 组)")
    
    return train_paths, train_labels, val_paths, val_labels


# ============================================================
# 6. SegMix 数据增强
# ============================================================
class SegMixAugmentor:
    """基于 WaferDC 的 SegMix 思路：从缺陷图抠出缺陷贴到不同背景上"""
    
    def __init__(self, all_images_by_class, output_dir, num_augmented_per_class=200):
        self.all_images_by_class = all_images_by_class  # {class_idx: [paths]}
        self.output_dir = output_dir
        self.num_augmented = num_augmented_per_class
    
    def extract_defect_mask(self, image):
        """简单的缺陷区域提取（基于边缘+阈值）"""
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 50, 150)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
        mask = cv2.dilate(mask, kernel, iterations=2)
        return mask
    
    def augment(self):
        """执行 SegMix 增强"""
        print("执行 SegMix 数据增强...")
        os.makedirs(self.output_dir, exist_ok=True)
        
        augmented_paths = []
        augmented_labels = []
        
        for cls_idx, img_paths in self.all_images_by_class.items():
            if len(img_paths) < 2:
                continue
            
            cls_dir = os.path.join(self.output_dir, str(cls_idx))
            os.makedirs(cls_dir, exist_ok=True)
            
            # 所有其他类的图片作为"背景"
            bg_paths = []
            for other_cls, other_paths in self.all_images_by_class.items():
                if other_cls != cls_idx:
                    bg_paths.extend(other_paths)
            
            if not bg_paths:
                bg_paths = img_paths  # fallback
            
            for aug_idx in tqdm(range(self.num_augmented), desc=f"Class {cls_idx}"):
                # 随机选一张缺陷图
                defect_path = random.choice(img_paths)
                defect_img = cv2.imread(defect_path)
                if defect_img is None:
                    continue
                defect_img = cv2.cvtColor(defect_img, cv2.COLOR_BGR2RGB)
                
                # 提取缺陷 mask
                mask = self.extract_defect_mask(defect_img)
                if mask.sum() == 0:
                    continue
                
                # 找到缺陷 bounding box
                coords = np.where(mask > 0)
                if len(coords[0]) == 0:
                    continue
                y_min, y_max = coords[0].min(), coords[0].max()
                x_min, x_max = coords[1].min(), coords[1].max()
                
                # 抠出缺陷区域（带一些边距）
                margin = 5
                y_min = max(0, y_min - margin)
                y_max = min(defect_img.shape[0], y_max + margin)
                x_min = max(0, x_min - margin)
                x_max = min(defect_img.shape[1], x_max + margin)
                
                defect_crop = defect_img[y_min:y_max, x_min:x_max]
                mask_crop = mask[y_min:y_max, x_min:x_max]
                
                # 随机缩放
                scale = random.uniform(0.5, 1.5)
                new_h = int(defect_crop.shape[0] * scale)
                new_w = int(defect_crop.shape[1] * scale)
                defect_crop = cv2.resize(defect_crop, (new_w, new_h))
                mask_crop = cv2.resize(mask_crop, (new_w, new_h))
                
                # 随机旋转
                angle = random.choice([0, 90, 180, 270])
                if angle > 0:
                    center = (new_w // 2, new_h // 2)
                    M = cv2.getRotationMatrix2D(center, angle, 1.0)
                    defect_crop = cv2.warpAffine(defect_crop, M, (new_w, new_h))
                    mask_crop = cv2.warpAffine(mask_crop, M, (new_w, new_h))
                
                # 随机选背景图
                bg_path = random.choice(bg_paths)
                bg_img = cv2.imread(bg_path)
                if bg_img is None:
                    continue
                bg_img = cv2.cvtColor(bg_img, cv2.COLOR_BGR2RGB)
                
                # resize background to match if needed
                if bg_img.shape[:2] != defect_img.shape[:2]:
                    bg_img = cv2.resize(bg_img, (defect_img.shape[1], defect_img.shape[0]))
                
                # 随机位置贴上缺陷
                h, w = defect_crop.shape[:2]
                bg_h, bg_w = bg_img.shape[:2]
                
                if h >= bg_h or w >= bg_w:
                    continue
                
                y_pos = random.randint(0, bg_h - h)
                x_pos = random.randint(0, bg_w - w)
                
                # 平滑混合
                mask_3ch = np.stack([mask_crop] * 3, axis=-1).astype(float) / 255.0
                mask_3ch = cv2.GaussianBlur(mask_3ch, (3, 3), 0)
                
                roi = bg_img[y_pos:y_pos+h, x_pos:x_pos+w].astype(float)
                blended = (roi * (1 - mask_3ch) + defect_crop.astype(float) * mask_3ch).astype(np.uint8)
                bg_img[y_pos:y_pos+h, x_pos:x_pos+w] = blended
                
                # 保存
                save_path = os.path.join(cls_dir, f"segmix_{aug_idx:04d}.jpg")
                cv2.imwrite(save_path, cv2.cvtColor(bg_img, cv2.COLOR_RGB2BGR))
                augmented_paths.append(save_path)
                augmented_labels.append(cls_idx)
        
        print(f"SegMix 增强完成：生成 {len(augmented_paths)} 张合成图片")
        return augmented_paths, augmented_labels


# ============================================================
# 7. 训练器
# ============================================================
class Trainer:
    def __init__(self, cfg):
        self.cfg = cfg
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 模型
        self.model = WaferDefectModel(cfg).to(self.device)
        
        # 损失函数
        self.criterion_focal = FocalLoss(gamma=cfg.focal_gamma)
        self.criterion_center = CenterLoss(cfg.num_classes, self.model.out_channels).to(self.device)
        
        # 优化器
        self.optimizer = torch.optim.AdamW(
            list(self.model.parameters()) + list(self.criterion_center.parameters()),
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
        )
        
        # 学习率调度器
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=cfg.epochs
        )
        
        self.best_val_acc = 0.0

    def train_one_epoch(self, train_loader, epoch):
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}")
        for images, labels in pbar:
            images, labels = images.to(self.device), labels.to(self.device)
            
            self.optimizer.zero_grad()
            
            logits, features = self.model(images, return_features=True)
            
            loss_focal = self.criterion_focal(logits, labels)
            loss_center = self.criterion_center(features, labels)
            loss = loss_focal + self.cfg.center_loss_weight * loss_center
            
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            _, predicted = logits.max(1)
            correct += predicted.eq(labels).sum().item()
            total += labels.size(0)
            
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100.*correct/total:.1f}%'
            })
        
        return total_loss / len(train_loader), 100. * correct / total

    @torch.no_grad()
    def validate(self, val_loader):
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        
        all_preds = []
        all_labels = []
        
        for images, labels in val_loader:
            images, labels = images.to(self.device), labels.to(self.device)
            
            logits = self.model(images)
            loss = F.cross_entropy(logits, labels)
            
            total_loss += loss.item()
            _, predicted = logits.max(1)
            correct += predicted.eq(labels).sum().item()
            total += labels.size(0)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
        
        val_acc = 100. * correct / total
        avg_loss = total_loss / len(val_loader)
        
        return avg_loss, val_acc, all_preds, all_labels

    def train(self, train_loader, val_loader):
        print(f"\n开始训练: {self.cfg.model_name} + {self.cfg.attention_type}")
        print(f"设备: {self.device}")
        print(f"训练集: {len(train_loader.dataset)} 张, 验证集: {len(val_loader.dataset)} 张")
        print("=" * 60)
        
        for epoch in range(self.cfg.epochs):
            train_loss, train_acc = self.train_one_epoch(train_loader, epoch)
            val_loss, val_acc, _, _ = self.validate(val_loader)
            self.scheduler.step()
            
            print(f"Epoch {epoch+1}/{self.cfg.epochs} | "
                  f"Train Loss: {train_loss:.4f} Acc: {train_acc:.1f}% | "
                  f"Val Loss: {val_loss:.4f} Acc: {val_acc:.1f}% | "
                  f"LR: {self.scheduler.get_last_lr()[0]:.6f}")
            
            # 保存最佳模型
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.save_model("best_model.pth")
                print(f"  ✅ 新最佳模型! Val Acc: {val_acc:.1f}%")
        
        print(f"\n训练完成! 最佳验证准确率: {self.best_val_acc:.1f}%")

    def save_model(self, filename):
        path = os.path.join(self.cfg.output_dir, filename)
        os.makedirs(self.cfg.output_dir, exist_ok=True)
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'center_loss_state_dict': self.criterion_center.state_dict(),
            'best_val_acc': self.best_val_acc,
            'cfg': vars(self.cfg),
        }, path)


# ============================================================
# 8. 数据加载工具
# ============================================================
def load_dataset_from_folder(data_dir):
    """从文件夹结构加载数据集
    
    期望结构：
    data_dir/
    ├── class_0/
    │   ├── 001.jpg
    │   └── ...
    ├── class_1/
    └── ...
    """
    image_paths = []
    labels = []
    class_names = []
    
    class_dirs = sorted([d for d in os.listdir(data_dir) 
                        if os.path.isdir(os.path.join(data_dir, d))])
    
    for cls_idx, cls_name in enumerate(class_dirs):
        cls_dir = os.path.join(data_dir, cls_name)
        class_names.append(cls_name)
        
        for fname in os.listdir(cls_dir):
            if fname.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                image_paths.append(os.path.join(cls_dir, fname))
                labels.append(cls_idx)
    
    print(f"加载数据集: {len(image_paths)} 张图片, {len(class_names)} 个类别")
    for i, name in enumerate(class_names):
        count = sum(1 for l in labels if l == i)
        print(f"  {name}: {count} 张")
    
    return image_paths, labels, class_names


# ============================================================
# 9. 主入口
# ============================================================
def main():
    parser = argparse.ArgumentParser(description='晶圆缺陷分类训练')
    parser.add_argument('--data_dir', type=str, default='dataset', help='数据目录')
    parser.add_argument('--output_dir', type=str, default='output', help='输出目录')
    parser.add_argument('--model', type=str, default='efficientnet-b4', help='EfficientNet版本')
    parser.add_argument('--attention', type=str, default='cbam', help='注意力类型: cbam/eca/coord/none')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--n_clusters', type=int, default=5, help='聚类分组数')
    parser.add_argument('--use_segmix', action='store_true', help='启用SegMix增强')
    parser.add_argument('--no_cluster_split', action='store_true', help='不用聚类划分（用随机划分）')
    args = parser.parse_args()
    
    # 更新配置
    cfg.data_dir = args.data_dir
    cfg.output_dir = args.output_dir
    cfg.model_name = args.model
    cfg.attention_type = args.attention
    cfg.epochs = args.epochs
    cfg.batch_size = args.batch_size
    cfg.lr = args.lr
    cfg.n_clusters = args.n_clusters
    cfg.use_segmix = args.use_segmix
    cfg.use_cluster_split = not args.no_cluster_split
    
    # 1. 加载数据
    print("=" * 60)
    print("📦 加载数据集")
    print("=" * 60)
    image_paths, labels, class_names = load_dataset_from_folder(cfg.data_dir)
    cfg.num_classes = len(class_names)
    
    # 2. 聚类划分 or 随机划分
    print("\n" + "=" * 60)
    print("📂 划分训练/验证集")
    print("=" * 60)
    
    if cfg.use_cluster_split:
        train_paths, train_labels, val_paths, val_labels = cluster_based_split(
            image_paths, labels, n_clusters=cfg.n_clusters
        )
    else:
        from sklearn.model_selection import train_test_split
        train_paths, val_paths, train_labels, val_labels = train_test_split(
            image_paths, labels, test_size=0.2, random_state=42, stratify=labels
        )
        print(f"随机划分：训练集 {len(train_paths)}，验证集 {len(val_paths)}")
    
    # 3. SegMix 增强（可选）
    if cfg.use_segmix:
        print("\n" + "=" * 60)
        print("🔄 SegMix 数据增强")
        print("=" * 60)
        
        images_by_class = {}
        for path, label in zip(train_paths, train_labels):
            images_by_class.setdefault(label, []).append(path)
        
        augmentor = SegMixAugmentor(
            images_by_class,
            output_dir=os.path.join(cfg.output_dir, "segmix_augmented"),
            num_augmented_per_class=min(200, max(len(v) for v in images_by_class.values())),
        )
        aug_paths, aug_labels = augmentor.augment()
        
        train_paths = train_paths + aug_paths
        train_labels = train_labels + aug_labels
        print(f"增强后训练集: {len(train_paths)} 张")
    
    # 4. 创建 DataLoader
    train_dataset = WaferDefectDataset(train_paths, train_labels, get_train_transform(cfg.image_size))
    val_dataset = WaferDefectDataset(val_paths, val_labels, get_val_transform(cfg.image_size))
    
    train_loader = DataLoader(
        train_dataset, batch_size=cfg.batch_size, shuffle=True,
        num_workers=cfg.num_workers, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=cfg.batch_size, shuffle=False,
        num_workers=cfg.num_workers, pin_memory=True,
    )
    
    # 5. 训练
    trainer = Trainer(cfg)
    trainer.train(train_loader, val_loader)


if __name__ == "__main__":
    main()
