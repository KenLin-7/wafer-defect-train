"""
数据集：加载、增强、聚类划分、SegMix。
"""

import os
import random
import logging
from typing import List, Tuple, Dict

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from tqdm import tqdm

logger = logging.getLogger("wafer")


# ═══════════════════════════════════════
#  数据集类
# ═══════════════════════════════════════

class WaferDataset(Dataset):
    """晶圆缺陷图片数据集。"""

    def __init__(self, paths: List[str], labels: List[int], transform=None):
        self.paths = paths
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img = Image.open(self.paths[idx]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, self.labels[idx]


# ═══════════════════════════════════════
#  数据增强
# ═══════════════════════════════════════

def build_transforms(mode: str = "train", img_size: int = 224) -> transforms.Compose:
    """
    构建数据预处理 pipeline。

    train: 强增强（随机裁剪/翻转/旋转/颜色抖动/擦除），逼模型关注缺陷本身。
    val:   只做基本 resize + normalize。
    """
    if mode == "train":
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
    return transforms.Compose([
        transforms.Resize(img_size),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


# ═══════════════════════════════════════
#  数据加载
# ═══════════════════════════════════════

def load_data(data_dir: str) -> Tuple[List[str], List[int], List[str]]:
    """
    从文件夹结构加载数据。

    data_dir/
    ├── 缺陷A/   → 类别 0
    ├── 缺陷B/   → 类别 1
    └── ...

    Returns:
        (图片路径列表, 标签列表, 类别名列表)
    """
    paths, labels = [], []
    class_names = sorted([
        d for d in os.listdir(data_dir)
        if os.path.isdir(os.path.join(data_dir, d))
    ])
    for cls_id, cls_name in enumerate(class_names):
        cls_dir = os.path.join(data_dir, cls_name)
        count = 0
        for f in os.listdir(cls_dir):
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".tif")):
                paths.append(os.path.join(cls_dir, f))
                labels.append(cls_id)
                count += 1
        logger.info(f"  {cls_name} → 类别 {cls_id}: {count} 张")
    return paths, labels, class_names


# ═══════════════════════════════════════
#  聚类分组划分
# ═══════════════════════════════════════

def cluster_split(
    paths: List[str],
    labels: List[int],
    n_clusters: int = 5,
    val_ratio: float = 0.2,
) -> Tuple[List[str], List[int], List[str], List[int]]:
    """
    按图片特征聚类划分训练/验证集，防止数据泄露。

    同一张晶圆的图片背景相似，如果同时出现在训练集和验证集，
    模型会记住背景而非缺陷。聚类后按组划分，确保验证的是真正的泛化能力。

    流程：所有图片 → 预训练模型提特征 → PCA → K-Means → 按组划分
    """
    logger.info("聚类分组划分...")
    from efficientnet_pytorch import EfficientNet

    ext = EfficientNet.from_pretrained("efficientnet-b0")
    ext.eval()
    tfm = build_transforms("val", 224)

    feats = []
    with torch.no_grad():
        for p in tqdm(paths, desc="  特征提取"):
            img = Image.open(p).convert("RGB")
            feats.append(ext(tfm(img).unsqueeze(0)).numpy().flatten())

    feats = np.array(feats)
    n_comp = min(100, feats.shape[1], feats.shape[0])
    reduced = PCA(n_components=n_comp, random_state=42).fit_transform(feats)

    n_cl = min(n_clusters, len(set(labels)) * 2, len(paths))
    groups = KMeans(n_clusters=n_cl, random_state=42, n_init=10).fit_predict(reduced)

    unique = np.unique(groups)
    train_g = set(random.sample(list(unique), k=int(len(unique) * (1 - val_ratio))))

    ti = [i for i, g in enumerate(groups) if g in train_g]
    vi = [i for i, g in enumerate(groups) if g not in train_g]

    if len(vi) < 5:
        logger.warning("聚类后验证集太小，回退随机划分")
        ti, vi = train_test_split(range(len(paths)), test_size=val_ratio,
                                  random_state=42, stratify=labels)

    tp, tl = [paths[i] for i in ti], [labels[i] for i in ti]
    vp, vl = [paths[i] for i in vi], [labels[i] for i in vi]

    logger.info(f"  训练 {len(tp)} ({len(train_g)} 组) | 验证 {len(vp)} ({n_cl - len(train_g)} 组)")
    return tp, tl, vp, vl


# ═══════════════════════════════════════
#  SegMix 增强
# ═══════════════════════════════════════

def segmix_augment(
    train_paths: List[str],
    train_labels: List[int],
    num_classes: int,
    aug_per_class: int = 200,
    output_dir: str = "segmix_output",
) -> Tuple[List[str], List[int]]:
    """
    SegMix 增强：从缺陷图抠出缺陷，贴到不同背景上。

    流程：
      1. 自适应阈值 + 形态学 → 提取缺陷 mask
      2. 抠出缺陷区域
      3. 随机缩放、旋转
      4. 贴到随机背景的随机位置
      5. 高斯模糊平滑混合

    效果：模型见过各种背景上的缺陷 → 换晶圆也能识别。
    """
    logger.info("SegMix 增强...")
    os.makedirs(output_dir, exist_ok=True)

    by_class: Dict[int, List[str]] = {c: [] for c in range(num_classes)}
    for p, l in zip(train_paths, train_labels):
        by_class[l].append(p)

    aug_paths, aug_labels = [], []

    for cls_id in range(num_classes):
        cls_dir = os.path.join(output_dir, str(cls_id))
        os.makedirs(cls_dir, exist_ok=True)
        src = by_class[cls_id]
        if not src:
            continue

        bg_pool = [p for c in range(num_classes) if c != cls_id for p in by_class[c]]
        if not bg_pool:
            bg_pool = src

        n = min(aug_per_class, max(len(v) for v in by_class.values() if v))

        for i in tqdm(range(n), desc=f"  类别 {cls_id}"):
            dp = random.choice(src)
            bp = random.choice(bg_pool)
            d_img = cv2.imread(dp)
            b_img = cv2.imread(bp)
            if d_img is None or b_img is None:
                continue

            th, tw = d_img.shape[:2]
            b_img = cv2.resize(b_img, (tw, th))

            # 提取缺陷 mask
            gray = cv2.cvtColor(d_img, cv2.COLOR_BGR2GRAY)
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)
            mask = cv2.adaptiveThreshold(
                blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY_INV, 11, 2,
            )
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
            mask = cv2.dilate(mask, kernel, iterations=1)

            if mask.sum() < 100:
                continue

            ys, xs = np.where(mask > 0)
            y1, y2 = max(0, ys.min() - 5), min(th, ys.max() + 5)
            x1, x2 = max(0, xs.min() - 5), min(tw, xs.max() + 5)

            crop = d_img[y1:y2, x1:x2]
            cmask = mask[y1:y2, x1:x2].astype(np.float32) / 255.0

            scale = random.uniform(0.5, 1.5)
            nh, nw = int(crop.shape[0] * scale), int(crop.shape[1] * scale)
            if nh < 10 or nw < 10 or nh >= th or nw >= tw:
                continue
            crop = cv2.resize(crop, (nw, nh))
            cmask = cv2.resize(cmask, (nw, nh))

            angle = random.choice([0, 90, 180, 270])
            if angle:
                M = cv2.getRotationMatrix2D((nw // 2, nh // 2), angle, 1.0)
                crop = cv2.warpAffine(crop, M, (nw, nh))
                cmask = cv2.warpAffine(cmask, M, (nw, nh))

            py, px = random.randint(0, th - nh), random.randint(0, tw - nw)
            m3 = cv2.GaussianBlur(np.stack([cmask] * 3, -1), (3, 3), 0)

            result = b_img.copy()
            roi = result[py:py + nh, px:px + nw].astype(np.float32)
            result[py:py + nh, px:px + nw] = (
                roi * (1 - m3) + crop.astype(np.float32) * m3
            ).astype(np.uint8)

            sp = os.path.join(cls_dir, f"segmix_{i:04d}.jpg")
            cv2.imwrite(sp, result)
            aug_paths.append(sp)
            aug_labels.append(cls_id)

    logger.info(f"  生成 {len(aug_paths)} 张增强图片")
    return aug_paths, aug_labels
