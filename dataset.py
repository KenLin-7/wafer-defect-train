"""
数据集模块：数据加载、增强、聚类划分、SegMix。
Dataset module: data loading, augmentation, cluster split, SegMix.

负责晶圆缺陷图片的全部数据处理流程：
Handles the full data pipeline for wafer defect images:

    1. 从目录结构加载数据 / Load data from directory structure
    2. 构建训练/验证预处理管线 / Build train/val transform pipelines
    3. 聚类分组划分防止数据泄露 / Cluster-based split to prevent data leakage
    4. SegMix 增强提升泛化能力 / SegMix augmentation for better generalization

使用方式 / Usage:
    from dataset import load_data, build_transforms, WaferDataset
    paths, labels, class_names = load_data("dataset/")
"""

import os
import random
import logging
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

logger = logging.getLogger("wafer")

# 支持的图片扩展名 / Supported image extensions
_IMAGE_EXTENSIONS: Tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


# ═══════════════════════════════════════════════════════════
#  数据集类 / Dataset Class
# ═══════════════════════════════════════════════════════════

class WaferDataset(Dataset):
    """
    晶圆缺陷图片数据集。
    Wafer defect image dataset.

    从给定路径列表加载图片，应用 transform 后返回 (tensor, label) 对。
    Loads images from a list of paths, applies transforms,
    and returns (tensor, label) pairs.

    Args:
        paths:    图片文件路径列表 / List of image file paths.
        labels:   对应的类别标签列表 / Corresponding class labels.
        transform: 图像预处理管线 / Image transform pipeline.
    """

    def __init__(
        self,
        paths: List[str],
        labels: List[int],
        transform: Optional[transforms.Compose] = None,
    ) -> None:
        self.paths: List[str] = paths
        self.labels: List[int] = labels
        self.transform: Optional[transforms.Compose] = transform

    def __len__(self) -> int:
        """返回数据集大小 / Return dataset size."""
        return len(self.paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """
        获取第 idx 个样本。
        Get the idx-th sample.

        Args:
            idx: 样本索引 / Sample index.

        Returns:
            (预处理后的图片张量, 类别标签) / (transformed image tensor, class label).
        """
        try:
            img: Image.Image = Image.open(self.paths[idx]).convert("RGB")
        except Exception as e:
            logger.warning("无法打开图片 %s: %s，使用空白图替代", self.paths[idx], e)
            img = Image.new("RGB", (224, 224), (0, 0, 0))

        if self.transform:
            img = self.transform(img)
        return img, self.labels[idx]


# ═══════════════════════════════════════════════════════════
#  数据增强 / Data Augmentation
# ═══════════════════════════════════════════════════════════

def build_transforms(mode: str = "train", img_size: int = 224) -> transforms.Compose:
    """
    构建数据预处理管线。
    Build the data preprocessing pipeline.

    训练模式使用强增强（随机裁剪/翻转/旋转/颜色抖动/擦除），
    迫使模型关注缺陷本身而非背景。
    验证模式仅做基本 resize + normalize。

    Training mode uses strong augmentation (random crop/flip/rotation/
    color jitter/erasing) to force the model to focus on defects.
    Validation mode uses basic resize + normalize only.

    Args:
        mode:     "train" 或 "val" / "train" or "val".
        img_size: 输出图片尺寸 / Output image size (square).

    Returns:
        torchvision.transforms.Compose 管线 / Composed transform pipeline.
    """
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    )

    if mode == "train":
        return transforms.Compose([
            transforms.RandomResizedCrop(img_size, scale=(0.5, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(180),
            transforms.ColorJitter(
                brightness=0.4, contrast=0.4, saturation=0.3,
            ),
            transforms.GaussianBlur(kernel_size=3),
            transforms.ToTensor(),
            normalize,
            transforms.RandomErasing(p=0.2, scale=(0.02, 0.15)),
        ])

    return transforms.Compose([
        transforms.Resize(img_size),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        normalize,
    ])


# ═══════════════════════════════════════════════════════════
#  数据加载 / Data Loading
# ═══════════════════════════════════════════════════════════

def load_data(data_dir: str) -> Tuple[List[str], List[int], List[str]]:
    """
    从文件夹结构加载数据集。
    Load the dataset from directory structure.

    目录结构要求 / Required directory structure::

        data_dir/
        ├── 缺陷A/   → 类别 0 / Class 0
        ├── 缺陷B/   → 类别 1 / Class 1
        └── ...

    类别按子目录名字母序排列。
    Classes are sorted alphabetically by subdirectory name.

    Args:
        data_dir: 数据集根目录 / Dataset root directory.

    Returns:
        (图片路径列表, 标签列表, 类别名列表)
        (image_paths, labels, class_names)
    """
    paths: List[str] = []
    labels: List[int] = []

    class_names: List[str] = sorted([
        d for d in os.listdir(data_dir)
        if os.path.isdir(os.path.join(data_dir, d))
    ])

    if not class_names:
        raise FileNotFoundError(
            f"数据目录 {data_dir} 下未找到任何类别子目录。"
            f"No class subdirectories found in {data_dir}.",
        )

    for cls_id, cls_name in enumerate(class_names):
        cls_dir: str = os.path.join(data_dir, cls_name)
        count: int = 0
        for f in os.listdir(cls_dir):
            if f.lower().endswith(_IMAGE_EXTENSIONS):
                paths.append(os.path.join(cls_dir, f))
                labels.append(cls_id)
                count += 1
        logger.info("  %s → 类别 %d: %d 张 / %d images", cls_name, cls_id, count, count)

    logger.info(
        "共加载 %d 张图片，%d 个类别 / Loaded %d images, %d classes",
        len(paths), len(class_names), len(paths), len(class_names),
    )
    return paths, labels, class_names


# ═══════════════════════════════════════════════════════════
#  聚类分组划分 / Cluster-Based Train/Val Split
# ═══════════════════════════════════════════════════════════

def cluster_split(
    paths: List[str],
    labels: List[int],
    n_clusters: int = 5,
    val_ratio: float = 0.2,
) -> Tuple[List[str], List[int], List[str], List[int]]:
    """
    按图片特征聚类划分训练集和验证集，防止数据泄露。
    Split train/val sets by image feature clustering to prevent data leakage.

    同一张晶圆的图片背景相似，如果同时出现在训练集和验证集，
    模型会记住背景而非缺陷特征。聚类后按组划分，确保验证的是
    模型对缺陷的真正泛化能力。

    Images from the same wafer share similar backgrounds. If they appear
    in both train and val sets, the model may memorize backgrounds instead
    of defects. Cluster-based splitting ensures validation measures
    true generalization.

    流程 / Pipeline:
        所有图片 → EfficientNet-B0 提特征 → PCA 降维 → K-Means → 按组划分

    Args:
        paths:      全部图片路径 / All image paths.
        labels:     全部图片标签 / All image labels.
        n_clusters: 聚类数 / Number of clusters.
        val_ratio:  验证集比例 / Validation set ratio.

    Returns:
        (训练路径, 训练标签, 验证路径, 验证标签)
        (train_paths, train_labels, val_paths, val_labels)
    """
    logger.info("聚类分组划分... / Cluster-based splitting...")

    try:
        from efficientnet_pytorch import EfficientNet
    except ImportError:
        logger.warning(
            "efficientnet_pytorch 未安装，回退随机划分 / "
            "efficientnet_pytorch not installed, falling back to random split",
        )
        idx_tr, idx_val = train_test_split(
            range(len(paths)), test_size=val_ratio,
            random_state=42, stratify=labels,
        )
        return (
            [paths[i] for i in idx_tr], [labels[i] for i in idx_tr],
            [paths[i] for i in idx_val], [labels[i] for i in idx_val],
        )

    ext = EfficientNet.from_pretrained("efficientnet-b0")
    ext.eval()
    tfm = build_transforms("val", 224)

    feats: List[np.ndarray] = []
    with torch.no_grad():
        for p in tqdm(paths, desc="  特征提取 / Extracting features"):
            try:
                img = Image.open(p).convert("RGB")
                tensor: torch.Tensor = tfm(img).unsqueeze(0)
                feat: torch.Tensor = ext(tensor)
                feats.append(feat.numpy().flatten())
            except Exception as e:
                logger.warning("特征提取失败 %s: %s / Feature extraction failed: %s", p, e, e)
                feats.append(np.zeros(ext._fc.in_features))

    feats_array: np.ndarray = np.array(feats)
    n_comp: int = min(100, feats_array.shape[1], feats_array.shape[0])
    reduced: np.ndarray = PCA(
        n_components=n_comp, random_state=42,
    ).fit_transform(feats_array)

    n_cl: int = min(n_clusters, len(set(labels)) * 2, len(paths))
    n_cl = max(n_cl, 2)
    groups: np.ndarray = KMeans(
        n_clusters=n_cl, random_state=42, n_init=10,
    ).fit_predict(reduced)

    unique: np.ndarray = np.unique(groups)
    n_train_groups: int = max(1, int(len(unique) * (1 - val_ratio)))
    train_g: set = set(random.sample(list(unique), k=n_train_groups))

    ti: List[int] = [i for i, g in enumerate(groups) if g in train_g]
    vi: List[int] = [i for i, g in enumerate(groups) if g not in train_g]

    if len(vi) < 5:
        logger.warning(
            "聚类后验证集太小 (%d)，回退随机划分 / "
            "Val set too small after clustering (%d), falling back to random split",
            len(vi), len(vi),
        )
        ti, vi = train_test_split(
            range(len(paths)), test_size=val_ratio,
            random_state=42, stratify=labels,
        )

    tp: List[str] = [paths[i] for i in ti]
    tl: List[int] = [labels[i] for i in ti]
    vp: List[str] = [paths[i] for i in vi]
    vl: List[int] = [labels[i] for i in vi]

    logger.info(
        "  训练 %d (%d 组) | 验证 %d (%d 组) / "
        "Train %d (%d groups) | Val %d (%d groups)",
        len(tp), len(train_g), len(vp), n_cl - len(train_g),
        len(tp), len(train_g), len(vp), n_cl - len(train_g),
    )
    return tp, tl, vp, vl


# ═══════════════════════════════════════════════════════════
#  SegMix 增强 / SegMix Augmentation
# ═══════════════════════════════════════════════════════════

def _extract_defect_mask(
    image: np.ndarray,
    min_area: int = 100,
) -> Optional[Tuple[np.ndarray, np.ndarray, Tuple[int, int, int, int]]]:
    """
    从缺陷图中提取缺陷区域及其 mask。
    Extract the defect region and mask from a defect image.

    使用自适应阈值 + 形态学操作提取缺陷 mask。
    Uses adaptive thresholding + morphological operations.

    Args:
        image:    BGR 格式的缺陷图片 / Defect image in BGR format.
        min_area: mask 最小像素面积 / Minimum mask pixel area.

    Returns:
        成功时返回 (裁剪的缺陷, mask, (y1, y2, x1, x2))，
        失败时返回 None。
        On success: (cropped_defect, mask, (y1, y2, x1, x2)).
        On failure: None.
    """
    if image is None or image.size == 0:
        return None

    h, w = image.shape[:2]
    if h < 10 or w < 10:
        return None

    try:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        mask = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 11, 2,
        )
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        mask = cv2.dilate(mask, kernel, iterations=1)
    except cv2.error as e:
        logger.debug("OpenCV 阈值处理失败 / Thresholding failed: %s", e)
        return None

    if mask.sum() < min_area:
        return None

    ys: np.ndarray
    xs: np.ndarray
    ys, xs = np.where(mask > 0)
    y1: int = max(0, int(ys.min()) - 5)
    y2: int = min(h, int(ys.max()) + 5)
    x1: int = max(0, int(xs.min()) - 5)
    x2: int = min(w, int(xs.max()) + 5)

    if y2 - y1 < 10 or x2 - x1 < 10:
        return None

    crop = image[y1:y2, x1:x2]
    cmask = mask[y1:y2, x1:x2].astype(np.float32) / 255.0
    return crop, cmask, (y1, y2, x1, x2)


def segmix_augment(
    train_paths: List[str],
    train_labels: List[int],
    num_classes: int,
    aug_per_class: int = 200,
    output_dir: str = "segmix_output",
) -> Tuple[List[str], List[int]]:
    """
    SegMix 增强：从缺陷图中抠出缺陷，贴到不同背景上。
    SegMix augmentation: extract defects and paste onto different backgrounds.

    流程 / Pipeline:
        1. 自适应阈值 + 形态学 → 提取缺陷 mask
           Adaptive threshold + morphology → defect mask
        2. 抠出缺陷区域 / Crop defect region
        3. 随机缩放、旋转 / Random scale and rotation
        4. 贴到随机背景的随机位置 / Paste onto random position of random background
        5. 高斯模糊平滑混合边缘 / Gaussian blur for smooth blending

    效果：模型见过各种背景上的缺陷，换晶圆也能正确识别。
    Effect: model sees defects on various backgrounds, generalizes to new wafers.

    Args:
        train_paths:   训练集图片路径 / Training image paths.
        train_labels:  训练集标签 / Training labels.
        num_classes:   类别数 / Number of classes.
        aug_per_class: 每类生成增强图片数 / Augmented images per class.
        output_dir:    增强图片缓存目录 / Augmented image cache directory.

    Returns:
        (增强图片路径列表, 增强标签列表)
        (augmented_image_paths, augmented_labels)
    """
    logger.info("SegMix 增强... / SegMix augmentation...")
    os.makedirs(output_dir, exist_ok=True)

    # 按类别分组 / Group by class
    by_class: Dict[int, List[str]] = {c: [] for c in range(num_classes)}
    for p, l in zip(train_paths, train_labels):
        by_class[l].append(p)

    aug_paths: List[str] = []
    aug_labels: List[int] = []
    total_failures: int = 0

    for cls_id in range(num_classes):
        cls_dir: str = os.path.join(output_dir, str(cls_id))
        os.makedirs(cls_dir, exist_ok=True)
        src: List[str] = by_class[cls_id]
        if not src:
            logger.warning("类别 %d 无训练样本，跳过 / No training samples for class %d", cls_id, cls_id)
            continue

        # 背景池：来自其他类别的图片 / Background pool from other classes
        bg_pool: List[str] = [
            p for c in range(num_classes) if c != cls_id for p in by_class[c]
        ]
        if not bg_pool:
            bg_pool = src

        n: int = min(aug_per_class, max(len(v) for v in by_class.values() if v))
        cls_failures: int = 0

        for i in tqdm(range(n), desc=f"  类别 / Class {cls_id}"):
            dp: str = random.choice(src)
            bp: str = random.choice(bg_pool)

            try:
                d_img: Optional[np.ndarray] = cv2.imread(dp)
                b_img: Optional[np.ndarray] = cv2.imread(bp)

                if d_img is None:
                    logger.debug("无法读取缺陷图 %s / Cannot read defect image: %s", dp, dp)
                    cls_failures += 1
                    continue
                if b_img is None:
                    logger.debug("无法读取背景图 %s / Cannot read background image: %s", bp, bp)
                    cls_failures += 1
                    continue

                th: int
                tw: int
                th, tw = d_img.shape[:2]
                if th < 20 or tw < 20:
                    cls_failures += 1
                    continue

                b_img = cv2.resize(b_img, (tw, th))

                # 提取缺陷 / Extract defect
                result = _extract_defect_mask(d_img)
                if result is None:
                    cls_failures += 1
                    continue

                crop, cmask, _ = result

                # 随机缩放 / Random scale
                scale: float = random.uniform(0.5, 1.5)
                nh: int = int(crop.shape[0] * scale)
                nw: int = int(crop.shape[1] * scale)
                if nh < 10 or nw < 10 or nh >= th or nw >= tw:
                    cls_failures += 1
                    continue

                crop = cv2.resize(crop, (nw, nh))
                cmask = cv2.resize(cmask, (nw, nh))

                # 随机旋转 / Random rotation
                angle: int = random.choice([0, 90, 180, 270])
                if angle:
                    M: np.ndarray = cv2.getRotationMatrix2D(
                        (nw // 2, nh // 2), angle, 1.0,
                    )
                    crop = cv2.warpAffine(crop, M, (nw, nh))
                    cmask = cv2.warpAffine(cmask, M, (nw, nh))

                # 贴到背景上 / Paste onto background
                py: int = random.randint(0, max(0, th - nh))
                px: int = random.randint(0, max(0, tw - nw))
                m3: np.ndarray = cv2.GaussianBlur(
                    np.stack([cmask] * 3, axis=-1), (3, 3), 0,
                )

                blended: np.ndarray = b_img.copy()
                roi: np.ndarray = blended[py:py + nh, px:px + nw].astype(np.float32)
                blended[py:py + nh, px:px + nw] = (
                    roi * (1 - m3) + crop.astype(np.float32) * m3
                ).astype(np.uint8)

                sp: str = os.path.join(cls_dir, f"segmix_{i:04d}.jpg")
                success: bool = cv2.imwrite(sp, blended)
                if not success:
                    logger.debug("写入增强图片失败 / Failed to write augmented image: %s", sp)
                    cls_failures += 1
                    continue

                aug_paths.append(sp)
                aug_labels.append(cls_id)

            except cv2.error as e:
                logger.debug("SegMix OpenCV 错误 / SegMix OpenCV error (class %d, iter %d): %s", cls_id, i, e)
                cls_failures += 1
            except Exception as e:
                logger.debug("SegMix 异常 / SegMix exception (class %d, iter %d): %s", cls_id, i, e)
                cls_failures += 1

        if cls_failures > 0:
            logger.info(
                "  类别 %d: 成功 %d, 失败 %d / Class %d: %d success, %d failed",
                cls_id, n - cls_failures, cls_failures,
                cls_id, n - cls_failures, cls_failures,
            )
        total_failures += cls_failures

    logger.info(
        "SegMix 完成: 生成 %d 张增强图片，%d 次失败 / "
        "SegMix done: %d augmented images, %d failures",
        len(aug_paths), total_failures,
        len(aug_paths), total_failures,
    )
    return aug_paths, aug_labels
