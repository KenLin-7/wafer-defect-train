"""
训练主入口：模型训练、验证、早停、TensorBoard 日志。
Training entry point: model training, validation, early stopping, TensorBoard logging.

支持的功能 / Supported features:
    - FocalLoss + CenterLoss 联合训练 / Joint FocalLoss + CenterLoss training
    - 早停 (Early Stopping) / Early stopping
    - 梯度裁剪 (Gradient Clipping) / Gradient clipping
    - TensorBoard 可视化 / TensorBoard visualization
    - 混淆矩阵打印 / Confusion matrix printing
    - 聚类分组划分 / Cluster-based train/val split
    - SegMix 数据增强 / SegMix data augmentation

使用方式 / Usage:
    python train.py --data_dir dataset/
    python train.py --data_dir dataset/ --use_segmix --epochs 200
    python train.py --data_dir dataset/ --attention cbam --tensorboard
"""

import os
import argparse
import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import Config
from dataset import (
    WaferDataset,
    build_transforms,
    cluster_split,
    load_data,
    segmix_augment,
)
from losses import CenterLoss, FocalLoss
from model import WaferClassifier
from utils import (
    compute_confusion_matrix,
    count_parameters,
    print_confusion_matrix,
    set_seed,
    setup_logger,
)

logger = logging.getLogger("wafer")


def parse_args() -> Config:
    """
    解析命令行参数，覆盖默认配置。
    Parse command-line arguments and override default config.

    Returns:
        填充后的 Config 对象 / Populated Config object.
    """
    p = argparse.ArgumentParser(
        description="晶圆缺陷分类训练 / Wafer Defect Classification Training",
    )
    p.add_argument("--data_dir", type=str, required=True,
                   help="数据集目录 / Dataset directory")
    p.add_argument("--output_dir", type=str, default="output",
                   help="输出目录 / Output directory")
    p.add_argument("--model", type=str, default="efficientnet-b4",
                   help="EfficientNet 版本 / EfficientNet variant")
    p.add_argument("--attention", type=str, default="cbam",
                   choices=["cbam", "eca", "none"],
                   help="注意力类型 / Attention type")
    p.add_argument("--epochs", type=int, default=100,
                   help="训练轮数 / Number of epochs")
    p.add_argument("--batch_size", type=int, default=32,
                   help="批大小 / Batch size")
    p.add_argument("--lr", type=float, default=1e-4,
                   help="学习率 / Learning rate")
    p.add_argument("--n_clusters", type=int, default=5,
                   help="聚类数 / Number of clusters")
    p.add_argument("--use_segmix", action="store_true",
                   help="启用 SegMix 增强 / Enable SegMix augmentation")
    p.add_argument("--no_cluster", action="store_true",
                   help="禁用聚类划分 / Disable cluster split")
    p.add_argument("--patience", type=int, default=15,
                   help="早停耐心值 / Early stopping patience")
    p.add_argument("--seed", type=int, default=42,
                   help="随机种子 / Random seed")
    p.add_argument("--tensorboard", action="store_true",
                   help="启用 TensorBoard 日志 / Enable TensorBoard logging")
    p.add_argument("--no_early_stop", action="store_true",
                   help="禁用早停 / Disable early stopping")
    args = p.parse_args()

    cfg = Config()
    cfg.data_dir = args.data_dir
    cfg.output_dir = args.output_dir
    cfg.model_name = args.model
    cfg.attention = args.attention
    cfg.epochs = args.epochs
    cfg.batch_size = args.batch_size
    cfg.lr = args.lr
    cfg.n_clusters = args.n_clusters
    cfg.use_segmix = args.use_segmix
    cfg.use_cluster_split = not args.no_cluster
    cfg.patience = args.patience
    cfg.seed = args.seed
    cfg.early_stopping = not args.no_early_stop

    # 附加 TensorBoard 标志（不在 Config dataclass 中）
    # Attach TensorBoard flag (not in Config dataclass)
    cfg._tensorboard = args.tensorboard  # type: ignore[attr-defined]

    return cfg


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    focal: FocalLoss,
    center: CenterLoss,
    device: torch.device,
    center_w: float,
    grad_clip: float,
) -> Tuple[float, float]:
    """
    训练一个 epoch。
    Train for one epoch.

    每个 batch 的流程 / Per-batch pipeline:
        1. 前向传播，获取 logits 和 features
        2. 计算 FocalLoss + CenterLoss 加权组合
        3. 反向传播 + 梯度裁剪
        4. 优化器更新参数

    Args:
        model:      分类模型 / Classification model.
        loader:     训练数据加载器 / Training data loader.
        optimizer:  优化器 / Optimizer.
        focal:      FocalLoss 实例 / FocalLoss instance.
        center:     CenterLoss 实例 / CenterLoss instance.
        device:     计算设备 / Compute device.
        center_w:   Center Loss 权重 / Center loss weight.
        grad_clip:  梯度裁剪阈值 / Gradient clipping max norm.

    Returns:
        (平均损失, 训练准确率%) / (mean_loss, train_accuracy%).
    """
    model.train()
    total_loss: float = 0.0
    correct: int = 0
    total: int = 0

    for images, labels in tqdm(loader, desc="  训练 / Train", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()
        logits, features = model(images, return_features=True)
        loss: torch.Tensor = focal(logits, labels) + center_w * center(features, labels)
        loss.backward()

        # 梯度裁剪 / Gradient clipping
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

        optimizer.step()

        total_loss += loss.item()
        correct += logits.argmax(dim=1).eq(labels).sum().item()
        total += labels.size(0)

    avg_loss: float = total_loss / max(len(loader), 1)
    accuracy: float = 100.0 * correct / max(total, 1)
    return avg_loss, accuracy


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[float, List[int], List[int]]:
    """
    验证评估。
    Evaluate on the validation set.

    Args:
        model:  分类模型 / Classification model.
        loader: 验证数据加载器 / Validation data loader.
        device: 计算设备 / Compute device.

    Returns:
        (准确率%, 全部真实标签, 全部预测标签)
        (accuracy%, all_true_labels, all_pred_labels).
    """
    model.eval()
    correct: int = 0
    total: int = 0
    all_true: List[int] = []
    all_pred: List[int] = []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        preds: torch.Tensor = logits.argmax(dim=1)
        correct += preds.eq(labels).sum().item()
        total += labels.size(0)
        all_true.extend(labels.cpu().tolist())
        all_pred.extend(preds.cpu().tolist())

    accuracy: float = 100.0 * correct / max(total, 1)
    return accuracy, all_true, all_pred


def main() -> None:
    """
    训练主函数。
    Training main function.

    完整流程 / Full pipeline:
        1. 解析参数 & 初始化 / Parse args & initialize
        2. 加载数据 / Load data
        3. 划分训练/验证集 / Train/val split
        4. 可选 SegMix 增强 / Optional SegMix augmentation
        5. 构建 DataLoader / Build DataLoaders
        6. 创建模型、损失函数、优化器 / Create model, losses, optimizer
        7. 训练循环（含早停）/ Training loop (with early stopping)
        8. 打印最终混淆矩阵 / Print final confusion matrix
    """
    cfg = parse_args()
    set_seed(cfg.seed)
    log = setup_logger(cfg.output_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── 1. 加载数据 / Load data ──
    log.info("=" * 60)
    log.info("加载数据 / Loading data from: %s", cfg.data_dir)
    paths: List[str]
    labels: List[int]
    class_names: List[str]
    paths, labels, class_names = load_data(cfg.data_dir)
    cfg.num_classes = len(class_names)
    log.info("总计 %d 张，%d 类 / Total %d images, %d classes", len(paths), cfg.num_classes, len(paths), cfg.num_classes)

    # ── 2. 划分 / Train/val split ──
    log.info("=" * 60)
    log.info("划分训练/验证集 / Splitting train/val sets")
    tp: List[str]
    tl: List[int]
    vp: List[str]
    vl: List[int]
    if cfg.use_cluster_split:
        tp, tl, vp, vl = cluster_split(paths, labels, cfg.n_clusters)
    else:
        from sklearn.model_selection import train_test_split
        idx_tr, idx_val = train_test_split(
            range(len(paths)), test_size=0.2,
            random_state=42, stratify=labels,
        )
        tp = [paths[i] for i in idx_tr]
        tl = [labels[i] for i in idx_tr]
        vp = [paths[i] for i in idx_val]
        vl = [labels[i] for i in idx_val]
        log.info("随机划分：训练 %d | 验证 %d / Random split: train %d | val %d", len(tp), len(vp), len(tp), len(vp))

    # ── 3. SegMix / SegMix augmentation ──
    if cfg.use_segmix:
        ap: List[str]
        al: List[int]
        ap, al = segmix_augment(
            tp, tl, cfg.num_classes, cfg.segmix_per_class,
            os.path.join(cfg.output_dir, "segmix_cache"),
        )
        tp += ap
        tl += al
        log.info("增强后训练集：%d 张 / Augmented train set: %d images", len(tp), len(tp))

    # ── 4. DataLoader ──
    train_ds = WaferDataset(tp, tl, build_transforms("train", cfg.image_size))
    val_ds = WaferDataset(vp, vl, build_transforms("val", cfg.image_size))
    train_loader = DataLoader(
        train_ds, cfg.batch_size, shuffle=True,
        num_workers=cfg.num_workers, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, cfg.batch_size, shuffle=False,
        num_workers=cfg.num_workers, pin_memory=True,
    )

    # ── 5. 模型 / Model ──
    log.info("=" * 60)
    log.info("创建模型 / Creating model")
    model = WaferClassifier(
        num_classes=cfg.num_classes,
        model_name=cfg.model_name,
        attention=cfg.attention,
        pretrained=cfg.pretrained,
        dropout=cfg.dropout,
    ).to(device)
    total_p: int
    train_p: int
    total_p, train_p = count_parameters(model)
    log.info(
        "%s + %s | %.1fM 参数 (%.1fM 可训练) | %s",
        cfg.model_name, cfg.attention, total_p / 1e6, train_p / 1e6, device,
    )

    # ── 6. 损失 & 优化器 / Losses & Optimizer ──
    focal = FocalLoss(cfg.focal_gamma)
    center = CenterLoss(cfg.num_classes, model.feat_dim).to(device)
    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(center.parameters()),
        lr=cfg.lr, weight_decay=cfg.weight_decay,
    )

    # 学习率调度器 / LR Scheduler
    if cfg.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    elif cfg.scheduler == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)
    else:
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda epoch: 1.0)

    # ── TensorBoard / TensorBoard writer ──
    writer: Optional[object] = None
    use_tensorboard: bool = getattr(cfg, "_tensorboard", False)
    if use_tensorboard:
        try:
            from torch.utils.tensorboard import SummaryWriter
            tb_dir: str = os.path.join(cfg.output_dir, "tensorboard")
            writer = SummaryWriter(log_dir=tb_dir)
            log.info("TensorBoard 日志目录 / TensorBoard log dir: %s", tb_dir)
        except ImportError:
            log.warning(
                "tensorboard 未安装，跳过 TensorBoard 日志 / "
                "tensorboard not installed, skipping TensorBoard logging",
            )
            use_tensorboard = False

    # ── 7. 训练循环 / Training loop ──
    log.info("=" * 60)
    log.info("开始训练 / Starting training")
    best_acc: float = 0.0
    no_improve: int = 0
    os.makedirs(cfg.output_dir, exist_ok=True)

    for epoch in range(cfg.epochs):
        lr_now: float = scheduler.get_last_lr()[0]
        log.info("Epoch %d/%d (LR: %.6f)", epoch + 1, cfg.epochs, lr_now)

        train_loss: float
        train_acc: float
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, focal, center,
            device, cfg.center_loss_weight, cfg.grad_clip,
        )
        val_acc: float
        val_true: List[int]
        val_pred: List[int]
        val_acc, val_true, val_pred = evaluate(model, val_loader, device)
        scheduler.step()

        log.info(
            "  Train Loss: %.4f | Train Acc: %.1f%% | Val Acc: %.1f%%",
            train_loss, train_acc, val_acc,
        )

        # TensorBoard 日志 / TensorBoard logging
        if use_tensorboard and writer is not None:
            writer.add_scalar("Loss/train", train_loss, epoch)
            writer.add_scalar("Accuracy/train", train_acc, epoch)
            writer.add_scalar("Accuracy/val", val_acc, epoch)
            writer.add_scalar("LR", lr_now, epoch)

        # 模型保存 & 早停 / Model saving & early stopping
        if val_acc > best_acc:
            best_acc = val_acc
            no_improve = 0
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "center_state": center.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "val_acc": val_acc,
                "class_names": class_names,
                "cfg": {
                    "model_name": cfg.model_name,
                    "attention": cfg.attention,
                    "num_classes": cfg.num_classes,
                    "dropout": cfg.dropout,
                    "feat_dim": model.feat_dim,
                    "image_size": cfg.image_size,
                },
            }, os.path.join(cfg.output_dir, "best_model.pth"))
            log.info("  新最佳! Val Acc: %.1f%% / New best! Val Acc: %.1f%%", val_acc, val_acc)

            # 最佳 epoch 混淆矩阵 / Confusion matrix at best epoch
            cm = compute_confusion_matrix(val_true, val_pred, cfg.num_classes)
            print_confusion_matrix(cm, class_names, log)
        else:
            no_improve += 1
            if cfg.early_stopping and no_improve >= cfg.patience:
                log.info(
                    "连续 %d 轮无改善，早停 / "
                    "No improvement for %d epochs, early stopping",
                    cfg.patience, cfg.patience,
                )
                break

    # ── 8. 训练结束 / Training finished ──
    if use_tensorboard and writer is not None:
        writer.close()

    log.info("=" * 60)
    log.info("训练完成! 最佳 Val Acc: %.1f%%", best_acc)
    log.info("模型保存于 / Model saved at: %s", os.path.join(cfg.output_dir, "best_model.pth"))

    # 最终混淆矩阵 / Final confusion matrix
    log.info("最终验证集混淆矩阵 / Final validation confusion matrix:")
    cm_final = compute_confusion_matrix(val_true, val_pred, cfg.num_classes)
    print_confusion_matrix(cm_final, class_names, log)


if __name__ == "__main__":
    main()
