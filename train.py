"""
训练主入口。

使用方式：
    python train.py --data_dir dataset/ --use_segmix
    python train.py --data_dir dataset/ --attention cbam --epochs 200
"""

import os
import argparse
import logging
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import Config
from utils import setup_logger, set_seed, count_parameters
from dataset import (
    load_data, build_transforms, WaferDataset,
    cluster_split, segmix_augment,
)
from model import WaferClassifier
from losses import FocalLoss, CenterLoss

logger = logging.getLogger("wafer")


def parse_args() -> Config:
    """解析命令行参数，覆盖默认配置。"""
    p = argparse.ArgumentParser(description="晶圆缺陷分类训练")
    p.add_argument("--data_dir", type=str, required=True)
    p.add_argument("--output_dir", type=str, default="output")
    p.add_argument("--model", type=str, default="efficientnet-b4")
    p.add_argument("--attention", type=str, default="cbam", choices=["cbam", "eca", "none"])
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--n_clusters", type=int, default=5)
    p.add_argument("--use_segmix", action="store_true")
    p.add_argument("--no_cluster", action="store_true")
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--seed", type=int, default=42)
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
    return cfg


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    focal: FocalLoss,
    center: CenterLoss,
    device: torch.device,
    center_w: float,
    grad_clip: float,
) -> tuple:
    """训练一个 epoch，返回 (平均 loss, 准确率 %)。"""
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for images, labels in tqdm(loader, desc="  训练", leave=False):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()

        logits, features = model(images, return_features=True)
        loss = focal(logits, labels) + center_w * center(features, labels)

        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        total_loss += loss.item()
        correct += logits.argmax(1).eq(labels).sum().item()
        total += labels.size(0)

    return total_loss / len(loader), 100.0 * correct / total


@torch.no_grad()
def evaluate(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> float:
    """验证，返回准确率 %。"""
    model.eval()
    correct, total = 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        correct += model(images).argmax(1).eq(labels).sum().item()
        total += labels.size(0)
    return 100.0 * correct / total


def main() -> None:
    cfg = parse_args()
    set_seed(cfg.seed)
    log = setup_logger(cfg.output_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── 1. 加载数据 ──
    log.info("=" * 50)
    log.info("📦 加载数据")
    paths, labels, class_names = load_data(cfg.data_dir)
    cfg.num_classes = len(class_names)
    log.info(f"  总计 {len(paths)} 张，{cfg.num_classes} 类")

    # ── 2. 划分 ──
    log.info("=" * 50)
    log.info("📂 划分训练/验证集")
    if cfg.use_cluster_split:
        tp, tl, vp, vl = cluster_split(paths, labels, cfg.n_clusters)
    else:
        from sklearn.model_selection import train_test_split
        idx_tr, idx_val = train_test_split(
            range(len(paths)), test_size=0.2, random_state=42, stratify=labels
        )
        tp, tl = [paths[i] for i in idx_tr], [labels[i] for i in idx_tr]
        vp, vl = [paths[i] for i in idx_val], [labels[i] for i in idx_val]
        log.info(f"  随机划分：训练 {len(tp)} | 验证 {len(vp)}")

    # ── 3. SegMix ──
    if cfg.use_segmix:
        ap, al = segmix_augment(
            tp, tl, cfg.num_classes, cfg.segmix_per_class,
            os.path.join(cfg.output_dir, "segmix_cache"),
        )
        tp += ap
        tl += al
        log.info(f"  增强后训练集：{len(tp)} 张")

    # ── 4. DataLoader ──
    train_ds = WaferDataset(tp, tl, build_transforms("train", cfg.image_size))
    val_ds = WaferDataset(vp, vl, build_transforms("val", cfg.image_size))
    train_loader = DataLoader(train_ds, cfg.batch_size, shuffle=True,
                              num_workers=cfg.num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, cfg.batch_size, shuffle=False,
                            num_workers=cfg.num_workers, pin_memory=True)

    # ── 5. 模型 ──
    log.info("=" * 50)
    log.info("🧠 创建模型")
    model = WaferClassifier(
        cfg.num_classes, cfg.model_name, cfg.attention,
        cfg.pretrained, cfg.dropout,
    ).to(device)
    total_p, train_p = count_parameters(model)
    log.info(f"  {cfg.model_name} + {cfg.attention} | {total_p/1e6:.1f}M 参数 | {device}")

    # ── 6. 损失 & 优化器 ──
    focal = FocalLoss(cfg.focal_gamma)
    center = CenterLoss(cfg.num_classes, model.feat_dim).to(device)
    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(center.parameters()),
        lr=cfg.lr, weight_decay=cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    # ── 7. 训练 ──
    log.info("=" * 50)
    log.info("🚀 开始训练")
    best_acc, no_improve = 0.0, 0
    os.makedirs(cfg.output_dir, exist_ok=True)

    for epoch in range(cfg.epochs):
        lr_now = scheduler.get_last_lr()[0]
        log.info(f"\nEpoch {epoch+1}/{cfg.epochs} (LR: {lr_now:.6f})")

        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, focal, center,
            device, cfg.center_loss_weight, cfg.grad_clip,
        )
        val_acc = evaluate(model, val_loader, device)
        scheduler.step()

        log.info(
            f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.1f}% | Val Acc: {val_acc:.1f}%"
        )

        if val_acc > best_acc:
            best_acc = val_acc
            no_improve = 0
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "center_state": center.state_dict(),
                "val_acc": val_acc,
                "class_names": class_names,
                "cfg": cfg,
            }, os.path.join(cfg.output_dir, "best_model.pth"))
            log.info(f"  ✅ 新最佳! Val Acc: {val_acc:.1f}%")
        else:
            no_improve += 1
            if cfg.early_stopping and no_improve >= cfg.patience:
                log.info(f"\n⚠️ 连续 {cfg.patience} 轮无改善，早停")
                break

    log.info("=" * 50)
    log.info(f"🎉 训练完成! 最佳 Val Acc: {best_acc:.1f}%")
    log.info(f"   模型: {os.path.join(cfg.output_dir, 'best_model.pth')}")


if __name__ == "__main__":
    main()
