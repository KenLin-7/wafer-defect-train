"""
工具模块：日志配置、随机种子、指标计算。
Utility module: logging setup, random seed, metric computation.

提供训练和推理流程中通用的辅助函数，避免重复代码。
Provides common helper functions used across training and inference pipelines.

使用方式 / Usage:
    from utils import setup_logger, set_seed, count_parameters
"""

import os
import random
import logging
from typing import List, Optional, Tuple

import numpy as np
import torch


def setup_logger(
    output_dir: str,
    name: str = "wafer",
    log_file: str = "train.log",
) -> logging.Logger:
    """
    配置并返回 logger，同时输出到控制台和文件。
    Configure and return a logger that outputs to both console and file.

    Args:
        output_dir: 日志文件保存目录 / Directory to save the log file.
        name:       logger 名称 / Logger name.
        log_file:   日志文件名 / Log file name.

    Returns:
        配置好的 logging.Logger 实例 / Configured Logger instance.
    """
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    fmt = logging.Formatter(
        "[%(asctime)s] %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # 控制台输出 / Console handler
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    # 文件输出 / File handler
    os.makedirs(output_dir, exist_ok=True)
    fh = logging.FileHandler(
        os.path.join(output_dir, log_file), encoding="utf-8",
    )
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger


def set_seed(seed: int) -> None:
    """
    固定所有随机种子，保证实验可复现。
    Fix all random seeds to ensure reproducibility.

    涵盖 Python random、NumPy、PyTorch CPU/GPU、CuDNN。
    Covers Python random, NumPy, PyTorch CPU/GPU, and CuDNN.

    Args:
        seed: 随机种子值 / Random seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def count_parameters(model: torch.nn.Module) -> Tuple[int, int]:
    """
    统计模型参数量。
    Count model parameters.

    Args:
        model: PyTorch 模型 / PyTorch model.

    Returns:
        (总参数量, 可训练参数量) / (total_params, trainable_params).
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def compute_confusion_matrix(
    y_true: List[int],
    y_pred: List[int],
    num_classes: int,
) -> np.ndarray:
    """
    计算混淆矩阵。
    Compute the confusion matrix.

    Args:
        y_true:      真实标签列表 / List of ground-truth labels.
        y_pred:      预测标签列表 / List of predicted labels.
        num_classes: 类别数量 / Number of classes.

    Returns:
        混淆矩阵 (num_classes, num_classes) / Confusion matrix array.
    """
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            matrix[t, p] += 1
    return matrix


def print_confusion_matrix(
    matrix: np.ndarray,
    class_names: List[str],
    logger: Optional[logging.Logger] = None,
) -> None:
    """
    以表格形式打印混淆矩阵。
    Print the confusion matrix in a readable table format.

    Args:
        matrix:      混淆矩阵数组 / Confusion matrix array.
        class_names: 类别名列表 / List of class names.
        logger:      可选 logger / Optional logger instance.
    """
    n = len(class_names)
    header = f"{'':>15s}" + "".join(f"{c[:8]:>9s}" for c in class_names)
    lines = [header, "-" * len(header)]
    for i in range(n):
        row = f"{class_names[i]:>15s}" + "".join(
            f"{matrix[i, j]:>9d}" for j in range(n)
        )
        lines.append(row)
    lines.append("-" * len(header))

    # 计算每类召回率 / Per-class recall
    recall_parts: List[str] = []
    for i in range(n):
        total = matrix[i].sum()
        recall = matrix[i, i] / total * 100 if total > 0 else 0.0
        recall_parts.append(f"{class_names[i]}: {recall:.1f}%")
    lines.append("Recall: " + " | ".join(recall_parts))

    text = "\n".join(lines)
    if logger:
        logger.info("\n" + text)
    else:
        print(text)
