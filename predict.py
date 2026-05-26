"""
推理脚本：单张/批量预测，Grad-CAM 热力图，CSV 结果输出。
Inference script: single/batch prediction, Grad-CAM heatmap, CSV output.

支持的模式 / Supported modes:
    1. 单张图片预测 / Single image prediction
    2. 批量文件夹预测 / Batch directory prediction
    3. Grad-CAM 热力图可视化 / Grad-CAM heatmap visualization
    4. CSV 格式结果输出 / CSV format result output

使用方式 / Usage:
    # 单张预测 / Single prediction
    python predict.py --model_path output/best_model.pth --image test.jpg

    # 批量预测 + CSV / Batch prediction + CSV
    python predict.py --model_path output/best_model.pth --image_dir test_images/ --csv results.csv

    # Grad-CAM 热力图 / Grad-CAM heatmap
    python predict.py --model_path output/best_model.pth --image test.jpg --gradcam
"""

import os
import csv
import argparse
import logging
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from config import Config
from dataset import build_transforms
from model import WaferClassifier

logger = logging.getLogger("wafer")


# ═══════════════════════════════════════════════════════════
#  Grad-CAM 热力图 / Grad-CAM Heatmap
# ═══════════════════════════════════════════════════════════

class GradCAM:
    """
    Grad-CAM 热力图生成器。
    Grad-CAM heatmap generator.

    通过梯度加权的特征图可视化模型关注的区域。
    如果热力图聚焦在缺陷上 → 模型学对了。
    如果热力图在背景上 → 模型可能学歪了。

    Visualizes which regions the model focuses on via gradient-weighted
    feature maps. If the heatmap focuses on defects → model learned correctly.
    If on background → model may have learned spurious features.

    论文 / Paper: Selvaraju et al., "Grad-CAM" (ICCV 2017).

    Args:
        model:        分类模型 / Classification model.
        target_layer: 要可视化的特征层 / Target feature layer for visualization.
    """

    def __init__(
        self,
        model: nn.Module,
        target_layer: Optional[nn.Module] = None,
    ) -> None:
        self.model: nn.Module = model
        self.target_layer: nn.Module = (
            target_layer or model.backbone._blocks[-1]
        )
        self.gradients: Optional[torch.Tensor] = None
        self.activations: Optional[torch.Tensor] = None
        self._hooks: List[torch.utils.hooks.RemovableHook] = []

    def _register_hooks(self) -> None:
        """注册前向和反向传播钩子。 / Register forward and backward hooks."""
        def fwd_hook(
            module: nn.Module,
            input: Tuple[torch.Tensor, ...],
            output: torch.Tensor,
        ) -> None:
            self.activations = output.detach()

        def bwd_hook(
            module: nn.Module,
            grad_input: Tuple[torch.Tensor, ...],
            grad_output: Tuple[torch.Tensor, ...],
        ) -> None:
            self.gradients = grad_output[0].detach()

        self._hooks.append(self.target_layer.register_forward_hook(fwd_hook))
        self._hooks.append(
            self.target_layer.register_full_backward_hook(bwd_hook),
        )

    def _remove_hooks(self) -> None:
        """移除所有已注册的钩子。 / Remove all registered hooks."""
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def generate(
        self,
        img_tensor: torch.Tensor,
        target_class: int,
    ) -> np.ndarray:
        """
        生成 Grad-CAM 热力图。
        Generate a Grad-CAM heatmap.

        Args:
            img_tensor:    预处理后的图片张量 (1, 3, H, W) / Preprocessed image tensor.
            target_class:  目标类别索引 / Target class index.

        Returns:
            热力图 numpy 数组 (H, W)，值域 [0, 1] / Heatmap array (H, W), range [0, 1].
        """
        self._register_hooks()
        self.model.eval()

        logits: torch.Tensor = self.model(img_tensor)
        self.model.zero_grad()
        logits[0, target_class].backward(retain_graph=False)

        if self.gradients is None or self.activations is None:
            self._remove_hooks()
            return np.zeros(img_tensor.shape[2:], dtype=np.float32)

        weights: torch.Tensor = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam: torch.Tensor = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(
            cam, size=img_tensor.shape[2:],
            mode="bilinear", align_corners=False,
        )
        cam_np: np.ndarray = cam.squeeze().cpu().numpy()

        if cam_np.max() > 0:
            cam_np = cam_np / cam_np.max()

        self._remove_hooks()
        return cam_np

    def save_overlay(
        self,
        image_path: str,
        cam: np.ndarray,
        save_path: str,
        alpha: float = 0.5,
    ) -> bool:
        """
        将热力图叠加到原图上并保存。
        Overlay the heatmap on the original image and save.

        Args:
            image_path: 原图路径 / Original image path.
            cam:        热力图数组 (H, W) / Heatmap array.
            save_path:  保存路径 / Output save path.
            alpha:      原图透明度 / Original image opacity.

        Returns:
            是否成功 / Whether the save was successful.
        """
        img: Optional[np.ndarray] = cv2.imread(image_path)
        if img is None:
            logger.warning("无法读取图片 / Cannot read image: %s", image_path)
            return False

        img = cv2.resize(img, (cam.shape[1], cam.shape[0]))
        heatmap: np.ndarray = cv2.applyColorMap(
            (cam * 255).astype(np.uint8), cv2.COLORMAP_JET,
        )
        overlay: np.ndarray = cv2.addWeighted(img, alpha, heatmap, 1 - alpha, 0)
        success: bool = cv2.imwrite(save_path, overlay)

        if success:
            logger.info("Grad-CAM 已保存 / Grad-CAM saved: %s", save_path)
        else:
            logger.warning("Grad-CAM 保存失败 / Grad-CAM save failed: %s", save_path)
        return success


# ═══════════════════════════════════════════════════════════
#  预测函数 / Prediction Functions
# ═══════════════════════════════════════════════════════════

def predict_single(
    model: nn.Module,
    image_path: str,
    class_names: List[str],
    device: torch.device,
    gradcam: bool = False,
    output_dir: str = "output",
) -> Tuple[str, float]:
    """
    预测单张图片的缺陷类别。
    Predict the defect class of a single image.

    Args:
        model:       训练好的模型 / Trained model.
        image_path:  图片路径 / Image file path.
        class_names: 类别名列表 / Class name list.
        device:      计算设备 / Compute device.
        gradcam:     是否生成 Grad-CAM 热力图 / Whether to generate Grad-CAM heatmap.
        output_dir:  热力图保存目录 / Heatmap output directory.

    Returns:
        (预测类别名, 置信度百分比) / (predicted_class_name, confidence_percentage).
    """
    transform = build_transforms("val")
    try:
        img = Image.open(image_path).convert("RGB")
    except Exception as e:
        logger.error("无法打开图片 / Cannot open image %s: %s", image_path, e)
        return "unknown", 0.0

    tensor: torch.Tensor = transform(img).unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        logits: torch.Tensor = model(tensor)
        probs: np.ndarray = F.softmax(logits, dim=1).cpu().numpy()[0]

    # 各类别概率 / Per-class probabilities
    logger.info("图片 / Image: %s", image_path)
    for i in np.argsort(probs)[::-1]:
        bar: str = "#" * int(probs[i] * 30)
        logger.info(
            "  %-20s %5.1f%% %s",
            class_names[i], probs[i] * 100, bar,
        )

    pred_idx: int = int(probs.argmax())
    pred_name: str = class_names[pred_idx]
    confidence: float = probs[pred_idx] * 100
    logger.info("  -> 预测 / Prediction: %s (%.1f%%)", pred_name, confidence)

    # Grad-CAM 热力图 / Grad-CAM heatmap
    if gradcam:
        gc = GradCAM(model)
        cam: np.ndarray = gc.generate(tensor, pred_idx)
        os.makedirs(output_dir, exist_ok=True)
        basename: str = os.path.splitext(os.path.basename(image_path))[0]
        save_path: str = os.path.join(output_dir, f"gradcam_{basename}.jpg")
        gc.save_overlay(image_path, cam, save_path)

    return pred_name, confidence


def predict_batch(
    model: nn.Module,
    image_dir: str,
    class_names: List[str],
    device: torch.device,
    gradcam: bool = False,
    output_dir: str = "output",
    csv_path: Optional[str] = None,
) -> List[Dict[str, object]]:
    """
    批量预测文件夹中的所有图片。
    Batch predict all images in a directory.

    Args:
        model:       训练好的模型 / Trained model.
        image_dir:   图片文件夹路径 / Image directory path.
        class_names: 类别名列表 / Class name list.
        device:      计算设备 / Compute device.
        gradcam:     是否生成 Grad-CAM 热力图 / Whether to generate Grad-CAM heatmap.
        output_dir:  热力图保存目录 / Heatmap output directory.
        csv_path:    CSV 输出路径，None 则不输出 / CSV output path; None to skip.

    Returns:
        预测结果列表 / List of prediction result dicts, each containing:
            - filename: 文件名 / Filename
            - predicted: 预测类别 / Predicted class
            - confidence: 置信度 / Confidence percentage
    """
    supported_ext: Tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".tif")
    files: List[str] = sorted([
        f for f in os.listdir(image_dir)
        if f.lower().endswith(supported_ext)
    ])

    if not files:
        logger.warning("目录中无图片文件 / No image files in: %s", image_dir)
        return []

    logger.info("批量预测 %d 张图片 / Batch predicting %d images", len(files), len(files))

    results: List[Dict[str, object]] = []
    for f in files:
        filepath: str = os.path.join(image_dir, f)
        pred_name: str
        confidence: float
        pred_name, confidence = predict_single(
            model, filepath, class_names, device, gradcam, output_dir,
        )
        results.append({
            "filename": f,
            "predicted": pred_name,
            "confidence": round(confidence, 2),
        })

    # 打印汇总 / Print summary
    logger.info("=" * 60)
    logger.info("批量预测汇总 / Batch prediction summary")
    logger.info("=" * 60)
    for r in results:
        logger.info(
            "  %-30s -> %s (%.1f%%)",
            r["filename"], r["predicted"], r["confidence"],
        )

    # CSV 输出 / CSV output
    if csv_path:
        _save_csv(results, csv_path)

    return results


def _save_csv(
    results: List[Dict[str, object]],
    csv_path: str,
) -> None:
    """
    将预测结果保存为 CSV 文件。
    Save prediction results to a CSV file.

    Args:
        results:  预测结果列表 / List of prediction result dicts.
        csv_path: CSV 文件保存路径 / CSV file save path.
    """
    fieldnames: List[str] = ["filename", "predicted", "confidence"]
    os.makedirs(os.path.dirname(csv_path) if os.path.dirname(csv_path) else ".", exist_ok=True)

    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    logger.info("CSV 结果已保存 / CSV results saved: %s", csv_path)


# ═══════════════════════════════════════════════════════════
#  命令行入口 / CLI Entry Point
# ═══════════════════════════════════════════════════════════

def main() -> None:
    """
    推理主函数。
    Inference main function.

    解析命令行参数，加载模型，执行单张或批量预测。
    Parses CLI arguments, loads model, performs single or batch prediction.
    """
    parser = argparse.ArgumentParser(
        description="晶圆缺陷推理 / Wafer Defect Inference",
    )
    parser.add_argument(
        "--model_path", type=str, required=True,
        help="模型文件路径 / Model checkpoint path",
    )
    parser.add_argument(
        "--image", type=str, default=None,
        help="单张图片路径 / Single image path",
    )
    parser.add_argument(
        "--image_dir", type=str, default=None,
        help="图片文件夹路径 / Image directory for batch prediction",
    )
    parser.add_argument(
        "--model", type=str, default="efficientnet-b4",
        help="EfficientNet 版本 / EfficientNet variant",
    )
    parser.add_argument(
        "--attention", type=str, default="cbam",
        help="注意力类型 / Attention type",
    )
    parser.add_argument(
        "--output_dir", type=str, default="output",
        help="输出目录 / Output directory",
    )
    parser.add_argument(
        "--gradcam", action="store_true",
        help="生成 Grad-CAM 热力图 / Generate Grad-CAM heatmap",
    )
    parser.add_argument(
        "--csv", type=str, default=None,
        help="CSV 输出路径 (仅批量模式) / CSV output path (batch mode only)",
    )
    args = parser.parse_args()

    if not args.image and not args.image_dir:
        parser.error("请指定 --image 或 --image_dir / Please specify --image or --image_dir")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 加载模型 / Load model
    logger.info("加载模型 / Loading model: %s", args.model_path)
    ckpt: Dict = torch.load(args.model_path, map_location=device, weights_only=False)
    class_names: List[str] = ckpt.get("class_names", [str(i) for i in range(100)])

    model = WaferClassifier(
        num_classes=len(class_names),
        model_name=args.model,
        attention=args.attention,
        pretrained=False,
    )
    model.load_state_dict(ckpt["model_state"])
    model.to(device)

    val_acc = ckpt.get("val_acc", "N/A")
    logger.info(
        "模型加载完成 (Val Acc: %s) / Model loaded (Val Acc: %s)",
        val_acc, val_acc,
    )
    logger.info("类别 / Classes: %s", class_names)

    # 单张预测 / Single prediction
    if args.image:
        predict_single(
            model, args.image, class_names, device,
            args.gradcam, args.output_dir,
        )

    # 批量预测 / Batch prediction
    elif args.image_dir:
        predict_batch(
            model, args.image_dir, class_names, device,
            args.gradcam, args.output_dir, args.csv,
        )


if __name__ == "__main__":
    main()
