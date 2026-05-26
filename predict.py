"""
推理脚本：预测单张/批量图片，可选 Grad-CAM 热力图可视化。

使用方式：
    python predict.py --model_path output/best_model.pth --image test.jpg
    python predict.py --model_path output/best_model.pth --image_dir test_images/
    python predict.py --model_path output/best_model.pth --image test.jpg --gradcam
"""

import os
import argparse
import logging
from typing import List, Tuple, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image

from config import Config
from model import WaferClassifier
from dataset import build_transforms

logger = logging.getLogger("wafer")


class GradCAM:
    """
    Grad-CAM 热力图生成器。

    用途：查看模型在预测时"关注了图片的哪个区域"。
    如果热力图聚焦在缺陷上 → 模型学对了。
    如果热力图在背景上 → 模型可能学歪了。

    Args:
        model:  分类模型。
        target_layer:  要可视化的特征层（默认用骨干网络最后一层）。
    """

    def __init__(self, model: torch.nn.Module, target_layer: Optional[torch.nn.Module] = None):
        self.model = model
        self.target_layer = target_layer or model.backbone._blocks[-1]
        self.gradients = None
        self.activations = None
        self._hooks = []

    def _register_hooks(self) -> None:
        def fwd_hook(module, input, output):
            self.activations = output.detach()

        def bwd_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self._hooks.append(self.target_layer.register_forward_hook(fwd_hook))
        self._hooks.append(self.target_layer.register_full_backward_hook(bwd_hook))

    def _remove_hooks(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def generate(self, img_tensor: torch.Tensor, target_class: int) -> np.ndarray:
        """
        生成 Grad-CAM 热力图。

        Args:
            img_tensor:    预处理后的图片张量 (1, 3, H, W)。
            target_class:  目标类别索引。

        Returns:
            热力图 numpy 数组 (H, W)，值域 [0, 1]。
        """
        self._register_hooks()
        self.model.eval()
        logits = self.model(img_tensor)
        self.model.zero_grad()
        logits[0, target_class].backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=img_tensor.shape[2:], mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        if cam.max() > 0:
            cam /= cam.max()

        self._remove_hooks()
        return cam

    def save_overlay(
        self,
        image_path: str,
        cam: np.ndarray,
        save_path: str,
    ) -> None:
        """将热力图叠加到原图上并保存。"""
        import cv2

        img = cv2.imread(image_path)
        if img is None:
            return
        img = cv2.resize(img, (cam.shape[1], cam.shape[0]))
        heatmap = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(img, 0.5, heatmap, 0.5, 0)
        cv2.imwrite(save_path, overlay)


def predict_single(
    model: torch.nn.Module,
    image_path: str,
    class_names: List[str],
    device: torch.device,
    gradcam: bool = False,
    output_dir: str = "output",
) -> Tuple[str, float]:
    """
    预测单张图片。

    Args:
        model:       训练好的模型。
        image_path:  图片路径。
        class_names: 类别名列表。
        device:      计算设备。
        gradcam:     是否生成热力图。
        output_dir:  热力图保存目录。

    Returns:
        (预测类别名, 置信度)
    """
    transform = build_transforms("val")
    img = Image.open(image_path).convert("RGB")
    tensor = transform(img).unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        logits = model(tensor)
        probs = F.softmax(logits, dim=1).cpu().numpy()[0]

    # 打印各类别概率
    print(f"\n📷 {image_path}")
    print("─" * 40)
    for i in np.argsort(probs)[::-1]:
        bar = "█" * int(probs[i] * 30)
        print(f"  {class_names[i]:>15s}  {probs[i]*100:5.1f}%  {bar}")

    pred_idx = int(probs.argmax())
    pred_name = class_names[pred_idx]
    confidence = probs[pred_idx] * 100
    print(f"\n  🎯 → {pred_name} ({confidence:.1f}%)")

    # Grad-CAM
    if gradcam:
        gc = GradCAM(model)
        cam = gc.generate(tensor, pred_idx)
        os.makedirs(output_dir, exist_ok=True)
        save_path = os.path.join(output_dir, f"gradcam_{os.path.basename(image_path)}")
        gc.save_overlay(image_path, cam, save_path)
        print(f"  🔥 Grad-CAM 已保存: {save_path}")

    return pred_name, confidence


def main() -> None:
    parser = argparse.ArgumentParser(description="晶圆缺陷推理")
    parser.add_argument("--model_path", type=str, required=True, help="模型文件路径")
    parser.add_argument("--image", type=str, help="单张图片")
    parser.add_argument("--image_dir", type=str, help="图片文件夹")
    parser.add_argument("--model", type=str, default="efficientnet-b4")
    parser.add_argument("--attention", type=str, default="cbam")
    parser.add_argument("--output_dir", type=str, default="output")
    parser.add_argument("--gradcam", action="store_true", help="生成 Grad-CAM 热力图")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 加载模型
    ckpt = torch.load(args.model_path, map_location=device, weights_only=False)
    class_names = ckpt.get("class_names", [str(i) for i in range(100)])
    model = WaferClassifier(len(class_names), args.model, args.attention, pretrained=False)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    print(f"模型加载完成 (Val Acc: {ckpt.get('val_acc', 'N/A')}%)")
    print(f"类别: {class_names}")

    if args.image:
        predict_single(model, args.image, class_names, device, args.gradcam, args.output_dir)

    elif args.image_dir:
        results = []
        for f in sorted(os.listdir(args.image_dir)):
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                p = os.path.join(args.image_dir, f)
                pred, conf = predict_single(model, p, class_names, device, args.gradcam, args.output_dir)
                results.append((f, pred, conf))

        print("\n" + "=" * 50)
        print("📊 汇总")
        print("=" * 50)
        for f, pred, conf in results:
            print(f"  {f:>30s} → {pred} ({conf:.1f}%)")


if __name__ == "__main__":
    main()
