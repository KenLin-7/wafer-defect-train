"""
推理脚本：用训练好的模型对单张图片或文件夹进行预测

使用方式：
  # 预测单张图片
  python predict.py --model_path output/best_model.pth --image test.jpg

  # 预测整个文件夹
  python predict.py --model_path output/best_model.pth --image_dir test_images/

  # 预测并生成 Grad-CAM 热力图
  python predict.py --model_path output/best_model.pth --image test.jpg --gradcam
"""

import os
import argparse
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import numpy as np

from train import WaferClassifier, build_transforms


def predict_single(model, image_path, class_names, device, gradcam=False):
    """预测单张图片"""
    transform = build_transforms('val')
    img = Image.open(image_path).convert('RGB')
    tensor = transform(img).unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        logits = model(tensor)
        probs = F.softmax(logits, dim=1).cpu().numpy()[0]

    # 打印结果
    print(f"\n📷 图片: {image_path}")
    print("─" * 40)

    # 按概率排序
    sorted_idx = np.argsort(probs)[::-1]
    for i in sorted_idx:
        bar = "█" * int(probs[i] * 30)
        print(f"  {class_names[i]:>15s}  {probs[i]*100:5.1f}%  {bar}")

    predicted = class_names[sorted_idx[0]]
    confidence = probs[sorted_idx[0]] * 100
    print(f"\n  🎯 预测结果: {predicted} (置信度: {confidence:.1f}%)")

    return predicted, confidence


def main():
    parser = argparse.ArgumentParser(description='晶圆缺陷推理')
    parser.add_argument('--model_path', type=str, required=True, help='模型路径')
    parser.add_argument('--image', type=str, help='单张图片路径')
    parser.add_argument('--image_dir', type=str, help='图片文件夹路径')
    parser.add_argument('--model_name', type=str, default='efficientnet-b4')
    parser.add_argument('--attention', type=str, default='cbam')
    parser.add_argument('--gradcam', action='store_true', help='生成Grad-CAM热力图')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 加载模型
    checkpoint = torch.load(args.model_path, map_location=device)
    class_names = checkpoint.get('class_names', [str(i) for i in range(100)])
    num_classes = len(class_names)

    model = WaferClassifier(num_classes, args.model_name, args.attention, pretrained=False)
    model.load_state_dict(checkpoint['model_state'])
    model.to(device)

    print(f"模型加载完成 (Val Acc: {checkpoint.get('val_acc', 'N/A')})")
    print(f"类别: {class_names}")

    # 预测
    if args.image:
        predict_single(model, args.image, class_names, device, args.gradcam)

    elif args.image_dir:
        results = []
        for fname in sorted(os.listdir(args.image_dir)):
            if fname.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                path = os.path.join(args.image_dir, fname)
                pred, conf = predict_single(model, path, class_names, device)
                results.append((fname, pred, conf))

        print("\n" + "=" * 60)
        print("📊 汇总")
        print("=" * 60)
        for fname, pred, conf in results:
            print(f"  {fname:>30s} → {pred} ({conf:.1f}%)")


if __name__ == "__main__":
    main()
