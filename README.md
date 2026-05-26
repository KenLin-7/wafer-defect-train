# 晶圆缺陷分类训练框架

基于 EfficientNet + CBAM注意力 + Focal Loss + SegMix增强 的晶圆缺陷分类框架。

## 解决的三大问题

| 问题 | 解决方案 |
|------|---------|
| 训练准确率高但实际低 | 聚类分组划分训练/验证集，防止数据泄露 |
| 两种缺陷太相似 | CBAM注意力 + Focal Loss 聚焦困难样本 |
| 换晶圆就不认识 | SegMix 把缺陷贴到不同背景上训练 |

## 项目结构

```
├── config.py      # 配置参数（dataclass）
├── model.py       # 模型定义（注意力 + EfficientNet）
├── losses.py      # 损失函数（FocalLoss + CenterLoss）
├── dataset.py     # 数据加载、聚类划分、SegMix增强
├── train.py       # 训练入口
├── predict.py     # 推理（含Grad-CAM热力图）
└── utils.py       # 工具函数
```

## 快速开始

```bash
pip install torch torchvision efficientnet-pytorch scikit-learn opencv-python pillow tqdm

# 训练（聚类划分 + SegMix + CBAM）
python train.py --data_dir dataset/ --use_segmix

# 推理
python predict.py --model_path output/best_model.pth --image test.jpg

# 带热力图推理
python predict.py --model_path output/best_model.pth --image test.jpg --gradcam
```

## 全部参数

```
--data_dir       数据目录（必填）
--output_dir     输出目录
--model          EfficientNet版本: b0~b7
--attention      注意力类型: cbam/eca/none
--epochs         训练轮数
--batch_size     批大小
--lr             学习率
--n_clusters     聚类分组数
--use_segmix     启用SegMix增强
--no_cluster     不用聚类划分
--patience       早停耐心值
```

## License

MIT
