# 晶圆缺陷分类训练框架

基于 EfficientNet + CBAM注意力 + Focal Loss + SegMix增强 的晶圆缺陷分类训练框架。

## 融合 WaferDC 核心思路

- **特征聚类分组**：按图片特征聚类划分训练/验证集，防止数据泄露
- **SegMix 增强**：从缺陷图抠出缺陷贴到不同背景，增强泛化能力
- **注意力机制**：CBAM/ECA/CoordAtt，让模型聚焦缺陷关键区域
- **Focal Loss + Center Loss**：聚焦困难样本 + 特征空间类间分离

## 数据目录结构

```
dataset/
├── class_0/       # 缺陷类别0（文件夹名随意，按字母排序编号）
│   ├── 001.jpg
│   ├── 002.jpg
│   └── ...
├── class_1/       # 缺陷类别1
│   └── ...
└── class_2/       # 缺陷类别2
    └── ...
```

## 安装依赖

```bash
pip install torch torchvision efficientnet-pytorch scikit-learn opencv-python pillow tqdm
```

## 使用方式

### 基础训练（聚类划分 + CBAM + Focal Loss）
```bash
python train.py --data_dir dataset/ --model efficientnet-b4 --attention cbam
```

### 完整训练（聚类划分 + SegMix增强 + CBAM + Focal Loss）
```bash
python train.py --data_dir dataset/ --model efficientnet-b4 --attention cbam --use_segmix
```

### 快速实验（随机划分，不加增强）
```bash
python train.py --data_dir dataset/ --model efficientnet-b0 --attention eca --no_cluster_split
```

### 全部参数
```
--data_dir       数据目录路径
--output_dir     输出目录
--model          EfficientNet版本: b0/b1/b2/b3/b4/b5/b6/b7
--attention      注意力类型: cbam/eca/coord/none
--epochs         训练轮数 (默认100)
--batch_size     批大小 (默认32)
--lr             学习率 (默认1e-4)
--n_clusters     聚类分组数 (默认5)
--use_segmix     启用SegMix增强
--no_cluster_split  不用聚类划分（用随机划分）
```

## 核心模块说明

| 模块 | 说明 |
|------|------|
| `CBAM/ECA/CoordAtt` | 注意力机制，让模型学会关注缺陷区域 |
| `FocalLoss` | 自动聚焦分不清的样本，降低简单样本权重 |
| `CenterLoss` | 让同类缺陷在特征空间中聚集，不同类推开 |
| `cluster_based_split` | 按特征聚类划分数据，避免数据泄露 |
| `SegMixAugmentor` | 抠出缺陷贴到不同背景，增强泛化能力 |
