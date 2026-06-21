# PyTorch CNN Classifier

> 一个从"能跑"到"优雅"的深度学习工程化学习项目

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![PyTorch 2.5.1](https://img.shields.io/badge/PyTorch-2.5.1-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

## 📌 项目背景

本项目源于我个人对 PyTorch 深度学习工程化的学习需求。不满足于在 Jupyter Notebook 中跑通模型，我希望构建一个属于自己的、具备工业级代码质量的项目基座，作为日后快速迭代新任务的基础设施。

---

## 🎯 V1.0 核心目标：从"硬编码"到"可配置"

> **为什么从 V0.1 升级到 V1.0？**

V0.1 的定位是"最小闭环"——所有超参数写死在代码里，能跑通训练就算成功。这就像盖房子先搭了个脚手架，能站人，但经不起风雨。

**V1.0 要解决的核心痛点：**

| 痛点 | V0.1 的问题 | V1.0 的解决方案 |
|------|-------------|-----------------|
| **调参困难** | 改一个超参数要改代码，改完还要记得到底改了什么 | 所有参数集中在 `configs/*.yaml`，改配置即可，无需动代码 |
| **模型切换麻烦** | 只有 `SimpleCNN`，要换模型得手动改 `model.py` | 模型注册器 + 配置文件，一行 `model.name: ResNet18` 即可切换 |
| **实验不可追溯** | 每次跑完只有一个 `model_v0.1.pth`，不知道当时用了什么参数 | 每次实验自动生成时间戳目录，配置副本 + 日志 + 权重全归档 |
| **日志信息不足** | 只有简单的 print，无法同时记录到文件和终端 | 增强版 Logger，同时输出到控制台和日志文件 |

---

## ✨ V1.0 新增功能一览

### 1️⃣ YAML 配置驱动

所有超参数（数据路径、batch size、学习率、epoch 数等）集中在 `configs/` 目录下管理，与训练代码彻底解耦。

```yaml
# configs/simple_cnn.yaml 示例
data:
  dataset: "MNIST"
  batch_size: 64
model:
  name: "SimpleCNN"
train:
  epochs: 5
  learning_rate: 0.001
```

**启动训练只需一行命令：**
```bash
python train.py --config configs/simple_cnn.yaml
```

### 2️⃣ 多模型一键切换

通过模型注册器（`models/__init__.py`），新增模型只需注册一次，配置文件中修改 `model.name` 即可切换。

**目前已支持的模型：**

| 模型 | 说明 | 适用场景 |
|------|------|----------|
| `SimpleCNN` | 自定义 3 层 CNN（V0.1 延续） | MNIST 快速验证 |
| `ResNet18` | torchvision 官方实现，自动适配单/三通道输入 | CIFAR-10 / 通用图像分类 |

**切换命令：**
```bash
# 使用 SimpleCNN 跑 MNIST
python train.py --config configs/simple_cnn.yaml

# 使用 ResNet18 跑 CIFAR-10
python train.py --config configs/resnet18.yaml
```

### 3️⃣ 实验自动归档

每次训练自动在 `experiments/` 下生成带时间戳的目录，完整保存实验现场：

```
experiments/
└── 2026-06-07_14-30-25/
    ├── config.yaml          # 本次实验的完整配置副本
    ├── training.log         # 完整训练日志
    └── best_model.pth       # 验证集最佳模型（含 epoch、optimizer 状态）
```

**从此告别"这个模型用的什么参数来着？"的尴尬。**

### 4️⃣ 命令行参数覆盖

无需修改 YAML 文件，临时调整超参数：

```bash
python train.py --config configs/simple_cnn.yaml \
    --override data.batch_size=128 train.epochs=10
```

---

## 🏗️ 项目结构（V1.0）

```
Pytorch-CNN-Classifier/
├── configs/                         # 配置文件目录
│   ├── base.yaml                    # 基础配置
│   ├── simple_cnn.yaml              # SimpleCNN 配置
│   └── resnet18.yaml                # ResNet18 配置（CIFAR-10）
├── models/                          # 模型定义目录
│   ├── __init__.py                  # 模型注册器
│   ├── simple_cnn.py                # 单层 CNN（V0.1 迁移）
│   └── resnet.py                    # ResNet18（torchvision 封装）
├── utils/                           # 工具模块
│   ├── __init__.py
│   ├── logger.py                    # 增强日志（同时输出终端+文件）
│   └── config_utils.py              # 配置加载 / 保存 / 实验目录管理
├── train.py                         # 训练入口
├── requirements.txt                 # 依赖清单（新增 pyyaml）
└── experiments/                     # 实验记录（自动生成）
    └── {timestamp}/
        ├── config.yaml
        ├── training.log
        └── best_model.pth
```

---

## 🚀 快速开始

### 环境准备

```bash
# 克隆项目
git clone https://github.com/Serendipity-00/Pytorch-CNN-Classifier.git
cd Pytorch-CNN-Classifier

# 切换到 V1.0 分支
git checkout v1.0-config

# 安装依赖
pip install -r requirements.txt
```

### 准备数据集

**MNIST（SimpleCNN 推荐）：**
```bash
mkdir -p data/MNIST/raw
cd data/MNIST/raw
# 使用清华镜像加速下载
wget https://mirrors.tuna.tsinghua.edu.cn/pytorch/mnist/train-images-idx3-ubyte.gz
wget https://mirrors.tuna.tsinghua.edu.cn/pytorch/mnist/train-labels-idx1-ubyte.gz
wget https://mirrors.tuna.tsinghua.edu.cn/pytorch/mnist/t10k-images-idx3-ubyte.gz
wget https://mirrors.tuna.tsinghua.edu.cn/pytorch/mnist/t10k-labels-idx1-ubyte.gz
cd ../../..
```

**CIFAR-10（ResNet18 推荐）：**
```bash
mkdir -p data/CIFAR10
cd data/CIFAR10
# 使用官方地址下载
wget https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz
tar -xzvf cifar-10-python.tar.gz
cd ../..
```

### 开始训练

```bash
# 使用 SimpleCNN + MNIST
python train.py --config configs/simple_cnn.yaml

# 使用 ResNet18 + CIFAR-10
python train.py --config configs/resnet18.yaml

# 命令行覆盖参数
python train.py --config configs/simple_cnn.yaml --override train.epochs=10
```

---

## 📊 性能基准

| 模型 | 数据集 | 验证集准确率 | 训练时长（100 epochs） | 备注 |
|------|--------|-------------|----------------------|------|
| SimpleCNN | MNIST | ≥ 92% | ~10 分钟 | V0.1 基线 |
| ResNet18 | CIFAR-10 | ≥ 90% | ~60 分钟 | 目标达成 ✅ |

*测试环境：RTX 4060 Laptop GPU (8GB) / CUDA 12.1*

---

## 🛤️ 路线图（Roadmap）

### ✅ V0.1 - 最小闭环（已完成）
- [x] 单文件 `train.py`，所有参数硬编码
- [x] 单层 CNN，MNIST 数据集
- [x] 基础日志打印

### ✅ V1.0 - 工程化基座（当前版本）
- [x] YAML 配置驱动
- [x] 模型注册器 + ResNet18 支持
- [x] 实验自动归档（时间戳目录 + 配置副本）
- [x] 增强日志（终端 + 文件双输出）
- [x] 命令行参数覆盖

### 🔜 V1.5 - 易用性与鲁棒性（下一步计划）

> 如果说 V1.0 解决的是"可配置"，V1.5 要解决的是"可容错"和"更好用"。

| 功能 | 说明 | 优先级 |
|------|------|--------|
| **断点续训** | 训练意外中断后，从最近的 checkpoint 恢复继续训练 | ⭐⭐⭐ |
| **数据增强** | 集成 `torchvision.transforms` 常用增强（RandomCrop, HorizontalFlip 等） | ⭐⭐⭐ |
| **命令行参数解析** | 完善 `argparse`，支持训练/测试/推理模式切换 | ⭐⭐ |
| **学习率调度器** | 支持 StepLR / CosineAnnealingLR | ⭐⭐ |
| **早停（Early Stopping）** | 验证集精度不再提升时自动停止训练 | ⭐⭐ |

**V1.5 的目录结构预览：**
```
├── train.py          # 支持 --resume 参数
├── test.py           # 测试脚本
├── infer.py          # 单张图片推理
└── configs/
    └── augment.yaml  # 数据增强配置
```

### 🔮 V2.0 - 锦上添花（远期规划）
- [ ] TensorBoard 可视化
- [ ] 混合精度训练（AMP）

---

## 🛠️ 技术栈

- Python 3.12
- PyTorch 2.5.1（CUDA 支持）
- torchvision
- PyYAML（配置解析）
- NumPy

---

## 🤝 贡献

欢迎提交 Issue 或 Pull Request。

如果你也想从零开始搭建类似的工程化项目，可以参考本项目的提交历史——每个 commit 都对应一个可运行的版本。

---

## 📄 License

MIT

---

## 🔗 相关链接

- [GitHub 仓库](https://github.com/Serendipity-00/Pytorch-CNN-Classifier)
- [V0.1 分支 (最小闭环)](https://github.com/Serendipity-00/Pytorch-CNN-Classifier/tree/v0.1-mnist)
- [V1.0 分支 (工程化基座)](https://github.com/Serendipity-00/Pytorch-CNN-Classifier/tree/v1.0-splitConfigs)

---

> 💡 **学习建议**：如果你是从零开始的初学者，建议先 checkout 到 `v0.1-mnist` 分支，理解最小闭环的 80 行核心逻辑，再切换到 `v1.0-config` 分支，理解工程化是如何一步步"长出"来的。**先完成，再完美。**