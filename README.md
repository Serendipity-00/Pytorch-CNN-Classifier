# PyTorch CNN Classifier

> 从“能跑”到“优雅”，再到“可靠”的深度学习工程化实践

[![Python 3.8+](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![PyTorch 2.5.1](https://img.shields.io/badge/PyTorch-2.5.1-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)


## 📌 项目背景

本项目源于我对 PyTorch 深度学习工程化的学习需求。不满足于在 Jupyter Notebook 中跑通模型，我希望构建一个属于自己的、具备工业级代码质量的项目基座，作为日后快速迭代新任务的基础设施。

项目采用**渐进式工程化**策略——从 V0.1 的单文件“屎山”起步，逐步演进为具备完整工程能力的训练框架。每个版本都对应一个可运行、可验证的里程碑。


## 🎯 V1.5 核心目标：从“可配置”到“可容错”

> **V1.0 解决了“好不好改”的问题，V1.5 要解决的是“稳不稳定、好不好恢复”的问题。**

### 为什么需要 V1.5？

V1.0 让实验变得可配置、可追溯，但在实际使用中，新的痛点开始浮现：

| 痛点 | V1.0 的问题 | V1.5 的解决方案 |
|------|-------------|-----------------|
| **训练中断** | 跑了一整天，断电或意外终止，所有进度归零 | 断点续训，从最近的 checkpoint 精准恢复 |
| **过拟合** | ResNet18 在 CIFAR-10 上训练集 97% 但验证集仅 76%，严重过拟合 | 数据增强 + 早停，有效缓解过拟合 |
| **学习率调整** | 全程固定 LR，训练后期难以精细收敛 | 支持 StepLR / CosineAnnealingLR 调度器 |
| **训练效率** | 验证集精度不涨了还在继续跑，浪费电和时间 | Early Stopping，精度停滞自动停止 |
| **模型评估** | 想单独测一个模型要改代码或重新训练 | 独立的 `test.py`，随时加载权重评估 |
| **断点恢复** | 无 | `--resume auto` 一键恢复，无需记路径 |

### 从日志看问题：为什么需要数据增强和早停？

**实验一：SimpleCNN + MNIST（无数据增强）**

```
Epoch [1/5] - Train Acc: 0.9446 | Test Acc: 0.9727
Epoch [2/5] - Train Acc: 0.9789 | Test Acc: 0.9788
...
Epoch [5/5] - Train Acc: 0.9888 | Test Acc: 0.9825
✅ 最佳准确率: 98.35%
```
> 模型轻量，收敛快，训练与验证趋势一致，无过拟合(最后可能是波动)。

**实验二：ResNet18 + CIFAR-10（无数据增强）**

```
Epoch [6/20]  - Train Acc: 0.8307 | Test Acc: 0.7511
Epoch [10/20] - Train Acc: 0.9257 | Test Acc: 0.7674
Epoch [15/20] - Train Acc: 0.9658 | Test Acc: 0.7622
Epoch [20/20] - Train Acc: 0.9735 | Test Acc: 0.7657
⚠️  最佳准确率: 76.94% — 训练集持续上升，验证集停滞
```
> 明显的**过拟合**信号：训练集准确率持续攀升至 97%+，验证集却卡在 76%-77%，同时验证集 Loss 不断上升。这正是 V1.5 数据增强和早停要解决的问题。


## ✨ V1.5 新增功能一览

### 1️⃣ 断点续训 — 再也不怕训练中断

训练意外终止后，无需从头开始，一键恢复训练现场。

```bash
# 自动从最新的 checkpoint 恢复
python train.py --config configs/resnet18_augment.yaml --resume auto

# 从指定的 checkpoint 恢复
python train.py --config configs/resnet18_augment.yaml --resume experiments/2026-06-27/checkpoint_last.pth
```

**设计亮点**：
- 同时保存 `checkpoint_last.pth`（含优化器状态）和 `best_model.pth`（纯权重，兼容 V1.0）
- Checkpoint 包含：模型权重、优化器状态、当前 epoch、最佳准确率、完整配置
- `--resume auto` 自动查找最新 checkpoint，无需用户记忆路径

### 2️⃣ 数据增强 — 对抗过拟合的第一道防线

通过 YAML 配置一键启用数据增强，无需改动代码：

```yaml
# configs/resnet18_augment.yaml
data:
  augment:
    enabled: true
    random_crop: 32            # 随机裁剪 + padding=4
    horizontal_flip: 0.5       # 50% 概率水平翻转
    color_jitter: [0.2, 0.2, 0.2, 0.1]  # 轻微颜色抖动
```

**支持的增强操作**：
| 增强方法 | 说明 | 适用场景 |
|----------|------|----------|
| `RandomCrop` | 随机裁剪，配合 padding | CIFAR-10 / ImageNet |
| `RandomHorizontalFlip` | 随机水平翻转 | 通用（物体左右对称） |
| `ColorJitter` | 亮度/对比度/饱和度/色相调整 | 应对光照变化 |

### 3️⃣ 学习率调度器 — 让收敛更精细

支持两种主流调度策略，配置即用：

```yaml
# configs/resnet18_augment.yaml
train:
  scheduler:
    type: "cosine"            # step / cosine / none
    step_size: 10             # StepLR 步长
    gamma: 0.1                # StepLR 衰减系数
    T_max: 50                 # CosineAnnealingLR 周期
```

### 4️⃣ 早停（Early Stopping）— 不浪费电，不浪费生命

验证集精度连续 N 轮不提升，自动停止训练：

```yaml
# configs/resnet18_augment.yaml
train:
  early_stopping:
    enabled: true
    patience: 10              # 连续 10 轮不提升则停止
    min_delta: 0.001          # 最小提升阈值
```

### 5️⃣ 独立测试脚本 — 训练评估解耦

```bash
# 单独测试最佳模型
python test.py --checkpoint experiments/2026-06-27/checkpoint_best.pth --config configs/resnet18_augment.yaml

# 输出示例
测试集准确率: 0.8234 (8234/10000)
```


## 🏗️ 项目结构（V1.5）

```
Pytorch-CNN-Classifier/
├── configs/                            # 配置文件
│   ├── base.yaml                       # 基础配置（含 V1.5 新字段）
│   ├── simple_cnn.yaml                 # SimpleCNN 配置
│   ├── resnet18.yaml                   # ResNet18 配置
│   └── resnet18_augment.yaml           # 🆕 数据增强 + 调度器 + 早停
├── models/                             # 模型定义
│   ├── __init__.py                     # 模型注册器
│   ├── simple_cnn.py                   # 单层 CNN
│   └── resnet.py                       # ResNet18（torchvision 封装）
├── utils/                              # 工具模块
│   ├── __init__.py
│   ├── logger.py                       # 增强日志
│   ├── config_utils.py                 # 配置加载 / 保存
│   └── checkpoint.py                   # 🆕 断点续训核心（保存/加载）
├── train.py                            # 🆕 重构：支持 --resume / --test
├── test.py                             # 🆕 独立测试脚本
├── requirements.txt
└── experiments/                        # 实验目录（自动生成）
    └── {timestamp}/
        ├── config.yaml                 # 配置副本
        ├── training.log                # 训练日志
        ├── best_model.pth              # 最佳模型（纯权重，V1.0 兼容）
        ├── checkpoint_last.pth         # 🆕 最新 checkpoint（含优化器状态）
        └── checkpoint_best.pth         # 🆕 最佳 checkpoint（含优化器状态）
```


## 🚀 快速开始

### 环境准备

```bash
git clone https://github.com/Serendipity-00/Pytorch-CNN-Classifier.git
cd Pytorch-CNN-Classifier
git checkout v1.5-augment
pip install -r requirements.txt
```

### 准备数据集

**MNIST：**
```bash
mkdir -p data/MNIST/raw && cd data/MNIST/raw
wget https://mirrors.tuna.tsinghua.edu.cn/pytorch/mnist/train-images-idx3-ubyte.gz
wget https://mirrors.tuna.tsinghua.edu.cn/pytorch/mnist/train-labels-idx1-ubyte.gz
wget https://mirrors.tuna.tsinghua.edu.cn/pytorch/mnist/t10k-images-idx3-ubyte.gz
wget https://mirrors.tuna.tsinghua.edu.cn/pytorch/mnist/t10k-labels-idx1-ubyte.gz
```

**CIFAR-10（手动下载，放入 `data/CIFAR10/cifar-10-batches-py/`）：**
```bash
# 从官方源下载
curl -L -o cifar-10-python.tar.gz https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz
tar -xzvf cifar-10-python.tar.gz -C data/CIFAR10/
```

### 训练

```bash
# 从头训练（SimpleCNN + MNIST）
python train.py --config configs/simple_cnn.yaml

# 从头训练（ResNet18 + CIFAR-10 + 数据增强 + 调度器 + 早停）
python train.py --config configs/resnet18_augment.yaml

# 断点续训（自动恢复）
python train.py --config configs/resnet18_augment.yaml --resume auto

# 命令行覆盖参数
python train.py --config configs/simple_cnn.yaml --override train.epochs=10 data.batch_size=128
```

### 测试

```bash
python test.py --checkpoint experiments/2026-06-27/checkpoint_best.pth --config configs/resnet18_augment.yaml
```


## 📊 性能基准

| 模型 | 数据集 | 数据增强 | 最佳验证准确率 | 训练时长（20 epochs） | 备注 |
|------|--------|----------|---------------|---------------------|------|
| SimpleCNN | MNIST | ❌ | **98.35%** | ~1 分钟 | V0.1 基线，无过拟合 |
| ResNet18 | CIFAR-10 | ❌ | **76.94%** | ~8 分钟 | ⚠️ 严重过拟合 |
| ResNet18 | CIFAR-10 | ✅ | **待验证** | ~15 分钟 | 🆕 V1.5 数据增强 + 调度器 + 早停 |

*测试环境：RTX 4060 Laptop GPU (8GB) / CUDA 12.1*

> 💡 **为什么 ResNet18 在 CIFAR-10 上只有 76.94%？**
> 
> 这是**典型的过拟合**，而非模型能力不足。从日志看，训练集准确率持续攀升到 97%+，验证集却停滞在 76%-77%，且验证集 Loss 不断上升。V1.5 的数据增强 + 早停正是为此而生。预期在启用数据增强后，验证准确率可提升至 85%+。

**过拟合诊断信号**：
```
训练集 Loss:  0.0782 ↓  (持续下降)
训练集 Acc:   97.35% ↑  (持续上升)
验证集 Loss:  1.2217 ↑  (不断上升)  ← 过拟合核心信号
验证集 Acc:   76.57% →  (停滞不前)  ← 过拟合核心信号
```


## 🛤️ 路线图（Roadmap）

### ✅ V0.1 - 最小闭环（已完成）
- [x] 单文件 `train.py`，所有参数硬编码
- [x] 单层 CNN，MNIST 数据集
- [x] 基础日志打印

### ✅ V1.0 - 工程化基座（已完成）
- [x] YAML 配置驱动
- [x] 模型注册器 + ResNet18 支持
- [x] 实验自动归档（时间戳目录 + 配置副本）
- [x] 增强日志（终端 + 文件双输出）
- [ ] 命令行参数覆盖 [**! 存在bug，待修复**]

### ✅ V1.5 - 易用性与鲁棒性（当前版本）
- [ ] **断点续训**：`--resume auto` 一键恢复  [**! 存在bug，待修复**]
- [x] **数据增强**：RandomCrop / HorizontalFlip / ColorJitter
- [x] **学习率调度器**：StepLR / CosineAnnealingLR
- [x] **早停（Early Stopping）**：验证集不提升自动停止
- [ ] **独立测试脚本**：`test.py` 训练评估解耦 [**! 待验证**]
- [x] **Checkpoint 管理**：同时保存权重 + 优化器状态

### 🔜 V2.0 - 锦上添花（规划中）
- [ ] TensorBoard 可视化
- [ ] 混合精度训练（AMP）
- [ ] 模型权重自动上传 / 版本管理


## 🛠️ 技术栈

- Python 3.12
- PyTorch 2.5.1（CUDA 支持）
- torchvision
- PyYAML（配置解析）
- NumPy


## 📄 License

MIT


## 🔗 相关链接

- [GitHub 仓库](https://github.com/Serendipity-00/Pytorch-CNN-Classifier)
- [V0.1 分支 (最小闭环)](https://github.com/Serendipity-00/Pytorch-CNN-Classifier/tree/v0.1-mnist)
- [V1.0 分支 (工程化基座)](https://github.com/Serendipity-00/Pytorch-CNN-Classifier/tree/v1.0-splitConfigs)
- [V1.5 分支 (易用性与鲁棒性)](https://github.com/Serendipity-00/Pytorch-CNN-Classifier/tree/v1.5-augment)


> 💡 **渐进式工程化的核心哲学**：V0.1 → V1.0 → V1.5，每一步都解决一个明确的痛点，每一步都是可运行的。**不要一次性设计一个完美系统，而是在迭代中让系统自然生长。**