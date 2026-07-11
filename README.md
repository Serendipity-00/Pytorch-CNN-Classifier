# PyTorch CNN Classifier

> 从“能跑”到“优雅”，再到“高效”——渐进式深度学习工程化实践

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![PyTorch 2.5.1](https://img.shields.io/badge/PyTorch-2.5.1-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

## 📌 项目背景

本项目源于我对 PyTorch 深度学习工程化的学习需求。不满足于在 Jupyter Notebook 中跑通模型，我希望构建一个属于自己的、具备工业级代码质量的项目基座，作为日后快速迭代新任务的基础设施。

项目采用**渐进式工程化**策略——从 V0.1 的单文件“屎山”起步，逐步演进为具备完整工程能力的训练框架。每个版本都对应一个可运行、可验证的里程碑。

---

## 🎯 V2.0 核心目标：从“容错”到“高效”

> **V1.5 让训练“稳”了，V2.0 让训练“看得见、跑得快”**

### 为什么需要 V2.0？

| 痛点 | V1.5 的问题 | V2.0 的解决方案 |
|------|-------------|-----------------|
| **训练过程不可见** | 仅靠日志数字，难以直观判断收敛趋势 | TensorBoard 实时可视化曲线 |
| **显存效率不足** | 全精度训练占用显存高，限制 batch size 和模型规模 | 混合精度训练 (AMP) 显存降低 30%~50% |
| **配置覆盖失效** | `--override data.batch_size=128` 无法生效 | 修复嵌套键覆盖，真正按需调整 |
| **断点续训目录错乱** | `--resume auto` 每次新建实验目录 | 修复复用逻辑，正确恢复训练现场 |

---

## ✨ V2.0 新增功能一览

### 1️⃣ TensorBoard 可视化 — 让训练曲线“开口说话”

通过 YAML 配置一键启用，实时记录 Loss / Accuracy / Learning Rate 曲线。

```yaml
logging:
  tensorboard:
    enabled: true
    log_dir: null   # 默认存于实验目录的 tensorboard/ 下
```

启动训练后：
```bash
tensorboard --logdir experiments/
```

### 2️⃣ 混合精度训练 (AMP) — 用更少显存，跑更快

启用后显存占用显著下降，训练速度在 GPU 上提升 5%~15%。

```yaml
train:
  use_amp: true   # 默认关闭，需显式开启
```

- 自动处理前向传播的精度转换
- 支持梯度缩放，避免下溢出
- 仅在 CUDA 设备上生效，CPU 自动降级

### 3️⃣ 命令行参数覆盖修复 — 真正精准覆盖

现在支持点号分隔的嵌套键覆盖，例如：
```bash
python train.py --config configs/resnet18_augment.yaml \
    --override data.batch_size=128 train.epochs=30 logging.tensorboard.enabled=true
```

### 4️⃣ 断点续训目录复用修复 — `--resume auto` 正确工作

- `--resume auto` 自动定位最新包含 `checkpoint_last.pth` 的实验目录
- 复用该目录作为实验输出，不再创建新时间戳目录
- 配置一致性检查，如有差异会给出警告

---

## 🏗️ 项目结构（V2.0）

```
Pytorch-CNN-Classifier/
├── configs/
│   ├── base.yaml
│   ├── simple_cnn.yaml
│   ├── resnet18.yaml
│   └── resnet18_augment.yaml      # V2.0 含 AMP + TensorBoard 示例
├── models/
│   ├── __init__.py
│   ├── simple_cnn.py
│   └── resnet.py
├── utils/
│   ├── __init__.py
│   ├── logger.py
│   ├── config_utils.py            # 修复：支持嵌套键覆盖
│   ├── checkpoint.py              # 修复：增强 auto 查找
│   └── experiment_utils.py        # 🆕 实验目录管理（断点续训核心）
├── train.py                       # 重构：集成 TensorBoard + AMP + 断点修复
├── requirements.txt               # 新增 tensorboard>=2.10.0
└── experiments/                   # 自动生成
    └── {timestamp}/
        ├── config.yaml
        ├── training.log
        ├── best_model.pth
        ├── checkpoint_last.pth
        ├── checkpoint_best.pth
        └── tensorboard/           # 🆕 可视化日志目录
```

---

## 🚀 快速开始

### 环境准备

```bash
git clone https://github.com/Serendipity-00/Pytorch-CNN-Classifier.git
cd Pytorch-CNN-Classifier
git checkout v2.0-augment-more
pip install -r requirements.txt
```

### 准备数据集

（同 V1.5，MNIST 或 CIFAR-10）

### 训练

```bash
# 基础训练（SimpleCNN + MNIST）
python train.py --config configs/simple_cnn.yaml

# ResNet18 + CIFAR-10 + 数据增强 + AMP + TensorBoard
python train.py --config configs/resnet18_augment.yaml

# 启用 AMP + TensorBoard（命令行覆盖）
python train.py --config configs/resnet18_augment.yaml \
    --override train.use_amp=true logging.tensorboard.enabled=true

# 断点续训（自动定位最新实验）
python train.py --config configs/resnet18_augment.yaml --resume auto

# 断点续训（指定 checkpoint）
python train.py --config configs/resnet18_augment.yaml \
    --resume experiments/2026-07-11_14-30-25/checkpoint_last.pth
```

### 查看 TensorBoard

```bash
tensorboard --logdir experiments/
```

---

## 📊 性能基准（V2.0 对比）

| 配置 | 显存占用 (batch_size=128) | 训练速度 (epoch/s) | 最佳准确率 |
|------|--------------------------|-------------------|-----------|
| ResNet18 (FP32) | | | |
| ResNet18 (AMP)  | | | |

*测试环境：RTX 4060 Laptop GPU (8GB) / CIFAR-10 / 50 epochs*

---

## 🛤️ 路线图

| 版本 | 核心主题 | 状态 |
|------|---------|------|
| **V0.1** | 最小闭环（硬编码，能跑就行） | ✅ 完成 |
| **V1.0** | 工程化基座（YAML配置，实验归档） | ✅ 完成 |
| **V1.5** | 易用性与鲁棒性（断点续训，数据增强，早停） | ✅ 完成 |
| **V2.0** | 高效可视化（TensorBoard，AMP，Bug修复） | ✅ 完成 |


---

## 🛠️ 技术栈

- Python 3.12
- PyTorch 2.5.1（CUDA 支持）
- torchvision
- PyYAML
- tensorboard  (V2.0 新增)
- NumPy

---

## 📄 License

MIT

---

## 🔗 相关链接

- [GitHub 仓库](https://github.com/Serendipity-00/Pytorch-CNN-Classifier)
- [V0.1 (最小闭环)](https://github.com/Serendipity-00/Pytorch-CNN-Classifier/tree/v0.1-mnist)
- [V1.0 (工程化基座)](https://github.com/Serendipity-00/Pytorch-CNN-Classifier/tree/v1.0-splitConfigs)
- [V1.5 (易用性与鲁棒性)](https://github.com/Serendipity-00/Pytorch-CNN-Classifier/tree/v1.5-augment)
- [V2.0 (高效可视化)](https://github.com/Serendipity-00/Pytorch-CNN-Classifier/tree/v2.0-augment-more)

---

> 💡 **渐进式工程化的核心哲学**：每个版本解决一个明确的痛点，每步都可运行、可验证。**不要一次性设计完美系统，而是在迭代中让系统自然生长。**