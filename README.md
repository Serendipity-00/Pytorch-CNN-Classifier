# PyTorch CNN Classifier — 工业级深度学习工程基座

一个结构清晰、高内聚低耦合的深度学习图像分类Pipeline，支持多模型选择、配置化训练、断点续训等功能。

## 📌 项目背景

本项目源于我个人对PyTorch深度学习工程化的学习需求。我不满足于仅在Jupyter Notebook中跑通模型，希望能够构建一个属于自己的、具备工业级代码质量的项目基座，作为日后快速迭代新任务的基础设施。

## 🎯 核心目标

- **工程目标**：跑通一个高内聚低耦合的深度学习Pipeline，未来可无缝替换数据集或模型
- **算法目标**：在CIFAR-10数据集上训练出表现合理的分类模型（SimpleCNN ≥70%，ResNet18 ≥90%）
- **非目标**：不追求SOTA精度、不追求推理极致速度、不涉及分布式训练

## 🏗️ 项目结构

```
.
├── README.md                # 项目说明文档
├── requirements.txt         # 环境依赖
├── configs/                 # 配置文件
│   ├── default.yaml         # 默认配置
│   ├── resnet18.yaml        # ResNet18配置
│   └── simple_cnn.yaml      # SimpleCNN配置
├── data/                    # 数据集目录
│   └── cifar-10/
├── models/                  # 模型定义
│   ├── __init__.py
│   ├── simple_cnn.py        # 自定义3层CNN基线模型
│   └── resnet.py            # ResNet18模型（内置加载）
├── utils/                   # 工具函数
│   ├── __init__.py
│   ├── logger.py            # 日志配置（同时输出到控制台与文件）
│   └── utils.py             # 辅助函数（如设置随机种子）
├── data_loader.py           # 数据加载模块
├── train.py                 # 训练入口
├── test.py                  # 测试推理入口
├── scripts/                 # 脚本工具
│   └── infer_single.py      # 单张图片推理示例
└── logs/                    # 训练日志与模型权重
```

## 🚀 快速开始

### 1. 环境准备

```bash
# 克隆项目
git clone https://github.com/Serendipity-00/Pytorch-CNN-Classifier.git
cd your-project-name

# 安装依赖
pip install -r requirements.txt
```

### 2. 准备数据集

下载CIFAR-10数据集（推荐使用清华镜像源）：
```bash
wget https://mirrors.tuna.tsinghua.edu.cn/pytorch/cifar-10-python.tar.gz
tar -xzvf cifar-10-python.tar.gz -C data/
```

### 3. 开始训练

```bash
# 使用默认配置训练SimpleCNN
python train.py --config configs/default.yaml

# 使用ResNet18配置
python train.py --config configs/resnet18.yaml
```

### 4. 断点续训

训练过程中如果中断，只需重新运行同样的命令，程序会自动检测最新的checkpoint并从中断点继续训练。

### 5. 推理测试

```bash
# 测试集评估
python test.py --weight logs/best_model.pth

# 单张图片推理
python scripts/infer_single.py --image path/to/image.jpg --weight logs/best_model.pth
```

## 📊 性能指标

| 模型 | CIFAR-10 验证集准确率 | 训练时间（100 epochs）|
|---|---|---|
| SimpleCNN（自定义3层） | ≥70% | ~30分钟 |
| ResNet18 | ≥90% | ~60分钟 |

## 🛠️ 技术栈

- Python 3.8+
- PyTorch 1.10+ / CUDA（可选）
- PyYAML（配置解析）
- TensorBoard（可视化）

## 📝 版本里程碑

| 版本 | 核心功能 |
|---|---|
| v0.1 | 最小闭环：固定配置、1层CNN、基础训练与Loss打印 |
| v1.0 | 工程化基座：YAML解耦、完整目录结构、Logger、模型保存 |
| v1.5 | 易用性增强：断点续训、数据增强、命令行解析 |
| v2.0 | 锦上添花：TensorBoard可视化、混合精度训练(AMP)、Early Stopping |

## 🤝 贡献

欢迎提交Issue或Pull Request。

## 📄 License

MIT
