# PyTorch CNN Classifier — 工业级深度学习工程基座

## v0.1 —— 最小闭环

## 🎯 核心目标

- 能跑，能看到实际损失输出。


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

下载MNIST数据集（推荐使用清华镜像源）：
```bash
mkdir -p data/MNIST/raw
cd data/MNIST/raw
wget https://mirrors.tuna.tsinghua.edu.cn/pytorch/mnist/train-images-idx3-ubyte.gz
wget https://mirrors.tuna.tsinghua.edu.cn/pytorch/mnist/train-labels-idx1-ubyte.gz
wget https://mirrors.tuna.tsinghua.edu.cn/pytorch/mnist/t10k-images-idx3-ubyte.gz
wget https://mirrors.tuna.tsinghua.edu.cn/pytorch/mnist/t10k-labels-idx1-ubyte.gz
```

### 3. 开始训练

```bash
# 使用默认配置训练SimpleCNN
python train.py 

## 🤝 贡献

欢迎提交Issue或Pull Request。

## 📄 License

MIT
