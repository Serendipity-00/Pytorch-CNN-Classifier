"""
PyTorch CNN Classifier - 独立测试脚本（V1.5 新增）

功能：
    1. 加载训练好的模型权重
    2. 在测试集上评估准确率
    3. 支持单张图片推理（预留接口）
"""

import os
import argparse
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from models import get_model
from utils.logger import setup_logger
from utils.checkpoint import load_checkpoint


def main():
    parser = argparse.ArgumentParser(description="PyTorch CNN Classifier 测试脚本")
    parser.add_argument(
        "--checkpoint", type=str, required=True,
        help="模型 checkpoint 路径（.pth 文件）"
    )
    parser.add_argument(
        "--config", type=str, default="configs/base.yaml",
        help="配置文件路径（用于获取数据集信息）"
    )
    parser.add_argument(
        "--batch_size", type=int, default=64,
        help="测试 batch size"
    )
    args = parser.parse_args()
    
    # 加载配置
    from utils.config_utils import load_config
    config = load_config(args.config)
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 准备数据
    data_cfg = config.get("data", {})
    dataset_name = data_cfg.get("dataset", "MNIST")
    data_root = data_cfg.get("root", "./data/")
    num_classes = data_cfg.get("num_classes", 10)
    
    # 测试集变换（无数据增强）
    if dataset_name.upper() == "MNIST":
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
    elif dataset_name.upper() == "CIFAR10":
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), 
                                 (0.2023, 0.1994, 0.2010))
        ])
    else:
        raise ValueError(f"不支持的数据集: {dataset_name}")
    
    if dataset_name.upper() == "MNIST":
        test_dataset = datasets.MNIST(root=data_root, train=False, transform=transform, download=False)
    elif dataset_name.upper() == "CIFAR10":
        test_dataset = datasets.CIFAR10(root=data_root, train=False, transform=transform, download=False)
    
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    
    # 加载模型
    model_name = config.get("model", {}).get("name", "SimpleCNN")
    model = get_model(model_name, num_classes=num_classes)
    model = model.to(device)
    
    # 加载权重（兼容两种格式：纯权重 或 完整 checkpoint）
    if os.path.exists(args.checkpoint):
        try:
            # 尝试作为完整 checkpoint 加载
            checkpoint_info = load_checkpoint(args.checkpoint, model, device=device)
            logger.info(f"从 checkpoint 加载模型，最佳准确率: {checkpoint_info.get('best_acc', 0):.4f}")
        except:
            # 如果失败，尝试作为纯权重加载
            model.load_state_dict(torch.load(args.checkpoint, map_location=device))
            logger.info("从纯权重文件加载模型")
    else:
        raise FileNotFoundError(f"Checkpoint 文件不存在: {args.checkpoint}")
    
    # 评估
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    accuracy = correct / total
    print(f"测试集准确率: {accuracy:.4f} ({correct}/{total})")


if __name__ == "__main__":
    main()