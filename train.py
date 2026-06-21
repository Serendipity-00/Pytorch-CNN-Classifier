"""
PyTorch CNN Classifier - V1.0 工程化基座

相比 V0.1 的改进：
    1. 配置与代码解耦（YAML 配置文件）
    2. 支持多模型选择（通过模型注册器）
    3. 实验自动归档（时间戳目录 + 配置副本）
    4. 增强日志系统（同时输出到文件和终端）
    5. 自动保存验证集最佳模型
"""

import os
import sys
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# 导入自定义模块
from models import get_model
from utils.logger import setup_logger
from utils.config_utils import (
    load_config, 
    save_config_copy, 
    get_experiment_dir,
    merge_config
)


def set_seed(seed: int):
    """固定随机种子以确保可复现性（v0.1 迁移）"""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(device_config: str):
    """
    根据配置获取设备
    
    Args:
        device_config: "auto" / "cuda" / "cpu"
    
    Returns:
        torch.device
    """
    if device_config == "auto":
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(device_config)


def get_data_transforms(dataset_name: str):
    """
    根据数据集名称返回对应的数据预处理流程
    
    Args:
        dataset_name: 数据集名称（如 "MNIST", "CIFAR10"）
    
    Returns:
        tuple: (train_transform, test_transform)
    """
    if dataset_name.upper() == "MNIST":
        # MNIST: 灰度图，单通道，均值和标准差固定
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        return transform, transform
    elif dataset_name.upper() == "CIFAR10":
        # CIFAR-10: RGB 三通道（V1.5 时启用）
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), 
                                 (0.2023, 0.1994, 0.2010))
        ])
        return transform, transform
    else:
        raise ValueError(f"不支持的数据集: {dataset_name}")


def get_dataset(dataset_name: str, root: str, train: bool, transform):
    """
    根据数据集名称加载数据集
    
    Args:
        dataset_name: 数据集名称
        root: 数据根目录
        train: 是否加载训练集
        transform: 数据预处理
    
    Returns:
        Dataset 实例
    """
    if dataset_name.upper() == "MNIST":
        return datasets.MNIST(
            root=root, 
            train=train, 
            transform=transform, 
            download=False
        )
    elif dataset_name.upper() == "CIFAR10":
        return datasets.CIFAR10(
            root=root, 
            train=train, 
            transform=transform, 
            download=False
        )
    else:
        raise ValueError(f"不支持的数据集: {dataset_name}")


def main():
    # ========== 1. 解析命令行参数 ==========
    parser = argparse.ArgumentParser(description="PyTorch CNN Classifier 训练脚本")
    parser.add_argument(
        "--config", 
        type=str, 
        default="configs/base.yaml",
        help="配置文件路径"
    )
    parser.add_argument(
        "--override", 
        type=str, 
        nargs="*",
        help="命令行覆盖配置，格式: key1=value1 key2=value2"
    )
    args = parser.parse_args()
    
    # ========== 2. 加载配置 ==========
    config = load_config(args.config)
    
    # 解析命令行覆盖（简单实现）
    override_dict = {}
    if args.override:
        for item in args.override:
            if "=" not in item:
                continue
            key, value = item.split("=", 1)
            # 尝试转换为数字或布尔值
            if value.lower() == "true":
                value = True
            elif value.lower() == "false":
                value = False
            elif value.isdigit():
                value = int(value)
            elif value.replace(".", "").isdigit():
                value = float(value)
            override_dict[key] = value
    config = merge_config(config, override_dict)
    
    # ========== 3. 创建实验目录 ==========
    exp_dir = get_experiment_dir("./experiments")
    save_config_copy(config, exp_dir)
    
    # ========== 4. 初始化日志 ==========
    log_file = os.path.join(exp_dir, "training.log")
    logger = setup_logger(
        name="CNN_Classifier",
        log_file=log_file,
        level=config.get("logging", {}).get("level", "INFO"),
        log_to_console=config.get("logging", {}).get("log_to_console", True)
    )
    
    logger.info("=" * 60)
    logger.info("PyTorch CNN Classifier - V1.0 训练开始")
    logger.info(f"实验目录: {exp_dir}")
    logger.info(f"配置文件: {args.config}")
    logger.info("=" * 60)
    
    # ========== 5. 固定随机种子 ==========
    seed = config.get("train", {}).get("random_seed", 42)
    set_seed(seed)
    logger.info(f"随机种子: {seed}")
    
    # ========== 6. 准备设备 ==========
    device_config = config.get("train", {}).get("device", "auto")
    device = get_device(device_config)
    logger.info(f"使用设备: {device}")
    
    # ========== 7. 准备数据 ==========
    data_cfg = config.get("data", {})
    dataset_name = data_cfg.get("dataset", "MNIST")
    data_root = data_cfg.get("root", "./data/")
    batch_size = data_cfg.get("batch_size", 64)
    num_workers = data_cfg.get("num_workers", 0)
    num_classes = data_cfg.get("num_classes", 10)
    
    logger.info(f"数据集: {dataset_name}")
    logger.info(f"数据根目录: {data_root}")
    
    train_transform, test_transform = get_data_transforms(dataset_name)
    
    train_dataset = get_dataset(
        dataset_name, data_root, train=True, transform=train_transform
    )
    test_dataset = get_dataset(
        dataset_name, data_root, train=False, transform=test_transform
    )
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=num_workers
    )
    test_loader = DataLoader(
        test_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=num_workers
    )
    
    logger.info(f"训练集大小: {len(train_dataset)}")
    logger.info(f"测试集大小: {len(test_dataset)}")
    
    # ========== 8. 初始化模型 ==========
    model_name = config.get("model", {}).get("name", "SimpleCNN")
    logger.info(f"模型: {model_name}")
    
    model = get_model(model_name, num_classes=num_classes)
    model = model.to(device)
    
    # 打印模型参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"模型总参数量: {total_params:,}")
    logger.info(f"可训练参数量: {trainable_params:,}")
    
    # ========== 9. 初始化损失函数和优化器 ==========
    criterion = nn.CrossEntropyLoss()
    lr = config.get("train", {}).get("learning_rate", 0.001)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    logger.info(f"学习率: {lr}")
    
    # ========== 10. 训练循环 ==========
    epochs = config.get("train", {}).get("epochs", 5)
    logger.info(f"总轮数: {epochs}")
    logger.info("-" * 60)
    logger.info("开始训练...")
    
    best_acc = 0.0
    best_model_path = os.path.join(exp_dir, "best_model.pth")
    
    for epoch in range(1, epochs + 1):
        # ----- 训练阶段 -----
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        
        epoch_loss = running_loss / len(train_dataset)
        epoch_acc = correct / total
        
        # ----- 验证阶段 -----
        model.eval()
        test_loss = 0.0
        test_correct = 0
        test_total = 0
        
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                test_loss += loss.item() * images.size(0)
                _, predicted = torch.max(outputs, 1)
                test_total += labels.size(0)
                test_correct += (predicted == labels).sum().item()
        
        test_loss /= len(test_dataset)
        test_acc = test_correct / test_total
        
        # ----- 日志记录 -----
        logger.info(
            f"Epoch [{epoch}/{epochs}] - "
            f"Train Loss: {epoch_loss:.4f}, Train Acc: {epoch_acc:.4f} | "
            f"Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.4f}"
        )
        
        # ----- 保存最佳模型 -----
        if test_acc > best_acc:
            best_acc = test_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_acc': best_acc,
                'config': config,
            }, best_model_path)
            logger.info(f"  -> 新最佳模型已保存 (Acc: {best_acc:.4f})")
    
    # ========== 11. 训练完成 ==========
    logger.info("-" * 60)
    logger.info(f"训练完成！最佳验证准确率: {best_acc:.4f}")
    logger.info(f"模型保存路径: {best_model_path}")
    logger.info(f"日志保存路径: {log_file}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()