"""
PyTorch CNN Classifier - V1.5 易用性与鲁棒性

相比 V1.0 的改进：
    1. 断点续训：训练中断后从 checkpoint 恢复
    2. 数据增强：集成 RandomCrop、HorizontalFlip、ColorJitter
    3. 学习率调度：支持 StepLR 和 CosineAnnealingLR
    4. 早停（Early Stopping）：验证集不提升时自动停止
    5. 独立测试脚本：`test.py` 用于加载模型评估
    6. 命令行参数：支持 --resume、--test 等模式
"""

import os
import sys
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from models import get_model
from utils.logger import setup_logger
from utils.config_utils import load_config, save_config_copy, get_experiment_dir
from utils.checkpoint import save_checkpoint, load_checkpoint, get_latest_checkpoint


def set_seed(seed: int):
    """固定随机种子以确保可复现性"""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(device_config: str):
    """根据配置获取设备"""
    if device_config == "auto":
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(device_config)


def get_transforms(dataset_name: str, augment_config: dict = None):
    """
    获取数据预处理流程（V1.5 增强：支持数据增强）
    
    Args:
        dataset_name: 数据集名称
        augment_config: 数据增强配置字典
    
    Returns:
        tuple: (train_transform, test_transform)
    """
    # -------- 基础变换（所有数据集通用）--------
    if dataset_name.upper() == "MNIST":
        base_train = [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
        base_test = [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
    elif dataset_name.upper() == "CIFAR10":
        base_train = [transforms.ToTensor(), transforms.Normalize(
            (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)
        )]
        base_test = [transforms.ToTensor(), transforms.Normalize(
            (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)
        )]
    else:
        raise ValueError(f"不支持的数据集: {dataset_name}")
    
    # -------- V1.5 新增：数据增强 --------
    if augment_config and augment_config.get('enabled', False):
        # 注意：数据增强放在 ToTensor 之前（对 PIL 图像操作）
        aug_list = []
        
        # RandomCrop（CIFAR-10 常用）
        if 'random_crop' in augment_config:
            crop_size = augment_config['random_crop']
            # CIFAR-10 原始尺寸是 32x32，padding=4 是经典配置
            aug_list.append(transforms.RandomCrop(crop_size, padding=4))
        
        # RandomHorizontalFlip
        if 'horizontal_flip' in augment_config:
            aug_list.append(transforms.RandomHorizontalFlip(
                p=augment_config['horizontal_flip']
            ))
        
        # ColorJitter
        if 'color_jitter' in augment_config and augment_config['color_jitter']:
            jitter = augment_config['color_jitter']
            if isinstance(jitter, list) and len(jitter) >= 3:
                aug_list.append(transforms.ColorJitter(
                    brightness=jitter[0],
                    contrast=jitter[1],
                    saturation=jitter[2],
                    hue=jitter[3] if len(jitter) > 3 else 0
                ))
        
        # 数据增强放在 ToTensor 之前
        train_transform = transforms.Compose(aug_list + base_train)
    else:
        train_transform = transforms.Compose(base_train)
    
    test_transform = transforms.Compose(base_test)
    return train_transform, test_transform


def get_dataset(dataset_name: str, root: str, train: bool, transform):
    """根据数据集名称加载数据集"""
    if dataset_name.upper() == "MNIST":
        return datasets.MNIST(root=root, train=train, transform=transform, download=False)
    elif dataset_name.upper() == "CIFAR10":
        return datasets.CIFAR10(root=root, train=train, transform=transform, download=False)
    else:
        raise ValueError(f"不支持的数据集: {dataset_name}")


def get_scheduler(optimizer, scheduler_config: dict):
    """
    根据配置创建学习率调度器（V1.5 新增）
    
    Args:
        optimizer: 优化器
        scheduler_config: 调度器配置字典
    
    Returns:
        调度器实例，或 None
    """
    if not scheduler_config:
        return None
    
    scheduler_type = scheduler_config.get('type', 'none')
    
    if scheduler_type == 'none':
        return None
    elif scheduler_type == 'step':
        return optim.lr_scheduler.StepLR(
            optimizer,
            step_size=scheduler_config.get('step_size', 10),
            gamma=scheduler_config.get('gamma', 0.1)
        )
    elif scheduler_type == 'cosine':
        return optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=scheduler_config.get('T_max', 50),
            eta_min=scheduler_config.get('eta_min', 0)
        )
    else:
        raise ValueError(f"不支持的学习率调度器: {scheduler_type}")


def main():
    # ========== 1. 解析命令行参数 ==========
    parser = argparse.ArgumentParser(description="PyTorch CNN Classifier 训练脚本")
    parser.add_argument(
        "--config", type=str, default="configs/base.yaml",
        help="配置文件路径"
    )
    parser.add_argument(
        "--resume", type=str, default=None,
        help="从指定的 checkpoint 恢复训练（传入路径或 'auto' 自动查找）"
    )
    parser.add_argument(
        "--test", action="store_true",
        help="仅测试模式（加载最佳模型在测试集上评估）"
    )
    parser.add_argument(
        "--override", type=str, nargs="*",
        help="命令行覆盖配置，格式: key1=value1 key2=value2"
    )
    args = parser.parse_args()
    
    # ========== 2. 加载配置 ==========
    config = load_config(args.config)
    # 合并命令行覆盖（简化版本，完整版见 config_utils.py）
    if args.override:
        for item in args.override:
            if "=" in item:
                key, value = item.split("=", 1)
                # 此处简化处理，实际项目中建议使用 merge_config_with_cli
                config[key] = value
    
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
    logger.info("PyTorch CNN Classifier - V1.5 训练开始")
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
    
    # ========== 7. 准备数据（V1.5：支持数据增强） ==========
    data_cfg = config.get("data", {})
    dataset_name = data_cfg.get("dataset", "MNIST")
    data_root = data_cfg.get("root", "./data/")
    batch_size = data_cfg.get("batch_size", 64)
    num_workers = data_cfg.get("num_workers", 0)
    num_classes = data_cfg.get("num_classes", 10)
    augment_cfg = data_cfg.get("augment", {})
    
    logger.info(f"数据集: {dataset_name}")
    logger.info(f"数据根目录: {data_root}")
    logger.info(f"数据增强: {'启用' if augment_cfg.get('enabled', False) else '禁用'}")
    
    train_transform, test_transform = get_transforms(dataset_name, augment_cfg)
    
    train_dataset = get_dataset(dataset_name, data_root, train=True, transform=train_transform)
    test_dataset = get_dataset(dataset_name, data_root, train=False, transform=test_transform)
    
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    
    logger.info(f"训练集大小: {len(train_dataset)}")
    logger.info(f"测试集大小: {len(test_dataset)}")
    
    # ========== 8. 初始化模型 ==========
    model_name = config.get("model", {}).get("name", "SimpleCNN")
    logger.info(f"模型: {model_name}")
    
    model = get_model(model_name, num_classes=num_classes)
    model = model.to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"模型总参数量: {total_params:,}")
    logger.info(f"可训练参数量: {trainable_params:,}")
    
    # ========== 9. 初始化损失函数、优化器、调度器 ==========
    criterion = nn.CrossEntropyLoss()
    lr = config.get("train", {}).get("learning_rate", 0.001)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    logger.info(f"学习率: {lr}")
    
    # V1.5 新增：学习率调度器
    scheduler_config = config.get("train", {}).get("scheduler", {})
    scheduler = get_scheduler(optimizer, scheduler_config)
    if scheduler:
        logger.info(f"学习率调度器: {scheduler_config.get('type', 'none')}")
    
    # ========== 10. 断点续训（V1.5 新增） ==========
    start_epoch = 1
    best_acc = 0.0
    checkpoint_dir = exp_dir  # checkpoint 保存在实验目录下
    
    # 检查是否需要恢复
    resume_path = args.resume
    if resume_path == "auto":
        resume_path = get_latest_checkpoint(exp_dir)
    
    if resume_path and os.path.exists(resume_path):
        logger.info(f"从 checkpoint 恢复训练: {resume_path}")
        checkpoint_info = load_checkpoint(
            resume_path, model, optimizer, device
        )
        start_epoch = checkpoint_info['epoch'] + 1
        best_acc = checkpoint_info.get('best_acc', 0.0)
        logger.info(f"恢复后的起始 Epoch: {start_epoch}")
        logger.info(f"恢复后的最佳准确率: {best_acc:.4f}")
    else:
        logger.info("从头开始训练")
    
    # ========== 11. 早停配置（V1.5 新增） ==========
    early_stop_cfg = config.get("train", {}).get("early_stopping", {})
    early_stop_enabled = early_stop_cfg.get('enabled', False)
    patience = early_stop_cfg.get('patience', 5)
    min_delta = early_stop_cfg.get('min_delta', 0.001)
    counter = 0
    
    # ========== 12. 训练循环 ==========
    epochs = config.get("train", {}).get("epochs", 5)
    logger.info(f"总轮数: {epochs}")
    logger.info("-" * 60)
    logger.info("开始训练...")
    
    for epoch in range(start_epoch, epochs + 1):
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
        
        # ----- 更新学习率 -----
        if scheduler:
            scheduler.step()
            current_lr = scheduler.get_last_lr()[0]
        else:
            current_lr = lr
        
        # ----- 日志记录 -----
        logger.info(
            f"Epoch [{epoch}/{epochs}] - "
            f"Train Loss: {epoch_loss:.4f}, Train Acc: {epoch_acc:.4f} | "
            f"Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.4f} | "
            f"LR: {current_lr:.6f}"
        )
        
        # ----- 保存最新 checkpoint（V1.5 新增） -----
        last_ckpt_path = os.path.join(checkpoint_dir, "checkpoint_last.pth")
        save_checkpoint(
            model, optimizer, epoch, best_acc, config, last_ckpt_path, is_best=False
        )
        
        # ----- 保存最佳模型 -----
        if test_acc > best_acc:
            best_acc = test_acc
            best_ckpt_path = os.path.join(checkpoint_dir, "checkpoint_best.pth")
            save_checkpoint(
                model, optimizer, epoch, best_acc, config, best_ckpt_path, is_best=True
            )
            # 同时保存一份不带优化器状态的纯权重文件（兼容 V1.0）
            torch.save(model.state_dict(), os.path.join(checkpoint_dir, "best_model.pth"))
            logger.info(f"  -> 新最佳模型已保存 (Acc: {best_acc:.4f})")
            counter = 0  # 重置早停计数器
        else:
            # ----- 早停检查（V1.5 新增） -----
            if early_stop_enabled:
                counter += 1
                if counter >= patience:
                    logger.info(f"早停触发！验证集准确率连续 {patience} 轮未提升")
                    break
    
    # ========== 13. 训练完成 ==========
    logger.info("-" * 60)
    logger.info(f"训练完成！最佳验证准确率: {best_acc:.4f}")
    logger.info(f"模型保存路径: {checkpoint_dir}")
    logger.info(f"日志保存路径: {log_file}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()