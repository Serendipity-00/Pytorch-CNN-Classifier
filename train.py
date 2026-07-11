"""
PyTorch CNN Classifier - V2.0 高效可视化训练

相比 V1.5 的改进：
    1. 修复 --override 参数无法覆盖嵌套配置的 bug
    2. TensorBoard 可视化：实时记录 loss/acc/lr 曲线
    3. 混合精度训练 (AMP)：降低显存占用，提升训练速度
    4. 修复断点续训目录复用 bug：--resume auto 正确恢复
"""

import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from models import get_model
from utils.logger import setup_logger
from utils.config_utils import load_config, save_config_copy
from utils.checkpoint import save_checkpoint, load_checkpoint, get_latest_checkpoint
from utils.experiment_utils import get_experiment_dir_for_resume, is_new_experiment_dir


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
        aug_list = []
        
        if 'random_crop' in augment_config:
            crop_size = augment_config['random_crop']
            aug_list.append(transforms.RandomCrop(crop_size, padding=4))
        
        if 'horizontal_flip' in augment_config:
            aug_list.append(transforms.RandomHorizontalFlip(
                p=augment_config['horizontal_flip']
            ))
        
        if 'color_jitter' in augment_config and augment_config['color_jitter']:
            jitter = augment_config['color_jitter']
            if isinstance(jitter, list) and len(jitter) >= 3:
                aug_list.append(transforms.ColorJitter(
                    brightness=jitter[0],
                    contrast=jitter[1],
                    saturation=jitter[2],
                    hue=jitter[3] if len(jitter) > 3 else 0
                ))
        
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
        "--override", type=str, nargs="*",
        help="命令行覆盖配置，格式: key1=value1 key2=value2"
    )
    args = parser.parse_args()
    
    # ========== 2. 加载配置 ==========
    config = load_config(args.config)
    config = merge_config_with_cli(config, args)  # 从 config_utils 导入
    
    # ========== 3. 确定实验目录（V2.0 修复：断点续训复用旧目录） ==========
    exp_dir = get_experiment_dir_for_resume("./experiments", args.resume)
    
    # ========== 4. 初始化日志 ==========
    log_file = os.path.join(exp_dir, "training.log")
    logger = setup_logger(
        name="CNN_Classifier",
        log_file=log_file,
        level=config.get("logging", {}).get("level", "INFO"),
        log_to_console=config.get("logging", {}).get("log_to_console", True)
    )
    
    # 判断是否为新目录，决定是否保存配置副本
    if is_new_experiment_dir(exp_dir):
        save_config_copy(config, exp_dir)
        logger.info(f"新建实验目录: {exp_dir}")
    else:
        logger.info(f"复用已有实验目录: {exp_dir}")
        # 加载已存在的配置（便于对比）
        existing_config_path = os.path.join(exp_dir, "config.yaml")
        if os.path.exists(existing_config_path):
            from utils.config_utils import load_config as load_existing_config
            existing_config = load_existing_config(existing_config_path)
            # 检查配置是否一致（仅警告，不阻塞）
            if existing_config != config:
                logger.warning("当前配置与实验目录中的配置不一致，请确认是否继续")
                # 可以选择使用已有配置还是覆盖
                # 这里保留新配置，但保存一份副本
                save_config_copy(config, exp_dir, suffix="new")
    
    logger.info("=" * 60)
    logger.info("PyTorch CNN Classifier - V2.0 训练开始")
    logger.info(f"配置文件: {args.config}")
    logger.info("=" * 60)
    
    # ========== 4.1 V2.0 新增：初始化 TensorBoard ==========
    tb_config = config.get("logging", {}).get("tensorboard", {})
    if tb_config.get("enabled", False):
        try:
            from torch.utils.tensorboard import SummaryWriter
            tb_dir = tb_config.get("log_dir") or os.path.join(exp_dir, "tensorboard")
            writer = SummaryWriter(log_dir=tb_dir)
            logger.info(f"TensorBoard 日志目录: {tb_dir}")
        except ImportError:
            logger.warning("TensorBoard 未安装，请运行: pip install tensorboard")
            writer = None
    else:
        writer = None
    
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
    
    scheduler_config = config.get("train", {}).get("scheduler", {})
    scheduler = get_scheduler(optimizer, scheduler_config)
    if scheduler:
        logger.info(f"学习率调度器: {scheduler_config.get('type', 'none')}")
    
    # ========== 9.1 V2.0 新增：混合精度训练 (AMP) ==========
    use_amp = config.get("train", {}).get("use_amp", False) and device.type == 'cuda'
    if use_amp:
        from torch.cuda.amp import autocast, GradScaler
        scaler = GradScaler()
        logger.info("混合精度训练 (AMP) 已启用")
    else:
        scaler = None
        if config.get("train", {}).get("use_amp", False) and device.type != 'cuda':
            logger.warning("AMP 仅在 CUDA 设备上可用，已自动禁用")
    
    # ========== 10. 断点续训（V2.0 修复） ==========
    start_epoch = 1
    best_acc = 0.0
    checkpoint_dir = exp_dir
    
    resume_path = args.resume
    if resume_path == "auto":
        resume_path = get_latest_checkpoint(exp_dir)
        if resume_path:
            logger.info(f"自动定位到 checkpoint: {resume_path}")
        else:
            logger.info("未找到可恢复的 checkpoint，从头开始训练")
    
    if resume_path and os.path.exists(resume_path):
        logger.info(f"从 checkpoint 恢复训练: {resume_path}")
        checkpoint_info = load_checkpoint(resume_path, model, optimizer, device)
        start_epoch = checkpoint_info['epoch'] + 1
        best_acc = checkpoint_info.get('best_acc', 0.0)
        logger.info(f"恢复后的起始 Epoch: {start_epoch}")
        logger.info(f"恢复后的最佳准确率: {best_acc:.4f}")
        
        # 检查配置一致性
        saved_config = checkpoint_info.get('config', {})
        if saved_config and saved_config != config:
            logger.warning("当前配置与 checkpoint 中的配置不一致，请确认是否继续")
    else:
        logger.info("从头开始训练")
    
    # ========== 11. 早停配置 ==========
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
            
            # V2.0: 混合精度训练
            if use_amp:
                with autocast():
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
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
        
        # ----- V2.0: TensorBoard 记录 -----
        if writer:
            writer.add_scalar('Loss/Train', epoch_loss, epoch)
            writer.add_scalar('Loss/Test', test_loss, epoch)
            writer.add_scalar('Acc/Train', epoch_acc, epoch)
            writer.add_scalar('Acc/Test', test_acc, epoch)
            writer.add_scalar('LR', current_lr, epoch)
            # 记录模型图（仅第一次）
            if epoch == start_epoch:
                try:
                    dummy_input = torch.randn(1, 3, 32, 32).to(device)
                    writer.add_graph(model, dummy_input)
                except Exception as e:
                    logger.debug(f"模型图记录失败: {e}")
        
        # ----- 保存最新 checkpoint -----
        last_ckpt_path = os.path.join(checkpoint_dir, "checkpoint_last.pth")
        save_checkpoint(model, optimizer, epoch, best_acc, config, last_ckpt_path, is_best=False)
        logger.debug(f"Checkpoint 已保存: {last_ckpt_path}")
        
        # ----- 保存最佳模型 -----
        if test_acc > best_acc + min_delta:
            best_acc = test_acc
            best_ckpt_path = os.path.join(checkpoint_dir, "checkpoint_best.pth")
            save_checkpoint(model, optimizer, epoch, best_acc, config, best_ckpt_path, is_best=True)
            # 同时保存一份不带优化器状态的纯权重文件（兼容 V1.0）
            torch.save(model.state_dict(), os.path.join(checkpoint_dir, "best_model.pth"))
            logger.info(f"  -> 新最佳模型已保存 (Acc: {best_acc:.4f})")
            counter = 0
        else:
            # ----- 早停检查 -----
            if early_stop_enabled:
                counter += 1
                if counter >= patience:
                    logger.info(f"早停触发！验证集准确率连续 {patience} 轮未提升")
                    break
    
    # ========== 13. 训练完成 ==========
    if writer:
        writer.close()
    
    logger.info("-" * 60)
    logger.info(f"训练完成！最佳验证准确率: {best_acc:.4f}")
    logger.info(f"模型保存路径: {checkpoint_dir}")
    logger.info(f"日志保存路径: {log_file}")
    logger.info("=" * 60)


# 导入 merge_config_with_cli（避免循环导入）
from utils.config_utils import merge_config_with_cli


if __name__ == "__main__":
    main()