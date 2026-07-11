"""
断点续训工具模块（V1.5 新增，V2.0 修复 auto 查找逻辑）

功能：
    1. 保存 checkpoint（模型权重 + 优化器状态 + 训练进度）
    2. 加载 checkpoint 并恢复训练状态
    3. 自动管理 best_model 和 last_checkpoint
"""

import os
import torch
from typing import Dict, Any, Optional, List


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    best_acc: float,
    config: Dict[str, Any],
    save_path: str,
    is_best: bool = False,
) -> None:
    """
    保存 checkpoint
    
    Args:
        model: 模型
        optimizer: 优化器
        epoch: 当前 epoch 数
        best_acc: 当前最佳验证准确率
        config: 配置字典
        save_path: 保存路径
        is_best: 是否为最佳模型（用于命名区分）
    """
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'best_acc': best_acc,
        'config': config,
    }
    torch.save(checkpoint, save_path)


def load_checkpoint(
    checkpoint_path: str,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    device: torch.device = None,
) -> Dict[str, Any]:
    """
    加载 checkpoint 并恢复状态
    
    Args:
        checkpoint_path: checkpoint 文件路径
        model: 模型实例（会被加载权重）
        optimizer: 优化器实例（可选，会被加载状态）
        device: 设备
    
    Returns:
        dict: 包含 epoch, best_acc, config 等信息的字典
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # 加载模型权重
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # 加载优化器状态（如果提供）
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    return {
        'epoch': checkpoint.get('epoch', 0),
        'best_acc': checkpoint.get('best_acc', 0.0),
        'config': checkpoint.get('config', {}),
    }


def get_latest_checkpoint(exp_dir: str) -> Optional[str]:
    """
    获取实验目录下最新的 checkpoint（V2.0 增强）

    查找优先级：
        1. checkpoint_last.pth（最新的训练状态）
        2. checkpoint_best.pth（最佳模型）
        3. 任何以 checkpoint_ 开头的 .pth 文件（按修改时间排序）

    Args:
        exp_dir: 实验目录路径

    Returns:
        str: checkpoint 路径，如果不存在则返回 None
    """
    if not os.path.exists(exp_dir) or not os.path.isdir(exp_dir):
        return None
    
    # 优先查找 checkpoint_last.pth
    last_path = os.path.join(exp_dir, 'checkpoint_last.pth')
    if os.path.exists(last_path):
        return last_path
    
    # 其次查找 checkpoint_best.pth
    best_path = os.path.join(exp_dir, 'checkpoint_best.pth')
    if os.path.exists(best_path):
        return best_path
    
    # 最后查找所有 checkpoint_*.pth 文件，按修改时间排序
    try:
        checkpoint_files: List[str] = []
        for f in os.listdir(exp_dir):
            if f.startswith('checkpoint_') and f.endswith('.pth'):
                full_path = os.path.join(exp_dir, f)
                if os.path.isfile(full_path):
                    checkpoint_files.append(full_path)
        
        if checkpoint_files:
            # 按修改时间降序排列（最新的在前）
            checkpoint_files.sort(
                key=lambda f: os.path.getmtime(f),
                reverse=True
            )
            return checkpoint_files[0]
    except (PermissionError, OSError):
        pass
    
    return None


def has_checkpoint(exp_dir: str) -> bool:
    """
    检查实验目录下是否存在任何 checkpoint

    Args:
        exp_dir: 实验目录路径

    Returns:
        bool: 是否存在 checkpoint
    """
    return get_latest_checkpoint(exp_dir) is not None