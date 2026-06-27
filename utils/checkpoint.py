"""
断点续训工具模块（V1.5 新增）

功能：
    1. 保存 checkpoint（模型权重 + 优化器状态 + 训练进度）
    2. 加载 checkpoint 并恢复训练状态
    3. 自动管理 best_model 和 last_checkpoint
"""

import os
import torch
from typing import Dict, Any, Optional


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
    获取实验目录下最新的 checkpoint
    
    Args:
        exp_dir: 实验目录路径
    
    Returns:
        str: checkpoint 路径，如果不存在则返回 None
    """
    last_path = os.path.join(exp_dir, 'checkpoint_last.pth')
    if os.path.exists(last_path):
        return last_path
    return None