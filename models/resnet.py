"""
ResNet 模型封装（调用 torchvision 官方实现）

本模块直接复用 torchvision 提供的 ResNet18 架构，避免重复造轮子。
同时通过适配器模式，兼容本项目的模型注册机制（支持 num_classes 参数）。
"""

import torch.nn as nn
from torchvision.models import resnet18 as _resnet18


class ResNet18(nn.Module):
    """
    ResNet18 分类器（基于 torchvision 官方实现）
    
    特点：
        1. 直接调用 torchvision.models.resnet18，保证架构标准性
        2. 适配单通道（灰度图）和三通道（RGB）输入
        3. 支持自定义分类头（num_classes）
    
    适用数据集：
        - MNIST（单通道，会自动适配）
        - CIFAR-10 / CIFAR-100（三通道，原生支持）
        - 其他 RGB 图像分类任务
    """
    
    def __init__(self, num_classes: int = 10, in_channels: int = 3):
        """
        Args:
            num_classes: 分类数量
            in_channels: 输入图像的通道数（1 或 3）
        """
        super(ResNet18, self).__init__()
        
        # 加载官方 ResNet18 架构（不加载预训练权重）
        # 注：若想加载 ImageNet 预训练权重，可设置 weights="DEFAULT"
        self.backbone = _resnet18(weights=None)
        
        # ----- 适配输入通道数 -----
        # 官方 ResNet18 第一层卷积要求输入为 3 通道
        # 如果传入单通道（如 MNIST），动态替换第一层卷积
        if in_channels != 3:
            original_conv = self.backbone.conv1
            self.backbone.conv1 = nn.Conv2d(
                in_channels=in_channels,
                out_channels=64,
                kernel_size=original_conv.kernel_size,
                stride=original_conv.stride,
                padding=original_conv.padding,
                bias=False
            )
            # 注：如果加载预训练权重，此处需要额外的权重初始化策略
            # 简单起见，新卷积层使用默认初始化（Kaiming 均匀分布）
        
        # ----- 适配分类头 -----
        # 替换最后的全连接层，以适应自定义类别数
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(num_features, num_classes)
    
    def forward(self, x):
        """前向传播"""
        return self.backbone(x)