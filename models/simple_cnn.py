import torch.nn as nn
import torch.nn.functional as F


class SimpleCNN(nn.Module):
    """
    单层卷积CNN分类器（v0.1 迁移而来）
    
    架构：
        Conv2d(1->32, 3x3, padding=1) -> ReLU -> MaxPool2d(2x2)
        -> Flatten -> Linear(6272 -> num_classes)
    
    适用数据集：MNIST（28x28 灰度图）
    """
    
    def __init__(self, num_classes: int = 10):
        super(SimpleCNN, self).__init__()
        
        # 单卷积层: 输入1通道(MNIST灰度) -> 输出32通道, 卷积核3x3
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1)
        
        # 池化层
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # 全连接层: 输入维度根据特征图尺寸计算
        # MNIST原图28x28 -> 卷积(padding=1)后仍为28x28 -> 池化后14x14
        # 展平后: 32 * 14 * 14 = 6272
        self.fc = nn.Linear(32 * 14 * 14, num_classes)
    
    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))  # 卷积 -> ReLU -> 池化
        x = x.view(x.size(0), -1)              # 展平
        x = self.fc(x)
        return x