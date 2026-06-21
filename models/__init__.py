from .simple_cnn import SimpleCNN
from .resnet import ResNet18

# 模型注册表：配置中的 model.name 对应这里的键名
MODEL_REGISTRY = {
    "SimpleCNN": SimpleCNN,
    "ResNet18": ResNet18,      # <--- 新增注册
}


def get_model(name: str, num_classes: int, **kwargs):
    """
    根据名称获取模型实例
    
    Args:
        name: 模型名称，需在 MODEL_REGISTRY 中注册
        num_classes: 分类数
        **kwargs: 传递给模型构造函数的额外参数（如 in_channels）
    
    Returns:
        nn.Module: 模型实例
    """
    if name not in MODEL_REGISTRY:
        raise ValueError(
            f"未知模型: {name}。可用模型: {list(MODEL_REGISTRY.keys())}"
        )
    return MODEL_REGISTRY[name](num_classes=num_classes, **kwargs)