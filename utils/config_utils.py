import os
import yaml
import shutil
from datetime import datetime
from typing import Dict, Any


def load_config(config_path: str) -> Dict[str, Any]:
    """
    加载 YAML 配置文件
    
    Args:
        config_path: 配置文件路径
    
    Returns:
        dict: 配置字典
    """
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config


def save_config_copy(config: Dict[str, Any], save_dir: str) -> str:
    """
    将配置保存到实验目录中，便于追溯
    
    Args:
        config: 配置字典
        save_dir: 实验保存目录
    
    Returns:
        str: 保存的配置文件路径
    """
    os.makedirs(save_dir, exist_ok=True)
    config_path = os.path.join(save_dir, "config.yaml")
    with open(config_path, 'w', encoding='utf-8') as f:
        yaml.dump(config, f, default_flow_style=False, allow_unicode=True)
    return config_path


def get_experiment_dir(base_dir: str = "./experiments") -> str:
    """
    生成带时间戳的实验目录
    
    Args:
        base_dir: 实验根目录
    
    Returns:
        str: 形如 ./experiments/2026-06-07_14-30-25 的路径
    """
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    exp_dir = os.path.join(base_dir, timestamp)
    os.makedirs(exp_dir, exist_ok=True)
    return exp_dir


def merge_config(base_config: Dict, override_config: Dict = None) -> Dict:
    """
    合并配置（支持命令行覆盖）
    
    Args:
        base_config: 基础配置
        override_config: 覆盖配置（如从命令行解析）
    
    Returns:
        dict: 合并后的配置
    """
    if override_config is None:
        return base_config
    
    # 递归合并（简单实现，仅支持 dict 类型覆盖）
    result = base_config.copy()
    for key, value in override_config.items():
        if isinstance(value, dict) and key in result and isinstance(result[key], dict):
            result[key] = merge_config(result[key], value)
        else:
            result[key] = value
    return result   