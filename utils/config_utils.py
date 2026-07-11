"""
配置工具模块

功能：
    1. 加载 YAML 配置文件
    2. 保存配置副本到实验目录
    3. 生成带时间戳的实验目录
    4. 合并命令行参数与 YAML 配置（V2.0 修复嵌套键覆盖）
"""

import os
import yaml
from datetime import datetime
from typing import Dict, Any
import argparse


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


def save_config_copy(
    config: Dict[str, Any],
    save_dir: str,
    suffix: str = ""
) -> str:
    """
    将配置保存到实验目录中，便于追溯
    
    Args:
        config: 配置字典
        save_dir: 实验保存目录
        suffix: 文件名后缀（如 "new" 用于保存新配置）
    
    Returns:
        str: 保存的配置文件路径
    """
    os.makedirs(save_dir, exist_ok=True)
    if suffix:
        config_path = os.path.join(save_dir, f"config_{suffix}.yaml")
    else:
        config_path = os.path.join(save_dir, "config.yaml")
    with open(config_path, 'w', encoding='utf-8') as f:
        yaml.dump(config, f, default_flow_style=False, allow_unicode=True)
    return config_path


def _parse_cli_value(value: str):
    """
    解析命令行参数值，自动转换类型
    
    Args:
        value: 字符串值
    
    Returns:
        转换后的值（bool/int/float/str）
    """
    if value.lower() == 'true':
        return True
    if value.lower() == 'false':
        return False
    if value.isdigit():
        return int(value)
    try:
        return float(value)
    except ValueError:
        return value


def merge_config_with_cli(config: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    """
    合并 YAML 配置与命令行参数（V2.0 修复：正确处理嵌套键）

    支持点号分隔的多级键，例如：
        --override data.batch_size=128
        --override train.epochs=10 logging.tensorboard.enabled=true

    Args:
        config: YAML 加载的配置字典
        args: argparse 解析的命令行参数（需包含 override 属性）

    Returns:
        dict: 合并后的配置
    """
    result = config.copy()

    if hasattr(args, 'override') and args.override:
        for item in args.override:
            if '=' not in item:
                continue
            
            key, value = item.split('=', 1)
            # 支持点号分隔的多级键，如 "data.batch_size"
            keys = key.split('.')
            
            target = result
            for k in keys[:-1]:
                if k not in target:
                    target[k] = {}
                target = target[k]
            
            target[keys[-1]] = _parse_cli_value(value)

    return result