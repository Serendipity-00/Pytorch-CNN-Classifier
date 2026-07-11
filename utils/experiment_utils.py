"""
实验目录管理工具模块（V2.0 新增）

功能：
    1. 根据 --resume 参数智能决定使用已有目录还是创建新目录
    2. 查找最新的包含 checkpoint 的实验目录
    3. 确保断点续训时复用正确的实验现场
"""

import os
from datetime import datetime
from typing import Optional
from utils.checkpoint import get_latest_checkpoint


def get_experiment_dir_for_resume(
    base_dir: str = "./experiments",
    resume_path: Optional[str] = None
) -> str:
    """
    根据 resume 参数决定实验目录（V2.0 修复断点续训目录复用）

    决策逻辑：
        1. 如果 resume_path 指向一个具体的 checkpoint 文件 (.pth)：
           取其所在目录作为实验目录
        2. 如果 resume_path == "auto" 或指向一个目录：
           在 base_dir 或指定目录下查找最新的包含 checkpoint 的子目录
        3. 否则：
           创建新的时间戳目录（从头训练）

    Args:
        base_dir: 实验根目录（默认 ./experiments）
        resume_path: --resume 参数的值（None / "auto" / 具体路径）

    Returns:
        str: 实验目录的绝对路径
    """
    # -------- 情况1：resume 指向完整的 checkpoint 文件 --------
    if resume_path and resume_path != "auto" and os.path.isfile(resume_path):
        exp_dir = os.path.dirname(os.path.abspath(resume_path))
        # 验证该目录下确实存在 checkpoint
        if get_latest_checkpoint(exp_dir):
            return exp_dir
        else:
            # 文件存在但目录下没有完整的 checkpoint 结构，仍尝试使用该目录
            return exp_dir

    # -------- 情况2：auto 模式，或 resume 指向目录 --------
    if resume_path == "auto" or (resume_path and os.path.isdir(resume_path)):
        search_dir = resume_path if (resume_path and os.path.isdir(resume_path)) else base_dir
        
        if not os.path.exists(search_dir):
            # 搜索目录不存在，创建新目录
            return _create_new_experiment_dir(base_dir)
        
        # 遍历搜索目录下的子目录，按修改时间排序，找最新包含 checkpoint 的
        try:
            subdirs = [d for d in os.listdir(search_dir) 
                      if os.path.isdir(os.path.join(search_dir, d))]
            # 按修改时间降序排列（最新的在前）
            subdirs.sort(
                key=lambda d: os.path.getmtime(os.path.join(search_dir, d)),
                reverse=True
            )
            for d in subdirs:
                exp_dir = os.path.join(search_dir, d)
                if get_latest_checkpoint(exp_dir):
                    return exp_dir
        except (PermissionError, OSError):
            # 权限问题或目录读取失败，回退到创建新目录
            pass

    # -------- 情况3：从头训练，创建新目录 --------
    return _create_new_experiment_dir(base_dir)


def _create_new_experiment_dir(base_dir: str) -> str:
    """
    创建带时间戳的新实验目录

    Args:
        base_dir: 实验根目录

    Returns:
        str: 新创建的实验目录路径
    """
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    exp_dir = os.path.join(base_dir, timestamp)
    os.makedirs(exp_dir, exist_ok=True)
    return exp_dir


def is_new_experiment_dir(exp_dir: str) -> bool:
    """
    判断实验目录是否为新目录（尚未保存 config.yaml）

    Args:
        exp_dir: 实验目录路径

    Returns:
        bool: True 表示新目录，False 表示已有配置
    """
    config_path = os.path.join(exp_dir, "config.yaml")
    return not os.path.exists(config_path)