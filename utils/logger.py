import logging
import sys
import os
from typing import Optional


def setup_logger(
    name: str = "CNN_Classifier",
    log_file: Optional[str] = None,
    level: str = "INFO",
    log_to_console: bool = True,
) -> logging.Logger:
    """
    配置并返回 Logger 实例（v0.1 演进版）
    
    Args:
        name: Logger 名称
        log_file: 日志文件路径（若为 None 则不写入文件）
        level: 日志级别 (DEBUG/INFO/WARNING/ERROR)
        log_to_console: 是否输出到控制台
    
    Returns:
        logging.Logger: 配置好的 Logger
    """
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    
    # 避免重复添加 Handler
    if logger.handlers:
        return logger
    
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # 控制台 Handler
    if log_to_console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(getattr(logging, level.upper(), logging.INFO))
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
    
    # 文件 Handler
    if log_file:
        os.makedirs(os.path.dirname(os.path.abspath(log_file)), exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(getattr(logging, level.upper(), logging.INFO))
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger