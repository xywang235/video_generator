"""
图片处理工具模块
提供图片验证、预处理和加载功能
"""

import os
from pathlib import Path
from typing import Union, Tuple
from PIL import Image
import numpy as np


def validate_image(image_path: Union[str, Path]) -> bool:
    """
    验证图片格式和文件是否存在
    
    Args:
        image_path: 图片文件路径
        
    Returns:
        bool: 如果图片有效返回True，否则返回False
        
    Raises:
        FileNotFoundError: 如果文件不存在
        ValueError: 如果文件格式不支持
    """
    image_path = Path(image_path)
    
    if not image_path.exists():
        raise FileNotFoundError(f"图片文件不存在: {image_path}")
    
    if not image_path.is_file():
        raise ValueError(f"路径不是文件: {image_path}")
    
    # 支持的图片格式
    supported_formats = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
    suffix = image_path.suffix.lower()
    
    if suffix not in supported_formats:
        raise ValueError(
            f"不支持的图片格式: {suffix}。支持的格式: {', '.join(supported_formats)}"
        )
    
    # 尝试打开图片以验证完整性
    try:
        with Image.open(image_path) as img:
            img.verify()
    except Exception as e:
        raise ValueError(f"图片文件损坏或格式错误: {e}")
    
    return True


def load_image(image_path: Union[str, Path]) -> Image.Image:
    """
    加载图片文件
    
    Args:
        image_path: 图片文件路径
        
    Returns:
        PIL.Image.Image: 图片对象
    """
    validate_image(image_path)
    return Image.open(image_path)


def preprocess_image(
    image_path: Union[str, Path],
    target_size: Tuple[int, int] = None,
    max_size: int = 1024
) -> Image.Image:
    """
    预处理图片（尺寸调整、格式转换等）
    
    Args:
        image_path: 图片文件路径
        target_size: 目标尺寸 (width, height)，如果为None则保持比例缩放
        max_size: 最大尺寸（如果target_size为None，则按比例缩放到最大边不超过max_size）
        
    Returns:
        PIL.Image.Image: 预处理后的图片对象
    """
    img = load_image(image_path)
    
    # 转换为RGB格式（如果需要）
    if img.mode != 'RGB':
        img = img.convert('RGB')
    
    # 尺寸调整
    if target_size is not None:
        img = img.resize(target_size, Image.Resampling.LANCZOS)
    elif max_size is not None:
        width, height = img.size
        if max(width, height) > max_size:
            if width > height:
                new_width = max_size
                new_height = int(height * (max_size / width))
            else:
                new_height = max_size
                new_width = int(width * (max_size / height))
            img = img.resize((new_width, new_height), Image.Resampling.LANCZOS)
    
    return img

