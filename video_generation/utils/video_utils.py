"""
视频处理工具模块
提供视频时长控制、格式转换和信息获取功能
"""

import os
from pathlib import Path
from typing import Tuple, Optional
import cv2
import numpy as np


def get_video_info(video_path: str) -> dict:
    """
    获取视频信息（时长、帧率、分辨率等）
    
    Args:
        video_path: 视频文件路径
        
    Returns:
        dict: 包含视频信息的字典
            - duration: 时长（秒）
            - fps: 帧率
            - width: 宽度
            - height: 高度
            - frame_count: 总帧数
    """
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        raise ValueError(f"无法打开视频文件: {video_path}")
    
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration = frame_count / fps if fps > 0 else 0
        
        return {
            'duration': duration,
            'fps': fps,
            'width': width,
            'height': height,
            'frame_count': frame_count
        }
    finally:
        cap.release()


def ensure_duration(
    input_video_path: str,
    output_video_path: str,
    target_duration: float = 5.0,
    fps: Optional[float] = None
) -> str:
    """
    确保视频时长为指定时长（截取或循环）
    
    Args:
        input_video_path: 输入视频路径
        output_video_path: 输出视频路径
        target_duration: 目标时长（秒），默认5秒
        fps: 输出视频帧率，如果为None则使用原视频帧率
        
    Returns:
        str: 输出视频路径
    """
    cap = cv2.VideoCapture(input_video_path)
    
    if not cap.isOpened():
        raise ValueError(f"无法打开视频文件: {input_video_path}")
    
    # 获取视频信息
    original_fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    original_duration = total_frames / original_fps if original_fps > 0 else 0
    
    # 确定输出帧率
    output_fps = fps if fps is not None else original_fps
    target_frames = int(target_duration * output_fps)
    
    # 创建输出目录
    output_path = Path(output_video_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # 设置视频编码器
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video_path, fourcc, output_fps, (width, height))
    
    try:
        frames_written = 0
        
        if original_duration >= target_duration:
            # 如果原视频时长超过目标时长，截取前target_duration秒
            while frames_written < target_frames:
                ret, frame = cap.read()
                if not ret:
                    break
                out.write(frame)
                frames_written += 1
        else:
            # 如果原视频时长不足，循环播放直到达到目标时长
            while frames_written < target_frames:
                ret, frame = cap.read()
                if not ret:
                    # 重新开始读取
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ret, frame = cap.read()
                    if not ret:
                        break
                out.write(frame)
                frames_written += 1
        
        # 如果还需要更多帧，用最后一帧填充
        if frames_written < target_frames:
            last_frame = None
            cap.set(cv2.CAP_PROP_POS_FRAMES, total_frames - 1)
            ret, last_frame = cap.read()
            if last_frame is not None:
                while frames_written < target_frames:
                    out.write(last_frame)
                    frames_written += 1
        
    finally:
        cap.release()
        out.release()
    
    return output_video_path


def convert_to_mp4(
    input_video_path: str,
    output_video_path: str,
    fps: Optional[float] = None,
    codec: str = 'mp4v'
) -> str:
    """
    转换视频为MP4格式
    
    Args:
        input_video_path: 输入视频路径
        output_video_path: 输出视频路径
        fps: 输出帧率，如果为None则使用原视频帧率
        codec: 视频编码器，默认'mp4v'
        
    Returns:
        str: 输出视频路径
    """
    cap = cv2.VideoCapture(input_video_path)
    
    if not cap.isOpened():
        raise ValueError(f"无法打开视频文件: {input_video_path}")
    
    # 获取视频信息
    original_fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    output_fps = fps if fps is not None else original_fps
    
    # 创建输出目录
    output_path = Path(output_video_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # 设置视频编码器
    fourcc = cv2.VideoWriter_fourcc(*codec)
    out = cv2.VideoWriter(output_video_path, fourcc, output_fps, (width, height))
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            out.write(frame)
    finally:
        cap.release()
        out.release()
    
    return output_video_path

