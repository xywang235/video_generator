"""
视频生成核心模块
使用ModelScope的pipeline实现图像到视频的生成
"""

import os
import logging
from pathlib import Path
from typing import Optional, Union
import tempfile

from modelscope.pipelines import pipeline
from modelscope.utils.constant import Tasks

from .utils.image_processor import validate_image, preprocess_image
from .utils.video_utils import ensure_duration, convert_to_mp4, get_video_info

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VideoGenerator:
    """视频生成器类，使用ModelScope模型生成视频"""
    
    # 模型下载路径
    MODEL_CACHE_DIR = '/data/oceanus_share/llm_model/'
    
    # 支持的模型列表（按优先级排序）
    SUPPORTED_MODELS = [
        'damo/Image-to-Video',
        'damo/i2vgen-xl',
        'damo/MS-Image2Video',
    ]
    
    def __init__(self, model_name: Optional[str] = None, device: str = 'cuda'):
        """
        初始化视频生成器
        
        Args:
            model_name: 模型名称，如果为None则自动选择第一个可用的模型
            device: 设备类型，'cuda'或'cpu'
        """
        # 设置模型下载路径
        os.environ['MODELSCOPE_CACHE'] = self.MODEL_CACHE_DIR
        
        # 确保目录存在
        Path(self.MODEL_CACHE_DIR).mkdir(parents=True, exist_ok=True)
        
        logger.info(f"模型缓存目录设置为: {self.MODEL_CACHE_DIR}")
        
        # 选择模型
        if model_name is None:
            model_name = self._select_model()
        else:
            self._validate_model(model_name)
        
        self.model_name = model_name
        self.device = device
        
        logger.info(f"正在加载模型: {model_name}")
        logger.info(f"使用设备: {device}")
        
        # 初始化pipeline
        try:
            self.pipe = pipeline(
                Tasks.image_to_video_synthesis,
                model=model_name,
                device=device
            )
            logger.info("模型加载成功")
        except Exception as e:
            logger.error(f"模型加载失败: {e}")
            raise RuntimeError(f"无法加载模型 {model_name}: {e}")
    
    def _select_model(self) -> str:
        """
        自动选择可用的模型
        
        Returns:
            str: 模型名称
        """
        # 尝试加载第一个可用的模型
        for model in self.SUPPORTED_MODELS:
            try:
                logger.info(f"尝试加载模型: {model}")
                test_pipe = pipeline(
                    Tasks.image_to_video_synthesis,
                    model=model,
                    device=self.device
                )
                logger.info(f"成功选择模型: {model}")
                return model
            except Exception as e:
                logger.warning(f"模型 {model} 加载失败: {e}")
                continue
        
        raise RuntimeError(
            f"无法加载任何支持的模型。尝试的模型: {', '.join(self.SUPPORTED_MODELS)}"
        )
    
    def _validate_model(self, model_name: str):
        """
        验证模型名称是否有效
        
        Args:
            model_name: 模型名称
            
        Raises:
            ValueError: 如果模型名称无效
        """
        if model_name not in self.SUPPORTED_MODELS:
            logger.warning(
                f"模型 {model_name} 不在推荐列表中，但会尝试加载。"
                f"推荐模型: {', '.join(self.SUPPORTED_MODELS)}"
            )
    
    def validate_inputs(self, prompt: str, image_path: Union[str, Path]) -> bool:
        """
        验证输入参数
        
        Args:
            prompt: 提示词
            image_path: 图片路径
            
        Returns:
            bool: 如果输入有效返回True
            
        Raises:
            ValueError: 如果输入无效
        """
        if not prompt or not prompt.strip():
            raise ValueError("提示词不能为空")
        
        if len(prompt.strip()) > 500:
            logger.warning("提示词过长，可能会影响生成效果")
        
        validate_image(image_path)
        
        return True
    
    def generate_video(
        self,
        prompt: str,
        image_path: Union[str, Path],
        output_path: Optional[Union[str, Path]] = None,
        duration: float = 5.0,
        fps: Optional[float] = None
    ) -> str:
        """
        生成视频
        
        Args:
            prompt: 提示词
            image_path: 输入图片路径
            output_path: 输出视频路径，如果为None则自动生成
            duration: 目标视频时长（秒），默认5秒
            fps: 输出视频帧率，如果为None则使用默认值
            
        Returns:
            str: 输出视频路径
        """
        # 验证输入
        self.validate_inputs(prompt, image_path)
        
        # 预处理图片
        logger.info("预处理图片...")
        processed_image = preprocess_image(image_path)
        
        # 保存预处理后的图片到临时文件（如果需要）
        temp_image_path = None
        image_path_str = str(image_path)
        
        # 如果原图片不是标准格式，保存为临时文件
        if Path(image_path).suffix.lower() not in ['.jpg', '.jpeg', '.png']:
            temp_image_path = tempfile.mktemp(suffix='.png')
            processed_image.save(temp_image_path)
            image_path_str = temp_image_path
            logger.info(f"图片已转换为临时文件: {temp_image_path}")
        
        try:
            # 生成视频
            logger.info("开始生成视频...")
            logger.info(f"提示词: {prompt}")
            
            # 调用pipeline生成视频
            result = self.pipe({
                'text': prompt,
                'image': image_path_str
            })
            
            # 获取生成的视频路径
            if isinstance(result, dict):
                generated_video_path = result.get('output_video') or result.get('video_path')
            elif isinstance(result, str):
                generated_video_path = result
            else:
                raise ValueError(f"意外的返回类型: {type(result)}")
            
            if not generated_video_path or not Path(generated_video_path).exists():
                raise RuntimeError("视频生成失败：未找到生成的视频文件")
            
            logger.info(f"视频生成完成: {generated_video_path}")
            
            # 确定输出路径
            if output_path is None:
                from datetime import datetime
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                output_path = Path('output') / f'video_{timestamp}.mp4'
            
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            # 确保视频时长为指定时长
            logger.info(f"调整视频时长为 {duration} 秒...")
            temp_output = str(output_path).replace('.mp4', '_temp.mp4')
            ensure_duration(generated_video_path, temp_output, duration, fps)
            
            # 转换为MP4格式（如果需要）
            if not str(output_path).endswith('.mp4'):
                output_path = Path(str(output_path).replace(output_path.suffix, '.mp4'))
            
            # 如果临时文件存在，移动到最终位置
            if Path(temp_output).exists():
                import shutil
                shutil.move(temp_output, str(output_path))
            else:
                # 直接转换
                convert_to_mp4(generated_video_path, str(output_path), fps)
            
            # 清理临时文件
            if temp_image_path and Path(temp_image_path).exists():
                os.remove(temp_image_path)
            
            # 验证输出视频
            video_info = get_video_info(str(output_path))
            logger.info(f"视频信息: {video_info}")
            logger.info(f"视频已保存到: {output_path}")
            
            return str(output_path)
            
        except Exception as e:
            logger.error(f"视频生成失败: {e}")
            # 清理临时文件
            if temp_image_path and Path(temp_image_path).exists():
                os.remove(temp_image_path)
            raise

