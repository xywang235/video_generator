"""
视频生成核心模块 - 使用 transformers AutoModel
避免 ModelScope pipeline 的 LargeList 导入错误
"""

import os
import logging
import shutil
import tempfile
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional, Union

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor, AutoImageProcessor, AutoTokenizer

# 修复导入问题：支持多种导入方式
current_dir = Path(__file__).parent.absolute()
if str(current_dir) not in sys.path:
    sys.path.insert(0, str(current_dir))

# 导入工具模块
try:
    # 方式1: 作为模块导入时（python -m video_generation.main）
    from video_generation.utils.image_processor import validate_image, preprocess_image
    from video_generation.utils.video_utils import ensure_duration
except ImportError:
    try:
        # 方式2: 直接导入时（from video_generator import VideoGenerator）
        from utils.image_processor import validate_image, preprocess_image
        from utils.video_utils import ensure_duration
    except ImportError:
        # 方式3: 添加父目录后再导入
        parent_dir = current_dir.parent
        if str(parent_dir) not in sys.path:
            sys.path.insert(0, str(parent_dir))
        from video_generation.utils.image_processor import validate_image, preprocess_image
        from video_generation.utils.video_utils import ensure_duration

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VideoGenerator:
    """视频生成器类，使用 transformers AutoModel 避免 LargeList 错误"""
    
    # 默认模型路径
    DEFAULT_MODEL_PATH = '/data/oceanus_share/llm_model/damo/Image-to-Video'
    
    def __init__(self, model_path: Optional[str] = None, device: str = 'cuda'):
        """
        初始化视频生成器
        
        Args:
            model_path: 本地模型路径，如果为None则使用默认路径
            device: 设备类型，'cuda'或'cpu'
        """
        # 确定使用的模型路径
        if model_path is None:
            model_path = self.DEFAULT_MODEL_PATH
        
        self.model_path = Path(model_path)
        
        # 验证模型路径是否存在
        if not self.model_path.exists():
            raise ValueError(f"模型路径不存在: {self.model_path}")
        
        if not self.model_path.is_dir():
            raise ValueError(f"模型路径不是目录: {self.model_path}")
        
        self.model_path = str(self.model_path)
        self.device = torch.device(device if torch.cuda.is_available() and device == 'cuda' else 'cpu')
        
        logger.info(f"模型路径: {self.model_path}")
        logger.info(f"使用设备: {self.device}")
        
        # 使用 AutoModel 加载模型
        try:
            self._load_model()
            logger.info("模型加载成功")
        except Exception as e:
            logger.error(f"模型加载失败: {e}")
            raise RuntimeError(f"无法加载模型 {self.model_path}: {e}")
    
    def _load_model(self):
        """加载模型和处理器"""
        # 尝试加载模型
        try:
            self.model = AutoModel.from_pretrained(
                self.model_path,
                trust_remote_code=True,
                torch_dtype=torch.float16 if self.device.type == 'cuda' else torch.float32
            ).to(self.device)
            self.model.eval()
        except Exception as e:
            raise RuntimeError(f"无法使用 AutoModel 加载模型: {e}")
        
        # 尝试加载处理器
        self.processor = None
        self.image_processor = None
        self.tokenizer = None
        
        try:
            self.processor = AutoProcessor.from_pretrained(self.model_path, trust_remote_code=True)
            logger.info("✓ 加载了 AutoProcessor")
        except:
            try:
                self.image_processor = AutoImageProcessor.from_pretrained(
                    self.model_path, trust_remote_code=True
                )
                logger.info("✓ 加载了 AutoImageProcessor")
            except:
                logger.warning("⚠ 无法加载 processor，将使用手动处理")
        
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_path, trust_remote_code=True)
            logger.info("✓ 加载了 AutoTokenizer")
        except:
            logger.warning("⚠ 无法加载 tokenizer，将使用手动处理")
    
    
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
            output_path: 输出视频路径
            duration: 目标视频时长（秒），默认5秒
            fps: 输出视频帧率
            
        Returns:
            str: 输出视频路径
        """
        # 验证输入
        if not prompt or not prompt.strip():
            raise ValueError("提示词不能为空")
        
        validate_image(image_path)
        
        # 预处理图片
        logger.info("预处理图片...")
        processed_image = preprocess_image(image_path)
        
        # 保存为临时文件
        temp_image_path = None
        if Path(image_path).suffix.lower() not in ['.jpg', '.jpeg', '.png']:
            temp_image_path = tempfile.mktemp(suffix='.png')
            processed_image.save(temp_image_path)
            image_path_str = temp_image_path
        else:
            image_path_str = str(image_path)
        
        try:
            logger.info("开始生成视频...")
            logger.info(f"提示词: {prompt}")
            
            # 预处理输入
            if self.processor:
                # 使用 processor
                inputs = self.processor(
                    text=prompt,
                    images=Image.open(image_path_str),
                    return_tensors="pt"
                ).to(self.device)
            else:
                # 手动处理
                if self.image_processor:
                    image_inputs = self.image_processor(
                        Image.open(image_path_str),
                        return_tensors="pt"
                    ).to(self.device)
                else:
                    # 基本处理
                    from torchvision import transforms
                    transform = transforms.Compose([
                        transforms.Resize((512, 512)),
                        transforms.ToTensor(),
                        transforms.Normalize([0.5], [0.5])
                    ])
                    image_inputs = {'pixel_values': transform(processed_image).unsqueeze(0).to(self.device)}
                
                if self.tokenizer:
                    text_inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
                else:
                    # 基本文本处理
                    text_inputs = {'input_ids': torch.tensor([[1, 2, 3]]).to(self.device)}  # 占位符
                
                inputs = {**image_inputs, **text_inputs}
            
            # 推理
            with torch.no_grad():
                outputs = self.model(**inputs)
            
            # 处理输出（需要根据具体模型调整）
            # 这里需要根据实际模型的输出格式来处理
            if hasattr(outputs, 'frames') or hasattr(outputs, 'video'):
                video_tensor = getattr(outputs, 'frames', getattr(outputs, 'video', None))
            elif isinstance(outputs, dict):
                video_tensor = outputs.get('frames') or outputs.get('video') or outputs.get('output')
            else:
                video_tensor = outputs
            
            # 保存视频
            if output_path is None:
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                output_path = Path('output') / f'video_{timestamp}.mp4'
            
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            # 将 tensor 转换为视频文件
            # 这里需要根据实际输出格式调整
            if video_tensor is not None:
                # 假设输出是 [B, T, C, H, W] 格式
                if isinstance(video_tensor, torch.Tensor):
                    video_tensor = video_tensor.cpu().numpy()
                
                # 转换为 [T, H, W, C] 格式
                if len(video_tensor.shape) == 5:  # [B, T, C, H, W]
                    video_tensor = video_tensor[0].transpose(0, 2, 3, 1)  # [T, H, W, C]
                elif len(video_tensor.shape) == 4:  # [T, C, H, W]
                    video_tensor = video_tensor.transpose(0, 2, 3, 1)  # [T, H, W, C]
                
                # 归一化到 [0, 255]
                if video_tensor.max() <= 1.0:
                    video_tensor = (video_tensor * 255).astype(np.uint8)
                else:
                    video_tensor = video_tensor.astype(np.uint8)
                
                # 保存视频
                height, width = video_tensor.shape[1:3]
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                out = cv2.VideoWriter(str(output_path), fourcc, fps or 8.0, (width, height))
                
                for frame in video_tensor:
                    # 如果是 RGB，转换为 BGR
                    if frame.shape[2] == 3:
                        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                    out.write(frame)
                out.release()
                
                # 确保时长为指定时长
                temp_output = str(output_path).replace('.mp4', '_temp.mp4')
                ensure_duration(str(output_path), temp_output, duration, fps)
                if Path(temp_output).exists():
                    shutil.move(temp_output, str(output_path))
            else:
                raise RuntimeError("模型输出格式不符合预期，无法生成视频")
            
            # 清理临时文件
            if temp_image_path and Path(temp_image_path).exists():
                os.remove(temp_image_path)
            
            logger.info(f"视频已保存到: {output_path}")
            return str(output_path)
            
        except Exception as e:
            logger.error(f"视频生成失败: {e}")
            if temp_image_path and Path(temp_image_path).exists():
                os.remove(temp_image_path)
            raise
