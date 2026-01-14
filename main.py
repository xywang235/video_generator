#!/usr/bin/env python3
"""
主程序入口
提供命令行接口用于生成视频
"""

import argparse
import sys
import logging
from pathlib import Path
from datetime import datetime

# 导入 VideoGenerator（支持多种导入方式）
try:
    from video_generation.video_generator import VideoGenerator
except ImportError:
    # 如果模块导入失败，尝试直接导入（用于直接运行 python main.py）
    import sys
    from pathlib import Path
    current_dir = Path(__file__).parent.absolute()
    if str(current_dir) not in sys.path:
        sys.path.insert(0, str(current_dir))
    from video_generator import VideoGenerator

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description='使用 transformers AutoModel 根据提示词和图片生成5秒视频',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python main.py --prompt "一只可爱的小猫在玩耍" --image input/cat.jpg
  python main.py --prompt "美丽的日落" --image input/sunset.png --output output/my_video.mp4
  python main.py --prompt "城市夜景" --image input/city.jpg --duration 5 --device cpu
        """
    )
    
    parser.add_argument(
        '--prompt',
        type=str,
        required=True,
        help='提示词，描述希望生成的视频内容'
    )
    
    parser.add_argument(
        '--image',
        type=str,
        required=True,
        help='输入图片路径'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='输出视频路径（可选，默认为 output/video_YYYYMMDD_HHMMSS.mp4）'
    )
    
    parser.add_argument(
        '--duration',
        type=float,
        default=5.0,
        help='视频时长（秒），默认5秒'
    )
    
    parser.add_argument(
        '--fps',
        type=float,
        default=None,
        help='输出视频帧率（可选，默认使用模型生成的原帧率）'
    )
    
    parser.add_argument(
        '--model-path',
        type=str,
        default=None,
        help='指定本地模型路径（可选，默认使用 /data/oceanus_share/llm_model/damo/Image-to-Video）'
    )
    
    parser.add_argument(
        '--device',
        type=str,
        default='cuda',
        choices=['cuda', 'cpu'],
        help='使用的设备，cuda或cpu，默认cuda'
    )
    
    return parser.parse_args()


def main():
    """主函数"""
    args = parse_args()
    
    # 验证输入文件
    image_path = Path(args.image)
    if not image_path.exists():
        logger.error(f"图片文件不存在: {image_path}")
        sys.exit(1)
    
    # 确定输出路径
    if args.output is None:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_path = Path('output') / f'video_{timestamp}.mp4'
    else:
        output_path = Path(args.output)
    
    # 确保输出目录存在
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    try:
        # 初始化视频生成器
        logger.info("初始化视频生成器...")
        
        generator = VideoGenerator(
            model_path=args.model_path,  # 如果为 None，会使用默认路径 /data/oceanus_share/llm_model/damo/Image-to-Video
            device=args.device
        )
        
        # 生成视频
        logger.info("开始生成视频...")
        result_path = generator.generate_video(
            prompt=args.prompt,
            image_path=image_path,
            output_path=output_path,
            duration=args.duration,
            fps=args.fps
        )
        
        logger.info("=" * 60)
        logger.info("视频生成成功！")
        logger.info(f"输出路径: {result_path}")
        logger.info("=" * 60)
        
        return 0
        
    except KeyboardInterrupt:
        logger.warning("用户中断操作")
        sys.exit(1)
    except Exception as e:
        logger.error(f"视频生成失败: {e}", exc_info=True)
        sys.exit(1)


if __name__ == '__main__':
    sys.exit(main())

