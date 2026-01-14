"""
使用示例
演示如何使用VideoGenerator生成视频
"""

import sys
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from video_generator import VideoGenerator


def example_basic_usage():
    """基本使用示例"""
    print("=" * 60)
    print("示例1: 基本使用")
    print("=" * 60)
    
    # 初始化生成器
    generator = VideoGenerator(device='cuda')
    
    # 生成视频
    prompt = "一只可爱的小猫在花园里玩耍"
    image_path = "input/example.jpg"  # 替换为实际的图片路径
    
    try:
        output_path = generator.generate_video(
            prompt=prompt,
            image_path=image_path,
            duration=5.0
        )
        print(f"视频生成成功: {output_path}")
    except FileNotFoundError:
        print(f"错误: 找不到图片文件 {image_path}")
        print("请确保图片文件存在")
    except Exception as e:
        print(f"生成失败: {e}")


def example_custom_output():
    """自定义输出路径示例"""
    print("\n" + "=" * 60)
    print("示例2: 自定义输出路径")
    print("=" * 60)
    
    generator = VideoGenerator(device='cuda')
    
    prompt = "美丽的日落景色"
    image_path = "input/sunset.jpg"
    output_path = "output/my_custom_video.mp4"
    
    try:
        result = generator.generate_video(
            prompt=prompt,
            image_path=image_path,
            output_path=output_path,
            duration=5.0
        )
        print(f"视频已保存到: {result}")
    except Exception as e:
        print(f"生成失败: {e}")


def example_specific_model():
    """指定模型示例"""
    print("\n" + "=" * 60)
    print("示例3: 指定特定模型")
    print("=" * 60)
    
    # 指定使用特定模型
    model_name = "damo/Image-to-Video"
    
    try:
        generator = VideoGenerator(model_name=model_name, device='cuda')
        
        prompt = "城市夜景，霓虹灯闪烁"
        image_path = "input/city.jpg"
        
        result = generator.generate_video(
            prompt=prompt,
            image_path=image_path,
            duration=5.0
        )
        print(f"使用模型 {model_name} 生成视频: {result}")
    except Exception as e:
        print(f"生成失败: {e}")


def example_cpu_device():
    """使用CPU设备示例"""
    print("\n" + "=" * 60)
    print("示例4: 使用CPU设备（速度较慢）")
    print("=" * 60)
    
    generator = VideoGenerator(device='cpu')
    
    prompt = "平静的湖面"
    image_path = "input/lake.jpg"
    
    try:
        result = generator.generate_video(
            prompt=prompt,
            image_path=image_path,
            duration=5.0
        )
        print(f"使用CPU生成视频: {result}")
        print("注意: CPU生成速度较慢，建议使用GPU")
    except Exception as e:
        print(f"生成失败: {e}")


def example_custom_duration():
    """自定义时长示例"""
    print("\n" + "=" * 60)
    print("示例5: 自定义视频时长")
    print("=" * 60)
    
    generator = VideoGenerator(device='cuda')
    
    prompt = "花朵绽放的过程"
    image_path = "input/flower.jpg"
    
    try:
        # 生成10秒视频
        result = generator.generate_video(
            prompt=prompt,
            image_path=image_path,
            duration=10.0
        )
        print(f"生成了10秒视频: {result}")
    except Exception as e:
        print(f"生成失败: {e}")


if __name__ == '__main__':
    print("VideoGenerator 使用示例")
    print("\n注意: 这些示例需要实际的图片文件才能运行")
    print("请将示例中的图片路径替换为实际存在的图片文件\n")
    
    # 运行示例（注释掉需要实际文件的示例）
    # example_basic_usage()
    # example_custom_output()
    # example_specific_model()
    # example_cpu_device()
    # example_custom_duration()
    
    print("\n要运行示例，请:")
    print("1. 准备输入图片并放在 input/ 目录下")
    print("2. 取消注释相应的示例函数调用")
    print("3. 运行此脚本")

