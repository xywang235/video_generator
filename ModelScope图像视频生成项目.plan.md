# ModelScope图像到视频生成项目实现计划

## 项目概述

创建一个Python项目，使用 transformers AutoModel 加载本地图像到视频生成模型，根据用户输入的提示词和一张图片生成5秒的视频，并以MP4格式保存到本地。

## 技术选型

- **模型**: 使用本地已下载的 Image-to-Video 模型（默认路径：`/data/oceanus_share/llm_model/damo/Image-to-Video`）
- **框架**: transformers AutoModel（避免 ModelScope Pipeline 的 LargeList 导入错误）
- **输出格式**: MP4视频文件，5秒时长
- **Python版本**: 3.7+

## 项目结构

```
video_generation/
├── requirements.txt          # 依赖包列表
├── main.py                  # 主程序入口
├── video_generator.py       # 视频生成核心模块（使用 AutoModel）
├── utils/
│   ├── __init__.py
│   ├── image_processor.py   # 图片预处理工具
│   └── video_utils.py       # 视频后处理工具
├── input/                   # 输入图片目录
├── output/                  # 输出视频目录
└── examples/                # 示例脚本
    └── example_usage.py
```

## 实现步骤

### 1. 项目初始化

- 创建项目目录结构
- 创建 `requirements.txt`，包含以下依赖：
  - `transformers` - Hugging Face transformers 库（用于 AutoModel）
  - `torch` - PyTorch 深度学习框架
  - `torchvision` - PyTorch 视觉工具
  - `opencv-python` - 视频处理
  - `pillow` - 图像处理
  - `numpy` - 数值计算
  - `accelerate` - 模型加速
  - `huggingface-hub` - Hugging Face Hub 支持

### 2. 核心功能实现 (`video_generator.py`)

- 实现 `VideoGenerator` 类，包含：
  - `__init__(model_path, device)`: 初始化 transformers AutoModel
    - 使用 `AutoModel.from_pretrained()` 加载本地模型
    - 尝试加载 `AutoProcessor`、`AutoImageProcessor`、`AutoTokenizer`
    - 处理模型加载和设备配置
  - `generate_video(prompt, image_path, output_path, duration=5, fps=None)`: 
    - 接收提示词、图片路径、输出路径和时长参数
    - 预处理输入（图片和文本）
    - 调用模型进行推理
    - 将输出 tensor 转换为视频文件
    - 确保输出视频为指定时长
    - 保存为MP4格式
  - `_load_model()`: 加载模型和处理器

### 3. 图片预处理模块 (`utils/image_processor.py`)

- `validate_image()`: 验证图片格式和文件是否存在
- `preprocess_image()`: 图片预处理（尺寸调整、格式转换等）
- `load_image()`: 加载图片文件

### 4. 视频处理模块 (`utils/video_utils.py`)

- `ensure_duration()`: 确保视频时长为指定时长（截取或循环）
- `convert_to_mp4()`: 转换为MP4格式
- `get_video_info()`: 获取视频信息（时长、帧率、分辨率等）

### 5. 主程序 (`main.py`)

- 命令行参数解析：
  - `--prompt`: 提示词（必需）
  - `--image`: 图片路径（必需）
  - `--output`: 输出视频路径（可选，默认 `output/video_YYYYMMDD_HHMMSS.mp4`）
  - `--duration`: 视频时长（默认5秒）
  - `--fps`: 输出视频帧率（可选）
  - `--model-path`: 本地模型路径（可选，默认使用 `/data/oceanus_share/llm_model/damo/Image-to-Video`）
  - `--device`: 使用的设备（cuda 或 cpu，默认 cuda）
- 调用 `VideoGenerator` 生成视频
- 错误处理和日志输出

### 6. 示例脚本 (`examples/example_usage.py`)

- 提供简单的使用示例
- 演示如何调用API

## 关键技术点

1. **transformers AutoModel 加载本地模型**
   ```python
   from transformers import AutoModel, AutoProcessor, AutoImageProcessor, AutoTokenizer
   
   # 加载模型
   model = AutoModel.from_pretrained(
       model_path,
       trust_remote_code=True,
       torch_dtype=torch.float16 if device == 'cuda' else torch.float32
   ).to(device)
   
   # 尝试加载处理器
   processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
   image_processor = AutoImageProcessor.from_pretrained(model_path, trust_remote_code=True)
   tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
   ```

2. **视频生成流程**
   - 预处理输入（图片和文本）
   - 模型推理：`outputs = model(**inputs)`
   - 提取视频 tensor（支持多种输出格式）
   - 转换为 numpy 数组并调整维度
   - 归一化到 [0, 255] 范围
   - 使用 OpenCV 保存为视频文件
   - 确保时长为指定时长

3. **视频时长控制**
   - 如果生成的视频超过目标时长，截取前 N 秒
   - 如果少于目标时长，循环播放直到达到目标时长
   - 使用 `ensure_duration()` 函数处理

4. **错误处理**
   - 图片格式验证
   - 模型路径验证
   - 模型加载失败处理
   - 视频生成失败处理
   - 临时文件清理

5. **导入兼容性**
   - 支持模块导入（`python -m video_generation.main`）
   - 支持直接导入（`from video_generator import VideoGenerator`）
   - 自动处理路径问题

## 文件清单

已创建的文件：

- `video_generation/main.py` - 主程序
- `video_generation/video_generator.py` - 核心生成器（使用 AutoModel）
- `video_generation/utils/__init__.py` - 工具包初始化
- `video_generation/utils/image_processor.py` - 图片处理
- `video_generation/utils/video_utils.py` - 视频处理
- `video_generation/examples/example_usage.py` - 使用示例
- `video_generation/requirements.txt` - 依赖列表
- `video_generation/__init__.py` - 包初始化文件

## 注意事项

1. **硬件要求**: 需要GPU（建议16GB+显存）才能流畅运行
2. **模型路径**: 默认使用 `/data/oceanus_share/llm_model/damo/Image-to-Video`，可通过 `--model-path` 参数指定
3. **视频时长**: 确保生成的视频精确为指定时长（默认5秒）
4. **文件路径**: 使用绝对路径或相对路径处理，确保跨平台兼容
5. **错误处理**: 完善的异常处理机制，提供清晰的错误信息
6. **依赖管理**: 已移除 ModelScope 相关依赖，避免 LargeList 导入错误

## 技术变更说明

### 从 ModelScope Pipeline 迁移到 transformers AutoModel

**原因**:
- ModelScope Pipeline 依赖 `datasets` 库，存在 `LargeList` 导入错误
- 版本兼容性问题（datasets、pyarrow、numpy 版本冲突）
- transformers AutoModel 更灵活，可以直接加载本地模型

**优势**:
- 避免依赖冲突
- 更细粒度的控制
- 更好的错误处理
- 更简洁的依赖列表

## 使用示例

```bash
# 使用默认模型路径
python -m video_generation.main --prompt "一只可爱的小猫在玩耍" --image input/cat.jpg

# 指定模型路径和输出路径
python -m video_generation.main \
    --prompt "美丽的日落" \
    --image input/sunset.png \
    --output output/my_video.mp4 \
    --model-path /path/to/model

# 使用 CPU 设备
python -m video_generation.main \
    --prompt "城市夜景" \
    --image input/city.jpg \
    --duration 5 \
    --device cpu
```

## 测试计划

1. 单元测试：测试各个工具函数
2. 集成测试：测试完整的视频生成流程
3. 边界测试：测试各种异常情况（无效图片、超长提示词等）

### To-dos

- [x] 创建项目目录结构和基础文件（__init__.py 等）
- [x] 创建 requirements.txt，包含所有必要的依赖包（移除 ModelScope 相关依赖）
- [x] 实现 video_generator.py 核心模块，使用 transformers AutoModel 加载模型
- [x] 实现 utils/image_processor.py，处理图片验证和预处理
- [x] 实现 utils/video_utils.py，处理视频时长控制和格式转换
- [x] 实现 main.py 主程序，包含命令行参数解析和主流程
- [x] 创建 examples/example_usage.py 示例脚本
- [x] 优化导入逻辑，支持多种运行方式
- [x] 删除冗余代码和文档

