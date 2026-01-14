#!/bin/bash
# 快速启动脚本

# 检查参数
if [ $# -lt 2 ]; then
    echo "用法: ./run.sh <提示词> <图片路径> [输出路径]"
    echo ""
    echo "示例:"
    echo "  ./run.sh \"一只可爱的小猫\" input/cat.jpg"
    echo "  ./run.sh \"美丽的日落\" input/sunset.jpg output/my_video.mp4"
    exit 1
fi

PROMPT="$1"
IMAGE="$2"
OUTPUT="${3:-}"

# 构建命令
CMD="python main.py --prompt \"$PROMPT\" --image \"$IMAGE\""

if [ -n "$OUTPUT" ]; then
    CMD="$CMD --output \"$OUTPUT\""
fi

# 执行命令
eval $CMD

