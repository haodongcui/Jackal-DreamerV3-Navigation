#!/bin/bash
#
# 训练脚本（自动检测通道数和命名）
#
# 用法:
#   ./scripts/train.sh <数据目录> [选项]
#
# 选项:
#   --model-size    模型大小 (12m/25m/50m/100m/200m)，默认 50m
#   --steps         训练步数，默认自动
#   --batch-size    批量大小，默认自动
#   --logdir        输出目录，默认自动生成
#   --resume        从上次中断处继续训练
#
# 示例:
#   ./scripts/train.sh output/data/nav_20260123_rgbd12
#   ./scripts/train.sh output/data/nav_20260123_rgbd12 --model-size 100m
#   ./scripts/train.sh output/data/nav_20260123_rgbd12 --steps 100000
#

set -e

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
NC='\033[0m'

# 项目根目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

# 默认参数
MODEL_SIZE="50m"
STEPS=""
BATCH_SIZE=""
LOGDIR=""
RESUME=""

# 帮助信息
show_help() {
    echo "训练脚本（自动检测通道数和命名）"
    echo ""
    echo "用法: $0 <数据目录> [选项]"
    echo ""
    echo "选项:"
    echo "  --model-size SIZE   模型大小 (12m/25m/50m/100m/200m)，默认 50m"
    echo "  --steps N           训练步数"
    echo "  --batch-size N      批量大小"
    echo "  --logdir DIR        输出目录（默认自动生成）"
    echo "  --resume            从上次中断处继续训练"
    echo "  -h, --help          显示帮助"
    echo ""
    echo "自动检测规则:"
    echo "  数据目录名包含 'rgb3'   → 3 通道"
    echo "  数据目录名包含 'rgbd4'  → 4 通道"
    echo "  数据目录名包含 'rgb9'   → 9 通道"
    echo "  数据目录名包含 'rgbd12' → 12 通道"
    echo "  数据目录名包含 'rgb12'  → 12 通道"
    echo "  数据目录名包含 'rgbd16' → 16 通道"
    echo "  其他                    → 从数据文件自动检测"
    echo ""
    echo "示例:"
    echo "  $0 output/data/nav_20260123_rgbd12"
    echo "  $0 output/data/nav_20260123_rgbd12 --model-size 100m --steps 50000"
    echo ""
}

# 从目录名检测通道数
detect_channels_from_name() {
    local dir_name="$1"
    local base_name=$(basename "$dir_name")
    
    if [[ "$base_name" == *"rgbd16"* ]]; then
        echo "16"
    elif [[ "$base_name" == *"rgbd12"* ]]; then
        echo "12"
    elif [[ "$base_name" == *"rgb12"* ]]; then
        echo "12"
    elif [[ "$base_name" == *"rgb9"* ]]; then
        echo "9"
    elif [[ "$base_name" == *"rgbd4"* ]]; then
        echo "4"
    elif [[ "$base_name" == *"rgb3"* ]]; then
        echo "3"
    else
        echo ""
    fi
}

# 从数据文件检测通道数
detect_channels_from_data() {
    local data_dir="$1"
    
    python3 -c "
import pickle
from pathlib import Path
import sys

data_dir = Path('$data_dir')
pkl_files = list(data_dir.glob('nav_episode_*.pkl'))
if not pkl_files:
    print('3')  # 默认
    sys.exit(0)

with open(pkl_files[0], 'rb') as f:
    ep = pickle.load(f)
    
if 'image' in ep:
    print(ep['image'].shape[-1])
else:
    print('3')
"
}

# 自动生成输出目录名
generate_logdir() {
    local data_dir="$1"
    local model_size="$2"
    local channels="$3"
    
    local base_name=$(basename "$data_dir")
    local date_str=$(date +%Y%m%d)
    
    # 从数据目录名提取方案标识
    local scheme=""
    if [[ "$base_name" == *"rgbd16"* ]]; then
        scheme="rgbd16"
    elif [[ "$base_name" == *"rgbd12"* ]]; then
        scheme="rgbd12"
    elif [[ "$base_name" == *"rgb12"* ]]; then
        scheme="rgb12"
    elif [[ "$base_name" == *"rgb9"* ]]; then
        scheme="rgb9"
    elif [[ "$base_name" == *"rgbd4"* ]]; then
        scheme="rgbd4"
    elif [[ "$base_name" == *"rgb3"* ]]; then
        scheme="rgb3"
    else
        scheme="ch${channels}"
    fi
    
    echo "output/runs/${date_str}_${model_size}_${scheme}"
}

# 解析参数
parse_args() {
    DATA_DIR=""
    
while [[ $# -gt 0 ]]; do
    case $1 in
            --model-size)
                MODEL_SIZE="$2"
            shift 2
            ;;
        --steps)
            STEPS="$2"
            shift 2
            ;;
        --batch-size)
            BATCH_SIZE="$2"
            shift 2
            ;;
        --logdir)
            LOGDIR="$2"
            shift 2
            ;;
            --resume)
                RESUME="true"
                shift
            ;;
            -h|--help)
                show_help
                exit 0
                ;;
            -*)
                echo -e "${RED}错误: 未知选项 $1${NC}"
                show_help
                exit 1
            ;;
        *)
                if [ -z "$DATA_DIR" ]; then
                    DATA_DIR="$1"
                else
                    echo -e "${RED}错误: 多余的参数 $1${NC}"
            exit 1
                fi
                shift
            ;;
    esac
done

    if [ -z "$DATA_DIR" ]; then
        echo -e "${RED}错误: 请指定数据目录${NC}"
        show_help
        exit 1
    fi
}

# 主逻辑
main() {
    parse_args "$@"

# 检查数据目录
if [ ! -d "$DATA_DIR" ]; then
        echo -e "${RED}错误: 数据目录不存在: $DATA_DIR${NC}"
    exit 1
fi

    cd "$PROJECT_ROOT"
    
    # 检测通道数
    CHANNELS=$(detect_channels_from_name "$DATA_DIR")
    if [ -z "$CHANNELS" ]; then
        echo -e "${YELLOW}从目录名无法检测通道数，正在从数据文件检测...${NC}"
        CHANNELS=$(detect_channels_from_data "$DATA_DIR")
    fi
    
    # 自动生成输出目录
if [ -z "$LOGDIR" ]; then
        LOGDIR=$(generate_logdir "$DATA_DIR" "$MODEL_SIZE" "$CHANNELS")
    fi
    
    # 检查是否继续训练
    CHECKPOINT_ARG=""
    if [ "$RESUME" = "true" ] && [ -d "$LOGDIR" ]; then
        CHECKPOINT_ARG="--checkpoint $LOGDIR"
        echo -e "${YELLOW}将从上次训练继续: $LOGDIR${NC}"
fi

    # 显示配置
    echo ""
    echo -e "${GREEN}╔══════════════════════════════════════════════════╗${NC}"
    echo -e "${GREEN}║              DreamerV3 离线训练                  ║${NC}"
    echo -e "${GREEN}╚══════════════════════════════════════════════════╝${NC}"
echo ""
    echo -e "${CYAN}训练配置:${NC}"
    echo "  数据目录:   $DATA_DIR"
    echo "  输出目录:   $LOGDIR"
    echo "  图像通道:   $CHANNELS"
    echo "  模型大小:   $MODEL_SIZE"
    [ -n "$STEPS" ] && echo "  训练步数:   $STEPS"
    [ -n "$BATCH_SIZE" ] && echo "  批量大小:   $BATCH_SIZE"
    [ -n "$CHECKPOINT_ARG" ] && echo "  继续训练:   是"
echo ""

    # 构建训练命令
    CMD="python3 training/train_offline.py"
    CMD="$CMD --data-dir $DATA_DIR"
    CMD="$CMD --logdir $LOGDIR"
    CMD="$CMD --image-channels $CHANNELS"
    CMD="$CMD --model-size $MODEL_SIZE"
    [ -n "$STEPS" ] && CMD="$CMD --steps $STEPS"
    [ -n "$BATCH_SIZE" ] && CMD="$CMD --batch-size $BATCH_SIZE"
    [ -n "$CHECKPOINT_ARG" ] && CMD="$CMD $CHECKPOINT_ARG"
    
    echo -e "${BLUE}执行命令:${NC}"
    echo "  $CMD"
    echo ""
    
    # 确认
    read -p "开始训练? [Y/n] " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]] && [[ ! -z $REPLY ]]; then
        echo "已取消"
        exit 0
    fi

echo ""
    echo -e "${GREEN}开始训练...${NC}"
    echo ""
    
    # 执行训练
    $CMD
}

main "$@"
