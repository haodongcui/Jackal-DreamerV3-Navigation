#!/bin/bash
#
# 数据预处理脚本
#
# 在离线训练之前运行，用于：
#   1. 验证数据完整性
#   2. 合成 RGBD 图像 (RGB + Depth → 4通道)
#   3. 生成精简训练数据（可选）
#
# 使用方法:
#   ./scripts/preprocess_data.sh --data-dir <数据目录>
#   ./scripts/preprocess_data.sh --data-dir output/data/xxx --output output/data/xxx_slim
#
# 选项:
#   --data-dir DIR    数据目录 (必需)
#   --output DIR      输出目录（指定后生成精简训练数据）
#   --check-only      只检查数据，不修改文件
#   --force           强制重新生成（即使已存在）
#   --keep-optional   精简模式下保留可选字段
#   -h, --help        显示帮助信息
#

set -e

# 获取项目根目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

# 默认参数
DATA_DIR=""
OUTPUT_DIR=""
CHECK_ONLY=false
FORCE=false
KEEP_OPTIONAL=false

# 解析参数
while [[ $# -gt 0 ]]; do
    case $1 in
        --data-dir)
            DATA_DIR="$2"
            shift 2
            ;;
        --output|-o)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --check-only)
            CHECK_ONLY=true
            shift
            ;;
        --force)
            FORCE=true
            shift
            ;;
        --keep-optional)
            KEEP_OPTIONAL=true
            shift
            ;;
        -h|--help)
            head -24 "$0" | tail -20
            exit 0
            ;;
        *)
            echo "未知参数: $1"
            echo "使用 --help 查看帮助"
            exit 1
            ;;
    esac
done

# 检查必需参数
if [ -z "$DATA_DIR" ]; then
    echo "错误: 必须指定 --data-dir"
    echo ""
    echo "使用方法:"
    echo "  ./scripts/preprocess_data.sh --data-dir <数据目录>"
    echo ""
    echo "示例:"
    echo "  ./scripts/preprocess_data.sh --data-dir output/data/multi_20260125_v9_enhanced"
    exit 1
fi

# 转换为绝对路径
if [[ ! "$DATA_DIR" = /* ]]; then
    DATA_DIR="$PROJECT_ROOT/$DATA_DIR"
fi

# 检查数据目录是否存在
if [ ! -d "$DATA_DIR" ]; then
    echo "错误: 数据目录不存在: $DATA_DIR"
    exit 1
fi

# 激活虚拟环境
cd "$PROJECT_ROOT"
if [ -f ".venv_311/bin/activate" ]; then
    source .venv_311/bin/activate
elif [ -f ".venv/bin/activate" ]; then
    source .venv/bin/activate
fi

# 构建 Python 参数
PYTHON_ARGS="$DATA_DIR"
[ -n "$OUTPUT_DIR" ] && PYTHON_ARGS="$PYTHON_ARGS --output $OUTPUT_DIR"
[ "$CHECK_ONLY" = true ] && PYTHON_ARGS="$PYTHON_ARGS --check-only"
[ "$FORCE" = true ] && PYTHON_ARGS="$PYTHON_ARGS --force"
[ "$KEEP_OPTIONAL" = true ] && PYTHON_ARGS="$PYTHON_ARGS --keep-optional"

# 运行预处理脚本
python training/preprocess_data.py $PYTHON_ARGS
