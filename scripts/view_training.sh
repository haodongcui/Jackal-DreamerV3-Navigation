#!/bin/bash
# ===========================================
# 训练可视化脚本
# ===========================================
#
# 使用方法:
#   ./scripts/view_training.sh                    # 查看所有训练运行
#   ./scripts/view_training.sh nav_20260122_xxx   # 查看指定运行
#
# 功能:
#   1. 检测并禁用 conda 环境
#   2. 激活 uv 的 .venv_311 虚拟环境
#   3. 启动 TensorBoard 可视化
#

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
VENV_311="$PROJECT_ROOT/.venv_311"

# ===========================================
# 检测并禁用 conda
# ===========================================
if [ -n "${CONDA_DEFAULT_ENV:-}" ]; then
    echo "⚠ 检测到 conda 环境: $CONDA_DEFAULT_ENV"
    echo "  正在禁用 conda..."
    
    # 尝试 deactivate
    if command -v conda &> /dev/null; then
        conda deactivate 2>/dev/null || true
    fi
    
    # 清除 conda 相关环境变量
    unset CONDA_DEFAULT_ENV
    unset CONDA_PREFIX
    unset CONDA_PYTHON_EXE
    unset CONDA_PROMPT_MODIFIER
    
    # 从 PATH 中移除 conda 路径
    export PATH=$(echo "$PATH" | tr ':' '\n' | grep -v conda | grep -v anaconda | grep -v miniconda | tr '\n' ':' | sed 's/:$//')
    
    echo "✓ conda 已禁用"
fi

# ===========================================
# 激活 uv 虚拟环境
# ===========================================
if [ ! -d "$VENV_311" ]; then
    echo "❌ 虚拟环境不存在: $VENV_311"
    echo "  请先运行: ./scripts/offline_setup_env.sh"
    exit 1
fi

echo "激活虚拟环境: $VENV_311"
source "$VENV_311/bin/activate"
echo "✓ Python: $(python --version)"

# ===========================================
# 检查 TensorBoard
# ===========================================
if ! python -c "import tensorboard" 2>/dev/null; then
    echo "⚠ TensorBoard 未安装，正在安装..."
    pip install tensorboard tensorflow-cpu
fi

# ===========================================
# 确定 logdir
# ===========================================
RUNS_DIR="$PROJECT_ROOT/output/runs"

if [ -n "$1" ]; then
    # 用户指定了运行名称
    if [ -d "$RUNS_DIR/$1" ]; then
        LOGDIR="$RUNS_DIR/$1"
    elif [ -d "$1" ]; then
        LOGDIR="$1"
    else
        echo "❌ 找不到运行目录: $1"
        echo "  可用的运行:"
        ls -1 "$RUNS_DIR" | tail -10
        exit 1
    fi
else
    # 查看所有运行
    LOGDIR="$RUNS_DIR"
fi

# ===========================================
# 列出可用的训练运行
# ===========================================
echo ""
echo "=========================================="
echo "  可用的训练运行"
echo "=========================================="
if [ -d "$RUNS_DIR" ]; then
    ls -lt "$RUNS_DIR" | head -15
else
    echo "  (暂无训练运行)"
fi
echo "=========================================="

# ===========================================
# 启动 TensorBoard
# ===========================================
echo ""
echo "启动 TensorBoard..."
echo "  日志目录: $LOGDIR"
echo "  访问地址: http://localhost:6006"
echo ""
echo "按 Ctrl+C 停止"
echo ""

tensorboard --logdir "$LOGDIR" --bind_all
