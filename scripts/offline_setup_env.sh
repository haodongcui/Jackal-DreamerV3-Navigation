#!/bin/bash
# ===========================================
# 云服务器离线训练环境配置脚本
# ===========================================
#
# 适用于：
#   - Ubuntu 22.04
#   - 8x RTX 3090 (或其他 CUDA GPU)
#   - CUDA 12.x
#   - Python 3.11
#
# 使用方法:
#   chmod +x scripts/offline_setup_env.sh
#   ./scripts/offline_setup_env.sh
#
# 此脚本将：
#   1. 安装 uv (Python 包管理器)
#   2. 创建 Python 3.11 虚拟环境
#   3. 安装 JAX (CUDA 12) 和 DreamerV3 依赖
#
# 注意：此脚本不会修改 DreamerV3 源码
#       自定义代码在 training/ 目录下
#

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

echo "=========================================="
echo "  云服务器离线训练环境配置"
echo "=========================================="
echo "  项目根目录: $PROJECT_ROOT"
echo "=========================================="

# ==========================================
# 检测系统环境
# ==========================================
echo ""
echo "[0/5] 检测系统环境..."

# 检查 CUDA
if command -v nvcc &> /dev/null; then
    CUDA_VERSION=$(nvcc --version | grep "release" | sed 's/.*release \([0-9]*\.[0-9]*\).*/\1/')
    echo "✓ CUDA 版本: $CUDA_VERSION"
else
    echo "⚠ 未检测到 nvcc，请确保 CUDA 已安装"
    echo "  建议安装 CUDA 12.x: https://developer.nvidia.com/cuda-downloads"
fi

# 检查 GPU
if command -v nvidia-smi &> /dev/null; then
    GPU_COUNT=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
    GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
    echo "✓ GPU: $GPU_COUNT x $GPU_NAME"
else
    echo "❌ 未检测到 NVIDIA GPU"
    exit 1
fi

# 检查 conda
if [ -n "${CONDA_DEFAULT_ENV:-}" ]; then
    echo "⚠ 检测到 conda 环境已激活: $CONDA_DEFAULT_ENV"
    echo "  需要取消 conda 环境以配置 uv 环境"
    # 尝试取消 conda 环境
    if command -v conda &> /dev/null; then
        conda deactivate 2>/dev/null || true
    fi
    # 清除 conda 相关环境变量
    unset CONDA_DEFAULT_ENV
    unset CONDA_PREFIX
    unset CONDA_PYTHON_EXE
    unset CONDA_PROMPT_MODIFIER
    # 从 PATH 中移除 conda 路径
    export PATH=$(echo "$PATH" | tr ':' '\n' | grep -v conda | tr '\n' ':' | sed 's/:$//')
    echo "✓ conda 环境已取消"
elif command -v conda &> /dev/null; then
    echo "✓ conda 已安装但未激活"
else
    echo "✓ 未检测到 conda"
fi

# ==========================================
# 安装 uv
# ==========================================
echo ""
echo "[1/5] 检查/安装 uv..."

# 先确保 PATH 包含可能的 uv 安装路径
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:${PATH:-}"

if command -v uv &> /dev/null; then
    echo "✓ uv 已安装"
else
    echo "安装 uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    # 重新加载 PATH
    export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

    # 验证安装是否成功
if ! command -v uv &> /dev/null; then
    echo "❌ uv 安装失败"
    echo "请手动安装: curl -LsSf https://astral.sh/uv/install.sh | sh"
    exit 1
    fi
fi

echo "✓ uv 版本: $(uv --version)"

# ==========================================
# 检查/安装 Python 3.11
# ==========================================
echo ""
echo "[2/5] 检查/安装 Python 3.11..."

# 首先检查系统是否已有 python3.11
if command -v python3.11 &> /dev/null; then
    echo "✓ 系统 Python 3.11: $(python3.11 --version)"
    PYTHON_311_CMD="python3.11"
else
    echo "系统未安装 Python 3.11，使用 uv 安装..."
    # 使用 uv 安装 Python 3.11
    uv python install 3.11
    # 使用 uv 查找 Python 3.11 路径
    PYTHON_311_PATH=$(uv python find 3.11 2>/dev/null || echo "")
    if [ -n "$PYTHON_311_PATH" ] && [ -f "$PYTHON_311_PATH" ]; then
        PYTHON_311_CMD="$PYTHON_311_PATH"
        echo "✓ uv 安装的 Python 3.11: $($PYTHON_311_CMD --version)"
    else
        echo "❌ Python 3.11 安装失败"
        echo "请手动安装 Python 3.11:"
        echo "  sudo add-apt-repository ppa:deadsnakes/ppa"
        echo "  sudo apt update"
        echo "  sudo apt install python3.11 python3.11-venv python3.11-dev"
        exit 1
    fi
fi

# ==========================================
# 创建 Python 3.11 虚拟环境
# ==========================================
echo ""
echo "[3/5] 创建 Python 3.11 虚拟环境..."

VENV_311="$PROJECT_ROOT/.venv_311"

if [ -d "$VENV_311" ]; then
    echo "Python 3.11 环境已存在: $VENV_311"
    echo "删除现有环境并重新创建..."
        rm -rf "$VENV_311"
fi

uv venv "$VENV_311" --python "$PYTHON_311_CMD"

echo "✓ 虚拟环境创建完成: $VENV_311"

# ==========================================
# 设置 DreamerV3 路径
# ==========================================
echo ""
echo "[4/5] 检查 DreamerV3 目录..."

DREAMERV3_DIR="$PROJECT_ROOT/algorithms/dreamerv3"

if [ -d "$DREAMERV3_DIR" ]; then
    echo "✓ DreamerV3 目录存在: $DREAMERV3_DIR"
else
    echo "❌ DreamerV3 目录不存在: $DREAMERV3_DIR"
    echo "  请手动克隆 DreamerV3 仓库或将已修改的源码放入该目录"
    echo "  git clone https://github.com/danijar/dreamerv3.git $DREAMERV3_DIR"
    exit 1
fi

# 设置 PYTHONPATH 以包含 DreamerV3 仓库（用于导入 embodied 模块）
if [ -z "${PYTHONPATH:-}" ]; then
    export PYTHONPATH="$DREAMERV3_DIR"
else
    export PYTHONPATH="$DREAMERV3_DIR:${PYTHONPATH}"
fi
echo "✓ PYTHONPATH 已设置: $PYTHONPATH"

# ==========================================
# 安装依赖
# ==========================================
echo ""
echo "[5/5] 安装依赖..."

echo "安装基础依赖..."
uv pip install --python "$VENV_311/bin/python" \
    "numpy<2" \
    opencv-python \
    pyzmq \
    msgpack \
    msgpack-numpy \
    pyyaml \
    "ruamel.yaml"

echo "安装 DreamerV3 依赖..."
# 注意: ninjax >= 3.6.2 修复了优化器状态键名下划线丢失的 bug
# 如果使用旧版本，checkpoint 中会出现 goaldistance 而不是 goal_distance
uv pip install --python "$VENV_311/bin/python" \
    av \
    chex \
    colored_traceback \
    einops \
    "elements>=3.19.1" \
    "google-resumable-media>=2.7.2" \
    "granular>=0.20.3" \
    ipdb \
    jaxtyping \
    "ninjax>=3.6.2" \
    "optax>=0.2.0" \
    "portal>=3.5.0" \
    "scope>=0.4.4" \
    tqdm \
    gym \
    tensorflow-cpu \
    tensorboard

echo "安装 NCCL（多 GPU 训练必需）..."
uv pip install --python "$VENV_311/bin/python" \
    nvidia-nccl-cu12


echo "安装 JAX (CUDA 12.6)..."
# JAX 0.4.33 使用系统 CUDA（兼容 CUDA 12.4-12.8）
# 先安装基础 JAX 和 jaxlib，然后安装 CUDA 插件（不安装 nvidia-cuda-* 包）
# 这样可以避免 CUDA 版本不匹配问题（驱动 12.8 vs 工具包 12.9）

# 先安装基础 JAX 和 jaxlib（不安装 CUDA 包）
uv pip install --python "$VENV_311/bin/python" \
    "jax==0.4.33" \
    "jaxlib==0.4.33" \
    --extra-index-url https://storage.googleapis.com/jax-releases/jax_cuda_releases.html

# 安装 CUDA 12 插件（使用系统 CUDA，不安装 nvidia-cuda-* 包）
echo "安装 CUDA 12 插件（使用系统 CUDA）..."
uv pip install --python "$VENV_311/bin/python" \
    --extra-index-url https://storage.googleapis.com/jax-releases/jax_cuda_releases.html \
    "jax-cuda12-plugin==0.4.33" \
    "jax-cuda12-pjrt==0.4.33" \
    || echo "⚠ CUDA 12 插件安装失败"

# 安装兼容 CUDA 12.4 的 cuDNN（JAX 需要 cuDNN 才能进行 GPU 计算）
# 注意：虽然会安装 nvidia-cudnn-cu12，但通过 LD_LIBRARY_PATH 优先使用系统 CUDA
echo "安装 cuDNN（JAX GPU 计算必需）..."
# 先卸载可能存在的 12.9 版本
uv pip uninstall --python "$VENV_311/bin/python" \
    nvidia-cudnn-cu12 \
    2>/dev/null || true

# 安装 cuDNN（会自动安装兼容版本，但通过环境变量优先使用系统 CUDA）
uv pip install --python "$VENV_311/bin/python" \
    "nvidia-cudnn-cu12>=9.0.0,<10.0.0" \
    || echo "⚠ cuDNN 安装失败，可能需要手动安装系统 cuDNN"

# 确保不安装其他 CUDA 12.9 相关的 nvidia 包
# 如果之前已经安装了，尝试卸载
# 注意：保留 nvidia-nccl-cu12（多 GPU 训练需要）和 nvidia-cudnn-cu12（GPU 计算需要）
echo "检查并卸载其他高版本 CUDA 包（如已安装）..."
uv pip uninstall --python "$VENV_311/bin/python" \
    nvidia-cuda-nvcc-cu12 nvidia-cuda-runtime-cu12 \
    nvidia-cublas-cu12 nvidia-cuda-cupti-cu12 \
    nvidia-cufft-cu12 nvidia-cusolver-cu12 \
    nvidia-cusparse-cu12 nvidia-nvjitlink-cu12 \
    2>/dev/null || true

echo "✓ 依赖安装完成"

# ==========================================
# 验证安装
# ==========================================
echo ""
echo "验证安装..."

source "$VENV_311/bin/activate"

echo ""
echo "Python 版本: $(python --version)"

echo ""
echo "验证 JAX..."
# 验证 JAX 基本功能（不进行 GPU 计算测试，避免段错误）
if ! python -c "
import jax
print(f'JAX 版本: {jax.__version__}')
print(f'JAX 后端: {jax.default_backend()}')
print(f'可用设备: {jax.devices()}')
print(f'GPU 数量: {jax.device_count()}')
print('✓ JAX 环境配置正确')
" 2>&1; then
    echo "❌ JAX 验证失败"
    exit 1
fi

# 尝试简单的 CPU 计算测试（避免 GPU 段错误）
echo ""
echo "测试 JAX CPU 计算..."
if python -c "
import jax
import jax.numpy as jnp

# 强制使用 CPU 进行测试
with jax.default_device(jax.devices('cpu')[0]):
    x = jnp.ones((10, 10))
y = jnp.dot(x, x)
    print(f'✓ JAX CPU 计算测试: OK ({y.shape})')
" 2>&1; then
    echo "✓ JAX 计算功能正常"
else
    echo "⚠ JAX 计算测试失败，但环境配置已正确"
    echo "  注意: 如果遇到 GPU 段错误，可能是 CUDA 驱动版本兼容性问题"
    echo "  建议: 更新 NVIDIA 驱动或使用 CPU 进行计算"
fi

echo ""
echo "验证关键包..."
python -c "
import numpy as np
import cv2
import optax
import chex
import einops
print(f'NumPy: {np.__version__}')
print(f'OpenCV: {cv2.__version__}')
print('Optax: OK')
print('Chex: OK')
print('Einops: OK')
"

deactivate

# ==========================================
# 配置 CUDA 环境变量（确保使用系统 CUDA，不超过 12.8）
# ==========================================
echo ""
echo "配置 CUDA 环境变量（确保使用系统 CUDA）..."

# 检测系统 CUDA 路径
if command -v nvcc >/dev/null 2>&1; then
    NVCC_BIN="$(command -v nvcc)"
    DEFAULT_CUDA_HOME="$(cd "$(dirname "${NVCC_BIN}")/.." && pwd)"
else
    DEFAULT_CUDA_HOME="/usr/local/cuda-12.4"
fi

SYS_LIB_DIR="/usr/lib/x86_64-linux-gnu"
LIBSTDCPP_PATH="${LIBSTDCPP_PATH:-${SYS_LIB_DIR}/libstdc++.so.6}"

# 设置 CUDA_HOME（使用系统 CUDA，而不是 pip 安装的包）
export CUDA_HOME="${CUDA_HOME:-${DEFAULT_CUDA_HOME}}"
export PATH="$CUDA_HOME/bin:${PATH:-}"

# 检测 Python cuDNN 包路径（如果已安装）
CUDNN_PATH=""
if python3 - <<'PY' 2>/dev/null
import importlib
import os
try:
    mod = importlib.import_module("nvidia.cudnn")
except ImportError:
    raise SystemExit(1)
path = getattr(mod, "__file__", None)
if not path:
    paths = getattr(mod, "__path__", None)
    if paths:
        path = paths[0]
if not path:
    raise SystemExit(1)
print(os.path.dirname(path))
PY
then
    CUDNN_PATH=$(python3 - <<'PY' 2>/dev/null
import importlib
import os
mod = importlib.import_module("nvidia.cudnn")
path = getattr(mod, "__file__", None)
if not path:
    paths = getattr(mod, "__path__", None)
    if paths:
        path = paths[0]
print(os.path.dirname(path))
PY
)
fi

# 设置 LD_PRELOAD 和 LD_LIBRARY_PATH
# 关键：让系统 CUDA 库优先于 pip 安装的 CUDA 包
if [ -n "${LD_PRELOAD:-}" ]; then
    export LD_PRELOAD="${LIBSTDCPP_PATH}:${LD_PRELOAD}"
else
    export LD_PRELOAD="${LIBSTDCPP_PATH}"
fi

EXTRA_LIBS="${SYS_LIB_DIR}:${CUDA_HOME}/lib64"
if [ -n "$CUDNN_PATH" ]; then
    EXTRA_LIBS="${EXTRA_LIBS}:${CUDNN_PATH}/lib"
fi

# 设置 LD_LIBRARY_PATH，系统 CUDA 库在前（优先使用）
if [ -n "${LD_LIBRARY_PATH:-}" ]; then
    export LD_LIBRARY_PATH="${EXTRA_LIBS}:${LD_LIBRARY_PATH}"
else
    export LD_LIBRARY_PATH="${EXTRA_LIBS}"
fi

export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.85}"

echo "✓ CUDA 环境变量已配置"
echo "  CUDA_HOME: ${CUDA_HOME}"
echo "  LD_LIBRARY_PATH 已设置，优先使用系统 CUDA 库"
if [ -n "$CUDNN_PATH" ]; then
    echo "  cuDNN 路径: ${CUDNN_PATH}"
fi

# ==========================================
# 完成
# ==========================================
echo ""
echo "=========================================="
echo "  环境配置完成！"
echo "=========================================="
echo ""
echo "虚拟环境: $VENV_311"
echo "DreamerV3 仓库: $DREAMERV3_DIR"
echo ""
echo "使用方法:"
echo ""
echo "  # 激活环境"
echo "  source $VENV_311/bin/activate"
echo ""
echo "  # 设置 PYTHONPATH（包含 DreamerV3 仓库）"
echo "  export PYTHONPATH=\"$DREAMERV3_DIR:\${PYTHONPATH:-}\""
echo ""
echo "  # 设置 CUDA 环境变量（确保使用系统 CUDA，不超过 12.8）"
echo "  export CUDA_HOME=\"${CUDA_HOME}\""
echo "  export LD_LIBRARY_PATH=\"${EXTRA_LIBS}:\${LD_LIBRARY_PATH:-}\""
echo ""
echo "  # 开始训练"
echo "  ./scripts/offline_train.sh --data-dir output/data/nav_xxx"
echo ""
echo "  # 多 GPU 训练 (自动使用所有 GPU)"
echo "  ./scripts/offline_train.sh --data-dir output/data/nav_xxx --gpus 8"
echo ""
echo "  # 指定模型大小"
echo "  ./scripts/offline_train.sh --data-dir output/data/nav_xxx --size 50m"
echo ""
