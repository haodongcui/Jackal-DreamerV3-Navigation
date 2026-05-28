#!/bin/bash
# ===========================================
# 环境设置脚本
# ===========================================
#
# 使用 uv 创建两个隔离的 Python 虚拟环境：
#   1. .venv_310 (Python 3.10) - ROS2、YOLO、数据收集
#   2. .venv_311 (Python 3.11) - JAX、DreamerV3 训练和推理
#
# 需要先单独下载 torch, 以及单独编译 jax
#

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

echo "=========================================="
echo "  环境设置 (使用 uv)"
echo "=========================================="
echo "  项目根目录: $PROJECT_ROOT"
echo "=========================================="

# 检查 uv 是否安装
if ! command -v uv &> /dev/null; then
    echo "❌ uv 未安装"
    echo "请先安装 uv: curl -LsSf https://astral.sh/uv/install.sh | sh"
    exit 1
fi

echo "✓ uv 版本: $(uv --version)"

# ==========================================
# Python 3.10 环境 (ROS2 + YOLO)
# ==========================================
echo ""
echo "[1/3] 设置 Python 3.10 环境 (ROS2 + YOLO)..."

VENV_310="$PROJECT_ROOT/.venv_310"

if [ -d "$VENV_310" ]; then
    echo "Python 3.10 环境已存在: $VENV_310"
else
    echo "使用 uv 创建 Python 3.10 虚拟环境..."
    uv venv "$VENV_310" --python 3.10 --system-site-packages
fi

# PyTorch: 使用系统预装的 GPU 版本（通过 --system-site-packages 访问）
# 如果需要独立安装，可以下载 wheel 到 ~/wheels/ 目录：
#   torch: https://github.com/ultralytics/assets/releases/download/v0.0.0/torch-2.5.0a0+872d972e41.nv24.08-cp310-cp310-linux_aarch64.whl
#   torchvision: https://github.com/ultralytics/assets/releases/download/v0.0.0/torchvision-0.20.0a0+afc54f7-cp310-cp310-linux_aarch64.whl

# echo "下载 GPU 版 PyTorch wheel 文件"
# TORCH_WHEEL="https://github.com/ultralytics/assets/releases/download/v0.0.0/torch-2.5.0a0+872d972e41.nv24.08-cp310-cp310-linux_aarch64.whl"
# TORCHVISION_WHEEL="https://github.com/ultralytics/assets/releases/download/v0.0.0/torchvision-0.20.0a0+afc54f7-cp310-cp310-linux_aarch64.whl"
# uv pip install --python "$VENV_310/bin/python" "$TORCH_WHEEL" "$TORCHVISION_WHEEL"

# 检查是否有本地 wheel 文件
WHEELS_DIR="$HOME/wheels"
if [ -f "$WHEELS_DIR/torch-2.5"*.whl ] && [ -f "$WHEELS_DIR/torchvision-0.20"*.whl ]; then
    echo "从本地 wheel 安装 GPU 版 PyTorch..."
    uv pip install --native-tls --python "$VENV_310/bin/python" "$WHEELS_DIR"/torch-2.5*.whl "$WHEELS_DIR"/torchvision-0.20*.whl
else
    echo "使用系统预装的 GPU 版 PyTorch (--system-site-packages)..."
fi

echo "安装其他依赖..."
uv pip install --native-tls --python "$VENV_310/bin/python" \
    "numpy<2" \
    opencv-python \
    pyzmq \
    msgpack \
    msgpack-numpy \
    pyyaml \
    ultralytics

# 确保使用 GPU 版 torch（ultralytics 可能安装 CPU 版覆盖）
TORCH_VERSION=$("$VENV_310/bin/python" -c "import torch; print(torch.__version__)" 2>/dev/null)
if [[ "$TORCH_VERSION" != *"nv24"* ]]; then
    echo "检测到 CPU 版 torch，删除并使用系统 GPU 版..."
    rm -rf "$VENV_310/lib/python3.10/site-packages/torch"*
    rm -rf "$VENV_310/lib/python3.10/site-packages/torchvision"*
fi

echo "验证 PyTorch CUDA..."
"$VENV_310/bin/python" -c "import torch; print(f'PyTorch {torch.__version__}, CUDA: {torch.cuda.is_available()}')"

echo "✓ Python 3.10 环境设置完成"

# ==========================================
# Python 3.11 环境 (JAX + DreamerV3)
# ==========================================
echo ""
echo "[2/3] 设置 Python 3.11 环境 (JAX + DreamerV3)..."

VENV_311="$PROJECT_ROOT/.venv_311"

if [ -d "$VENV_311" ]; then
    echo "Python 3.11 环境已存在: $VENV_311"
else
    echo "使用 uv 创建 Python 3.11 虚拟环境..."
    uv venv "$VENV_311" --python 3.11
fi

echo "安装基础依赖..."
uv pip install --native-tls --python "$VENV_311/bin/python" \
    opencv-python \
    pyzmq \
    msgpack \
    msgpack-numpy \
    pyyaml \
    "ruamel.yaml"

echo "安装 JAX (Jetson wheel)..."
# 1. 先安装本地编译的 jaxlib 和 CUDA 插件（--no-deps 避免拉取依赖）
uv pip install --python "$VENV_311/bin/python" --no-deps ~/wheels/jaxlib*.whl
uv pip install --python "$VENV_311/bin/python" --no-deps ~/wheels/jax_cuda12_*.whl

# 2. 从本地源码安装 jax 0.4.33
echo "从本地源码安装 jax 0.4.33..."
# 先确保有构建工具
uv pip install --native-tls --python "$VENV_311/bin/python" setuptools wheel
# 使用 --no-build-isolation 跳过构建依赖解析，直接用已安装的 setuptools
uv pip install --native-tls --python "$VENV_311/bin/python" --no-deps --no-build-isolation ~/jax_src/jax

# 3. 安装 jax 的依赖（排除 jaxlib，因为已经安装了本地版本）
uv pip install --native-tls --python "$VENV_311/bin/python" \
    scipy ml-dtypes numpy opt-einsum

echo "安装 DreamerV3 依赖..."
uv pip install --native-tls --python "$VENV_311/bin/python" \
    av \
    chex \
    colored_traceback \
    einops \
    "elements>=3.19.1" \
    "google-resumable-media>=2.7.2" \
    "granular>=0.20.3" \
    ipdb \
    jaxtyping \
    "ninjax>=3.5.1" \
    optax \
    "portal>=3.5.0" \
    "scope>=0.4.4" \
    tqdm \
    gym

# 4. 重新安装本地 JAX（因为上面的依赖可能会升级 jax/jaxlib）
echo "重新安装本地 JAX (防止被依赖升级覆盖)..."
uv pip install --python "$VENV_311/bin/python" --no-deps --reinstall ~/wheels/jaxlib*.whl
uv pip install --python "$VENV_311/bin/python" --no-deps --reinstall ~/wheels/jax_cuda12_*.whl
uv pip install --native-tls --python "$VENV_311/bin/python" --no-deps --no-build-isolation --reinstall ~/jax_src/jax

# 验证 JAX 版本
echo "验证 JAX 安装..."
"$VENV_311/bin/python" -c "
import jax
print(f'JAX 版本: {jax.__version__}')
print(f'后端: {jax.default_backend()}')
print(f'设备: {jax.devices()}')
"

echo "✓ Python 3.11 环境设置完成"

# ==========================================
# 构建 ROS2 工作空间
# ==========================================
echo ""
echo "[3/3] 构建 ROS2 工作空间..."

source /opt/ros/humble/setup.bash

cd "$PROJECT_ROOT/colcon_ws"

# 只构建我们的功能包
colcon build --symlink-install

echo "✓ ROS2 工作空间构建完成"

# ==========================================
# 完成
# ==========================================
echo ""
echo "=========================================="
echo "  环境设置完成！"
echo "=========================================="
echo ""
echo "虚拟环境:"
echo "  - Python 3.10 (ROS2): $VENV_310"
echo "  - Python 3.11 (JAX):  $VENV_311"
echo ""
echo "使用方法:"
echo ""
echo "  # 数据收集（键盘控制）"
echo "  ./scripts/launch_collect.sh --episodes 20"
echo ""
echo "  # 模型部署"
echo "  ./scripts/launch_deploy.sh --checkpoint PATH"
echo ""
echo "  # 离线训练（JAX 环境）"
echo "  source .venv_311/bin/activate"
echo "  python train.py --data-dir output/data/navigation"
echo ""
