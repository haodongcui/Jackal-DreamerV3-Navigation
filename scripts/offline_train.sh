#!/bin/bash
# ===========================================
# 云服务器离线训练脚本 (多 GPU 支持)
# ===========================================
#
# 数据目录结构:
#   output/
#   ├── raw/          # 原始收集数据 (数据收集产生)
#   ├── selected/     # 筛选后数据 (data_manager.py select)
#   ├── datasets/     # 合并后训练数据集 (data_manager.py merge) ← 推荐用于训练
#   ├── runs/         # 训练输出
#   └── deploy/       # 部署模型
#
# 使用方法:
#   ./scripts/offline_train.sh --data-dir output/datasets/<数据集名> [选项]
#
# 例如:
#   ./scripts/offline_train.sh --data-dir output/datasets/a01_indoor_v1 --steps 2000000
#
# 选项:
#   --data-dir DIR      数据目录 (必需, 支持: datasets/, raw/, data/ 等)
#   --steps N           训练步数 (默认: 2000000)
#   --gpus N            使用的 GPU 数量或 ID 列表 (默认: 8)
#   --size SIZE         模型大小: 12m/25m/50m/100m/200m (默认: 50m)
#   --no-rgbd           禁用 RGBD 融合（默认启用 RGBD）
#   --save-every-steps N 每隔多少步保存一次checkpoint (默认: 500000)
#   --config NAME       配置名称: jackal/jackal_multigpu/jackal_smalldata/jackal_debug (默认: 自动选择)
#   --batch-size N      批量大小 (默认: 自动根据配置)
#   --batch-length N    序列长度 (默认: 64)
#   --logdir DIR        日志目录 (默认: 自动生成)
#   --checkpoint PATH   从 checkpoint 继续训练
#   --name NAME         自定义训练名称 (用于输出目录命名)
#   --debug             调试模式 (等同于 --config jackal_debug)
#
# 示例:
#   # 使用合并数据集训练 (推荐)
#   ./scripts/offline_train.sh --data-dir output/data/a0123_v1
#
#   # 自定义名称 (输出: run_0131_a01_test_200w)
#   ./scripts/offline_train.sh --data-dir output/data/collect_20260130_143000_a01 --name a01_test
#
#   # 指定步数
#   ./scripts/offline_train.sh --data-dir output/data/a0123_v1 --steps 500000
#
#   # 使用 4 卡
#   ./scripts/offline_train.sh --data-dir output/datasets/a01_indoor_v1 --gpus 4
#
#   # 继续训练
#   ./scripts/offline_train.sh --data-dir output/datasets/a01_indoor_v1 --checkpoint output/runs/xxx/ckpt
#

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

# 自动生成时间戳
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")

# 默认参数
DATA_DIR=""
CONFIG_NAME=""
STEPS="2000000"                # 默认 200 万步
SAVE_EVERY_STEPS="500000"
BATCH_SIZE=""
BATCH_LENGTH=""
GPUS="8"                       # 默认 8 卡
MODEL_SIZE="50m"               # 默认 50m 模型
LOGDIR=""
CHECKPOINT=""
RUN_NAME=""                    # 自定义运行名称
DEBUG=false
USE_RGBD=true                  # 默认使用 RGBD 融合
USE_VELOCITY=false             # 默认不使用速度输入
USE_OBSTACLE=false             # 默认不使用障碍物距离向量

# 解析参数
while [[ $# -gt 0 ]]; do
    case $1 in
        --data-dir)
            DATA_DIR="$2"
            shift 2
            ;;
        --config)
            CONFIG_NAME="$2"
            shift 2
            ;;
        --steps)
            STEPS="$2"
            shift 2
            ;;
        --save-every-steps)
            SAVE_EVERY_STEPS="$2"
            shift 2
            ;;
        --batch-size)
            BATCH_SIZE="$2"
            shift 2
            ;;
        --batch-length)
            BATCH_LENGTH="$2"
            shift 2
            ;;
        --gpus)
            GPUS="$2"
            shift 2
            ;;
        --size)
            MODEL_SIZE="$2"
            shift 2
            ;;
        --logdir)
            LOGDIR="$2"
            shift 2
            ;;
        --checkpoint)
            CHECKPOINT="$2"
            shift 2
            ;;
        --name)
            RUN_NAME="$2"
            shift 2
            ;;
        --debug)
            DEBUG=true
            CONFIG_NAME="jackal_debug"
            shift
            ;;
        --use-rgbd)
            USE_RGBD=true
            shift
            ;;
        --no-rgbd)
            USE_RGBD=false
            shift
            ;;
        --use-velocity)
            USE_VELOCITY=true
            shift
            ;;
        --use-obstacle)
            USE_OBSTACLE=true
            shift
            ;;
        -h|--help)
            head -35 "$0" | tail -30
            exit 0
            ;;
        *)
            echo "未知参数: $1"
            echo "使用 --help 查看帮助"
            exit 1
            ;;
    esac
done

# 如果没有指定 LOGDIR，自动生成训练输出目录
# 格式：run_{日期}_{名称}_{步数}[_{模型大小}]
if [ -z "$LOGDIR" ]; then
    # 日期简写 (MMDD)
    DATE_SHORT=$(date +"%m%d")
    
    # 使用自定义名称或数据集名称
    if [ -n "$RUN_NAME" ]; then
        NAME_PART="$RUN_NAME"
    else
        NAME_PART=$(basename "$DATA_DIR")
    fi
    
    # 格式化步数（1000->1k, 10000->1w, 1000000->100w）
    format_steps() {
        local steps=$1
        if [ "$steps" -ge 10000 ]; then
            echo "$((steps / 10000))w"
        elif [ "$steps" -ge 1000 ]; then
            echo "$((steps / 1000))k"
        else
            echo "$steps"
        fi
    }
    STEPS_STR=$(format_steps "$STEPS")
    
    # 可选后缀：模型大小（非默认时）、速度输入、障碍物输入
    SUFFIX=""
    [ "$MODEL_SIZE" != "50m" ] && SUFFIX="${SUFFIX}_${MODEL_SIZE}"
    [ "$USE_VELOCITY" = true ] && SUFFIX="${SUFFIX}_vel"
    [ "$USE_OBSTACLE" = true ] && SUFFIX="${SUFFIX}_obs"
    
    # 生成目录名：run_日期_名称_步数[_模型大小][_vel]
    # 提取checkpoint时会添加 _selected 后缀
    LOGDIR="$PROJECT_ROOT/output/runs/run_${DATE_SHORT}_${NAME_PART}_${STEPS_STR}${SUFFIX}"
fi

# 创建训练输出目录和日志文件
mkdir -p "$LOGDIR"
LOG_FILE="$LOGDIR/terminal.log"

# 设置日志输出：同时输出到终端和日志文件
exec > >(tee -a "$LOG_FILE") 2>&1

echo "=========================================="
echo "  日志文件: $LOG_FILE"
echo "=========================================="

# 检查必需参数
if [ -z "$DATA_DIR" ]; then
    echo "❌ 请指定数据目录: --data-dir DIR"
    echo "使用 --help 查看帮助"
    exit 1
fi

# 转换为绝对路径
if [[ "$DATA_DIR" != /* ]]; then
    DATA_DIR="$PROJECT_ROOT/$DATA_DIR"
fi

# 检查数据目录
if [ ! -d "$DATA_DIR" ]; then
    echo "❌ 数据目录不存在: $DATA_DIR"
    exit 1
fi

# 检查是否有数据文件
DATA_FILES=$(find "$DATA_DIR" -name "*.pkl" 2>/dev/null | wc -l)
if [ "$DATA_FILES" -eq 0 ]; then
    echo "❌ 数据目录中没有 .pkl 文件"
    exit 1
fi

echo "=========================================="
echo "  DreamerV3 离线训练 (云服务器)"
echo "=========================================="
echo "  数据目录: $DATA_DIR"
echo "  数据文件: $DATA_FILES 个"
echo "  训练步数: $STEPS"
echo "  GPU 数量: $GPUS"
echo "  模型大小: $MODEL_SIZE"
if [ "$USE_RGBD" = true ]; then
    echo "  输入模式: RGBD (4 通道)"
else
    echo "  输入模式: RGB (3 通道)"
fi
if [ "$USE_VELOCITY" = true ]; then
    echo "  速度输入: 启用"
fi
if [ "$USE_OBSTACLE" = true ]; then
    echo "  障碍物输入: 启用 (左/中/右)"
fi
echo "  保存间隔: 每 ${SAVE_EVERY_STEPS} 步"
[ -n "$CONFIG_NAME" ] && echo "  配置: $CONFIG_NAME"
[ -n "$BATCH_SIZE" ] && echo "  批量大小: $BATCH_SIZE"
[ -n "$CHECKPOINT" ] && echo "  继续训练: $CHECKPOINT"
[ "$DEBUG" = true ] && echo "  调试模式: 启用"
echo "=========================================="

# 激活虚拟环境
VENV_311="$PROJECT_ROOT/.venv_311"

if [ ! -f "$VENV_311/bin/activate" ]; then
    echo "❌ 虚拟环境不存在: $VENV_311"
    echo "请先运行: ./scripts/offline_setup_env.sh"
    exit 1
fi

source "$VENV_311/bin/activate"
echo "✓ 环境已激活: $(python --version)"

# 设置 CUDA 环境变量（确保使用系统 CUDA，不超过 12.8）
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
if python3 -c "import nvidia.cudnn" 2>/dev/null; then
    CUDNN_PATH=$(python3 -c "
import nvidia.cudnn as cudnn
import os
path = getattr(cudnn, '__file__', None)
if path:
print(os.path.dirname(path))
else:
    # 尝试从 __path__ 获取
    paths = getattr(cudnn, '__path__', None)
    if paths:
        print(paths[0])
" 2>/dev/null) || true
    if [ -n "$CUDNN_PATH" ]; then
        echo "✓ cuDNN 库已找到: ${CUDNN_PATH}"
    fi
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

# 检测 NCCL 库路径（多 GPU 训练必需）
NCCL_PATH=""
if python3 -c "import nvidia.nccl" 2>/dev/null; then
    NCCL_PATH=$(python3 -c "
import nvidia.nccl as nccl
import os
path = getattr(nccl, '__file__', None)
if path:
    print(os.path.dirname(path))
else:
    paths = getattr(nccl, '__path__', None)
    if paths:
        print(paths[0])
" 2>/dev/null) || true
    if [ -n "$NCCL_PATH" ]; then
        EXTRA_LIBS="${EXTRA_LIBS}:${NCCL_PATH}/lib"
        echo "✓ NCCL 库已找到: ${NCCL_PATH}"
    fi
fi

# 设置 LD_LIBRARY_PATH，系统 CUDA 库在前（优先使用）
if [ -n "${LD_LIBRARY_PATH:-}" ]; then
    export LD_LIBRARY_PATH="${EXTRA_LIBS}:${LD_LIBRARY_PATH}"
else
    export LD_LIBRARY_PATH="${EXTRA_LIBS}"
fi

# 设置环境变量
# 减少 JAX 显存占用，留出空间给 NCCL 多卡通信
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.8
export PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/algorithms/dreamerv3:$PYTHONPATH"

# 禁用 CUDA Graph 以避免多 GPU 训练时的显存不足问题
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_enable_command_buffer="

echo "✓ CUDA 环境已配置: CUDA_HOME=${CUDA_HOME}"

# 设置 GPU 可见性
# 如果外部已设置 CUDA_VISIBLE_DEVICES，优先使用外部设置
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ] && [ -z "$GPUS" ]; then
    # 外部已设置，不覆盖
    GPU_LIST="$CUDA_VISIBLE_DEVICES"
    echo "✓ 使用外部 CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
elif [ -n "$GPUS" ]; then
    # 判断是单个 GPU ID (0) 还是 GPU 数量 (>1)
    if [[ "$GPUS" =~ ^[0-9]+$ ]]; then
        if [ "$GPUS" -eq 0 ]; then
            # --gpus 0 表示使用 GPU 0
            export CUDA_VISIBLE_DEVICES="0"
            GPU_LIST="0"
        elif [ "$GPUS" -eq 1 ]; then
            # --gpus 1 表示使用 1 个 GPU (GPU 0)
            export CUDA_VISIBLE_DEVICES="0"
            GPU_LIST="0"
        else
            # --gpus N (N>1) 表示使用 N 个 GPU
            # 如果外部已设置 CUDA_VISIBLE_DEVICES，基于外部设置选取
            if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
                # 外部已设置，取前 N 个
                GPU_LIST=$(echo "$CUDA_VISIBLE_DEVICES" | cut -d, -f1-$GPUS)
                export CUDA_VISIBLE_DEVICES="$GPU_LIST"
            else
                export CUDA_VISIBLE_DEVICES=$(seq -s, 0 $((GPUS - 1)))
                GPU_LIST=$(seq -s, 0 $((GPUS - 1)))
            fi
        fi
    else
        # 否则直接使用提供的列表 (如 0,1,2,3 或 4,5,6,7)
        export CUDA_VISIBLE_DEVICES="$GPUS"
        GPU_LIST="$GPUS"
    fi
    echo "✓ CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
else
    # 自动检测
    GPU_COUNT=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | wc -l)
    if [ "$GPU_COUNT" -gt 0 ]; then
        GPU_LIST=$(seq -s, 0 $((GPU_COUNT - 1)))
        echo "✓ 检测到 $GPU_COUNT 个 GPU"
    else
        GPU_LIST=""
    fi
fi

# 自动选择配置（如果用户没有指定）
if [ -z "$CONFIG_NAME" ]; then
    if [ -n "$GPU_LIST" ]; then
        GPU_ARRAY=(${GPU_LIST//,/ })
        if [ ${#GPU_ARRAY[@]} -gt 1 ]; then
            CONFIG_NAME="jackal_multigpu"
        else
            CONFIG_NAME="jackal"
        fi
    else
        CONFIG_NAME="jackal"
    fi
fi

# jackal_debug 配置默认只使用 1 个 GPU（batch_size=4 无法被多 GPU 整除）
if [ "$CONFIG_NAME" = "jackal_debug" ] && [ -z "$GPUS" ]; then
    GPU_LIST="0"
    export CUDA_VISIBLE_DEVICES="0"
    echo "⚠ jackal_debug 配置自动限制为单 GPU (batch_size=4)"
fi

echo "✓ 使用配置: $CONFIG_NAME"

# 构建 Python 参数
TRAIN_ARGS="--data-dir $DATA_DIR --size $MODEL_SIZE --config $CONFIG_NAME"

[ -n "$STEPS" ] && TRAIN_ARGS="$TRAIN_ARGS --steps $STEPS"
[ -n "$SAVE_EVERY_STEPS" ] && TRAIN_ARGS="$TRAIN_ARGS --save-every-steps $SAVE_EVERY_STEPS"
[ -n "$BATCH_SIZE" ] && TRAIN_ARGS="$TRAIN_ARGS --batch-size $BATCH_SIZE"
[ -n "$BATCH_LENGTH" ] && TRAIN_ARGS="$TRAIN_ARGS --batch-length $BATCH_LENGTH"
[ -n "$LOGDIR" ] && TRAIN_ARGS="$TRAIN_ARGS --logdir $LOGDIR"
[ -n "$CHECKPOINT" ] && TRAIN_ARGS="$TRAIN_ARGS --checkpoint $CHECKPOINT"
[ -n "$GPU_LIST" ] && TRAIN_ARGS="$TRAIN_ARGS --gpus $GPU_LIST"
[ "$DEBUG" = true ] && TRAIN_ARGS="$TRAIN_ARGS --debug"
[ "$USE_RGBD" = true ] && TRAIN_ARGS="$TRAIN_ARGS --use-rgbd"
[ "$USE_VELOCITY" = true ] && TRAIN_ARGS="$TRAIN_ARGS --use-velocity"
[ "$USE_OBSTACLE" = true ] && TRAIN_ARGS="$TRAIN_ARGS --use-obstacle"

echo ""
echo "开始训练..."
echo "查看训练曲线: ./scripts/view_training.sh"
echo ""
echo "按 Ctrl+C 中断训练 (checkpoint 会自动保存)"
echo ""

# 清理函数：杀掉所有子进程
cleanup() {
    echo ""
    echo "正在清理子进程..."
    # 杀掉当前脚本启动的所有子进程
    pkill -P $$ 2>/dev/null
    # 如果有记录的训练进程 PID，也尝试杀掉
    if [ -n "$TRAIN_PID" ]; then
        kill -9 $TRAIN_PID 2>/dev/null
        # 等待进程退出
        wait $TRAIN_PID 2>/dev/null
    fi
    # 清理日志文件中的 ANSI 颜色码
    if [ -f "$LOG_FILE" ]; then
        sed -i 's/\x1b\[[0-9;]*m//g' "$LOG_FILE" 2>/dev/null || true
    fi
    echo "✓ 清理完成"
}

# 捕获退出信号（Ctrl+C、终止、错误等）
trap cleanup EXIT INT TERM

# 运行训练（后台启动以便获取 PID）
cd "$PROJECT_ROOT"
python -m training.train $TRAIN_ARGS &
TRAIN_PID=$!

# 等待训练进程结束
wait $TRAIN_PID
TRAIN_EXIT_CODE=$?

# 清除 trap（避免重复清理）
trap - EXIT INT TERM

echo ""
if [ $TRAIN_EXIT_CODE -eq 0 ]; then
    echo "训练完成！"
    echo ""
    # 找到最新的训练目录
    LATEST_RUN=$(ls -t "$PROJECT_ROOT/output/runs" 2>/dev/null | head -1)
    if [ -n "$LATEST_RUN" ]; then
        echo "查看训练曲线:"
        echo "  ./scripts/view_training.sh $LATEST_RUN"
    fi
else
    echo "训练退出 (exit code: $TRAIN_EXIT_CODE)"
fi
