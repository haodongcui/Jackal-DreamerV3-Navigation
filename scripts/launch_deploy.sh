#!/bin/bash
# ===========================================
# 多目标导航部署脚本
# ===========================================
#
# 使用方法:
#   ./scripts/launch_deploy.sh --checkpoint <模型路径> [选项]
#
# 示例:
#   ./scripts/launch_deploy.sh --checkpoint output/runs/nav_20260124_131941_50m --targets "0,1"
#
# 此脚本启动双进程架构：
#   1. JAX 推理进程 (Python 3.11, .venv_311)
#   2. ROS2 多目标桥接进程 (Python 3.10, .venv_310)

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

# 自动生成时间戳
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")

# 创建部署输出目录和日志文件
# 统一输出到 output/deploy/ 目录
DEPLOY_DIR="$PROJECT_ROOT/output/deploy/deploy_$TIMESTAMP"
mkdir -p "$DEPLOY_DIR"
LOG_FILE="$DEPLOY_DIR/terminal.log"
LOG_FILE_RAW="$DEPLOY_DIR/.terminal_raw.log"

# 设置日志输出：同时输出到终端和日志文件
# 先写入原始日志，退出时清理颜色码
exec > >(tee "$LOG_FILE_RAW") 2>&1

echo "=========================================="
echo "  日志文件: $LOG_FILE"
echo "=========================================="

# 颜色
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[0;33m'
BLUE='\033[0;34m'
NC='\033[0m'

# PID 文件（用于避免误杀其他会话）
PIDS_FILE="$DEPLOY_DIR/pids.env"
LAST_PIDS_LINK="/tmp/jackal_dreamer_last_deploy_pids.env"

# ===========================================
# 工具函数
# ===========================================
term_kill_pid() {
    local pid="$1"
    local name="${2:-process}"
    local timeout_s="${3:-5}"

    if [[ -z "$pid" ]]; then
        return 0
    fi

    if ! kill -0 "$pid" 2>/dev/null; then
        return 0
    fi

    echo "  终止 $name (PID: $pid)..."
    kill "$pid" 2>/dev/null || true

    local start_ts
    start_ts=$(date +%s)
    while kill -0 "$pid" 2>/dev/null; do
        local now_ts
        now_ts=$(date +%s)
        if (( now_ts - start_ts >= timeout_s )); then
            echo "  强制结束 $name (PID: $pid)..."
            kill -9 "$pid" 2>/dev/null || true
            break
        fi
        sleep 0.2
    done
}

wait_for_port() {
    local port="$1"
    local timeout_s="${2:-60}"

    local start_ts
    start_ts=$(date +%s)
    while true; do
        if lsof -ti ":$port" >/dev/null 2>&1; then
            return 0
        fi

        local now_ts
        now_ts=$(date +%s)
        if (( now_ts - start_ts >= timeout_s )); then
            return 1
        fi

        sleep 0.2
    done
}

# ===========================================
# 自动清理旧进程
# ===========================================
cleanup_old_processes() {
    echo -e "${YELLOW}检查并清理旧进程...${NC}"
    
    local cleaned=0

    # 1) 优先使用上一次启动记录的 PID（避免误杀）
    if [[ -f "$LAST_PIDS_LINK" ]]; then
        local last_jax_pid=""
        local last_ros_pid=""
        last_jax_pid=$(grep -E '^JAX_PID=' "$LAST_PIDS_LINK" 2>/dev/null | tail -n1 | cut -d= -f2- || true)
        last_ros_pid=$(grep -E '^ROS_PID=' "$LAST_PIDS_LINK" 2>/dev/null | tail -n1 | cut -d= -f2- || true)

        if [[ -n "${last_jax_pid:-}" ]]; then
            term_kill_pid "$last_jax_pid" "JAX 推理进程" 8
            cleaned=1
        fi
        if [[ -n "${last_ros_pid:-}" ]]; then
            term_kill_pid "$last_ros_pid" "ROS2 桥接进程" 8
            cleaned=1
        fi
    fi
    
    # 2) 检查并释放端口（避免 ZMQ bind 失败）
    for port in 5555 5556 5557; do
        local pids
        pids=$(lsof -ti ":$port" 2>/dev/null || true)
        if [[ -n "$pids" ]]; then
            for pid in $pids; do
                term_kill_pid "$pid" "端口 $port 占用进程" 3
            done
            cleaned=1
        fi
    done
    
    if [ $cleaned -eq 1 ]; then
        echo "  等待进程完全退出..."
        sleep 2
        echo -e "${GREEN}✓ 清理完成${NC}"
    else
        echo -e "${GREEN}✓ 无需清理${NC}"
    fi
}

# ===========================================
# 自动检测通道数
# ===========================================
detect_channels_from_checkpoint() {
    local checkpoint_path="$1"
    local dir_name=$(basename "$checkpoint_path")
    
    # 优先从 train_meta.json 读取（最准确）
    if [ -f "$checkpoint_path/train_meta.json" ]; then
        local channels=$(python3 -c "
import json
try:
    with open('$checkpoint_path/train_meta.json', 'r') as f:
        meta = json.load(f)
        print(meta.get('image_channels', 4))
except:
    print('4')
" 2>/dev/null)
        echo "${channels:-4}"
        return
    fi
    
    # 从目录名检测（备用）
    if [[ "$dir_name" == *"rgbd16"* ]]; then
        echo "16"
    elif [[ "$dir_name" == *"rgbd12"* ]]; then
        echo "12"
    elif [[ "$dir_name" == *"rgb12"* ]]; then
        echo "12"
    elif [[ "$dir_name" == *"rgb9"* ]]; then
        echo "9"
    elif [[ "$dir_name" == *"rgbd4"* ]] || [[ "$dir_name" == *"rgbd"* ]]; then
        echo "4"
    elif [[ "$dir_name" == *"rgb3"* ]]; then
        echo "3"
    else
        # 默认 4 通道（RGBD）
        echo "4"
    fi
}

# ===========================================
# 默认参数
# ===========================================
CHECKPOINT=""
TARGET_IDS=""
CONFIG_PATH="configs/multi_target_navigation.yaml"
LOOP_TARGETS=false
IMAGE_CHANNELS=""
GPU_MEM=0.3
SAVE_DATA=true

# ===========================================
# 解析参数
# ===========================================
while [[ $# -gt 0 ]]; do
    case $1 in
        --checkpoint)
            CHECKPOINT="$2"
            shift 2
            ;;
        --targets)
            TARGET_IDS="$2"
            shift 2
            ;;
        --config)
            CONFIG_PATH="$2"
            shift 2
            ;;
        --loop)
            LOOP_TARGETS=true
            shift
            ;;
        --image-channels)
            IMAGE_CHANNELS="$2"
            shift 2
            ;;
        --gpu-mem)
            GPU_MEM="$2"
            shift 2
            ;;
        --save-data)
            SAVE_DATA=true
            shift
            ;;
        --no-save-data)
            SAVE_DATA=false
            shift
            ;;
        -h|--help)
            echo "多目标导航部署脚本"
            echo ""
            echo "用法: $0 --checkpoint <模型路径> [选项]"
            echo ""
            echo "选项:"
            echo "  --checkpoint PATH      模型检查点路径 (必须)"
            echo "  --targets \"0,1,2,3,4\"  ArUco 目标 ID 序列"
            echo "  --config PATH          配置文件路径"
            echo "  --loop                 循环访问目标"
            echo "  --image-channels N     图像通道数 (自动检测)"
            echo "  --gpu-mem FRAC         GPU 内存占用比例 (默认 0.3)"
            echo "  --save-data            保存完整数据用于后续训练 (默认开启)"
            echo "  --no-save-data         禁用数据保存（仅跑推理/视频/曲线）"
            echo "  -h, --help             显示帮助"
            exit 0
            ;;
        *)
            echo -e "${RED}未知参数: $1${NC}"
            exit 1
            ;;
    esac
done

# ===========================================
# 检查必要参数
# ===========================================
if [[ -z "$CHECKPOINT" ]]; then
    echo -e "${RED}错误: 必须指定 --checkpoint 参数${NC}"
    exit 1
fi

if [[ ! -d "$CHECKPOINT" ]]; then
    echo -e "${RED}错误: 检查点目录不存在: $CHECKPOINT${NC}"
    exit 1
fi

# 自动检测通道数
if [[ -z "$IMAGE_CHANNELS" ]]; then
    IMAGE_CHANNELS=$(detect_channels_from_checkpoint "$CHECKPOINT")
    echo -e "🔍 自动检测图像通道数: ${YELLOW}$IMAGE_CHANNELS${NC}"
fi

# ===========================================
# 执行清理
# ===========================================
cleanup_old_processes

# ===========================================
# 显示配置
# ===========================================
echo ""
echo -e "${BLUE}╔════════════════════════════════════════════════════════╗${NC}"
echo -e "${BLUE}║         多目标导航部署                                  ║${NC}"
echo -e "${BLUE}╚════════════════════════════════════════════════════════╝${NC}"
echo ""
echo -e "${GREEN}配置:${NC}"
echo -e "  检查点:     ${YELLOW}$CHECKPOINT${NC}"
echo -e "  图像通道:   ${YELLOW}$IMAGE_CHANNELS${NC}"
echo -e "  配置文件:   ${YELLOW}$CONFIG_PATH${NC}"
echo -e "  算法:       ${YELLOW}dreamerv3${NC}"
if [[ -n "$TARGET_IDS" ]]; then
    echo -e "  目标序列:   ${YELLOW}$TARGET_IDS${NC}"
fi
echo -e "  循环模式:   ${YELLOW}$LOOP_TARGETS${NC}"
echo -e "  GPU 内存:   ${YELLOW}$GPU_MEM${NC}"
echo -e "  保存数据:   ${YELLOW}$SAVE_DATA${NC}"
echo ""

# ===========================================
# 创建临时配置
# ===========================================
TEMP_CONFIG="$(mktemp /tmp/multi_target_deploy_config.XXXXXX.yaml)"
cp "$PROJECT_ROOT/$CONFIG_PATH" "$TEMP_CONFIG"

# 更新目标 ID（如果指定）
if [[ -n "$TARGET_IDS" ]]; then
    IFS=',' read -ra IDS <<< "$TARGET_IDS"
    ID_ARRAY="["
    for i in "${!IDS[@]}"; do
        if [[ $i -gt 0 ]]; then
            ID_ARRAY+=", "
        fi
        ID_ARRAY+="${IDS[$i]}"
    done
    ID_ARRAY+="]"
    sed -i "s/target_aruco_ids:.*/target_aruco_ids: $ID_ARRAY/" "$TEMP_CONFIG"
    
    # 同步到 perception 配置
    sed -i "s/aruco_target_ids:.*/aruco_target_ids: $ID_ARRAY/" "$TEMP_CONFIG"
fi

if [[ "$LOOP_TARGETS" == "true" ]]; then
    sed -i "s/loop_targets:.*/loop_targets: true/" "$TEMP_CONFIG"
fi

# ===========================================
# 清理函数
# ===========================================
cleanup() {
    local exit_code=$?
    echo ""
    echo -e "${YELLOW}停止所有进程...${NC}"

    # 恢复终端设置
    if [[ -n "${OLD_STTY:-}" ]]; then
        if [[ -n "${TTY_FD:-}" ]]; then
            if [[ -e "/proc/$$/fd/${TTY_FD}" ]]; then
                stty "$OLD_STTY" < /dev/fd/${TTY_FD} 2>/dev/null || true
            else
                stty "$OLD_STTY" 2>/dev/null || true
            fi
        else
            stty "$OLD_STTY" 2>/dev/null || true
        fi
    fi
    if [[ -n "${TTY_FD:-}" ]]; then
        if [[ -e "/proc/$$/fd/${TTY_FD}" ]]; then
            stty sane < /dev/fd/${TTY_FD} 2>/dev/null || true
        else
            stty sane 2>/dev/null || true
        fi
    else
        stty sane 2>/dev/null || true
    fi

    if [[ -n "${TTY_FD:-}" ]]; then
        eval "exec ${TTY_FD}<&-" 2>/dev/null || true
    fi

    # 终止子进程（先 TERM 再 KILL）
    term_kill_pid "${ROS_PID:-}" "ROS2 桥接进程" 60
    term_kill_pid "${JAX_PID:-}" "JAX 推理进程" 8

    rm -f "$TEMP_CONFIG" 2>/dev/null || true

    # 清理日志文件中的 ANSI 颜色码（统一从 raw 生成）
    if [[ -f "$LOG_FILE_RAW" ]]; then
        sed 's/\x1b\[[0-9;]*m//g' "$LOG_FILE_RAW" > "$LOG_FILE" 2>/dev/null || true
        rm -f "$LOG_FILE_RAW" 2>/dev/null || true
    fi

    echo -e "${GREEN}清理完成${NC}"
    exit "$exit_code"
}

trap cleanup EXIT
trap 'exit 130' SIGINT SIGTERM

# ===========================================
# [1/2] 启动 JAX 推理进程 (Python 3.11)
# ===========================================
echo ""
echo -e "${BLUE}[1/2] 启动 JAX 推理进程...${NC}"

# JAX 虚拟环境路径 (Python 3.11)
VENV_311="$PROJECT_ROOT/.venv_311"

if [[ ! -f "$VENV_311/bin/activate" ]]; then
    echo -e "${RED}❌ JAX 虚拟环境不存在: $VENV_311${NC}"
    echo -e "${YELLOW}请先运行: ./scripts/setup_env.sh${NC}"
    exit 1
fi

# 构建 JAX 参数
JAX_ARGS="--checkpoint $CHECKPOINT --image-channels $IMAGE_CHANNELS --gpu-mem $GPU_MEM"

DREAMER_CODE_PATH="$PROJECT_ROOT/algorithms/dreamerv3"

# 启动 JAX 进程（后台）
(
    source "$VENV_311/bin/activate"
    export PYTHONPATH="$PROJECT_ROOT:$PYTHONPATH"
    export DREAMER_PATH="$DREAMER_CODE_PATH"
    cd "$PROJECT_ROOT"
    exec python jax_inference/inference_server.py $JAX_ARGS
) &
JAX_PID=$!

echo -e "  JAX 进程 PID: ${YELLOW}$JAX_PID${NC}"
echo "JAX_PID=$JAX_PID" > "$PIDS_FILE"
echo "DREAMER_PATH=$DREAMER_CODE_PATH" >> "$PIDS_FILE"
ln -sf "$PIDS_FILE" "$LAST_PIDS_LINK" 2>/dev/null || true

# 等待 JAX 进程完成早期初始化（JAX 进程不会 bind 5555 端口，端口由 ROS2 bridge bind）
echo -e "${YELLOW}等待 JAX 进程初始化...${NC}"
sleep 2

if ! kill -0 "$JAX_PID" 2>/dev/null; then
    echo -e "${RED}❌ JAX 进程启动失败${NC}"
    exit 1
fi

echo -e "${GREEN}✓ JAX 进程已启动（继续启动 ROS2 bridge）${NC}"

# ===========================================
# [2/2] 启动 ROS2 多目标桥接进程 (Python 3.10)
# ===========================================
echo ""
echo -e "${BLUE}[2/2] 启动 ROS2 多目标桥接进程...${NC}"

# ROS2 环境
source /opt/ros/humble/setup.bash

if [[ -f /etc/clearpath/setup.bash ]]; then
    source /etc/clearpath/setup.bash
fi

if [[ -f "$PROJECT_ROOT/colcon_ws/install/setup.bash" ]]; then
    source "$PROJECT_ROOT/colcon_ws/install/setup.bash"
fi

# ROS2 虚拟环境 (Python 3.10)
VENV_310="$PROJECT_ROOT/.venv_310"
if [[ -f "$VENV_310/bin/activate" ]]; then
    source "$VENV_310/bin/activate"
    echo -e "  使用虚拟环境: ${YELLOW}.venv_310${NC}"
else
    echo -e "${YELLOW}  警告: .venv_310 不存在，使用系统 Python${NC}"
fi

export PYTHONPATH="$PROJECT_ROOT:$PYTHONPATH"

# 启动 ROS2 多目标桥接（后台）
cd "$PROJECT_ROOT"
ROS_ARGS="--config $TEMP_CONFIG --output-dir $DEPLOY_DIR"
if [[ "$SAVE_DATA" != "true" ]]; then
    ROS_ARGS="$ROS_ARGS --no-save-data"
fi
python colcon_ws/src/jackal_dreamer_ros/jackal_dreamer_ros/multi_target_bridge_node.py \
    $ROS_ARGS &
ROS_PID=$!

echo -e "  ROS2 进程 PID: ${YELLOW}$ROS_PID${NC}"
echo "ROS_PID=$ROS_PID" >> "$PIDS_FILE"

sleep 2

# 检查 ROS2 进程是否存活
if ! kill -0 $ROS_PID 2>/dev/null; then
    echo -e "${RED}❌ ROS2 进程启动失败${NC}"
    exit 1
fi

echo -e "${GREEN}✓ ROS2 进程已启动${NC}"

# ===========================================
# 显示控制说明
# ===========================================
echo ""
echo -e "${GREEN}╔════════════════════════════════════════════════════════╗${NC}"
echo -e "${GREEN}║  系统已启动                                            ║${NC}"
echo -e "${GREEN}╠════════════════════════════════════════════════════════╣${NC}"
echo -e "${GREEN}║  按键控制:                                             ║${NC}"
echo -e "${GREEN}║    s/空格 - 开始运行                                   ║${NC}"
echo -e "${GREEN}║    p     - 暂停                                        ║${NC}"
echo -e "${GREEN}║    r     - 重置回合                                    ║${NC}"
echo -e "${GREEN}║    q     - 退出                                        ║${NC}"
echo -e "${GREEN}╚════════════════════════════════════════════════════════╝${NC}"
echo ""
echo -e "${YELLOW}当前状态: 暂停中 (按 s 开始)${NC}"

# ===========================================
# 前台键盘监听
# ===========================================
# 保存终端设置
TTY_FD=""
OLD_STTY=""
if [[ -r /dev/tty ]]; then
    exec 3</dev/tty
    TTY_FD=3
    OLD_STTY=$(stty -g < /dev/fd/${TTY_FD} 2>/dev/null || echo "")
fi
IS_PAUSED=true  # 跟踪当前状态

if [[ -n "$TTY_FD" ]]; then
    # 只有在交互式终端才启用键盘控制
    stty -echo -icanon min 1 time 0 < /dev/fd/${TTY_FD} 2>/dev/null || true
    
    while true; do
        # 检查进程是否还在运行
        if ! kill -0 "$JAX_PID" 2>/dev/null; then
            echo ""
            echo -e "${RED}[JAX 进程已退出]${NC}"
            break
        fi
        
        if ! kill -0 "$ROS_PID" 2>/dev/null; then
            echo ""
            echo -e "${RED}[ROS2 进程已退出]${NC}"
            break
        fi
        
        # 非阻塞读取（超时 0.5 秒）
        if read -t 0.5 -n 1 -u ${TTY_FD} key 2>/dev/null; then
            case "$key" in
                ' '|s|S)
                    # 开始运行 - 只有在暂停时才发送信号
                    if [[ "$IS_PAUSED" == "true" ]]; then
                        kill -SIGUSR1 "$JAX_PID" 2>/dev/null || true
                        kill -SIGUSR1 "$ROS_PID" 2>/dev/null || true
                        IS_PAUSED=false
                        echo -e "\r${GREEN}[开始运行]${NC}                              "
                    fi
                    ;;
                p|P)
                    # 暂停 - 只有在运行时才发送信号
                    if [[ "$IS_PAUSED" == "false" ]]; then
                        kill -SIGUSR1 "$JAX_PID" 2>/dev/null || true
                        kill -SIGUSR1 "$ROS_PID" 2>/dev/null || true
                        IS_PAUSED=true
                        echo -e "\r${YELLOW}[已暂停]${NC}                                "
                    fi
                    ;;
                r|R)
                    # 重置回合 - 需要同时发给 JAX 和 ROS2 进程
                    kill -SIGUSR2 "$JAX_PID" 2>/dev/null || true
                    kill -SIGUSR2 "$ROS_PID" 2>/dev/null || true
                    echo -e "\r${YELLOW}[发送重置信号]${NC}                    "
                    ;;
                q|Q)
                    # 退出
                    echo -e "\r${YELLOW}[退出...]${NC}                    "
                    break
                    ;;
            esac
        fi
    done
else
    # 非交互式模式，直接等待进程
    echo -e "${YELLOW}[非交互式模式] 使用 Ctrl+C 退出${NC}"
    wait $ROS_PID $JAX_PID 2>/dev/null
fi

# 恢复终端设置
if [[ -n "$OLD_STTY" ]]; then
    if [[ -n "${TTY_FD:-}" ]]; then
        if [[ -e "/proc/$$/fd/${TTY_FD}" ]]; then
            stty "$OLD_STTY" < /dev/fd/${TTY_FD} 2>/dev/null || true
        else
            stty "$OLD_STTY" 2>/dev/null || true
        fi
    else
        stty "$OLD_STTY" 2>/dev/null || true
    fi
fi
if [[ -n "${TTY_FD:-}" ]]; then
    if [[ -e "/proc/$$/fd/${TTY_FD}" ]]; then
        stty sane < /dev/fd/${TTY_FD} 2>/dev/null || true
    else
        stty sane 2>/dev/null || true
    fi
else
    stty sane 2>/dev/null || true
fi

if [[ -n "${TTY_FD:-}" ]]; then
    eval "exec ${TTY_FD}<&-" 2>/dev/null || true
fi
