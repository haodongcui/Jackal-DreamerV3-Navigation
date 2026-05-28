#!/bin/bash
# ===========================================
# 多目标导航数据收集启动脚本
# ===========================================
#
# 使用方法:
#   ./scripts/launch_collect_multi.sh [选项]
#
# 选项:
#   --targets "0,1,2,3,4"   指定 ArUco 目标 ID 序列 (默认: 0,1,2,3,4)
#   --episodes 50           收集回合数 (默认: 50)
#   --max-steps 500         每回合最大步数 (可选，覆盖配置文件)
#   --config PATH           配置文件路径
#   --loop                  循环访问目标
#
# 例子:
#   ./scripts/launch_collect_multi.sh --targets "0,1" --episodes 20 --loop
#
# 数据收集流程:
#   1. 启动此脚本
#   2. 在另一个终端启动键盘控制: ./scripts/launch_keyboard.sh
#   3. 按 S 开始收集
#   4. 手动控制小车依次到达各个目标
#   5. 按 N 结束当前回合，开始新回合
#   6. 按 Q 或 Ctrl+C 退出
#

set -e

# 获取脚本目录和项目根目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_ROOT"

# 先退出任何已激活的虚拟环境
if [ -n "$VIRTUAL_ENV" ]; then
    echo "退出已激活的虚拟环境: $VIRTUAL_ENV"
    deactivate 2>/dev/null || true
fi

# 自动生成时间戳
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")

# 默认参数
TARGET_IDS="0,1,2,3,4"
EPISODES=50
MAX_STEPS=""
CONFIG_PATH="configs/multi_target_navigation.yaml"
LOOP_TARGETS=false
VERBOSE=false

# 颜色输出
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[0;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
NC='\033[0m'

# 解析参数
while [[ $# -gt 0 ]]; do
    case $1 in
        --targets)
            TARGET_IDS="$2"
            shift 2
            ;;
        --episodes)
            EPISODES="$2"
            shift 2
            ;;
        --max-steps)
            MAX_STEPS="$2"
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
        --verbose|-v)
            VERBOSE=true
            shift
            ;;
        -h|--help)
            echo -e "${CYAN}多目标导航数据收集脚本${NC}"
            echo ""
            echo "用法: $0 [选项]"
            echo ""
            echo "选项:"
            echo "  --targets \"0,1,2,3,4\"   ArUco 目标 ID 序列"
            echo "  --episodes 50           收集回合数"
            echo "  --max-steps N           每回合最大步数 (覆盖配置)"
            echo "  --config PATH           配置文件路径"
            echo "  --loop                  循环访问目标"
            echo "  --verbose, -v           详细输出模式"
            echo "  -h, --help              显示帮助"
            exit 0
            ;;
        *)
            echo -e "${RED}未知参数: $1${NC}"
            exit 1
            ;;
    esac
done

# 生成保存目录（带时间戳）- 格式与其他数据集一致
SAVE_DIR="$PROJECT_ROOT/output/data/multi_$TIMESTAMP"

# 创建数据保存目录和日志文件
mkdir -p "$SAVE_DIR"
LOG_FILE="$SAVE_DIR/terminal.log"
LOG_FILE_RAW="$SAVE_DIR/.terminal_raw.log"

# 设置日志输出：同时输出到终端和日志文件
# 先写入原始日志，退出时清理颜色码
exec > >(tee "$LOG_FILE_RAW") 2>&1

# 退出时清理日志文件中的 ANSI 颜色码
cleanup_log() {
    if [ -f "$LOG_FILE_RAW" ]; then
        sed 's/\x1b\[[0-9;]*m//g' "$LOG_FILE_RAW" > "$LOG_FILE"
        rm -f "$LOG_FILE_RAW"
    fi
}
trap cleanup_log EXIT

echo "=========================================="
echo "  日志文件: $LOG_FILE"
echo "=========================================="

echo -e "${BLUE}╔════════════════════════════════════════════════════════╗${NC}"
echo -e "${BLUE}║       多目标导航数据收集 (Multi-Target Navigation)     ║${NC}"
echo -e "${BLUE}╚════════════════════════════════════════════════════════╝${NC}"
echo ""

# 显示配置
echo -e "${GREEN}配置:${NC}"
echo -e "  目标序列: ${YELLOW}$TARGET_IDS${NC}"
echo -e "  收集回合: ${YELLOW}$EPISODES${NC}"
echo -e "  配置文件: ${YELLOW}$CONFIG_PATH${NC}"
echo -e "  循环模式: ${YELLOW}$LOOP_TARGETS${NC}"
if [[ -n "$MAX_STEPS" ]]; then
    echo -e "  最大步数: ${YELLOW}$MAX_STEPS${NC} (覆盖)"
fi
echo -e "  保存目录: ${YELLOW}$SAVE_DIR${NC}"
echo ""

# 检查配置文件
if [[ ! -f "$PROJECT_ROOT/$CONFIG_PATH" ]]; then
    echo -e "${RED}错误: 配置文件不存在: $CONFIG_PATH${NC}"
    exit 1
fi

# 创建临时配置文件
TEMP_CONFIG="/tmp/multi_target_config_$$.yaml"
cp "$PROJECT_ROOT/$CONFIG_PATH" "$TEMP_CONFIG"

# 更新配置文件中的参数
IFS=',' read -ra IDS <<< "$TARGET_IDS"
ID_ARRAY="["
for i in "${!IDS[@]}"; do
    if [[ $i -gt 0 ]]; then
        ID_ARRAY+=", "
    fi
    ID_ARRAY+="${IDS[$i]}"
done
ID_ARRAY+="]"

# 更新 YAML 文件
sed -i "s/target_aruco_ids:.*/target_aruco_ids: $ID_ARRAY/" "$TEMP_CONFIG"
sed -i "s/episodes:.*/episodes: $EPISODES/" "$TEMP_CONFIG"

if [[ "$LOOP_TARGETS" == "true" ]]; then
    sed -i "s/loop_targets:.*/loop_targets: true/" "$TEMP_CONFIG"
fi

if [[ -n "$MAX_STEPS" ]]; then
    sed -i "s/max_steps:.*/max_steps: $MAX_STEPS/" "$TEMP_CONFIG"
fi

echo -e "${GREEN}临时配置已创建: $TEMP_CONFIG${NC}"
echo ""

# ========== 环境设置 ==========
echo -e "${BLUE}设置 ROS2 环境...${NC}"

# Source ROS2
source /opt/ros/humble/setup.bash

# Source Clearpath (如果存在)
if [ -f /etc/clearpath/setup.bash ]; then
    source /etc/clearpath/setup.bash
fi

# 检查并构建工作空间
COLCON_WS="$PROJECT_ROOT/colcon_ws"
if [[ ! -d "$COLCON_WS/install" ]]; then
    echo -e "${YELLOW}工作空间未构建，正在构建...${NC}"
    cd "$COLCON_WS"
    colcon build --symlink-install
    cd "$PROJECT_ROOT"
fi
source "$COLCON_WS/install/setup.bash"

# 激活 Python 3.10 虚拟环境
VENV_310="$PROJECT_ROOT/.venv_310"
if [ -f "$VENV_310/bin/activate" ]; then
    source "$VENV_310/bin/activate"
    echo -e "${GREEN}✓ Python 3.10 虚拟环境已激活: $(python --version)${NC}"
fi

# 添加项目路径
export PYTHONPATH="$PROJECT_ROOT:$PYTHONPATH"

echo ""
echo -e "${YELLOW}╔════════════════════════════════════════════════════════╗${NC}"
echo -e "${YELLOW}║  请在另一个终端启动键盘控制:                            ║${NC}"
echo -e "${YELLOW}║    ./scripts/launch_keyboard.sh                         ║${NC}"
echo -e "${YELLOW}╠════════════════════════════════════════════════════════╣${NC}"
echo -e "${YELLOW}║  按键控制:                                              ║${NC}"
echo -e "${YELLOW}║    ${GREEN}S${YELLOW} - 开始/继续收集                                    ║${NC}"
echo -e "${YELLOW}║    ${GREEN}P${YELLOW} - 暂停                                             ║${NC}"
echo -e "${YELLOW}║    ${GREEN}N${YELLOW} - 结束当前回合，开始新回合                         ║${NC}"
echo -e "${YELLOW}║    ${GREEN}Q${YELLOW} - 退出                                             ║${NC}"
echo -e "${YELLOW}╚════════════════════════════════════════════════════════╝${NC}"
echo ""

# 清理函数
cleanup() {
    echo -e "\n${YELLOW}正在清理...${NC}"
    rm -f "$TEMP_CONFIG"
    # 杀掉可能残留的进程
    pkill -f "multi_target_collect_node" 2>/dev/null || true
    # 清理日志文件中的 ANSI 颜色码
    if [ -f "$LOG_FILE" ]; then
        sed -i 's/\x1b\[[0-9;]*m//g' "$LOG_FILE" 2>/dev/null || true
    fi
    echo -e "${GREEN}清理完成${NC}"
    
    # ========== 自动绘制奖励曲线 ==========
    # 检查是否有 .pkl 数据文件
    PKL_COUNT=$(find "$SAVE_DIR" -name "*.pkl" 2>/dev/null | wc -l)
    if [ "$PKL_COUNT" -gt 0 ]; then
        echo ""
        echo -e "${BLUE}=========================================${NC}"
        echo -e "${BLUE}  自动绘制奖励曲线 ($PKL_COUNT 个回合)${NC}"
        echo -e "${BLUE}=========================================${NC}"
        
        # 切换到绘图虚拟环境 (.venv_311)
        VENV_311="$PROJECT_ROOT/.venv_311"
        if [ -f "$VENV_311/bin/activate" ]; then
            # 先退出当前虚拟环境
            deactivate 2>/dev/null || true
            source "$VENV_311/bin/activate"
            
            # 调用绘图脚本，只绘制 reward 和 goal_distance
            PLOT_SCRIPT="$PROJECT_ROOT/tools/analysis/plot_pkl_metrics.py"
            if [ -f "$PLOT_SCRIPT" ]; then
                python "$PLOT_SCRIPT" --input "$SAVE_DIR" --fields "reward,goal_distance"
                echo -e "${GREEN}✓ 曲线图已保存到: $SAVE_DIR/plots/${NC}"
            else
                echo -e "${YELLOW}警告: 绘图脚本不存在: $PLOT_SCRIPT${NC}"
            fi
            
            deactivate 2>/dev/null || true
        else
            echo -e "${YELLOW}警告: 绘图虚拟环境不存在: $VENV_311${NC}"
        fi
    else
        echo -e "${YELLOW}未检测到 .pkl 数据文件，跳过绘图${NC}"
    fi
}
trap cleanup EXIT

# 启动数据收集节点
echo -e "${GREEN}启动数据收集节点...${NC}"
echo -e "${CYAN}按 Ctrl+C 退出（连按两次强制退出）${NC}"
echo ""

# 禁用 Python 输出缓冲，确保日志实时写入
export PYTHONUNBUFFERED=1

# 构建 verbose 参数
VERBOSE_ARG=""
if [ "$VERBOSE" = "true" ]; then
    VERBOSE_ARG="--verbose"
fi

# 直接运行 Python 脚本（更可靠）
cd "$PROJECT_ROOT"
python colcon_ws/src/jackal_dreamer_ros/jackal_dreamer_ros/multi_target_collect_node.py \
    --config "$TEMP_CONFIG" --save-dir "$SAVE_DIR" $VERBOSE_ARG
