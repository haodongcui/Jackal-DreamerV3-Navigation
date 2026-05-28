#!/bin/bash
#
# 一键实验脚本
#
# 自动完成: 数据转换 → 训练 → 输出对比表格
#
# 用法:
#   ./scripts/experiment.sh <原始数据目录> [方案...]
#
# 示例:
#   # 使用推荐配置（rgbd12）
#   ./scripts/experiment.sh output/data/nav_20260123
#
#   # 指定多个方案进行对比实验
#   ./scripts/experiment.sh output/data/nav_20260123 rgb3 rgbd4 rgbd12
#
#   # 所有方案对比
#   ./scripts/experiment.sh output/data/nav_20260123 all
#

set -e

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
MAGENTA='\033[0;35m'
NC='\033[0m'

# 项目根目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

# 默认配置
DEFAULT_SCHEMES="rgbd12"  # 默认只用推荐方案
ALL_SCHEMES="rgb3 rgbd4 rgb9 rgbd12"
MODEL_SIZE="50m"
STEPS=""

# 帮助信息
show_help() {
    echo "一键实验脚本"
    echo ""
    echo "用法: $0 <原始数据目录> [方案...] [选项]"
    echo ""
    echo "方案:"
    echo "  rgb3    - 单帧 RGB (3通道)"
    echo "  rgbd4   - 单帧 RGBD (4通道)"
    echo "  rgb9    - 3帧 RGB 堆叠 (9通道)"
    echo "  rgbd12  - 3帧 RGBD 堆叠 (12通道) [默认/推荐]"
    echo "  all     - 所有方案对比实验"
    echo ""
    echo "选项:"
    echo "  --model-size SIZE   模型大小 (默认: 50m)"
    echo "  --steps N           训练步数"
    echo "  --convert-only      只转换数据，不训练"
    echo "  --train-only        只训练，跳过转换（假设数据已转换）"
    echo "  -h, --help          显示帮助"
    echo ""
    echo "示例:"
    echo "  # 使用推荐配置"
    echo "  $0 output/data/nav_20260123"
    echo ""
    echo "  # 对比实验"
    echo "  $0 output/data/nav_20260123 rgb3 rgbd12"
    echo ""
    echo "  # 所有方案对比"
    echo "  $0 output/data/nav_20260123 all"
    echo ""
    echo "  # 只转换数据"
    echo "  $0 output/data/nav_20260123 all --convert-only"
    echo ""
}

# 解析参数
ORIG_DATA=""
SCHEMES=()
CONVERT_ONLY=""
TRAIN_ONLY=""

parse_args() {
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
            --convert-only)
                CONVERT_ONLY="true"
                shift
                ;;
            --train-only)
                TRAIN_ONLY="true"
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
                if [ -z "$ORIG_DATA" ]; then
                    ORIG_DATA="$1"
                elif [ "$1" = "all" ]; then
                    SCHEMES=($ALL_SCHEMES)
                else
                    SCHEMES+=("$1")
                fi
                shift
                ;;
        esac
    done
    
    # 默认方案
    if [ ${#SCHEMES[@]} -eq 0 ]; then
        SCHEMES=($DEFAULT_SCHEMES)
    fi
    
    if [ -z "$ORIG_DATA" ]; then
        echo -e "${RED}错误: 请指定原始数据目录${NC}"
        show_help
        exit 1
    fi
}

# 打印表格分隔线
print_line() {
    echo "├──────────────┼──────────┼────────────────────────────────────────────┤"
}

print_header() {
    echo "┌──────────────┬──────────┬────────────────────────────────────────────┐"
    echo "│ 方案         │ 通道数   │ 状态                                       │"
    echo "├──────────────┼──────────┼────────────────────────────────────────────┤"
}

print_footer() {
    echo "└──────────────┴──────────┴────────────────────────────────────────────┘"
}

# 获取方案通道数
get_channels() {
    case $1 in
        rgb3) echo "3" ;;
        rgbd4) echo "4" ;;
        rgb9) echo "9" ;;
        rgbd12) echo "12" ;;
        rgb12) echo "12" ;;
        rgbd16) echo "16" ;;
        *) echo "?" ;;
    esac
}

# 主逻辑
main() {
    parse_args "$@"
    
    # 去掉末尾斜杠
    ORIG_DATA="${ORIG_DATA%/}"
    
    # 检查原始数据目录
    if [ ! -d "$ORIG_DATA" ]; then
        echo -e "${RED}错误: 原始数据目录不存在: $ORIG_DATA${NC}"
        exit 1
    fi
    
    cd "$PROJECT_ROOT"
    
    echo ""
    echo -e "${MAGENTA}╔══════════════════════════════════════════════════════════════╗${NC}"
    echo -e "${MAGENTA}║                    DreamerV3 实验流程                        ║${NC}"
    echo -e "${MAGENTA}╚══════════════════════════════════════════════════════════════╝${NC}"
    echo ""
    echo -e "${CYAN}原始数据:${NC} $ORIG_DATA"
    echo -e "${CYAN}实验方案:${NC} ${SCHEMES[*]}"
    echo -e "${CYAN}模型大小:${NC} $MODEL_SIZE"
    [ -n "$STEPS" ] && echo -e "${CYAN}训练步数:${NC} $STEPS"
    echo ""
    
    # ========== 阶段 1: 数据转换 ==========
    if [ -z "$TRAIN_ONLY" ]; then
        echo -e "${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
        echo -e "${GREEN}阶段 1/2: 数据转换${NC}"
        echo -e "${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
        echo ""
        
        for scheme in "${SCHEMES[@]}"; do
            echo -e "${BLUE}[转换] $scheme ...${NC}"
            bash "$SCRIPT_DIR/convert_data.sh" "$ORIG_DATA" "$scheme" 2>&1 | sed 's/^/  /'
        done
        
        echo ""
        echo -e "${GREEN}✓ 数据转换完成${NC}"
        echo ""
        
        # 显示生成的数据目录
        echo "生成的数据目录:"
        for scheme in "${SCHEMES[@]}"; do
            local data_dir="${ORIG_DATA}_${scheme}"
            if [ -d "$data_dir" ]; then
                local channels=$(get_channels "$scheme")
                echo "  ✓ $data_dir (${channels}通道)"
            fi
        done
        echo ""
    fi
    
    # 如果只转换，到此结束
    if [ -n "$CONVERT_ONLY" ]; then
        echo -e "${GREEN}数据转换完成（已跳过训练）${NC}"
        exit 0
    fi
    
    # ========== 阶段 2: 训练 ==========
    echo -e "${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo -e "${GREEN}阶段 2/2: 模型训练${NC}"
    echo -e "${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo ""
    
    declare -A LOGDIRS
    
    for scheme in "${SCHEMES[@]}"; do
        local data_dir="${ORIG_DATA}_${scheme}"
        local channels=$(get_channels "$scheme")
        local date_str=$(date +%Y%m%d)
        local logdir="output/runs/${date_str}_${MODEL_SIZE}_${scheme}"
        
        LOGDIRS[$scheme]="$logdir"
        
        if [ ! -d "$data_dir" ]; then
            echo -e "${RED}[跳过] $scheme: 数据目录不存在 $data_dir${NC}"
            continue
        fi
        
        echo -e "${BLUE}[训练] $scheme (${channels}通道)${NC}"
        echo "  数据: $data_dir"
        echo "  输出: $logdir"
        echo ""
        
        # 构建训练命令
        local CMD="python3 training/train_offline.py"
        CMD="$CMD --data-dir $data_dir"
        CMD="$CMD --logdir $logdir"
        CMD="$CMD --image-channels $channels"
        CMD="$CMD --model-size $MODEL_SIZE"
        [ -n "$STEPS" ] && CMD="$CMD --steps $STEPS"
        
        # 执行训练
        echo "  命令: $CMD"
        echo ""
        
        $CMD 2>&1 | sed 's/^/  /'
        
        echo ""
        echo -e "${GREEN}✓ $scheme 训练完成${NC}"
        echo ""
    done
    
    # ========== 总结 ==========
    echo -e "${MAGENTA}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo -e "${MAGENTA}实验完成！${NC}"
    echo -e "${MAGENTA}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo ""
    
    print_header
    for scheme in "${SCHEMES[@]}"; do
        local channels=$(get_channels "$scheme")
        local logdir="${LOGDIRS[$scheme]}"
        local status="✓ 完成"
        
        if [ ! -d "$logdir" ]; then
            status="✗ 失败"
        fi
        
        printf "│ %-12s │ %-8s │ %-42s │\n" "$scheme" "$channels" "$logdir"
    done
    print_footer
    
    echo ""
    echo "下一步:"
    echo "  1. 查看训练日志: tensorboard --logdir output/runs/"
    echo "  2. 部署测试:     ./scripts/launch_deploy.sh --checkpoint <logdir>"
    echo ""
}

main "$@"
