#!/bin/bash
#
# 数据转换脚本（自动命名）
#
# 用法:
#   ./scripts/convert_data.sh <原始数据目录> <方案>
#
# 方案:
#   rgb3    - 单帧 RGB (3通道)
#   rgbd4   - 单帧 RGBD (4通道)
#   rgb9    - 3帧 RGB 堆叠 (9通道)
#   rgbd12  - 3帧 RGBD 堆叠 (12通道)  [推荐]
#   rgb12   - 4帧 RGB 堆叠 (12通道)
#   rgbd16  - 4帧 RGBD 堆叠 (16通道)
#   all     - 生成所有方案
#
# 示例:
#   ./scripts/convert_data.sh output/data/nav_20260123_143052 rgbd12
#   ./scripts/convert_data.sh output/data/nav_20260123_143052 all
#

set -e

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# 项目根目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

# 帮助信息
show_help() {
    echo "数据转换脚本（自动命名）"
    echo ""
    echo "用法: $0 <原始数据目录> <方案>"
    echo ""
    echo "方案选项:"
    echo "  rgb3    - 单帧 RGB (3通道)"
    echo "  rgbd4   - 单帧 RGBD (4通道)"
    echo "  rgb9    - 3帧 RGB 堆叠 (9通道)"
    echo "  rgbd12  - 3帧 RGBD 堆叠 (12通道) [推荐]"
    echo "  rgb12   - 4帧 RGB 堆叠 (12通道)"
    echo "  rgbd16  - 4帧 RGBD 堆叠 (16通道)"
    echo "  all     - 生成所有方案"
    echo ""
    echo "示例:"
    echo "  $0 output/data/nav_20260123_143052 rgbd12"
    echo "  $0 output/data/nav_20260123_143052 all"
    echo ""
}

# 转换函数
convert_data() {
    local input_dir="$1"
    local scheme="$2"
    
    # 去掉末尾斜杠
    input_dir="${input_dir%/}"
    
    # 自动生成输出目录名
    local output_dir="${input_dir}_${scheme}"
    
    # 根据方案确定参数
    local mode=""
    local stack_size=""
    local include_depth=""
    
    case "$scheme" in
        rgb3)
            mode="single"
            stack_size="1"
            include_depth=""
            ;;
        rgbd4)
            mode="single"
            stack_size="1"
            include_depth="--include-depth"
            ;;
        rgb9)
            mode="frame_stack"
            stack_size="3"
            include_depth=""
            ;;
        rgbd12)
            mode="frame_stack"
            stack_size="3"
            include_depth="--include-depth"
            ;;
        rgb12)
            mode="frame_stack"
            stack_size="4"
            include_depth=""
            ;;
        rgbd16)
            mode="frame_stack"
            stack_size="4"
            include_depth="--include-depth"
            ;;
        *)
            echo -e "${RED}错误: 未知方案 '$scheme'${NC}"
            return 1
            ;;
    esac
    
    echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo -e "${GREEN}转换方案: ${scheme}${NC}"
    echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo "  输入: $input_dir"
    echo "  输出: $output_dir"
    echo ""
    
    # 检查输出目录是否已存在
    if [ -d "$output_dir" ]; then
        echo -e "${YELLOW}输出目录已存在，跳过: $output_dir${NC}"
        return 0
    fi
    
    # 执行转换
    python3 "$PROJECT_ROOT/training/data_converter.py" \
        "$input_dir" \
        "$output_dir" \
        --mode "$mode" \
        --stack-size "$stack_size" \
        $include_depth
    
    echo -e "${GREEN}✓ 转换完成: $output_dir${NC}"
    echo ""
}

# 主逻辑
main() {
    if [ $# -lt 2 ]; then
        show_help
        exit 1
    fi
    
    local input_dir="$1"
    local scheme="$2"
    
    # 检查输入目录
    if [ ! -d "$input_dir" ]; then
        echo -e "${RED}错误: 输入目录不存在: $input_dir${NC}"
        exit 1
    fi
    
    cd "$PROJECT_ROOT"
    
    echo ""
    echo -e "${GREEN}╔══════════════════════════════════════════════════╗${NC}"
    echo -e "${GREEN}║           数据转换工具 (自动命名)                ║${NC}"
    echo -e "${GREEN}╚══════════════════════════════════════════════════╝${NC}"
    echo ""
    
    if [ "$scheme" = "all" ]; then
        # 转换所有方案
        echo -e "${YELLOW}将生成所有方案的数据...${NC}"
        echo ""
        
        for s in rgb3 rgbd4 rgb9 rgbd12; do
            convert_data "$input_dir" "$s"
        done
        
        echo -e "${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
        echo -e "${GREEN}所有转换完成！${NC}"
        echo -e "${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
        echo ""
        echo "生成的数据目录:"
        ls -d "${input_dir}"_* 2>/dev/null || echo "  (无)"
    else
        convert_data "$input_dir" "$scheme"
    fi
}

main "$@"
