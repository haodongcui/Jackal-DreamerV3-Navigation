#!/bin/bash
# ===========================================
# RViz 可视化启动脚本
# ===========================================
#
# 使用 clearpath_viz 启动 RViz 可视化
#
# 使用方法:
#   ./scripts/launch_rviz.sh
#   ./scripts/launch_rviz.sh --config jackal   # 使用自定义配置

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

NAMESPACE="j100_0000"
RVIZ_CONFIG="$PROJECT_ROOT/colcon_ws/src/jackal_bringup/rviz/jackal.rviz"

# 解析参数
while [[ $# -gt 0 ]]; do
    case $1 in
        --namespace)
            NAMESPACE="$2"
            shift 2
            ;;
        --config)
            RVIZ_CONFIG="$2"
            shift 2
            ;;
        -h|--help)
            echo "使用方法: $0 [选项]"
            echo ""
            echo "选项:"
            echo "  --namespace NS  指定命名空间 (默认: j100_0000)"
            echo "  --config NAME   指定 RViz 配置 (默认: robot.rviz)"
            echo "                  可选: jackal (使用自定义配置)"
            echo "  -h, --help      显示帮助"
            exit 0
            ;;
        *)
            echo "未知参数: $1"
            exit 1
            ;;
    esac
done

echo "=========================================="
echo "  Jackal RViz 可视化"
echo "=========================================="
echo "  命名空间: $NAMESPACE"
if [ -n "$RVIZ_CONFIG" ]; then
    echo "  配置文件: $RVIZ_CONFIG"
fi
echo "=========================================="
echo ""

# 先退出任何已激活的虚拟环境
if [ -n "$VIRTUAL_ENV" ]; then
    echo "退出已激活的虚拟环境: $VIRTUAL_ENV"
    deactivate 2>/dev/null || true
fi

# 激活 ROS2 环境
source /opt/ros/humble/setup.bash

# Clearpath 环境
if [ -f /etc/clearpath/setup.bash ]; then
    source /etc/clearpath/setup.bash
fi

# 本地工作空间（用于自定义 rviz 配置）
if [ -f "$PROJECT_ROOT/colcon_ws/install/setup.bash" ]; then
    source "$PROJECT_ROOT/colcon_ws/install/setup.bash"
fi

if [ -n "$RVIZ_CONFIG" ]; then
    CONFIG_ARG="config:=$RVIZ_CONFIG"
else
    CONFIG_ARG=""
fi

# 启动 clearpath_viz
ros2 launch clearpath_viz view_robot.launch.py \
    namespace:=$NAMESPACE \
    setup_path:=/etc/clearpath/ \
    $CONFIG_ARG
