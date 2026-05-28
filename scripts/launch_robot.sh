#!/bin/bash
# ===========================================
# Jackal 机器人启动脚本
# ===========================================
#
# 启动底盘驱动和传感器驱动
#
# 使用方法:
#   ./scripts/launch_robot.sh

set -e

# ===========================================
# Python 环境检测
# ===========================================
check_python_env() {
    # 检查是否有虚拟环境激活
    if [ -n "$VIRTUAL_ENV" ]; then
        echo "⚠ 检测到虚拟环境已激活: $VIRTUAL_ENV"
        echo "  ROS2 需要系统 Python 3.10，正在退出虚拟环境..."
        deactivate 2>/dev/null || true
    fi
    
    # 检查 python3 路径
    PYTHON_PATH=$(which python3 2>/dev/null)
    if [[ "$PYTHON_PATH" != "/usr/bin/python3" ]]; then
        echo "❌ 错误: Python 路径不正确"
        echo "   当前: $PYTHON_PATH"
        echo "   期望: /usr/bin/python3"
        echo ""
        echo "请在新终端中运行此脚本，或先执行: deactivate"
        exit 1
    fi
    
    # 检查 Python 版本
    PYTHON_VERSION=$(python3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
    if [[ "$PYTHON_VERSION" != "3.10" ]]; then
        echo "❌ 错误: Python 版本不正确"
        echo "   当前: Python $PYTHON_VERSION"
        echo "   期望: Python 3.10"
        exit 1
    fi
    
    echo "✓ Python 环境检测通过 ($PYTHON_PATH, Python $PYTHON_VERSION)"
}

check_python_env

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

NAMESPACE="j100_0000"

# 解析参数
while [[ $# -gt 0 ]]; do
    case $1 in
        --namespace)
            NAMESPACE="$2"
            shift 2
            ;;
        -h|--help)
            echo "使用方法: $0 [选项]"
            echo ""
            echo "选项:"
            echo "  --namespace NS 指定命名空间 (默认: j100_0000)"
            echo "  -h, --help     显示帮助"
            echo ""
            echo "RViz 可视化请使用: ./scripts/launch_rviz.sh"
            exit 0
            ;;
        *)
            echo "未知参数: $1"
            exit 1
            ;;
    esac
done

echo "=========================================="
echo "  Jackal 机器人启动"
echo "=========================================="
echo "  命名空间: $NAMESPACE"
echo "=========================================="
echo ""

# 激活 ROS2 环境
source /opt/ros/humble/setup.bash

# Clearpath 环境
if [ -f /etc/clearpath/setup.bash ]; then
    source /etc/clearpath/setup.bash
    echo "✓ Clearpath 环境已加载"
fi

# 本地工作空间
if [ -f "$PROJECT_ROOT/colcon_ws/install/setup.bash" ]; then
    source "$PROJECT_ROOT/colcon_ws/install/setup.bash"
    echo "✓ 本地工作空间已加载"
fi

echo ""

# 检查 launch 文件是否存在
PLATFORM_LAUNCH="/etc/clearpath/platform/launch/platform-service.launch.py"
SENSORS_LAUNCH="/etc/clearpath/sensors/launch/sensors-service.launch.py"

if [ ! -f "$PLATFORM_LAUNCH" ]; then
    echo "⚠ 底盘驱动未找到: $PLATFORM_LAUNCH"
fi

if [ ! -f "$SENSORS_LAUNCH" ]; then
    echo "⚠ 传感器驱动未找到: $SENSORS_LAUNCH"
fi

echo "提示: RViz 可视化请在另一个终端运行: ./scripts/launch_rviz.sh"
echo ""

# 启动
ros2 launch jackal_bringup real.launch.py namespace:=$NAMESPACE
