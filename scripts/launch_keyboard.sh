#!/bin/bash
# ===========================================
# 键盘控制启动脚本 (teleop_twist_keyboard)
# ===========================================
#
# 使用方法:
#   ./scripts/launch_keyboard.sh
#
# 操作说明:
#   移动:
#     u    i    o     (左前/前进/右前)
#     j    k    l     (左转/停止/右转)
#     m    ,    .     (左后/后退/右后)
#   
#   速度调节:
#     q/z  : 整体增加/减少 10%
#     w/x  : 仅线速度增加/减少 10%
#     e/c  : 仅角速度增加/减少 10%
#
#   Ctrl+C 退出

set -e

# ===== 速度配置 (可在此修改) =====
LINEAR_SPEED=0.15   # 线速度 (m/s)，与推理配置一致
ANGULAR_SPEED=0.3   # 角速度 (rad/s)，与推理配置一致
# ================================

KEY_REPEAT_TWEAK=${KEY_REPEAT_TWEAK:-1}
KEY_REPEAT_DELAY_MS=${KEY_REPEAT_DELAY_MS:-200}
KEY_REPEAT_RATE_HZ=${KEY_REPEAT_RATE_HZ:-40}

# 退出虚拟环境（如果有）
if [ -n "$VIRTUAL_ENV" ]; then
    deactivate 2>/dev/null || true
fi

OLD_XSET_RATE=""
restore_xset_rate() {
    if [ -n "$OLD_XSET_RATE" ] && command -v xset >/dev/null 2>&1 && [ -n "${DISPLAY:-}" ]; then
        set -- $OLD_XSET_RATE
        xset r rate "$1" "$2" >/dev/null 2>&1 || true
    fi
}

if [ "$KEY_REPEAT_TWEAK" != "0" ] && command -v xset >/dev/null 2>&1 && [ -n "${DISPLAY:-}" ]; then
    OLD_XSET_RATE="$(xset q 2>/dev/null | sed -n 's/.*auto repeat delay:[[:space:]]*\([0-9][0-9]*\)[[:space:]]*repeat rate:[[:space:]]*\([0-9][0-9]*\).*/\1 \2/p' | head -n 1)"
    trap restore_xset_rate EXIT INT TERM
    xset r rate "$KEY_REPEAT_DELAY_MS" "$KEY_REPEAT_RATE_HZ" >/dev/null 2>&1 || true
fi

echo "=========================================="
echo "  Jackal 键盘控制 (teleop_twist_keyboard)"
echo "=========================================="
echo ""
echo "  初始速度: 线速度 ${LINEAR_SPEED} m/s | 角速度 ${ANGULAR_SPEED} rad/s"
echo ""
echo "  移动控制:"
echo "    u    i    o     (左前/前进/右前)"
echo "    j    k    l     (左转/停止/右转)"
echo "    m    ,    .     (左后/后退/右后)"
echo ""
echo "  速度调节:"
echo "    q/z : 整体增加/减少 10%"
echo "    w/x : 仅线速度增加/减少 10%"
echo "    e/c : 仅角速度增加/减少 10%"
echo ""
echo "  Ctrl+C 退出"
echo "=========================================="
echo ""

# 激活 ROS2 环境
source /opt/ros/humble/setup.bash

if [ -f /etc/clearpath/setup.bash ]; then
    source /etc/clearpath/setup.bash
fi

# 检查是否安装
if ! ros2 pkg list 2>/dev/null | grep -q teleop_twist_keyboard; then
    echo "未安装 teleop_twist_keyboard，正在安装..."
    sudo apt update
    sudo apt install -y ros-humble-teleop-twist-keyboard
fi

# 运行 (重映射话题，设置初始速度)
# _speed 和 _turn 是 ROS 参数
ros2 run teleop_twist_keyboard teleop_twist_keyboard \
    --ros-args \
    -r cmd_vel:=/j100_0000/rc_teleop/cmd_vel \
    -p speed:=${LINEAR_SPEED} \
    -p turn:=${ANGULAR_SPEED}
