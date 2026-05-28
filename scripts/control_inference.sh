#!/bin/bash
#
# 推理控制脚本
# 用于控制 JAX 推理服务器的暂停/恢复
#

# 查找推理服务器进程
find_inference_pid() {
    pgrep -f "inference_server.py" | head -1
}

# 显示帮助
show_help() {
    echo "========================================"
    echo "  JAX 推理控制脚本"
    echo "========================================"
    echo ""
    echo "用法: $0 [命令]"
    echo ""
    echo "命令:"
    echo "  toggle, t   - 暂停/恢复推理"
    echo "  pause, p    - 暂停推理 (与 toggle 相同)"
    echo "  resume, r   - 恢复推理 (与 toggle 相同)"  
    echo "  reset       - 重置回合"
    echo "  status, s   - 显示进程状态"
    echo "  help, h     - 显示帮助"
    echo ""
    echo "快捷用法:"
    echo "  $0          - 无参数时切换暂停/恢复状态"
    echo ""
}

# 主逻辑
main() {
    local cmd="${1:-toggle}"
    local pid=$(find_inference_pid)
    
    if [ -z "$pid" ]; then
        echo "❌ 未找到推理服务器进程"
        echo "请先启动: bash scripts/launch_deploy.sh --checkpoint <path>"
        exit 1
    fi
    
    case "$cmd" in
        toggle|t|pause|p|resume|r)
            echo "发送 SIGUSR1 到进程 $pid (切换暂停/恢复)..."
            kill -SIGUSR1 "$pid"
            echo "✓ 命令已发送"
            ;;
        reset)
            echo "发送 SIGUSR2 到进程 $pid (重置回合)..."
            kill -SIGUSR2 "$pid"
            echo "✓ 命令已发送"
            ;;
        status|s)
            echo "推理服务器进程: PID=$pid"
            ps -p "$pid" -o pid,stat,time,cmd --no-headers
            ;;
        help|h|-h|--help)
            show_help
            ;;
        *)
            echo "未知命令: $cmd"
            show_help
            exit 1
            ;;
    esac
}

main "$@"
