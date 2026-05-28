#!/usr/bin/env bash
set -euo pipefail

# 统一在 scripts 里提供便捷入口：激活虚拟环境后调用 Python 脚本

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
VENV_PATH="$PROJECT_ROOT/.venv_311"
PY_SCRIPT="$PROJECT_ROOT/tools/analysis/plot_pkl_metrics.py"

usage() {
  cat << 'EOF'
用法:
  ./scripts/plot_pkl_metrics.sh --input <pkl或目录> [--only a,b,c] [其他参数...]

说明:
  --only <list>   仅绘制指定字段(逗号分隔)，等价于传给 Python 的 --fields
  --all           绘制全部字段(默认行为)
  --out-dir <dir> 指定输出目录（默认输出到数据文件夹下的 plots/ 子目录）

示例:
  # 输出到数据文件夹下 (默认)
  ./scripts/plot_pkl_metrics.sh --input output/data/multi_20260127_161738

  # 只绘制指定字段
  ./scripts/plot_pkl_metrics.sh --input output/data/multi_20260127_161738 --only reward,goal_distance

  # 指定输出目录
  ./scripts/plot_pkl_metrics.sh --input output/data/multi_20260127_161738 --out-dir output/analysis
EOF
}

EXTRA_ARGS=()
ONLY_FIELDS=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --only)
      ONLY_FIELDS="${2:-}"
      shift 2
      ;;
    --all)
      shift 1
      ;;
    *)
      EXTRA_ARGS+=("$1")
      shift 1
      ;;
  esac
done

if [ ! -f "$PY_SCRIPT" ]; then
  echo "❌ 找不到脚本: $PY_SCRIPT"
  exit 1
fi

if [ -f "$VENV_PATH/bin/activate" ]; then
  # shellcheck source=/dev/null
  source "$VENV_PATH/bin/activate"
else
  echo "❌ 虚拟环境不存在: $VENV_PATH"
  echo "请先运行: ./scripts/offline_setup_env.sh"
  exit 1
fi

if [ -n "$ONLY_FIELDS" ]; then
  EXTRA_ARGS+=(--fields "$ONLY_FIELDS")
fi

python "$PY_SCRIPT" "${EXTRA_ARGS[@]}"
