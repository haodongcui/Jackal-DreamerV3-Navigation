#!/usr/bin/env bash
set -euo pipefail

# bash ./scripts/recalculate_rewards.sh --input output/data/example --output output/data/example_reward

# 便捷入口：激活虚拟环境并重算奖励

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
VENV_PATH="$PROJECT_ROOT/.venv_311"
PY_SCRIPT="$PROJECT_ROOT/training/recalculate_rewards.py"

if [ -f "$VENV_PATH/bin/activate" ]; then
  # shellcheck source=/dev/null
  source "$VENV_PATH/bin/activate"
else
  echo "❌ 虚拟环境不存在: $VENV_PATH"
  echo "请先运行: ./scripts/offline_setup_env.sh"
  exit 1
fi

python "$PY_SCRIPT" "$@"
