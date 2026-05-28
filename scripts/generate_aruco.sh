#!/bin/bash
# ===========================================
# 生成 ArUco 标记
# ===========================================
#
# 生成用于目标检测的 ArUco 标记
# 打印标记并贴在目标物体上

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

echo "=========================================="
echo "  生成 ArUco 标记"
echo "=========================================="

# 退出虚拟环境
if [ -n "$VIRTUAL_ENV" ]; then
    deactivate 2>/dev/null || true
fi

# 激活 Python 环境
source /opt/ros/humble/setup.bash
source "$PROJECT_ROOT/.venv_310/bin/activate"

# 输出目录
OUTPUT_DIR="$PROJECT_ROOT/aruco_markers"
mkdir -p "$OUTPUT_DIR"

# 生成标记
python3 << 'EOF'
import cv2
import os

output_dir = os.environ.get('OUTPUT_DIR', 'aruco_markers')
os.makedirs(output_dir, exist_ok=True)

# 使用 4x4_50 字典
aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

print("\n生成 ArUco 标记...")
print(f"输出目录: {output_dir}")
print()

# 生成 ID 0-4 的标记
for marker_id in range(5):
    # 生成标记图像
    marker_image = cv2.aruco.generateImageMarker(aruco_dict, marker_id, 400)
    
    # 添加白色边框（便于打印和检测）
    border_size = 50
    bordered = cv2.copyMakeBorder(
        marker_image, 
        border_size, border_size, border_size, border_size,
        cv2.BORDER_CONSTANT, 
        value=255
    )
    
    # 添加标签
    cv2.putText(bordered, f"ID: {marker_id}", (border_size, bordered.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, 0, 2)
    
    # 保存
    filename = f"{output_dir}/aruco_id{marker_id}.png"
    cv2.imwrite(filename, bordered)
    print(f"  ✓ {filename}")

print()
print("=" * 50)
print("使用说明:")
print("  1. 打印 aruco_id0.png（推荐 10x10 cm）")
print("  2. 贴在目标物体（灭火器）上")
print("  3. 在配置文件中启用 ArUco:")
print("     enable_aruco: true")
print("     aruco_target_ids: [0]")
print("=" * 50)
EOF

echo ""
echo "标记已保存到: $OUTPUT_DIR/"
echo ""
ls -la "$OUTPUT_DIR/"
