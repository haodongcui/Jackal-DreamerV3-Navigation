#!/bin/bash
# ============================================================
# 通用同步工具 - output 目录双向同步
# ============================================================
#
# 用法: ./scripts/sync.sh <命令> [参数...]
#
# 命令:
#   list [local|remote]   列出 output 目录结构
#   push <路径>           上传到服务器
#   pull <路径>           从服务器下载
#   diff                  比较本地和远程差异
#
# 路径支持:
#   output/data/xxx       数据集
#   output/good_data/xxx  筛选后数据
#   output/runs/xxx       训练模型
#   output/deploy/xxx     部署checkpoint
#   output/xxx            任意自定义目录
#
# 环境变量:
#   SYNC_SERVER: 服务器地址 (格式: user@host:path，path 可省略)
#   SYNC_PASS: 密码 (可选，配合 sshpass 使用)
#
# 例如:
#   ./scripts/sync.sh list                         # 列出本地 output
#   ./scripts/sync.sh list remote                  # 列出远程 output
#   ./scripts/sync.sh push output/data/multi_xxx   # 上传数据集
#   ./scripts/sync.sh pull output/runs/run_xxx     # 下载模型
#   ./scripts/sync.sh diff                         # 查看差异

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
OUTPUT_DIR="$PROJECT_ROOT/output"

# ============================================================
# 服务器配置
# ============================================================
DEFAULT_SERVER_PATH="~/jackal_dreamer"

# 解析 SYNC_SERVER 环境变量
if [ -n "${SYNC_SERVER:-}" ]; then
    if [[ "$SYNC_SERVER" == *":"* ]]; then
        SERVER_USER_HOST="${SYNC_SERVER%%:*}"
        SERVER_PATH="${SYNC_SERVER#*:}"
    else
        SERVER_USER_HOST="$SYNC_SERVER"
        SERVER_PATH="$DEFAULT_SERVER_PATH"
    fi
    if [[ "$SERVER_USER_HOST" == *@* ]]; then
        SERVER_USER="${SERVER_USER_HOST%%@*}"
        SERVER_HOST="${SERVER_USER_HOST#*@}"
    else
        SERVER_USER="${SYNC_USER:-$USER}"
        SERVER_HOST="$SERVER_USER_HOST"
    fi
else
    SERVER_USER=""
    SERVER_HOST=""
    SERVER_PATH="$DEFAULT_SERVER_PATH"
fi
SERVER_PASS="${SYNC_PASS:-}"

# 颜色
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
DIM='\033[2m'
NC='\033[0m'

# 选项
DRY_RUN=false
INCLUDE_ALL=false
VERBOSE=false

# ============================================================
# SSH/rsync 封装
# ============================================================

USE_SSHPASS=false
if command -v sshpass &>/dev/null && [ -n "$SERVER_PASS" ]; then
    USE_SSHPASS=true
fi

do_ssh() {
    if $USE_SSHPASS; then
        sshpass -p "$SERVER_PASS" ssh "${SERVER_USER}@${SERVER_HOST}" "$@"
    else
        ssh "${SERVER_USER}@${SERVER_HOST}" "$@"
    fi
}

do_rsync() {
    local extra_args=""
    $DRY_RUN && extra_args="--dry-run"
    $VERBOSE && extra_args="$extra_args -v"
    
    if $USE_SSHPASS; then
        sshpass -p "$SERVER_PASS" rsync -e ssh $extra_args "$@"
    else
        rsync $extra_args "$@"
    fi
}

# ============================================================
# 辅助函数
# ============================================================

print_header() {
    echo ""
    echo -e "${BLUE}===========================================${NC}"
    echo -e "${BLUE}  $1${NC}"
    echo -e "${BLUE}===========================================${NC}"
}

print_success() { echo -e "${GREEN}✓ $1${NC}"; }
print_error() { echo -e "${RED}✗ $1${NC}"; }
print_warning() { echo -e "${YELLOW}⚠ $1${NC}"; }

test_connection() {
    if [ -z "$SERVER_HOST" ]; then
        print_error "未配置服务器。请设置 SYNC_SERVER=user@host:path"
        return 1
    fi
    echo -n "连接服务器... "
    if do_ssh "echo ok" &>/dev/null; then
        echo -e "${GREEN}成功${NC} (${SERVER_USER}@${SERVER_HOST})"
        return 0
    else
        echo -e "${RED}失败${NC}"
        [ ! $USE_SSHPASS ] && echo "提示: 如需密码登录，可设置 SYNC_PASS 并安装 sshpass；推荐使用 SSH key"
        return 1
    fi
}

# 规范化路径 (确保以 output/ 开头的相对路径)
normalize_path() {
    local path="$1"
    path="${path%/}"  # 移除尾部斜杠
    
    # 如果是绝对路径，提取 output/ 之后的部分
    if [[ "$path" == /* ]]; then
        path="${path#*output/}"
        path="output/$path"
    fi
    
    # 确保以 output/ 开头
    if [[ "$path" != output/* ]]; then
        if [[ "$path" == output ]]; then
            path="output"
        else
            path="output/$path"
        fi
    fi
    
    echo "$path"
}

# 获取目录信息 (大小、文件数)
get_dir_info() {
    local dir="$1"
    local size=$(du -sh "$dir" 2>/dev/null | cut -f1 || echo "?")
    local count=$(find "$dir" -type f 2>/dev/null | wc -l || echo "?")
    echo "$size|$count"
}

# ============================================================
# list - 列出目录结构
# ============================================================

list_tree() {
    local base_dir="$1"
    local prefix="$2"
    local depth="${3:-2}"
    
    [ $depth -le 0 ] && return
    
    local items=()
    while IFS= read -r item; do
        [ -n "$item" ] && items+=("$item")
    done < <(ls -1 "$base_dir" 2>/dev/null | sort)
    
    local count=${#items[@]}
    local i=0
    
    for item in "${items[@]}"; do
        i=$((i + 1))
        local path="$base_dir/$item"
        local connector="├──"
        local next_prefix="$prefix│   "
        [ $i -eq $count ] && { connector="└──"; next_prefix="$prefix    "; }
        
        if [ -d "$path" ]; then
            local info=$(get_dir_info "$path")
            local size="${info%%|*}"
            local fcount="${info##*|}"
            echo -e "${prefix}${connector} ${CYAN}${item}/${NC} ${DIM}(${size}, ${fcount} files)${NC}"
            list_tree "$path" "$next_prefix" $((depth - 1))
        else
            local size=$(ls -lh "$path" 2>/dev/null | awk '{print $5}')
            echo -e "${prefix}${connector} ${item} ${DIM}(${size})${NC}"
        fi
    done
}

cmd_list() {
    local target="${1:-local}"
    
    case "$target" in
        local|l)
            print_header "本地 output 目录"
            echo "路径: $OUTPUT_DIR"
            echo ""
            
            if [ ! -d "$OUTPUT_DIR" ]; then
                echo "  (目录不存在)"
                return
            fi
            
            # 列出顶级目录
            for subdir in "$OUTPUT_DIR"/*/; do
                [ -d "$subdir" ] || continue
                local name=$(basename "$subdir")
                local info=$(get_dir_info "$subdir")
                local size="${info%%|*}"
                echo -e "${CYAN}output/${name}/${NC} ${DIM}($size)${NC}"
                
                # 列出子目录（最多显示前8个）
                local count=0
                for item in "$subdir"*/; do
                    [ -d "$item" ] || continue
                    count=$((count + 1))
                    [ $count -gt 8 ] && { echo "    └── ..."; break; }
                    local item_name=$(basename "$item")
                    local item_info=$(get_dir_info "$item")
                    local item_size="${item_info%%|*}"
                    echo -e "    ├── ${item_name} ${DIM}($item_size)${NC}"
                done
                echo ""
            done
            ;;
            
        remote|r)
            test_connection || return 1
            
            print_header "远程 output 目录"
            echo "服务器: ${SERVER_USER}@${SERVER_HOST}:${SERVER_PATH}"
            echo ""
            
            do_ssh "cd $SERVER_PATH && for subdir in output/*/; do
                [ -d \"\$subdir\" ] || continue
                name=\$(basename \"\$subdir\")
                size=\$(du -sh \"\$subdir\" 2>/dev/null | cut -f1)
                echo \"output/\${name}/ (\$size)\"
                
                count=0
                for item in \"\$subdir\"*/; do
                    [ -d \"\$item\" ] || continue
                    count=\$((count + 1))
                    [ \$count -gt 8 ] && { echo '    └── ...'; break; }
                    item_name=\$(basename \"\$item\")
                    item_size=\$(du -sh \"\$item\" 2>/dev/null | cut -f1)
                    echo \"    ├── \$item_name (\$item_size)\"
                done
                echo ''
            done" 2>/dev/null
            ;;
            
        *)
            # 当作路径处理，列出具体目录
            local path=$(normalize_path "$target")
            local local_path="$PROJECT_ROOT/$path"
            
            if [ -d "$local_path" ]; then
                print_header "本地: $path"
                list_tree "$local_path" "" 3
            else
                print_warning "本地不存在: $path"
            fi
            ;;
    esac
}

# ============================================================
# push - 上传到服务器
# ============================================================

cmd_push() {
    # 解析子命令选项
    local input_path=""
    while [[ $# -gt 0 ]]; do
        case "$1" in
            -a|--all) INCLUDE_ALL=true; shift ;;
            -n|--dry-run) DRY_RUN=true; shift ;;
            -v|--verbose) VERBOSE=true; shift ;;
            -*) echo "未知选项: $1"; return 1 ;;
            *) input_path="$1"; shift ;;
        esac
    done
    
    if [ -z "$input_path" ]; then
        echo "用法: ./scripts/sync.sh push <路径>"
        echo ""
        echo "例如:"
        echo "  ./scripts/sync.sh push output/data/multi_xxx"
        echo "  ./scripts/sync.sh push output/good_data/merged_xxx"
        echo ""
        cmd_list local
        return 1
    fi
    
    local rel_path=$(normalize_path "$input_path")
    local local_path="$PROJECT_ROOT/$rel_path"
    local remote_path="${SERVER_PATH}/$rel_path"
    
    if [ ! -e "$local_path" ]; then
        print_error "本地不存在: $local_path"
        return 1
    fi
    
    test_connection || return 1
    
    print_header "上传: $rel_path"
    
    local size=$(du -sh "$local_path" 2>/dev/null | cut -f1)
    echo "本地路径: $local_path"
    echo "远程路径: $remote_path"
    echo "大小: $size"
    $DRY_RUN && echo -e "${YELLOW}[预览模式]${NC}"
    echo ""
    
    # 确保远程父目录存在
    local remote_parent=$(dirname "$remote_path")
    do_ssh "mkdir -p '$remote_parent'"
    
    # 同步
    if [ -d "$local_path" ]; then
        if $INCLUDE_ALL; then
            echo "同步整个目录..."
            do_rsync -az --progress "$local_path/" "${SERVER_USER}@${SERVER_HOST}:$remote_path/"
        else
            # 智能同步：排除大文件（视频、GIF、replay buffer）
            echo "同步目录 (排除视频/GIF/replay)..."
            do_rsync -az --progress \
                --exclude='*.mp4' --exclude='*.avi' --exclude='*.gif' \
                --exclude='replay/' --exclude='scope/' --exclude='plugins/' \
                "$local_path/" "${SERVER_USER}@${SERVER_HOST}:$remote_path/"
        fi
    else
        echo "同步文件..."
        do_rsync -az --progress "$local_path" "${SERVER_USER}@${SERVER_HOST}:$remote_path"
    fi
    
    echo ""
    $DRY_RUN && print_warning "预览完成 (未实际传输)" || print_success "上传完成"
}

# ============================================================
# pull - 从服务器下载
# ============================================================

cmd_pull() {
    # 解析子命令选项
    local input_path=""
    while [[ $# -gt 0 ]]; do
        case "$1" in
            -a|--all) INCLUDE_ALL=true; shift ;;
            -n|--dry-run) DRY_RUN=true; shift ;;
            -v|--verbose) VERBOSE=true; shift ;;
            -*) echo "未知选项: $1"; return 1 ;;
            *) input_path="$1"; shift ;;
        esac
    done
    
    if [ -z "$input_path" ]; then
        echo "用法: ./scripts/sync.sh pull <路径>"
        echo ""
        echo "例如:"
        echo "  ./scripts/sync.sh pull output/runs/run_xxx"
        echo "  ./scripts/sync.sh pull output/deploy/run_xxx_2000w"
        echo ""
        test_connection && cmd_list remote
        return 1
    fi
    
    local rel_path=$(normalize_path "$input_path")
    local local_path="$PROJECT_ROOT/$rel_path"
    local remote_path="${SERVER_PATH}/$rel_path"
    
    test_connection || return 1
    
    # 检查远程是否存在
    if ! do_ssh "test -e '$remote_path'"; then
        print_error "远程不存在: $remote_path"
        return 1
    fi
    
    print_header "下载: $rel_path"
    
    local size=$(do_ssh "du -sh '$remote_path' 2>/dev/null | cut -f1" || echo "?")
    echo "远程路径: $remote_path"
    echo "本地路径: $local_path"
    echo "大小: $size"
    $DRY_RUN && echo -e "${YELLOW}[预览模式]${NC}"
    echo ""
    
    # 确保本地父目录存在
    mkdir -p "$(dirname "$local_path")"
    
    # 判断是目录还是文件
    if do_ssh "test -d '$remote_path'"; then
        mkdir -p "$local_path"
        if $INCLUDE_ALL; then
            echo "下载整个目录..."
            do_rsync -az --progress "${SERVER_USER}@${SERVER_HOST}:$remote_path/" "$local_path/"
        else
            # 智能同步：排除大文件
            echo "下载目录 (排除 replay/scope/plugins)..."
            do_rsync -az --progress \
                --exclude='replay/' --exclude='scope/' --exclude='plugins/' \
                "${SERVER_USER}@${SERVER_HOST}:$remote_path/" "$local_path/"
        fi
    else
        echo "下载文件..."
        do_rsync -az --progress "${SERVER_USER}@${SERVER_HOST}:$remote_path" "$local_path"
    fi
    
    echo ""
    $DRY_RUN && print_warning "预览完成 (未实际下载)" || print_success "下载完成"
}

# ============================================================
# diff - 比较差异
# ============================================================

cmd_diff() {
    test_connection || return 1
    
    print_header "本地 vs 远程 对比"
    echo ""
    
    # 获取远程目录列表
    local remote_dirs=$(do_ssh "cd $SERVER_PATH && find output -maxdepth 2 -type d 2>/dev/null | sort" || true)
    
    printf "%-45s %12s %12s\n" "路径" "本地" "远程"
    echo "─────────────────────────────────────────────────────────────────────────"
    
    # 获取所有目录（合并本地和远程）
    local all_dirs=$(
        find "$OUTPUT_DIR" -maxdepth 2 -type d 2>/dev/null | sed "s|$PROJECT_ROOT/||"
        echo "$remote_dirs"
    ) 
    
    all_dirs=$(echo "$all_dirs" | sort -u | grep -v '^output$' || true)
    
    for dir in $all_dirs; do
        [ -z "$dir" ] && continue
        [[ "$dir" != output/* ]] && continue
        
        local local_path="$PROJECT_ROOT/$dir"
        local remote_path="$SERVER_PATH/$dir"
        
        # 本地状态
        local local_status="-"
        if [ -d "$local_path" ]; then
            local_status=$(du -sh "$local_path" 2>/dev/null | cut -f1)
        fi
        
        # 远程状态
        local remote_status="-"
        if echo "$remote_dirs" | grep -qx "$dir"; then
            remote_status=$(do_ssh "du -sh '$remote_path' 2>/dev/null | cut -f1" || echo "?")
        fi
        
        # 显示
        local color=""
        if [ "$local_status" = "-" ]; then
            color="${YELLOW}"  # 仅远程有
        elif [ "$remote_status" = "-" ]; then
            color="${CYAN}"    # 仅本地有
        else
            color="${GREEN}"   # 两边都有
        fi
        
        printf "${color}%-45s %12s %12s${NC}\n" "$dir" "$local_status" "$remote_status"
    done
    
    echo ""
    echo -e "图例: ${GREEN}两边都有${NC}  ${CYAN}仅本地${NC}  ${YELLOW}仅远程${NC}"
}

# ============================================================
# 主入口
# ============================================================

show_help() {
    cat << 'EOF'
通用同步工具 - output 目录双向同步

用法: ./scripts/sync.sh <命令> [选项] [参数]

命令:
  list [local|remote|路径]   列出目录结构
  push <路径>                上传到服务器
  pull <路径>                从服务器下载  
  diff                       比较本地和远程差异

选项:
  -a, --all       同步全部文件 (含视频/replay等大文件)
  -n, --dry-run   预览模式，不实际传输
  -v, --verbose   显示详细信息
  -h, --help      显示帮助

路径格式:
  output/data/xxx            数据集
  output/good_data/xxx       筛选后数据
  output/runs/xxx            训练模型
  output/deploy/xxx          部署checkpoint
  output/your_folder/xxx     任意自定义目录

示例:
  ./scripts/sync.sh list                           # 列出本地 output
  ./scripts/sync.sh list remote                    # 列出远程 output
  ./scripts/sync.sh list output/runs               # 列出本地 runs 详情
  
  ./scripts/sync.sh push output/data/multi_xxx     # 上传数据集
  ./scripts/sync.sh push output/good_data/         # 上传整个 good_data
  ./scripts/sync.sh push -a output/data/xxx        # 上传含视频/GIF
  
  ./scripts/sync.sh pull output/runs/run_xxx       # 下载模型
  ./scripts/sync.sh pull output/deploy/xxx_2000w   # 下载部署checkpoint
  
  ./scripts/sync.sh diff                           # 查看同步状态

环境变量:
  SYNC_SERVER   服务器地址 (当前: ${SERVER_USER}@${SERVER_HOST})
  SYNC_PASS     密码 (配合 sshpass)

默认排除 (使用 -a 包含):
  push: *.mp4, *.avi, *.gif, replay/, scope/, plugins/
  pull: replay/, scope/, plugins/
EOF
}

# 解析全局选项
while [[ $# -gt 0 ]]; do
    case "$1" in
        -a|--all)
            INCLUDE_ALL=true
            shift
            ;;
        -n|--dry-run)
            DRY_RUN=true
            shift
            ;;
        -v|--verbose)
            VERBOSE=true
            shift
            ;;
        -h|--help)
            show_help
            exit 0
            ;;
        -*)
            # 可能是子命令的选项，保留
            break
            ;;
        *)
            break
            ;;
    esac
done

CMD="${1:-}"
shift || true

case "$CMD" in
    list|ls|l)
        cmd_list "$@"
        ;;
    push|up|upload)
        cmd_push "$@"
        ;;
    pull|down|download)
        cmd_pull "$@"
        ;;
    diff|status|st)
        cmd_diff "$@"
        ;;
    "")
        show_help
        ;;
    *)
        print_error "未知命令: $CMD"
        echo ""
        show_help
        exit 1
        ;;
esac
