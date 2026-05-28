#!/bin/bash
# ============================================================
# Checkpoint 管理工具
# ============================================================
#
# 用法: ./scripts/ckpt.sh <命令> [参数...]
#
# 命令:
#   list [训练目录]     列出可用的checkpoint
#   extract <目录> <步数M>  提取指定步数的checkpoint
#   push <checkpoint> [目标]  推送到小车
#   pull [checkpoint] [服务器]  从服务器拉取
#   clean <目录> [保留数]   清理旧checkpoint
#
# 例如:
#   ./scripts/ckpt.sh list                                    # 列出deploy目录
#   ./scripts/ckpt.sh list output/runs/run_0201_dataset_200w  # 列出训练目录
#   ./scripts/ckpt.sh extract output/runs/run_0201_dataset_200w 10       # 提取10M步到 runs/run_0201_dataset_selected/run_0201_dataset_10M
#   ./scripts/ckpt.sh extract output/runs/run_0201_dataset_200w 10 --deploy  # 同时输出到 deploy
#   ./scripts/ckpt.sh push run_xxx_20M                        # 推送到小车
#   ./scripts/ckpt.sh pull                                    # 从服务器拉取
#   ./scripts/ckpt.sh clean output/runs/run_0201_dataset_200w 3         # 只保留3个
#
# 环境变量:
#   JACKAL_HOST: 小车地址 (默认: jackal@jackal.local)
#   TRAIN_SERVER: 服务器地址 (默认: 需要设置)

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

# 默认配置
JACKAL_HOST="${JACKAL_HOST:-jackal@jackal.local}"
TRAIN_SERVER="${TRAIN_SERVER:-}"
DEPLOY_DIR="$PROJECT_ROOT/output/deploy"
RUNS_DIR="$PROJECT_ROOT/output/runs"

# 颜色
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# ============================================================
# 辅助函数
# ============================================================

print_header() {
    echo ""
    echo -e "${BLUE}===========================================${NC}"
    echo -e "${BLUE}  $1${NC}"
    echo -e "${BLUE}===========================================${NC}"
}

print_success() {
    echo -e "${GREEN}✓ $1${NC}"
}

print_error() {
    echo -e "${RED}✗ $1${NC}"
}

print_warning() {
    echo -e "${YELLOW}⚠ $1${NC}"
}

get_steps() {
    local step_file="$1"
    python3 -c "import pickle; print(pickle.load(open('$step_file', 'rb')))" 2>/dev/null || echo "0"
}

format_steps() {
    local steps=$1
    local steps_w=$((steps / 10000))
    local steps_m=$(echo "scale=1; $steps / 1000000" | bc 2>/dev/null || echo "?")
    echo "${steps_w}w (${steps_m}M)"
}

to_abs_path() {
    local path="$1"
    if [[ "$path" != /* ]]; then
        echo "$PROJECT_ROOT/$path"
    else
        echo "$path"
    fi
}

# ============================================================
# list - 列出checkpoint
# ============================================================
cmd_list() {
    local target="$1"
    
    if [ -z "$target" ]; then
        # 列出 deploy 目录
        print_header "可部署的 Checkpoint"
        echo ""
        if [ -d "$DEPLOY_DIR" ] && [ "$(ls -A $DEPLOY_DIR 2>/dev/null)" ]; then
            printf "%-45s %10s %15s\n" "名称" "大小" "步数"
            echo "----------------------------------------------------------------------"
            for d in "$DEPLOY_DIR"/*/; do
                if [ -d "$d" ]; then
                    name=$(basename "$d")
                    size=$(du -sh "$d" 2>/dev/null | cut -f1)
                    step_file=$(ls "$d"/ckpt/*/step.pkl 2>/dev/null | head -1)
                    if [ -f "$step_file" ]; then
                        steps=$(get_steps "$step_file")
                        steps_fmt=$(format_steps $steps)
                    else
                        steps_fmt="-"
                    fi
                    printf "%-45s %10s %15s\n" "$name" "$size" "$steps_fmt"
                fi
            done
        else
            echo "  (空)"
        fi
        echo ""
        echo "提示: ./scripts/ckpt.sh list <训练目录> 查看训练目录的checkpoint"
    else
        # 列出指定训练目录
        target=$(to_abs_path "$target")
        local ckpt_dir="$target/ckpt"
        
        if [ ! -d "$ckpt_dir" ]; then
            ckpt_dir="$target"  # 可能直接传入了ckpt目录
        fi
        
        if [ ! -d "$ckpt_dir" ]; then
            print_error "目录不存在: $target"
            exit 1
        fi
        
        print_header "训练目录 Checkpoint"
        echo "目录: $target"
        echo ""
        
        printf "%-25s %15s %15s\n" "Checkpoint" "Steps" "约"
        echo "------------------------------------------------------"
        
        for ckpt_subdir in "$ckpt_dir"/*/; do
            if [ -f "$ckpt_subdir/step.pkl" ]; then
                name=$(basename "$ckpt_subdir")
                steps=$(get_steps "$ckpt_subdir/step.pkl")
                steps_fmt=$(format_steps $steps)
                printf "%-25s %15s %15s\n" "$name" "$steps" "$steps_fmt"
            fi
        done | sort -t'|' -k2 -n
        
        echo ""
        count=$(ls -d "$ckpt_dir"/*/ 2>/dev/null | wc -l)
        echo "总共 $count 个checkpoint"
    fi
}

# ============================================================
# extract - 提取指定步数的checkpoint（输出到 runs/xxx_selected/xxx_XXM）
# ============================================================
cmd_extract() {
    local run_dir="$1"
    local target_m="$2"
    local also_deploy=false
    shift 2 2>/dev/null || true
    while [[ $# -gt 0 ]]; do
        if [[ "$1" == "--deploy" ]]; then
            also_deploy=true
            shift
        else
            shift
        fi
    done
    
    if [ -z "$run_dir" ] || [ -z "$target_m" ]; then
        echo "用法: ./scripts/ckpt.sh extract <训练目录> <目标步数M> [--deploy]"
        echo ""
        echo "输出: output/runs/<run名>_selected/<run名>_XXM/ (与 runs 目录结构一致)"
        echo "      --deploy 时同时复制到 output/deploy/<run名>_XXM/"
        echo ""
        echo "例如: ./scripts/ckpt.sh extract output/runs/run_0201_dataset_200w 10"
        exit 1
    fi
    
    run_dir=$(to_abs_path "$run_dir")
    local ckpt_dir="$run_dir/ckpt"
    
    if [ ! -d "$ckpt_dir" ]; then
        print_error "checkpoint目录不存在: $ckpt_dir"
        exit 1
    fi
    
    # 找到最接近目标步数的checkpoint
    local target_steps=$((target_m * 1000000))
    local best_ckpt=""
    local best_steps=0
    local best_diff=999999999999
    
    for ckpt_subdir in "$ckpt_dir"/*/; do
        if [ -f "$ckpt_subdir/step.pkl" ]; then
            steps=$(get_steps "$ckpt_subdir/step.pkl")
            [ -z "$steps" ] && steps=0
            # 跳过 step=0 的初始 checkpoint（除非目标就是 0）
            [ "$target_steps" -gt 0 ] && [ "${steps:-0}" -eq 0 ] && continue
            diff=$((steps - target_steps))
            if [ $diff -lt 0 ]; then diff=$((-diff)); fi
            
            if [ $diff -lt $best_diff ]; then
                best_diff=$diff
                best_ckpt=$(basename "$ckpt_subdir")
                best_steps=$steps
            fi
        fi
    done
    
    if [ -z "$best_ckpt" ]; then
        print_error "未找到合适的checkpoint"
        exit 1
    fi
    
    local actual_m=$((best_steps / 1000000))
    local actual_w=$((best_steps / 10000))
    
    # 目录命名：与 offline_train.sh 一致，保留 _vel / _100m 等后缀
    # run_0201_dataset_200w -> run_0201_dataset_20M
    # run_0205_dataset_200w_vel -> run_0205_dataset_vel_20M
    local base_name=$(basename "$run_dir")
    base_name="${base_name%_all}"  # 兼容旧的 _all 后缀（如果有）
    local base_without_step
    base_without_step=$(echo "$base_name" | sed 's/_[0-9]*w$//')
    local subdir_name="${base_without_step}_${actual_m}M"
    local selected_parent="${base_name}_selected"
    local output_dir="$RUNS_DIR/$selected_parent/$subdir_name"
    
    print_header "提取 Checkpoint"
    echo "目标: ${target_m}M 步"
    echo "实际: $best_steps 步 (${actual_w}w / ${actual_m}M)"
    echo "来源: $best_ckpt"
    echo "输出: $output_dir"
    $also_deploy && echo "同时: $DEPLOY_DIR/$subdir_name"
    echo ""
    
    # 创建并复制到 runs/xxx_selected/xxx_XXM
    mkdir -p "$output_dir/ckpt"
    cp -r "$ckpt_dir/$best_ckpt" "$output_dir/ckpt/"
    echo "$best_ckpt" > "$output_dir/ckpt/latest"
    
    # 复制 config 与 train_meta，便于部署时自动检测通道数/use_velocity
    [ -f "$run_dir/config.yaml" ] && cp "$run_dir/config.yaml" "$output_dir/"
    [ -f "$run_dir/train_meta.json" ] && cp "$run_dir/train_meta.json" "$output_dir/"
    
    print_success "提取完成！"
    echo ""
    echo "大小: $(du -sh "$output_dir" | cut -f1)"
    echo ""
    echo "部署: ./scripts/launch_deploy.sh --checkpoint output/runs/$selected_parent/$subdir_name"
    
    if $also_deploy; then
        mkdir -p "$DEPLOY_DIR/$subdir_name/ckpt"
        cp -r "$ckpt_dir/$best_ckpt" "$DEPLOY_DIR/$subdir_name/ckpt/"
        echo "$best_ckpt" > "$DEPLOY_DIR/$subdir_name/ckpt/latest"
        [ -f "$run_dir/config.yaml" ] && cp "$run_dir/config.yaml" "$DEPLOY_DIR/$subdir_name/"
        [ -f "$run_dir/train_meta.json" ] && cp "$run_dir/train_meta.json" "$DEPLOY_DIR/$subdir_name/"
        echo ""
        echo "已复制到 deploy: ./scripts/launch_deploy.sh --checkpoint output/deploy/$subdir_name"
    fi
}

# ============================================================
# push - 推送到小车
# ============================================================
cmd_push() {
    local ckpt_name="$1"
    local target="${2:-$JACKAL_HOST}"
    
    if [ -z "$ckpt_name" ]; then
        echo "用法: ./scripts/ckpt.sh push <checkpoint名称> [目标主机]"
        echo ""
        echo "可用的checkpoint:"
        cmd_list
        exit 1
    fi
    
    local ckpt_path="$DEPLOY_DIR/$ckpt_name"
    
    if [ ! -d "$ckpt_path" ]; then
        # 尝试补全路径
        if [ -d "$DEPLOY_DIR/$ckpt_name" ]; then
            ckpt_path="$DEPLOY_DIR/$ckpt_name"
        else
            print_error "Checkpoint不存在: $ckpt_name"
            echo ""
            echo "可用的checkpoint:"
            cmd_list
            exit 1
        fi
    fi
    
    print_header "推送 Checkpoint 到小车"
    echo "Checkpoint: $ckpt_name"
    echo "目标: $target"
    echo "大小: $(du -sh "$ckpt_path" | cut -f1)"
    echo ""
    
    # 压缩
    local archive="/tmp/ckpt_${ckpt_name}.tar.gz"
    echo "压缩中..."
    tar -czf "$archive" -C "$DEPLOY_DIR" "$ckpt_name"
    echo "压缩后: $(du -sh "$archive" | cut -f1)"
    echo ""
    
    # 传输
    echo "传输中..."
    if rsync -avz --progress "$archive" "$target:~/ckpt_deploy.tar.gz"; then
        print_success "传输完成！"
    else
        print_warning "rsync失败，尝试scp..."
        scp "$archive" "$target:~/ckpt_deploy.tar.gz"
        print_success "传输完成！"
    fi
    
    rm -f "$archive"
    
    echo ""
    echo "在小车上执行:"
    echo "  cd ~/jackal_dreamer/output && mkdir -p deploy"
    echo "  tar -xzf ~/ckpt_deploy.tar.gz -C deploy/"
    echo "  rm ~/ckpt_deploy.tar.gz"
}

# ============================================================
# pull - 从服务器拉取
# ============================================================
cmd_pull() {
    local ckpt_name="$1"
    local server="${2:-$TRAIN_SERVER}"
    
    if [ -z "$server" ]; then
        print_error "请设置服务器地址"
        echo ""
        echo "方法1: 环境变量"
        echo "  export TRAIN_SERVER=user@host"
        echo ""
        echo "方法2: 命令行参数"
        echo "  ./scripts/ckpt.sh pull <checkpoint名称> user@host"
        exit 1
    fi
    
    local remote_dir="~/jackal_dreamer/output/deploy"
    
    if [ -z "$ckpt_name" ]; then
        print_header "服务器上可用的 Checkpoint"
        echo "服务器: $server"
        echo ""
        ssh "$server" "ls -la $remote_dir/ 2>/dev/null" || {
            print_error "无法连接服务器或目录不存在"
            exit 1
        }
        echo ""
        echo "用法: ./scripts/ckpt.sh pull <checkpoint名称> [服务器]"
        exit 0
    fi
    
    print_header "从服务器拉取 Checkpoint"
    echo "服务器: $server"
    echo "Checkpoint: $ckpt_name"
    echo ""
    
    mkdir -p "$DEPLOY_DIR"
    
    echo "拉取中..."
    if rsync -avz --progress "$server:$remote_dir/$ckpt_name" "$DEPLOY_DIR/"; then
        print_success "拉取完成！"
    else
        print_warning "rsync失败，尝试scp..."
        scp -r "$server:$remote_dir/$ckpt_name" "$DEPLOY_DIR/"
        print_success "拉取完成！"
    fi
    
    echo ""
    echo "本地路径: $DEPLOY_DIR/$ckpt_name"
    echo ""
    echo "部署命令:"
    echo "  ./scripts/launch_deploy.sh --checkpoint output/deploy/$ckpt_name/ckpt"
}

# ============================================================
# clean - 清理旧checkpoint
# ============================================================
cmd_clean() {
    local run_dir="$1"
    local keep_n="${2:-3}"
    
    if [ -z "$run_dir" ]; then
        echo "用法: ./scripts/ckpt.sh clean <训练目录> [保留数量]"
        echo ""
        echo "例如: ./scripts/ckpt.sh clean output/runs/run_0201_dataset_200w 3"
        exit 1
    fi
    
    run_dir=$(to_abs_path "$run_dir")
    local ckpt_dir="$run_dir/ckpt"
    
    if [ ! -d "$ckpt_dir" ]; then
        print_error "checkpoint目录不存在: $ckpt_dir"
        exit 1
    fi
    
    # 获取所有checkpoint（按时间排序）
    local ckpts=($(ls -dt "$ckpt_dir"/*/ 2>/dev/null | grep -v "latest"))
    local total=${#ckpts[@]}
    
    print_header "清理 Checkpoint"
    echo "目录: $run_dir"
    echo "当前: $total 个"
    echo "保留: $keep_n 个"
    echo ""
    
    if [ $total -le $keep_n ]; then
        print_success "无需清理"
        exit 0
    fi
    
    local delete_n=$((total - keep_n))
    echo "将删除 $delete_n 个旧checkpoint:"
    
    for ((i=keep_n; i<total; i++)); do
        local ckpt="${ckpts[$i]}"
        local size=$(du -sh "$ckpt" | cut -f1)
        echo "  删除: $(basename $ckpt) ($size)"
        rm -rf "$ckpt"
    done
    
    echo ""
    print_success "清理完成！"
    echo "剩余: $(du -sh "$ckpt_dir" | cut -f1)"
}

# ============================================================
# 主入口
# ============================================================

show_help() {
    echo "Checkpoint 管理工具"
    echo ""
    echo "用法: ./scripts/ckpt.sh <命令> [参数...]"
    echo ""
    echo "命令:"
    echo "  list [目录]           列出checkpoint"
    echo "  extract <目录> <步数M> [--deploy]  提取到 runs/xxx_selected/xxx_XXM，可选 --deploy 同时到 deploy"
    echo "  push <名称> [目标]     推送到小车"
    echo "  pull [名称] [服务器]   从服务器拉取"
    echo "  clean <目录> [保留数]  清理旧checkpoint"
    echo ""
    echo "环境变量:"
    echo "  JACKAL_HOST   小车地址 (当前: ${JACKAL_HOST:-未设置})"
    echo "  TRAIN_SERVER  服务器地址 (当前: ${TRAIN_SERVER:-未设置})"
    echo ""
    echo "例如:"
    echo "  ./scripts/ckpt.sh list"
    echo "  ./scripts/ckpt.sh extract output/runs/run_0201_dataset_200w 10"
    echo "  ./scripts/ckpt.sh extract output/runs/run_0201_dataset_200w 10 --deploy"
    echo "  ./scripts/ckpt.sh push run_xxx_20M"
    echo "  ./scripts/ckpt.sh pull run_xxx_2000w"
}

CMD="$1"
shift || true

case "$CMD" in
    list)
        cmd_list "$@"
        ;;
    extract)
        cmd_extract "$@"
        ;;
    push)
        cmd_push "$@"
        ;;
    pull)
        cmd_pull "$@"
        ;;
    clean)
        cmd_clean "$@"
        ;;
    -h|--help|help|"")
        show_help
        ;;
    *)
        print_error "未知命令: $CMD"
        echo ""
        show_help
        exit 1
        ;;
esac
