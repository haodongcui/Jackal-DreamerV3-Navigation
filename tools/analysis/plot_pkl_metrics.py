#!/usr/bin/env python3
"""
绘制单个或批量 .pkl 回合文件中的指标曲线。

用法示例:
  python scripts/plot_pkl_metrics.py --input output/data/nav_xxx/nav_episode_0000.pkl
  python scripts/plot_pkl_metrics.py --input output/data/nav_xxx --fields reward,goal_distance
"""

import argparse
import json
import os
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot metrics from episode .pkl files")
    parser.add_argument(
        "--input",
        required=True,
        help="输入路径：单个 .pkl 文件或包含多个 .pkl 的目录",
    )
    parser.add_argument(
        "--out-dir",
        default="",
        help="输出目录。默认为空，表示输出到数据文件夹下的 plots/ 子目录",
    )
    parser.add_argument(
        "--fields",
        default="",
        help="只绘制指定字段，逗号分隔。例如: reward,goal_distance",
    )
    parser.add_argument(
        "--max-plots",
        type=int,
        default=0,
        help="每个回合最多绘制多少个字段(0=不限制)",
    )
    parser.add_argument(
        "--include-non1d",
        action="store_true",
        help="尝试绘制非1D数组(会自动展平为1D)，默认跳过",
    )
    return parser.parse_args()


def _list_pkl_files(input_path: Path) -> List[Path]:
    if input_path.is_file():
        return [input_path]
    if input_path.is_dir():
        # 优先查找 data/ 子目录（新目录结构）
        data_subdir = input_path / "data"
        if data_subdir.exists():
            files = sorted(data_subdir.glob("*.pkl"))
            if files:
                return files
        # 兼容旧目录结构（直接在目录下）
        return sorted(input_path.glob("*.pkl"))
    raise FileNotFoundError(f"输入路径不存在: {input_path}")


def _safe_name(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in name)


def _is_numeric_array(x: np.ndarray) -> bool:
    return np.issubdtype(x.dtype, np.number) or np.issubdtype(x.dtype, np.bool_)


def _extract_series(data: Dict, include_non1d: bool) -> Dict[str, np.ndarray]:
    series = {}
    for k, v in data.items():
        if isinstance(v, np.ndarray):
            arr = v
        else:
            try:
                arr = np.array(v)
            except Exception:
                continue
        if arr.ndim == 0:
            continue
        if arr.ndim != 1 and not include_non1d:
            continue
        arr = arr.reshape(-1)
        if not _is_numeric_array(arr):
            continue
        series[k] = arr.astype(float) if arr.dtype != np.bool_ else arr.astype(int)
    return series


def _plot_series(
    out_dir: Path,
    episode_name: str,
    series: Dict[str, np.ndarray],
    fields: Iterable[str],
    max_plots: int,
) -> List[str]:
    out_paths = []
    count = 0
    for key in fields:
        if key not in series:
            continue
        if max_plots and count >= max_plots:
            break
        values = series[key]
        steps = np.arange(len(values))
        plt.figure(figsize=(10, 4))
        plt.plot(steps, values, linewidth=1.2)
        plt.title(f"{episode_name} - {key}")
        plt.xlabel("step")
        plt.ylabel(key)
        plt.tight_layout()
        fname = f"{_safe_name(episode_name)}__{_safe_name(key)}.png"
        out_path = out_dir / fname
        plt.savefig(out_path, dpi=160)
        plt.close()
        out_paths.append(str(out_path))
        count += 1
        if key == "reward":
            cum = np.cumsum(values)
            steps = np.arange(len(cum))
            plt.figure(figsize=(10, 4))
            plt.plot(steps, cum, linewidth=1.2)
            plt.title(f"{episode_name} - reward_cumsum")
            plt.xlabel("step")
            plt.ylabel("reward_cumsum")
            plt.tight_layout()
            fname = f"{_safe_name(episode_name)}__reward_cumsum.png"
            out_path = out_dir / fname
            plt.savefig(out_path, dpi=160)
            plt.close()
            out_paths.append(str(out_path))
    return out_paths


def _write_summary(out_dir: Path, episode_name: str, series: Dict[str, np.ndarray]) -> None:
    summary = {}
    for k, v in series.items():
        summary[k] = {
            "len": int(len(v)),
            "min": float(np.min(v)),
            "max": float(np.max(v)),
            "mean": float(np.mean(v)),
            "sum": float(np.sum(v)),
        }
    with open(out_dir / f"{_safe_name(episode_name)}__summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)


def main() -> None:
    args = parse_args()
    input_path = Path(args.input).expanduser()
    
    # 确定输出根目录
    if args.out_dir:
        # 用户指定了输出目录
        out_root = Path(args.out_dir).expanduser()
        use_data_folder = False
    else:
        # 默认输出到数据文件夹下的 plots/ 子目录
        out_root = None  # 稍后根据每个文件确定
        use_data_folder = True

    fields_filter = [x.strip() for x in args.fields.split(",") if x.strip()]
    files = _list_pkl_files(input_path)
    if not files:
        raise FileNotFoundError(f"未找到 .pkl 文件: {input_path}")

    for pkl_path in files:
        episode_name = pkl_path.stem
        
        if use_data_folder:
            # 输出到数据文件夹下的 plots/<episode> 目录
            # 支持新目录结构: multi_xxx/data/nav_episode.pkl -> multi_xxx/plots/
            # 支持旧目录结构: multi_xxx/nav_episode.pkl -> multi_xxx/plots/
            data_folder = pkl_path.parent
            if data_folder.name == "data":
                # 新目录结构：pkl 在 data/ 子目录下，plots 放到同级 plots/
                out_dir = data_folder.parent / "plots" / _safe_name(episode_name)
            else:
                # 旧目录结构：pkl 直接在数据目录下
                out_dir = data_folder / "plots" / _safe_name(episode_name)
        else:
            # 输出到指定目录: <out_root>/<dataset>/<episode>
            dataset_name = pkl_path.parent.name
            out_dir = out_root / _safe_name(dataset_name) / _safe_name(episode_name)
        
        out_dir.mkdir(parents=True, exist_ok=True)

        with open(pkl_path, "rb") as f:
            import pickle

            data = pickle.load(f)

        series = _extract_series(data, args.include_non1d)
        if not series:
            print(f"[skip] 无可绘制字段: {pkl_path}")
            continue

        fields = fields_filter if fields_filter else series.keys()
        out_paths = _plot_series(out_dir, episode_name, series, fields, args.max_plots)
        _write_summary(out_dir, episode_name, series)
        print(f"[ok] {pkl_path.name} -> {len(out_paths)} plots, out: {out_dir}")


if __name__ == "__main__":
    main()
