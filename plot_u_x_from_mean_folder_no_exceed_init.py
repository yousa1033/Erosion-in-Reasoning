#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import contextlib
import csv
import io
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

import plot_initial_bias_violin_math_finance_paper as bias_paper
import plot_u_x_from_mean_folder as base
from simulator_with_initial_bias import (
    _x0_from_path,
    simulate_path_with_real_data,
    solve_u_x_with_real_data,
)

_SCRIPT_DIR = Path(__file__).resolve().parent

# 与主脚本对齐；可在此单独改输出路径而不动主文件
MEAN_DIR = base.MEAN_DIR
INITIAL_BIAS_QUARTILES_CSV = base.INITIAL_BIAS_QUARTILES_CSV
NUM_X_POINTS = base.NUM_X_POINTS
DELTA_THRESHOLDS = base.DELTA_THRESHOLDS
Delta_t = base.Delta_t
X_TOLERANCE = base.X_TOLERANCE
INITIAL_FRAC_FALLBACK = base.INITIAL_FRAC_FALLBACK

OUTPUT_PNG = 
OUTPUT_STATS_CSV = 

U_INIT_MODE = "rhs_only_no_exceed_init"

# 画布物理尺寸（英寸）：宽 ≈ A4 短边；高 ≈ A4 长边的一半 × 系数（略小于 1）
_MM_PER_IN = 25.4
A4_MM_W = 210.0
A4_MM_H = 297.0
FIG_WIDTH_IN = A4_MM_W / _MM_PER_IN
# 高 = (297/2) mm 再略缩小；FIG_HEIGHT_VS_A4_LONG_HALF=1 即恰好半张长边
FIG_HEIGHT_VS_A4_LONG_HALF = 0.94
FIG_HEIGHT_IN = (
    (A4_MM_H / 2.0) * FIG_HEIGHT_VS_A4_LONG_HALF / _MM_PER_IN
)

# 所有子图 y 轴统一范围（u 与超过阈值比例均在 [0,1]）
Y_AXIS_LO = 0.0
Y_AXIS_HI = 1.0

# 出图：与 plot_initial_bias_violin_math_finance_paper 一致的字号
FS_TICK = 8
FS_AXIS_LABEL = 9
FS_TITLE = 10
FS_LEGEND = 9


def _setup_plot_fonts() -> None:
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = [
        "Arial",
        "Helvetica",
        "Liberation Sans",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42


def model_display_label(slug: str) -> str:
    c = bias_paper.MATH_SLUG_TO_CANON.get(slug)
    if c is None:
        c = bias_paper.FINANCE_SLUG_TO_CANON.get(slug)
    if c is None:
        c = slug
    return bias_paper.CANONICAL_LABEL.get(c, slug)


def stats_row_to_flat_csv_dict(s: Dict[str, Any]) -> Dict[str, Any]:
    row = base.stats_row_to_flat_csv_dict(s)
    row["u_initialization"] = U_INIT_MODE
    return row


def compute_one_model(
    mean_json_path: str,
    csv_row: Dict[str, str],
    delta_threshold: float,
    quiet_solver: bool = True,
):
    mean_path = Path(mean_json_path)
    try:
        early_frac = float(csv_row.get("early_fraction") or INITIAL_FRAC_FALLBACK)
    except (TypeError, ValueError) as e:
        print(f"  CSV 字段解析失败 (early_fraction): {e}")
        return None

    real_paths = base.load_mean_and_build_real_paths(str(mean_path))
    if len(real_paths) == 0:
        return None

    real_paths, n_removed = base.filter_real_paths_by_csv_outliers(real_paths, csv_row)
    if len(real_paths) == 0:
        print(f"  剔除 CSV 异常后无剩余路径，跳过")
        return None

    x0_list = [
        _x0_from_path(np.asarray(r["differences"], dtype=float), early_frac)
        for r in real_paths
    ]
    x_min = float(np.min(x0_list)) if x0_list else float("nan")
    x_max = float(np.max(x0_list)) if x0_list else float("nan")
    if not np.isfinite(x_min) or not np.isfinite(x_max) or x_max < x_min:
        print(f"  剔除异常后初始偏差区间无效: [{x_min}, {x_max}]，跳过")
        return None

    if np.isclose(x_min, x_max):
        x_list = np.full(NUM_X_POINTS, x_min, dtype=float)
    else:
        x_list = np.linspace(x_min, x_max, NUM_X_POINTS)

    all_simulated_paths = simulate_path_with_real_data(
        real_paths,
        delta_threshold,
        Delta_t,
        only_exited=False,
        initial_frac=early_frac,
    )
    exceed_ratios = base.compute_exceed_ratios(
        all_simulated_paths, x_list, X_TOLERANCE, initial_frac=early_frac
    )

    # 对照：不在 exceed_ratios 上初始化，由 RHS 起步再迭代
    if quiet_solver:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(
            io.StringIO()
        ):
            u_real = solve_u_x_with_real_data(
                real_paths,
                x_list,
                delta_threshold,
                Delta_t,
                g0=0.0,
                g1=1.0,
                only_exited=False,
                initial_u=None,
                x_tolerance=X_TOLERANCE,
                initial_frac=early_frac,
            )
    else:
        u_real = solve_u_x_with_real_data(
            real_paths,
            x_list,
            delta_threshold,
            Delta_t,
            g0=0.0,
            g1=1.0,
            only_exited=False,
            initial_u=None,
            x_tolerance=X_TOLERANCE,
            initial_frac=early_frac,
        )

    meta = {
        "delta_threshold": float(delta_threshold),
        "x_min_after_outliers": float(x_min),
        "x_max_after_outliers": float(x_max),
        "early_fraction_csv": float(early_frac),
        "n_outliers_removed_csv": int(n_removed),
        "n_paths_used": len(real_paths),
        "u_initialization": U_INIT_MODE,
    }
    return (base.extract_model_name(mean_path), x_list, u_real, exceed_ratios, meta)


def main() -> None:
    mean_dir = Path(MEAN_DIR)
    if not mean_dir.is_dir():
        raise FileNotFoundError(f"目录不存在: {mean_dir}")
    json_files = sorted(mean_dir.glob("*.json"))
    if not json_files:
        raise FileNotFoundError(f"未找到 .json: {mean_dir}")

    quartile_rows = base.load_quartile_csv_rows(Path(INITIAL_BIAS_QUARTILES_CSV))
    results_by_delta: List[Tuple[float, List[tuple]]] = []
    stats_list: List[Dict[str, Any]] = []

    for delta_thr in DELTA_THRESHOLDS:
        print("\n" + "#" * 80)
        print(f"[无 exceed 初始化] DELTA_THRESHOLD = {delta_thr}")
        print("#" * 80)

        results: List[tuple] = []
        for jf in json_files:
            print(f"处理: {jf.name} ...")
            row = quartile_rows.get(jf.name)
            if not row:
                print(f"  跳过：{INITIAL_BIAS_QUARTILES_CSV.name} 中无 file_name={jf.name}")
                continue
            one = compute_one_model(str(jf), row, delta_thr, quiet_solver=True)
            if one is not None:
                results.append(one)
                _name, xl, _u, _e, meta = one
                print(
                    f"  x∈[{meta['x_min_after_outliers']:.6g},{meta['x_max_after_outliers']:.6g}]  "
                    f"early_frac={meta['early_fraction_csv']:.4g}  "
                    f"剔除异常 {meta['n_outliers_removed_csv']} 条，剩余 {meta['n_paths_used']} 条路径"
                )
            else:
                print(f"  跳过（无有效路径或 CSV 无效）")

        if len(results) == 0:
            print(f"δ={delta_thr} 无有效数据，跳过该阈值")
            continue

        results_by_delta.append((float(delta_thr), results))

        print("\n" + "=" * 80)
        print(
            f"u(x) 与 超过阈值比例（DELTA_THRESHOLD={delta_thr}；u 由 RHS 初始化，非 exceed）"
        )
        print("=" * 80)
        for model_name, x_list, u_real, exceed_ratios, meta in results:
            s = base.stats_two_curves_trend(u_real, exceed_ratios)
            s["model"] = model_name
            s["delta_threshold"] = float(delta_thr)
            s["u_initialization"] = U_INIT_MODE
            s["x_min_after_outliers"] = meta.get("x_min_after_outliers")
            s["x_max_after_outliers"] = meta.get("x_max_after_outliers")
            s["n_outliers_removed_csv"] = meta.get("n_outliers_removed_csv")
            s["n_paths_used"] = meta.get("n_paths_used")
            stats_list.append(s)
            if "error" in s:
                print(f"\n【{model_name}】 {s['error']}")
                continue
            pearson = s.get("pearson")
            spearman = s.get("spearman")
            reg = s.get("regress_exceed_on_u")
            print(
                f"\n【{model_name}】 n={s['n']}  "
                f"x∈[{s.get('x_min_after_outliers','?')},{s.get('x_max_after_outliers','?')}]  "
                f"剔除异常={s.get('n_outliers_removed_csv','?')}  保留={s.get('n_paths_used','?')}"
            )
        print("\n" + "=" * 80)

    if len(results_by_delta) == 0:
        print("没有任何 DELTA_THRESHOLD 产生有效数据，退出")
        return

    out_csv = Path(OUTPUT_STATS_CSV)
    csv_rows = [stats_row_to_flat_csv_dict(s) for s in stats_list]
    fieldnames = [
        "delta_threshold",
        "u_initialization",
        "x_tolerance",
        "initial_bias_csv",
        "model",
        "n",
        "error",
        "x_min_after_outliers",
        "x_max_after_outliers",
        "n_outliers_removed_csv",
        "n_paths_used",
        "pearson_r",
        "pearson_p",
        "spearman_rho",
        "spearman_p",
        "regress_slope",
        "regress_intercept",
        "regress_r_squared",
        "regress_p_slope_equals_1",
        "rmse",
        "mae",
        "trend_consistent",
    ]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for row in csv_rows:
            w.writerow(row)
    print(f"统计结果已保存: {out_csv.resolve()}")

    _setup_plot_fonts()

    nrows = len(results_by_delta)
    ncols = max(len(row[1]) for row in results_by_delta)
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(FIG_WIDTH_IN, FIG_HEIGHT_IN),
        squeeze=False,
    )

    for ri, (delta_thr, results) in enumerate(results_by_delta):
        for j in range(ncols):
            ax = axes[ri, j]
            if j >= len(results):
                ax.set_visible(False)
                continue
            model_name, x_list, u_real, exceed_ratios, meta = results[j]
            ax.plot(
                x_list,
                u_real,
                "o-",
                color="red",
                linewidth=1.5,
                markersize=1,
            )
            ax.plot(
                x_list,
                exceed_ratios,
                "s-",
                color="blue",
                linewidth=1.5,
                markersize=1,
            )
            ax.set_ylim(Y_AXIS_LO, Y_AXIS_HI)
            if ri == nrows - 1:
                ax.set_xlabel("Initial Deviation", fontsize=FS_AXIS_LABEL)
            xmin = meta.get("x_min_after_outliers", float("nan"))
            xmax = meta.get("x_max_after_outliers", float("nan"))
            disp = model_display_label(model_name)
            if ri == 0:
                xs = (
                    f"{xmin:.2f}"
                    if isinstance(xmin, (int, float)) and np.isfinite(xmin)
                    else "nan"
                )
                xe = (
                    f"{xmax:.2f}"
                    if isinstance(xmax, (int, float)) and np.isfinite(xmax)
                    else "nan"
                )
                ttl = ax.set_title(
                    f"{disp}",
                    fontsize=FS_TICK,
                )
                ttl.set_multialignment("center")
            if j == 0:
                ax.set_ylabel(f"δ={delta_thr}\nRisk of Overflow", fontsize=FS_AXIS_LABEL)
            # 仅最左列显示 y 轴刻度线与数字；仅最下行保留 x 轴刻度与数字
            _bottom_row = ri == nrows - 1
            ax.tick_params(
                axis="y",
                labelsize=FS_TICK,
                left=(j == 0),
                labelleft=(j == 0),
            )
            ax.tick_params(
                axis="x",
                labelsize=FS_TICK,
                bottom=_bottom_row,
                labelbottom=_bottom_row,
            )
            ax.grid(True, alpha=0.3)

    legend_handles = [
        Line2D(
            [0],
            [0],
            color="red",
            marker="o",
            linestyle="-",
            linewidth=1.5,
            markersize=3,
            label="Theoretical Boundary Overflow Potential Function",
        ),
        Line2D(
            [0],
            [0],
            color="blue",
            marker="s",
            linestyle="-",
            linewidth=1.5,
            markersize=3,
            label="Empirical Overflow Proportion",
        ),
    ]

    d_str = ",".join(str(d) for d, _ in results_by_delta)
    fig.suptitle(
        f"Theoretical vs. Empirical Overflow Risk in LLM Reasoning (Finance Dataset)",
        fontsize=FS_TITLE,
        y=0.92,
    )
    # 底部留白：整图一行两列图例（不占用子图内空间）
    plt.tight_layout(rect=[0, 0.12, 1, 0.96])
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.08),
        ncol=2,
        fontsize=FS_LEGEND,
        framealpha=0.95,
        columnspacing=1.0,
    )
    out_path = Path(OUTPUT_PNG)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"\n已保存: {out_path.resolve()}")


if __name__ == "__main__":
    main()
