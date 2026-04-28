#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

try:
    from scipy import stats
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False

_SCRIPT_DIR = 
MEAN_DIR = 
OUTPUT_CSV = 
INITIAL_BIAS_QUARTILES_CSV = ()

DELTA_VALUES: Optional[List[float]] = None


def initial_bias_mean_early_segment(
    cd: List[float], frac: float
) -> Optional[float]:
    if not isinstance(cd, list) or len(cd) == 0:
        return None
    try:
        arr = np.array(cd, dtype=float)
    except (TypeError, ValueError):
        return None
    L = arr.size
    k = max(1, int(np.ceil(frac * L)))
    return float(np.mean(arr[:k]))


def load_mean_json(filepath: str) -> List[dict]:
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"期望 JSON 为列表，得到 {type(data)}")
    return data


def extract_model_name(filepath: Path) -> str:
    name = filepath.stem
    if name.startswith("incremental_alignment_embedding_"):
        name = name[len("incremental_alignment_embedding_") :]
    return name.split("_")[-1] if "_" in name else name


def load_quartile_csv_rows(csv_path: Path) -> Dict[str, Dict[str, Any]]:
    """file_name -> 行字典（原始字符串值，数值在用时转换）。"""
    if not csv_path.is_file():
        raise FileNotFoundError(f"未找到四分位 CSV: {csv_path}")
    out: Dict[str, Dict[str, Any]] = {}
    with open(csv_path, "r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            fn = (row.get("file_name") or "").strip()
            if not fn or fn.upper() == "NOTE":
                continue
            out[fn] = row
    return out


def parse_outlier_json_indices(s: str) -> Set[int]:
    if not s or not str(s).strip():
        return set()
    out: Set[int] = set()
    for part in str(s).split(";"):
        part = part.strip()
        if not part:
            continue
        try:
            out.add(int(part))
        except ValueError:
            continue
    return out


def nearest_quartile_bin(
    bias: float, q25: float, q50: float, q75: float
) -> Tuple[str, float]:
    candidates = [("q25", q25), ("q50", q50), ("q75", q75)]
    prio = {"q25": 0, "q50": 1, "q75": 2}
    lab, c = min(
        candidates,
        key=lambda t: (abs(bias - t[1]), prio[t[0]]),
    )
    return lab, c


def build_paths_with_bias(
    items: List[dict], early_frac: float
) -> List[dict]:
    paths: List[dict] = []
    for json_index, r in enumerate(items):
        if not isinstance(r, dict) or r.get("error") is not None:
            continue
        diffs = r.get("cumulative_differences")
        if not isinstance(diffs, list) or len(diffs) == 0:
            continue
        try:
            path = np.array(diffs, dtype=float)
        except Exception:
            continue
        ib = initial_bias_mean_early_segment(diffs, early_frac)
        if ib is None:
            continue
        paths.append(
            {
                "x0": float(path[0]),
                "path": path,
                "json_index": int(json_index),
                "initial_bias": float(ib),
            }
        )
    return paths


def compute_reach_ratio_for_paths(
    matched: List[dict],
    delta_values: List[float],
) -> Tuple[Dict[float, float], Dict[float, int], int]:
    total = len(matched)
    reach_ratios: Dict[float, float] = {}
    reach_counts: Dict[float, int] = {}
    for delta in delta_values:
        count = sum(1 for p in matched if np.max(p["path"]) >= delta)
        reach_counts[delta] = count
        reach_ratios[delta] = count / total if total else 0.0
    return reach_ratios, reach_counts, total


def statistical_verify_delta_reach_ratio(
    reach_ratios: Dict[float, float],
    delta_values: List[float],
) -> Optional[Dict]:
    deltas = np.array(delta_values, dtype=float)
    ratios = np.array([reach_ratios[d] for d in delta_values], dtype=float)

    valid_mask = (deltas > 0) & (ratios > 0)
    if not np.any(valid_mask):
        return None

    deltas_valid = deltas[valid_mask]
    ratios_valid = ratios[valid_mask]
    inv_delta_sq = 1.0 / (deltas_valid ** 2)
    n = len(deltas_valid)

    out = {"n_valid": n}

    if SCIPY_AVAILABLE and n >= 3:
        try:
            r, p = stats.pearsonr(ratios_valid, inv_delta_sq)
            out["pearson"] = {"r": float(r), "p_value": float(p)}
        except Exception:
            out["pearson"] = None
        try:
            rho, p = stats.spearmanr(ratios_valid, inv_delta_sq)
            out["spearman"] = {"rho": float(rho), "p_value": float(p)}
        except Exception:
            out["spearman"] = None
    else:
        out["pearson"] = None
        out["spearman"] = None

    if SCIPY_AVAILABLE and n >= 2:
        try:
            log_r = np.log(ratios_valid)
            log_d = np.log(deltas_valid)
            slope, intercept, r_ll, p_ll, stderr = stats.linregress(log_d, log_r)
            df = n - 2
            t_crit = stats.t.ppf(0.975, df) if df > 0 else np.nan
            ci_low = slope - t_crit * stderr
            ci_high = slope + t_crit * stderr
            t_h0 = (slope + 2.0) / stderr if stderr > 0 else np.nan
            p_eq_minus2 = (
                2 * (1 - stats.t.cdf(abs(t_h0), df))
                if df > 0 and not np.isnan(t_h0)
                else np.nan
            )
            out["log_log"] = {
                "slope": float(slope),
                "intercept": float(intercept),
                "slope_se": float(stderr),
                "slope_ci95": (float(ci_low), float(ci_high)),
                "r_value": float(r_ll),
                "p_value_slope_ne_0": float(p_ll),
                "p_value_slope_equals_minus2": float(p_eq_minus2)
                if not np.isnan(p_eq_minus2)
                else None,
            }
        except Exception:
            out["log_log"] = None
    else:
        out["log_log"] = None

    return out


def make_result_row(
    model: str,
    file_name: str,
    segment: str,
    bin_center: Optional[float],
    q25_csv: float,
    q50_csv: float,
    q75_csv: float,
    n_outliers_removed: int,
    n_kept_file: int,
    sample_count: int,
    reach_ratios: Dict[float, float],
    delta_values: List[float],
    stats_result: Optional[Dict],
) -> Dict[str, Any]:
    pearson = stats_result.get("pearson") if stats_result else None
    spearman = stats_result.get("spearman") if stats_result else None
    log_log = stats_result.get("log_log") if stats_result else None
    ci_low, ci_high = (None, None)
    if log_log and log_log.get("slope_ci95") is not None:
        ci_low, ci_high = log_log["slope_ci95"]

    row: Dict[str, Any] = {
        "model": model,
        "file_name": file_name,
        "segment": segment,
        "bin_center": bin_center if bin_center is not None else "",
        "csv_q1_p25": q25_csv,
        "csv_q2_p50": q50_csv,
        "csv_q3_p75": q75_csv,
        "n_outliers_removed": n_outliers_removed,
        "n_kept_after_outlier_drop": n_kept_file,
        "sample_count_segment": sample_count,
        "n_valid": stats_result.get("n_valid") if stats_result else None,
        "pearson_r": pearson.get("r") if pearson else None,
        "pearson_p": pearson.get("p_value") if pearson else None,
        "spearman_rho": spearman.get("rho") if spearman else None,
        "spearman_p": spearman.get("p_value") if spearman else None,
        "loglog_slope": log_log.get("slope") if log_log else None,
        "loglog_slope_se": log_log.get("slope_se") if log_log else None,
        "loglog_ci95_low": ci_low,
        "loglog_ci95_high": ci_high,
        "loglog_p_slope_ne_0": log_log.get("p_value_slope_ne_0") if log_log else None,
        "loglog_p_slope_eq_minus2": log_log.get("p_value_slope_equals_minus2")
        if log_log
        else None,
    }
    for d in delta_values:
        row[f"ratio_delta_{d}"] = reach_ratios.get(d)
    return row


def run(
    mean_dir: Path = MEAN_DIR,
    output_csv: Path = OUTPUT_CSV,
    quartile_csv: Path = INITIAL_BIAS_QUARTILES_CSV,
    delta_values: Optional[List[float]] = DELTA_VALUES,
) -> None:
    mean_path = Path(mean_dir)
    if not mean_path.is_dir():
        raise FileNotFoundError(f"目录不存在: {mean_path}")

    csv_rows = load_quartile_csv_rows(Path(quartile_csv))

    json_files = sorted(mean_path.glob("*.json"))
    if not json_files:
        raise FileNotFoundError(f"在 {mean_path} 下未找到任何 .json 文件")

    if delta_values is None:
        delta_values = [round(x, 3) for x in np.linspace(0.05, 0.95, 19)]

    all_rows: List[Dict[str, Any]] = []

    for jf in json_files:
        row_csv = csv_rows.get(jf.name)
        if not row_csv:
            print(f"跳过 {jf.name}: 在 {quartile_csv.name} 中无对应 file_name 行")
            continue

        try:
            q25 = float(row_csv["q1_p25"])
            q50 = float(row_csv["q2_p50"])
            q75 = float(row_csv["q3_p75"])
            early_frac = float(row_csv.get("early_fraction") or 0.05)
        except (KeyError, TypeError, ValueError) as e:
            print(f"跳过 {jf.name}: CSV 分位数解析失败: {e}")
            continue

        out_idx = parse_outlier_json_indices(
            str(row_csv.get("tukey_outlier_json_list_idx") or "")
        )
        n_out = len(out_idx)

        try:
            items = load_mean_json(str(jf))
        except Exception as e:
            print(f"跳过 {jf.name}: {e}")
            continue

        model = extract_model_name(jf)
        paths_all = build_paths_with_bias(items, early_frac)
        kept = [p for p in paths_all if p["json_index"] not in out_idx]
        n_kept = len(kept)

        print(f"\n{'='*60}")
        print(f"文件: {jf.name}  |  模型: {model}")
        print(
            f"有效轨迹(可算初始偏差): {len(paths_all)}  |  "
            f"CSV 记录剔除异常: {n_out} 条  |  分析用样本: {n_kept}"
        )
        print(f"分箱中心(来自 CSV): Q1={q25:.6g}  Q2={q50:.6g}  Q3={q75:.6g}")

        def run_segment(label: str, subset: List[dict], center: Optional[float]) -> None:
            rr, _, n_s = compute_reach_ratio_for_paths(subset, delta_values)
            st = statistical_verify_delta_reach_ratio(rr, delta_values)
            all_rows.append(
                make_result_row(
                    model,
                    jf.name,
                    label,
                    center,
                    q25,
                    q50,
                    q75,
                    n_out,
                    n_kept,
                    n_s,
                    rr,
                    delta_values,
                    st,
                )
            )
            ll = st.get("log_log") if st else None
            slope = ll.get("slope") if ll else None
            print(
                f"  [{label}] n={n_s}  "
                f"loglog_slope={slope if slope is not None else 'N/A'}"
            )

        # 1) 总结果（剔除异常后全体）
        print("--- 总结果（剔除 Tukey 异常后，不分箱）---")
        run_segment("all_after_outlier_drop", kept, None)

        # 2) 最近分位分箱
        print("--- 按初始偏差距 Q1/Q2/Q3 最近分箱 ---")
        by_bin: Dict[str, List[dict]] = {"q25": [], "q50": [], "q75": []}
        for p in kept:
            lab, _c = nearest_quartile_bin(p["initial_bias"], q25, q50, q75)
            by_bin[lab].append(p)

        for lab, center in [("q25", q25), ("q50", q50), ("q75", q75)]:
            subset = by_bin[lab]
            print(f"--- 箱 {lab} (中心={center:.6g}) ---")
            run_segment(f"bin_nearest_{lab}", subset, center)

    if not all_rows:
        print("没有可输出的数据，退出")
        return

    base_headers = [
        "model",
        "file_name",
        "segment",
        "bin_center",
        "csv_q1_p25",
        "csv_q2_p50",
        "csv_q3_p75",
        "n_outliers_removed",
        "n_kept_after_outlier_drop",
        "sample_count_segment",
        "n_valid",
        "pearson_r",
        "pearson_p",
        "spearman_rho",
        "spearman_p",
        "loglog_slope",
        "loglog_slope_se",
        "loglog_ci95_low",
        "loglog_ci95_high",
        "loglog_p_slope_ne_0",
        "loglog_p_slope_eq_minus2",
    ]
    headers = base_headers + [f"ratio_delta_{d}" for d in delta_values]

    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        slim = [{k: r.get(k) for k in headers} for r in all_rows]
        writer.writerows(slim)

        nw = csv.writer(f)
        nw.writerow([])

    print(f"\nCSV 已保存: {out_path.resolve()}")


def main() -> None:
    run()


if __name__ == "__main__":
    main()
