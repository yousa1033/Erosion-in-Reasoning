
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

MEAN_DIR = ""
OUTPUT_CSV = ""
OUTPUT_FIG = ""
OUTPUT_FIG_NO_OUTLIERS = ("")

EARLY_FRACTION = 0.05
TUKEY_IQR_K = 1.5


def load_mean_json(filepath: Path) -> list:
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


def initial_bias_mean_early_segment(
    cd: List[float], frac: float = EARLY_FRACTION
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


def tukey_non_outlier_mask(a: np.ndarray, k: float = TUKEY_IQR_K) -> np.ndarray:
    if a.size == 0:
        return np.array([], dtype=bool)
    q1, q3 = np.percentile(a, [25.0, 75.0])
    iqr = float(q3 - q1)
    low = float(q1 - k * iqr)
    high = float(q3 + k * iqr)
    return (a >= low) & (a <= high)


def filter_tukey_outliers(
    biases: List[float], k: float = TUKEY_IQR_K
) -> Tuple[List[float], int, float, float]:
    if not biases:
        return [], 0, float("nan"), float("nan")
    a = np.asarray(biases, dtype=float)
    q1, q3 = np.percentile(a, [25.0, 75.0])
    iqr = float(q3 - q1)
    low = float(q1 - k * iqr)
    high = float(q3 + k * iqr)
    mask = tukey_non_outlier_mask(a, k=k)
    kept = a[mask].tolist()
    n_drop = int(a.size - np.sum(mask))
    return kept, n_drop, low, high


def collect_file_records(items: list) -> List[Dict[str, object]]:
    out: List[Dict[str, object]] = []
    for json_index, r in enumerate(items):
        if not isinstance(r, dict) or r.get("error") is not None:
            continue
        cd = r.get("cumulative_differences")
        b = initial_bias_mean_early_segment(cd, EARLY_FRACTION)
        if b is None:
            continue
        pid = r.get("problem_id", "")
        if pid is None:
            pid = ""
        else:
            pid = str(pid).strip()
        seq = len(out)
        out.append(
            {
                "bias": float(b),
                "seq_idx": seq,
                "json_index": int(json_index),
                "problem_id": pid,
            }
        )
    return out


def collect_file(items: list) -> List[float]:
    return [float(x["bias"]) for x in collect_file_records(items)]


def quartile_row(
    file_name: str,
    model: str,
    biases: List[float],
    frac: float,
    k_tukey: float = TUKEY_IQR_K,
    tukey_outlier_valid_seq_idx: str = "",
    tukey_outlier_json_list_idx: str = "",
    tukey_outlier_problem_id: str = "",
) -> Dict[str, object]:
    if not biases:
        return {
            "file_name": file_name,
            "model": model,
            "n_paths": 0,
            "early_fraction": frac,
            "min": "",
            "q1_p25": "",
            "q2_p50": "",
            "q3_p75": "",
            "max": "",
            "n_between_q25_q75": "",
            "pct_between_q25_q75": "",
            "tukey_k": k_tukey,
            "tukey_fence_low": "",
            "tukey_fence_high": "",
            "n_outliers_tukey": "",
            "n_after_tukey": "",
            "pct_outliers_tukey": "",
            "tukey_outlier_valid_seq_idx": "",
            "tukey_outlier_json_list_idx": "",
            "tukey_outlier_problem_id": "",
        }
    a = np.array(biases, dtype=float)
    q25 = float(np.percentile(a, 25))
    q75 = float(np.percentile(a, 75))
    n_iqr = int(np.sum((a >= q25) & (a <= q75)))
    n = len(biases)
    _, n_out, low_f, high_f = filter_tukey_outliers(biases, k=k_tukey)
    n_keep = n - n_out
    return {
        "file_name": file_name,
        "model": model,
        "n_paths": n,
        "early_fraction": frac,
        "min": float(np.min(a)),
        "q1_p25": q25,
        "q2_p50": float(np.percentile(a, 50)),
        "q3_p75": q75,
        "max": float(np.max(a)),
        "n_between_q25_q75": n_iqr,
        "pct_between_q25_q75": round(100.0 * n_iqr / n, 4) if n else 0.0,
        "tukey_k": k_tukey,
        "tukey_fence_low": low_f,
        "tukey_fence_high": high_f,
        "n_outliers_tukey": n_out,
        "n_after_tukey": n_keep,
        "pct_outliers_tukey": round(100.0 * n_out / n, 4) if n else 0.0,
        "tukey_outlier_valid_seq_idx": tukey_outlier_valid_seq_idx,
        "tukey_outlier_json_list_idx": tukey_outlier_json_list_idx,
        "tukey_outlier_problem_id": tukey_outlier_problem_id,
    }


def plot_violin(
    by_model: Dict[str, List[float]],
    out_path: Path,
    frac: float,
    title: Optional[str] = None,
) -> None:
    try:
        import platform

        import matplotlib.pyplot as plt
    except ImportError:
        print("未安装 matplotlib，跳过作图。可执行: pip install matplotlib")
        return

    # 尽量显示中文标签（按系统选字体）
    sys_name = platform.system()
    if sys_name == "Darwin":
        plt.rcParams["font.sans-serif"] = [
            "PingFang SC",
            "Heiti TC",
            "STHeiti",
            "Arial Unicode MS",
            "sans-serif",
        ]
    elif sys_name == "Windows":
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "sans-serif"]
    else:
        plt.rcParams["font.sans-serif"] = [
            "Noto Sans CJK SC",
            "WenQuanYi Micro Hei",
            "sans-serif",
        ]
    plt.rcParams["axes.unicode_minus"] = False

    models = sorted(by_model.keys(), key=lambda m: (len(by_model[m]), m), reverse=True)
    models = [m for m in models if by_model[m]]
    if not models:
        print("无数据，跳过作图")
        return

    data = [by_model[m] for m in models]
    fig, ax = plt.subplots(figsize=(max(6.0, 1.2 * len(models)), 4.5))
    parts = ax.violinplot(
        data,
        positions=range(1, len(models) + 1),
        showmeans=True,
        showmedians=True,
        widths=0.7,
    )
    for pc in parts.get("bodies", []):
        pc.set_facecolor("#8fbcd4")
        pc.set_edgecolor("#2c5f7c")
        pc.set_alpha(0.85)
    ax.set_xticks(range(1, len(models) + 1))
    ax.set_xticklabels(models, rotation=25, ha="right")
    ax.set_ylabel("初始偏差（路径前 {:.0%} 的 cumulative_differences 均值）".format(frac))
    ax.set_title(title or "各模型初始偏差分布（小提琴图）")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ddir = Path(MEAN_DIR)
    if not ddir.is_dir():
        raise FileNotFoundError(f"目录不存在: {ddir}")
    files = sorted(ddir.glob("*.json"))
    if not files:
        raise FileNotFoundError(f"未找到 .json: {ddir}")

    rows: List[Dict[str, object]] = []
    by_model: Dict[str, List[float]] = defaultdict(list)
    by_model_clean: Dict[str, List[float]] = defaultdict(list)

    for jf in files:
        try:
            items = load_mean_json(jf)
        except Exception as e:
            print(f"跳过 {jf.name}: {e}")
            continue
        model = extract_model_name(jf)
        records = collect_file_records(items)
        biases = [float(r["bias"]) for r in records]
        for b in biases:
            by_model[model].append(b)
        if records:
            a = np.asarray(biases, dtype=float)
            mask = tukey_non_outlier_mask(a, k=TUKEY_IQR_K)
            seq_parts: List[str] = []
            json_parts: List[str] = []
            pid_parts: List[str] = []
            for i in range(len(records)):
                if not mask[i]:
                    seq_parts.append(str(records[i]["seq_idx"]))
                    json_parts.append(str(records[i]["json_index"]))
                    p = str(records[i]["problem_id"])
                    pid_parts.append(p if p else "__empty__")
            kept = [float(records[i]["bias"]) for i in range(len(records)) if mask[i]]
            out_seq = ";".join(seq_parts)
            out_json = ";".join(json_parts)
            out_pid = "|".join(pid_parts)
        else:
            kept = []
            out_seq = ""
            out_json = ""
            out_pid = ""
        for b in kept:
            by_model_clean[model].append(b)
        rows.append(
            quartile_row(
                jf.name,
                model,
                biases,
                EARLY_FRACTION,
                TUKEY_IQR_K,
                tukey_outlier_valid_seq_idx=out_seq,
                tukey_outlier_json_list_idx=out_json,
                tukey_outlier_problem_id=out_pid,
            )
        )

    for row in rows:
        n = row.get("n_paths") or 0
        if not n:
            print(f"  {row['file_name']}: 无有效样本")
            continue
        nb = row.get("n_between_q25_q75", "")
        pct = row.get("pct_between_q25_q75", "")
        print(f"  {row['file_name']}: {nb} / {n} ({pct}%)")

    for row in rows:
        n = row.get("n_paths") or 0
        if not n:
            print(f"  {row['file_name']}: 无有效样本")
            continue
        no = row.get("n_outliers_tukey", "")
        na = row.get("n_after_tukey", "")
        po = row.get("pct_outliers_tukey", "")
        print(f"  {row['file_name']}: 剔除 {no} 条，保留 {na} / {n}（异常占比 {po}%）")

    out_csv = Path(OUTPUT_CSV)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "file_name",
        "model",
        "n_paths",
        "early_fraction",
        "min",
        "q1_p25",
        "q2_p50",
        "q3_p75",
        "max",
        "n_between_q25_q75",
        "pct_between_q25_q75",
        "tukey_k",
        "tukey_fence_low",
        "tukey_fence_high",
        "n_outliers_tukey",
        "n_after_tukey",
        "pct_outliers_tukey",
        "tukey_outlier_valid_seq_idx",
        "tukey_outlier_json_list_idx",
        "tukey_outlier_problem_id",
    ]
    with open(out_csv, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
        w.writerow({})
        note = {k: "" for k in fieldnames}
        note["file_name"] = "NOTE"
        note["model"] = (
            "Tukey 每文件 [Q1-k*IQR,Q3+k*IQR] 外为异常，JSON 未改；"
            "tukey_outlier_valid_seq_idx=本文件有效轨迹序号0起分号分隔；"
            "tukey_outlier_json_list_idx=JSON 顶层下标；"
            "tukey_outlier_problem_id=竖线分隔，空 pid 记 __empty__"
        )
        w.writerow(note)

    print(f"已写入: {out_csv.resolve()}")

    plot_violin(by_model, Path(OUTPUT_FIG), EARLY_FRACTION)
    plot_violin(
        by_model_clean,
        Path(OUTPUT_FIG_NO_OUTLIERS),
        EARLY_FRACTION,
        title="各模型初始偏差分布（Tukey 1.5×IQR 按文件剔除异常值后）",
    )


if __name__ == "__main__":
    main()
