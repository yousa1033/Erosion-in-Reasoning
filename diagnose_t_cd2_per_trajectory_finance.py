#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

import analyze_texit_from_mean_folder as tex
import bootstrap_loglog_slope_texit_finance as fin

try:
    from scipy.stats import binomtest as _scipy_binomtest

    _HAVE_SCIPY_BINOM = True
except ImportError:
    _HAVE_SCIPY_BINOM = False

_SCRIPT_DIR = 
OUT_DIR = 
DETAIL_CSV = 
BY_FILE_CSV = 
QUALITY_CSV = 

# 与 log-log 可对齐：默认用主脚本里的 LOGLOG_DELTA_THRESHOLD
TD2_D_THRESHOLD = float(fin.LOGLOG_DELTA_THRESHOLD)
# 至少多少个点才拟合 t≈c·d²（2 个点可惟一确定单参数）
MIN_FIT_POINTS = int(fin.SINGLE_SUBSEQ_LOGLOG_MIN_POINTS)

# ---------- 质量门槛（用于「合格率」与 Wilson CI；按需求改严/改松）----------
# 至少多少有效拟合点才参与「是否近似 t≈c·d²」的评价（建议 ≥3）
QUALITY_MIN_FIT_POINTS = 
# 合格判据：同时满足 MAR（对 |t| 的相对残差平均）与 R²
PASS_MAX_MEAN_ABS_REL_RESIDUAL = 
PASS_MIN_R2 = 
# 为 True 时，仅当 L_sub ≥ MIN_L_SUB_FOR_ANALYSIS 的轨迹才计入「可评价」分母
RESTRICT_QUALITY_TO_LSUB_GE_ANALYSIS_MIN = False

# ---------- 二项检验：合格率 p 是否偏离 p0 ----------
# H0: 真实合格率 p = p0；默认备择为「p > p0」（例如证明合格率显著高于 5% 的弱基准）
H0_PASS_RATE = 
# "greater" | "less" | "two-sided"（传给 SciPy binomtest；无 SciPy 时用正态近似对应单侧/双侧）
BINOM_TEST_ALTERNATIVE = "greater"

_WILSON_Z95 = 


def wilson_ci_95(successes: int, trials: int) -> Tuple[float, float]:
    k, n = int(successes), int(trials)
    if n <= 0:
        return float("nan"), float("nan")
    z = _WILSON_Z95
    p = k / float(n)
    zz = z * z
    denom = 1.0 + zz / n
    center = (p + zz / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + zz / (4.0 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def binom_test_pvalue(
    k_success: int, n_trials: int, p0: float, alternative: str
) -> float:
    k, n = int(k_success), int(n_trials)
    if n <= 0 or not (0.0 < float(p0) < 1.0):
        return float("nan")
    alt = alternative.strip().lower().replace("_", "-")
    if _HAVE_SCIPY_BINOM:
        return float(_scipy_binomtest(k, n, float(p0), alternative=alt).pvalue)
    mu = float(n) * float(p0)
    sigma = math.sqrt(float(n) * float(p0) * (1.0 - float(p0)))
    if sigma <= 0.0:
        return float("nan")
    if alt == "greater":
        z = (k - 0.5 - mu) / sigma
        return max(0.0, min(1.0, 0.5 * math.erfc(z / math.sqrt(2.0))))
    if alt == "less":
        z = (k + 0.5 - mu) / sigma
        return max(0.0, min(1.0, 0.5 * math.erfc(-z / math.sqrt(2.0))))
    z = (k - mu) / sigma
    return max(0.0, min(1.0, math.erfc(abs(z) / math.sqrt(2.0))))


def _binom_quality_cols(k_success: int, n_trials: int) -> Dict[str, Any]:
    if n_trials <= 0:
        return {
            "H0_pass_rate": H0_PASS_RATE,
            "binom_test_alternative": BINOM_TEST_ALTERNATIVE,
            "binom_pvalue": "",
        }
    pv = binom_test_pvalue(k_success, n_trials, H0_PASS_RATE, BINOM_TEST_ALTERNATIVE)
    return {
        "H0_pass_rate": H0_PASS_RATE,
        "binom_test_alternative": BINOM_TEST_ALTERNATIVE,
        "binom_pvalue": float(pv) if np.isfinite(pv) else "",
    }


def _fit_td2_one_subseq(
    pairs: List[Tuple[int, float]],
    d_thr: float,
    min_points: int,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "L_sub": len(pairs),
        "n_fit_points": 0,
        "c_hat": "",
        "r2": "",
        "rmse": "",
        "mean_abs_rel_residual": "",
    }
    if not pairs:
        return out
    t_arr = np.asarray([float(t) for t, _ in pairs], dtype=float)
    d_arr = np.asarray([float(d) for _, d in pairs], dtype=float)
    ok = (
        (d_arr > float(d_thr))
        & (t_arr > 0.0)
        & np.isfinite(d_arr)
        & np.isfinite(t_arr)
        & (d_arr > 0.0)
    )
    n_ok = int(np.sum(ok))
    out["n_fit_points"] = n_ok
    if n_ok < int(min_points):
        return out
    d_ok = np.asarray(d_arr[ok], dtype=float).ravel()
    t_ok = np.asarray(t_arr[ok], dtype=float).ravel()
    c_hat, m_fit, res = fin.ols_m_equals_c_delta_squared(d_ok, t_ok)
    if not np.isfinite(c_hat):
        return out
    sse = float(np.dot(res, res))
    t_mean = float(np.mean(t_ok))
    sst = float(np.sum((t_ok - t_mean) ** 2))
    r2 = (1.0 - sse / sst) if sst > 0.0 else float("nan")
    rmse = math.sqrt(sse / float(n_ok))
    rel_m, _rel_f = fin.relative_residuals_m_c_delta2(t_ok, res, m_fit)
    mar = float(np.mean(np.abs(rel_m)))
    out["c_hat"] = c_hat
    out["r2"] = r2 if np.isfinite(r2) else ""
    out["rmse"] = rmse
    out["mean_abs_rel_residual"] = mar
    return out


def _eligible_and_pass_t_cd2(
    met: Dict[str, Any],
    lsub_ge_min: bool,
) -> Tuple[bool, bool]:
    if met["c_hat"] == "":
        return False, False
    if int(met["n_fit_points"]) < int(QUALITY_MIN_FIT_POINTS):
        return False, False
    if RESTRICT_QUALITY_TO_LSUB_GE_ANALYSIS_MIN and not lsub_ge_min:
        return False, False
    r2_raw = met["r2"]
    mar_raw = met["mean_abs_rel_residual"]
    if r2_raw == "" or mar_raw == "":
        return True, False
    r2f = float(r2_raw)
    marf = float(mar_raw)
    if not (np.isfinite(r2f) and np.isfinite(marf)):
        return True, False
    ok = marf <= float(PASS_MAX_MEAN_ABS_REL_RESIDUAL) and r2f >= float(
        PASS_MIN_R2
    )
    return True, ok


def main() -> None:
    emb = Path(fin.EMBEDDING_DIR)
    if not emb.is_dir():
        raise FileNotFoundError(f"目录不存在: {emb}")
    files = sorted(emb.glob("*.json"))
    if not files:
        raise FileNotFoundError(f"未找到 .json: {emb}")

    quartile_rows = tex.load_quartile_csv_rows(Path(fin.INITIAL_BIAS_QUARTILES_CSV))

    detail_fieldnames = [
        "source_json",
        "model_label",
        "traj_index",
        "L_sub",
        "L_sub_ge_MIN_for_analysis",
        "n_fit_points",
        "c_hat",
        "r2",
        "rmse",
        "mean_abs_rel_residual",
        "eligible_for_quality",
        "passes_t_cd2_rule",
    ]
    m_need = int(fin.MIN_L_SUB_FOR_ANALYSIS)
    rule_note = (
        f"n_fit>={QUALITY_MIN_FIT_POINTS}"
        f" & MAR<={PASS_MAX_MEAN_ABS_REL_RESIDUAL} & R2>={PASS_MIN_R2}"
        + (
            " & L_sub>=MIN_analysis"
            if RESTRICT_QUALITY_TO_LSUB_GE_ANALYSIS_MIN
            else ""
        )
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    by_file_rows: List[Dict[str, Any]] = []
    quality_rows: List[Dict[str, Any]] = []
    all_c: List[float] = []
    pool_eligible = 0
    pool_pass = 0
    pool_n_traj = 0
    pool_r2: List[float] = []
    pool_mar: List[float] = []

    with open(DETAIL_CSV, "w", encoding="utf-8-sig", newline="") as f_det:
        w = csv.DictWriter(f_det, fieldnames=detail_fieldnames)
        w.writeheader()

        for jf in files:
            data, err = fin.load_cleaned_data_list(jf, quartile_rows)
            label = tex.model_label(jf)
            if err:
                by_file_rows.append(
                    {
                        "source_json": jf.name,
                        "model_label": label,
                        "n_trajectories_after_traj_filter": "",
                        "n_rows_detail": 0,
                        "n_fitted_finite_c": "",
                        "c_median": "",
                        "c_mean": "",
                        "note": err,
                    }
                )
                quality_rows.append(
                    {
                        "source_json": jf.name,
                        "model_label": label,
                        "n_trajectories": "",
                        "n_eligible_quality": "",
                        "n_pass": "",
                        "pass_rate": "",
                        "wilson95_ci_low": "",
                        "wilson95_ci_high": "",
                        "median_r2_eligible": "",
                        "median_mar_eligible": "",
                        "quality_rule": rule_note,
                        "note": err,
                        **_binom_quality_cols(0, 0),
                    }
                )
                continue

            tr = tex.load_trajectories(data)
            if not tr:
                by_file_rows.append(
                    {
                        "source_json": jf.name,
                        "model_label": label,
                        "n_trajectories_after_traj_filter": 0,
                        "n_rows_detail": 0,
                        "n_fitted_finite_c": 0,
                        "c_median": "",
                        "c_mean": "",
                        "note": "无有效轨迹",
                    }
                )
                quality_rows.append(
                    {
                        "source_json": jf.name,
                        "model_label": label,
                        "n_trajectories": 0,
                        "n_eligible_quality": "",
                        "n_pass": "",
                        "pass_rate": "",
                        "wilson95_ci_low": "",
                        "wilson95_ci_high": "",
                        "median_r2_eligible": "",
                        "median_mar_eligible": "",
                        "quality_rule": rule_note,
                        "note": "无有效轨迹",
                        **_binom_quality_cols(0, 0),
                    }
                )
                continue

            tr, _filt = fin.filter_trajectories_length_and_maxcd(
                tr,
                fin.TRAJ_FILTER_MAX_LENGTH_PCTILE,
                fin.TRAJ_FILTER_MAX_CD_PCTILE,
            )
            if not tr:
                by_file_rows.append(
                    {
                        "source_json": jf.name,
                        "model_label": label,
                        "n_trajectories_after_traj_filter": 0,
                        "n_rows_detail": 0,
                        "n_fitted_finite_c": 0,
                        "c_median": "",
                        "c_mean": "",
                        "note": "轨迹清洗后为空",
                    }
                )
                quality_rows.append(
                    {
                        "source_json": jf.name,
                        "model_label": label,
                        "n_trajectories": 0,
                        "n_eligible_quality": "",
                        "n_pass": "",
                        "pass_rate": "",
                        "wilson95_ci_low": "",
                        "wilson95_ci_high": "",
                        "median_r2_eligible": "",
                        "median_mar_eligible": "",
                        "quality_rule": rule_note,
                        "note": "轨迹清洗后为空",
                        **_binom_quality_cols(0, 0),
                    }
                )
                continue

            raw_pairs = fin.precompute_greedy_record_pairs_per_trajectory(tr)
            n_tr = len(raw_pairs)
            pool_n_traj += n_tr
            file_c: List[float] = []
            n_fit_c = 0
            n_eligible_f = 0
            n_pass_f = 0
            r2_eligible: List[float] = []
            mar_eligible: List[float] = []

            for i, pairs in enumerate(raw_pairs):
                row_out: Dict[str, Any] = {
                    "source_json": jf.name,
                    "model_label": label,
                    "traj_index": i,
                    "L_sub": len(pairs),
                    "L_sub_ge_MIN_for_analysis": 1 if len(pairs) >= m_need else 0,
                }
                met = _fit_td2_one_subseq(pairs, TD2_D_THRESHOLD, MIN_FIT_POINTS)
                elig, pass_ok = _eligible_and_pass_t_cd2(
                    met,
                    lsub_ge_min=(len(pairs) >= m_need),
                )
                row_out.update(
                    {
                        "n_fit_points": met["n_fit_points"],
                        "c_hat": met["c_hat"] if met["c_hat"] == "" else float(met["c_hat"]),
                        "r2": met["r2"],
                        "rmse": met["rmse"],
                        "mean_abs_rel_residual": met["mean_abs_rel_residual"],
                        "eligible_for_quality": 1 if elig else 0,
                        "passes_t_cd2_rule": ("" if not elig else (1 if pass_ok else 0)),
                    }
                )
                w.writerow(row_out)
                if met["c_hat"] != "":
                    c = float(met["c_hat"])
                    file_c.append(c)
                    all_c.append(c)
                    n_fit_c += 1
                if elig:
                    n_eligible_f += 1
                    if met["r2"] != "":
                        r2_eligible.append(float(met["r2"]))
                    if met["mean_abs_rel_residual"] != "":
                        mar_eligible.append(float(met["mean_abs_rel_residual"]))
                    if pass_ok:
                        n_pass_f += 1
                        pool_pass += 1
                    pool_eligible += 1
                    if met["r2"] != "":
                        pool_r2.append(float(met["r2"]))
                    if met["mean_abs_rel_residual"] != "":
                        pool_mar.append(float(met["mean_abs_rel_residual"]))

            by_file_rows.append(
                {
                    "source_json": jf.name,
                    "model_label": label,
                    "n_trajectories_after_traj_filter": n_tr,
                    "n_rows_detail": n_tr,
                    "n_fitted_finite_c": n_fit_c,
                    "c_median": float(np.median(file_c)) if file_c else "",
                    "c_mean": float(np.mean(file_c)) if file_c else "",
                    "note": "",
                }
            )

            pr_f = float(n_pass_f) / float(n_eligible_f) if n_eligible_f else float(
                "nan"
            )
            wlo_f, whi_f = wilson_ci_95(n_pass_f, n_eligible_f)
            quality_rows.append(
                {
                    "source_json": jf.name,
                    "model_label": label,
                    "n_trajectories": n_tr,
                    "n_eligible_quality": n_eligible_f,
                    "n_pass": n_pass_f,
                    "pass_rate": pr_f if n_eligible_f else "",
                    "wilson95_ci_low": wlo_f if n_eligible_f else "",
                    "wilson95_ci_high": whi_f if n_eligible_f else "",
                    "median_r2_eligible": float(np.median(r2_eligible))
                    if r2_eligible
                    else "",
                    "median_mar_eligible": float(np.median(mar_eligible))
                    if mar_eligible
                    else "",
                    "quality_rule": rule_note,
                    "note": "",
                    **_binom_quality_cols(n_pass_f, n_eligible_f),
                }
            )

    with open(BY_FILE_CSV, "w", encoding="utf-8-sig", newline="") as f_bf:
        fn = [
            "source_json",
            "model_label",
            "n_trajectories_after_traj_filter",
            "n_rows_detail",
            "n_fitted_finite_c",
            "c_median",
            "c_mean",
            "note",
        ]
        w2 = csv.DictWriter(f_bf, fieldnames=fn)
        w2.writeheader()
        w2.writerows(by_file_rows)

    pr_p = (
        float(pool_pass) / float(pool_eligible) if pool_eligible > 0 else float("nan")
    )
    wlo_p, whi_p = wilson_ci_95(pool_pass, pool_eligible)
    quality_rows.append(
        {
            "source_json": "__ALL_POOLED__",
            "model_label": "ALL_POOLED",
            "n_trajectories": pool_n_traj,
            "n_eligible_quality": pool_eligible,
            "n_pass": pool_pass,
            "pass_rate": pr_p if pool_eligible > 0 else "",
            "wilson95_ci_low": wlo_p if pool_eligible > 0 else "",
            "wilson95_ci_high": whi_p if pool_eligible > 0 else "",
            "median_r2_eligible": float(np.median(pool_r2)) if pool_r2 else "",
            "median_mar_eligible": float(np.median(pool_mar)) if pool_mar else "",
            "quality_rule": rule_note,
            "note": "",
            **_binom_quality_cols(pool_pass, pool_eligible),
        }
    )

    q_fields = [
        "source_json",
        "model_label",
        "n_trajectories",
        "n_eligible_quality",
        "n_pass",
        "pass_rate",
        "wilson95_ci_low",
        "wilson95_ci_high",
        "H0_pass_rate",
        "binom_test_alternative",
        "binom_pvalue",
        "median_r2_eligible",
        "median_mar_eligible",
        "quality_rule",
        "note",
    ]
    with open(QUALITY_CSV, "w", encoding="utf-8-sig", newline="") as f_q:
        wq = csv.DictWriter(f_q, fieldnames=q_fields)
        wq.writeheader()
        wq.writerows(quality_rows)

    print(f"逐轨迹明细: {DETAIL_CSV.resolve()}")
    print(f"按文件汇总: {BY_FILE_CSV.resolve()}")
    print(f"质量/Wilson: {QUALITY_CSV.resolve()}")
    if all_c:
        print(
            f"全库合并: 有限 ĉ 条数={len(all_c)}, median={float(np.median(all_c)):.6g}, mean={float(np.mean(all_c)):.6g}"
        )
    if pool_eligible > 0:
        pv_pool = binom_test_pvalue(
            pool_pass, pool_eligible, H0_PASS_RATE, BINOM_TEST_ALTERNATIVE
        )
        if np.isfinite(pv_pool):
            pv_txt = f"{pv_pool:.3e}" if pv_pool < 1e-4 else f"{pv_pool:.4g}"
        else:
            pv_txt = "n/a"
        print(
            f"全库可评价轨迹 n={pool_eligible}: 合格率={pr_p:.1%}  "
            f"Wilson95%≈[{wlo_p:.1%},{whi_p:.1%}]  （规则: {rule_note}）"
        )
        print(
            f"二项检验 H0: p={H0_PASS_RATE}  备择={BINOM_TEST_ALTERNATIVE}  p={pv_txt}"
        )


if __name__ == "__main__":
    main()
