#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
from pathlib import Path

# 可选：批量时减少控制台输出
import io
import contextlib

# 引入原有分析逻辑
from incremental_alignment_embedding import (
    IncrementalAlignmentAnalyzer,
)

INPUT_DIR = ""
OUTPUT_DIR = ""  # None 表示输出到 INPUT_DIR
EMBEDDING_METHOD = ""  # 可选: "mean" | "sum" | "concat"
QUIET = False  # True 可减少每条样本的打印输出
REFERENCE_KEY = "CoT_Native_Reasoning"
TARGET_KEY = "model_response"


def run_analysis_for_item(analyzer):
    alignment_serializable = []
    for t in analyzer.alignment:
        alignment_serializable.append({
            "ref_idx": int(t[0]),
            "target_idx": int(t[1]),
            "similarity": float(t[2]),
            "matched_text": t[3],
        })

    cumulative_diffs = [float(x) for x in analyzer.cumulative_differences]
    stable_point = analyzer.find_stable_point(threshold=0.001)

    out = {
        "reference_sentence_count": len(analyzer.reference_sentences),
        "target_sentence_count": len(analyzer.target_sentences),
        "alignment": alignment_serializable,
        "cumulative_differences": cumulative_diffs,
        "stable_point": stable_point,
        "embedding_method": analyzer.embedding_method,
    }
    return out


def process_one_file(
    input_path: str,
    output_path: str,
    embedding_method: str = "mean",
    quiet: bool = False,
    reference_key: str = "CoT_Native_Reasoning",
    target_key: str = "model_response",
):
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError(f"期望 JSON 为列表，得到 {type(data)}")

    results = []
    for i, item in enumerate(data):
        if not isinstance(item, dict):
            results.append({"error": "item 不是字典", "index": i})
            continue

        problem_id = item.get("problem_id", i + 1)
        reference_text = item.get(reference_key) or ""
        target_text = item.get(target_key) or ""

        if not reference_text.strip() or not target_text.strip():
            results.append({
                "problem_id": problem_id,
                "error": "参考或目标文本为空",
                "index": i,
            })
            continue

        try:
            analyzer = IncrementalAlignmentAnalyzer(
                reference_text=reference_text,
                target_text=target_text,
                embedding_method=embedding_method,
            )
            if quiet:
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    analyzer.precompute_embeddings()
                    analyzer.align_sentences()
                    analyzer.compute_incremental_differences()
                    one = run_analysis_for_item(analyzer)
            else:
                analyzer.precompute_embeddings()
                analyzer.align_sentences()
                analyzer.compute_incremental_differences()
                one = run_analysis_for_item(analyzer)

            one["problem_id"] = problem_id
            one["index"] = i
            results.append(one)
        except Exception as e:
            results.append({
                "problem_id": problem_id,
                "index": i,
                "error": str(e),
            })

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    return results


def main():
    input_dir = Path(INPUT_DIR)
    output_dir = Path(OUTPUT_DIR) if OUTPUT_DIR else input_dir

    if not input_dir.is_dir():
        print(f"错误: 目录不存在 {input_dir}")
        return
    json_paths = sorted(input_dir.glob("*.json"))

    if not json_paths:
        print("未找到任何 JSON 文件")
        return


    for path in json_paths:
        path = path.resolve()
        if not path.suffix.lower() == ".json":
            continue
        # 输出文件名：incremental_alignment_embedding_<原文件名>.json
        out_name = "incremental_alignment_embedding_" + path.name
        out_path = (output_dir / out_name).resolve()
        print(f"处理: {path} -> {out_path}")
        process_one_file(
            str(path),
            str(out_path),
            embedding_method=EMBEDDING_METHOD,
            quiet=QUIET,
            reference_key=REFERENCE_KEY,
            target_key=TARGET_KEY,
        )
        print(f"  已写入: {out_path}")

    print("全部完成。")


if __name__ == "__main__":
    main()
