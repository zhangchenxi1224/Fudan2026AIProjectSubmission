# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict

from answer_normalizer import clean_answer_for_submit, is_equiv
from data_utils import get_answer, get_id, get_question, load_json_auto
from eval_local import load_pred_csv


CATEGORY_PATTERNS = [
    ("fraction_percent", r"%|百分|几分之|分数|折扣|成数|率"),
    ("geometry", r"面积|周长|体积|长方形|正方形|圆|半径|直径|三角形|梯形|平行四边形"),
    ("unit_conversion", r"千米|公里|米|分米|厘米|毫米|吨|千克|公斤|克|升|毫升"),
    ("time_speed", r"速度|路程|小时|分钟|秒|天|相遇|追上|出发|行驶"),
    ("price_money", r"元|角|分|单价|售价|价格|便宜|贵|折|利息|本金|税"),
    ("ratio_average", r"比|比例|平均|倍"),
]


def classify_question(question: str) -> str:
    for name, pattern in CATEGORY_PATTERNS:
        if re.search(pattern, question):
            return name
    nums = re.findall(r"-?\d+(?:\.\d+)?(?:/\d+)?%?", question)
    if len(nums) >= 4:
        return "multi_number"
    return "general"


def answer_type(answer: Any) -> str:
    s = clean_answer_for_submit(answer)
    if not s:
        return "blank"
    if s.endswith("%"):
        return "percent"
    if "/" in s:
        return "fraction"
    if re.fullmatch(r"-?\d+", s):
        return "integer"
    if re.fullmatch(r"-?\d+\.\d+", s):
        return "decimal"
    return "other"


def summarize_bucket(bucket: Dict[str, list[int]]) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for key, vals in sorted(bucket.items()):
        total, correct, missing = vals
        out[key] = {
            "total": total,
            "correct": correct,
            "missing": missing,
            "accuracy": correct / total if total else 0.0,
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Validation accuracy by question category and answer type.")
    ap.add_argument("--gold_file", required=True)
    ap.add_argument("--pred_csv", required=True)
    ap.add_argument("--output_json", required=True)
    ap.add_argument("--baseline_csv", default="", help="Optional best/baseline prediction CSV for overlap analysis.")
    ap.add_argument("--label", default="candidate")
    ap.add_argument("--baseline_label", default="baseline")
    args = ap.parse_args()

    gold = load_json_auto(args.gold_file)
    pred = load_pred_csv(args.pred_csv)
    baseline = load_pred_csv(args.baseline_csv) if args.baseline_csv else {}

    by_category: Dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    by_answer_type: Dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    total = correct = missing = 0
    both_correct = candidate_only = baseline_only = both_wrong = 0
    examples = {"candidate_only": [], "baseline_only": []}

    for i, row in enumerate(gold):
        rid = get_id(row, i)
        question = get_question(row)
        gold_answer = clean_answer_for_submit(get_answer(row))
        candidate_answer = pred.get(rid, "")
        candidate_correct = is_equiv(candidate_answer, gold_answer)
        is_missing = rid not in pred

        total += 1
        correct += int(candidate_correct)
        missing += int(is_missing)

        category = classify_question(question)
        atype = answer_type(gold_answer)
        for bucket, key in ((by_category, category), (by_answer_type, atype)):
            bucket[key][0] += 1
            bucket[key][1] += int(candidate_correct)
            bucket[key][2] += int(is_missing)

        if baseline:
            baseline_correct = is_equiv(baseline.get(rid, ""), gold_answer)
            if candidate_correct and baseline_correct:
                both_correct += 1
            elif candidate_correct and not baseline_correct:
                candidate_only += 1
                if len(examples["candidate_only"]) < 20:
                    examples["candidate_only"].append({"id": rid, "gold": gold_answer, "pred": candidate_answer, "baseline": baseline.get(rid, "")})
            elif baseline_correct and not candidate_correct:
                baseline_only += 1
                if len(examples["baseline_only"]) < 20:
                    examples["baseline_only"].append({"id": rid, "gold": gold_answer, "pred": candidate_answer, "baseline": baseline.get(rid, "")})
            else:
                both_wrong += 1

    result = {
        "label": args.label,
        "gold_file": args.gold_file,
        "pred_csv": args.pred_csv,
        "total": total,
        "correct": correct,
        "missing": missing,
        "accuracy": correct / total if total else 0.0,
        "by_category": summarize_bucket(by_category),
        "by_answer_type": summarize_bucket(by_answer_type),
    }
    if baseline:
        result["baseline_label"] = args.baseline_label
        result["baseline_csv"] = args.baseline_csv
        result["overlap"] = {
            "both_correct": both_correct,
            "candidate_only": candidate_only,
            "baseline_only": baseline_only,
            "both_wrong": both_wrong,
            "examples": examples,
        }

    out = Path(args.output_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
