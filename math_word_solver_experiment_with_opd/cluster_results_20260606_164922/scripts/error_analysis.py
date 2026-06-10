# -*- coding: utf-8 -*-
from __future__ import annotations
import argparse, csv, re
from collections import defaultdict
from data_utils import load_json_auto, get_id, get_question, get_answer
from eval_local import load_pred_csv
from answer_normalizer import is_equiv

CATEGORIES = [
    ("fraction_percent", r"%|百分|几分之|分数|折|成"),
    ("geometry", r"面积|周长|体积|长方形|正方形|圆|半径|直径|三角形|梯形|平行四边形"),
    ("unit_conversion", r"千米|公里|米|分米|厘米|毫米|吨|千克|公斤|克|升|毫升"),
    ("time_speed", r"速度|路程|小时|分钟|秒|天|相遇|追上|出发"),
    ("price_money", r"元|角|分|单价|售价|价格|便宜|贵|折扣"),
    ("ratio_average", r"比|比例|平均|倍|每|率"),
]


def classify(q: str) -> str:
    for name, pat in CATEGORIES:
        if re.search(pat, q):
            return name
    nums = re.findall(r"\d+(?:\.\d+)?", q)
    if len(nums) >= 4:
        return "multi_number"
    return "general"


def main():
    ap = argparse.ArgumentParser(description="Simple category-level error analysis on local validation.")
    ap.add_argument("--gold_file", required=True)
    ap.add_argument("--pred_csv", required=True)
    args = ap.parse_args()
    gold = load_json_auto(args.gold_file)
    pred = load_pred_csv(args.pred_csv)
    stats = defaultdict(lambda: [0, 0])
    for i, row in enumerate(gold):
        q = get_question(row)
        c = classify(q)
        stats[c][0] += 1
        if not is_equiv(pred.get(get_id(row, i), ""), get_answer(row)):
            stats[c][1] += 1
    print("category,total,wrong,error_rate")
    for c, (total, wrong) in sorted(stats.items()):
        print(f"{c},{total},{wrong},{wrong/total if total else 0:.4f}")

if __name__ == "__main__":
    main()
