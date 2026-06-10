# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import csv
import json
import re
from fractions import Fraction
from pathlib import Path
from typing import Any, List, Tuple

from answer_normalizer import clean_answer_for_submit
from data_utils import get_id, get_question, load_json_auto


NUM_PAT = r"-?\d+(?:\.\d+)?(?:/\d+)?%?"


def to_frac(s: str) -> Fraction:
    s = s.strip()
    percent = s.endswith("%")
    if percent:
        s = s[:-1]
    if "/" in s:
        a, b = s.split("/", 1)
        out = Fraction(int(a), int(b))
    elif "." in s:
        out = Fraction(s)
    else:
        out = Fraction(int(s), 1)
    return out / 100 if percent else out


def fmt(x: Fraction) -> str:
    if x.denominator == 1:
        return str(x.numerator)
    v = float(x)
    if abs(v - round(v, 6)) < 1e-12:
        s = f"{v:.6f}".rstrip("0").rstrip(".")
        return s
    return f"{x.numerator}/{x.denominator}"


def nums(q: str) -> List[Fraction]:
    return [to_frac(x) for x in re.findall(NUM_PAT, q)]


def solve_ratio(q: str) -> str:
    m = re.search(r"的\s*(\d+/\d+)\s*等于.*?的\s*(\d+/\d+).*?已知.*?(\d+(?:\.\d+)?)", q)
    if not m:
        return ""
    known = to_frac(m.group(3))
    return fmt(known * to_frac(m.group(1)) / to_frac(m.group(2)))


def solve_explicit_arithmetic(q: str, ns: List[Fraction]) -> str:
    if len(ns) >= 4 and "和" in q and "差" in q and ("积" in q or "乘" in q):
        return fmt((ns[0] + ns[1]) * (ns[2] - ns[3]))
    if len(ns) >= 4 and "和" in q and "差" in q and ("商" in q or "除" in q):
        den = ns[2] - ns[3]
        return fmt((ns[0] + ns[1]) / den) if den else ""
    if len(ns) >= 2:
        if re.search(r"加上|相加|的和", q) and "多少" in q and "乘" not in q:
            return fmt(sum(ns, Fraction(0)))
        if re.search(r"相差|差是多少|比.*多多少|比.*少多少", q):
            return fmt(abs(ns[0] - ns[1]))
    return ""


def solve_packing(q: str, ns: List[Fraction]) -> str:
    if len(ns) >= 3 and "每" in q and "装" in q and re.search(r"多少[箱盒袋]", q):
        total = ns[0]
        cap = Fraction(1)
        for x in ns[1:]:
            cap *= x
        if cap:
            return fmt(total / cap)
    return ""


def solve_remaining(q: str, ns: List[Fraction]) -> str:
    if len(ns) < 2 or not re.search(r"还剩|剩下|余下|找回", q):
        return ""
    if "每" in q and len(ns) >= 3:
        total = ns[0] * ns[1]
        used = sum(ns[2:], Fraction(0))
        return fmt(total - used)
    if re.search(r"找回|找零", q) and len(ns) >= 3:
        return fmt(ns[2] - ns[0] * ns[1])
    return fmt(ns[0] - sum(ns[1:], Fraction(0)))


def solve_multiple(q: str, ns: List[Fraction]) -> str:
    if len(ns) >= 2 and "倍" in q and "等于" not in q:
        return fmt(ns[0] * ns[1])
    return ""


def solve_average(q: str, ns: List[Fraction]) -> str:
    if "平均" not in q or len(ns) < 2:
        return ""
    m = re.search(r"前\s*(\d+)\s*次.*?平均\s*(\d+(?:\.\d+)?).*?第\s*\d+\s*次.*?(\d+(?:\.\d+)?)", q)
    if m:
        n = to_frac(m.group(1))
        avg = to_frac(m.group(2))
        new = to_frac(m.group(3))
        return fmt((n * avg + new) / (n + 1))
    if re.search(r"平均每|每.*平均", q):
        return fmt(ns[0] / ns[1]) if ns[1] else ""
    return ""


def solve_speed(q: str, ns: List[Fraction]) -> str:
    if len(ns) >= 2 and re.search(r"每小时|速度", q) and re.search(r"小时|分钟", q) and re.search(r"一共|共|多少", q):
        return fmt(ns[0] * ns[1])
    return ""


def solve_question(q: str) -> Tuple[str, str]:
    ns = nums(q)
    solvers = [
        ("ratio", solve_ratio),
        ("explicit_arithmetic", lambda x: solve_explicit_arithmetic(x, ns)),
        ("packing", lambda x: solve_packing(x, ns)),
        ("remaining", lambda x: solve_remaining(x, ns)),
        ("average", lambda x: solve_average(x, ns)),
        ("speed", lambda x: solve_speed(x, ns)),
        ("multiple", lambda x: solve_multiple(x, ns)),
    ]
    for name, solver in solvers:
        try:
            ans = solver(q)
        except Exception:
            ans = ""
        ans = clean_answer_for_submit(ans)
        if ans:
            return ans, name
    return "", "unresolved"


def main():
    ap = argparse.ArgumentParser(description="CPU-only rule baseline for local scoring and CSV-format smoke tests.")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output_csv", required=True)
    ap.add_argument("--raw_output", default="run_logs/rule_raw.jsonl")
    ap.add_argument("--include_header", action="store_true")
    args = ap.parse_args()

    rows = load_json_auto(args.input)
    Path(args.output_csv).parent.mkdir(parents=True, exist_ok=True)
    Path(args.raw_output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_csv, "w", encoding="utf-8", newline="") as fcsv, open(args.raw_output, "w", encoding="utf-8") as fraw:
        writer = csv.writer(fcsv)
        if args.include_header:
            writer.writerow(["id", "ret"])
        for i, row in enumerate(rows):
            rid = get_id(row, i)
            q = get_question(row)
            ans, method = solve_question(q)
            writer.writerow([rid, ans])
            fraw.write(json.dumps({"id": rid, "question": q, "answer": ans, "method": method}, ensure_ascii=False) + "\n")
    print(f"Rule baseline saved to {args.output_csv}")


if __name__ == "__main__":
    main()
