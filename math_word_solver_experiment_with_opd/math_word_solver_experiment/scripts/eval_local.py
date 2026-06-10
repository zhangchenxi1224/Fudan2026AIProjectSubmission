# -*- coding: utf-8 -*-
from __future__ import annotations
import argparse, csv, json
from pathlib import Path
from typing import Dict, Any

from data_utils import load_json_auto, get_id, get_answer, get_question
from answer_normalizer import clean_answer_for_submit, is_equiv, canonical_string


def load_pred_csv(path: str) -> Dict[str, str]:
    preds = {}
    with open(path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames and "id" in reader.fieldnames and "ret" in reader.fieldnames:
            for row in reader:
                preds[str(row["id"])] = str(row["ret"])
        else:
            f.seek(0)
            reader2 = csv.reader(f)
            for row in reader2:
                if len(row) >= 2 and row[0] != "id":
                    preds[str(row[0])] = str(row[1])
    return preds


def main():
    ap = argparse.ArgumentParser(description="Local validation accuracy: compare prediction CSV with valid.json answers.")
    ap.add_argument("--gold_file", required=True)
    ap.add_argument("--pred_csv", required=True)
    ap.add_argument("--error_csv", default="run_logs/errors.csv")
    ap.add_argument("--metrics_json", default="", help="Optional path to save total/correct/missing/accuracy.")
    args = ap.parse_args()
    gold = load_json_auto(args.gold_file)
    pred = load_pred_csv(args.pred_csv)
    total, correct, missing = 0, 0, 0
    Path(args.error_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(args.error_csv, "w", encoding="utf-8", newline="") as ferr:
        writer = csv.writer(ferr)
        writer.writerow(["id", "question", "gold", "pred", "gold_norm", "pred_norm"])
        for i, row in enumerate(gold):
            rid = get_id(row, i)
            g = clean_answer_for_submit(get_answer(row))
            p = pred.get(rid, "")
            total += 1
            if rid not in pred:
                missing += 1
            if is_equiv(p, g):
                correct += 1
            else:
                writer.writerow([rid, get_question(row), g, p, canonical_string(g), canonical_string(p)])
    acc = correct / total if total else 0.0
    metrics = {
        "gold_file": args.gold_file,
        "pred_csv": args.pred_csv,
        "error_csv": args.error_csv,
        "total": total,
        "correct": correct,
        "missing": missing,
        "accuracy": acc,
    }
    if args.metrics_json:
        Path(args.metrics_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.metrics_json).write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"Errors saved to {args.error_csv}")

if __name__ == "__main__":
    main()
