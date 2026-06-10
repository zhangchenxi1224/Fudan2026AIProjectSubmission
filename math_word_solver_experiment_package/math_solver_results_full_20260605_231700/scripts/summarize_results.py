# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def method_from_path(path: Path) -> str:
    name = path.stem
    return name[len("metrics_"):] if name.startswith("metrics_") else name


def main():
    ap = argparse.ArgumentParser(description="Summarize local validation metrics JSON files.")
    ap.add_argument("--metrics_dir", default="run_logs")
    ap.add_argument("--output_csv", default="run_logs/summary.csv")
    ap.add_argument("--output_md", default="run_logs/summary.md")
    args = ap.parse_args()

    metrics_dir = Path(args.metrics_dir)
    rows = []
    for path in sorted(metrics_dir.glob("metrics_*.json")):
        obj = json.loads(path.read_text(encoding="utf-8"))
        rows.append({
            "method": method_from_path(path),
            "total": obj.get("total", ""),
            "correct": obj.get("correct", ""),
            "missing": obj.get("missing", ""),
            "accuracy": obj.get("accuracy", ""),
            "pred_csv": obj.get("pred_csv", ""),
            "error_csv": obj.get("error_csv", ""),
        })

    out_csv = Path(args.output_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["method", "total", "correct", "missing", "accuracy", "pred_csv", "error_csv"])
        writer.writeheader()
        writer.writerows(rows)

    lines = ["| method | total | correct | missing | accuracy |", "|---|---:|---:|---:|---:|"]
    for r in rows:
        acc = r["accuracy"]
        acc_s = f"{float(acc):.4f}" if isinstance(acc, (int, float)) else str(acc)
        lines.append(f"| {r['method']} | {r['total']} | {r['correct']} | {r['missing']} | {acc_s} |")
    out_md = Path(args.output_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(rows)} rows to {out_csv} and {out_md}")


if __name__ == "__main__":
    main()
