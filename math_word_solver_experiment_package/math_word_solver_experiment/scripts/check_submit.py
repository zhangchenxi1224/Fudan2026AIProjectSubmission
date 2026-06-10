# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description="Validate a headerless submit CSV.")
    ap.add_argument("--csv", required=True)
    ap.add_argument("--expected_rows", type=int, default=8000)
    args = ap.parse_args()

    path = Path(args.csv)
    if not path.exists():
        raise SystemExit(f"Missing submit CSV: {path}")
    rows = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.reader(f):
            if row and row[0] != "id":
                rows.append(row)
    ids = [row[0] for row in rows if len(row) >= 2]
    answers = [row[1] for row in rows if len(row) >= 2]
    expected = {str(i) for i in range(args.expected_rows)}
    seen = set(ids)
    dupes = sorted({x for x in ids if ids.count(x) > 1}, key=lambda x: int(x) if x.isdigit() else x)
    missing = sorted(expected - seen, key=int)
    extra = sorted(seen - expected, key=lambda x: int(x) if x.isdigit() else x)
    blank = [ids[i] for i, answer in enumerate(answers) if not str(answer).strip()]
    result = {
        "csv": str(path),
        "rows": len(rows),
        "valid_width_rows": len(ids),
        "duplicates": len(dupes),
        "missing": len(missing),
        "extra": len(extra),
        "blank_answers": len(blank),
        "ok": len(rows) == args.expected_rows and len(ids) == args.expected_rows and not dupes and not missing and not extra and not blank,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["ok"]:
        raise SystemExit("submit CSV validation failed")


if __name__ == "__main__":
    main()
