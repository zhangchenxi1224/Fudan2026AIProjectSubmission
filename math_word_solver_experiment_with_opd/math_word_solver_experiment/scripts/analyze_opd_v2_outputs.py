# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable

DIRTY_RE = re.compile(
    r"Human:|Question:|Write a program|def solution|```|#\d|答案|解析|详细|"
    r"please|Given the|You are|function|class\s+|import\s+",
    re.IGNORECASE,
)


def iter_jsonl(path: str | Path) -> Iterable[Dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                yield {"id": f"__malformed_{line_no}", "raw_responses": [line], "malformed": True}


def analyze(raw_path: str | Path) -> Dict[str, Any]:
    items = 0
    dirty_items = 0
    malformed_items = 0
    response_count = 0
    total_len = 0
    max_len = 0
    for row in iter_jsonl(raw_path):
        items += 1
        raw_responses = row.get("raw_responses") or []
        if not isinstance(raw_responses, list):
            raw_responses = [raw_responses]
        item_dirty = bool(row.get("malformed"))
        malformed_items += 1 if row.get("malformed") else 0
        for resp in raw_responses:
            s = str(resp or "")
            response_count += 1
            total_len += len(s)
            max_len = max(max_len, len(s))
            if "\n" in s.strip() or DIRTY_RE.search(s):
                item_dirty = True
        if item_dirty:
            dirty_items += 1
    return {
        "raw_output": str(raw_path),
        "items": items,
        "dirty_items": dirty_items,
        "dirty_rate": dirty_items / items if items else 0.0,
        "malformed_items": malformed_items,
        "response_count": response_count,
        "avg_response_len": total_len / response_count if response_count else 0.0,
        "max_response_len": max_len,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Analyze OPD-v2 generation cleanliness.")
    ap.add_argument("--raw_output", required=True)
    ap.add_argument("--metrics_json", default="")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    result = analyze(args.raw_output)
    if args.metrics_json and Path(args.metrics_json).exists():
        result["metrics"] = json.loads(Path(args.metrics_json).read_text(encoding="utf-8"))
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
