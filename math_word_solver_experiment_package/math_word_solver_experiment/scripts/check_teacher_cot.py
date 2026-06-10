# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description="Fail fast when teacher CoT generation fell back to placeholders.")
    ap.add_argument("--input", required=True)
    ap.add_argument("--min_ok", type=int, default=1)
    args = ap.parse_args()

    path = Path(args.input)
    total = 0
    ok = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            total += 1
            row = json.loads(line)
            ok += bool(row.get("teacher_ok"))

    print(json.dumps({"input": str(path), "total": total, "teacher_ok": ok}, ensure_ascii=False))
    if ok < args.min_ok:
        raise SystemExit(
            f"teacher_ok={ok} < min_ok={args.min_ok}. "
            "Teacher API was not used successfully; refusing to continue training on fallback CoT."
        )


if __name__ == "__main__":
    main()
