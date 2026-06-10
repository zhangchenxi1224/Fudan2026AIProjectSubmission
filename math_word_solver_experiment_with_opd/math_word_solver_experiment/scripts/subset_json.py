# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
from data_utils import load_json_auto, dump_json


def main():
    ap = argparse.ArgumentParser(description="Write the first N rows from a JSON/JSONL file.")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--limit", type=int, required=True)
    args = ap.parse_args()
    if args.limit < 1:
        raise SystemExit("--limit must be >= 1")
    rows = load_json_auto(args.input)[: args.limit]
    dump_json(args.output, rows)
    print(f"Wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
