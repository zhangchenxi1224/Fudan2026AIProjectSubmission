# -*- coding: utf-8 -*-
from __future__ import annotations
import argparse, random
from data_utils import load_json_auto, dump_json


def main():
    ap = argparse.ArgumentParser(description="Split official train.json into train/valid for local evaluation.")
    ap.add_argument("--input", required=True)
    ap.add_argument("--train_out", default="data/train_split.json")
    ap.add_argument("--valid_out", default="data/valid.json")
    ap.add_argument("--valid_ratio", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    rows = load_json_auto(args.input)
    rng = random.Random(args.seed)
    idx = list(range(len(rows)))
    rng.shuffle(idx)
    n_valid = max(1, int(len(rows) * args.valid_ratio))
    valid_idx = set(idx[:n_valid])
    train = [r for i, r in enumerate(rows) if i not in valid_idx]
    valid = [r for i, r in enumerate(rows) if i in valid_idx]
    dump_json(args.train_out, train)
    dump_json(args.valid_out, valid)
    print(f"Saved {len(train)} training rows to {args.train_out}")
    print(f"Saved {len(valid)} validation rows to {args.valid_out}")

if __name__ == "__main__":
    main()
