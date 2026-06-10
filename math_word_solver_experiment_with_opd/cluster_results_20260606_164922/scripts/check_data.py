# -*- coding: utf-8 -*-
from __future__ import annotations
import argparse
from collections import Counter
from pathlib import Path
from data_utils import load_json_auto, get_question, get_answer, get_id
from answer_normalizer import clean_answer_for_submit


def main():
    ap = argparse.ArgumentParser(description="Validate train/test JSON files for the math solver task.")
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    args = ap.parse_args()
    train = load_json_auto(args.train)
    test = load_json_auto(args.test)
    print(f"train size = {len(train)}")
    print(f"test  size = {len(test)}")
    ids = [get_id(r, i) for i, r in enumerate(test)]
    dup = [k for k, v in Counter(ids).items() if v > 1]
    print(f"test duplicate ids = {len(dup)}")
    q_lens = [len(get_question(r)) for r in train]
    print(f"question length: min={min(q_lens)}, max={max(q_lens)}, avg={sum(q_lens)/len(q_lens):.1f}")
    ans = []
    bad = []
    for i, r in enumerate(train):
        try:
            ans.append(clean_answer_for_submit(get_answer(r)))
        except Exception as e:
            bad.append((get_id(r, i), repr(e)))
    print(f"train rows with unrecoverable answer = {len(bad)}")
    if bad:
        print("bad answer examples:", bad[:5])
    print("answer examples:", ans[:10])
    # Guardrail: official test should not include answers.
    test_answer_keys = [r for r in test if any(k in r for k in ("answer", "ret", "label", "target", "A"))]
    if test_answer_keys:
        print(f"WARNING: {len(test_answer_keys)} test rows contain an answer-like key. Do not use it for training.")

if __name__ == "__main__":
    main()
