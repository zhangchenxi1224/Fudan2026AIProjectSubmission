# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse

from data_utils import dump_jsonl


EXAMPLES = [
    {
        "id": "fewshot_apple_remaining",
        "question": "商店有4筐苹果，每筐55千克，已经卖出135千克，还剩多少千克苹果？",
        "answer": "85",
        "response": "先算苹果总重量：4×55=220。再减去已经卖出的135，220-135=85。\n<answer>85</answer>",
    },
    {
        "id": "fewshot_packing",
        "question": "玩具厂生产了960个电子玩具，每3个装一盒，每5盒装一箱，一共装了多少箱？",
        "answer": "64",
        "response": "每箱有3×5=15个玩具。960个玩具可以装960÷15=64箱。\n<answer>64</answer>",
    },
    {
        "id": "fewshot_times",
        "question": "食堂运来105千克萝卜，运来的青菜是萝卜的3倍，运来青菜多少千克？",
        "answer": "315",
        "response": "青菜重量是萝卜的3倍，所以用105×3=315。\n<answer>315</answer>",
    },
    {
        "id": "fewshot_ratio",
        "question": "某校男生人数的2/3等于女生人数的4/5，已知男生有150人，女生有多少人？",
        "answer": "125",
        "response": "男生人数的2/3是150×2/3=100。女生人数的4/5等于100，所以女生人数是100÷4/5=125。\n<answer>125</answer>",
    },
    {
        "id": "fewshot_arithmetic",
        "question": "91.64与7.36的和乘43.6与3.6的差，积是多少？",
        "answer": "3960",
        "response": "先算和：91.64+7.36=99。再算差：43.6-3.6=40。最后99×40=3960。\n<answer>3960</answer>",
    },
]


def main():
    ap = argparse.ArgumentParser(description="Write fixed CoT few-shot examples for prompt-only experiments.")
    ap.add_argument("--output", default="data/fewshot_cot_examples.jsonl")
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()
    rows = EXAMPLES[: max(0, args.k)]
    dump_jsonl(args.output, rows)
    print(f"Wrote {len(rows)} few-shot examples to {args.output}")


if __name__ == "__main__":
    main()
