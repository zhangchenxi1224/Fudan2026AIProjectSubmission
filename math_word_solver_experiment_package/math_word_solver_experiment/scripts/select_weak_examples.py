# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from answer_normalizer import clean_answer_for_submit
from data_utils import get_answer, get_id, get_instruction, get_question, load_json_auto
from eval_by_type import answer_type, classify_question


def main() -> None:
    ap = argparse.ArgumentParser(description="Select train-only weak-category examples for teacher augmentation.")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--categories", default="fraction_percent,unit_conversion,geometry")
    ap.add_argument("--answer_types", default="decimal,percent,fraction")
    ap.add_argument("--max_rows", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    categories = {x.strip() for x in args.categories.split(",") if x.strip()}
    answer_types = {x.strip() for x in args.answer_types.split(",") if x.strip()}
    rng = random.Random(args.seed)

    rows = []
    for i, row in enumerate(load_json_auto(args.input)):
        question = get_question(row)
        gold = clean_answer_for_submit(get_answer(row))
        category = classify_question(question)
        atype = answer_type(gold)
        if category not in categories and atype not in answer_types:
            continue
        rows.append(
            {
                "id": get_id(row, i),
                "instruction": get_instruction(row),
                "question": question,
                "answer": gold,
                "target_category": category,
                "target_answer_type": atype,
            }
        )

    rng.shuffle(rows)
    rows = rows[: args.max_rows]
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(out), "rows": len(rows), "max_rows": args.max_rows}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
