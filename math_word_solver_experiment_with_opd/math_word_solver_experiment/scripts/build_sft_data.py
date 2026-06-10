# -*- coding: utf-8 -*-
from __future__ import annotations
import argparse
from data_utils import load_json_auto, dump_jsonl, get_id, get_question, get_instruction, get_answer
from answer_normalizer import clean_answer_for_submit


def fallback_cot(question: str, answer: str) -> str:
    return (
        "根据题意列出数量关系并逐步计算，注意只保留题目要求的最终数值。"
        f"已知正确计算结果为 {answer}。"
        f"\n<answer>{answer}</answer>"
    )


def main():
    ap = argparse.ArgumentParser(description="Build JSONL SFT data from train.json or teacher-generated CoT data.")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--mode", choices=["answer", "cot"], default="answer")
    ap.add_argument("--cot_field", default="solution")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    rows = load_json_auto(args.input)
    if args.limit:
        rows = rows[: args.limit]
    out = []
    for i, row in enumerate(rows):
        q = get_question(row)
        instruction = get_instruction(row)
        gold = clean_answer_for_submit(get_answer(row))
        if args.mode == "answer":
            response = gold
        else:
            solution = str(row.get(args.cot_field) or row.get("cot") or "").strip()
            if not solution:
                response = fallback_cot(q, gold)
            elif "<answer>" in solution:
                response = solution
            else:
                response = f"{solution}\n<answer>{gold}</answer>"
        out.append({
            "id": get_id(row, i),
            "instruction": instruction,
            "question": q,
            "answer": gold,
            "response": response,
        })
    dump_jsonl(args.output, out)
    print(f"Wrote {len(out)} SFT rows to {args.output}")

if __name__ == "__main__":
    main()
