# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List

from answer_normalizer import clean_answer_for_submit, extract_final_answer, is_equiv
from data_utils import dump_jsonl, get_answer, get_id, get_instruction, get_question, load_json_auto


def ensure_answer_tag(response: str, answer: str) -> str:
    response = str(response or "").strip()
    if "<answer>" in response:
        return response
    return f"{response}\n<answer>{answer}</answer>".strip()


def sft_row(row_id: str, instruction: str, question: str, answer: str, response: str, source: str) -> Dict[str, Any]:
    return {
        "id": row_id,
        "instruction": instruction,
        "question": question,
        "answer": answer,
        "response": ensure_answer_tag(response, answer),
        "source": source,
    }


def iter_teacher_rows(path: str, require_teacher_ok: bool) -> Iterable[Dict[str, Any]]:
    if not path:
        return []
    rows = []
    for i, row in enumerate(load_json_auto(path)):
        if require_teacher_ok and not row.get("teacher_ok"):
            continue
        answer = clean_answer_for_submit(get_answer(row))
        response = str(row.get("solution") or row.get("response") or "").strip()
        if not answer or not response:
            continue
        rows.append(sft_row(f"teacher_{get_id(row, i)}", get_instruction(row), get_question(row), answer, response, "teacher_cot"))
    return rows


def load_raw_predictions(path: str) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    if not path or not Path(path).exists():
        return out
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            rid = str(obj.get("id"))
            raw = obj.get("raw_responses")
            if isinstance(raw, list):
                out.setdefault(rid, []).extend(str(x) for x in raw)
            elif obj.get("raw_response"):
                out.setdefault(rid, []).append(str(obj["raw_response"]))
    return out


def iter_rft_rows(gold_file: str, raw_file: str, max_rows: int, max_per_problem: int) -> List[Dict[str, Any]]:
    gold_rows = load_json_auto(gold_file)
    raw = load_raw_predictions(raw_file)
    out = []
    for i, row in enumerate(gold_rows):
        rid = get_id(row, i)
        gold = clean_answer_for_submit(get_answer(row))
        kept = 0
        for response in raw.get(rid, []):
            pred = extract_final_answer(response)
            if pred and is_equiv(pred, gold):
                out.append(sft_row(f"rft_{rid}_{kept}", get_instruction(row), get_question(row), gold, response, "rft_model_correct"))
                kept += 1
                if kept >= max_per_problem:
                    break
        if max_rows and len(out) >= max_rows:
            return out[:max_rows]
    return out


def iter_aug_rows(path: str, max_rows: int) -> List[Dict[str, Any]]:
    if not path or not Path(path).exists():
        return []
    out = []
    for i, row in enumerate(load_json_auto(path)):
        answer = clean_answer_for_submit(get_answer(row))
        response = str(row.get("solution") or row.get("response") or "").strip()
        if not answer or not response:
            continue
        out.append(sft_row(f"aug_{get_id(row, i)}", get_instruction(row), get_question(row), answer, response, "teacher_augmentation"))
        if max_rows and len(out) >= max_rows:
            break
    return out


def validate(rows: List[Dict[str, Any]]) -> None:
    bad = []
    for i, row in enumerate(rows):
        if not row.get("question") or not row.get("answer") or not row.get("response"):
            bad.append(i)
    if bad:
        raise SystemExit(f"Found {len(bad)} rows with empty question/answer/response; first bad indexes={bad[:10]}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Merge teacher CoT, correct sampled model CoT, and teacher augmentation into SFT JSONL.")
    ap.add_argument("--teacher_cot", required=True)
    ap.add_argument("--gold_file", required=True)
    ap.add_argument("--raw_file", required=True)
    ap.add_argument("--augmentation_file", default="")
    ap.add_argument("--output", required=True)
    ap.add_argument("--max_rft_rows", type=int, default=10800)
    ap.add_argument("--max_rft_per_problem", type=int, default=1)
    ap.add_argument("--max_aug_rows", type=int, default=4000)
    ap.add_argument("--require_teacher_ok", action="store_true")
    args = ap.parse_args()

    teacher_rows = list(iter_teacher_rows(args.teacher_cot, args.require_teacher_ok))
    rft_rows = iter_rft_rows(args.gold_file, args.raw_file, args.max_rft_rows, args.max_rft_per_problem)
    aug_rows = iter_aug_rows(args.augmentation_file, args.max_aug_rows)
    rows = teacher_rows + rft_rows + aug_rows
    validate(rows)
    dump_jsonl(args.output, rows)

    result = {
        "output": args.output,
        "total_rows": len(rows),
        "teacher_rows": len(teacher_rows),
        "rft_rows": len(rft_rows),
        "augmentation_rows": len(aug_rows),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
