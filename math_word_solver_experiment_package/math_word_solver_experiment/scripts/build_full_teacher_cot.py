# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Optional

from answer_normalizer import clean_answer_for_submit, is_equiv
from build_cot_with_teacher_parallel import DEFAULT_TEACHER_BASE_URL, DEFAULT_TEACHER_MODEL, SYSTEM_PROMPT, call_teacher, parse_json_object
from data_utils import get_answer, get_id, get_instruction, get_question, load_json_auto


def load_rows_by_id(path: str) -> Dict[str, Dict[str, Any]]:
    if not path or not Path(path).exists():
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    for i, row in enumerate(load_json_auto(path)):
        rid = get_id(row, i)
        if row.get("teacher_ok"):
            out[rid] = row
    return out


def normalize_teacher_row(row: Dict[str, Any], source_row: Dict[str, Any], fallback_index: int) -> Dict[str, Any]:
    rid = get_id(source_row, fallback_index)
    gold = clean_answer_for_submit(get_answer(source_row))
    solution = str(row.get("solution") or row.get("response") or "").strip()
    if "<answer>" not in solution:
        solution = f"{solution}\n<answer>{gold}</answer>".strip()
    out = dict(source_row)
    out.update(
        {
            "id": rid,
            "instruction": get_instruction(source_row),
            "question": get_question(source_row),
            "answer": gold,
            "solution": solution,
            "teacher_final_answer": clean_answer_for_submit(row.get("teacher_final_answer") or gold),
            "teacher_ok": True,
        }
    )
    return out


def write_ordered(path: Path, full_rows: list[Dict[str, Any]], done: Dict[str, Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for i, row in enumerate(full_rows):
            rid = get_id(row, i)
            if rid in done:
                f.write(json.dumps(done[rid], ensure_ascii=False) + "\n")


def build_prompt(row: Dict[str, Any], index: int) -> tuple[str, list[Dict[str, str]], str]:
    q = get_question(row)
    gold = clean_answer_for_submit(get_answer(row))
    user = (
        f"题目：{q}\n"
        f"gold_answer：{gold}\n"
        "请写出不超过120字的中文解题步骤，并确保 final_answer 等于 gold_answer。"
    )
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
    return gold, messages, get_id(row, index)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build full-train real-teacher CoT by reusing existing rows and filling missing ids.")
    ap.add_argument("--input", required=True, help="Full train.json.")
    ap.add_argument("--base", required=True, help="Existing real-teacher CoT JSONL, usually train split only.")
    ap.add_argument("--output", required=True)
    ap.add_argument("--base_url", default=os.getenv("TEACHER_BASE_URL") or os.getenv("AIGW_BASE_URL") or DEFAULT_TEACHER_BASE_URL)
    ap.add_argument("--api_key_env", default=os.getenv("TEACHER_API_KEY_ENV", "AIGW_API_KEY"))
    ap.add_argument("--model", default=os.getenv("TEACHER_MODEL") or os.getenv("AIGW_MODEL") or DEFAULT_TEACHER_MODEL)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--timeout", type=int, default=90)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--min_ok", type=int, default=0)
    ap.add_argument("--checkpoint_every", type=int, default=20)
    args = ap.parse_args()

    full_rows = load_json_auto(args.input)
    output_path = Path(args.output)
    base_rows = load_rows_by_id(args.base)
    existing_rows = load_rows_by_id(args.output)

    done: Dict[str, Dict[str, Any]] = {}
    for i, row in enumerate(full_rows):
        rid = get_id(row, i)
        if rid in existing_rows:
            done[rid] = normalize_teacher_row(existing_rows[rid], row, i)
        elif rid in base_rows:
            done[rid] = normalize_teacher_row(base_rows[rid], row, i)

    api_key = os.getenv(args.api_key_env, "") or os.getenv("TEACHER_API_KEY", "") or os.getenv("AIGW_API_KEY", "")
    if not (args.base_url and api_key and args.model):
        raise SystemExit("Need teacher API credentials; fallback is intentionally disabled.")

    pending = [(i, row) for i, row in enumerate(full_rows) if get_id(row, i) not in done]

    def build_one(item) -> tuple[str, Optional[Dict[str, Any]], str]:
        i, row = item
        gold, messages, rid = build_prompt(row, i)
        err = ""
        for attempt in range(3):
            try:
                text = call_teacher(args.base_url, api_key, args.model, messages, args.temperature, args.timeout)
                obj = parse_json_object(text)
                if obj:
                    solution = str(obj.get("solution", "")).strip()
                    final_answer = clean_answer_for_submit(obj.get("final_answer", ""))
                    if solution and is_equiv(final_answer, gold):
                        new_row = dict(row)
                        new_row.update(
                            {
                                "id": rid,
                                "instruction": get_instruction(row),
                                "question": get_question(row),
                                "answer": gold,
                                "solution": f"{solution}\n<answer>{gold}</answer>",
                                "teacher_final_answer": final_answer,
                                "teacher_ok": True,
                            }
                        )
                        return rid, new_row, ""
                    err = f"teacher final_answer={final_answer!r} != gold={gold!r}"
                else:
                    err = "teacher returned non-json"
            except Exception as exc:
                err = repr(exc)
            time.sleep(1.0 + attempt)
        return rid, None, err

    skipped = []
    if pending:
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
            futures = [executor.submit(build_one, item) for item in pending]
            for n, future in enumerate(as_completed(futures), 1):
                rid, new_row, err = future.result()
                if new_row is None:
                    skipped.append((rid, err))
                    print(f"SKIP id={rid}: {err}")
                    continue
                done[rid] = new_row
                if args.checkpoint_every > 0 and n % args.checkpoint_every == 0:
                    write_ordered(output_path, full_rows, done)
    write_ordered(output_path, full_rows, done)

    ok = sum(1 for i, row in enumerate(full_rows) if get_id(row, i) in done)
    result = {"output": str(output_path), "total_train": len(full_rows), "teacher_ok": ok, "reused": len(base_rows), "generated": len(pending) - len(skipped), "skipped": len(skipped)}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.min_ok and ok < args.min_ok:
        raise SystemExit(f"teacher_ok={ok} < min_ok={args.min_ok}")


if __name__ == "__main__":
    main()
