# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Optional

import requests
from tqdm import tqdm

from answer_normalizer import clean_answer_for_submit, is_equiv
from data_utils import dump_jsonl, get_answer, get_id, get_instruction, get_question, load_json_auto

SYSTEM_PROMPT = (
    "You are a careful primary-school math teacher. Given a Chinese math word problem "
    "and the known gold_answer, write a concise, verifiable Chinese solution. "
    "Use only information from the problem. The final_answer must exactly match gold_answer. "
    "Return strict JSON with fields solution and final_answer, without Markdown."
)

DEFAULT_TEACHER_BASE_URL = "https://aigw.sotatts.online/v1"
DEFAULT_TEACHER_MODEL = "gpt-5.4"


def parse_json_object(text: str) -> Optional[Dict[str, Any]]:
    text = text.strip()
    try:
        return json.loads(text)
    except Exception:
        pass
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def call_teacher(base_url: str, api_key: str, model: str, messages, temperature: float, timeout: int) -> str:
    url = base_url.rstrip("/")
    if not url.endswith("/chat/completions"):
        url += "/chat/completions"
    payload = {"model": model, "messages": messages, "temperature": temperature}
    r = requests.post(
        url,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json=payload,
        timeout=timeout,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate real teacher CoT data with resumable parallel requests.")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--base_url", default=os.getenv("TEACHER_BASE_URL") or os.getenv("AIGW_BASE_URL") or DEFAULT_TEACHER_BASE_URL)
    ap.add_argument("--api_key_env", default=os.getenv("TEACHER_API_KEY_ENV", "AIGW_API_KEY"))
    ap.add_argument("--model", default=os.getenv("TEACHER_MODEL") or os.getenv("AIGW_MODEL") or DEFAULT_TEACHER_MODEL)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--timeout", type=int, default=90)
    ap.add_argument("--sleep", type=float, default=0.0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--allow_fallback", action="store_true")
    args = ap.parse_args()

    rows = load_json_auto(args.input)
    if args.limit:
        rows = rows[: args.limit]

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                done[str(obj.get("id"))] = obj

    api_key = os.getenv(args.api_key_env, "") or os.getenv("TEACHER_API_KEY", "") or os.getenv("AIGW_API_KEY", "")
    teacher_available = bool(args.base_url and api_key and args.model)
    if not teacher_available and not args.allow_fallback:
        raise SystemExit("Need teacher API credentials, or add --allow_fallback for an intentional placeholder run.")

    pending = [(i, row) for i, row in enumerate(rows) if get_id(row, i) not in done]

    def build_one(item):
        i, row = item
        rid = get_id(row, i)
        q = get_question(row)
        gold = clean_answer_for_submit(get_answer(row))
        user = (
            f"题目：{q}\n"
            f"gold_answer：{gold}\n"
            "请写出不超过120字的中文解题步骤，并确保 final_answer 等于 gold_answer。"
        )
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
        solution, final_answer, ok = "", "", False
        err = ""
        if teacher_available:
            for attempt in range(3):
                try:
                    text = call_teacher(args.base_url, api_key, args.model, messages, args.temperature, args.timeout)
                    obj = parse_json_object(text)
                    if obj:
                        solution = str(obj.get("solution", "")).strip()
                        final_answer = clean_answer_for_submit(obj.get("final_answer", ""))
                        ok = bool(solution) and is_equiv(final_answer, gold)
                    if ok:
                        break
                    err = f"teacher final_answer={final_answer!r} != gold={gold!r}"
                except Exception as e:
                    err = repr(e)
                time.sleep(1.0 + attempt)
        else:
            err = "teacher disabled; using fallback"

        if not ok:
            if not args.allow_fallback:
                return rid, None, err
            solution = f"根据题目数量关系计算，最终得到 {gold}。"
            final_answer = gold

        new_row = dict(row)
        new_row.update(
            {
                "id": rid,
                "instruction": get_instruction(row),
                "question": q,
                "answer": gold,
                "solution": f"{solution}\n<answer>{gold}</answer>",
                "teacher_final_answer": final_answer,
                "teacher_ok": ok,
            }
        )
        if args.sleep:
            time.sleep(args.sleep)
        return rid, new_row, err

    skipped = []
    with out_path.open("a", encoding="utf-8") as f:
        if args.workers <= 1:
            iterator = (build_one(item) for item in tqdm(pending, desc="teacher-cot"))
        else:
            executor = ThreadPoolExecutor(max_workers=args.workers)
            futures = [executor.submit(build_one, item) for item in pending]
            iterator = (future.result() for future in tqdm(as_completed(futures), total=len(futures), desc="teacher-cot"))
        try:
            for rid, new_row, err in iterator:
                if new_row is None:
                    skipped.append((rid, err))
                    print(f"SKIP id={rid}: {err}")
                    continue
                f.write(json.dumps(new_row, ensure_ascii=False) + "\n")
                f.flush()
        finally:
            if args.workers > 1:
                try:
                    executor.shutdown(wait=False, cancel_futures=True)
                except TypeError:
                    executor.shutdown(wait=False)

    print(json.dumps({"output": str(out_path), "already_done": len(done), "new": len(pending) - len(skipped), "skipped": len(skipped)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
