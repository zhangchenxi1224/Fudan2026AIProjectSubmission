# -*- coding: utf-8 -*-
from __future__ import annotations
import argparse, json, os, re, time
from pathlib import Path
from typing import Dict, Any, Optional

import requests
from tqdm import tqdm

from data_utils import load_json_auto, dump_jsonl, get_id, get_question, get_instruction, get_answer
from answer_normalizer import clean_answer_for_submit, extract_final_answer, is_equiv

SYSTEM_PROMPT = """你是小学数学竞赛阅卷老师。请为给定应用题写出简洁、正确、可验证的中文解题步骤。
要求：
1. 只能使用题目给出的信息，不要引入外部事实。
2. 最终答案必须与给定 gold_answer 完全一致。
3. 返回严格 JSON，字段为 solution 和 final_answer，不要输出 Markdown。"""


def _parse_json_object(text: str) -> Optional[Dict[str, Any]]:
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


DEFAULT_TEACHER_BASE_URL = "https://aigw.sotatts.online/v1"
DEFAULT_TEACHER_MODEL = "gpt-5.4"


def call_openai_compatible(base_url: str, api_key: str, model: str, messages, temperature: float, timeout: int, response_format_json: bool = False) -> str:
    url = base_url.rstrip("/")
    if not url.endswith("/chat/completions"):
        url += "/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
    }
    if response_format_json:
        payload["response_format"] = {"type": "json_object"}
    r = requests.post(url, headers=headers, json=payload, timeout=timeout)
    r.raise_for_status()
    data = r.json()
    return data["choices"][0]["message"]["content"]


def main():
    ap = argparse.ArgumentParser(description="Generate CoT rationales for train.json using a stronger teacher model.")
    ap.add_argument("--input", required=True, help="train_split.json, never test.json")
    ap.add_argument("--output", required=True)
    ap.add_argument("--base_url", default=os.getenv("TEACHER_BASE_URL") or os.getenv("AIGW_BASE_URL") or DEFAULT_TEACHER_BASE_URL, help="OpenAI-compatible /v1 endpoint")
    ap.add_argument("--api_key_env", default=os.getenv("TEACHER_API_KEY_ENV", "AIGW_API_KEY"))
    ap.add_argument("--model", default=os.getenv("TEACHER_MODEL") or os.getenv("AIGW_MODEL") or DEFAULT_TEACHER_MODEL)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--timeout", type=int, default=90)
    ap.add_argument("--sleep", type=float, default=0.0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--allow_fallback", action="store_true", help="Write a gold-answer-only rationale if teacher fails.")
    ap.add_argument("--response_format_json", action="store_true", help="Send OpenAI response_format=json_object. Disabled by default because some gateways reject it.")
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
        raise SystemExit(
            "Need --base_url, --model and environment variable TEACHER_API_KEY. "
            "Add --allow_fallback only if you intentionally want gold-answer-only placeholder rationales."
        )

    with out_path.open("a", encoding="utf-8") as f:
        for i, row in enumerate(tqdm(rows, desc="teacher-cot")):
            rid = get_id(row, i)
            if rid in done:
                continue
            q = get_question(row)
            gold = clean_answer_for_submit(get_answer(row))
            user = (
                f"题目：{q}\n"
                f"gold_answer：{gold}\n"
                "请写出不超过120字的解题步骤，并确保 final_answer 等于 gold_answer。"
            )
            messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
            solution, final_answer, ok = "", "", False
            err = ""
            if teacher_available:
                for attempt in range(3):
                    try:
                        text = call_openai_compatible(args.base_url, api_key, args.model, messages, args.temperature, args.timeout, args.response_format_json)
                        obj = _parse_json_object(text)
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
                    print(f"SKIP id={rid}: {err}")
                    continue
                solution = f"根据题目数量关系计算，最终得到 {gold}。"
                final_answer = gold
            new_row = dict(row)
            new_row.update({
                "id": rid,
                "instruction": get_instruction(row),
                "question": q,
                "answer": gold,
                "solution": f"{solution}\n<answer>{gold}</answer>",
                "teacher_final_answer": final_answer,
                "teacher_ok": ok,
            })
            f.write(json.dumps(new_row, ensure_ascii=False) + "\n")
            f.flush()
            if args.sleep:
                time.sleep(args.sleep)
    print(f"CoT data saved to {out_path}")

if __name__ == "__main__":
    main()
