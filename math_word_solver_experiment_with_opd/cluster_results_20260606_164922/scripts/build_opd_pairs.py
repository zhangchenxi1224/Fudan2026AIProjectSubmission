# -*- coding: utf-8 -*-
"""Build OPD-style preference pairs from student rollouts.

The key difference from ordinary offline DPO data construction is that `rejected`
responses are sampled from the current student policy. This makes the preference data
on-policy with respect to the student and targets its actual failure modes.

Modes for chosen response:
1. If a correct student rollout exists, use it as chosen.
2. If all student rollouts are wrong and teacher API is available, ask a stronger
   teacher to produce a concise correction constrained by the gold answer.
3. If teacher is not available and --allow_gold_fallback is set, use a short verified
   gold-answer response. This is weaker than real OPD but keeps the pipeline runnable.

Modes for rejected response:
1. Prefer an incorrect student rollout.
2. If all rollouts are correct, create a synthetic rejected response by perturbing the
   final answer; this keeps a small number of easy examples but is marked in metadata.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from collections import Counter
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import requests
from tqdm import tqdm

from answer_normalizer import clean_answer_for_submit, extract_final_answer, is_equiv

TEACHER_SYSTEM = """你是小学数学应用题的强教师模型。现在给你题目、标准答案和一个学生模型的错误解答。
请完成两件事：
1. 用不超过150字写出正确、可验证的解题步骤。
2. 最后一行必须写成 <answer>标准答案</answer>，其中标准答案必须与给定 gold_answer 完全一致。
只能使用题目中的信息，不要引入外部事实；不要输出 Markdown。"""


def iter_jsonl(path: str | Path) -> Iterable[Dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSONL at {path}:{line_no}: {e}") from e


def perturb_answer(ans: str, rng: random.Random) -> str:
    ans = clean_answer_for_submit(ans)
    percent = ans.endswith("%")
    core = ans[:-1] if percent else ans
    try:
        if "又" in core:
            a, rest = core.split("又", 1)
            b, c = rest.split("/", 1)
            frac = Fraction(int(a), 1) + Fraction(int(b), int(c))
        elif "/" in core:
            b, c = core.split("/", 1)
            frac = Fraction(int(b), int(c))
        else:
            frac = Fraction(Decimal(core))
        candidates = [frac + 1, frac - 1, frac * 2]
        candidates = [x for x in candidates if x != frac]
        wrong = rng.choice(candidates)
        if wrong.denominator == 1:
            s = str(wrong.numerator)
        else:
            s = f"{wrong.numerator}/{wrong.denominator}"
        return s + ("%" if percent else "")
    except Exception:
        return ans + "1" if not ans.endswith("1") else ans + "0"


def replace_or_append_answer(response: str, answer: str) -> str:
    response = (response or "").strip()
    if not response:
        return f"<answer>{answer}</answer>"
    if re.search(r"<answer>.*?</answer>", response, flags=re.DOTALL | re.IGNORECASE):
        return re.sub(r"<answer>.*?</answer>", f"<answer>{answer}</answer>", response, flags=re.DOTALL | re.IGNORECASE)
    if len(response) <= 32:
        return f"{response}\n<answer>{answer}</answer>"
    return response.rstrip() + f"\n<answer>{answer}</answer>"


def call_openai_compatible(base_url: str, api_key: str, model: str, messages, temperature: float, timeout: int) -> str:
    url = base_url.rstrip("/")
    if not url.endswith("/chat/completions"):
        url += "/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
    }
    r = requests.post(url, headers=headers, json=payload, timeout=timeout)
    r.raise_for_status()
    data = r.json()
    return data["choices"][0]["message"]["content"]


def teacher_correct(
    *,
    question: str,
    gold_answer: str,
    rejected: str,
    base_url: str,
    api_key: str,
    model: str,
    temperature: float,
    timeout: int,
) -> Tuple[str, bool, str]:
    user = (
        f"题目：{question}\n"
        f"gold_answer：{gold_answer}\n"
        f"学生错误解答：{rejected}\n\n"
        f"请输出正确解法，最后必须写 <answer>{gold_answer}</answer>。"
    )
    messages = [{"role": "system", "content": TEACHER_SYSTEM}, {"role": "user", "content": user}]
    last_err = ""
    for attempt in range(3):
        try:
            text = call_openai_compatible(base_url, api_key, model, messages, temperature, timeout)
            pred = extract_final_answer(text)
            if is_equiv(pred, gold_answer):
                if "<answer>" not in text:
                    text = text.rstrip() + f"\n<answer>{gold_answer}</answer>"
                return text.strip(), True, ""
            last_err = f"teacher final answer {pred!r} != gold {gold_answer!r}"
        except Exception as e:
            last_err = repr(e)
        time.sleep(1.0 + attempt)
    return "", False, last_err


def choose_pair(obj: Dict[str, Any], args, rng: random.Random) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    q = str(obj.get("question", ""))
    gold = clean_answer_for_submit(obj.get("answer", ""))
    prompt = str(obj.get("prompt", ""))
    rollouts = list(obj.get("rollouts", []))
    correct = [r for r in rollouts if bool(r.get("correct"))]
    wrong = [r for r in rollouts if not bool(r.get("correct"))]

    meta: Dict[str, Any] = {
        "id": obj.get("id"),
        "question": q,
        "answer": gold,
        "num_samples": len(rollouts),
        "num_correct": len(correct),
        "chosen_source": "",
        "rejected_source": "",
        "skip_reason": "",
    }

    # Chosen response: prefer a concise correct rollout, otherwise teacher correction.
    chosen = ""
    if correct:
        correct = sorted(correct, key=lambda r: (len(str(r.get("response", ""))), r.get("sample_id", 0)))
        chosen = str(correct[0].get("response", "")).strip()
        chosen = replace_or_append_answer(chosen, gold)
        meta["chosen_source"] = "student_correct_rollout"
    else:
        if args.teacher_mode == "api":
            if not (args.base_url and args.teacher_model and args.api_key):
                meta["skip_reason"] = "teacher_api_not_configured"
                return None, meta
            rejected_for_teacher = str(wrong[0].get("response", "")) if wrong else ""
            text, ok, err = teacher_correct(
                question=q,
                gold_answer=gold,
                rejected=rejected_for_teacher,
                base_url=args.base_url,
                api_key=args.api_key,
                model=args.teacher_model,
                temperature=args.teacher_temperature,
                timeout=args.timeout,
            )
            if ok:
                chosen = text
                meta["chosen_source"] = "teacher_correction"
            elif args.allow_gold_fallback:
                chosen = f"根据题目数量关系计算，可得最终答案为 {gold}。\n<answer>{gold}</answer>"
                meta["chosen_source"] = "gold_fallback_after_teacher_fail"
                meta["teacher_error"] = err
            else:
                meta["skip_reason"] = "teacher_failed:" + err
                return None, meta
        elif args.allow_gold_fallback:
            chosen = f"根据题目数量关系计算，可得最终答案为 {gold}。\n<answer>{gold}</answer>"
            meta["chosen_source"] = "gold_fallback"
        else:
            meta["skip_reason"] = "no_correct_rollout_and_no_teacher"
            return None, meta

    # Rejected response: prefer actual wrong student response.
    rejected = ""
    if wrong:
        # Prefer a wrong answer whose extracted answer is non-empty and not too short.
        wrong = sorted(wrong, key=lambda r: (0 if str(r.get("pred_answer", "")) else 1, r.get("sample_id", 0)))
        rejected = str(wrong[0].get("response", "")).strip()
        if not rejected:
            rejected = f"<answer>{wrong[0].get('pred_answer', '')}</answer>"
        meta["rejected_source"] = "student_wrong_rollout"
        meta["rejected_answer"] = clean_answer_for_submit(wrong[0].get("pred_answer", ""))
    else:
        wrong_answer = perturb_answer(gold, rng)
        rejected = replace_or_append_answer(chosen, wrong_answer)
        meta["rejected_source"] = "synthetic_perturbed_answer"
        meta["rejected_answer"] = wrong_answer

    chosen_answer = extract_final_answer(chosen)
    rejected_answer = extract_final_answer(rejected)
    meta["chosen_answer"] = chosen_answer
    meta["rejected_answer"] = rejected_answer

    if not is_equiv(chosen_answer, gold):
        meta["skip_reason"] = f"chosen_not_gold:{chosen_answer!r}!={gold!r}"
        return None, meta
    if is_equiv(rejected_answer, gold):
        if args.force_bad_rejected_if_equiv:
            wrong_answer = perturb_answer(gold, rng)
            rejected = replace_or_append_answer(rejected, wrong_answer)
            rejected_answer = extract_final_answer(rejected)
            meta["rejected_source"] += "+forced_perturb"
            meta["rejected_answer"] = rejected_answer
        else:
            meta["skip_reason"] = "rejected_equiv_to_gold"
            return None, meta

    pair = {
        "id": str(obj.get("id")),
        "prompt": prompt,
        "chosen": chosen,
        "rejected": rejected,
        "answer": gold,
        "chosen_source": meta["chosen_source"],
        "rejected_source": meta["rejected_source"],
        "chosen_answer": meta["chosen_answer"],
        "rejected_answer": meta["rejected_answer"],
        "num_samples": meta["num_samples"],
        "num_correct": meta["num_correct"],
    }
    return pair, meta


def main():
    ap = argparse.ArgumentParser(description="OPD step 2: build chosen/rejected pairs from on-policy rollouts.")
    ap.add_argument("--rollouts", required=True, help="Output of build_opd_rollouts.py")
    ap.add_argument("--output", required=True, help="DPO JSONL with prompt/chosen/rejected")
    ap.add_argument("--stats_output", default="", help="Optional JSON statistics file")
    ap.add_argument("--teacher_mode", choices=["none", "api"], default="none")
    ap.add_argument("--base_url", default=os.getenv("TEACHER_BASE_URL") or os.getenv("AIGW_BASE_URL", ""))
    ap.add_argument("--api_key_env", default=os.getenv("TEACHER_API_KEY_ENV", "TEACHER_API_KEY"))
    ap.add_argument("--teacher_model", default=os.getenv("TEACHER_MODEL") or os.getenv("AIGW_MODEL", ""))
    ap.add_argument("--teacher_temperature", type=float, default=0.2)
    ap.add_argument("--timeout", type=int, default=90)
    ap.add_argument("--allow_gold_fallback", action="store_true", help="Use gold-answer placeholder when no correct rollout/teacher correction is available")
    ap.add_argument("--force_bad_rejected_if_equiv", action="store_true", default=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    args.api_key = os.getenv(args.api_key_env, "") or os.getenv("TEACHER_API_KEY", "") or os.getenv("AIGW_API_KEY", "")

    rng = random.Random(args.seed)
    rows = list(iter_jsonl(args.rollouts))
    if args.limit:
        rows = rows[: args.limit]

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    counters = Counter()
    source_counters = Counter()
    examples_skipped: List[Dict[str, Any]] = []

    with out_path.open("w", encoding="utf-8") as f:
        for obj in tqdm(rows, desc="opd-pairs"):
            counters["total_rollout_items"] += 1
            counters["total_samples"] += int(obj.get("num_samples", len(obj.get("rollouts", []))))
            if int(obj.get("num_correct", 0)) > 0:
                counters["pass_at_k_items"] += 1
            first = obj.get("rollouts", [{}])[0] if obj.get("rollouts") else {}
            if first.get("correct"):
                counters["first_sample_correct_items"] += 1
            pair, meta = choose_pair(obj, args, rng)
            if pair is None:
                counters["skipped"] += 1
                reason = meta.get("skip_reason", "unknown")
                counters[f"skip::{reason.split(':')[0]}"] += 1
                if len(examples_skipped) < 20:
                    examples_skipped.append(meta)
                continue
            counters["pairs"] += 1
            source_counters[f"chosen::{pair['chosen_source']}"] += 1
            source_counters[f"rejected::{pair['rejected_source']}"] += 1
            f.write(json.dumps(pair, ensure_ascii=False) + "\n")

    stats = {
        "rollouts_file": str(args.rollouts),
        "pairs_file": str(args.output),
        "counters": dict(counters),
        "source_counters": dict(source_counters),
        "pass_at_k": counters["pass_at_k_items"] / counters["total_rollout_items"] if counters["total_rollout_items"] else 0.0,
        "first_sample_accuracy": counters["first_sample_correct_items"] / counters["total_rollout_items"] if counters["total_rollout_items"] else 0.0,
        "pair_yield": counters["pairs"] / counters["total_rollout_items"] if counters["total_rollout_items"] else 0.0,
        "examples_skipped": examples_skipped,
    }
    if args.stats_output:
        sp = Path(args.stats_output)
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
