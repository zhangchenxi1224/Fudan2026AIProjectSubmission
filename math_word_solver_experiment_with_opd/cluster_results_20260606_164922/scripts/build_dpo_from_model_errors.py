# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
import random
import re
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List

from answer_normalizer import clean_answer_for_submit, extract_final_answer, is_equiv
from data_utils import get_answer, get_id, get_instruction, get_question, load_json_auto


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
        wrong = rng.choice([x for x in candidates if x != frac])
        if wrong.denominator == 1:
            out = str(wrong.numerator)
        else:
            out = f"{wrong.numerator}/{wrong.denominator}"
        return out + ("%" if percent else "")
    except Exception:
        return ans + "1" if not ans.endswith("1") else ans + "0"


def replace_final_answer(response: str, wrong: str) -> str:
    if "<answer>" in response:
        return re.sub(r"<answer>.*?</answer>", f"<answer>{wrong}</answer>", response, flags=re.DOTALL)
    if len(response.strip()) <= 32:
        return wrong
    return response.rstrip() + f"\n<answer>{wrong}</answer>"


def make_prompt(instruction: str, question: str) -> str:
    return (
        f"<|im_start|>system\n{instruction}<|im_end|>\n"
        f"<|im_start|>user\n{question}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def load_chosen_rows(path: str) -> Dict[str, Dict[str, Any]]:
    if not path:
        return {}
    rows = load_json_auto(path)
    return {str(r.get("id")): r for r in rows if r.get("id") is not None}


def load_raw_predictions(path: str) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            rid = str(obj.get("id"))
            vals = obj.get("raw_responses")
            if isinstance(vals, list):
                out[rid] = [str(x) for x in vals]
            elif obj.get("raw_response"):
                out[rid] = [str(obj["raw_response"])]
    return out


def main():
    ap = argparse.ArgumentParser(description="Build DPO pairs using real wrong sampled model responses when available.")
    ap.add_argument("--gold_file", required=True, help="Train split JSON/JSONL with question and answer.")
    ap.add_argument("--raw_file", required=True, help="Raw JSONL produced by infer_submit.py on the train split.")
    ap.add_argument("--output", required=True)
    ap.add_argument("--chosen_file", default="", help="Optional SFT/CoT JSONL containing a response field for chosen.")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--fallback_perturb", action="store_true", help="Use answer perturbation if no real wrong response is found.")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    gold_rows = load_json_auto(args.gold_file)
    if args.limit:
        gold_rows = gold_rows[: args.limit]
    chosen_rows = load_chosen_rows(args.chosen_file)
    raw = load_raw_predictions(args.raw_file)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    total = real_wrong = perturb = skipped = 0
    with out_path.open("w", encoding="utf-8") as f:
        for i, row in enumerate(gold_rows):
            rid = get_id(row, i)
            q = get_question(row)
            ins = get_instruction(row)
            ans = clean_answer_for_submit(get_answer(row))
            chosen_row = chosen_rows.get(rid, {})
            chosen = str(chosen_row.get("response") or chosen_row.get("solution") or row.get("solution") or f"<answer>{ans}</answer>").strip()
            if "<answer>" not in chosen and len(chosen) > 32:
                chosen += f"\n<answer>{ans}</answer>"

            rejected = ""
            for resp in raw.get(rid, []):
                pred = extract_final_answer(resp)
                if pred and not is_equiv(pred, ans):
                    rejected = resp.strip()
                    real_wrong += 1
                    break
            if not rejected and args.fallback_perturb:
                rejected = replace_final_answer(chosen, perturb_answer(ans, rng))
                perturb += 1
            if not rejected:
                skipped += 1
                continue
            f.write(json.dumps({
                "id": rid,
                "prompt": make_prompt(ins, q),
                "chosen": chosen,
                "rejected": rejected,
                "answer": ans,
                "rejected_source": "model_error" if rid in raw and any(not is_equiv(extract_final_answer(x), ans) for x in raw.get(rid, [])) else "perturb",
            }, ensure_ascii=False) + "\n")
            total += 1

    print(json.dumps({
        "output": str(out_path),
        "total_pairs": total,
        "real_wrong_pairs": real_wrong,
        "perturb_fallback_pairs": perturb,
        "skipped": skipped,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
