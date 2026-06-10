# -*- coding: utf-8 -*-
from __future__ import annotations
import argparse, random, re
from fractions import Fraction
from decimal import Decimal
from data_utils import load_json_auto, dump_jsonl, get_id, get_question, get_instruction, get_answer
from answer_normalizer import clean_answer_for_submit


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
        choices = [frac + 1, frac - 1, frac * 2]
        wrong = rng.choice([x for x in choices if x != frac])
        if wrong.denominator == 1:
            s = str(wrong.numerator)
        else:
            s = f"{wrong.numerator}/{wrong.denominator}"
        return s + ("%" if percent else "")
    except Exception:
        # Fallback for non-numeric labels.
        return ans + "1" if not ans.endswith("1") else ans + "0"


def replace_final_answer(response: str, wrong: str) -> str:
    if "<answer>" in response:
        return re.sub(r"<answer>.*?</answer>", f"<answer>{wrong}</answer>", response, flags=re.DOTALL)
    # If the response is just a number, replace it; otherwise append a wrong final tag.
    if len(response.strip()) <= 32:
        return wrong
    return response.rstrip() + f"\n<answer>{wrong}</answer>"


def main():
    ap = argparse.ArgumentParser(description="Build preference pairs for DPO from SFT or CoT data.")
    ap.add_argument("--input", required=True, help="JSON/JSONL with question, answer and optional response/solution")
    ap.add_argument("--output", required=True)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    rows = load_json_auto(args.input)
    if args.limit:
        rows = rows[: args.limit]
    rng = random.Random(args.seed)
    out = []
    for i, row in enumerate(rows):
        rid = get_id(row, i)
        q = get_question(row)
        ins = get_instruction(row)
        ans = clean_answer_for_submit(row["answer"] if "answer" in row else get_answer(row))
        chosen = str(row.get("response") or row.get("solution") or f"<answer>{ans}</answer>").strip()
        if "<answer>" not in chosen and len(chosen) > 32:
            chosen = chosen + f"\n<answer>{ans}</answer>"
        wrong = perturb_answer(ans, rng)
        rejected = replace_final_answer(chosen, wrong)
        prompt = (
            f"<|im_start|>system\n{ins}<|im_end|>\n"
            f"<|im_start|>user\n{q}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
        out.append({"id": rid, "prompt": prompt, "chosen": chosen, "rejected": rejected, "answer": ans, "wrong_answer": wrong})
    dump_jsonl(args.output, out)
    print(f"Wrote {len(out)} DPO preference pairs to {args.output}")

if __name__ == "__main__":
    main()
