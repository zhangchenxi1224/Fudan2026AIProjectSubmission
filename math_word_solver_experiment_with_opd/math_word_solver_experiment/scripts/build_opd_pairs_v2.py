# -*- coding: utf-8 -*-
"""Build answer-only OPD-v2 preference pairs.

This variant keeps the OPD on-policy signal but makes the DPO target match the
competition output surface: one compact answer string. Teacher or student CoT text is
kept only as metadata and is never used as the chosen completion.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from answer_normalizer import clean_answer_for_submit, extract_final_answer, is_equiv

ANSWER_RE = re.compile(r"-?\d+\s*/\s*\d+%?|-?\d+(?:\.\d+)?%?")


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


def load_teacher_verified_ids(path: str | Path) -> Set[str]:
    if not path or not Path(path).exists():
        return set()
    ids: Set[str] = set()
    for row in iter_jsonl(path):
        if str(row.get("chosen_source", "")) == "teacher_correction":
            ids.add(str(row.get("id")))
    return ids


def is_short_answer(value: Any, max_len: int = 24) -> bool:
    s = clean_answer_for_submit(value)
    if not s or len(s) > max_len:
        return False
    if any(x in s for x in ("\n", "\r", "<", ">", ":", "=", " ")):
        return False
    return bool(ANSWER_RE.fullmatch(s))


def short_answer(value: Any) -> str:
    return clean_answer_for_submit(value).replace(" ", "")


def perturb_answer(ans: str, rng: random.Random) -> str:
    ans = short_answer(ans)
    percent = ans.endswith("%")
    core = ans[:-1] if percent else ans
    try:
        if "/" in core:
            b, c = core.split("/", 1)
            frac = Fraction(int(b), int(c))
        else:
            frac = Fraction(Decimal(core))
        candidates = [frac + 1, frac - 1, frac * 2]
        candidates = [x for x in candidates if x != frac]
        wrong = rng.choice(candidates)
        if wrong.denominator == 1:
            out = str(wrong.numerator)
        else:
            out = f"{wrong.numerator}/{wrong.denominator}"
        return out + ("%" if percent else "")
    except Exception:
        return ans + "1" if not ans.endswith("1") else ans + "0"


def candidate_wrong_answer(rollout: Dict[str, Any]) -> str:
    pred = short_answer(rollout.get("pred_answer", ""))
    if is_short_answer(pred):
        return pred
    pred = short_answer(extract_final_answer(rollout.get("response", "")))
    return pred if is_short_answer(pred) else ""


def choose_real_wrong(wrong_rollouts: List[Dict[str, Any]], gold: str) -> Tuple[str, str]:
    candidates: List[Tuple[int, int, str, str]] = []
    for idx, rollout in enumerate(wrong_rollouts):
        pred = candidate_wrong_answer(rollout)
        if not pred:
            continue
        if is_equiv(pred, gold):
            continue
        response = str(rollout.get("response", ""))
        penalty = 1 if len(response) > 80 or "\n" in response else 0
        candidates.append((penalty, len(pred), pred, str(rollout.get("sample_id", idx))))
    if not candidates:
        return "", ""
    candidates.sort()
    _, _, pred, sample_id = candidates[0]
    return pred, sample_id


def build_pair(
    obj: Dict[str, Any],
    *,
    rng: random.Random,
    teacher_verified_ids: Set[str],
    max_synthetic: int,
    synthetic_used: int,
    require_prompt_mode: str,
) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any], int]:
    rid = str(obj.get("id"))
    prompt_mode = str(obj.get("prompt_mode", ""))
    gold = short_answer(obj.get("answer", ""))
    prompt = str(obj.get("prompt", ""))
    rollouts = list(obj.get("rollouts", []))
    correct = [r for r in rollouts if bool(r.get("correct"))]
    wrong = [r for r in rollouts if not bool(r.get("correct"))]
    meta: Dict[str, Any] = {
        "id": rid,
        "skip_reason": "",
        "prompt_mode": prompt_mode,
        "num_samples": len(rollouts),
        "num_correct": len(correct),
    }

    if require_prompt_mode and prompt_mode and prompt_mode != require_prompt_mode:
        meta["skip_reason"] = "prompt_mode_mismatch"
        return None, meta, synthetic_used
    if not prompt:
        meta["skip_reason"] = "empty_prompt"
        return None, meta, synthetic_used
    if not is_short_answer(gold):
        meta["skip_reason"] = "dirty_gold"
        return None, meta, synthetic_used

    rejected, sample_id = choose_real_wrong(wrong, gold)
    if rejected:
        chosen_source = "teacher_verified_cached" if (not correct and rid in teacher_verified_ids) else "gold_short_answer"
        pair = {
            "id": rid,
            "prompt": prompt,
            "chosen": gold,
            "rejected": rejected,
            "answer": gold,
            "chosen_source": chosen_source,
            "rejected_source": "student_wrong_answer_only",
            "rejected_sample_id": sample_id,
            "num_samples": len(rollouts),
            "num_correct": len(correct),
        }
        return pair, meta, synthetic_used

    if correct and synthetic_used < max_synthetic:
        rejected = perturb_answer(gold, rng)
        if is_short_answer(rejected) and not is_equiv(rejected, gold):
            pair = {
                "id": rid,
                "prompt": prompt,
                "chosen": gold,
                "rejected": rejected,
                "answer": gold,
                "chosen_source": "gold_short_answer",
                "rejected_source": "synthetic_perturbed_answer",
                "num_samples": len(rollouts),
                "num_correct": len(correct),
            }
            return pair, meta, synthetic_used + 1

    if wrong:
        meta["skip_reason"] = "no_valid_wrong_answer"
    elif correct:
        meta["skip_reason"] = "all_correct_no_synthetic"
    else:
        meta["skip_reason"] = "no_rollouts_or_no_wrong"
    return None, meta, synthetic_used


def main() -> None:
    ap = argparse.ArgumentParser(description="Build answer-only OPD-v2 DPO pairs from on-policy rollouts.")
    ap.add_argument("--rollouts", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--stats_output", default="")
    ap.add_argument("--teacher_pairs", default="data/opd_pairs_iter1.jsonl")
    ap.add_argument("--max_synthetic", type=int, default=0)
    ap.add_argument("--require_prompt_mode", default="answer")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    rows = list(iter_jsonl(args.rollouts))
    if args.limit:
        rows = rows[: args.limit]
    teacher_verified_ids = load_teacher_verified_ids(args.teacher_pairs)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    counters = Counter()
    source_counters = Counter()
    skipped_examples: List[Dict[str, Any]] = []
    chosen_len_sum = 0
    rejected_len_sum = 0
    synthetic_used = 0

    with out_path.open("w", encoding="utf-8") as f:
        for obj in rows:
            counters["total_rollout_items"] += 1
            pair, meta, synthetic_used = build_pair(
                obj,
                rng=rng,
                teacher_verified_ids=teacher_verified_ids,
                max_synthetic=max(0, args.max_synthetic),
                synthetic_used=synthetic_used,
                require_prompt_mode=args.require_prompt_mode,
            )
            if pair is None:
                counters["skipped"] += 1
                reason = str(meta.get("skip_reason", "unknown"))
                counters[f"skip::{reason}"] += 1
                if reason in {"dirty_gold", "no_valid_wrong_answer"}:
                    counters["skipped_dirty"] += 1
                if len(skipped_examples) < 20:
                    skipped_examples.append(meta)
                continue
            counters["pairs"] += 1
            if pair["rejected_source"] == "student_wrong_answer_only":
                counters["real_wrong_pairs"] += 1
            if pair["chosen_source"] == "teacher_verified_cached":
                counters["teacher_verified_pairs"] += 1
            if pair["rejected_source"] == "synthetic_perturbed_answer":
                counters["synthetic_pairs"] += 1
            source_counters[f"chosen::{pair['chosen_source']}"] += 1
            source_counters[f"rejected::{pair['rejected_source']}"] += 1
            chosen_len_sum += len(pair["chosen"])
            rejected_len_sum += len(pair["rejected"])
            f.write(json.dumps(pair, ensure_ascii=False) + "\n")

    pair_count = counters["pairs"]
    stats = {
        "rollouts_file": str(args.rollouts),
        "pairs_file": str(args.output),
        "teacher_pairs_file": str(args.teacher_pairs),
        "counters": dict(counters),
        "source_counters": dict(source_counters),
        "real_wrong_pairs": counters["real_wrong_pairs"],
        "teacher_verified_pairs": counters["teacher_verified_pairs"],
        "synthetic_pairs": counters["synthetic_pairs"],
        "skipped_dirty": counters["skipped_dirty"],
        "chosen_avg_len": chosen_len_sum / pair_count if pair_count else 0.0,
        "rejected_avg_len": rejected_len_sum / pair_count if pair_count else 0.0,
        "pair_yield": pair_count / counters["total_rollout_items"] if counters["total_rollout_items"] else 0.0,
        "examples_skipped": skipped_examples,
    }
    if args.stats_output:
        sp = Path(args.stats_output)
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
