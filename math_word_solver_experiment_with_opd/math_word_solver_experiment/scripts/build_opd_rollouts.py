# -*- coding: utf-8 -*-
"""Generate on-policy rollouts from the current student policy for OPD-style training.

This script must be run only on train/train_split data, never on test data. It samples
multiple answers from the *current* 0.5B student model. Later scripts convert these
student-induced trajectories into preference pairs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from peft import PeftModel

from data_utils import load_json_auto, get_id, get_question, get_answer
from answer_normalizer import clean_answer_for_submit, extract_final_answer, is_equiv
from infer_submit import build_messages, format_prompt


def _load_model_and_tokenizer(model_name_or_path: str, adapter_path: str = ""):
    tok_src = adapter_path or model_name_or_path
    tokenizer = AutoTokenizer.from_pretrained(tok_src, use_fast=False, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = (
        torch.bfloat16
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        else (torch.float16 if torch.cuda.is_available() else torch.float32)
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        torch_dtype=dtype,
        device_map="auto",
        trust_remote_code=True,
    )
    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return model, tokenizer


@torch.inference_mode()
def generate_rollouts(model, tokenizer, prompt: str, args) -> List[str]:
    inputs = tokenizer([prompt], return_tensors="pt")
    device = getattr(model, "device", None)
    if device is None:
        device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}

    temperature = args.temperature
    if args.samples_per_question > 1 and temperature <= 0:
        temperature = 0.7
    gen_kwargs = dict(
        max_new_tokens=args.max_new_tokens,
        do_sample=temperature > 0,
        temperature=temperature if temperature > 0 else None,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        num_return_sequences=args.samples_per_question,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    gen_kwargs = {k: v for k, v in gen_kwargs.items() if v is not None}
    outs = model.generate(**inputs, **gen_kwargs)
    prompt_len = inputs["input_ids"].shape[1]
    responses = []
    for out in outs:
        gen = out[prompt_len:]
        responses.append(tokenizer.decode(gen, skip_special_tokens=True).strip())
    return responses


def main():
    ap = argparse.ArgumentParser(description="OPD step 1: sample on-policy student rollouts on training data.")
    ap.add_argument("--input", required=True, help="train_split.json or train subset with gold answers; do not use test.json")
    ap.add_argument("--output", required=True, help="JSONL output containing rollouts per problem")
    ap.add_argument("--model_name_or_path", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--adapter_path", default="", help="Current student LoRA adapter, e.g. outputs/cot_sft/final_adapter")
    ap.add_argument("--prompt_mode", choices=["answer", "cot"], default="cot")
    ap.add_argument("--samples_per_question", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--max_new_tokens", type=int, default=192)
    ap.add_argument("--repetition_penalty", type=float, default=1.05)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume", action="store_true", help="Append only missing ids if output already exists")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    if args.samples_per_question < 1:
        raise ValueError("--samples_per_question must be >= 1")
    set_seed(args.seed)

    rows = load_json_auto(args.input)
    if args.limit:
        rows = rows[: args.limit]

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    done_ids = set()
    if args.resume and out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                done_ids.add(str(json.loads(line).get("id")))
            except Exception:
                pass

    model, tokenizer = _load_model_and_tokenizer(args.model_name_or_path, args.adapter_path)

    mode = "a" if args.resume else "w"
    with out_path.open(mode, encoding="utf-8") as f:
        for i, row in enumerate(tqdm(rows, desc="opd-rollout")):
            rid = get_id(row, i)
            if rid in done_ids:
                continue
            q = get_question(row)
            gold = clean_answer_for_submit(get_answer(row))
            messages = build_messages(row, args.prompt_mode)
            prompt = format_prompt(tokenizer, messages)
            responses = generate_rollouts(model, tokenizer, prompt, args)
            rollout_objs: List[Dict[str, Any]] = []
            for j, resp in enumerate(responses):
                pred = extract_final_answer(resp)
                rollout_objs.append({
                    "sample_id": j,
                    "response": resp,
                    "pred_answer": pred,
                    "correct": is_equiv(pred, gold),
                    "response_len_chars": len(resp),
                })
            obj = {
                "id": rid,
                "question": q,
                "answer": gold,
                "prompt_mode": args.prompt_mode,
                "prompt": prompt,
                "rollouts": rollout_objs,
                "num_correct": sum(1 for r in rollout_objs if r["correct"]),
                "num_samples": len(rollout_objs),
            }
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")
            f.flush()
    print(f"Saved OPD rollouts to {out_path}")


if __name__ == "__main__":
    main()
