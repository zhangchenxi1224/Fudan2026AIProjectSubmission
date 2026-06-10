# -*- coding: utf-8 -*-
from __future__ import annotations
import argparse, csv, json
from collections import Counter, defaultdict
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig, set_seed
from peft import PeftModel

from data_utils import load_json_auto, get_id, get_question, get_instruction, DEFAULT_SYSTEM
from answer_normalizer import extract_final_answer, canonical_string

ANSWER_SYSTEM = (
    "你是一个严谨的小学数学应用题自动解题器。请读题并计算。"
    "最终只输出一个答案数字；不要输出单位、不要输出解释、不要输出多余文字。"
)
COT_SYSTEM = (
    "你是一个严谨的小学数学应用题自动解题器。请先简要推理，再把最终答案写在 <answer>...</answer> 中。"
    "最终答案只写数字、分数或百分数，不写单位。"
)


def build_messages(row: Dict[str, Any], prompt_mode: str, fewshots: Optional[List[Dict[str, str]]] = None):
    base_ins = get_instruction(row)
    if prompt_mode == "answer":
        system = ANSWER_SYSTEM + "\n" + base_ins
    else:
        system = COT_SYSTEM + "\n" + base_ins
    messages = [{"role": "system", "content": system}]
    if fewshots:
        for ex in fewshots:
            messages.append({"role": "user", "content": ex["question"]})
            if prompt_mode == "answer":
                messages.append({"role": "assistant", "content": ex["answer"]})
            else:
                resp = ex.get("response") or f"<answer>{ex['answer']}</answer>"
                messages.append({"role": "assistant", "content": resp})
    messages.append({"role": "user", "content": get_question(row)})
    return messages


def format_prompt(tokenizer, messages):
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    text = ""
    for m in messages:
        text += f"{m['role']}：{m['content']}\n"
    return text + "assistant："


@torch.inference_mode()
def generate_one(model, tokenizer, prompt: str, args) -> str:
    inputs = tokenizer([prompt], return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    gen_kwargs = dict(
        max_new_tokens=args.max_new_tokens,
        do_sample=args.temperature > 0,
        temperature=args.temperature if args.temperature > 0 else None,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    # Remove None values to avoid older Transformers warnings/errors.
    gen_kwargs = {k: v for k, v in gen_kwargs.items() if v is not None}
    out = model.generate(**inputs, **gen_kwargs)
    gen = out[0, inputs["input_ids"].shape[1]:]
    return tokenizer.decode(gen, skip_special_tokens=True).strip()


def vote_answers(raw_responses: List[str]) -> Tuple[str, Dict[str, int]]:
    answers = [extract_final_answer(x) for x in raw_responses]
    buckets = defaultdict(list)
    for a in answers:
        buckets[canonical_string(a)].append(a)
    counts = {k: len(v) for k, v in buckets.items()}
    best_key, _ = Counter(counts).most_common(1)[0]
    # Return the first surface form in the winning bucket.
    return buckets[best_key][0], counts


def load_fewshots(path: str, k: int) -> Optional[List[Dict[str, str]]]:
    if not path or k <= 0:
        return None
    rows = load_json_auto(path)[:k]
    out = []
    for r in rows:
        q = r.get("question") or r.get("problem") or r.get("text")
        a = r.get("answer") or r.get("ret") or r.get("label")
        resp = r.get("response") or r.get("solution")
        if q and a:
            out.append({"question": str(q), "answer": str(a), "response": str(resp) if resp else str(a)})
    return out


def load_existing_prediction_ids(path: str) -> set[str]:
    out: set[str] = set()
    p = Path(path)
    if not p.exists() or p.stat().st_size == 0:
        return out
    with open(p, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) >= 2 and row[0] != "id":
                out.add(str(row[0]))
    return out


def main():
    ap = argparse.ArgumentParser(description="Generate submit.csv for DataFountain math solver task.")
    ap.add_argument("--test_file", required=True)
    ap.add_argument("--output_csv", default="submit.csv")
    ap.add_argument("--raw_output", default="run_logs/raw_predictions.jsonl")
    ap.add_argument("--model_name_or_path", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--adapter_path", default="", help="LoRA adapter directory, e.g. outputs/sft_answer/final_adapter")
    ap.add_argument("--prompt_mode", choices=["answer", "cot"], default="answer")
    ap.add_argument("--fewshot_file", default="")
    ap.add_argument("--fewshot_k", type=int, default=0)
    ap.add_argument("--self_consistency_k", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top_p", type=float, default=0.9)
    ap.add_argument("--max_new_tokens", type=int, default=128)
    ap.add_argument("--repetition_penalty", type=float, default=1.05)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--include_header", action="store_true", help="Write id,ret header. Default matches official headerless submit.csv.")
    ap.add_argument("--resume", action="store_true", help="Append to existing output_csv/raw_output and skip ids already present in output_csv.")
    ap.add_argument("--flush_every", type=int, default=20, help="Flush CSV/raw files every N newly written rows.")
    args = ap.parse_args()
    set_seed(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.adapter_path or args.model_name_or_path, use_fast=False, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else (torch.float16 if torch.cuda.is_available() else torch.float32)
    model = AutoModelForCausalLM.from_pretrained(args.model_name_or_path, torch_dtype=dtype, device_map="auto", trust_remote_code=True)
    if args.adapter_path:
        model = PeftModel.from_pretrained(model, args.adapter_path)
    model.eval()

    rows = load_json_auto(args.test_file)
    fewshots = load_fewshots(args.fewshot_file, args.fewshot_k)
    Path(args.output_csv).parent.mkdir(parents=True, exist_ok=True)
    Path(args.raw_output).parent.mkdir(parents=True, exist_ok=True)
    done_ids = load_existing_prediction_ids(args.output_csv) if args.resume else set()
    csv_mode = "a" if args.resume and Path(args.output_csv).exists() else "w"
    raw_mode = "a" if args.resume and Path(args.raw_output).exists() else "w"
    with open(args.output_csv, csv_mode, encoding="utf-8", newline="") as fcsv, open(args.raw_output, raw_mode, encoding="utf-8") as fraw:
        writer = csv.writer(fcsv)
        if args.include_header and (csv_mode == "w" or Path(args.output_csv).stat().st_size == 0):
            writer.writerow(["id", "ret"])
        written = 0
        for i, row in enumerate(tqdm(rows, desc="infer")):
            rid = get_id(row, i)
            if str(rid) in done_ids:
                continue
            messages = build_messages(row, args.prompt_mode, fewshots)
            prompt = format_prompt(tokenizer, messages)
            raw_responses = []
            # For self-consistency, force sampling if k > 1.
            original_temp = args.temperature
            if args.self_consistency_k > 1 and args.temperature == 0:
                args.temperature = 0.7
            for _ in range(args.self_consistency_k):
                raw_responses.append(generate_one(model, tokenizer, prompt, args))
            args.temperature = original_temp
            answer, vote_counts = vote_answers(raw_responses)
            writer.writerow([rid, answer])
            fraw.write(json.dumps({
                "id": rid,
                "question": get_question(row),
                "answer": answer,
                "vote_counts": vote_counts,
                "raw_responses": raw_responses,
            }, ensure_ascii=False) + "\n")
            written += 1
            if args.flush_every > 0 and written % args.flush_every == 0:
                fcsv.flush()
                fraw.flush()
        fcsv.flush()
        fraw.flush()
    print(f"Submission saved to {args.output_csv}")
    print(f"Raw predictions saved to {args.raw_output}")

if __name__ == "__main__":
    main()
