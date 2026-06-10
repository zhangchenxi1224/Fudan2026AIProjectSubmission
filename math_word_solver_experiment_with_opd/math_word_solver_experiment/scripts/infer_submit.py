# -*- coding: utf-8 -*-
from __future__ import annotations
import argparse, csv, importlib, json, re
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


def patch_peft_distributed_tensor_probe() -> None:
    """Keep PEFT 0.19 compatible with torch builds that do not expose DTensor as an attribute."""
    if not hasattr(torch, "distributed") or hasattr(torch.distributed, "tensor"):
        return
    torch.distributed.tensor = importlib.import_module("torch.distributed.tensor")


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


_NUMERIC_ANSWER_RE = re.compile(
    r"-?\d+\s*/\s*\d+%?|-?\d+(?:\.\d+)?%?"
)


def _first_nonempty_line(text: Any) -> str:
    for line in str(text or "").splitlines():
        line = line.strip()
        if line:
            return line
    return ""


def extract_answer_with_policy(response: Any, policy: str) -> str:
    if policy == "default":
        return extract_final_answer(response)
    if policy != "first_line":
        raise ValueError(f"Unknown answer extraction policy: {policy}")
    line = _first_nonempty_line(response)
    m = _NUMERIC_ANSWER_RE.search(line)
    if m:
        return m.group(0).replace(" ", "")
    return extract_final_answer(line or response)


def vote_answers(raw_responses: List[str], extraction_policy: str = "default") -> Tuple[str, Dict[str, int]]:
    answers = [extract_answer_with_policy(x, extraction_policy) for x in raw_responses]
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


def main():
    patch_peft_distributed_tensor_probe()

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
    ap.add_argument("--answer_extraction_policy", choices=["default", "first_line"], default="default")
    ap.add_argument("--include_header", action="store_true", help="Write id,ret header. Default matches official headerless submit.csv.")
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
    with open(args.output_csv, "w", encoding="utf-8", newline="") as fcsv, open(args.raw_output, "w", encoding="utf-8") as fraw:
        writer = csv.writer(fcsv)
        if args.include_header:
            writer.writerow(["id", "ret"])
        for i, row in enumerate(tqdm(rows, desc="infer")):
            rid = get_id(row, i)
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
            answer, vote_counts = vote_answers(raw_responses, args.answer_extraction_policy)
            writer.writerow([rid, answer])
            fraw.write(json.dumps({
                "id": rid,
                "question": get_question(row),
                "answer": answer,
                "answer_extraction_policy": args.answer_extraction_policy,
                "vote_counts": vote_counts,
                "raw_responses": raw_responses,
            }, ensure_ascii=False) + "\n")
    print(f"Submission saved to {args.output_csv}")
    print(f"Raw predictions saved to {args.raw_output}")

if __name__ == "__main__":
    main()
