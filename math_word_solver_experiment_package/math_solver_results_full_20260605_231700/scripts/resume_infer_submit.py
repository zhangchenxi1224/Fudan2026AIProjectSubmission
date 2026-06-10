# -*- coding: utf-8 -*-
from __future__ import annotations
import argparse, csv, json
from pathlib import Path
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM, set_seed
from peft import PeftModel

from data_utils import load_json_auto, get_id, get_question
from infer_submit import build_messages, format_prompt, generate_one, vote_answers, load_fewshots

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test_file", required=True)
    ap.add_argument("--output_csv", required=True)
    ap.add_argument("--raw_output", required=True)
    ap.add_argument("--model_name_or_path", required=True)
    ap.add_argument("--adapter_path", default="")
    ap.add_argument("--prompt_mode", choices=["answer", "cot"], default="answer")
    ap.add_argument("--fewshot_file", default="")
    ap.add_argument("--fewshot_k", type=int, default=0)
    ap.add_argument("--self_consistency_k", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top_p", type=float, default=0.9)
    ap.add_argument("--max_new_tokens", type=int, default=128)
    ap.add_argument("--repetition_penalty", type=float, default=1.05)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    set_seed(args.seed)

    done = {}
    raw_path = Path(args.raw_output)
    if raw_path.exists():
        for line in raw_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                done[str(obj["id"])] = obj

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

    raw_path.parent.mkdir(parents=True, exist_ok=True)
    with raw_path.open("a", encoding="utf-8") as fraw:
        for i, row in enumerate(tqdm(rows, desc="resume-infer")):
            rid = get_id(row, i)
            if rid in done:
                continue
            messages = build_messages(row, args.prompt_mode, fewshots)
            prompt = format_prompt(tokenizer, messages)
            raw_responses = []
            original_temp = args.temperature
            if args.self_consistency_k > 1 and args.temperature == 0:
                args.temperature = 0.7
            for _ in range(args.self_consistency_k):
                raw_responses.append(generate_one(model, tokenizer, prompt, args))
            args.temperature = original_temp
            answer, vote_counts = vote_answers(raw_responses)
            fraw.write(json.dumps({
                "id": rid,
                "question": get_question(row),
                "answer": answer,
                "vote_counts": vote_counts,
                "raw_responses": raw_responses,
            }, ensure_ascii=False) + "\n")
            fraw.flush()

    # Rebuild CSV from complete raw file in test order.
    raw_by_id = {}
    for line in raw_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            obj = json.loads(line)
            raw_by_id[str(obj["id"])] = obj["answer"]
    with open(args.output_csv, "w", encoding="utf-8", newline="") as fcsv:
        writer = csv.writer(fcsv)
        for i, row in enumerate(rows):
            rid = get_id(row, i)
            writer.writerow([rid, raw_by_id.get(rid, "")])
    print(f"saved {args.output_csv}, rows={len(rows)}, done={len(raw_by_id)}")

if __name__ == "__main__":
    main()
