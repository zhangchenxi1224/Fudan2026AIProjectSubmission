# -*- coding: utf-8 -*-
from __future__ import annotations
import argparse, json
from pathlib import Path
from typing import Dict, Any

import torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, set_seed
from peft import LoraConfig, TaskType, PeftModel
from trl import DPOTrainer, DPOConfig

from data_utils import load_json_auto


def load_config(path: str | None) -> Dict[str, Any]:
    if not path:
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser(description="DPO training from chosen/rejected CoT or answer pairs.")
    ap.add_argument("--train_file", required=True)
    ap.add_argument("--output_dir", default="outputs/dpo")
    ap.add_argument("--config", default="")
    ap.add_argument("--model_name_or_path", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--sft_adapter_path", default="", help="Optional SFT adapter as DPO starting policy.")
    ap.add_argument("--max_length", type=int, default=768)
    ap.add_argument("--max_prompt_length", type=int, default=512)
    ap.add_argument("--num_train_epochs", type=float, default=1)
    ap.add_argument("--learning_rate", type=float, default=2e-5)
    ap.add_argument("--per_device_train_batch_size", type=int, default=2)
    ap.add_argument("--gradient_accumulation_steps", type=int, default=8)
    ap.add_argument("--max_steps", type=int, default=-1)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    cfg = load_config(args.config)
    for k, v in cfg.items():
        if hasattr(args, k) and getattr(args, k) == ap.get_default(k):
            setattr(args, k, v)
    set_seed(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, use_fast=False, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # TRL 0.9.x prepends bos_token_id inside DPOTrainer.tokenize_row().
    # Qwen2.5 tokenizers do not define BOS, so provide a concrete id.
    if tokenizer.bos_token_id is None:
        tokenizer.bos_token = tokenizer.eos_token or tokenizer.pad_token
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else (torch.float16 if torch.cuda.is_available() else torch.float32)
    model = AutoModelForCausalLM.from_pretrained(args.model_name_or_path, torch_dtype=dtype, device_map="auto", trust_remote_code=True)
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.eos_token_id = tokenizer.eos_token_id
    model.config.bos_token_id = tokenizer.bos_token_id
    model.config.use_cache = False
    if args.sft_adapter_path:
        model = PeftModel.from_pretrained(model, args.sft_adapter_path, is_trainable=True)
    else:
        peft_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            inference_mode=False,
        )
    rows = load_json_auto(args.train_file)
    ds = Dataset.from_list([{k: r[k] for k in ("prompt", "chosen", "rejected")} for r in rows])
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dpo_args = DPOConfig(
        output_dir=args.output_dir,
        overwrite_output_dir=True,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_train_epochs=args.num_train_epochs,
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        beta=args.beta,
        max_length=args.max_length,
        max_prompt_length=args.max_prompt_length,
        logging_steps=20,
        save_steps=500,
        save_total_limit=2,
        bf16=use_bf16,
        fp16=torch.cuda.is_available() and not use_bf16,
        report_to="none",
        remove_unused_columns=False,
    )
    kwargs = dict(model=model, ref_model=None, args=dpo_args, train_dataset=ds)
    if args.sft_adapter_path:
        kwargs["tokenizer"] = tokenizer
    else:
        kwargs["tokenizer"] = tokenizer
        kwargs["peft_config"] = peft_config
    try:
        trainer = DPOTrainer(**kwargs)
    except TypeError:
        # TRL >= 0.12 renamed tokenizer to processing_class in some trainers.
        kwargs["processing_class"] = kwargs.pop("tokenizer")
        trainer = DPOTrainer(**kwargs)
    trainer.train()
    final_dir = Path(args.output_dir) / "final_adapter"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    print(f"Saved DPO adapter to {final_dir}")

if __name__ == "__main__":
    main()
