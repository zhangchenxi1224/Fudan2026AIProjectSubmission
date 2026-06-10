# -*- coding: utf-8 -*-
"""DPO training for OPD-style preference pairs.

Compared with train_dpo_lora.py, this script explicitly uses the SFT/CoT adapter as
both the initial policy and the frozen reference model when --sft_adapter_path is set.
That is closer to standard DPO practice: optimize away from the SFT policy only when
chosen is preferred to rejected.
"""
from __future__ import annotations

import argparse
import importlib
import inspect
import json
from pathlib import Path
from typing import Any, Dict

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from peft import LoraConfig, PeftModel, TaskType
from trl import DPOConfig, DPOTrainer

from data_utils import load_json_auto


def patch_peft_distributed_tensor_probe() -> None:
    """Keep PEFT 0.19 compatible with torch builds lacking torch.distributed.tensor."""
    if not hasattr(torch, "distributed") or hasattr(torch.distributed, "tensor"):
        return
    torch.distributed.tensor = importlib.import_module("torch.distributed.tensor")


def load_config(path: str | None) -> Dict[str, Any]:
    if not path:
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_base(model_name_or_path: str, dtype):
    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        torch_dtype=dtype,
        device_map="auto",
        trust_remote_code=True,
    )
    model.config.use_cache = False
    return model


def main():
    patch_peft_distributed_tensor_probe()

    ap = argparse.ArgumentParser(description="Train DPO on OPD-style on-policy preference pairs.")
    ap.add_argument("--train_file", required=True)
    ap.add_argument("--output_dir", default="outputs/opd_dpo_iter1")
    ap.add_argument("--config", default="")
    ap.add_argument("--model_name_or_path", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--sft_adapter_path", default="", help="Starting student adapter; also used as frozen DPO reference")
    ap.add_argument("--max_length", type=int, default=896)
    ap.add_argument("--max_prompt_length", type=int, default=512)
    ap.add_argument("--num_train_epochs", type=float, default=1)
    ap.add_argument("--learning_rate", type=float, default=1e-5)
    ap.add_argument("--per_device_train_batch_size", type=int, default=1)
    ap.add_argument("--gradient_accumulation_steps", type=int, default=16)
    ap.add_argument("--beta", type=float, default=0.05)
    ap.add_argument("--rpo_alpha", type=float, default=None, help="Optional RPO/SFT replay coefficient supported by TRL DPOConfig")
    ap.add_argument("--loss_type", default="", help="Optional TRL DPO loss_type, e.g. sigmoid")
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--gradient_checkpointing", action="store_true")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    cfg = load_config(args.config)
    for k, v in cfg.items():
        if hasattr(args, k) and getattr(args, k) == ap.get_default(k):
            setattr(args, k, v)
    set_seed(args.seed)

    rows = load_json_auto(args.train_file)
    if not rows:
        raise SystemExit(f"No training rows found in {args.train_file}")
    for idx, r in enumerate(rows[:5]):
        for key in ("prompt", "chosen", "rejected"):
            if key not in r:
                raise KeyError(f"Row {idx} lacks required DPO field {key!r}")
    ds = Dataset.from_list([{k: r[k] for k in ("prompt", "chosen", "rejected")} for r in rows])

    tok_src = args.sft_adapter_path or args.model_name_or_path
    tokenizer = AutoTokenizer.from_pretrained(tok_src, use_fast=False, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = (
        torch.bfloat16
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        else (torch.float16 if torch.cuda.is_available() else torch.float32)
    )
    policy_base = load_base(args.model_name_or_path, dtype)

    peft_config = None
    ref_model = None
    if args.sft_adapter_path:
        model = PeftModel.from_pretrained(policy_base, args.sft_adapter_path, is_trainable=True)
        # Frozen SFT reference. This costs extra memory but is less ambiguous across TRL versions.
        ref_base = load_base(args.model_name_or_path, dtype)
        ref_model = PeftModel.from_pretrained(ref_base, args.sft_adapter_path, is_trainable=False)
        ref_model.eval()
    else:
        model = policy_base
        peft_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            inference_mode=False,
        )
    if args.gradient_checkpointing:
        model.config.use_cache = False
        model.enable_input_require_grads()
        if ref_model is not None:
            ref_model.config.use_cache = False

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dpo_kwargs = dict(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_train_epochs=args.num_train_epochs,
        learning_rate=args.learning_rate,
        beta=args.beta,
        max_length=args.max_length,
        max_prompt_length=args.max_prompt_length,
        logging_steps=10,
        save_steps=300,
        save_total_limit=2,
        bf16=use_bf16,
        fp16=torch.cuda.is_available() and not use_bf16,
        report_to="none",
        remove_unused_columns=False,
        gradient_checkpointing=args.gradient_checkpointing,
    )
    if args.rpo_alpha is not None:
        dpo_kwargs["rpo_alpha"] = args.rpo_alpha
    if args.loss_type:
        dpo_kwargs["loss_type"] = args.loss_type
    dpo_sig = inspect.signature(DPOConfig.__init__).parameters
    dpo_kwargs = {k: v for k, v in dpo_kwargs.items() if k in dpo_sig}
    dpo_args = DPOConfig(**dpo_kwargs)
    kwargs = dict(
        model=model,
        ref_model=ref_model,
        args=dpo_args,
        train_dataset=ds,
    )
    trainer_sig = inspect.signature(DPOTrainer.__init__).parameters
    if "processing_class" in trainer_sig:
        kwargs["processing_class"] = tokenizer
    else:
        kwargs["tokenizer"] = tokenizer
    if peft_config is not None:
        kwargs["peft_config"] = peft_config
    trainer = DPOTrainer(**kwargs)
    trainer.train()
    final_dir = Path(args.output_dir) / "final_adapter"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    print(f"Saved OPD-DPO adapter to {final_dir}")


if __name__ == "__main__":
    main()
