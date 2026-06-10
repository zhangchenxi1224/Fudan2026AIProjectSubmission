# -*- coding: utf-8 -*-
from __future__ import annotations
import argparse, json, os
import importlib
import inspect
import types
from pathlib import Path
from typing import Dict, Any, List

import torch
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
    set_seed,
)
from peft import LoraConfig, PeftModel, TaskType, get_peft_model, prepare_model_for_kbit_training

from data_utils import load_json_auto, make_messages


def ensure_peft_torch_distributed_tensor_compat() -> None:
    """Keep older torch builds compatible with newer PEFT DTensor checks."""
    dist = getattr(torch, "distributed", None)
    if dist is None or hasattr(dist, "tensor"):
        return
    try:
        tensor_mod = importlib.import_module("torch.distributed.tensor")
    except Exception:
        dist.tensor = types.SimpleNamespace(DTensor=type("_MissingDTensor", (), {}))
    else:
        if not hasattr(dist, "tensor"):
            dist.tensor = tensor_mod


class SFTDataset(Dataset):
    def __init__(self, rows: List[Dict[str, Any]], tokenizer, max_length: int):
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.rows)

    def _format_prompt(self, instruction: str, question: str) -> str:
        messages = make_messages(instruction, question)
        if hasattr(self.tokenizer, "apply_chat_template") and self.tokenizer.chat_template:
            return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return f"系统：{instruction}\n用户：{question}\n助手："

    def __getitem__(self, idx):
        row = self.rows[idx]
        prompt = self._format_prompt(row["instruction"], row["question"])
        response = str(row["response"]).strip()
        if self.tokenizer.eos_token:
            response += self.tokenizer.eos_token
        prompt_ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        resp_ids = self.tokenizer(response, add_special_tokens=False)["input_ids"]
        input_ids = prompt_ids + resp_ids
        labels = [-100] * len(prompt_ids) + resp_ids
        if len(input_ids) > self.max_length:
            input_ids = input_ids[: self.max_length]
            labels = labels[: self.max_length]
        attention_mask = [1] * len(input_ids)
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def load_config(path: str | None) -> Dict[str, Any]:
    if not path:
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser(description="LoRA SFT for Qwen2.5-0.5B-Instruct math word-problem solver.")
    ap.add_argument("--train_file", required=True)
    ap.add_argument("--valid_file", default="")
    ap.add_argument("--output_dir", default="outputs/sft_answer")
    ap.add_argument("--config", default="")
    ap.add_argument("--model_name_or_path", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--adapter_path", default="", help="Continue training an existing LoRA adapter instead of creating a new one.")
    ap.add_argument("--max_length", type=int, default=512)
    ap.add_argument("--num_train_epochs", type=float, default=5)
    ap.add_argument("--learning_rate", type=float, default=1e-4)
    ap.add_argument("--per_device_train_batch_size", type=int, default=4)
    ap.add_argument("--gradient_accumulation_steps", type=int, default=4)
    ap.add_argument("--save_steps", type=int, default=500)
    ap.add_argument("--logging_steps", type=int, default=20)
    ap.add_argument("--eval_steps", type=int, default=0)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--lora_r", type=int, default=8)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--load_in_4bit", action="store_true")
    ap.add_argument("--gradient_checkpointing", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    for k, v in cfg.items():
        if hasattr(args, k) and (getattr(args, k) == ap.get_default(k) or k == "target_modules"):
            setattr(args, k, v)
    set_seed(args.seed)

    tok_src = args.adapter_path or args.model_name_or_path
    tokenizer = AutoTokenizer.from_pretrained(tok_src, use_fast=False, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    compute_dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    load_kwargs = {"trust_remote_code": True, "device_map": "auto"}
    if args.load_in_4bit:
        load_kwargs.update({"load_in_4bit": True, "torch_dtype": compute_dtype})
    else:
        load_kwargs.update({"torch_dtype": compute_dtype if torch.cuda.is_available() else torch.float32})
    model = AutoModelForCausalLM.from_pretrained(args.model_name_or_path, **load_kwargs)
    model.config.use_cache = False
    if args.load_in_4bit:
        model = prepare_model_for_kbit_training(model)
    if args.gradient_checkpointing:
        model.enable_input_require_grads()

    if args.adapter_path:
        ensure_peft_torch_distributed_tensor_compat()
        model = PeftModel.from_pretrained(model, args.adapter_path, is_trainable=True)
    else:
        target_modules = cfg.get("target_modules", ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            target_modules=target_modules,
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            inference_mode=False,
        )
        model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    train_rows = load_json_auto(args.train_file)
    valid_rows = load_json_auto(args.valid_file) if args.valid_file else []
    train_ds = SFTDataset(train_rows, tokenizer, args.max_length)
    valid_ds = SFTDataset(valid_rows, tokenizer, args.max_length) if valid_rows else None

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    training_kwargs = dict(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_train_epochs=args.num_train_epochs,
        learning_rate=args.learning_rate,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=3,
        gradient_checkpointing=args.gradient_checkpointing,
        bf16=use_bf16,
        fp16=torch.cuda.is_available() and not use_bf16,
        report_to="none",
        eval_steps=args.eval_steps if valid_ds and args.eval_steps else None,
        remove_unused_columns=False,
    )
    eval_key = "evaluation_strategy" if "evaluation_strategy" in inspect.signature(TrainingArguments.__init__).parameters else "eval_strategy"
    training_kwargs[eval_key] = "steps" if valid_ds and args.eval_steps else "no"
    train_args = TrainingArguments(**training_kwargs)
    collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True)
    trainer = Trainer(model=model, args=train_args, train_dataset=train_ds, eval_dataset=valid_ds, data_collator=collator)
    trainer.train()
    final_dir = Path(args.output_dir) / "final_adapter"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    print(f"Saved final LoRA adapter to {final_dir}")

if __name__ == "__main__":
    main()
