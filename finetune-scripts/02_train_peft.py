#!/usr/bin/env python3
"""Full QLoRA training for the nine-poet multilingual corpus.

Run on a GPU with access to meta-llama/Llama-3.1-8B, e.g. Kaggle T4.

    python finetune-scripts/02_train_peft.py --variant v1
    python finetune-scripts/02_train_peft.py --variant v2 --output-dir /kaggle/working/v2

Writes a LoRA adapter, training metrics, summary, and a *public-safe*
hyperparameter snapshot.  Credentials are never stored in that snapshot.
"""

import argparse
import csv
import json
import os
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from datasets import concatenate_datasets, load_dataset
from huggingface_hub import login
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

# v2 settings are reconstructed from the README; the historical v2 run
# cannot be independently verified from the training logs alone.
BASE_CONFIG = {
    "model_id": "meta-llama/Llama-3.1-8B",
    "datasets": {
        "arabic": "zaghloul2012/poetry-stylometry-ar",
        "spanish": "zaghloul2012/poetry-stylometry-es",
        "italian": "zaghloul2012/poetry-stylometry-it",
    },
    "italian_train_limit": 370,
    "max_seq_length": 512,
    "lora_r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "epochs": 3,
    "batch_size": 2,
    "grad_accum": 8,
    "learning_rate": 2e-4,
    "lr_scheduler": "cosine",
    "warmup_ratio": 0.05,
    "eval_steps": 100,
    "save_steps": 100,  # must align with eval_steps when loading best model
    "save_total_limit": 3,
    "seed": 42,
}

V2_OVERRIDES = {
    "lora_r": 8,
    "lora_dropout": 0.1,
    "epochs": 2,
    "learning_rate": 1e-4,
}

METRIC_FIELDS = ["step", "train_loss", "eval_loss", "learning_rate", "epoch", "gpu_mem_gb"]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("v1", "v2"), default="v1")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Training results and adapter directory (or set STYLOMETRY_OUTPUT_DIR)",
    )
    return parser.parse_args()


def output_dir_for(variant, requested):
    if requested:
        return Path(requested).expanduser().resolve()
    env_dir = os.environ.get("STYLOMETRY_OUTPUT_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    if Path("/kaggle/working").exists():
        return Path("/kaggle/working") / ("v2" if variant == "v2" else "")
    return (Path(__file__).resolve().parents[1] / "training_runs" / variant)


def get_gpu_mem_gb():
    return torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0


class MetricsCallback(TrainerCallback):
    def __init__(self):
        self.rows = []

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs or not ("loss" in logs or "eval_loss" in logs):
            return
        self.rows.append({
            "step": state.global_step,
            "train_loss": logs.get("loss"),
            "eval_loss": logs.get("eval_loss"),
            "learning_rate": logs.get("learning_rate"),
            "epoch": logs.get("epoch"),
            "gpu_mem_gb": round(get_gpu_mem_gb(), 3),
        })


def format_prompt(example):
    return {
        "prompt": (
            f"### Author: {example['author']}\n"
            f"### Language: {example['language']}\n"
            f"### Poem:\n{example['text']}"
        )
    }


def best_eval_row(rows):
    """Return the actual log row with the lowest evaluation loss."""
    matches = [r for r in rows if r["eval_loss"] is not None]
    return min(matches, key=lambda r: r["eval_loss"], default=None)


def main():
    args = parse_args()
    config = {**BASE_CONFIG, **(V2_OVERRIDES if args.variant == "v2" else {})}
    config["variant"] = args.variant
    save_dir = output_dir_for(args.variant, args.output_dir)
    adapter_dir = save_dir / "adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)

    # No credential goes into CONFIG or any exported file.
    token = os.environ.get("HF_TOKEN")
    if token:
        login(token=token, add_to_git_credential=False)
    else:
        print("HF_TOKEN not set: using any existing Hugging Face login; gated model access may fail.")

    if not torch.cuda.is_available():
        raise RuntimeError("QLoRA training requires a CUDA GPU with bitsandbytes support.")
    print(f"GPU: {torch.cuda.get_device_name(0)}")

    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])

    with (save_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    train_parts, val_parts = [], []
    for lang_key, ds_name in config["datasets"].items():
        ds = load_dataset(ds_name)
        ds = ds.map(lambda row: {"language": lang_key})
        if lang_key == "italian" and len(ds["train"]) > config["italian_train_limit"]:
            idx = random.sample(range(len(ds["train"])), config["italian_train_limit"])
            train_part = ds["train"].select(idx)
        else:
            train_part = ds["train"]
        train_parts.append(train_part)
        val_parts.append(ds["val"])
        print(f"{lang_key}: train {len(train_part)}, val {len(ds['val'])}")

    train_ds = concatenate_datasets(train_parts)
    val_ds = concatenate_datasets(val_parts)
    author_counts = defaultdict(int)
    for row in train_ds:
        author_counts[row["author"]] += 1
    print("Authors:", dict(sorted(author_counts.items())))

    tokenizer = AutoTokenizer.from_pretrained(config["model_id"])
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    train_ds = train_ds.map(format_prompt)
    val_ds = val_ds.map(format_prompt)
    lengths = [len(tokenizer.encode(row["prompt"], add_special_tokens=False)) for row in train_ds]
    truncated = sum(n > config["max_seq_length"] for n in lengths)
    print(f"Truncation: {truncated}/{len(lengths)} training prompts")

    def tokenize(batch):
        return tokenizer(batch["prompt"], truncation=True,
                         max_length=config["max_seq_length"], padding=False)

    train_ds = train_ds.map(tokenize, batched=True, remove_columns=train_ds.column_names)
    val_ds = val_ds.map(tokenize, batched=True, remove_columns=val_ds.column_names)

    use_bf16 = torch.cuda.get_device_capability(0)[0] >= 8
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
    )
    print("Loading 4-bit model and preparing LoRA adapters …")
    model = AutoModelForCausalLM.from_pretrained(
        config["model_id"],
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=compute_dtype,
    )
    model.config.use_cache = False  # required for gradient checkpointing
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    lora_config = LoraConfig(
        r=config["lora_r"],
        lora_alpha=config["lora_alpha"],
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=config["lora_dropout"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable parameters: {trainable:,}/{total:,} ({100 * trainable / total:.2f}%)")

    training_args = TrainingArguments(
        output_dir=str(save_dir / "checkpoints"),
        num_train_epochs=config["epochs"],
        per_device_train_batch_size=config["batch_size"],
        gradient_accumulation_steps=config["grad_accum"],
        learning_rate=config["learning_rate"],
        lr_scheduler_type=config["lr_scheduler"],
        warmup_ratio=config["warmup_ratio"],
        bf16=use_bf16,
        fp16=False,  # T4 doesn't support bf16; QLoRA weights stay float32
        logging_steps=1,
        eval_strategy="steps",
        eval_steps=config["eval_steps"],
        save_strategy="steps",
        save_steps=config["save_steps"],
        save_total_limit=config["save_total_limit"],
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="none",
        seed=config["seed"],
        dataloader_drop_last=True,
        remove_unused_columns=False,
    )
    callback = MetricsCallback()
    # Dataset has input_ids and attention_mask, not a TRL text field. The
    # causal-LM collator creates labels and masks padding correctly.
    trainer = Trainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
        args=training_args,
        callbacks=[callback],
    )
    print(f"Training {args.variant} with {len(train_ds)} poems; results: {save_dir}")
    start = time.time()
    result = trainer.train()
    train_time = (time.time() - start) / 60
    trainer.evaluate()  # ensure an evaluation even if eval_steps was not reached

    with (save_dir / "training_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=METRIC_FIELDS)
        writer.writeheader()
        writer.writerows(callback.rows)

    train_rows = [r for r in callback.rows if r["train_loss"] is not None]
    best_row = best_eval_row(callback.rows)
    summary = {
        "total_time_min": round(train_time, 2),
        "total_steps": result.global_step,
        "peak_gpu_gb": round(get_gpu_mem_gb(), 2),
        "trainable_params": trainable,
        "total_params": total,
        "trainable_pct": round(100 * trainable / total, 2),
        "pct_truncated": round(100 * truncated / len(lengths), 2),
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "final_train_loss": train_rows[-1]["train_loss"] if train_rows else None,
        "best_eval_loss": best_row["eval_loss"] if best_row else None,
        "best_eval_step": best_row["step"] if best_row else None,
        "use_unsloth": False,
        "bf16": use_bf16,
        "model_id": config["model_id"],
        "max_seq_length": config["max_seq_length"],
        "lora_r": config["lora_r"],
        "lora_alpha": config["lora_alpha"],
        "gradient_checkpointing": True,
        "variant": args.variant,
    }
    with (save_dir / "training_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary))
        writer.writeheader()
        writer.writerow(summary)

    trainer.model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    print(f"Training complete in {train_time:.1f} minutes; adapter: {adapter_dir}")
    print(f"Best observed eval loss: {summary['best_eval_loss']} at step {summary['best_eval_step']}")
    print("Run 03_generate.py next with the same --variant and --output-dir.")


if __name__ == "__main__":
    main()
