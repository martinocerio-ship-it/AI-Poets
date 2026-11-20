#!/usr/bin/env python3
"""
01_dry_run.py — Smoke Test
===========================
Tiny subset (12 samples per author × 9 authors = 108 total) to verify
the full pipeline end-to-end before committing to full training.

Run on Kaggle as a single cell.  If Unsloth fails, it falls back to
plain PEFT + bitsandbytes automatically.

Expected runtime: ~5 minutes on T4.
"""

# ═══════════════════════════════════════════════════════════════════════════
# 0.  Install  (uncomment on first Kaggle run)
# ═══════════════════════════════════════════════════════════════════════════
#
# Option A — Plain PEFT (no Unsloth, fewer version conflicts):
# !pip install -r requirements-training.txt
#
# Option B — With Unsloth (faster, pin compatible versions):
# !pip install -q unsloth  # install only in a runtime with compatible CUDA/transformers versions

# ═══════════════════════════════════════════════════════════════════════════
# 1.  Imports
# ═══════════════════════════════════════════════════════════════════════════

import csv
import gc
import json
import os
import random
import time
from collections import defaultdict

import numpy as np
import torch
from datasets import Dataset, DatasetDict, concatenate_datasets, load_dataset
from huggingface_hub import login
from transformers import AutoTokenizer, TrainerCallback, Trainer, DataCollatorForLanguageModeling, TrainingArguments

# ── Config ────────────────────────────────────────────────────────────

CONFIG = {
    "model_id": "meta-llama/Llama-3.1-8B",
    "datasets": {
        "arabic":  "zaghloul2012/poetry-stylometry-ar",
        "spanish": "zaghloul2012/poetry-stylometry-es",
        "italian": "zaghloul2012/poetry-stylometry-it",
    },
    "italian_train_limit": 370,
    "dry_run_per_author": 12,       # balanced samples per author
    "max_seq_length": 512,
    "lora_r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "epochs": 1,
    "batch_size": 2,
    "grad_accum": 8,
    "learning_rate": 2e-4,
    "lr_scheduler": "cosine",
    "warmup_ratio": 0.05,
    "force_no_unsloth": True,           # skip Unsloth even if installed (avoids version conflicts)
    "eval_steps": 20,
    "save_steps": 40,
    "seed": 42,
}

random.seed(CONFIG["seed"])
np.random.seed(CONFIG["seed"])
torch.manual_seed(CONFIG["seed"])

SAVE_DIR = os.environ.get("STYLOMETRY_OUTPUT_DIR", "/kaggle/working/dry_run" if os.path.exists("/kaggle/working") else os.path.join(os.path.dirname(os.path.dirname(__file__)), "training_runs", "dry_run"))
ADAPTER_DIR = os.path.join(SAVE_DIR, "adapter")
os.makedirs(ADAPTER_DIR, exist_ok=True)

# ── HF login ──────────────────────────────────────────────────────────

if os.environ.get("HF_TOKEN"):
    login(token=os.environ["HF_TOKEN"], add_to_git_credential=False)
else:
    print("No HF_TOKEN provided: relying on a previously configured Hugging Face login.")
print()

# ── GPU info ──────────────────────────────────────────────────────────

def get_gpu_mem_gb() -> float:
    return torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0

print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"  device: {torch.cuda.get_device_name(0)}")
    print(f"  memory : {torch.cuda.get_device_properties(0).total_memory / (1024**3):.1f} GB")
print()

# ═══════════════════════════════════════════════════════════════════════════
# 2.  Load & Balance Data
# ═══════════════════════════════════════════════════════════════════════════

train_parts, val_parts, test_parts = [], [], []

for lang_key, ds_name in CONFIG["datasets"].items():
    ds = load_dataset(ds_name)

    def _add_lang(examples):
        examples["language"] = lang_key
        return examples

    ds = ds.map(_add_lang)

    if lang_key == "italian" and len(ds["train"]) > CONFIG["italian_train_limit"]:
        indices = random.sample(range(len(ds["train"])), CONFIG["italian_train_limit"])
        ds_train = ds["train"].select(indices)
    else:
        ds_train = ds["train"]

    train_parts.append(ds_train)
    val_parts.append(ds["val"])
    test_parts.append(ds["test"])

    print(f"{lang_key:>8s}  train: {len(ds_train):>4d}  val: {len(ds['val']):>4d}  test: {len(ds['test']):>4d}")

train_ds_full = concatenate_datasets(train_parts)
val_ds_full   = concatenate_datasets(val_parts)
print(f"\nCombined → train: {len(train_ds_full)}, val: {len(val_ds_full)}")

# ── Balanced per-author dry-run subset ────────────────────────────────

by_author = defaultdict(list)
for i, example in enumerate(train_ds_full):
    by_author[example["author"]].append(i)

train_indices = []
for author, indices in by_author.items():
    n = min(CONFIG["dry_run_per_author"], len(indices))
    train_indices.extend(random.sample(indices, n))

train_ds = train_ds_full.select(train_indices)
val_ds   = val_ds_full  # val set is already small — keep as-is

print(f"\nDry-run subset → train: {len(train_ds)}, val: {len(val_ds)}")

# ═══════════════════════════════════════════════════════════════════════════
# 3.  Prompt Formatting
# ═══════════════════════════════════════════════════════════════════════════

def format_prompt(example: dict) -> dict:
    return {
        "prompt": (
            f"### Author: {example['author']}\n"
            f"### Language: {example['language']}\n"
            f"### Poem:\n{example['text']}"
        )
    }

train_ds = train_ds.map(format_prompt)
val_ds   = val_ds.map(format_prompt)

# ═══════════════════════════════════════════════════════════════════════════
# 4.  Tokenizer
# ═══════════════════════════════════════════════════════════════════════════

tokenizer = AutoTokenizer.from_pretrained(CONFIG["model_id"])
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

def tokenize_fn(examples):
    return tokenizer(
        examples["prompt"],
        truncation=True,
        max_length=CONFIG["max_seq_length"],
        padding=False,
    )

train_ds = train_ds.map(tokenize_fn, batched=True, remove_columns=train_ds.column_names)
val_ds   = val_ds.map(tokenize_fn,   batched=True, remove_columns=val_ds.column_names)

# ═══════════════════════════════════════════════════════════════════════════
# 5.  Model —  try Unsloth first, fall back to plain PEFT
# ═══════════════════════════════════════════════════════════════════════════

USE_UNSLOTH = False
if not CONFIG.get("force_no_unsloth", False):
    try:
        from unsloth import FastLanguageModel
        USE_UNSLOTH = True
        print("\nUsing Unsloth (fast path) …")
    except ImportError:
        print("\nUnsloth not available — falling back to plain PEFT + bitsandbytes …")
else:
    print("\nUnsloth disabled via config — using plain PEFT + bitsandbytes …")

if USE_UNSLOTH:
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=CONFIG["model_id"],
        max_seq_length=CONFIG["max_seq_length"],
        dtype=None,
        load_in_4bit=True,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=CONFIG["lora_r"],
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        lora_alpha=CONFIG["lora_alpha"],
        lora_dropout=CONFIG["lora_dropout"],
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=CONFIG["seed"],
    )
else:
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        CONFIG["model_id"],
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.float16,
    )
    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=CONFIG["lora_r"],
        lora_alpha=CONFIG["lora_alpha"],
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        lora_dropout=CONFIG["lora_dropout"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)

# The gradient-checkpointed training path cannot use autoregressive KV caching.
model.config.use_cache = False

# ── Parameter stats ──────────────────────────────────────────────────

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total     = sum(p.numel() for p in model.parameters())
print(f"Trainable params: {trainable:,} / {total:,}  ({100*trainable/total:.2f}%)")

# ═══════════════════════════════════════════════════════════════════════════
# 6.  Training  (Trainer + causal-LM data collator)
# ═══════════════════════════════════════════════════════════════════════════


metrics_rows = []

class MetricsCallback(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None:
            return
        gpu_mem = get_gpu_mem_gb()
        metrics_rows.append({
            "step": state.global_step,
            "train_loss": logs.get("loss"),
            "eval_loss": logs.get("eval_loss"),
            "learning_rate": logs.get("learning_rate"),
            "epoch": logs.get("epoch"),
            "gpu_mem_gb": round(gpu_mem, 3),
        })

use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
# T4 (compute cap < 8) can't do bf16, and fp16 AMP conflicts with 4-bit QLoRA on T4
# → disable AMP, train LoRA in float32 (fine for 0.9% of params)
use_amp = use_bf16  # only enable AMP if bf16 is natively supported

training_args = TrainingArguments(
    output_dir=os.path.join(SAVE_DIR, "checkpoints_dry"),
    num_train_epochs=CONFIG["epochs"],
    per_device_train_batch_size=CONFIG["batch_size"],
    gradient_accumulation_steps=CONFIG["grad_accum"],
    learning_rate=CONFIG["learning_rate"],
    lr_scheduler_type=CONFIG["lr_scheduler"],
    warmup_ratio=CONFIG["warmup_ratio"],
    bf16=use_amp,
    fp16=False,
    logging_steps=1,
    eval_strategy="epoch",  # dry run is ~7 updates; 20-step eval never executes
    save_strategy="epoch",
    save_total_limit=1,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    report_to="none",
    seed=CONFIG["seed"],
    dataloader_drop_last=True,
    remove_unused_columns=False,
)

trainer = Trainer(
    model=model,
    processing_class=tokenizer,
    data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
    train_dataset=train_ds,
    eval_dataset=val_ds,
    args=training_args,
    callbacks=[MetricsCallback()],
)

print("\nStarting dry-run training …")
t_start = time.time()
trainer.train()
train_time = (time.time() - t_start) / 60

# ── Save metrics ──────────────────────────────────────────────────────

peak_gpu = get_gpu_mem_gb()

with open(os.path.join(SAVE_DIR, "dry_run_metrics.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["step", "train_loss", "eval_loss", "learning_rate", "epoch", "gpu_mem_gb"])
    w.writeheader()
    w.writerows(metrics_rows)

summary = {
    "total_time_min":     round(train_time, 2),
    "peak_gpu_gb":        round(peak_gpu, 2),
    "trainable_params":   trainable,
    "total_params":       total,
    "use_unsloth":        USE_UNSLOTH,
    "final_train_loss":   next((r["train_loss"] for r in reversed(metrics_rows) if r["train_loss"] is not None), None),
    "best_eval_loss":     min((r["eval_loss"] for r in metrics_rows if r["eval_loss"] is not None), default=None),
    "train_samples":      len(train_ds),
    "val_samples":        len(val_ds),
}

with open(os.path.join(SAVE_DIR, "dry_run_summary.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(summary.keys()))
    w.writeheader()
    w.writerow(summary)

print(f"\nTraining done in {train_time:.1f} min.  Peak GPU: {peak_gpu:.2f} GB")
print(f"Metrics saved → {SAVE_DIR}/dry_run_metrics.csv  /  dry_run_summary.csv")

# ═══════════════════════════════════════════════════════════════════════════
# 7.  Save Adapter
# ═══════════════════════════════════════════════════════════════════════════

model.save_pretrained(ADAPTER_DIR)
tokenizer.save_pretrained(ADAPTER_DIR)
print(f"Adapter saved → {ADAPTER_DIR}")

# ═══════════════════════════════════════════════════════════════════════════
# 8.  Quick Generation Test
# ═══════════════════════════════════════════════════════════════════════════

print("\n=== Quick generation test ===")

AUTHORS = sorted(by_author.keys())

def generate_poem(model, tokenizer, author, language, max_new=200, temp=0.8, top_p=0.92):
    prompt = (
        f"### Author: {author}\n"
        f"### Language: {language}\n"
        f"### Poem:\n"
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new,
            temperature=temp,
            top_p=top_p,
            do_sample=True,
            repetition_penalty=1.1,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
        )
    generated = output[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()

LANG_MAP = {
    "arabic": ["Hafez Ibrahim", "Nizar Qabbani", "Mahmoud Darwish"],
    "spanish": ["Antonio Machado", "Federico García Lorca", "Pedro Salinas"],
    "italian": ["Boiardo", "Ariosto", "Dante"],
}

gen_samples = []
for lang, authors in LANG_MAP.items():
    for author in authors:
        for sample_id in range(2):
            text = generate_poem(model, tokenizer, author, lang, max_new=200)
            gen_samples.append({
                "author": author,
                "language": lang,
                "sample_id": sample_id,
                "generated_text": text,
            })
            print(f"  [{lang}] {author} #{sample_id}: {text[:80]}…")

with open(os.path.join(SAVE_DIR, "dry_run_samples.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["author", "language", "sample_id", "generated_text"])
    w.writeheader()
    w.writerows(gen_samples)

print(f"\nGeneration samples saved → {SAVE_DIR}/dry_run_samples.csv")
print("\n✓ Dry-run complete — ready for full training.")
