#!/usr/bin/env python3
"""
03_generate.py — Poem Generation
==================================
Load a trained LoRA adapter and generate poems for the stylometric
classifier evaluation.

Works with adapters saved by either 01_dry_run.py (Unsloth) or
02_train_peft.py — detects the correct loading method automatically.

Outputs:
  /kaggle/working/generated_poems.csv   evaluation set (180 poems)
  /kaggle/working/generation_summary.csv per-author aggregate stats
"""

# ═══════════════════════════════════════════════════════════════════════════
# 0.  Install  (uncomment on first Kaggle run)
# ═══════════════════════════════════════════════════════════════════════════
#
# Option A — Plain PEFT (no Unsloth):
# !pip install -r requirements-training.txt
#
# Option B — With Unsloth:
# !pip install -q unsloth  # install only in a runtime with compatible CUDA/transformers versions

# ═══════════════════════════════════════════════════════════════════════════
# 1.  Imports & Config
# ═══════════════════════════════════════════════════════════════════════════

import argparse
import csv
import gc
import json
import os
import time

import torch
from huggingface_hub import login

CONFIG = {
    "model_id": "meta-llama/Llama-3.1-8B",
    "max_new_tokens": 400,
    "temperature": 0.7,
    "top_p": 0.92,
    "repetition_penalty": 1.1,
    "n_per_author": 20,
    "seed": 42,
    "force_no_unsloth": True,           # skip Unsloth even if installed
}

AUTHORS_META = [
    ("Hafez Ibrahim",           "arabic"),
    ("Nizar Qabbani",           "arabic"),
    ("Mahmoud Darwish",         "arabic"),
    ("Antonio Machado",         "spanish"),
    ("Federico García Lorca",   "spanish"),
    ("Pedro Salinas",           "spanish"),
    ("Boiardo",                 "italian"),
    ("Ariosto",                 "italian"),
    ("Dante",                   "italian"),
]

torch.manual_seed(CONFIG["seed"])

parser = argparse.ArgumentParser(description="Generate poems from a trained QLoRA adapter")
parser.add_argument("--variant", choices=("v1", "v2"), default="v1")
parser.add_argument("--output-dir", help="Directory holding adapter/ (or set STYLOMETRY_OUTPUT_DIR)")
args = parser.parse_args()
SAVE_DIR = args.output_dir or os.environ.get("STYLOMETRY_OUTPUT_DIR")
if SAVE_DIR is None:
    if os.path.exists("/kaggle/working"):
        SAVE_DIR = os.path.join("/kaggle/working", "v2" if args.variant == "v2" else "")
    else:
        SAVE_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "training_runs", args.variant)
SAVE_DIR = os.path.abspath(os.path.expanduser(SAVE_DIR))
ADAPTER_DIR = os.path.join(SAVE_DIR, "adapter")
if not os.path.isdir(ADAPTER_DIR):
    parser.error(f"Adapter not found at {ADAPTER_DIR}. Run 02_train_peft.py first.")
if not torch.cuda.is_available():
    parser.error("4-bit generation requires a CUDA GPU with bitsandbytes support.")

# ── HF login ──────────────────────────────────────────────────────────

if os.environ.get("HF_TOKEN"):
    login(token=os.environ["HF_TOKEN"], add_to_git_credential=False)
else:
    print("No HF_TOKEN provided: relying on a previously configured Hugging Face login.")
print()

# ── GPU info ──────────────────────────────────────────────────────────

print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"  device: {torch.cuda.get_device_name(0)}")
print()

# ═══════════════════════════════════════════════════════════════════════════
# 2.  Load Model + Adapter — try Unsloth first, fall back to PEFT
# ═══════════════════════════════════════════════════════════════════════════

print("Loading model + adapter …")

USE_UNSLOTH = False
if not CONFIG.get("force_no_unsloth", False):
    try:
        from unsloth import FastLanguageModel

        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=CONFIG["model_id"],
            max_seq_length=1024,
            dtype=None,
            load_in_4bit=True,
        )
        # Load trained LoRA adapter directly
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, ADAPTER_DIR)
        USE_UNSLOTH = True
        print("  → loaded via Unsloth")
    except (ImportError, OSError) as e:
        print(f"  Unsloth load failed ({e}) — trying plain PEFT …")
if not USE_UNSLOTH:
    print("  Loading via plain PEFT …")

    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import PeftModel

    compute_dtype = torch.bfloat16 if (
        torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
    ) else torch.float16

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
    )
    base_model = AutoModelForCausalLM.from_pretrained(
        CONFIG["model_id"],
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=compute_dtype,
    )
    tokenizer = AutoTokenizer.from_pretrained(CONFIG["model_id"])
    model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)
    print("  → loaded via plain PEFT")

tokenizer.pad_token = tokenizer.eos_token
model.eval()

# ═══════════════════════════════════════════════════════════════════════════
# 3.  Generation Function
# ═══════════════════════════════════════════════════════════════════════════

def generate_poem(model, tokenizer, author, language,
                  max_new=400, temperature=0.8, top_p=0.92,
                  repetition_penalty=1.1):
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
            temperature=temperature,
            top_p=top_p,
            do_sample=True,
            repetition_penalty=repetition_penalty,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated_ids = output[0][inputs["input_ids"].shape[1]:]
    n_tokens = len(generated_ids)
    text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
    return text, n_tokens

# ═══════════════════════════════════════════════════════════════════════════
# 4.  Full Generation — 20 per author × 9 authors = 180 poems
# ═══════════════════════════════════════════════════════════════════════════

print(f"\n=== Generating {CONFIG['n_per_author']} per author ===")

gen_rows = []
gen_start = time.time()

for author, lang in AUTHORS_META:
    for sample_id in range(CONFIG["n_per_author"]):
        t0 = time.time()
        text, n_tok = generate_poem(
            model, tokenizer, author, lang,
            max_new=CONFIG["max_new_tokens"],
            temperature=CONFIG["temperature"],
            top_p=CONFIG["top_p"],
            repetition_penalty=CONFIG["repetition_penalty"],
        )
        elapsed = time.time() - t0
        gen_rows.append({
            "author": author,
            "language": lang,
            "sample_id": sample_id,
            "generated_text": text,
            "tokens_generated": n_tok,
            "gen_time_sec": round(elapsed, 3),
        })

    # per-author summary line
    author_rows = [r for r in gen_rows if r["author"] == author]
    avg_tok = sum(r["tokens_generated"] for r in author_rows) / len(author_rows)
    avg_time = sum(r["gen_time_sec"] for r in author_rows) / len(author_rows)
    print(f"  {author:25s} ({lang}): {len(author_rows)} poems, "
          f"avg {avg_tok:.0f} tok, avg {avg_time:.2f}s/poem")

gen_time_total = (time.time() - gen_start) / 60

with open(os.path.join(SAVE_DIR, "generated_poems.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["author", "language", "sample_id",
                                       "generated_text", "tokens_generated", "gen_time_sec"])
    w.writeheader()
    w.writerows(gen_rows)

print(f"\nFull generation saved → {SAVE_DIR}/generated_poems.csv")

# ═══════════════════════════════════════════════════════════════════════════
# 5.  Generation Summary
# ═══════════════════════════════════════════════════════════════════════════

summary_rows = []
for author, lang in AUTHORS_META:
    author_rows = [r for r in gen_rows if r["author"] == author]
    if not author_rows:
        continue
    tok_list  = [r["tokens_generated"] for r in author_rows]
    time_list = [r["gen_time_sec"] for r in author_rows]
    summary_rows.append({
        "author":              author,
        "language":            lang,
        "total_generated":     len(author_rows),
        "avg_tokens":          round(sum(tok_list) / len(tok_list), 1),
        "min_tokens":          min(tok_list),
        "max_tokens":          max(tok_list),
        "avg_time_sec":        round(sum(time_list) / len(time_list), 3),
        "total_time_min":      round(sum(time_list) / 60, 2),
        "temperature":         CONFIG["temperature"],
        "top_p":               CONFIG["top_p"],
        "max_new_tokens":      CONFIG["max_new_tokens"],
    })

with open(os.path.join(SAVE_DIR, "generation_summary.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()) if summary_rows else [])
    w.writeheader()
    w.writerows(summary_rows)

print(f"Generation summary saved → {SAVE_DIR}/generation_summary.csv")
print(f"\n✓ Done — {len(gen_rows)} poems generated in {gen_time_total:.1f} min")
