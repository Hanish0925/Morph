"""
train_mbart.py

Laptop-friendly training for mBART with
morphology-aware contrastive learning.
"""

import json
from pathlib import Path
import os

import torch
import functools

# PyTorch 2.6 changed weights_only default to True, which breaks loading
# RNG state files saved by HuggingFace Trainer (they contain numpy arrays).
# Monkey-patch torch.load to default weights_only=False for trusted local checkpoints.
_original_torch_load = torch.load
@functools.wraps(_original_torch_load)
def _patched_torch_load(f, *args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _original_torch_load(f, *args, **kwargs)
torch.load = _patched_torch_load
from datasets import Dataset
from transformers import (
    MBartForConditionalGeneration,
    MBart50Tokenizer,
    TrainingArguments,
)

from model.trainer import MorphContrastiveTrainer


# ==================================================
# CONFIG
# ==================================================
LANG = "te"                    # "te" or "hi"
MODEL_NAME = "facebook/mbart-large-50-many-to-many-mmt"

# v2: continue from the final model saved by the v1 run
FINETUNE_FROM = Path(f"outputs/mbart_{LANG}_morph/final_model")

DATA_DIR = Path("data/data/splits")
TRAIN_FILE = DATA_DIR / f"train_en_{LANG}.jsonl"
VAL_FILE   = DATA_DIR / f"val_en_{LANG}.jsonl"

OUTPUT_DIR = Path(f"outputs/mbart_{LANG}_morph_v2")

MAX_SOURCE_LEN = 128
MAX_TARGET_LEN = 128

# --- MPS (Apple Silicon GPU) settings ---
PER_DEVICE_BATCH = 16          # M4 Pro 36 GB unified memory
GRAD_ACCUM_STEPS = 2           # effective batch = 32 (unchanged)
NUM_EPOCHS = 2                 # continuing from v1 — 2 more epochs
LEARNING_RATE = 5e-6           # lower LR to avoid destroying v1 weights

SAVE_STEPS = 1000              # checkpoint every 1000 steps
EVAL_STEPS = 1000

SEED = 42

# Limit CPU threads (still matters for DataLoader workers and CPU-fallback ops)
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"


# ==================================================
# DEVICE SETUP (MPS / CPU fallback)
# ==================================================
device = (
    torch.device("mps")
    if torch.backends.mps.is_available()
    else torch.device("cpu")
)
print(f"Using device: {device}")


# ==================================================
# LOAD DATA
# ==================================================
def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


print("Loading data...")
train_data = load_jsonl(TRAIN_FILE)
val_data   = load_jsonl(VAL_FILE)

print(f"Train samples: {len(train_data)}")
print(f"Val samples:   {len(val_data)}")


# ==================================================
# TOKENIZER (STABLE)
# ==================================================
tokenizer = MBart50Tokenizer.from_pretrained(
    MODEL_NAME,
    use_fast=False,
)

tokenizer.src_lang = "en_XX"
tokenizer.tgt_lang = "te_IN" if LANG == "te" else "hi_IN"


# ==================================================
# PREPROCESSING
# ==================================================
def preprocess(batch):
    inputs = tokenizer(
        batch["src"],
        truncation=True,
        padding="max_length",
        max_length=MAX_SOURCE_LEN,
    )

    labels = tokenizer(
        batch["tgt"],
        truncation=True,
        padding="max_length",
        max_length=MAX_TARGET_LEN,
        text_target=batch["tgt"],   # avoids deprecated API
    )

    inputs["labels"] = labels["input_ids"]
    return inputs


train_dataset = Dataset.from_list(train_data).map(
    preprocess,
    batched=True,
    remove_columns=["src", "tgt"],
)

val_dataset = Dataset.from_list(val_data).map(
    preprocess,
    batched=True,
    remove_columns=["src", "tgt"],
)


# ==================================================
# MODEL
# ==================================================
# v2: load weights from v1 final model instead of base pretrained
model = MBartForConditionalGeneration.from_pretrained(str(FINETUNE_FROM))
model = model.to(device)

# Unfreeze top 6 encoder layers — lets the encoder adapt its English
# representations to the Telugu decoder, fixing OOV hallucinations.
# Bottom layers keep their pretrained multilingual representations.
for param in model.model.encoder.parameters():
    param.requires_grad = False
encoder_layers = model.model.encoder.layers
for layer in encoder_layers[-6:]:
    for param in layer.parameters():
        param.requires_grad = True

# Gradient checkpointing on the decoder — recomputes activations during
# backward instead of storing them, trading a ~33% compute overhead for
# significantly lower activation memory.  Also disables use_cache (incompatible).
model.gradient_checkpointing_enable()

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total     = sum(p.numel() for p in model.parameters())
print(f"Model device: {next(model.parameters()).device}")
print(f"Trainable params: {trainable:,} / {total:,} ({100*trainable/total:.1f}%)")


# ==================================================
# TRAINING ARGUMENTS (MPS)
# ==================================================
training_args = TrainingArguments(
    output_dir=str(OUTPUT_DIR),

    # ---- checkpointing ----
    save_strategy="steps",
    save_steps=SAVE_STEPS,
    save_total_limit=2,

    # ---- evaluation ----
    evaluation_strategy="steps",
    eval_steps=EVAL_STEPS,

    # ---- batch control ----
    per_device_train_batch_size=PER_DEVICE_BATCH,
    per_device_eval_batch_size=PER_DEVICE_BATCH,
    gradient_accumulation_steps=GRAD_ACCUM_STEPS,

    # ---- optimization ----
    num_train_epochs=NUM_EPOCHS,
    learning_rate=LEARNING_RATE,
    warmup_steps=200,           # shorter warmup — continuing from trained weights
    weight_decay=0.01,

    # ---- logging ----
    logging_strategy="steps",
    logging_steps=200,

    # ---- device (MPS) ----
    # no_cuda must be False (default) so HF can reach the MPS detection branch.
    # In transformers 4.36.x, no_cuda=True hard-sets device=cpu, bypassing MPS.
    # With no_cuda=False and no CUDA hardware present, the Trainer auto-selects MPS.
    dataloader_pin_memory=False,  # pin_memory is CUDA-only; disable for MPS/CPU
    dataloader_num_workers=0,     # macOS MPS + multiprocessing = deadlock; keep at 0
    fp16=False,                   # MPS does not support fp16 gradient scaling
    # bf16 is applied manually via torch.autocast in MorphContrastiveTrainer.training_step
    seed=SEED,
    report_to="none",
)


# ==================================================
# TRAINER
# ==================================================
trainer = MorphContrastiveTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    tokenizer=tokenizer,
    lang=LANG,
)


# ==================================================
# TRAIN (RESUMABLE)
# ==================================================
from pathlib import Path

ckpt_dir = Path(OUTPUT_DIR)
has_checkpoint = any(ckpt_dir.glob("checkpoint-*"))

trainer.train(resume_from_checkpoint=has_checkpoint)

# Save the final model + tokenizer so evaluation doesn't depend on a checkpoint
final_dir = OUTPUT_DIR / "final_model_v2"
trainer.save_model(str(final_dir))
tokenizer.save_pretrained(str(final_dir))
print(f"✅ Training complete. v2 final model saved to {final_dir}")
