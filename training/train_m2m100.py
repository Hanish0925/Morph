"""
train_m2m100.py

Laptop-friendly training for M2M100-418M with
morphology-aware contrastive learning.

M2M100-418M is ~30% smaller than NLLB-600M (418M vs 600M params),
trains faster on Apple Silicon MPS, and uses the same SentencePiece
tokenizer family — no changes needed in trainer.py or losses.py.

Language codes: "en" (English) and "te" (Telugu) — ISO 639-1 short codes.

Run from project root:
    conda run -n morph_nmt python -m training.train_m2m100
"""

import json
from pathlib import Path
import os

import torch
import functools

# PyTorch 2.6 compatibility — allow numpy globals when loading checkpoints
if not getattr(torch.load, "_patched", False):
    _original_torch_load = torch.load
    @functools.wraps(_original_torch_load)
    def _patched_torch_load(f, *args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return _original_torch_load(f, *args, **kwargs)
    _patched_torch_load._patched = True
    torch.load = _patched_torch_load

from datasets import Dataset
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, TrainingArguments

from model.trainer import MorphContrastiveTrainer


# ==================================================
# CONFIG
# ==================================================
LANG      = "te"
MODEL_NAME = "facebook/m2m100_418M"

SRC_LANG  = "en"
TGT_LANG  = "te"

DATA_DIR   = Path("data/data/splits")
TRAIN_FILE = DATA_DIR / f"train_en_{LANG}.jsonl"
VAL_FILE   = DATA_DIR / f"val_en_{LANG}.jsonl"

OUTPUT_DIR = Path(f"outputs/m2m100_{LANG}_morph")

MAX_SOURCE_LEN = 128
MAX_TARGET_LEN = 128

# --- MPS (Apple Silicon) settings ---
PER_DEVICE_BATCH = 16
GRAD_ACCUM_STEPS = 2           # effective batch = 32
NUM_EPOCHS       = 3
LEARNING_RATE    = 2e-5

SAVE_STEPS = 1000
EVAL_STEPS = 1000

SEED = 42

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"


# ==================================================
# DEVICE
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
# TOKENIZER
# ==================================================
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


# ==================================================
# PREPROCESSING
# ==================================================
def preprocess(batch):
    src_texts = batch["src"]
    tgt_texts = batch["tgt"]

    # Tokenize source with English lang token prepended
    tokenizer.src_lang = SRC_LANG
    inputs = tokenizer(
        src_texts,
        truncation=True,
        padding="max_length",
        max_length=MAX_SOURCE_LEN,
    )

    # Tokenize target by temporarily setting src_lang to Telugu —
    # M2M100 prepends the src_lang token, so this gives us Telugu-prefixed labels.
    tokenizer.src_lang = TGT_LANG
    label_encodings = tokenizer(
        tgt_texts,
        truncation=True,
        padding="max_length",
        max_length=MAX_TARGET_LEN,
    )
    tokenizer.src_lang = SRC_LANG   # restore

    # Replace padding token IDs with -100 so cross-entropy ignores them.
    pad_id = tokenizer.pad_token_id
    inputs["labels"] = [
        [(t if t != pad_id else -100) for t in label]
        for label in label_encodings["input_ids"]
    ]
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
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
model = model.to(device)

# M2M100 also shares embeddings between encoder, decoder, and lm_head.
# Full fine-tuning (no encoder freeze) is safe and avoids the None-gradient
# issue that occurs when shared embeddings are frozen with gradient checkpointing.

# use_reentrant=False: standard autograd hooks guarantee gradient flow.
model.gradient_checkpointing_enable(
    gradient_checkpointing_kwargs={"use_reentrant": False}
)

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total     = sum(p.numel() for p in model.parameters())
print(f"Model device: {next(model.parameters()).device}")
print(f"Trainable params: {trainable:,} / {total:,} ({100*trainable/total:.1f}%)")


# ==================================================
# TRAINING ARGUMENTS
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

    # ---- optimisation ----
    num_train_epochs=NUM_EPOCHS,
    learning_rate=LEARNING_RATE,
    warmup_steps=500,
    weight_decay=0.01,

    # ---- logging ----
    logging_strategy="steps",
    logging_steps=200,

    # ---- MPS ----
    dataloader_pin_memory=False,
    dataloader_num_workers=0,
    fp16=False,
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
ckpt_dir = Path(OUTPUT_DIR)
has_checkpoint = any(ckpt_dir.glob("checkpoint-*"))

trainer.train(resume_from_checkpoint=has_checkpoint)

final_dir = OUTPUT_DIR / "final_model"
trainer.save_model(str(final_dir))
tokenizer.save_pretrained(str(final_dir))
print(f"Training complete. Final model saved to {final_dir}")
