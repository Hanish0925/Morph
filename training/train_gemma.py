"""
train_gemma.py

Morphology-aware contrastive training with Gemma 2 2B (decoder-only).

Architecture differences vs. train_nllb.py:
  - AutoModelForCausalLM instead of AutoModelForSeq2SeqLM
  - Single concatenated sequence: [prompt | Telugu target] per example
  - Labels: -100 at prompt positions, real token IDs at target positions
    → causal LM loss computed only on target; hidden states sliced by same mask
  - CausalMorphContrastiveTrainer extracts hidden_states[13] (mid-depth of 26 layers)

Everything else — morphology gate, InfoNCE contrastive loss, root-grouped sampler,
temperature / lambda schedules, bfloat16 autocast — is identical to NLLB training.

Run from project root:
    conda run -n morph_nmt python -m training.train_gemma
"""

import json
import os
import functools
from pathlib import Path

import torch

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
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments

from model.causal_trainer import CausalMorphContrastiveTrainer


# ==================================================
# CONFIG
# ==================================================
LANG       = "te"
MODEL_NAME = "google/gemma-2-2b"

DATA_DIR   = Path("data/data/splits")
TRAIN_FILE = DATA_DIR / f"train_en_{LANG}.jsonl"
VAL_FILE   = DATA_DIR / f"val_en_{LANG}.jsonl"

OUTPUT_DIR = Path(f"outputs/gemma_{LANG}_morph")

MAX_SOURCE_LEN   = 64    # prompt tokens (avg EN sentence ≈ 20 tok; 64 covers 99%)
MAX_TARGET_LEN   = 32    # Telugu target tokens (avg ≈ 20 tok; 32 covers ~95%)
MAX_COMBINED_LEN = MAX_SOURCE_LEN + MAX_TARGET_LEN + 2  # 98 (was 130, ~40% less attention)

# --- MPS (Apple Silicon) settings ---
# LoRA memory budget (36 GB unified memory):
#   bf16 base params (frozen): ~5.2 GB  | LoRA adapter: ~30 MB
#   AdamW on 15M LoRA params: ~120 MB (vs 20 GB for full Adam)
#   Activations (no grad_ckpt, B=8, T=130): ~4 GB
#   Total: ~10 GB → large safe margin
PER_DEVICE_BATCH = 8          # doubled from full fine-tune (LoRA frees memory)
GRAD_ACCUM_STEPS = 4          # effective batch = 32 (same as NLLB)
NUM_EPOCHS       = 1           # 1 epoch is enough for LoRA on a pretrained model
LEARNING_RATE    = 2e-4       # LoRA benefits from higher LR than full fine-tune

SAVE_STEPS = 500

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
print(f"Loading tokenizer: {MODEL_NAME}")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# Gemma's tokenizer has no pad token by default (causal LM).
# Use EOS as pad — it's masked out of the loss via attention_mask.
if tokenizer.pad_token is None:
    tokenizer.pad_token    = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id


# ==================================================
# PREPROCESSING
# ==================================================
def preprocess(batch):
    """
    Build single concatenated sequences for causal LM training.

    Input format per example:
        prompt:  "Translate to Telugu:\n{english}\n"
        target:  "{telugu}"

    Concatenated sequence:
        [BOS] Translate to Telugu:\n{english}\n {telugu} [EOS]
        labels: -100 for prompt tokens, real IDs for target + EOS
    """
    prompts   = [f"Translate to Telugu:\n{s}\n" for s in batch["src"]]
    tgt_texts = batch["tgt"]

    src_enc = tokenizer(
        prompts,
        truncation=True,
        max_length=MAX_SOURCE_LEN,
        padding=False,
        add_special_tokens=True,   # adds BOS
    )
    tgt_enc = tokenizer(
        tgt_texts,
        truncation=True,
        max_length=MAX_TARGET_LEN,
        padding=False,
        add_special_tokens=False,  # no BOS for the target continuation
    )

    input_ids_list = []
    labels_list    = []

    for src_ids, tgt_ids in zip(src_enc["input_ids"], tgt_enc["input_ids"]):
        combined = src_ids + tgt_ids + [tokenizer.eos_token_id]
        # Mask source positions from loss: model only learns to predict target
        labels   = [-100] * len(src_ids) + tgt_ids + [tokenizer.eos_token_id]
        input_ids_list.append(combined)
        labels_list.append(labels)

    # Pad all sequences to a fixed global length so every example in the
    # dataset is the same size — required by the default data collator.
    max_len = MAX_COMBINED_LEN
    pad_id  = tokenizer.pad_token_id

    padded_input   = [x + [pad_id] * (max_len - len(x)) for x in input_ids_list]
    padded_labels  = [x + [-100]   * (max_len - len(x)) for x in labels_list]
    padded_attn    = [
        [1] * len(input_ids_list[i]) + [0] * (max_len - len(input_ids_list[i]))
        for i in range(len(input_ids_list))
    ]

    return {
        "input_ids":      padded_input,
        "attention_mask": padded_attn,
        "labels":         padded_labels,
    }


print("Tokenising datasets...")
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
print(f"Loading model: {MODEL_NAME}")
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.bfloat16)
model.config.pad_token_id = tokenizer.pad_token_id

# LoRA: train only attention + MLP projection adapters (~15M params vs 2.6B).
# Base model is frozen → no gradient checkpointing needed, larger batches fit.
# hidden_states[13] extraction in CausalMorphContrastiveTrainer is unaffected:
# LoRA adapters modify the linear layers but the hidden state interface is identical.
lora_cfg = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.05,
    bias="none",
)
model = get_peft_model(model, lora_cfg)
model = model.to(device)
model.print_trainable_parameters()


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
    eval_strategy="no",        # skip mid-training eval — expensive on MPS, run manually after

    # ---- batch control ----
    per_device_train_batch_size=PER_DEVICE_BATCH,
    per_device_eval_batch_size=PER_DEVICE_BATCH,
    gradient_accumulation_steps=GRAD_ACCUM_STEPS,

    # ---- optimisation ----
    # AdamW is fine for LoRA's ~15M trainable params (optimizer state ≈ 120 MB).
    # Adafactor was only needed for full 2.6B fine-tune (would be ~20 GB with Adam).
    optim="adamw_torch",
    num_train_epochs=NUM_EPOCHS,
    learning_rate=LEARNING_RATE,
    warmup_steps=100,
    weight_decay=0.01,

    # ---- logging ----
    logging_strategy="steps",
    logging_steps=100,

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
trainer = CausalMorphContrastiveTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    tokenizer=tokenizer,
    lang=LANG,
    decoder_layer=13,   # mid-depth of Gemma 2 2B's 26 transformer layers
)


# ==================================================
# TRAIN (RESUMABLE)
# ==================================================
ckpt_dir = Path(OUTPUT_DIR)
has_checkpoint = any(ckpt_dir.glob("checkpoint-*"))

trainer.train(resume_from_checkpoint=has_checkpoint)

final_dir = OUTPUT_DIR / "final_model"
# Merge LoRA adapters into base weights → standalone model for inference.
print("Merging LoRA adapters into base model...")
merged = trainer.model.merge_and_unload()
merged.save_pretrained(str(final_dir))
tokenizer.save_pretrained(str(final_dir))
print(f"Training complete. Final model saved to {final_dir}")
