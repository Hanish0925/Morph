"""
prepare_data.py

Prepare low-resource train/val/test splits
from ai4bharat/samanantar for English → Indic MT.

This version is schema-robust and works across
different Hugging Face dataset variants.
"""

from datasets import load_dataset
import random
import json
from pathlib import Path

# ==================================================
# CONFIG (LOCKED)
# ==================================================
DATASET_NAME = "ai4bharat/samanantar"

SRC_LANG = "en"
TGT_LANG = "hi"          # change to "hi" for Hindi
CONFIG_NAME = TGT_LANG   # Samanantar uses target lang as config

MAX_TRAIN = 30_000
VAL_SIZE  = 3_750
TEST_SIZE = 3_750

SEED = 42

OUTPUT_DIR = Path("data/splits")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

random.seed(SEED)

# ==================================================
# LOAD DATASET
# ==================================================
print(f"Loading dataset: {DATASET_NAME}, config: {CONFIG_NAME} ...")

dataset = load_dataset(
    DATASET_NAME,
    CONFIG_NAME,
    split="train"
)

print(f"Total sentence pairs available: {len(dataset)}")

# ==================================================
# SHUFFLE & SUBSAMPLE
# ==================================================
dataset = dataset.shuffle(seed=SEED)

TOTAL_REQUIRED = MAX_TRAIN + VAL_SIZE + TEST_SIZE
dataset = dataset.select(range(TOTAL_REQUIRED))

print(f"Using {TOTAL_REQUIRED} samples for low-resource setup")

# ==================================================
# SPLIT
# ==================================================
train_data = dataset.select(range(0, MAX_TRAIN))
val_data   = dataset.select(range(MAX_TRAIN, MAX_TRAIN + VAL_SIZE))
test_data  = dataset.select(range(MAX_TRAIN + VAL_SIZE, TOTAL_REQUIRED))

print(
    f"Train: {len(train_data)} | "
    f"Val: {len(val_data)} | "
    f"Test: {len(test_data)}"
)

# ==================================================
# SCHEMA-ROBUST EXTRACTION
# ==================================================
def extract_pair(ex):
    """
    Robustly extract (src, tgt) from a Samanantar example.
    Handles all known schema variants.
    """

    # ✅ Case 0: already-normalized schema (YOUR DATASET)
    if "src" in ex and "tgt" in ex:
        return ex["src"], ex["tgt"]

    # Case 1: direct language keys
    if SRC_LANG in ex and TGT_LANG in ex:
        return ex[SRC_LANG], ex[TGT_LANG]

    # Case 2: nested translation dict
    if "translation" in ex:
        return ex["translation"][SRC_LANG], ex["translation"][TGT_LANG]

    # Case 3: source / target naming
    if "source" in ex and "target" in ex:
        return ex["source"], ex["target"]

    raise KeyError(f"Unknown example format with keys: {ex.keys()}")
# ==================================================
# SAVE
# ==================================================
def save_split(split, name):
    out_path = OUTPUT_DIR / f"{name}_{SRC_LANG}_{TGT_LANG}.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for ex in split:
            src, tgt = extract_pair(ex)
            json.dump(
                {"src": src, "tgt": tgt},
                f,
                ensure_ascii=False,
            )
            f.write("\n")
    print(f"Saved {len(split)} samples → {out_path}")

save_split(train_data, "train")
save_split(val_data, "val")
save_split(test_data, "test")

print("✅ Data preparation complete.")