"""
root_frequency.py

Build root frequency table from training data
using sentence-level Stanza processing.
Run ONCE per language (te / hi).
"""

import json
from collections import Counter
from pathlib import Path
from tqdm import tqdm

import stanza
from morphology.analyzer import MorphAnalyzer

# ==================================================
# CONFIG  (CHANGE ONLY THESE)
# ==================================================
LANG = "hi"   # "te" or "hi"

BASE_DIR = Path(__file__).resolve().parents[1]
TRAIN_FILE = BASE_DIR / "data" / "data" / "splits" / f"train_en_{LANG}.jsonl"
OUTPUT_FILE = BASE_DIR / "morphology" / f"root_freq_{LANG}.json"

# ==================================================
# INITIALIZE STANZA (SENTENCE-LEVEL)
# ==================================================
print(f"Initializing Stanza pipeline for {LANG}...")

PIPELINE = stanza.Pipeline(
    lang=LANG,
    processors="tokenize,pos,lemma",
    tokenize_pretokenized=False,
    use_gpu=False,
    verbose=False,
)

# ==================================================
# BUILD ROOT FREQUENCY
# ==================================================
def build_root_frequency():
    root_counter = Counter()

    with open(TRAIN_FILE, "r", encoding="utf-8") as f:
        for line in tqdm(f, desc="Scanning training data"):
            example = json.loads(line)
            sentence = example["tgt"].strip()

            if not sentence:
                continue

            # Sentence-level analysis
            doc = PIPELINE(sentence)

            for sent in doc.sentences:
                for word in sent.words:
                    token = word.text
                    analysis = MorphAnalyzer.analyze(token, LANG)
                    if analysis is None:
                        continue

                    root_counter[analysis["root"]] += 1

    return root_counter

# ==================================================
# SAVE
# ==================================================
def save_root_frequency(counter: Counter):
    OUTPUT_FILE.parent.mkdir(exist_ok=True)
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(counter, f, ensure_ascii=False, indent=2)

    print(f"Saved {len(counter)} roots → {OUTPUT_FILE}")

# ==================================================
# MAIN
# ==================================================
if __name__ == "__main__":
    root_freq = build_root_frequency()
    save_root_frequency(root_freq)
