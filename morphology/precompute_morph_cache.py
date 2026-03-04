"""
precompute_morph_cache.py

One-time preprocessing script: tokenise every target sentence in train + val,
collect the unique word-initial BPE tokens (▁…), run Stanza analysis on each
unique word via MorphAnalyzer, and save the result to disk.

Run ONCE per language BEFORE starting training:

    cd /Users/hanish9/Desktop/Morph
    python -m morphology.precompute_morph_cache --lang te
    python -m morphology.precompute_morph_cache --lang hi

Output:
    morphology/morph_cache_te.json
    morphology/morph_cache_hi.json

Format:
    {
      "word":  {"pos": "NOUN", "root": "lemma"},   # reliable
      "word2": null,                                # unreliable / OOV
      ...
    }

The cache is loaded by MorphologyGate at trainer init time, replacing all
live Stanza calls during the training loop with O(1) dict lookups.
"""

import argparse
import json
from pathlib import Path

from tqdm import tqdm
from transformers import AutoTokenizer

from morphology.analyzer import MorphAnalyzer


# --------------------------------------------------
# Config
# --------------------------------------------------
# Default: NLLB tokenizer (used when --model is not specified).
# For Gemma: pass --model google/gemma-2-2b
DEFAULT_MODEL = "facebook/nllb-200-distilled-600M"
BASE_DIR   = Path(__file__).resolve().parents[1]
DATA_DIR   = BASE_DIR / "data" / "data" / "splits"
MORPH_DIR  = BASE_DIR / "morphology"
MAX_LEN    = 64   # must match MAX_TARGET_LEN in train_nllb.py / train_gemma.py


# --------------------------------------------------
# Helpers
# --------------------------------------------------
def load_jsonl(path: Path) -> list:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_cache(data: list, tokenizer, lang: str) -> dict:
    """
    Build morphology cache using sentence-level Stanza analysis with isolated fallback.

    For each sentence:
      1. Run Stanza on the full sentence → {word_text: analysis}
         (better than isolated analysis: full word forms + sentence context)
      2. BPE-tokenise the same sentence → ▁-prefixed tokens
      3. For each ▁-token:
           a. Exact match in Stanza output → use sentence-level analysis  (preferred)
           b. No match (BPE split mid-morpheme) → MorphAnalyzer.analyze() fallback

    This fixes the BPE-morphology mismatch where BPE splits a word mid-suffix,
    causing the isolated BPE string to be an invalid Telugu word that Stanza
    cannot analyse. Sentence-level analysis sees the full form first.
    """
    cache = {}
    for item in tqdm(data, desc="Building cache"):
        sentence = item["tgt"]

        # Sentence-level: full word forms in context
        sent_analyses = MorphAnalyzer.analyze_sentence(sentence, lang)

        # BPE tokenisation of the same sentence
        ids = tokenizer(
            sentence,
            truncation=True,
            max_length=MAX_LEN,
        )["input_ids"]
        bpe_tokens = tokenizer.convert_ids_to_tokens(ids)

        for tok in bpe_tokens:
            if not (tok and tok.startswith("▁") and len(tok) > 1):
                continue
            word = tok[1:]   # strip ▁ — matches trainer.py
            if word in cache:
                continue

            if word in sent_analyses:
                # Exact match: BPE token aligns with a full Stanza word
                cache[word] = sent_analyses[word]
            else:
                # Fallback: BPE split differently from Stanza tokenisation
                # (e.g., BPE kept only the stem; Stanza saw the full inflected form)
                cache[word] = MorphAnalyzer.analyze(word, lang)

    return cache


# --------------------------------------------------
# Main
# --------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Precompute Stanza morphology cache for NMT training."
    )
    parser.add_argument(
        "--lang",
        required=True,
        choices=["te", "hi"],
        help="Target language code.",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=(
            "HuggingFace model name whose tokenizer to use for BPE splits. "
            "Must match the tokenizer used at training time. "
            "Default: facebook/nllb-200-distilled-600M  "
            "Example: --model google/gemma-2-2b"
        ),
    )
    args = parser.parse_args()
    lang       = args.lang
    model_name = args.model

    print(f"\n{'='*60}")
    print(f"  Precomputing morphology cache  |  lang={lang}  |  model={model_name}")
    print(f"{'='*60}\n")

    # ---- tokenizer ----
    # Use the exact tokenizer that the training script uses so BPE splits match.
    # NLLB requires src_lang set to the target language for label tokenisation.
    # Gemma and other causal LMs have no language tokens — no src_lang needed.
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    is_nllb = "nllb" in model_name.lower() or "mbart" in model_name.lower()
    if is_nllb:
        tokenizer.src_lang = "tel_Telu" if lang == "te" else "hin_Deva"

    # ---- data ----
    train_path = DATA_DIR / f"train_en_{lang}.jsonl"
    val_path   = DATA_DIR / f"val_en_{lang}.jsonl"
    print(f"Loading data from {train_path} and {val_path}...")
    all_data = load_jsonl(train_path) + load_jsonl(val_path)
    print(f"Total sentences: {len(all_data)}")

    # ---- build cache (sentence-level analysis + isolated fallback) ----
    print(f"\nRunning sentence-level Stanza analysis — this may take 5-15 minutes (one time only)...")
    cache: dict = build_cache(all_data, tokenizer, lang)

    # ---- stats ----
    n_reliable = sum(1 for v in cache.values() if v is not None)
    print(f"\nAnalysis complete:")
    print(f"  Total entries  : {len(cache)}")
    print(f"  Reliable (NOUN/VERB + lemma): {n_reliable}")
    print(f"  Filtered out   : {len(cache) - n_reliable}")

    # ---- save ----
    out_path = MORPH_DIR / f"morph_cache_{lang}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)
    print(f"\nSaved → {out_path}")
    print("Run training now — gate lookups will be O(1) dict reads.\n")


if __name__ == "__main__":
    main()
