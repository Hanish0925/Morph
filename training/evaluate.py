"""
evaluate.py

Evaluates EN→TE translation on the held-out test set.
Supports NLLB-200, mBART, and mBART-v2 fine-tuned models.

Metrics:
  - BLEU  (sacrebleu)
  - chrF  (better for morphologically-rich languages like Telugu)

Usage (from project root):
    python -m training.evaluate --model nllb
    python -m training.evaluate --model mbart
    python -m training.evaluate --model mbart-v2
    python -m training.evaluate --checkpoint outputs/nllb_te_morph/final_model
    python -m training.evaluate --model nllb --no-baseline
    python -m training.evaluate --model nllb --no-baseline --n-examples 5
"""

import argparse
import json
import time
import functools
from pathlib import Path

import torch
import sacrebleu
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

# ── PyTorch 2.6 torch.load compatibility ──────────────────────────────────────
_orig_load = torch.load
@functools.wraps(_orig_load)
def _patched_load(f, *args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _orig_load(f, *args, **kwargs)
torch.load = _patched_load
# ──────────────────────────────────────────────────────────────────────────────

# ==================================================
# CONFIG
# ==================================================
TEST_FILE  = Path("data/data/splits/test_en_te.jsonl")

# Language codes per model family
# NLLB uses BCP-47 script codes; mBART uses ISO 639-1 + region codes
LANG_CODES = {
    "nllb":  {"src": "eng_Latn", "tgt": "tel_Telu"},
    "mbart": {"src": "en_XX",    "tgt": "te_IN"},
}

# Default fine-tuned model paths per --model shortcut
MODEL_PATHS = {
    "nllb":     Path("outputs/nllb_te_morph/final_model"),
    "mbart":    Path("outputs/mbart_te_morph/final_model"),
    "mbart-v2": Path("outputs/mbart_te_morph_v2/final_model_v2"),
}

# Default baseline per model family
BASELINES = {
    "nllb":  "facebook/nllb-200-distilled-600M",
    "mbart": "facebook/mbart-large-50-many-to-many-mmt",
}

MAX_SRC_LEN = 128
MAX_TGT_LEN = 128
BATCH_SIZE  = 16
NUM_BEAMS   = 4
N_EXAMPLES  = 10


# ==================================================
# HELPERS
# ==================================================
def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def detect_family(path: str) -> str:
    """Return 'nllb' or 'mbart' by inspecting the path string."""
    return "nllb" if "nllb" in str(path).lower() else "mbart"


def load_test_data(path: Path):
    lines = path.read_text(encoding="utf-8").splitlines()
    data  = [json.loads(l) for l in lines if l.strip()]
    return [d["src"] for d in data], [d["tgt"] for d in data]


def load_model_and_tokenizer(model_path: str, family: str, device: torch.device):
    codes = LANG_CODES[family]

    print(f"  Loading tokenizer from {model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    tokenizer.src_lang = codes["src"]

    # forced_bos: token ID for the target language token
    # convert_tokens_to_ids works for both NLLB ("tel_Telu") and mBART ("te_IN")
    forced_bos_id = tokenizer.convert_tokens_to_ids(codes["tgt"])
    if forced_bos_id == tokenizer.unk_token_id:
        # Fallback for mBART where the lang token lives in lang_code_to_id
        forced_bos_id = tokenizer.lang_code_to_id[codes["tgt"]]

    print(f"  Loading model from {model_path}...")
    model = AutoModelForSeq2SeqLM.from_pretrained(model_path)
    model.eval()
    model = model.to(device)

    return model, tokenizer, forced_bos_id


def translate_batch(model, tokenizer, sentences, device, forced_bos_id):
    inputs = tokenizer(
        sentences,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=MAX_SRC_LEN,
    ).to(device)

    with torch.no_grad():
        out_ids = model.generate(
            **inputs,
            forced_bos_token_id=forced_bos_id,
            num_beams=NUM_BEAMS,
            max_length=MAX_TGT_LEN,
        )

    return tokenizer.batch_decode(out_ids, skip_special_tokens=True)


def run_inference(model, tokenizer, forced_bos_id, srcs, device):
    preds = []
    total = len(srcs)
    t0    = time.time()

    for i in range(0, total, BATCH_SIZE):
        batch = srcs[i : i + BATCH_SIZE]
        preds.extend(translate_batch(model, tokenizer, batch, device, forced_bos_id))
        done    = min(i + BATCH_SIZE, total)
        elapsed = time.time() - t0
        print(f"  {done}/{total}  ({done / elapsed:.1f} sent/s)", end="\r")

    print()
    return preds


def compute_metrics(preds, refs):
    return sacrebleu.corpus_bleu(preds, [refs]), sacrebleu.corpus_chrf(preds, [refs])


def print_examples(srcs, refs, preds, n):
    print(f"\n{'─'*70}")
    print(f"  Qualitative examples (first {n})")
    print(f"{'─'*70}")
    for src, ref, pred in zip(srcs[:n], refs[:n], preds[:n]):
        print(f"  SRC : {src}")
        print(f"  REF : {ref}")
        print(f"  PRED: {pred}")
        print()


def print_results(label, bleu, chrf):
    print(f"\n  {'='*50}")
    print(f"  Results — {label}")
    print(f"  {'='*50}")
    print(f"  BLEU : {bleu.score:.2f}  (BP={bleu.bp:.3f})")
    print(f"  chrF : {chrf.score:.2f}")
    print(f"  {'='*50}")


# ==================================================
# MAIN
# ==================================================
def main():
    parser = argparse.ArgumentParser(description="Evaluate EN→TE NMT model")
    parser.add_argument(
        "--model",
        choices=list(MODEL_PATHS.keys()),
        default=None,
        help="Shortcut: which fine-tuned model to evaluate (nllb / mbart / mbart-v2)",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Explicit path to a fine-tuned checkpoint or final_model directory",
    )
    parser.add_argument(
        "--no-baseline",
        action="store_true",
        help="Skip baseline (zero-shot) evaluation to save time",
    )
    parser.add_argument(
        "--n-examples",
        type=int,
        default=N_EXAMPLES,
        help="Number of qualitative examples to print (default: 10)",
    )
    args = parser.parse_args()

    # ── Resolve fine-tuned model path ─────────────────────────────────────────
    if args.checkpoint:
        ft_path = Path(args.checkpoint)
    elif args.model:
        ft_path = MODEL_PATHS[args.model]
    else:
        # Auto-discover: prefer NLLB, then mBART
        for key in ("nllb", "mbart", "mbart-v2"):
            if MODEL_PATHS[key].exists():
                ft_path = MODEL_PATHS[key]
                break
        else:
            raise FileNotFoundError(
                "No fine-tuned model found. Use --model nllb|mbart or --checkpoint <path>"
            )

    if not ft_path.exists():
        raise FileNotFoundError(f"Model path does not exist: {ft_path}")

    family   = detect_family(str(ft_path))
    baseline = BASELINES[family]

    device = get_device()
    print(f"\nDevice  : {device}")
    print(f"Family  : {family.upper()}")
    print(f"Model   : {ft_path}")
    print(f"Baseline: {baseline if not args.no_baseline else '(skipped)'}")

    # ── Load test data ────────────────────────────────────────────────────────
    print(f"\nLoading test data from {TEST_FILE}...")
    srcs, refs = load_test_data(TEST_FILE)
    print(f"  {len(srcs)} test sentences")

    results = {}
    step    = 1
    total_steps = 1 if args.no_baseline else 2

    # ── Baseline ──────────────────────────────────────────────────────────────
    if not args.no_baseline:
        print(f"\n[{step}/{total_steps}] Baseline: {baseline}")
        model_b, tok_b, bos_b = load_model_and_tokenizer(baseline, family, device)
        preds_b = run_inference(model_b, tok_b, bos_b, srcs, device)
        bleu_b, chrf_b = compute_metrics(preds_b, refs)
        print_results("Baseline (zero-shot)", bleu_b, chrf_b)
        print_examples(srcs, refs, preds_b, n=args.n_examples)
        results["baseline"] = {"bleu": bleu_b.score, "chrf": chrf_b.score}

        del model_b, tok_b
        if device.type == "mps":
            torch.mps.empty_cache()
        step += 1

    # ── Fine-tuned ────────────────────────────────────────────────────────────
    print(f"\n[{step}/{total_steps}] Fine-tuned: {ft_path}")
    model_ft, tok_ft, bos_ft = load_model_and_tokenizer(str(ft_path), family, device)
    preds_ft = run_inference(model_ft, tok_ft, bos_ft, srcs, device)
    bleu_ft, chrf_ft = compute_metrics(preds_ft, refs)
    print_results(f"Fine-tuned ({ft_path.name})", bleu_ft, chrf_ft)
    print_examples(srcs, refs, preds_ft, n=args.n_examples)
    results["finetuned"] = {"bleu": bleu_ft.score, "chrf": chrf_ft.score}

    # ── Delta summary ─────────────────────────────────────────────────────────
    if "baseline" in results:
        delta_bleu = results["finetuned"]["bleu"] - results["baseline"]["bleu"]
        delta_chrf = results["finetuned"]["chrf"] - results["baseline"]["chrf"]
        print(f"\n  Delta vs baseline  →  BLEU: {delta_bleu:+.2f}   chrF: {delta_chrf:+.2f}")
        print(f"  Verdict: {'IMPROVEMENT' if delta_bleu > 0 else 'REGRESSION'}\n")


if __name__ == "__main__":
    main()
