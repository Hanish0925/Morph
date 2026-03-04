"""
confidence_gate.py

Defines the morphology reliability gate m(w).
"""

import json
from pathlib import Path
from typing import Optional

from morphology.analyzer import MorphAnalyzer


# ==================================================
# PRECOMPUTED CACHE LOADER
# ==================================================
def _load_morph_cache(lang: str) -> Optional[dict]:
    """
    Load the precomputed Stanza analysis cache produced by
    morphology/precompute_morph_cache.py.

    Returns None if the cache file does not exist yet, triggering
    a live-Stanza fallback (slow — run the precompute script first).
    """
    cache_path = (
        Path(__file__).resolve().parents[1]
        / "morphology"
        / f"morph_cache_{lang}.json"
    )
    if not cache_path.exists():
        return None
    with open(cache_path, "r", encoding="utf-8") as f:
        return json.load(f)

# ==================================================
# CONFIG (LOCKED)
# ==================================================
K = 3  # minimum root frequency


# ==================================================
# LOAD ROOT FREQUENCY TABLE
# ==================================================
def load_root_frequency(lang: str) -> dict:
    """
    Load root frequency table for a given language.
    """
    base_dir = Path(__file__).resolve().parents[1]
    freq_path = base_dir / "morphology" / f"root_freq_{lang}.json"

    with open(freq_path, "r", encoding="utf-8") as f:
        return json.load(f)


# ==================================================
# MORPHOLOGY CONFIDENCE GATE
# ==================================================
class MorphologyGate:
    """
    Binary morphology reliability gate m(w).
    """

    def __init__(self, lang: str):
        self.lang = lang
        self.root_freq = load_root_frequency(lang)

        # Load precomputed cache (O(1) lookups during training).
        # Falls back to live Stanza if cache is missing — run
        # precompute_morph_cache.py first to avoid the ~45 s/step penalty.
        self._cache = _load_morph_cache(lang)
        if self._cache is not None:
            print(
                f"[MorphologyGate] Precomputed cache loaded: "
                f"{len(self._cache)} entries ({lang})"
            )
        else:
            print(
                f"[MorphologyGate] WARNING — no cache found for '{lang}'. "
                f"Running live Stanza (very slow). "
                f"Fix: python -m morphology.precompute_morph_cache --lang {lang}"
            )

    def is_reliable(self, token: str) -> int:
        """
        Returns:
            1 if morphology is reliable for token
            0 otherwise
        """
        # --- analysis: O(1) cache lookup (fast) or live Stanza (slow fallback) ---
        if self._cache is not None:
            analysis = self._cache.get(token, None)
        else:
            analysis = MorphAnalyzer.analyze(token, self.lang)

        if analysis is None:
            return 0

        root = analysis["root"]
        if self.root_freq.get(root, 0) < K:
            return 0

        return 1
