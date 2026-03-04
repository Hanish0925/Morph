"""
analyzer.py

Deterministic morphology analyzer wrapper using Stanza.
Returns morphology only when reliable; otherwise returns None.
"""

import stanza
import threading

# --------------------------------------------------
# Thread-safe lazy initialization
# --------------------------------------------------
_PIPELINES = {}       # pretokenized — used by analyze()
_SENT_PIPELINES = {}  # sentence-level — used by analyze_sentence()
_LOCK = threading.Lock()


def _get_pipeline(lang: str):
    """
    Lazily initialize and cache pretokenized Stanza pipeline per language.
    """
    with _LOCK:
        if lang not in _PIPELINES:
            _PIPELINES[lang] = stanza.Pipeline(
                lang=lang,
                processors="tokenize,pos,lemma",
                tokenize_pretokenized=True,
                use_gpu=False,
                verbose=False,
            )
        return _PIPELINES[lang]


def _get_sent_pipeline(lang: str):
    """
    Lazily initialize and cache sentence-level Stanza pipeline per language.
    Stanza runs its own tokeniser so it sees full word forms in context.
    """
    with _LOCK:
        if lang not in _SENT_PIPELINES:
            _SENT_PIPELINES[lang] = stanza.Pipeline(
                lang=lang,
                processors="tokenize,pos,lemma",
                tokenize_pretokenized=False,
                use_gpu=False,
                verbose=False,
            )
        return _SENT_PIPELINES[lang]


# --------------------------------------------------
# Analyzer Wrapper
# --------------------------------------------------
class MorphAnalyzer:
    """
    Conservative morphology analyzer.

    analyze(token, lang) → dict or None

    Returns:
        {
            "pos": "NOUN" | "VERB",
            "root": "<lemma>"
        }
    or:
        None   (if unreliable)
    """

    ALLOWED_POS = {"NOUN", "VERB"}

    @staticmethod
    def analyze(token: str, lang: str):
        """
        Analyze a single token.

        Args:
            token (str): surface form (already tokenized)
            lang  (str): 'te' or 'hi'

        Returns:
            dict or None
        """
        if not token or not token.strip():
            return None

        try:
            pipeline = _get_pipeline(lang)
            doc = pipeline([[token]])  # pretokenized input

            # Expect exactly one word
            if len(doc.sentences) != 1:
                return None

            words = doc.sentences[0].words
            if len(words) != 1:
                return None

            word = words[0]

            # POS constraint
            pos = word.upos
            if pos not in MorphAnalyzer.ALLOWED_POS:
                return None

            # Lemma / root constraint
            lemma = word.lemma
            if lemma is None:
                return None

            lemma = lemma.strip()
            if not lemma:
                return None

            # Accept identity lemma; frequency gate will filter noise later

            return {
                "pos": pos,
                "root": lemma,
            }

        except Exception:
            # Any failure → reject
            return None

    @staticmethod
    def analyze_sentence(sentence: str, lang: str) -> dict:
        """
        Analyze all words in a full sentence using Stanza's own tokeniser.

        Returns:
            {word_text: {"pos": ..., "root": ...} or None}

        More accurate than analyze() on isolated BPE tokens because:
        - Stanza sees full word forms (not BPE-split fragments)
        - POS disambiguation benefits from sentence context
        First occurrence wins when a word appears multiple times.
        """
        if not sentence or not sentence.strip():
            return {}

        try:
            pipeline = _get_sent_pipeline(lang)
            doc = pipeline(sentence)
            result = {}
            for sent in doc.sentences:
                for word in sent.words:
                    text = word.text
                    if text in result:
                        continue  # keep first occurrence
                    pos   = word.upos
                    lemma = word.lemma
                    if pos in MorphAnalyzer.ALLOWED_POS and lemma and lemma.strip():
                        result[text] = {"pos": pos, "root": lemma.strip()}
                    else:
                        result[text] = None
            return result

        except Exception:
            return {}
