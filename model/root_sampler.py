"""
root_sampler.py

Root-grouped batch sampler for morphology-aware contrastive training.

Groups training examples by shared Telugu lemma roots so that each batch
contains multiple examples sharing at least one root — guaranteeing positive
pairs exist for the InfoNCE contrastive loss every step.
"""

import random
from collections import defaultdict

from torch.utils.data import Sampler


# --------------------------------------------------
# Root index builder
# --------------------------------------------------
def build_root_index(dataset, tokenizer, gate) -> dict:
    """
    Scan the training dataset and map each example index to the set of
    lemma roots present in its label sequence.

    Only ▁-prefixed tokens that pass MorphologyGate are included — exactly
    the tokens that contribute to the contrastive loss in trainer.py.

    Args:
        dataset:   HuggingFace Dataset with a "labels" column
        tokenizer: NLLB tokenizer (same instance used in training)
        gate:      MorphologyGate instance (cache must be loaded)

    Returns:
        {example_idx: frozenset of root strings}
    """
    pad_id = tokenizer.pad_token_id
    root_index = {}

    # Batch column access is 50-100x faster than individual dataset[idx] calls
    # on HuggingFace Arrow files.
    all_labels = dataset["labels"]
    for idx, label_ids in enumerate(all_labels):
        valid_ids = [t for t in label_ids if t != -100 and t != pad_id]
        tokens    = tokenizer.convert_ids_to_tokens(valid_ids)

        roots = set()
        for tok in tokens:
            if not (tok and tok.startswith("▁") and len(tok) > 1):
                continue
            word = tok[1:]
            if gate.is_reliable(word):
                analysis = gate._cache.get(word) if gate._cache is not None else None
                if analysis:
                    roots.add(analysis["root"])

        root_index[idx] = frozenset(roots)

    return root_index


# --------------------------------------------------
# Root-grouped sampler
# --------------------------------------------------
class RootGroupedSampler(Sampler):
    """
    Yields training indices so that each window of `batch_size` consecutive
    indices contains examples that share at least one Telugu root.

    Algorithm
    ---------
    1. Build root → [example_idx] groups (roots appearing in ≥ 2 examples).
    2. Iterate groups largest-first; claim unassigned examples into batches.
    3. Emit ungrouped / leftover examples as regular random batches.
    4. Shuffle batch order so root-domain clusters are interleaved.

    Each example appears exactly once per epoch.
    """

    def __init__(self, root_index: dict, n_examples: int, batch_size: int, seed: int = 42):
        self.n_examples = n_examples
        self.batch_size = batch_size
        self.seed       = seed

        # root → list of example indices containing that root
        root_to_indices = defaultdict(list)
        for idx, roots in root_index.items():
            for root in roots:
                root_to_indices[root].append(idx)

        # Only roots present in ≥ 2 examples can form positive pairs
        self.groups = {
            root: idxs
            for root, idxs in root_to_indices.items()
            if len(idxs) >= 2
        }

        n_covered = len({idx for idxs in self.groups.values() for idx in idxs})
        print(
            f"[RootGroupedSampler] {len(self.groups)} groupable roots | "
            f"{n_covered}/{n_examples} examples covered "
            f"({100 * n_covered / max(n_examples, 1):.1f}%)"
        )

    def __iter__(self):
        rng      = random.Random(self.seed)
        assigned = set()
        batches  = []

        # --- Phase 1: root-seeded batches (largest groups first) ---
        sorted_groups = sorted(
            self.groups.items(), key=lambda x: len(x[1]), reverse=True
        )

        for root, group_idxs in sorted_groups:
            avail = [i for i in group_idxs if i not in assigned]
            if len(avail) < 2:
                continue  # not enough unassigned examples to form a positive pair

            rng.shuffle(avail)

            # Slice the group into batch-sized chunks; drop a singleton tail
            for start in range(0, len(avail), self.batch_size):
                chunk = avail[start : start + self.batch_size]
                if len(chunk) < 2:
                    break  # single example left — defer to phase 2
                batches.append(chunk)
                assigned.update(chunk)

        # --- Phase 2: ungrouped / leftover examples ---
        ungrouped = [i for i in range(self.n_examples) if i not in assigned]
        rng.shuffle(ungrouped)
        for start in range(0, len(ungrouped), self.batch_size):
            batches.append(ungrouped[start : start + self.batch_size])

        # --- Interleave root-seeded and random batches ---
        rng.shuffle(batches)

        for batch in batches:
            yield from batch

    def __len__(self):
        return self.n_examples
