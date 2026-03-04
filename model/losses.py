"""
losses.py

Contrastive loss module for morphology-aware NMT.
Applies InfoNCE on decoder hidden states with gating.
"""

import torch
import torch.nn.functional as F


# ==================================================
# Utility: Cosine similarity matrix
# ==================================================
def cosine_sim_matrix(x: torch.Tensor) -> torch.Tensor:
    """
    Compute cosine similarity matrix for a batch of vectors.

    Args:
        x: Tensor of shape (N, D)

    Returns:
        sim: Tensor of shape (N, N)
    """
    x = F.normalize(x, dim=1)
    return torch.matmul(x, x.T)


# ==================================================
# Morphology-Aware Contrastive Loss
# ==================================================
def morphology_contrastive_loss(
    hidden_states: torch.Tensor,
    roots: list,
    gate: torch.Tensor,
    temperature: float = 0.07,
) -> torch.Tensor:
    """
    Compute morphology-aware contrastive loss (InfoNCE).

    Args:
        hidden_states: (N, D) decoder hidden states — already filtered to
                       gated tokens (gate == 1) by the caller.
        roots: list of N root strings (no Nones).
        gate: (N,) tensor, m(w) ∈ {0,1} — expected to be all 1s after
              caller-side filtering.
        temperature: scaling factor

    Returns:
        Scalar contrastive loss
    """
    device = hidden_states.device
    N = hidden_states.size(0)

    if N <= 1:
        return torch.tensor(0.0, device=device)

    # ------------------------------------------------------------------
    # Build integer root-label tensor in O(N) — no Python loop over N²
    # ------------------------------------------------------------------
    unique_roots = list(dict.fromkeys(roots))          # deduplicate, keep order
    root_to_id   = {r: i for i, r in enumerate(unique_roots)}
    root_ids = torch.tensor(
        [root_to_id[r] for r in roots],
        device=device,
        dtype=torch.long,
    )

    # Pairwise boolean masks — fully vectorised on MPS/CUDA
    same_root = root_ids.unsqueeze(0) == root_ids.unsqueeze(1)   # (N, N)
    not_self   = ~torch.eye(N, dtype=torch.bool, device=device)  # (N, N)

    pos_mask = same_root & not_self  # same root, not self
    neg_mask = not_self              # all non-self (all tokens are gated)

    # Skip if no token has even one positive counterpart
    has_pos = pos_mask.any(dim=1)    # (N,)
    if not has_pos.any():
        return torch.tensor(0.0, device=device)

    # ------------------------------------------------------------------
    # Similarity matrix + masked logsumexp — no Python loop over N
    # ------------------------------------------------------------------
    sim = cosine_sim_matrix(hidden_states) / temperature  # (N, N)

    NEG_INF   = float("-inf")
    log_num   = torch.logsumexp(sim.masked_fill(~pos_mask, NEG_INF), dim=1)
    log_denom = torch.logsumexp(sim.masked_fill(~neg_mask, NEG_INF), dim=1)

    # InfoNCE per token: -log(sum_pos / sum_all) = log_denom - log_num
    loss_per_token = log_denom - log_num  # (N,)

    return loss_per_token[has_pos].mean()
