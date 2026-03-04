"""
causal_trainer.py

MorphContrastiveTrainer subclass for decoder-only (causal) LLMs such as Gemma 2 2B.

The only change vs. the base trainer is how hidden states are extracted:
  - Encoder-decoder (NLLB):  outputs.decoder_hidden_states[layer]  → shape (B, T_tgt, D)
  - Decoder-only (Gemma):    outputs.hidden_states[layer]           → shape (B, T_src+T_tgt, D)
                             then slice to target positions via `labels != -100`

Everything else — schedules, root-grouped sampler, gate loop, InfoNCE loss,
bfloat16 autocast, MPS memory flush — is inherited unchanged from MorphContrastiveTrainer.
"""

import torch

from model.trainer import MorphContrastiveTrainer, compute_lambda, compute_temperature
from model.losses import morphology_contrastive_loss


class CausalMorphContrastiveTrainer(MorphContrastiveTrainer):
    """
    Morphology-aware contrastive trainer for decoder-only causal LLMs.

    Default decoder_layer=13 targets the mid-depth of Gemma 2 2B's 26 transformer
    layers (hidden_states[0] = embedding, [1..26] = transformer layers).
    Research shows morphological structure peaks at ~50% depth.
    """

    def __init__(self, *args, decoder_layer=13, **kwargs):
        super().__init__(*args, decoder_layer=decoder_layer, **kwargs)

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        # --------------------------------------------------
        # One-time MPS device verification (inherited flag)
        # --------------------------------------------------
        if not self._device_verified:
            param_dev = next(model.parameters()).device
            inp_dev   = inputs["labels"].device
            print(f"\n[DEVICE CHECK] model params → {param_dev} | "
                  f"input tensors → {inp_dev}\n")
            self._device_verified = True

        # --------------------------------------------------
        # Forward pass — single unified sequence [src_prompt | tgt_tokens]
        # labels has -100 at all source positions; causal LM loss is computed
        # only over the target token positions automatically by the model.
        # --------------------------------------------------
        outputs = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            labels=inputs["labels"],
            output_hidden_states=True,
        )

        nmt_loss = outputs.loss

        # outputs.hidden_states: tuple of (B, T_combined, D), length = num_layers + 1
        # Index 0 = token embeddings, 1..num_layers = transformer layer outputs.
        # self.decoder_layer = 13 for Gemma 2 2B (50% depth of 26 layers).
        all_hidden = outputs.hidden_states[self.decoder_layer]  # (B, T, D)

        # --------------------------------------------------
        # Extract TARGET token positions only.
        # labels == -100 at source/padding positions; real IDs at target positions.
        # --------------------------------------------------
        tgt_ids = inputs["labels"]   # (B, T), -100 at src+pad positions

        B, T, D = all_hidden.shape
        flat_states = all_hidden.reshape(B * T, D)
        flat_ids    = tgt_ids.reshape(B * T)

        # Keep only positions with real target token IDs
        mask        = flat_ids != -100
        flat_states = flat_states[mask]
        flat_ids    = flat_ids[mask]

        # --------------------------------------------------
        # Token subsampling — caps the Python gate loop at O(256) per step.
        # InfoNCE is unbiased when subsampled from the gated token pool.
        # --------------------------------------------------
        MAX_CL_TOKENS = 256
        if flat_states.size(0) > MAX_CL_TOKENS:
            perm        = torch.randperm(flat_states.size(0), device=flat_states.device)[:MAX_CL_TOKENS]
            flat_states = flat_states[perm]
            flat_ids    = flat_ids[perm]

        # --------------------------------------------------
        # Token → root → gate  (identical to MorphContrastiveTrainer)
        # --------------------------------------------------
        tokens = self.tokenizer.convert_ids_to_tokens(flat_ids.tolist())

        roots     = []
        gate_vals = []

        for tok in tokens:
            if tok is None or not tok.startswith("▁"):
                roots.append(None)
                gate_vals.append(0)
                continue

            word = tok[1:]
            if self.gate.is_reliable(word):
                analysis = (
                    self.gate._cache.get(word)
                    if self.gate._cache is not None
                    else None
                )
                root = analysis["root"] if analysis else word
                roots.append(root)
                gate_vals.append(1)
            else:
                roots.append(None)
                gate_vals.append(0)

        gate_tensor = torch.tensor(
            gate_vals,
            device=flat_states.device,
            dtype=torch.long,
        )

        valid_idx = gate_tensor == 1
        cl_states = flat_states[valid_idx]
        cl_roots  = [r for r, g in zip(roots, gate_vals) if g == 1]
        cl_gate   = gate_tensor[valid_idx]

        # --------------------------------------------------
        # Contrastive loss
        # --------------------------------------------------
        tau_t = compute_temperature(self.state.global_step)
        cl_loss = morphology_contrastive_loss(
            hidden_states=cl_states,
            roots=cl_roots,
            gate=cl_gate,
            temperature=tau_t,
        )

        # --------------------------------------------------
        # Total loss
        # --------------------------------------------------
        lambda_t = compute_lambda(self.state.global_step)
        loss = nmt_loss + lambda_t * cl_loss

        if return_outputs:
            return loss, (nmt_loss, outputs.logits)
        return loss
