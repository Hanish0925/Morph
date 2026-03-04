"""
trainer.py

Custom Trainer with morphology-aware contrastive learning.
"""

import inspect

import torch
from transformers import Trainer

from model.losses import morphology_contrastive_loss
from model.root_sampler import RootGroupedSampler, build_root_index
from morphology.confidence_gate import MorphologyGate

# Transformers >= 4.46 renamed the 'tokenizer' parameter to 'processing_class'.
# Detect which name this version expects so training scripts can always pass
# tokenizer=... without caring about the transformers version.
_TRAINER_INIT_PARAMS = inspect.signature(Trainer.__init__).parameters
_TOKENIZER_PARAM = "tokenizer" if "tokenizer" in _TRAINER_INIT_PARAMS else "processing_class"


# --------------------------------------------------
# Schedules
# --------------------------------------------------
def compute_lambda(
    step: int,
    warmup_steps: int = 1000,
    lambda_max: float = 0.1,
):
    if step >= warmup_steps:
        return lambda_max
    return lambda_max * step / warmup_steps


def compute_temperature(
    step: int,
    warmup_steps: int = 1000,
    tau_start: float = 0.2,
    tau_end: float = 0.07,
) -> float:
    """
    Linear cool-down schedule for InfoNCE temperature τ.

    Early training (step=0):   τ = tau_start (0.20) — soft, low-variance gradients
    After warmup  (step≥1000): τ = tau_end   (0.07) — hard, discriminative clusters

    Mirrors the λ warm-up so both schedules finish at the same step,
    letting the contrastive loss ramp up in weight while simultaneously
    sharpening the similarity distribution.
    """
    if step >= warmup_steps:
        return tau_end
    progress = step / warmup_steps
    return tau_start - (tau_start - tau_end) * progress


# --------------------------------------------------
# Custom Trainer
# --------------------------------------------------
class MorphContrastiveTrainer(Trainer):
    def __init__(self, *args, lang="te", decoder_layer=7, **kwargs):
        # Stash the tokenizer before any remapping so we can always access
        # self.tokenizer internally, regardless of transformers version.
        _tok = kwargs.get("tokenizer") or kwargs.get("processing_class")

        # Remap 'tokenizer' → 'processing_class' when running on transformers >= 4.46
        if _TOKENIZER_PARAM != "tokenizer" and "tokenizer" in kwargs:
            kwargs[_TOKENIZER_PARAM] = kwargs.pop("tokenizer")
        super().__init__(*args, **kwargs)

        # Guarantee self.tokenizer is available for all internal methods
        # (newer transformers stores it as self.processing_class only)
        if not hasattr(self, "tokenizer") or self.tokenizer is None:
            self.tokenizer = _tok

        self.lang = lang
        self.gate = MorphologyGate(lang)
        self._device_verified = False
        self._root_index = None   # built once on first dataloader call
        # Decoder layer index for contrastive representations.
        # decoder_hidden_states[0] = embedding, [1..N] = transformer layers.
        # Research shows morphological information peaks at ~50-70% depth;
        # for NLLB-200's 12 decoder layers, layer 7 (58%) is the default.
        # Use -1 to revert to the final layer (original behaviour).
        self.decoder_layer = decoder_layer

    # --------------------------------------------------
    # Root-grouped sampling (W3 fix)
    # Overrides the default random sampler so each batch contains
    # examples that share Telugu roots → guaranteed positive pairs.
    # --------------------------------------------------
    def _get_train_sampler(self, dataset=None):
        # Transformers >= 4.46 passes the dataset as a positional arg;
        # older versions call this with no args and expect self.train_dataset.
        ds = dataset if dataset is not None else self.train_dataset
        if ds is None:
            return None
        if self._root_index is None:
            print("[MorphContrastiveTrainer] Building root index for grouped sampling...")
            self._root_index = build_root_index(
                ds, self.tokenizer, self.gate
            )
        return RootGroupedSampler(
            root_index=self._root_index,
            n_examples=len(ds),
            batch_size=self.args.per_device_train_batch_size,
            seed=self.args.seed,
        )

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        # --------------------------------------------------
        # One-time MPS device verification
        # --------------------------------------------------
        if not self._device_verified:
            param_dev = next(model.parameters()).device
            inp_dev   = inputs["labels"].device
            print(f"\n[DEVICE CHECK] model params → {param_dev} | "
                  f"input tensors → {inp_dev}\n")
            self._device_verified = True

        # --------------------------------------------------
        # Forward pass via model.forward() — correct for both mBART and NLLB.
        # Using the manual encoder→decoder split caused NLLB to fail because
        # encoder and decoder share embeddings; freezing the encoder also
        # froze decoder embeddings and lm_head, blocking all gradient flow.
        # output_hidden_states=True gives us decoder states for contrastive loss.
        # --------------------------------------------------
        outputs = model(
            input_ids=inputs.get("input_ids"),
            attention_mask=inputs.get("attention_mask"),
            labels=inputs.get("labels"),
            output_hidden_states=True,
        )

        nmt_loss      = outputs.loss
        # Intermediate decoder layer hidden states: (B, T, D).
        # Morphological structure is richer at mid-depth than at the final layer,
        # which is dominated by vocabulary-prediction signal.
        decoder_states = outputs.decoder_hidden_states[self.decoder_layer]

        # --------------------------------------------------
        # Extract decoder hidden states for contrastive loss
        # --------------------------------------------------
        tgt_ids = inputs["labels"]

        B, T, D = decoder_states.shape
        flat_states = decoder_states.reshape(B * T, D)
        flat_ids    = tgt_ids.reshape(B * T)

        # Ignore padding and label-ignore index (-100)
        pad_id = self.tokenizer.pad_token_id
        mask   = (flat_ids != pad_id) & (flat_ids != -100)

        flat_states = flat_states[mask]
        flat_ids    = flat_ids[mask]

        # Cap tokens fed into the Python gate loop to bound per-step overhead.
        # With B=16, T=96 there can be ~700+ non-pad tokens; capping at 256
        # keeps convert_ids_to_tokens + dict lookups O(256) every step.
        # InfoNCE is unbiased when subsampled from the gated token pool.
        MAX_CL_TOKENS = 256
        if flat_states.size(0) > MAX_CL_TOKENS:
            perm        = torch.randperm(flat_states.size(0), device=flat_states.device)[:MAX_CL_TOKENS]
            flat_states = flat_states[perm]
            flat_ids    = flat_ids[perm]

        # --------------------------------------------------
        # Token → root → gate
        # --------------------------------------------------
        tokens = self.tokenizer.convert_ids_to_tokens(flat_ids.tolist())

        roots     = []
        gate_vals = []

        for tok in tokens:
            if not tok.startswith("▁"):
                roots.append(None)
                gate_vals.append(0)
                continue

            word = tok[1:]
            if self.gate.is_reliable(word):
                # Group positive pairs by LEMMA ROOT, not surface form.
                # Different inflections of the same verb/noun (e.g., పుస్తకం /
                # పుస్తకాలు) share a root and must be treated as positives.
                # Using the surface form as the key only pairs identical tokens.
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

    # --------------------------------------------------
    # MPS memory: flush the Metal command buffer and
    # release cached allocations after every step so
    # per-step memory doesn't accumulate.
    # --------------------------------------------------
    def training_step(self, model, inputs, *args, **kwargs):
        with torch.autocast(
            device_type="mps",
            dtype=torch.bfloat16,
            enabled=torch.backends.mps.is_available(),
        ):
            loss = super().training_step(model, inputs, *args, **kwargs)
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        return loss
