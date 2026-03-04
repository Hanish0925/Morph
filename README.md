<div align="center">

# Morphology-Aware NMT for English → Telugu

**Contrastive learning meets morphological structure for low-resource neural machine translation**

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.6-EE4C2C?logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/Transformers-5.2.0-FFD21E?logo=huggingface&logoColor=black)
![PEFT](https://img.shields.io/badge/PEFT-0.18-FF6F00)
![Stanza](https://img.shields.io/badge/Stanza-NLP-00897B)
![Apple Silicon](https://img.shields.io/badge/Apple_Silicon-MPS-000000?logo=apple&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

</div>

---

## Overview

This project augments standard NMT training with an **InfoNCE contrastive loss** that clusters decoder hidden-state representations of tokens sharing the same morphological root. A **confidence gate** filters unreliable analyses, and a **root-grouped batch sampler** guarantees positive pairs every training step.

Telugu is an agglutinative Dravidian language where one root spawns dozens of surface forms through suffixation — standard cross-entropy treats these as unrelated vocabulary items. Our approach directly addresses this by regularizing the model's internal representations.

### Results

| Model | BLEU | chrF | vs. Baseline |
|:------|:----:|:----:|:-------------|
| mBART zero-shot | 2.55 | 19.65 | — |
| mBART v1 (full FT) | 3.93 | 27.31 | +1.38 / +7.66 |
| mBART v2 (partial freeze) | 4.08 | 27.74 | +1.53 / +8.09 |
| NLLB zero-shot | 8.25 | 39.10 | — |
| **NLLB fine-tuned** | **9.89** | **40.99** | **+1.64 / +1.89** |
| Gemma 2B (LoRA) | 4.75 | 27.76 | — |

> Test set: 3,750 held-out EN→TE pairs from [Samanantar](https://ai4bharat.iitm.ac.in/samanantar/)

---

## Architecture

### System Overview

```mermaid
graph TB
    subgraph Data["📂 Data Pipeline"]
        D1["Samanantar Corpus<br/>30K EN–TE pairs"] --> D2["train / val / test<br/>JSONL splits"]
    end

    subgraph Morph["🔬 Morphology Pipeline"]
        M1["Stanza Analyzer<br/>POS + Lemmatization"] --> M2["Precomputed Cache<br/>morph_cache_te.json"]
        M2 --> M3["Root Frequency Table<br/>42,788 unique roots"]
        M3 --> M4["Confidence Gate m(w)<br/>NOUN/VERB + freq ≥ 3"]
    end

    subgraph Training["⚙️ Training Loop"]
        T1["Root-Grouped<br/>Batch Sampler"] --> T2["Forward Pass<br/>output_hidden_states=True"]
        T2 --> T3["Extract decoder<br/>hidden states at layer ℓ*"]
        T3 --> T4["Gate Loop<br/>filter ▁-tokens via m(w)"]
        T4 --> T5["InfoNCE Loss<br/>group by root"]
        T5 --> T6["L = L_NMT + λ(t) · L_CL"]
    end

    subgraph Models["🧠 Model Backends"]
        B1["NLLB-200<br/>Encoder-Decoder<br/>600M params"]
        B2["mBART-50<br/>Encoder-Decoder<br/>610M params"]
        B3["Gemma 2 2B<br/>Decoder-Only<br/>LoRA · 20.8M trained"]
    end

    D2 --> T1
    D2 --> M1
    M4 --> T4
    B1 --> T2
    B2 --> T2
    B3 --> T2
    T6 --> E1["Evaluation<br/>BLEU · chrF"]

    style Data fill:#e3f2fd,stroke:#1565c0
    style Morph fill:#e8f5e9,stroke:#2e7d32
    style Training fill:#fff3e0,stroke:#e65100
    style Models fill:#f3e5f5,stroke:#6a1b9a
```

### Training Flow (Per Step)

```mermaid
flowchart LR
    A["Batch<br/>(root-grouped)"] --> B["Forward Pass"]
    B --> C["L_NMT<br/>(cross-entropy)"]
    B --> D["Hidden States<br/>layer 7 or 13"]
    D --> E["Flatten &<br/>Subsample 256"]
    E --> F{"Token starts<br/>with ▁ ?"}
    F -- Yes --> G{"m(w) = 1 ?<br/>gate check"}
    F -- No --> X["skip"]
    G -- Yes --> H["Add to<br/>CL set"]
    G -- No --> X
    H --> I["InfoNCE Loss<br/>L_CL"]
    C --> J["L = L_NMT + λ(t) · L_CL"]
    I --> J

    style A fill:#e1f5fe
    style J fill:#fff9c4,stroke:#f57f17
    style H fill:#c8e6c9
    style X fill:#ffcdd2
```

### Morphology Gate Pipeline

```mermaid
flowchart TD
    W["Telugu BPE Token<br/>e.g. ▁చదువుకున్న"] --> S1["Strip ▁ prefix<br/>→ చదువుకున్న"]
    S1 --> S2["Cache Lookup<br/>morph_cache_te.json"]
    S2 --> S3{"Analysis<br/>found?"}
    S3 -- No --> OUT0["gate = 0 ✗"]
    S3 -- Yes --> S4{"POS ∈<br/>{NOUN, VERB}?"}
    S4 -- No --> OUT0
    S4 -- Yes --> S5["Extract root<br/>→ చద్వు"]
    S5 --> S6{"freq(root)<br/>≥ 3 ?"}
    S6 -- No --> OUT0
    S6 -- Yes --> OUT1["gate = 1 ✓<br/>root = చద్వు"]

    style W fill:#e8eaf6,stroke:#283593
    style OUT1 fill:#c8e6c9,stroke:#2e7d32
    style OUT0 fill:#ffcdd2,stroke:#c62828
```

### InfoNCE Contrastive Loss

```mermaid
flowchart LR
    subgraph Batch["Gated Tokens in Batch"]
        T1["h₁ · root=A"]
        T2["h₂ · root=A"]
        T3["h₃ · root=B"]
        T4["h₄ · root=A"]
        T5["h₅ · root=B"]
    end

    T1 -.->|"positive pair"| T2
    T1 -.->|"positive pair"| T4
    T2 -.->|"positive pair"| T4
    T3 -.->|"positive pair"| T5

    T1 -->|"negative"| T3
    T1 -->|"negative"| T5

    Batch --> SIM["Cosine Similarity<br/>Matrix (N×N)"]
    SIM --> LOSS["L_CL = mean_i [ log Σ_neg − log Σ_pos ] / τ"]

    style Batch fill:#f3e5f5,stroke:#6a1b9a
    style SIM fill:#fff3e0
    style LOSS fill:#fff9c4,stroke:#f57f17
```

### Training Schedules

```mermaid
xychart-beta
    title "λ and τ Schedules over Training"
    x-axis "Training Step" [0, 200, 400, 600, 800, 1000, 1200]
    y-axis "Value" 0 --> 0.25
    line "τ (temperature)" [0.20, 0.174, 0.148, 0.122, 0.096, 0.07, 0.07]
    line "λ (CL weight)" [0.0, 0.02, 0.04, 0.06, 0.08, 0.1, 0.1]
```

### Encoder-Decoder vs Decoder-Only

```mermaid
graph LR
    subgraph ED["Encoder-Decoder (NLLB / mBART)"]
        E_IN["English tokens"] --> ENC["Encoder<br/>12 layers"]
        ENC --> DEC["Decoder<br/>12 layers"]
        DEC --> ED_OUT["Telugu tokens"]
        DEC -.-> ED_HS["decoder_hidden_states[7]<br/>→ contrastive loss"]
    end

    subgraph DO["Decoder-Only (Gemma 2B)"]
        D_IN["[BOS] Translate to Telugu:\nEnglish\n Telugu [EOS]"] --> GEM["Gemma Decoder<br/>26 layers<br/>LoRA adapters"]
        GEM --> DO_OUT["Next token prediction"]
        GEM -.-> DO_HS["hidden_states[13]<br/>→ contrastive loss<br/>(target positions only)"]
    end

    style ED fill:#e3f2fd,stroke:#1565c0
    style DO fill:#fce4ec,stroke:#c62828
    style ED_HS fill:#c8e6c9,stroke:#2e7d32
    style DO_HS fill:#c8e6c9,stroke:#2e7d32
```

---

## Project Structure

```
Morph/
├── model/
│   ├── trainer.py              # MorphContrastiveTrainer (encoder-decoder)
│   ├── causal_trainer.py       # CausalMorphContrastiveTrainer (decoder-only)
│   ├── losses.py               # InfoNCE contrastive loss (vectorised)
│   └── root_sampler.py         # RootGroupedSampler + build_root_index
│
├── morphology/
│   ├── analyzer.py             # Stanza-based MorphAnalyzer
│   ├── confidence_gate.py      # Binary gate m(w), K=3 threshold
│   ├── precompute_morph_cache.py  # Offline cache builder
│   ├── morph_cache_te.json     # 532 entries, 316 reliable
│   └── root_freq_te.json       # 42,788 unique Telugu roots
│
├── training/
│   ├── train_nllb.py           # NLLB-200 fine-tuning
│   ├── train_gemma.py          # Gemma 2B LoRA fine-tuning
│   ├── train_mbart.py          # mBART fine-tuning
│   └── evaluate.py             # BLEU + chrF evaluation
│
├── data/data/splits/
│   ├── train_en_te.jsonl       # 30,000 sentence pairs
│   ├── val_en_te.jsonl         # 3,750 pairs
│   └── test_en_te.jsonl        # 3,750 pairs
│
├── notebooks/
│   ├── test_translation_nllb.ipynb
│   ├── test_translation_gemma.ipynb
│   └── test_morphology_analyzer.ipynb
│
├── outputs/                    # Trained model checkpoints
│   ├── nllb_te_morph/final_model/
│   ├── mbart_te_morph/final_model/
│   └── gemma_te_morph/final_model/
│
└── results/                    # Evaluation results JSON
```

---

## Mathematical Formulation

### Training Objective

$$\mathcal{L}_{\text{total}}(t) = \mathcal{L}_{\text{NMT}} + \lambda(t) \cdot \mathcal{L}_{\text{CL}}$$

### InfoNCE Contrastive Loss

$$\mathcal{L}_{\text{CL}} = - \frac{1}{|S|} \sum_{i \in S} \log \frac{\sum_{j \in P(i)} \exp(\text{sim}(i,j) / \tau)}{\sum_{k \neq i} \exp(\text{sim}(i,k) / \tau)}$$

Where:
- $\text{sim}(i,j) = \tilde{h}_i \cdot \tilde{h}_j$ (cosine similarity after L2 normalisation)
- $P(i) = \{j : \text{root}(j) = \text{root}(i),\; j \neq i\}$ (positive pairs — same root)
- $S = \{i : |P(i)| \geq 1\}$ (tokens with at least one positive counterpart)

### Confidence Gate

$$m(w) = \begin{cases} 1 & \text{if } \text{POS}(w) \in \{\text{NOUN}, \text{VERB}\} \;\wedge\; \text{freq}(\text{root}(w)) \geq 3 \\ 0 & \text{otherwise} \end{cases}$$

### Schedules

$$\lambda(t) = \lambda_{\max} \cdot \min\!\left(\frac{t}{T_{\text{warm}}},\; 1\right) \quad \text{where } \lambda_{\max} = 0.1,\; T_{\text{warm}} = 1000$$

$$\tau(t) = \tau_{\text{start}} - (\tau_{\text{start}} - \tau_{\text{end}}) \cdot \min\!\left(\frac{t}{T_{\text{warm}}},\; 1\right) \quad \text{where } \tau_{\text{start}} = 0.20,\; \tau_{\text{end}} = 0.07$$

---

## Model Configurations

| | NLLB-200 | mBART v1 | mBART v2 | Gemma 2B |
|:--|:---------|:---------|:---------|:---------|
| **Base** | distilled-600M | large-50-mmt | large-50-mmt | gemma-2-2b |
| **Params** | 600M | 610M | 610M | 2.6B (20.8M trained) |
| **Type** | Encoder-Decoder | Encoder-Decoder | Encoder-Decoder | Decoder-Only |
| **Fine-tuning** | Full | Full | Partial freeze | LoRA r=16, α=32 |
| **Epochs** | 2 | 2 | 2 | 1 |
| **Eff. Batch** | 32 | 32 | 32 | 32 |
| **LR** | 2e-5 | 2e-5 | 5e-6 | 2e-4 |
| **Optimizer** | AdamW | AdamW | AdamW | AdamW |
| **CL Layer** | decoder[7] (58%) | decoder[7] (58%) | decoder[7] (58%) | hidden[13] (50%) |
| **Precision** | bf16 | bf16 | bf16 | bf16 |
| **Device** | Apple MPS | Apple MPS | Apple MPS | Apple MPS |

---

## Quick Start

### 1. Environment Setup

```bash
conda create -n morph_nmt python=3.10 -y
conda activate morph_nmt

pip install torch transformers==5.2.0 datasets peft stanza sacrebleu
```

### 2. Precompute Morphology Cache

```bash
# One-time: ~10 min (runs Stanza on all training sentences)
python -m morphology.precompute_morph_cache --lang te

# For Gemma tokenizer (different BPE splits):
python -m morphology.precompute_morph_cache --lang te --model google/gemma-2-2b
```

### 3. Train

```bash
# NLLB-200 (encoder-decoder, full fine-tune)
python -m training.train_nllb

# Gemma 2B (decoder-only, LoRA)
python -m training.train_gemma

# mBART (encoder-decoder)
python -m training.train_mbart
```

### 4. Evaluate

```bash
# NLLB with baseline comparison
python -m training.evaluate --model nllb

# NLLB without baseline (faster)
python -m training.evaluate --model nllb --no-baseline

# mBART
python -m training.evaluate --model mbart

# Custom checkpoint
python -m training.evaluate --checkpoint outputs/nllb_te_morph/final_model
```

---

## Sample Translations

| English | NLLB (ours) | mBART v2 (ours) |
|:--------|:------------|:-----------------|
| The sun rises in the east. | సూర్యుడు తూర్పు వైపున లేచి ఉంటాడు. | — |
| Lending rates fall. | రుణాల రేట్లు తగ్గుతున్నాయి. | లెండింగ్ రేటుల ఫాలియం. |
| The students who studied hard passed the examination. | కష్టపడి చదువుకున్న విద్యార్థులు పరీక్షల్లో ఉత్తీర్ణత సాధించారు. | — |
| He resigned from the party and joined the opposition. | పార్టీ నుంచి రాజీనామా చేసి ప్రతిపక్షంలో చేరారు. | — |

---

## Key Design Decisions

| Decision | Choice | Rationale |
|:---------|:-------|:----------|
| Decoder layer for CL | ~50–60% depth | Morphological features peak mid-network, not at output layer |
| Temperature τ | 0.20 → 0.07 | Start soft (explore), end sharp (discriminative clusters) |
| Lambda λ | 0.0 → 0.1 | Gradual contrastive ramp prevents NMT disruption |
| Gate threshold K | 3 | Filters noisy low-frequency roots while keeping valid morphology |
| Token subsampling | 256 max | Caps Python gate-loop overhead per step |
| Root-grouped sampling | Largest-first grouping | Guarantees positive pairs exist in every batch |
| ▁ prefix check | SentencePiece convention | Identifies word-initial tokens (word boundaries) |

---

## Data

**Source:** [ai4bharat/samanantar](https://ai4bharat.iitm.ac.in/samanantar/) — EN↔Indic parallel corpus

| Split | Sentences | Domain |
|:------|:----------|:-------|
| Train | 30,000 | News, administrative, legal |
| Val | 3,750 | Same distribution |
| Test | 3,750 | Held-out |

**Format:** JSONL with `src` (English) and `tgt` (Telugu) fields

```json
{"src": "The government announced a new policy.", "tgt": "ప్రభుత్వం కొత్త విధానాన్ని ప్రకటించింది."}
```

---

## Morphology Stats

| Metric | Value |
|:-------|:------|
| Unique ▁-prefixed word types | 532 |
| Reliable (gate=1) entries | 316 (59.4%) |
| Unique Telugu roots | 42,788 |
| POS filter | NOUN, VERB only |
| Min root frequency K | 3 |

---

## References

1. Vaswani et al. (2017). *Attention is All You Need*. NeurIPS.
2. Costa-jussà et al. (2022). *No Language Left Behind*. arXiv.
3. Liu et al. (2020). *mBART: Multilingual Denoising Pre-training*. TACL.
4. Oord et al. (2018). *Representation Learning with Contrastive Predictive Coding*. arXiv.
5. Qi et al. (2020). *Stanza: A Python NLP Toolkit*. ACL.
6. Hu et al. (2022). *LoRA: Low-Rank Adaptation*. ICLR.
7. Ramesh et al. (2022). *Samanantar: Parallel Corpora for 11 Indic Languages*. TACL.
8. Kudo & Richardson (2018). *SentencePiece*. EMNLP.

---

<div align="center">

Built with morphological awareness on Apple Silicon

</div>
