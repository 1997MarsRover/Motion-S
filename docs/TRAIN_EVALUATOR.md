# Train Text-Motion Alignment Model (Evaluator)

This document describes the `eval/train_evaluator.py` script, which trains a **Text-Motion Alignment Model** used for computing R-Precision and Matching Score evaluation metrics.

---

## Overview

The Text-Motion Alignment Model learns a **shared embedding space** where semantically related text and motion pairs are close together, and unrelated pairs are far apart. This is essential for computing meaningful evaluation metrics.

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    TEXT-MOTION ALIGNMENT MODEL                               │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│   TEXT PATH:                                                                │
│   ┌──────────┐    ┌──────────────┐    ┌────────────────┐                   │
│   │ "HELLO   │───▶│ CLIP Encoder │───▶│ Text Projector │───▶ text_emb     │
│   │  YOU"    │    │  (frozen)    │    │ (bottleneck)   │     (512-d)      │
│   └──────────┘    └──────────────┘    └────────────────┘                   │
│                                                                             │
│   MOTION PATH:                                                              │
│   ┌──────────┐    ┌──────────────┐    ┌────────────────┐    ┌──────────┐  │
│   │ Motion   │───▶│ RVQ-VAE Enc  │───▶│ Temporal Pool  │───▶│ Motion   │──▶motion_emb
│   │ (T, 668) │    │  (frozen)    │    │ (masked mean)  │    │ Projector│   (512-d)
│   └──────────┘    └──────────────┘    └────────────────┘    └──────────┘  │
│                                                                             │
│   TRAINING: Contrastive Loss (InfoNCE or Margin-based)                      │
│   ├── Pull matching (text, motion) pairs CLOSE                              │
│   └── Push non-matching pairs FAR apart                                     │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Why Train an Evaluator?

The evaluation metrics **R-Precision** and **Matching Score** require mapping text and motion into a shared embedding space. Without a trained alignment model:

| Scenario | R-Precision Interpretation |
|----------|---------------------------|
| ✅ **With trained model** | Measures how well generated motion matches input text |
| ❌ **Without model** | Random baseline (~3%), meaningless metric |

The evaluator is **NOT** the generative model—it's a separate model used only for evaluation.

---

## Architecture

### Motion Encoder (RVQ-VAE Based)

The model reuses your pre-trained RVQ-VAE encoder:

```
Motion Input (B, T, 668)
        │
        ▼ permute to (B, 668, T)
┌───────────────────┐
│ RVQ-VAE Encoder   │ ◄── Frozen by default (--freeze_rvq)
│ (1D Conv layers)  │     Can be fine-tuned with --no_freeze_rvq
└───────────────────┘
        │
        ▼ (B, latent_dim, T/4)
┌───────────────────┐
│ Masked Mean Pool  │ ◄── Respects sequence lengths
└───────────────────┘
        │
        ▼ (B, latent_dim)
┌───────────────────────────────────────┐
│ Motion Projector (Deep Bottleneck)    │
│ Linear(latent→1024) → LN → LeakyReLU  │
│ → Dropout → Linear(1024→512) → LN     │
│ → LeakyReLU → Dropout → Linear(512→512)│
└───────────────────────────────────────┘
        │
        ▼ (B, 512)
    motion_emb
```

### Text Encoder (CLIP Based)

```
Text Input (list of B strings)
        │
        ▼
┌───────────────────┐
│ CLIP ViT-B/32     │ ◄── Always frozen
│ Text Encoder      │
└───────────────────┘
        │
        ▼ (B, 512)
┌───────────────────────────────────────┐
│ Text Projector (Deep Bottleneck)      │
│ Linear(512→1024) → LN → LeakyReLU     │
│ → Dropout → Linear(1024→512) → LN     │
│ → LeakyReLU → Dropout → Linear(512→512)│
└───────────────────────────────────────┘
        │
        ▼ (B, 512)
      text_emb
```

### Why Deep Bottleneck Projectors?

The projectors use a **3-layer bottleneck architecture** with dropout:

| Feature | Purpose |
|---------|---------|
| **LayerNorm** | Stabilizes training with contrastive losses |
| **LeakyReLU** | Allows gradient flow for negative values |
| **Dropout (0.1)** | Prevents reliance on "easy" neurons |
| **Bottleneck (1024→512→512)** | Improves discrimination between similar motions |

---

## Loss Functions

### InfoNCE Loss (Recommended)

**Use flag:** `--loss_type infonce` (default)

InfoNCE (CLIP-style) uses **all-batch negatives**, giving B × (B-1) negative pairs per batch:

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         InfoNCE LOSS                                         │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  For batch size B=64:                                                       │
│  ├── Positive pairs: 64 (diagonal of similarity matrix)                     │
│  └── Negative pairs: 64 × 63 = 4,032                                        │
│                                                                             │
│  Similarity Matrix (B × B):                                                 │
│                                                                             │
│       motion_0  motion_1  motion_2  ...  motion_63                          │
│  text_0   ✓        ✗        ✗      ...     ✗                               │
│  text_1   ✗        ✓        ✗      ...     ✗                               │
│  text_2   ✗        ✗        ✓      ...     ✗                               │
│    ...                                                                      │
│  text_63  ✗        ✗        ✗      ...     ✓                               │
│                                                                             │
│  Loss = 0.5 × (CE(text→motion) + CE(motion→text))                          │
│                                                                             │
│  Where:                                                                     │
│  • Embeddings are L2 normalized for cosine similarity                       │
│  • Temperature τ scales the softmax (default: 0.07)                         │
│  • Lower temperature = sharper distributions = harder task                   │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

**Advantages:**
- More discriminative (uses all possible negatives)
- Better for retrieval-based evaluation
- Standard in CLIP and modern alignment models

### Margin-based Loss (T2M-style)

**Use flag:** `--loss_type margin`

Margin-based loss (T2M-style) uses **shifted negatives**, giving only B negative pairs:

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                       MARGIN-BASED LOSS                                      │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  For batch size B=64:                                                       │
│  ├── Positive pairs: text[i] ↔ motion[i]                                    │
│  └── Negative pairs: text[i] ↔ motion[(i+shift) % B]                        │
│                                                                             │
│  Loss = L_pos + L_neg                                                       │
│                                                                             │
│  L_pos = mean(distance(text_i, motion_i)²)                                  │
│  L_neg = mean(max(0, margin - distance(text_i, motion_shifted_i))²)        │
│                                                                             │
│  Where:                                                                     │
│  • Uses raw Euclidean distance (no L2 normalization)                        │
│  • margin (default: 3.0) = minimum distance for negatives                   │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

**When to use:**
- For comparison with T2M-style baselines
- If InfoNCE doesn't converge well on your data

---


### Training Metrics

**InfoNCE mode:**

| Metric | Description |
|--------|-------------|
| `loss` | Symmetric InfoNCE loss |
| `acc` | Top-1 retrieval accuracy |
| `top5_acc` | Top-5 retrieval accuracy |
| `temperature` | Current temperature value |
| `pos_sim` | Mean similarity of positive pairs |
| `neg_sim` | Mean similarity of negative pairs |

**Margin mode:**

| Metric | Description |
|--------|-------------|
| `loss` | Total loss (pos + neg) |
| `loss_pos` | Loss on positive pairs |
| `loss_neg` | Loss on negative pairs |
| `pos_dist` | Mean distance of positive pairs |
| `neg_dist` | Mean distance of negative pairs |
| `acc` | Accuracy (pos_dist < neg_dist) |

### Expected Training Progress (InfoNCE)

| Epoch | Loss | Top-1 Acc | Top-5 Acc | Notes |
|-------|------|-----------|-----------|-------|
| 1 | ~4.0 | ~1-2% | ~5-10% | Random baseline |
| 10 | ~3.0 | ~10-15% | ~30-40% | Learning signal |
| 50 | ~2.0 | ~30-40% | ~60-70% | Good alignment |
| 100 | ~1.5 | ~45-55% | ~75-85% | Converged |

---

## Text Sources

The `--text_source` argument controls what text is used for training:

| Source | Description | Example |
|--------|-------------|---------|
| `sentence` | Full English sentence | "Hello, how are you today?" |
| `gloss` | Glossified sign language text | "HELLO HOW YOU TODAY" |
| `both` | Concatenated: "sentence [SEP] gloss" | "Hello, how are you? [SEP] HELLO HOW YOU" |
| `random` | Randomly choose sentence or gloss per sample | Varies per batch |

**Recommendation:** Use `both` or `gloss` for sign language models, as the gloss format matches generation input.

## Hyperparameter Recommendations

### InfoNCE Loss

| Parameter | Recommended | Range | Notes |
|-----------|-------------|-------|-------|
| `temperature` | 0.07 | 0.01-0.5 | Lower = harder task, more discriminative |
| `batch_size` | 64-128 | 32-256 | Larger = more negatives = better |
| `lr` | 2e-4 | 1e-4 to 5e-4 | AdamW with weight decay |
| `learnable_temp` | False | - | Can game the loss; use fixed temp |

### Margin Loss

| Parameter | Recommended | Range | Notes |
|-----------|-------------|-------|-------|
| `margin` | 3.0 | 1.0-5.0 | Distance threshold for negatives |
| `batch_size` | 64 | 32-128 | Less important than for InfoNCE |
| `lr` | 2e-4 | 1e-4 to 5e-4 | Standard range |

### Model Architecture

| Parameter | Recommended | Notes |
|-----------|-------------|-------|
| `hidden_dim` | 1024 | Following T2M convention |
| `bottleneck_dim` | 512 | Matches shared_dim |
| `shared_dim` | 512 | Standard CLIP embedding size |
| `dropout` | 0.1 | Prevents overfitting |
| `freeze_rvq` | True | Unless you have lots of data |

---


## References

1. **CLIP**: Radford et al., "Learning Transferable Visual Models From Natural Language Supervision" (2021)
2. **T2M**: Guo et al., "Generating Diverse and Natural 3D Human Motions from Text" (2022)
3. **InfoNCE**: Oord et al., "Representation Learning with Contrastive Predictive Coding" (2018)

---

