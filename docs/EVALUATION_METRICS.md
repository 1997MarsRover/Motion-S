# Evaluation Metrics for Text-to-Motion Generation

This document describes the evaluation metrics used to assess text-to-motion generation quality in this competition. The evaluation framework is based on the **MoMask** approach, which is the industry standard for motion generation benchmarking.

---

## Table of Contents

1. [Overview](#overview)
2. [Metrics Summary](#metrics-summary)
3. [Detailed Metric Explanations](#detailed-metric-explanations)
   - [FID (Fréchet Inception Distance)](#fid-fréchet-inception-distance)
   - [Diversity](#diversity)
   - [R-Precision](#r-precision)
   - [Matching Score](#matching-score)
   - [Multimodality](#multimodality)
4. [Evaluation Pipeline](#evaluation-pipeline)
5. [Text-Motion Alignment Model](#text-motion-alignment-model)
6. [Scoring Formula for Competition](#scoring-formula-for-competition)
7. [Best Practices for Competitors](#best-practices-for-competitors)

---

## Overview

Evaluating generative models for motion is challenging because we need to assess:

| Aspect | Question | Metric |
|--------|----------|--------|
| **Realism** | Does the motion look natural? | FID |
| **Diversity** | Are generated motions varied? | Diversity |
| **Text-Motion Alignment** | Does the motion match the text? | R-Precision, Matching Score |
| **Creativity** | Can the model generate different motions for the same text? | Multimodality |

All metrics are computed in a **learned feature space** rather than raw motion coordinates, making them more semantically meaningful.

---

## Metrics Summary

| Metric | Direction | What It Measures |
|--------|-----------|------------------|
| **FID** | ↓ Lower is better | Distribution similarity between generated and real motions |
| **Diversity** | ↑ Higher is better | Variance across all generated motions |
| **R-Precision (Top-1/2/3)** | ↑ Higher is better | Text-motion retrieval accuracy |
| **Matching Score** | ↓ Lower is better | Distance between paired text and motion |
| **Multimodality** | ↑ Higher is better | Variance of motions generated from the same text |

---

## Detailed Metric Explanations

### FID (Fréchet Inception Distance)

**What it measures:** How similar the distribution of generated motions is to real motions.

**How it works:**
1. Extract features from both generated and real motions using a motion encoder
2. Fit Gaussian distributions to both feature sets (compute mean μ and covariance Σ)
3. Compute the Fréchet distance between the two Gaussians:

```
FID = ||μ_gen - μ_real||² + Tr(Σ_gen + Σ_real - 2(Σ_gen · Σ_real)^(1/2))
```

**Interpretation:**
- **FID = 0**: Generated and real distributions are identical
- **FID < 10**: Excellent quality
- **FID 10-50**: Good quality
- **FID > 100**: Poor quality (generated motions don't look real)

**Robustness features in our implementation:**
- Tikhonov regularization to handle singular covariance matrices
- Automatic handling of edge cases (empty arrays, NaN values)
- Works with small sample sizes

---

### Diversity

**What it measures:** How varied the generated motions are across different text prompts.

**How it works:**
1. Extract features from all generated motions
2. Randomly sample pairs of motions (default: 300 pairs)
3. Compute average pairwise Euclidean distance:

```
Diversity = (1/N) Σ ||f_i - f_j||₂
```

where `f_i` and `f_j` are feature vectors of randomly sampled motion pairs.

**Interpretation:**
- **Low diversity**: Model produces repetitive, similar motions (mode collapse)
- **High diversity**: Model generates varied, interesting motions
- Should be comparable to the diversity of real motions in the dataset

**Why it matters for sign language:**
Sign language has natural variation in how signs are performed. A good model should capture this variation.

---

### R-Precision

**What it measures:** How well the model generates motions that match the input text.

**How it works:**
1. For each generated motion, create a pool of candidate texts (1 correct + 31 random)
2. Rank texts by distance to the motion in a shared embedding space
3. Check if the correct text appears in the top-k results

```
R-Precision@k = (1/N) Σ 𝟙[correct_text ∈ top_k(motion_i)]
```

**We report three values:**
- **Top-1**: Correct text is the closest match
- **Top-2**: Correct text is in top 2
- **Top-3**: Correct text is in top 3

**Interpretation:**
- **Random baseline**: ~3% (1/32)
- **Top-1 > 40%**: Good text-motion alignment
- **Top-1 > 60%**: Excellent alignment

**Critical requirement:** This metric requires a trained text-motion alignment model (see [Text-Motion Alignment Model](#text-motion-alignment-model)).

---

### Matching Score

**What it measures:** The direct distance between paired text and motion embeddings.

**How it works:**
1. Encode text and motion into a shared embedding space
2. Compute Euclidean distance between each (text, motion) pair
3. Average across all pairs:

```
Matching Score = (1/N) Σ ||text_emb_i - motion_emb_i||₂
```

**Interpretation:**
- **Lower is better**: Generated motion is semantically close to input text
- Unlike R-Precision (ranking-based), this measures absolute distance

**Relationship to R-Precision:**
- R-Precision: "Is the correct text the best match?" (relative ranking)
- Matching Score: "How close is the text-motion pair?" (absolute distance)

---

### Multimodality

**What it measures:** How varied the motions are when generated from the **same** text prompt.

**How it works:**
1. Generate multiple motions (e.g., 10) for each text prompt
2. Compute pairwise distances within each text group
3. Average across all groups:

```
Multimodality = (1/T) Σ_t (1/M) Σ_{i,j} ||f_t,i - f_t,j||₂
```

where `T` is the number of texts and `M` is the number of motion pairs per text.

**Interpretation:**
- **High multimodality**: Model can generate diverse valid motions for the same text
- **Low multimodality**: Model always produces the same motion for a given text

**Why it matters:**
A sentence like "Hello, how are you?" can be signed in many valid ways. A good model should capture this natural variation.

---

## Evaluation Pipeline

The evaluation pipeline (`eval_wrapper.py`) follows this workflow:

```
┌─────────────────────────────────────────────────────────────┐
│                    EVALUATION PIPELINE                       │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  1. FEATURE EXTRACTION                                      │
│     ┌──────────────┐    ┌────────────────┐                 │
│     │ Generated    │───▶│ Motion Encoder │───▶ gen_features│
│     │ Motions      │    │ (GRU-based)    │                 │
│     └──────────────┘    └────────────────┘                 │
│                                                             │
│     ┌──────────────┐    ┌────────────────┐                 │
│     │ Real         │───▶│ Motion Encoder │───▶ real_features│
│     │ Motions      │    │ (GRU-based)    │                 │
│     └──────────────┘    └────────────────┘                 │
│                                                             │
│  2. COMPUTE FID & DIVERSITY                                 │
│     gen_features + real_features ───▶ FID                  │
│     gen_features ───▶ Diversity                            │
│                                                             │
│  3. TEXT-MOTION ALIGNMENT (requires trained model)         │
│     ┌──────────────┐    ┌────────────────┐                 │
│     │ Text         │───▶│ CLIP +         │───▶ text_emb    │
│     │ Prompts      │    │ Projector      │                 │
│     └──────────────┘    └────────────────┘                 │
│                                                             │
│     ┌──────────────┐    ┌────────────────┐                 │
│     │ Generated    │───▶│ Alignment      │───▶ motion_emb  │
│     │ Motions      │    │ Encoder        │                 │
│     └──────────────┘    └────────────────┘                 │
│                                                             │
│  4. COMPUTE R-PRECISION & MATCHING SCORE                   │
│     text_emb + motion_emb ───▶ R-Precision (Top-1/2/3)     │
│     text_emb + motion_emb ───▶ Matching Score              │
│                                                             │
│  5. (Optional) COMPUTE MULTIMODALITY                       │
│     Multiple motions per text ───▶ Multimodality           │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

### Usage Example

```python
from transformer.eval_wrapper import EvaluationWrapper

# Initialize evaluator
evaluator = EvaluationWrapper(
    motion_dim=668,      # Sign language motion dimension
    feature_dim=512,     # Feature extraction dimension
    shared_dim=512,      # Shared embedding dimension
    device='cuda'
)

# CRITICAL: Load trained alignment model for meaningful R-Precision/Matching
evaluator.load_alignment_model("models/text_motion_align_best.pth")

# Evaluate
metrics = evaluator.evaluate(
    generated_motions=gen_motions,    # (N, T, 668) generated motions
    real_motions=real_motions,        # (M, T, 668) real motions
    texts=text_prompts,               # List of N text prompts
    gen_lengths=gen_lengths,          # (N,) sequence lengths
    real_lengths=real_lengths         # (M,) sequence lengths
)

print(metrics)
# FID: 12.34 ↓ | Diversity: 8.56 ↑ | R-Precision: 0.45/0.62/0.71 ↑ | Matching: 2.34 ↓
```

---

## Text-Motion Alignment Model

### Why It's Required

R-Precision and Matching Score require mapping text and motion to a **shared embedding space** where semantic similarity can be measured. Without a trained alignment model, these metrics are **meaningless**.

### Architecture

```
┌─────────────────────────────────────────────────────────────┐
│           TEXT-MOTION ALIGNMENT MODEL                        │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  TEXT PATH:                                                 │
│  ┌──────────┐    ┌──────────┐    ┌───────────┐             │
│  │ Text     │───▶│ CLIP     │───▶│ Text      │───▶ text_emb│
│  │ "Hello"  │    │ (frozen) │    │ Projector │    (512-d)  │
│  └──────────┘    └──────────┘    └───────────┘             │
│                                                             │
│  MOTION PATH:                                               │
│  ┌──────────┐    ┌───────────┐    ┌───────────┐            │
│  │ Motion   │───▶│ Input     │───▶│ BiGRU     │───▶ motion_│
│  │ (T, 668) │    │ Projection│    │ Encoder   │    emb     │
│  └──────────┘    └───────────┘    └───────────┘    (512-d) │
│                                                             │
│  TRAINING:                                                  │
│  InfoNCE Contrastive Loss                                   │
│  - Pull matching (text, motion) pairs CLOSE                 │
│  - Push non-matching pairs FAR apart                        │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

### Training the Alignment Model

```bash
python transformer/train_text_motion_align.py \
    --motion_dir data/motion-s_feats \
    --metadata_dir dataset \
    --epochs 100 \
    --batch_size 64 \
    --shared_dim 512
```

### Contrastive Learning Loss

The model uses **InfoNCE loss** (same as CLIP):

```
L = -log(exp(sim(t_i, m_i) / τ) / Σ_j exp(sim(t_i, m_j) / τ))
```

Where:
- `t_i` = text embedding for sample i
- `m_i` = motion embedding for sample i (correct match)
- `m_j` = motion embeddings for all samples (including negatives)
- `τ` = temperature parameter (learnable, initialized to 0.07)

---

## Scoring Formula for Competition

### Primary Scoring

Competitors will be ranked using a **weighted composite score**:

```
Score = w₁ × FID_norm + w₂ × Diversity_norm + w₃ × R_Precision_norm + w₄ × Matching_norm
```

**Proposed weights (subject to adjustment):**

| Metric | Weight | Rationale |
|--------|--------|-----------|
| FID | 25% | Motion quality/realism |
| R-Precision (Top-3) | 35% | Text-motion alignment (most important) |
| Matching Score | 25% | Semantic accuracy |
| Diversity | 15% | Variation in outputs |

### Normalization

Each metric is normalized to [0, 1] using the formula:

```python
# For metrics where lower is better (FID, Matching):
normalized = (max_value - value) / (max_value - min_value)

# For metrics where higher is better (R-Precision, Diversity):
normalized = (value - min_value) / (max_value - min_value)
```

Min/max values are determined from:
1. Baseline model performance
2. Ground truth reconstruction performance
3. Random baseline performance

### Tie-Breaking

In case of tied composite scores:
1. **R-Precision Top-1** (most discriminative)
2. **FID** (quality measure)
3. **Submission time** (earlier submission wins)

### Statistical Confidence

Final rankings use **20 repetitions** with 95% confidence intervals:

```python
from transformer.eval_wrapper import evaluate_with_repetitions

mean_metrics, confidence_intervals = evaluate_with_repetitions(
    evaluator, model, vq_model, dataloader,
    mean, std,
    num_repetitions=20,
    num_samples=1000
)
```

---

## Best Practices for Competitors

### 1. Optimize for R-Precision First

R-Precision has the highest weight and is the most meaningful metric for text-to-motion generation. Focus on:
- Strong text conditioning in your model
- Classifier-free guidance during generation
- Good text encoder (CLIP-based recommended)

### 2. Don't Sacrifice Diversity for Quality

A model with excellent FID but low diversity (mode collapse) will score poorly. Ensure:
- Proper temperature sampling
- Diverse training data
- Not over-fitting to common motions

### 3. Validate Locally Before Submission

Run the full evaluation locally:

```python
# Quick validation (100 samples)
metrics = evaluator.evaluate(gen_motions, real_motions, texts, ...)

# Full validation (1000 samples, 20 reps) - takes ~1 hour
mean_metrics, ci = evaluate_with_repetitions(
    evaluator, model, vq_model, dataloader,
    mean, std,
    num_repetitions=20,
    num_samples=1000
)
```

### 4. Common Pitfalls to Avoid

| Pitfall | Symptom | Solution |
|---------|---------|----------|
| Mode collapse | High FID, Low Diversity | Add diversity loss, increase temperature |
| Ignoring text | Low R-Precision | Stronger text conditioning, guidance |
| Overfitting | Good train, poor test | Data augmentation, regularization |
| Length mismatch | Artifacts at boundaries | Proper length handling, padding |

### 5. Suggested Hyperparameters

Based on MoMask and similar works:

| Parameter | Recommended Value |
|-----------|-------------------|
| Classifier-free guidance scale | 4.0 - 7.0 |
| Sampling temperature | 0.9 - 1.0 |
| Number of demasking steps | 10 - 18 |
| Batch size for evaluation | 32 - 64 |

---

## Implementation Details

### Robustness Features

Our metric implementations handle edge cases gracefully:

```python
# From evaluation_metrics.py

# 1. Singular covariance matrices
sigma = sigma + np.eye(dim_feat) * eps  # Tikhonov regularization

# 2. Empty arrays
if arr.size == 0:
    return default_value

# 3. Division by zero
lengths = np.maximum(lengths, 1)

# 4. Negative values under sqrt
squared_dists = np.maximum(squared_dists, eps)

# 5. Too few samples
if num_samples < MIN_SAMPLES_FOR_COV:
    sigma = np.eye(dim_feat) * eps
```

### Feature Extraction Architecture

**Motion Encoder (for FID/Diversity):**
- Bidirectional GRU (2 layers, 512 hidden)
- Handles variable-length sequences via packing
- Output: 512-dimensional features

**Text-Motion Encoder (for R-Precision/Matching):**
- CLIP ViT-B/32 for text (frozen)
- Learnable projection to shared space
- Contrastive training with InfoNCE

---

## References

1. **MoMask**: Guo et al., "MoMask: Generative Masked Modeling of 3D Human Motions" (2023)
2. **T2M-GPT**: Zhang et al., "T2M-GPT: Generating Human Motion from Textual Descriptions with Discrete Representations" (2023)
3. **CLIP**: Radford et al., "Learning Transferable Visual Models From Natural Language Supervision" (2021)
4. **FID**: Heusel et al., "GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium" (2017)

---

## Questions?

For questions about evaluation metrics or scoring, please open an issue in the competition repository or ask in the discussion forum.

**Good luck to all competitors! 🏆**

