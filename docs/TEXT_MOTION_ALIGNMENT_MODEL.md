# Text-Motion Alignment Model Card

## Model Overview

**Model Name:** Motion-S Text-Motion Alignment Model  
**File:** `models/text_motion_align_best.pth`  
**Run Name:** `align_infonce_both_20260122_125535`  
**Run ID:** `dl7gjnrh`  
**W&B Path:** `signvrse-/Motion-S Evaluator/dl7gjnrh`  
**Purpose:** Evaluation metric computation (R-Precision, Matching Score)

A contrastive learning model that maps text and motion into a **shared embedding space** for semantic similarity measurement. This model is **not** a generative model—it's used exclusively for evaluation of text-to-motion generation quality.

---

## Training Run Details

### Run Information

| Field | Value |
|-------|-------|
| **Author** | anthony-signvrse |
| **Start Time** | January 22nd, 2026, 3:55:36 PM |
| **Runtime** | 1h 12m 10s |
| **State** | Finished |
| **Hostname** | mocapade |

### Hardware

| Component | Specification |
|-----------|---------------|
| **GPU** | Tesla T4 (1x) |
| **CPU Cores** | 16 physical / 32 logical |
| **OS** | Linux 6.1.0-42-cloud-amd64 |
| **Python** | CPython 3.14.0 |
| **W&B CLI** | 0.23.1 |

### Git State

```bash
git clone https://github.com/signvrse/KaggleXsignvrse.git
git checkout -b "align_infonce_both_20260122_125535" d006c5bc613bc38e91e2b065a96d577f8f8b9351
```

---

## Why This Model Exists

The evaluation metrics **R-Precision** and **Matching Score** require measuring how well generated motion semantically matches input text. Without a trained alignment model:

| Scenario | R-Precision Result |
|----------|-------------------|
| ✅ **With trained model** | Measures true text-motion alignment |
| ❌ **Without model** | Random baseline (~3%), meaningless metric |

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    TEXT-MOTION ALIGNMENT MODEL                               │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│   TEXT PATH:                                                                │
│   ┌──────────┐    ┌──────────────┐    ┌────────────────┐                   │
│   │ "HELLO   │───▶│ CLIP ViT-B/32│───▶│ Text Projector │───▶ text_emb     │
│   │  YOU"    │    │  (frozen)    │    │ (3-layer MLP)  │     (512-d)      │
│   └──────────┘    └──────────────┘    └────────────────┘                   │
│                                                                             │
│   MOTION PATH:                                                              │
│   ┌──────────┐    ┌──────────────┐    ┌──────────────┐    ┌────────────┐  │
│   │ Motion   │───▶│ RVQ-VAE Enc  │───▶│ Temporal Pool│───▶│ Motion     │──▶motion_emb
│   │ (T, 668) │    │  (frozen)    │    │ (masked mean)│    │ Projector  │   (512-d)
│   └──────────┘    └──────────────┘    └──────────────┘    └────────────┘  │
│                                                                             │
│   TRAINING: InfoNCE Contrastive Loss                                        │
│   ├── Pull matching (text, motion) pairs CLOSE                              │
│   └── Push non-matching pairs FAR apart                                     │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### Component Details

#### Motion Encoder Path

```
Motion Input (B, T, 668)
        │
        ▼ permute to (B, 668, T)
┌───────────────────┐
│ RVQ-VAE Encoder   │ ◄── Frozen (reuses pre-trained weights)
│ (1D Conv layers)  │     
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
│ Linear(256→1024) → LN → LeakyReLU     │
│ → Dropout → Linear(1024→512) → LN     │
│ → LeakyReLU → Dropout → Linear(512→512)│
└───────────────────────────────────────┘
        │
        ▼ (B, 512)
    motion_emb
```

#### Text Encoder Path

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

---

## Model Configuration

### Architecture Parameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| `motion_dim` | 668 | Input motion feature dimension |
| `rvq_latent_dim` | 256 | RVQ-VAE latent dimension |
| `clip_dim` | 512 | CLIP embedding dimension |
| `shared_dim` | 512 | Shared embedding space dimension |
| `hidden_dim` | 1,024 | Projector hidden dimension |
| `bottleneck_dim` | 512 | Bottleneck layer dimension |
| `dropout` | 0.1 | Dropout rate in projectors |
| `freeze_rvq` | True | RVQ-VAE encoder is frozen |

### Loss Configuration

| Parameter | Value | Description |
|-----------|-------|-------------|
| `loss_type` | `infonce` | CLIP-style all-batch negatives |
| `temperature` | 0.07 | Initial softmax temperature |
| `margin` | 3.0 | Margin for T2M-style loss (not used) |

### Model Parameters

| Category | Count |
|----------|-------|
| **Total Parameters** | 159,641,757 |
| **Trainable Parameters** | 2,369,536 |
| **Frozen Parameters** | 157,272,221 |

---

## Training Configuration

### Training Parameters

| Parameter | Value |
|-----------|-------|
| `batch_size` | 128 |
| `epochs` | 100 |
| `learning_rate` | 0.0002 (2e-4) |
| `weight_decay` | 0.01 |
| `train_split` | 0.9 |
| `max_motion_length` | 320 |
| `min_motion_length` | 24 |
| `text_source` | both |

### Data Split

| Split | Samples |
|-------|---------|
| **Training** | 10,761 |
| **Validation** | 1,196 |

### Training Command

```bash
python /home/anthony_signvrse/KaggleXsignvrse/transformer/train_text_motion_align.py \
    --motion_dir data/motion-s_feats \
    --metadata_dir dataset \
    --vq_path models/rvq_vae_best.pth \
    --loss_type infonce \
    --temperature 0.07 \
    --batch_size 128 \
    --hidden_dim 1024 \
    --bottleneck_dim 512 \
    --dropout 0.1 \
    --lr 2e-4 \
    --weight_decay 0.01 \
    --text_source both \
    --epochs 100
```

---

## Final Metrics

### Training Metrics (Epoch 100)

| Metric | Train | Validation |
|--------|-------|------------|
| **Loss** | 3.420 | 3.657 |
| **Top-1 Accuracy** | 73.56% | 39.89% |
| **Top-5 Accuracy** | 91.52% | 68.04% |
| **Positive Distance** | 0.528 | 0.757 |
| **Temperature** | 0.497 | 0.497 |

### Best Checkpoint

| Metric | Value |
|--------|-------|
| **Best Validation Loss** | 3.639 |
| **Best Validation Accuracy** | 39.52% |
| **Final Learning Rate** | 2e-6 |
| **Final Epoch** | 100 |

### Performance Analysis

| Observation | Details |
|-------------|---------|
| **Training Accuracy (73.6%)** | Strong learning on training set |
| **Val Top-1 Accuracy (39.5%)** | Good alignment - well above 0.78% random baseline (1/128) |
| **Val Top-5 Accuracy (68.0%)** | Correct motion in top 5 most of the time |
| **Train-Val Gap** | Some overfitting, but validation metrics are good |
| **Temperature Drift** | Increased from 0.07 → 0.50 (may indicate learnable temp) |

---

## Loss Function: InfoNCE

The model uses **InfoNCE (Info Noise Contrastive Estimation)** loss, the same loss used by CLIP:

```
L = -log(exp(sim(t_i, m_i) / τ) / Σ_j exp(sim(t_i, m_j) / τ))
```

Where:
- `t_i` = text embedding for sample i
- `m_i` = motion embedding for sample i (correct match)
- `m_j` = all motion embeddings in batch (including negatives)
- `τ` = temperature (0.07)

### Why InfoNCE?

| Feature | Benefit |
|---------|---------|
| **All-batch negatives** | B × (B-1) negative pairs per batch |
| **L2 normalized** | Cosine similarity for stable training |
| **Symmetric loss** | Both text→motion and motion→text |
| **Low temperature** | Sharper distributions, harder discrimination |

For batch size 128 (this run):
- **Positive pairs:** 128 (diagonal)
- **Negative pairs:** 128 × 127 = **16,256**

This is **4x more negative pairs** than batch size 64, leading to more discriminative learning.

---

## Where This Model Is Used

### 1. Mask Transformer Training Evaluation

In `transformer/train_transformer.py`, the alignment model computes R-Precision and Matching Score:

```python
# Load alignment model for evaluation
evaluator.load_alignment_model("models/text_motion_align_best.pth")

# During training evaluation
metrics = evaluator.evaluate(
    generated_motions=gen_motions,
    real_motions=real_motions,
    texts=text_prompts,
    ...
)
```

### 2. Evaluation Wrapper

In `eval/wrapper.py`, the model provides embeddings for metrics:

```python
from eval.wrapper import EvaluationWrapper

evaluator = EvaluationWrapper(motion_dim=668, ...)
evaluator.load_alignment_model("models/text_motion_align_best.pth")

# Get co-embeddings for R-Precision computation
text_emb, motion_emb = evaluator.get_co_embeddings(
    texts, motion, lengths
)
```

### 3. Usage in Metrics

| Metric | How Alignment Model Is Used |
|--------|----------------------------|
| **R-Precision Top-1/2/3** | Text embedding → find matching motion in pool |
| **Matching Score** | Distance between paired text-motion embeddings |

---

## Actual Training Performance

### Training Progress (This Run)

| Phase | Train Loss | Train Acc | Val Loss | Val Acc | Status |
|-------|------------|-----------|----------|---------|--------|
| Start | ~4.8 | ~0.8% | ~4.8 | ~0.8% | Random baseline |
| Mid | ~3.5 | ~50% | ~3.7 | ~35% | Learning signal |
| **Final** | **3.42** | **73.6%** | **3.66** | **39.9%** | **Converged** |

### Random Baseline Comparison

| Metric | Random Chance | Achieved | Improvement |
|--------|---------------|----------|-------------|
| **Top-1 Accuracy** | 0.78% (1/128) | 39.5% | **50x better** |
| **Top-5 Accuracy** | 3.9% (5/128) | 68.0% | **17x better** |

### What These Metrics Mean for Evaluation

| Scenario | Expected R-Precision |
|----------|---------------------|
| **Val Top-1 = 39.5%** | Generation model R-Precision depends on this discriminator |
| **Val Top-5 = 68.0%** | Good at ranking motions - correct one usually in top 5 |
| **Matching Score** | Lower = better text-motion pairs are closer in embedding space |

---

## Dependencies

### Required Models

| Dependency | Path | Purpose |
|------------|------|---------|
| **RVQ-VAE** | `models/rvq_vae_best.pth` | Motion encoding backbone |
| **CLIP** | Auto-downloaded | Text encoding |

### Required Data

| Data | Path | Description |
|------|------|-------------|
| **Motion features** | `data/motion-s_feats/` | Preprocessed motion `.npy` files |
| **Metadata** | `dataset/` | Text annotations (sentence + gloss) |
| **Normalization** | `data/motion_stats.npz` | Mean/std for motion features |

---

## API Reference

### TextMotionAlignmentModel Class

```python
from eval.train_evaluator import TextMotionAlignmentModel

model = TextMotionAlignmentModel(
    rvq_vae=rvq_vae,           # Pre-trained RVQ-VAE
    clip_dim=512,              # CLIP embedding dim
    shared_dim=512,            # Shared space dim
    hidden_dim=1024,           # Projector hidden dim
    bottleneck_dim=512,        # Bottleneck dim
    dropout=0.1,               # Dropout rate
    temperature=0.07,          # InfoNCE temperature
    loss_type='infonce',       # 'infonce' or 'margin'
    freeze_rvq=True,           # Freeze RVQ-VAE
    device='cuda'
)
```

### Key Methods

```python
# Encode motion to shared space
motion_emb = model.encode_motion(motion, lengths)  # (B, 512)

# Encode text to shared space
text_emb = model.encode_text(texts)  # (B, 512)

# Get both embeddings (for evaluation)
text_emb, motion_emb = model.get_co_embeddings(texts, motion, lengths)

# Compute distances for matching score
distances = model.get_embedding_distances(texts, motion, lengths)
```

---

## Loading the Model

### Standard Loading

```python
from eval.wrapper import EvaluationWrapper
from quantization.encoder_rvq_vae import load_rvq_vae

# Initialize evaluator
evaluator = EvaluationWrapper(
    motion_dim=668,
    feature_dim=512,
    shared_dim=512,
    device='cuda'
)

# Load alignment model (automatically loads RVQ-VAE)
evaluator.load_alignment_model("models/text_motion_align_best.pth")
```

### Manual Loading

```python
from eval.train_evaluator import TextMotionAlignmentModel
from quantization.encoder_rvq_vae import load_rvq_vae

# Load RVQ-VAE
rvq_vae, vq_config = load_rvq_vae("models/rvq_vae_best.pth", device)

# Load checkpoint
checkpoint = torch.load("models/text_motion_align_best.pth")
config = checkpoint['config']

# Create model
model = TextMotionAlignmentModel(
    rvq_vae=rvq_vae,
    **config
)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()
```

---

## Checkpoint Structure

The saved checkpoint contains:

```python
{
    'epoch': 100,                    # Training epoch
    'model_state_dict': dict,        # Model weights (2,369,536 trainable params)
    'optimizer_state_dict': dict,    # Optimizer state
    'scheduler_state_dict': dict,    # LR scheduler state
    'val_loss': 3.639,               # Best validation loss
    'val_acc': 0.395,                # Best validation accuracy (39.5%)
    'config': {
        'motion_dim': 668,
        'rvq_latent_dim': 256,
        'hidden_dim': 1024,
        'bottleneck_dim': 512,
        'shared_dim': 512,
        'dropout': 0.1,
        'loss_type': 'infonce',
        'margin': 3.0,
        'temperature': 0.07,
        'freeze_rvq': True,
        'text_source': 'both',
        'vq_path': 'models/rvq_vae_best.pth'
    }
}
```

---

## Text Sources

The model supports multiple text formats:

| Source | Description | Example |
|--------|-------------|---------|
| `sentence` | Full English sentence | "Hello, how are you today?" |
| `gloss` | Sign language gloss | "HELLO HOW YOU TODAY" |
| `both` | Concatenated format | "Hello, how are you? [SEP] HELLO HOW YOU" |
| `random` | Random per sample | Varies |

**Recommended:** Use `both` for sign language, matching the generation model's training.

---

## Related Documentation

| Document | Description |
|----------|-------------|
| [TRAIN_EVALUATOR.md](./TRAIN_EVALUATOR.md) | Training script documentation |
| [EVALUATION_METRICS.md](./EVALUATION_METRICS.md) | Metric computation details |
| [RVQ-VAE.md](./RVQ-VAE.md) | Motion encoder backbone |
| [MASK_TRANSFORMER_MODEL.md](./MASK_TRANSFORMER_MODEL.md) | Generation model that uses this evaluator |

---

## References

1. **CLIP**: Radford et al., "Learning Transferable Visual Models From Natural Language Supervision" (2021)
2. **T2M**: Guo et al., "Generating Diverse and Natural 3D Human Motions from Text" (2022)
3. **InfoNCE**: Oord et al., "Representation Learning with Contrastive Predictive Coding" (2018)

---

## Citation

```
Run: signvrse-/Motion-S Evaluator/dl7gjnrh
Date: January 22, 2026
Author: anthony-signvrse
Git: d006c5bc613bc38e91e2b065a96d577f8f8b9351
```

---

*Last Updated: January 28, 2026*
