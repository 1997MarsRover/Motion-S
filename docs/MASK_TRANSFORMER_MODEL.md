# Mask Transformer Model Card

## Model Overview

**Model Name:** Motion-S Mask Transformer (Base)  
**Run Name:** `expert-moon-56`  
**Run ID:** `gqvnvg91`  
**W&B Path:** `signvrse-/Motion-S-Transformer/gqvnvg91`

A bidirectional mask transformer trained for text-to-motion generation using a masked language modeling (MLM) approach. This model generates discrete motion tokens conditioned on text embeddings, which are then decoded by the RVQ-VAE to produce continuous motion sequences.

---

## Training Details

### Run Information

| Field | Value |
|-------|-------|
| **Author** | anthony-signvrse |
| **Start Time** | January 23rd, 2026, 12:18:23 PM |
| **Runtime** | 19h 17m 15s |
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
git checkout -b "expert-moon-56" 8646e5c7dfa6f267ad6b6ce88ccddf0b9eae7cca
```

---

## Architecture

### Transformer Configuration

| Parameter | Value | Description |
|-----------|-------|-------------|
| `latent_dim` | 384 | Hidden dimension of transformer |
| `num_heads` | 6 | Number of attention heads |
| `num_layers` | 8 | Number of transformer blocks |
| `ff_size` | 1,024 | Feed-forward hidden dimension |
| `dropout` | 0.1 | Dropout probability |
| `cross_attention` | ✅ Enabled | Uses cross-attention for text conditioning |
| `max_token_len` | 500 | Maximum sequence length |

### Text Conditioning

| Parameter | Value |
|-----------|-------|
| `clip_version` | ViT-B/32 |
| `text_source` | both (uses multi-source text) |
| `alignment_model_path` | `models/text_motion_align_best.pth` |

### Dependencies

| Component | Path |
|-----------|------|
| **VQ-VAE** | `models/rvq_vae_best.pth` |
| **Alignment Model** | `models/text_motion_align_best.pth` |
| **Normalization** | `data/motion-s_feats/normalization.npz` |

---

## Training Configuration

### Core Training Parameters

| Parameter | Value |
|-----------|-------|
| `epochs` | 500 |
| `batch_size` | 64 |
| `learning_rate` | 0.0002 |
| `weight_decay` | 0.01 |
| `warmup_epochs` | 10 |
| `gradient_accumulation_steps` | 2 |
| `seed` | 42 |

### Masking Strategy

| Parameter | Value | Description |
|-----------|-------|-------------|
| `full_mask_prob` | 0.50 | Probability of fully masking sequence |
| `cond_drop_prob` | 0.20 | Probability of dropping text condition (CFG) |
| `label_smoothing` | 0.1 | Label smoothing for cross-entropy |

### Data Configuration

| Parameter | Value |
|-----------|-------|
| `motion_dir` | `data/motion-s_feats` |
| `metadata_dir` | `dataset` |
| `cache_dir` | `data/tokenized_cache` |
| `min_token_len` | 6 |
| `max_token_len` | 500 |
| `num_workers` | 4 |
| `prefetch_factor` | 2 |

### Evaluation Settings

| Parameter | Value |
|-----------|-------|
| `eval_every` | 10 epochs |
| `save_every` | 10 epochs |
| `eval_samples` | 500 |
| `eval_timesteps` | 10 |
| `eval_temperature` | 1.0 |
| `eval_cond_scale` | 4.0 |
| `comprehensive_eval` | ✅ Enabled |

### Residual Transformer (Not Trained)

| Parameter | Value |
|-----------|-------|
| `train_residual` | ❌ Disabled |
| `train_residual_only` | ❌ Disabled |
| `residual_start_epoch` | 50 |
| `residual_epochs` | 500 |

---

## Training Command

```bash
python -m transformer.train_transformer \
    --vq_path models/rvq_vae_best.pth \
    --output_dir transformer_checkpoints \
    --epochs 500 \
    --text_source both \
    --batch_size 64 \
    --cond_drop_prob 0.2 \
    --full_mask_prob 0.50 \
    --use_amp \
    --gradient_accumulation_steps 2 \
    --num_workers 4 \
    --comprehensive_eval \
    --alignment_model_path models/text_motion_align_best.pth \
    --cross_attention
```

---

## Final Metrics

### Training Metrics (Epoch 500)

| Metric | Value |
|--------|-------|
| **Train Loss** | 1.265 |
| **Train Accuracy** | 89.53% |
| **Validation Loss** | 1.483 |
| **Validation Accuracy** | 83.58% |
| **Final Learning Rate** | 2.06e-9 |

### Generation Quality Metrics

| Metric | Value | Description |
|--------|-------|-------------|
| **FID** | **0.267** | Fréchet Inception Distance (lower = better) |
| **Diversity** | **2.10** | Motion diversity score |
| **Matching Score** | **72.31** | Text-motion alignment score |

### R-Precision (Text-Motion Retrieval)

| Metric | Value |
|--------|-------|
| **Top-1** | 7.08% |
| **Top-2** | 11.25% |
| **Top-3** | 18.13% |

### Last Batch Statistics

| Metric | Value |
|--------|-------|
| **Batch** | 140 |
| **Batch Loss** | 1.217 |
| **Batch Accuracy** | 90.95% |

---

## Model Outputs

The trained model checkpoint is saved to:
```
transformer_checkpoints/
├── mask_transformer_best.pth      # Best validation model
├── mask_transformer_epoch_*.pth   # Periodic checkpoints
└── training_config.json           # Training configuration
```

---

## Performance Analysis

### Strengths

1. **Excellent FID Score (0.267)**: Indicates generated motions are statistically similar to real motion distributions
2. **High Training Accuracy (89.5%)**: Model successfully learns the token prediction task
3. **Good Generalization**: Val accuracy (83.6%) close to train accuracy suggests minimal overfitting
4. **Strong Matching Score (72.31)**: Good text-motion semantic alignment

### Areas for Improvement

1. **R-Precision**: Top-1 at 7.08% indicates room for improvement in fine-grained text retrieval
2. **Diversity (2.10)**: Could potentially be improved with different sampling strategies

---

## Inference Usage

```python
from transformer.mask_transformer import MaskTransformer
from vq_vae.rvq_vae import RVQVAE

# Load models
vq_vae = RVQVAE.load("models/rvq_vae_best.pth")
transformer = MaskTransformer.load("transformer_checkpoints/mask_transformer_best.pth")

# Generate motion from text
text = "A person walks forward slowly"
tokens = transformer.generate(
    text=text,
    timesteps=10,           # Number of denoising steps
    temperature=1.0,        # Sampling temperature
    cond_scale=4.0,         # Classifier-free guidance scale
    max_length=50           # Maximum token length
)

# Decode to motion
motion = vq_vae.decode_from_tokens(tokens)
```

---

## Training Curves

### Loss Progression
- Training started with high loss and converged smoothly over 500 epochs
- Learning rate decayed from 0.0002 to ~2e-9 using cosine schedule with warmup

### Key Observations
- Model achieved best validation metrics around epoch 500
- Training utilized mixed precision (AMP) for memory efficiency
- Classifier-free guidance (cond_drop_prob=0.2) enabled during training

---

## Related Resources

| Document | Description |
|----------|-------------|
| [RVQ-VAE.md](./RVQ-VAE.md) | Architecture of the motion tokenizer |
| [TRAINING_PIPELINE.md](./TRAINING_PIPELINE.md) | Full training pipeline documentation |
| [EVALUATION_METRICS.md](./EVALUATION_METRICS.md) | Detailed metric descriptions |

---

## Citation

```
Run: signvrse-/Motion-S-Transformer/gqvnvg91
Date: January 23, 2026
Author: anthony-signvrse
```

---

*Last Updated: January 28, 2026*
