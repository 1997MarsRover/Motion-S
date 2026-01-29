# RVQ-VAE Model Card

## Model Overview

**Model Name:** Motion-S RVQ-VAE  
**File:** `models/rvq_vae_best.pth`  
**Purpose:** Motion tokenization and reconstruction for text-to-motion generation

A **Residual Vector Quantized Variational Autoencoder** that compresses continuous motion sequences into discrete tokens. This model is the foundational component of the Motion-S pipeline—both the Mask Transformer and Text-Motion Alignment models depend on it.

---

## Training Run Details

### Run Information

| Field | Value |
|-------|-------|
| **Final Epoch** | 75 (best checkpoint) |
| **Total Epochs** | 100 |
| **Global Steps** | 10,401 |
| **Hostname** | mocapade |

### Hardware

| Component | Specification |
|-----------|---------------|
| **GPU** | Tesla T4 |
| **GPU Memory Allocated** | 0.135 GB |
| **GPU Memory Reserved** | 0.234 GB |
| **Mixed Precision** | float16 |

---

## Model Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           RVQ-VAE ARCHITECTURE                               │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│   INPUT: Motion (B, 668, T)                                                 │
│          │                                                                  │
│          ▼                                                                  │
│   ┌─────────────────┐                                                       │
│   │ ENCODER         │  4 Conv1D layers                                      │
│   │ 668 → 512 → 256 │  Stride-2 for 4x temporal downsampling               │
│   └─────────────────┘                                                       │
│          │                                                                  │
│          ▼ (B, 256, T/4)                                                    │
│   ┌─────────────────┐                                                       │
│   │ RVQ             │  6 quantization layers                                │
│   │ (6 codebooks)   │  512 codes per layer                                  │
│   │ 256-dim codes   │  Residual quantization                               │
│   └─────────────────┘                                                       │
│          │                                                                  │
│          ▼ (B, 256, T/4) + tokens                                           │
│   ┌─────────────────┐                                                       │
│   │ DECODER         │  4 ConvTranspose1D layers                             │
│   │ 256 → 512 → 668 │  Stride-2 for 4x temporal upsampling                 │
│   └─────────────────┘                                                       │
│          │                                                                  │
│          ▼                                                                  │
│   OUTPUT: Reconstructed Motion (B, 668, T)                                  │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Model Configuration

### Core Architecture

| Parameter | Value | Description |
|-----------|-------|-------------|
| `input_dim` | 668 | Motion feature dimension (sign language) |
| `output_dim` | 668 | Reconstructed motion dimension |
| `latent_dim` | 256 | Bottleneck/codebook dimension |
| `hidden_dim` | 512 | Hidden layer dimension |
| `num_layers` | 4 | Encoder/decoder conv layers |
| `downsampling_ratio` | 4 | Temporal compression factor |

### Quantization (RVQ)

| Parameter | Value | Description |
|-----------|-------|-------------|
| `num_quantizers` | 6 | Number of residual codebook layers |
| `num_embeddings` | 512 | Codebook size per layer |
| `decay` | 0.99 | EMA decay for codebook updates |
| `commitment_cost` | 1.0 | Commitment loss weight |
| `quantization_dropout` | 0.2 | Probability of layer dropout |

### Total Vocabulary

- **Per layer:** 512 codes
- **Total layers:** 6
- **Effective vocabulary:** 512^6 combinations (discrete token space)

---

## Training Configuration

### Training Parameters

| Parameter | Value |
|-----------|-------|
| `batch_size` | 32 |
| `effective_batch_size` | 32 |
| `gradient_accumulation_steps` | 1 |
| `num_epochs` | 100 |
| `learning_rate` | 0.0002 (2e-4) |
| `weight_decay` | 0 |
| `gradient_clip_norm` | 0.5 |
| `warm_up_iter` | 2,000 |

### Learning Rate Schedule

| Parameter | Value |
|-----------|-------|
| `lr_scheduler` | MultiStep |
| `lr_gamma` | 0.3 |
| `milestones` | [300, 700] |

### Mixed Precision Training

| Parameter | Value |
|-----------|-------|
| `use_mixed_precision` | True |
| `mixed_precision_dtype` | float16 |
| `use_ema` | False |
| `ema_decay` | 0.9999 |

### Loss Weights

| Loss Component | Weight | Description |
|----------------|--------|-------------|
| `lambda_commit` | 0.02 | Commitment loss (encoder→codebook) |
| `lambda_global` | 1.5 | Root/global motion loss |
| `lambda_vel` | 2.0 | Velocity smoothness loss |
| `beta` | 1.0 | KL divergence weight |
| `use_smooth_l1` | True | Robust reconstruction loss |

---

## Dataset Statistics

| Metric | Value |
|--------|-------|
| **Total Sequences** | 4,479 |
| **Total Frames** | 1,070,905 |
| **Avg Frames/Sequence** | ~239 |
| `use_sequence_masking` | True |

---

## Final Metrics

### Training Metrics (Epoch 75 - Best)

| Metric | Value |
|--------|-------|
| **Best Loss** | **0.1577** |
| **Train Loss** | 0.1728 |
| **Eval Loss** | 0.1675 |
| **Learning Rate** | 0.0002 |

### Loss Components (Final Batch)

| Component | Value | Description |
|-----------|-------|-------------|
| **Batch Loss** | 0.163 | Total weighted loss |
| **Recon Loss** | 0.071 | Reconstruction error |
| **Global Loss** | 0.014 | Root motion error |
| **Velocity Loss** | 0.002 | Temporal smoothness |
| **Commit Loss** | 3.297 | Codebook commitment |

### Evaluation Breakdown

| Metric | Value |
|--------|-------|
| **Eval Loss** | 0.1675 |
| **Eval Recon Loss** | 0.0659 |

### Loss Statistics

| Metric | Value |
|--------|-------|
| **Min Batch Loss** | 0.145 |
| **Max Batch Loss** | 0.247 |
| **Commit Loss (avg)** | 3.068 |

---

## Loss Function

The model uses a multi-component objective:

```
Total Loss = L_recon + λ_global·L_global + λ_commit·L_commit + λ_vel·L_vel
```

### Components

| Loss | Formula | Weight | Purpose |
|------|---------|--------|---------|
| **Reconstruction** | SmoothL1(pred, target) | 1.0 | Overall motion fidelity |
| **Global/Root** | SmoothL1(pred[:4], target[:4]) | 1.5 | Root translation/rotation |
| **Velocity** | SmoothL1(Δpred, Δtarget) | 2.0 | Temporal smoothness |
| **Commitment** | ‖quantized - encoder_out‖² | 0.02 | Codebook alignment |

---

## Compression Statistics

### Temporal Compression

| Metric | Value |
|--------|-------|
| **Input frames** | T |
| **Output tokens** | T / 4 |
| **Compression ratio** | 4x |

### Example

| Input | Output |
|-------|--------|
| 240 frames @ 30fps (8 sec) | 60 tokens |
| 120 frames @ 30fps (4 sec) | 30 tokens |

### Token Vocabulary

| Layer | Codebook Size | Token Range |
|-------|---------------|-------------|
| Layer 0 (base) | 512 | [0, 511] |
| Layer 1 | 512 | [0, 511] |
| Layer 2 | 512 | [0, 511] |
| Layer 3 | 512 | [0, 511] |
| Layer 4 | 512 | [0, 511] |
| Layer 5 | 512 | [0, 511] |

---

## Where This Model Is Used

### 1. Mask Transformer (Base Layer Generation)

```python
# Load RVQ-VAE
from quantization.encoder_rvq_vae import load_rvq_vae
vq_model, config = load_rvq_vae("models/rvq_vae_best.pth", device)

# Encode motion to tokens for training
tokens = vq_model.encode_to_tokens(motion)  # List of 6 token tensors

# Decode generated tokens to motion
motion = vq_model.decode_from_tokens(generated_tokens)
```

### 2. Text-Motion Alignment Model

The alignment model uses the **frozen RVQ-VAE encoder** as its motion backbone:

```python
# In TextMotionAlignmentModel
latent = self.rvq_vae.encoder(motion)  # Reuses trained encoder
pooled = masked_mean_pool(latent)
motion_emb = self.motion_projector(pooled)
```

### 3. Inference Pipeline

```python
# Generate motion from text
text = "Hello, how are you?"
tokens = transformer.generate(text, ...)  # Base layer tokens
motion = vq_model.decode_from_tokens([tokens])  # Decode to motion
motion = motion * std + mean  # Denormalize
```

---

## Dependencies

### Downstream Models

| Model | How It Uses RVQ-VAE |
|-------|---------------------|
| **Mask Transformer** | Tokenizes motion for training, decodes for inference |
| **Text-Motion Alignment** | Frozen encoder for motion embedding |
| **Residual Transformer** | Generates tokens for layers 1-5 |

### Required Data

| Data | Path | Description |
|------|------|-------------|
| **Motion features** | `data/motion-s_feats/` | Preprocessed `.npy` files |
| **Normalization** | `data/motion-s_feats/normalization.npz` | Mean/std for features |

---

## API Reference

### Loading the Model

```python
from quantization.encoder_rvq_vae import load_rvq_vae, RVQVAE

# Load with config
vq_model, config = load_rvq_vae("models/rvq_vae_best.pth", device='cuda')

# Access config
print(f"Input dim: {config['input_dim']}")      # 668
print(f"Latent dim: {config['latent_dim']}")    # 256
print(f"Downsampling: {config['downsampling_ratio']}")  # 4
```

### Key Methods

```python
# Encode motion to continuous latent
latent = vq_model.encoder(motion)  # (B, 256, T/4)

# Encode to discrete tokens
tokens = vq_model.encode_to_tokens(motion)  # List of 6 (B, T/4) tensors

# Decode from tokens
motion = vq_model.decode_from_tokens(tokens)  # (B, 668, T)

# Full forward pass (training)
reconstructed, tokens, commit_loss = vq_model(motion)
```

---

## Checkpoint Structure

```python
{
    'model_state_dict': dict,  # Model weights
    'optimizer_state_dict': dict,  # Optimizer state
    'epoch': 75,  # Best epoch
    'best_loss': 0.1577,
    'config': {
        'input_dim': 668,
        'output_dim': 668,
        'latent_dim': 256,
        'hidden_dim': 512,
        'num_layers': 4,
        'downsampling_ratio': 4,
        'num_quantizers': 6,
        'num_embeddings': 512,
        'decay': 0.99,
        'commitment_cost': 1.0,
        'quantization_dropout': 0.2
    }
}
```

---

## Performance Analysis

### Reconstruction Quality

| Metric | Value | Interpretation |
|--------|-------|----------------|
| **Recon Loss** | 0.066 | Low reconstruction error |
| **Global Loss** | 0.023 | Root motion well-preserved |
| **Velocity Loss** | 0.003 | Smooth temporal transitions |

### Training Efficiency

| Metric | Value |
|--------|-------|
| **GPU Memory** | 0.23 GB |
| **Mixed Precision** | Yes (float16) |
| **Convergence** | Epoch 75 |

### What The Losses Mean

| Loss Value | Quality |
|------------|---------|
| **Recon < 0.1** | Excellent reconstruction |
| **Recon 0.1-0.2** | Good reconstruction |
| **Recon > 0.2** | May have artifacts |

This model achieves **good reconstruction** (0.066) with **excellent velocity smoothness** (0.003).

---

## Residual Quantization Explained

The RVQ uses 6 layers of **residual quantization**:

```
Layer 0: Quantize original latent     → captures coarse motion
Layer 1: Quantize residual of layer 0 → adds detail
Layer 2: Quantize residual of layer 1 → adds more detail
...
Layer 5: Quantize final residual      → captures fine details
```

### Hierarchical Quality

| Layer | Captures | Token Purpose |
|-------|----------|---------------|
| **0 (base)** | Coarse motion structure | Main generation target |
| **1-2** | Medium-scale details | Residual transformer target |
| **3-5** | Fine details, subtleties | Refinement layers |

---

## Training Tips

### If Retraining

```bash
python -m quantization.train_rvq_vae \
    --motion_dir data/motion-s_feats \
    --input_dim 668 \
    --latent_dim 256 \
    --num_quantizers 6 \
    --num_embeddings 512 \
    --downsampling_ratio 4 \
    --batch_size 32 \
    --epochs 100 \
    --lr 2e-4 \
    --lambda_commit 0.02 \
    --lambda_global 1.5 \
    --lambda_vel 2.0 \
    --use_mixed_precision
```

### Common Issues

| Issue | Solution |
|-------|----------|
| **Codebook collapse** | Increase `quantization_dropout`, check EMA decay |
| **Jittery output** | Increase `lambda_vel` |
| **Root drift** | Increase `lambda_global` |
| **High commit loss** | Decrease `lambda_commit` or increase training time |

---

## Related Documentation

| Document | Description |
|----------|-------------|
| [RVQ-VAE.md](./RVQ-VAE.md) | Architecture deep-dive |
| [MASK_TRANSFORMER_MODEL.md](./MASK_TRANSFORMER_MODEL.md) | Token generation model |
| [TEXT_MOTION_ALIGNMENT_MODEL.md](./TEXT_MOTION_ALIGNMENT_MODEL.md) | Evaluation model (uses RVQ encoder) |
| [TRAINING_PIPELINE.md](./TRAINING_PIPELINE.md) | Full training order |

---

## Citation

```
Model: Motion-S RVQ-VAE
Best Epoch: 75
Best Loss: 0.1577
Config: 668-dim input, 256-dim latent, 6 quantizers, 512 codes each
```

---

*Last Updated: January 28, 2026*
