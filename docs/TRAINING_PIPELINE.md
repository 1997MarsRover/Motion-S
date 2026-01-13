# Sign Language Motion Generation: Training Pipeline Guide

## Overview

This document provides a comprehensive guide to the text-to-motion generation training pipeline for the **Sign Language Motion Generation Competition**. It covers the complete architecture from raw motion data to generating sign language animations from glossified text.

---

## Table of Contents

1. [Pipeline Overview](#pipeline-overview)
2. [Stage 0: Feature Extraction (BVH to Motion Features)](#stage-0-feature-extraction-bvh-to-motion-features)
3. [Stage 1: Motion Tokenization (RVQ-VAE)](#stage-1-motion-tokenization-rvq-vae)
4. [Stage 2: Text-to-Motion Transformer](#stage-2-text-to-motion-transformer)
5. [Stage 3: Motion Generation from Text](#stage-3-motion-generation-from-text)
6. [Evaluation Metrics](#evaluation-metrics)
7. [Quick Start Examples](#quick-start-examples)
8. [Hyperparameter Reference](#hyperparameter-reference)

---

## Pipeline Overview

The text-to-motion generation system follows a **two-stage approach** inspired by the MoMask paper:

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         TRAINING PIPELINE                                   │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌─────────────┐     ┌───────────────┐     ┌──────────────────────────┐   │
│  │ Motion Data │ ──► │   RVQ-VAE     │ ──► │  Hierarchical Tokens     │   │
│  │ (BVH/Feats) │     │  (Stage 1)    │     │  (6 layers × 512 codes)  │   │
│  └─────────────┘     └───────────────┘     └──────────────────────────┘   │
│                                                      │                      │
│                                                      ▼                      │
│  ┌─────────────┐     ┌───────────────┐     ┌──────────────────────────┐   │
│  │ Glossified  │ ──► │   Masked      │ ◄── │   Token Sequences        │   │
│  │   Text      │     │  Transformer  │     │   (Training Pairs)       │   │
│  │ (KSL Gloss) │     │  (Stage 2)    │     └──────────────────────────┘   │
│  └─────────────┘     └───────────────┘                                     │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────┐
│                         INFERENCE PIPELINE                                  │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌─────────────┐     ┌───────────────┐     ┌───────────────┐              │
│  │ "HELLO HOW  │ ──► │   Masked      │ ──► │  Base Layer   │              │
│  │  YOU TODAY" │     │  Transformer  │     │   Tokens      │              │
│  └─────────────┘     └───────────────┘     └───────────────┘              │
│                                                    │                        │
│                      ┌───────────────┐             ▼                        │
│                      │   Residual    │ ──► ┌───────────────┐              │
│                      │  Transformer  │     │ Residual Tok. │              │
│                      └───────────────┘     │ (5 layers)    │              │
│                                            └───────────────┘              │
│                                                    │                        │
│                      ┌───────────────┐             ▼                        │
│                      │   RVQ-VAE     │ ◄── ┌───────────────┐              │
│                      │   Decoder     │     │ All 6 Layer   │              │
│                      └───────────────┘     │   Tokens      │              │
│                             │              └───────────────┘              │
│                             ▼                                               │
│                      ┌───────────────┐                                      │
│                      │ 3D Motion     │                                      │
│                      │ (Pose Feats)  │                                      │
│                      └───────────────┘                                      │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### Key Components

| Component | Purpose | Input | Output |
|-----------|---------|-------|--------|
| **Motion Processor** | Feature extraction | Raw BVH files | 668-dim pose features |
| **RVQ-VAE** | Motion tokenization | 668-dim pose features | 6-layer hierarchical tokens |
| **MaskTransformer** | Base layer token prediction | Glossified text | Base layer tokens (layer 0) |
| **ResidualTransformer** | Residual layer prediction | Previous layer tokens + text | Residual tokens (layers 1-5) |

---

## Stage 0: Feature Extraction (BVH to Motion Features)

### Overview

Before training any models, raw BVH motion capture files must be converted into **learnable motion features**. This is handled by `tools/motion_process.py`.

```
Raw BVH Files                    Motion Features
┌─────────────────┐             ┌─────────────────┐
│ 3D Skeleton     │             │ 668-dimensional │
│ Hierarchy       │ ────────►   │ Feature Vector  │
│ + Joint Angles  │             │ per Frame       │
└─────────────────┘             └─────────────────┘
```

### Feature Representation (668 Dimensions)

The motion processor extracts a rich set of features for each frame:

| Feature Group | Dimensions | Description |
|--------------|------------|-------------|
| **Root Rotation Velocity** | 1 | Angular velocity around Y-axis |
| **Root Linear Velocity** | 2 | X, Z velocity (horizontal plane) |
| **Root Height** | 1 | Y position (height from ground) |
| **Joint Rotations (6D)** | joint_num × 6 | Continuous 6D rotation representation |
| **Root-Invariant Positions (RIC)** | joint_num × 3 | Local positions relative to root |
| **Joint Velocities** | joint_num × 3 | Velocity of each joint |
| **Foot Contacts** | 4 | Binary contact labels (L/R ankle, L/R toe) |

**Total**: For a 52-joint skeleton: `1 + 2 + 1 + (52×6) + (52×3) + (52×3) + 4 = 668 dimensions`

### Processing Pipeline

```
┌─────────────────────────────────────────────────────────────────────┐
│                    BVH PROCESSING PIPELINE                          │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  1. Load BVH File                                                   │
│     └── Extract quaternions, positions, skeleton hierarchy         │
│                                                                     │
│  2. Downsampling                                                    │
│     └── Resample to target FPS (e.g., 24fps → 30fps)               │
│                                                                     │
│  3. Forward Kinematics                                              │
│     └── Compute global joint positions from local rotations        │
│                                                                     │
│  4. Floor Alignment                                                 │
│     └── Detect floor height, align character to ground             │
│                                                                     │
│  5. Forward Direction Extraction                                    │
│     └── Compute facing direction from hip/shoulder positions       │
│     └── Smooth with Gaussian filter                                │
│                                                                     │
│  6. Root Normalization                                              │
│     └── Rotate all poses to face Z+ direction                      │
│                                                                     │
│  7. Foot Contact Detection                                          │
│     └── Detect contacts based on velocity + height thresholds      │
│                                                                     │
│  8. Feature Extraction                                              │
│     └── Convert quaternions to 6D continuous representation        │
│     └── Compute velocities and root-invariant positions            │
│     └── Concatenate all features → (N-1, 668) array               │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

### Usage

**Process stitched BVH files from dataset:**
```bash
cd tools
python motion_process.py \
    --src /path/to/dataset \
    --tgt /path/to/data/motion-s_feats \
    --now-fps 24 \
    --target-fps 30 \
    --mode stitched
```

**Expected input structure:**
```
dataset/
├── 1630/
│   ├── 1630.bvh          ← Stitched BVH file (named after folder)
│   ├── metadata.txt      ← Contains SENTENCE and GLOSS
│   └── hello.bvh, world.bvh  ← Source files (ignored)
├── 1885/
│   ├── 1885.bvh
│   └── metadata.txt
└── ...
```

**Output structure:**
```
data/motion-s_feats/
├── 1630.npy              ← (N, 668) numpy array
├── 1885.npy
├── normalization.npz     ← mean and std for all features
└── ...
```

### Python API

```python
from tools.motion_process import process_bvh_motion, batch_process_stitched_bvh

# Process single file
features = process_bvh_motion(
    filepath="dataset/1630/1630.bvh",
    now_fps=24,           # Original BVH framerate
    target_fps=30,        # Output framerate
    feet_thre=0.11        # Foot contact detection threshold
)
print(f"Features shape: {features.shape}")  # (N-1, 668)

# Batch process entire dataset
batch_process_stitched_bvh(
    src_root="dataset",
    tgt_root="data/motion-s_feats",
    now_fps=24,
    target_fps=30,
    overwrite=False
)
```

### Key Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `now_fps` | 24 | Original BVH frame rate |
| `target_fps` | 30 | Target frame rate for output |
| `feet_thre` | 0.11 | Threshold for foot contact detection |
| `shift_one_frame` | False | Skip first frame (for some datasets) |

### Feature Normalization

After processing all BVH files, compute normalization statistics:

```python
import numpy as np
from pathlib import Path

motion_dir = Path("data/motion-s_feats")
all_features = []

# Load all motion files
for f in motion_dir.glob("*.npy"):
    features = np.load(f)
    all_features.append(features)

# Concatenate and compute stats
all_features = np.concatenate(all_features, axis=0)
mean = all_features.mean(axis=0)
std = all_features.std(axis=0)
std = np.where(std < 1e-8, 1.0, std)  # Avoid division by zero

# Save normalization
np.savez(motion_dir / "normalization.npz", mean=mean, std=std)
print(f"Saved normalization stats: mean shape {mean.shape}, std shape {std.shape}")
```

### Joint Naming Convention

The motion processor supports multiple joint naming conventions. For Motion-S dataset:

```python
# Contact joints (for foot contact detection)
CONTACT_JOINT_NAMES = [
    "left_ankle", "left_foot", 
    "right_ankle", "right_foot"
]

# Face direction joints (for forward direction extraction)
FACE_JOINT_NAMES = [
    "left_hip", "right_hip", 
    "left_collar", "right_collar"
]
```

---

## Stage 1: Motion Tokenization (RVQ-VAE)

### What is RVQ-VAE?

The **Residual Vector Quantization Variational Autoencoder (RVQ-VAE)** compresses continuous motion sequences into discrete tokens. This is crucial because:

1. **Efficiency**: Reduces motion dimensionality from 668 features × N frames to 6 token sequences
2. **Hierarchy**: Creates coarse-to-fine representation (base + 5 residual layers)
3. **Compatibility**: Discrete tokens enable transformer-based generation

### Architecture

```
Motion Input (B, 668, N)
         │
         ▼
┌─────────────────────┐
│    1D Conv Encoder  │  ←── 4 conv layers with stride-2 downsampling
│   (4x downsampling) │      Results in temporal compression
└─────────────────────┘
         │
         ▼ (B, 256, N/4)
┌─────────────────────┐
│  Residual Vector    │  ←── V+1 quantizer layers (V+1 = 6)
│   Quantization      │      Each with 512-code codebook
│    (V+1 layers)       │      Uses EMA updates for stability
└─────────────────────┘
         │
         ▼ (B, 256, N/4)
┌─────────────────────┐
│    1D Conv Decoder  │  ←── Mirror of encoder
│   (4x upsampling)   │      Reconstructs original motion
└─────────────────────┘
         │
         ▼
Motion Output (B, 668, N)
```

### Training the RVQ-VAE

**Command:**
```bash
python -m quantization.train_rvq_vae \
    --batch_summary data/motion-s_feats \
    --output_dir models \
    --latent_dim 256 \
    --num_quantizers 6 \
    --num_embeddings 512 \
    --downsampling_ratio 4 \
    --batch_size 32 \
    --num_epochs 500 \
    --learning_rate 2e-4
```

### Loss Functions

The RVQ-VAE uses a **multi-component loss** for robust training:

```python
total_loss = loss_rec + λ_global × loss_global + λ_commit × loss_commit + λ_vel × loss_vel
```

| Loss Component | Weight | Description |
|----------------|--------|-------------|
| `loss_rec` | 1.0 | Reconstruction loss (SmoothL1) over all features |
| `loss_global` | 1.5 | Root/global motion loss (first 4 dims) |
| `loss_commit` | 0.02 | Commitment loss from vector quantization |
| `loss_vel` | 2.0 | Velocity consistency loss (temporal smoothness) |

### Key Hyperparameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `latent_dim` | 256 | Codebook embedding dimension |
| `num_quantizers` | 6 | Number of RVQ layers (1 base + 5 residual) |
| `num_embeddings` | 512 | Codebook size per layer |
| `downsampling_ratio` | 4 | Temporal compression factor |
| `commitment_cost` | 1.0 | VQ commitment loss weight |
| `quantization_dropout` | 0.2 | Dropout for residual layers during training |

---

## Stage 2: Text-to-Motion Transformer

### Overview

The transformer stage learns to generate motion tokens from glossified text using a **masked language modeling** approach:

1. **MaskTransformer**: Generates base layer tokens (layer 0)
2. **ResidualTransformer**: Generates residual layer tokens (layers 1-5)

### MaskTransformer Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     MaskTransformer                             │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  ┌──────────────┐                                               │
│  │ CLIP Encoder │ ◄── Frozen, extracts text embeddings          │
│  │  (ViT-B/32)  │                                               │
│  └──────────────┘                                               │
│         │                                                       │
│         ▼                                                       │
│  ┌──────────────┐                                               │
│  │Text Projector│ ◄── Projects CLIP embeddings (512 → 384)      │
│  └──────────────┘                                               │
│         │                                                       │
│         ▼                                                       │
│  ┌────────────────────────────────────────────────────────────┐ │
│  │              In-Context Conditioning                       │ │
│  │  [Text Tokens] ─────┬───── [Motion Tokens]                 │ │
│  │                     │                                      │ │
│  │              ┌──────▼──────┐                               │ │
│  │              │ Transformer │ ◄── 8 layers, 6 heads         │ │
│  │              │   Encoder   │     384 dim, 1024 FF          │ │
│  │              └──────┬──────┘                               │ │
│  │                     │                                      │ │
│  │              [Predicted Motion Tokens]                     │ │
│  └────────────────────────────────────────────────────────────┘ │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

### Training Process

The MaskTransformer uses **BERT-style masked language modeling**:

1. **Random Masking**: Apply cosine schedule to determine mask probability
2. **Token Replacement**: 
   - 80% → MASK token
   - 10% → Random token
   - 10% → Keep original
3. **Prediction**: Predict original tokens at masked positions
4. **Loss**: Cross-entropy on masked positions only

### Classifier-Free Guidance (CFG)

During inference, CFG improves generation quality:

```python
logits = logits_uncond + scale × (logits_cond - logits_uncond)
```

- **cond_drop_prob**: Probability of dropping text during training (0.1)
- **cond_scale**: Guidance strength during inference (4.0)

### Training Command

```bash
python -m transformer.train_transformer \
    --vq_path models/rvq_vae_best.pth \
    --motion_dir data/motion-s_feats \
    --metadata_dir dataset \
    --batch_size 32 \
    --epochs 500 \
    --lr 1e-4 \
    --latent_dim 384 \
    --num_layers 8 \
    --num_heads 6 \
    --text_source sentence  # or "gloss" for glossified text
```

### Joint Training with Residual Transformer

To train the complete hierarchical system:

```bash
python -m transformer.train_transformer \
    --vq_path models/rvq_vae_best.pth \
    --motion_dir data/motion-s_feats \
    --metadata_dir dataset \
    --train_residual \
    --res_lr 1e-4 \
    --res_prob 0.5 \
    --batch_size 32 \
    --epochs 500
```

---

## Stage 3: Motion Generation from Text

### Generation Pipeline

```python
from transformer.generate import generate_motion, load_models

# 1. Load models
transformer, vq_model, train_args = load_models(
    transformer_path="transformer_checkpoints/best_model.pth",
    vq_path="models/rvq_vae_best.pth",
    device="cuda"
)

# 2. Load normalization stats
norm_data = np.load("data/motion-s_feats/normalization.npz")
mean, std = norm_data['mean'], norm_data['std']

# 3. Generate motion
texts = ["HELLO HOW YOU TODAY"]  # Glossified KSL text
motions = generate_motion(
    texts=texts,
    transformer=transformer,
    vq_model=vq_model,
    mean=mean,
    std=std,
    motion_lengths=[40],     # Target length in tokens
    timesteps=10,            # Demasking iterations
    cond_scale=4.0,          # CFG strength
    temperature=1.0,         # Sampling temperature
    device="cuda"
)

# motions[0] is (N_frames, 668) numpy array
print(f"Generated motion shape: {motions[0].shape}")
```

### Iterative Demasking Process

The generation uses **iterative demasking** over multiple timesteps:

```
Timestep 0:  [MASK] [MASK] [MASK] [MASK] [MASK] [MASK] ... (100% masked)
Timestep 1:  [MASK] [MASK]  342   [MASK] [MASK]  127  ... (reveal high-confidence)
Timestep 2:  [MASK]  891   342   [MASK]  445   127  ... (continue revealing)
    ...
Timestep 10:  342   891   342    127   445   127  ... (fully revealed)
```

### Hierarchical Generation

For higher quality motion with all 6 RVQ layers:

```python
from transformer.generate import generate_hierarchical_tokens
from transformer.residual_transformer import ResidualTransformer

# Load residual transformer
res_transformer = ResidualTransformer(...)
res_transformer.load_state_dict(checkpoint['residual_model_state_dict'])

# Generate all layers
all_layer_tokens = generate_hierarchical_tokens(
    base_transformer=transformer,
    residual_transformer=res_transformer,
    texts=texts,
    m_lens=torch.tensor([40], device="cuda"),
    vq_model=vq_model,
    num_quantizers=6
)

# Decode all layers to motion
motion = vq_model.decode_from_tokens(all_layer_tokens)
```

### CLI Generation

```bash
python -m transformer.generate \
    --transformer_path transformer_checkpoints/best_model.pth \
    --vq_path models/rvq_vae_best.pth \
    --text "HELLO HOW YOU TODAY" \
    --motion_length 40 \
    --output_path generated_motion.npy
```

---

## Evaluation Metrics

### Primary Metrics

#### 1. Hierarchical Token Accuracy (30% of competition score)

Measures exact token prediction accuracy across all layers:

```python
layer_weights = [0.4, 0.2, 0.15, 0.125, 0.1, 0.075]  # Base layer most important
total_score = sum(weight × accuracy for weight, accuracy in zip(layer_weights, layer_accuracies))
```

#### 2. Motion Reconstruction Quality (25%)

| Metric | Target | Description |
|--------|--------|-------------|
| MPJPE | < 30mm | Mean Per Joint Position Error |
| MSE | Low | Mean Squared Error on pose features |
| MAE | Low | Mean Absolute Error |

#### 3. Frechet Inception Distance (FID)

Measures distribution similarity between generated and real motions:

```python
from transformer.evaluation_metrics import compute_fid, MotionFeatureExtractor

# Create feature extractor
feature_extractor = MotionFeatureExtractor(
    input_dim=668,
    feature_dim=512,
    device='cuda'
)

# Compute FID (lower is better)
fid = compute_fid(
    generated_motions=gen_motions,
    real_motions=gt_motions,
    feature_extractor=feature_extractor
)
```

#### 4. R-Precision (Retrieval Precision)

Measures text-motion alignment:

```python
from transformer.evaluation_metrics import compute_r_precision_metric

top1, top2, top3 = compute_r_precision_metric(
    generated_motions=gen_motions,
    texts=texts,
    text_embeddings=text_emb,
    motion_embeddings=motion_emb,
    feature_extractor=feature_extractor
)
```

#### 5. Diversity

Measures variety in generated motions:

```python
from transformer.evaluation_metrics import compute_diversity_metric

diversity = compute_diversity_metric(
    generated_motions=gen_motions,
    feature_extractor=feature_extractor,
    diversity_times=300  # Number of random pairs to sample
)
```

### Secondary Metrics

| Metric | Weight | Description |
|--------|--------|-------------|
| Animation Readiness | 10% | 3D avatar compatibility |
| Linguistic Accuracy | 10% | KSL grammar adherence |
| Sequence Coherence | 15% | Cross-layer consistency |

---

## Quick Start Examples

### Example 1: Train RVQ-VAE from Scratch

```python
from quantization.train_rvq_vae import train_rvq_vae

train_rvq_vae(
    batch_summary_path="data/motion-s_feats",
    output_dir="models",
    latent_dim=256,
    num_quantizers=6,
    num_embeddings=512,
    batch_size=32,
    num_epochs=500,
    learning_rate=2e-4
)
```

### Example 2: Tokenize Motion Data

```python
from quantization.encoder_rvq_vae import RVQVAE, encode_motion_to_tokens
import numpy as np
import torch

# Load trained RVQ-VAE
checkpoint = torch.load("models/rvq_vae_best.pth")
vq_model = RVQVAE(
    input_dim=668,
    output_dim=668,
    latent_dim=256,
    num_quantizers=6,
    num_embeddings=512
)
vq_model.load_state_dict(checkpoint['model_state_dict'])
vq_model.eval()

# Load and normalize motion
motion = np.load("motion.npy")  # (N, 668)
mean, std = np.load("normalization.npz").values()
motion_norm = (motion - mean) / std

# Encode to tokens
tokens = encode_motion_to_tokens(motion_norm, vq_model, device='cuda')
# tokens is a list of 6 arrays, each of shape (N/4,)
```

### Example 3: Complete Generation Pipeline

```python
import numpy as np
import torch
from transformer.generate import generate_motion, load_models

# Load everything
transformer, vq_model, _ = load_models(
    "transformer_checkpoints/best_model.pth",
    "models/rvq_vae_best.pth"
)
norm = np.load("data/motion-s_feats/normalization.npz")

# Generate from KSL gloss
texts = [
    "HELLO HOW YOU TODAY",
    "ME GO STORE TOMORROW",
    "THANK YOU HELP ME"
]

motions = generate_motion(
    texts=texts,
    transformer=transformer,
    vq_model=vq_model,
    mean=norm['mean'],
    std=norm['std'],
    motion_lengths=[40, 50, 35],
    timesteps=10,
    cond_scale=4.0
)

# Save generated motions
for i, motion in enumerate(motions):
    np.save(f"generated_{i}.npy", motion)
    print(f"Generated motion {i}: {motion.shape}")
```

---

## Hyperparameter Reference

### RVQ-VAE Parameters

| Parameter | Range | Default | Notes |
|-----------|-------|---------|-------|
| `latent_dim` | 128-512 | 256 | Higher = more capacity |
| `num_quantizers` | 4-8 | 6 | More layers = finer details |
| `num_embeddings` | 256-1024 | 512 | Codebook size |
| `downsampling_ratio` | 2-8 | 4 | Temporal compression |
| `learning_rate` | 1e-5 to 1e-3 | 2e-4 | AdamW optimizer |
| `lambda_vel` | 1.0-5.0 | 2.0 | Velocity loss weight |

### Transformer Parameters

| Parameter | Range | Default | Notes |
|-----------|-------|---------|-------|
| `latent_dim` | 256-768 | 384 | Transformer hidden dim |
| `num_layers` | 4-12 | 8 | Transformer depth |
| `num_heads` | 4-12 | 6 | Attention heads |
| `ff_size` | 512-2048 | 1024 | Feedforward dim |
| `dropout` | 0.0-0.3 | 0.1 | Regularization |
| `cond_drop_prob` | 0.0-0.2 | 0.1 | CFG training dropout |

### Generation Parameters

| Parameter | Range | Default | Notes |
|-----------|-------|---------|-------|
| `timesteps` | 5-20 | 10 | Demasking iterations |
| `cond_scale` | 1.0-10.0 | 4.0 | CFG guidance strength |
| `temperature` | 0.5-2.0 | 1.0 | Sampling temperature |
| `topk_filter_thres` | 0.8-0.95 | 0.9 | Top-k filtering |

---

## Troubleshooting

### Common Issues

**1. CUDA Out of Memory**
```bash
# Reduce batch size
--batch_size 16

# Enable gradient accumulation
--gradient_accumulation_steps 2

# Use mixed precision
--use_mixed_precision
```

**2. Poor Reconstruction Quality**
- Increase `num_epochs` for RVQ-VAE training
- Check normalization statistics match between training and inference
- Increase `latent_dim` or `num_embeddings`

**3. Generated Motions Lack Diversity**
- Increase `temperature` during generation (try 1.2-1.5)
- Lower `cond_scale` (try 2.0-3.0)
- Ensure training data has sufficient diversity

**4. Token Accuracy Plateaus**
- Try different learning rates
- Increase `num_layers` in transformer
- Increase training data augmentation

---

## Next Steps

1. **Start with the Starter Notebook**: Load the provided baseline models and understand the data format
2. **Experiment with Hyperparameters**: The defaults are good starting points, but competition-winning solutions often require tuning
3. **Focus on Hierarchical Token Accuracy**: This is 30% of your score
4. **Consider Novel Architectures**: The MoMask-style approach is a strong baseline, but innovation is encouraged!

---

*For questions, visit the competition forum or refer to the [MoMask paper](https://arxiv.org/abs/2312.00063) for theoretical background.*

