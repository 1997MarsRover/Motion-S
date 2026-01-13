# 🚀 Sign Language Motion Generation: Starter Notebook Guide

Welcome to the **Sign Language Motion Generation Competition**! This guide will help you understand the training pipeline and get started quickly with your first submission.

---

## 🎯 Competition Goal

**Input**: Glossified text (KSL syntax)
```
"HELLO HOW YOU TODAY"
```

**Output**: Hierarchical motion tokens (6 layers)
```python
{
    "base_layer":    [342, 127, 891, 445, 223, 156, 789],
    "residual_l1":   [89, 234, 567, 123, 445, 678, 234],
    "residual_l2":   [12, 67, 234, 89, 156, 234, 67],
    "residual_l3":   [45, 123, 67, 234, 67, 123, 89],
    "residual_l4":   [78, 234, 123, 67, 234, 89, 156],
    "residual_l5":   [23, 67, 89, 234, 123, 67, 234]
}
```

---

## 📦 Data Format

### Input Data Structure

```
dataset/
├── sentence_001/
│   └── metadata.txt       # Contains SENTENCE and GLOSS
├── sentence_002/
│   └── metadata.txt
└── ...

data/motion-s_feats/
├── sentence_001.npy       # Motion features (N, 668)
├── sentence_002.npy
├── normalization.npz      # mean and std for normalization
└── ...
```

### metadata.txt Format
```
SENTENCE: Hello, how are you today?
GLOSS: HELLO HOW YOU TODAY
```

### Motion Feature Dimensions (668-D)

Motion features are extracted from raw BVH files using `tools/motion_process.py`:

| Feature Group | Dimensions | Description |
|--------------|------------|-------------|
| Root rotation velocity | 1 | Angular velocity around Y-axis |
| Root linear velocity | 2 | X, Z velocity (horizontal plane) |
| Root height | 1 | Y position (height from ground) |
| Joint rotations (6D) | 52 × 6 = 312 | Continuous 6D rotation representation |
| Root-invariant positions | 52 × 3 = 156 | Local positions relative to root |
| Joint velocities | 52 × 3 = 156 | Velocity of each joint |
| Foot contacts | 4 | Binary contact labels (L/R ankle, L/R toe) |
| **Total** | **668** | Per-frame feature vector |

---

## 🔧 Pipeline Architecture

```
┌────────────────────────────────────────────────────────────────────┐
│                    THREE-STAGE APPROACH                            │
├────────────────────────────────────────────────────────────────────┤
│                                                                    │
│   STAGE 0: Feature Extraction (Preprocessing)                     │
│   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━                     │
│   Raw BVH files → Motion Features (668-D per frame)               │
│   Tool: tools/motion_process.py                                   │
│                                                                    │
│   STAGE 1: Motion Tokenization (RVQ-VAE)                          │
│   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━                          │
│   Motion (668-D, N frames) → Tokens (6 layers × N/4 tokens)       │
│                                                                    │
│   STAGE 2: Text-to-Token Generation                               │
│   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━                             │
│   Glossified Text → Base Tokens → Residual Tokens → Full Tokens   │
│                                                                    │
└────────────────────────────────────────────────────────────────────┘
```

---

## 💻 Quick Start Code

### Step 1: Load the Data

```python
import numpy as np
import torch
from pathlib import Path

# Load motion features
motion_dir = Path("data/motion-s_feats")
motion = np.load(motion_dir / "sentence_001.npy")  # (N, 668)
print(f"Motion shape: {motion.shape}")

# Load normalization stats
norm = np.load(motion_dir / "normalization.npz")
mean, std = norm['mean'], norm['std']

# Normalize
motion_norm = (motion - mean) / std
```

### Step 2: Load Pre-trained Models

```python
# Load RVQ-VAE for tokenization
from quantization.encoder_rvq_vae import RVQVAE

vq_checkpoint = torch.load("models/rvq_vae_best.pth", map_location="cuda")
vq_model = RVQVAE(
    input_dim=668,
    output_dim=668,
    latent_dim=256,
    num_quantizers=6,
    num_embeddings=512
)
vq_model.load_state_dict(vq_checkpoint['model_state_dict'])
vq_model.to("cuda")
vq_model.eval()
```

### Step 3: Tokenize Motion

```python
from quantization.encoder_rvq_vae import encode_motion_to_tokens

# Encode motion to tokens
tokens = encode_motion_to_tokens(motion_norm, vq_model, device="cuda")
print(f"Number of layers: {len(tokens)}")
print(f"Tokens per layer: {tokens[0].shape}")
print(f"Base layer tokens: {tokens[0][:10]}")  # First 10 tokens
```

### Step 4: Generate Motion from Text

```python
from transformer.generate import generate_motion, load_models

# Load transformer
transformer, vq_model, _ = load_models(
    transformer_path="transformer_checkpoints/best_model.pth",
    vq_path="models/rvq_vae_best.pth",
    device="cuda"
)

# Generate!
texts = ["HELLO HOW YOU TODAY"]
motions = generate_motion(
    texts=texts,
    transformer=transformer,
    vq_model=vq_model,
    mean=mean,
    std=std,
    motion_lengths=[40],  # tokens (= 160 frames at 4x downsample)
    timesteps=10,
    cond_scale=4.0
)

print(f"Generated motion shape: {motions[0].shape}")
np.save("my_first_generation.npy", motions[0])
```

### Step 5: Visualize Generated Motion

```bash
# Create animated GIF/MP4 from generated motion
python scripts/visualize_motion.py \
    --input my_first_generation.npy \
    --output my_first_generation.gif \
    --grid \
    --fps 30
```

This creates:
- `my_first_generation.gif` - Animated skeleton video
- `my_first_generation_frames.png` - Grid of key frames

---

## 🎬 Visualization

### Visualize Motion Files

Convert motion `.npy` files to animated skeleton videos:

```bash
# Basic usage - generates animated GIF
python scripts/visualize_motion.py --input generated_motion.npy

# With custom title and frame grid
python scripts/visualize_motion.py \
    --input generated_motion.npy \
    --output my_motion.gif \
    --title "HELLO HOW ARE YOU" \
    --grid \
    --fps 30

# Specify reference BVH for skeleton structure
python scripts/visualize_motion.py \
    --input generated_motion.npy \
    --bvh_path dataset/sentence_0001/sentence_0001.bvh
```

### Visualization Options

| Flag | Description | Default |
|------|-------------|---------|
| `--input` / `-i` | Input .npy motion file | Required |
| `--output` / `-o` | Output video path | `<input>.mp4` |
| `--bvh_path` | Reference BVH for skeleton | Auto-detected |
| `--norm_path` | Normalization.npz (if needed) | None |
| `--fps` | Frame rate | 30 |
| `--title` | Video title | Filename |
| `--grid` | Also save frame grid PNG | False |
| `--grid_frames` | Frames in grid | 9 |

### Python API

```python
from scripts.visualize_motion import (
    load_motion_features,
    create_animation,
    create_frame_grid
)
from quantization.test_rvq_vae import reconstruct_positions_from_motion_process_features

# Load motion
features = load_motion_features("generated_motion.npy")

# Reconstruct 3D positions
positions, hierarchy, joint_names = reconstruct_positions_from_motion_process_features(
    features, 
    bvh_path="dataset/sentence_0001/sentence_0001.bvh"
)

# Create animation
create_animation(positions, hierarchy, joint_names, "output.gif", fps=30)

# Create frame grid
create_frame_grid(positions, hierarchy, "frames.png", num_frames=9)
```

---

## 🔄 Preprocessing: BVH to Features

If you have raw BVH files, convert them to motion features first:

### Process BVH Files
```bash
cd tools
python motion_process.py \
    --src ../dataset \
    --tgt ../data/motion-s_feats \
    --now-fps 24 \
    --target-fps 30 \
    --mode stitched
```

### What It Does
1. **Loads BVH** - Parses skeleton hierarchy and joint rotations
2. **Resamples** - Converts to target frame rate (e.g., 24fps → 30fps)
3. **Aligns to Floor** - Puts character on ground plane
4. **Normalizes Direction** - Rotates all poses to face Z+
5. **Extracts Features** - Computes 668-D feature vector per frame
6. **Detects Foot Contacts** - Binary labels for ground contact

### Python API
```python
from tools.motion_process import process_bvh_motion

# Process single BVH file
features = process_bvh_motion(
    filepath="dataset/1630/1630.bvh",
    now_fps=24,
    target_fps=30
)
print(f"Extracted features: {features.shape}")  # (N-1, 668)
```

---

## 🏋️ Training Your Own Models

### Train RVQ-VAE

```bash
python -m quantization.train_rvq_vae \
    --batch_summary data/motion-s_feats \
    --output_dir models \
    --num_epochs 500 \
    --batch_size 32
```

### Train Transformer

```bash
python -m transformer.train_transformer \
    --vq_path models/rvq_vae_best.pth \
    --motion_dir data/motion-s_feats \
    --metadata_dir dataset \
    --epochs 500 \
    --batch_size 32 \
    --text_source gloss  # Use "gloss" for KSL glossified text
```

### Train with Residual Transformer

```bash
python -m transformer.train_transformer \
    --vq_path models/rvq_vae_best.pth \
    --motion_dir data/motion-s_feats \
    --metadata_dir dataset \
    --train_residual \
    --epochs 500
```

---

## 📊 Key Metrics

| Metric | Formula | Target |
|--------|---------|--------|
| **Token Accuracy** | `correct_tokens / total_tokens` | Higher is better |
| **Reconstruction MSE** | `mean((pred - gt)²)` | Lower is better |
| **FID Score** | Frechet distance between distributions | Lower is better |
| **R-Precision** | Text-motion retrieval accuracy | Higher is better |

### Competition Scoring

```
Final Score = 0.30 × Hierarchical_Token_Accuracy
            + 0.25 × Motion_Reconstruction_Quality
            + 0.15 × Sequence_Coherence
            + 0.10 × Animation_Readiness
            + 0.10 × Linguistic_Accuracy
            + 0.10 × Innovation_Bonus
```

---

## 🎛️ Key Hyperparameters to Tune

### RVQ-VAE

| Parameter | Default | Try These |
|-----------|---------|-----------|
| `latent_dim` | 256 | 128, 384, 512 |
| `num_embeddings` | 512 | 256, 1024 |
| `num_quantizers` | 6 | 4, 8 |
| `lambda_vel` | 2.0 | 1.0, 3.0, 5.0 |

### Transformer

| Parameter | Default | Try These |
|-----------|---------|-----------|
| `latent_dim` | 384 | 256, 512, 768 |
| `num_layers` | 8 | 6, 10, 12 |
| `num_heads` | 6 | 4, 8 |
| `learning_rate` | 1e-4 | 5e-5, 2e-4 |
| `cond_scale` | 4.0 | 2.0, 6.0, 8.0 |

---

## 📁 File Structure

```
KaggleXsignvrse/
├── tools/
│   ├── motion_process.py        # BVH → Motion features extraction
│   ├── skeleton.py              # Skeleton forward kinematics
│   └── quaternion.py            # Quaternion utilities
├── scripts/
│   └── visualize_motion.py      # Motion → Animated GIF/MP4
├── quantization/
│   ├── encoder_rvq_vae.py       # RVQ-VAE model
│   ├── train_rvq_vae.py         # Training script
│   └── test_rvq_vae.py          # Testing script
├── transformer/
│   ├── mask_transformer.py      # Base transformer
│   ├── residual_transformer.py  # Residual transformer
│   ├── train_transformer.py     # Training script
│   ├── generate.py              # Generation utilities
│   ├── evaluation_metrics.py    # FID, R-Precision, etc.
│   ├── dataset.py               # Data loading
│   └── text_encoder.py          # CLIP text encoder
├── data/
│   └── motion-s_feats/          # Motion feature files (.npy)
│       └── normalization.npz    # mean, std for normalization
├── dataset/
│   └── sentence_*/
│       ├── sentence_*.bvh       # Stitched BVH file
│       └── metadata.txt         # SENTENCE and GLOSS
├── models/
│   └── rvq_vae_best.pth         # Trained RVQ-VAE
└── transformer_checkpoints/
    └── best_model.pth           # Trained transformer
```

---

## 🔬 Understanding KSL Glossification

### Glossification Rules

| Rule | English | KSL Gloss |
|------|---------|-----------|
| Word Order (SOV) | "I see the car" | "ME CAR SEE" |
| Drop Articles | "The book is on the table" | "BOOK TABLE ON" |
| Question Words Last | "Where are you going?" | "YOU GO WHERE" |
| Time Markers | "I will eat tomorrow" | "TOMORROW ME EAT" |
| Negation | "I don't understand" | "ME UNDERSTAND NOT" |

### Example Mappings

```python
examples = {
    "Hello, how are you today?": "HELLO HOW YOU TODAY",
    "I need to go to the hospital": "ME HOSPITAL GO NEED",
    "Thank you for your help": "THANK YOU HELP",
    "What is your name?": "YOUR NAME WHAT",
    "The children are playing": "CHILDREN PLAY",
}
```

---

## ⚡ Performance Tips

### Memory Optimization
```python
# Use gradient accumulation for larger effective batch sizes
--gradient_accumulation_steps 4

# Enable mixed precision training
--use_mixed_precision

# Reduce batch size if OOM
--batch_size 16
```

### Training Speed
```python
# Use multiple workers for data loading
--num_workers 4

# Cache tokenized data
--cache_dir data/tokenized_cache
```

### Generation Quality
```python
# More demasking steps = higher quality (but slower)
timesteps=15  # default 10

# Adjust CFG for quality vs diversity trade-off
cond_scale=6.0  # higher = more text-aligned, less diverse
temperature=0.8  # lower = more deterministic
```

---

## 🏆 Winning Strategies

1. **Focus on Base Layer First**: It's 40% of the token accuracy score
2. **Experiment with Text Encoders**: Try different CLIP models or fine-tune
3. **Data Augmentation**: Temporal scaling, noise injection
4. **Ensemble Methods**: Combine multiple model predictions
5. **Architecture Innovation**: Novel attention mechanisms, different conditioning strategies
6. **Loss Function Design**: Custom losses for sign language characteristics

---

## 📚 Resources

- **MoMask Paper**: [arXiv:2312.00063](https://arxiv.org/abs/2312.00063)
- **CLIP Paper**: [arXiv:2103.00020](https://arxiv.org/abs/2103.00020)
- **VQ-VAE Paper**: [arXiv:1711.00937](https://arxiv.org/abs/1711.00937)

---

## 🆘 Getting Help

- **Competition Forum**: Post questions and discuss approaches
- **Dataset Issues**: Contact competition organizers
- **Code Bugs**: Check GitHub issues

---

Good luck, and let's make sign language AI accessible to everyone! 🤟

