# API Reference: Sign Language Motion Generation

Quick reference for all major functions and classes in the competition codebase.

---

## 🎬 Motion Processing Module

### `process_bvh_motion`

```python
from tools.motion_process import process_bvh_motion

features = process_bvh_motion(
    filepath="path/to/motion.bvh",  # Path to BVH file
    now_fps=24,                      # Original BVH frame rate
    target_fps=30,                   # Target output frame rate
    feet_thre=0.11,                  # Foot contact detection threshold
    shift_one_frame=False,           # Skip first frame
    contact_joint_names=None,        # Custom contact joint names
    face_joint_names=None            # Custom face direction joint names
)
# Returns: (N-1, 668) numpy array of motion features
```

### `batch_process_stitched_bvh`

```python
from tools.motion_process import batch_process_stitched_bvh

batch_process_stitched_bvh(
    src_root="dataset",              # Source directory with sentence folders
    tgt_root="data/motion-s_feats",  # Target directory for numpy files
    now_fps=24,                      # Original BVH frame rate
    target_fps=30,                   # Target frame rate
    feet_thre=0.11,                  # Foot contact threshold
    shift_one_frame=False,           # Skip first frame
    overwrite=False                  # Overwrite existing files
)
```

### Feature Dimensions Breakdown

```python
# Total: 668 dimensions per frame
features = {
    'root_rot_vel': 1,           # Root rotation velocity (Y-axis)
    'root_lin_vel': 2,           # Root linear velocity (X, Z)
    'root_height': 1,            # Root Y position
    'joint_rotations': 52 * 6,   # 6D continuous rotation (312)
    'joint_positions': 52 * 3,   # Root-invariant positions (156)
    'joint_velocities': 52 * 3,  # Joint velocities (156)
    'foot_contacts': 4           # Binary foot contact labels
}
# Total: 1 + 2 + 1 + 312 + 156 + 156 + 4 = 668
```

---

## 📦 Quantization Module

### `RVQVAE`

```python
from quantization.encoder_rvq_vae import RVQVAE

model = RVQVAE(
    input_dim=668,          # Motion feature dimension
    output_dim=668,         # Same as input for autoencoder
    latent_dim=256,         # Codebook embedding dimension
    downsampling_ratio=4,   # Temporal compression factor
    num_layers=4,           # Encoder/decoder conv layers
    hidden_dim=512,         # Conv hidden dimension
    num_quantizers=6,       # Number of RVQ layers (V+1)
    num_embeddings=512,     # Codebook size per layer
    commitment_cost=1.0,    # VQ commitment loss weight
    decay=0.99,             # EMA decay for codebook updates
    quantization_dropout=0.2  # Dropout for residual layers
)
```

**Methods:**

| Method | Input | Output | Description |
|--------|-------|--------|-------------|
| `forward(x)` | `(B, D, N)` | `reconstructed, tokens, loss` | Full forward pass |
| `encode_to_tokens(x)` | `(B, D, N)` | `List[(B, n)]` | Encode to discrete tokens |
| `decode_from_tokens(tokens)` | `List[(B, n)]` | `(B, D, N)` | Decode tokens to motion |

---

### Tokenization Functions

```python
from quantization.encoder_rvq_vae import (
    encode_motion_to_tokens,
    decode_tokens_to_motion,
    load_rvq_vae
)
```

#### `encode_motion_to_tokens`
```python
tokens = encode_motion_to_tokens(
    features,    # (N, D) numpy array - normalized motion
    model,       # RVQVAE model
    device='cuda'
)
# Returns: List of (n,) numpy arrays, one per layer
```

#### `decode_tokens_to_motion`
```python
motion = decode_tokens_to_motion(
    tokens,      # List of (n,) numpy arrays
    model,       # RVQVAE model
    device='cuda'
)
# Returns: (N, D) numpy array
```

#### `load_rvq_vae`
```python
model, config = load_rvq_vae(
    checkpoint_path="models/rvq_vae_best.pth",
    device='cuda'
)
```

---

## 🤖 Transformer Module

### `MaskTransformer`

```python
from transformer.mask_transformer import MaskTransformer

model = MaskTransformer(
    num_tokens=512,         # Vocabulary size (codebook size)
    code_dim=256,           # Token embedding dimension
    latent_dim=384,         # Transformer hidden dimension
    ff_size=1024,           # Feedforward dimension
    num_layers=8,           # Number of transformer layers
    num_heads=6,            # Number of attention heads
    dropout=0.1,            # Dropout probability
    clip_dim=512,           # CLIP embedding dimension
    clip_version="ViT-B/32",# CLIP model version
    cond_drop_prob=0.1,     # CFG training dropout
    device="cuda",
    max_seq_len=200         # Maximum sequence length
)
```

**Methods:**

| Method | Description |
|--------|-------------|
| `forward(motion_ids, texts, m_lens)` | Training forward with masking |
| `generate(texts, m_lens, ...)` | Generate tokens from text |
| `parameters_wo_clip()` | Get trainable parameters (excluding CLIP) |

---

### `ResidualTransformer`

```python
from transformer.residual_transformer import ResidualTransformer

model = ResidualTransformer(
    num_tokens=512,         # Vocabulary size
    code_dim=256,           # Token embedding dimension
    num_quantizers=6,       # Total RVQ layers
    latent_dim=384,         # Transformer hidden dimension
    ff_size=1024,           # Feedforward dimension
    num_layers=8,           # Number of layers
    num_heads=6,            # Number of heads
    share_weight=True       # Share weights across layers
)
```

**Methods:**

| Method | Description |
|--------|-------------|
| `forward(prev_tokens, target_tokens, layer_idx, texts, m_lens, vq_model)` | Training forward |
| `generate_layer(prev_tokens, layer_idx, texts, m_lens, vq_model)` | Generate one layer |

---

## 🎬 Generation Module

### `generate_motion`

```python
from transformer.generate import generate_motion

motions = generate_motion(
    texts,                  # List[str] - text prompts
    transformer,            # MaskTransformer model
    vq_model,               # RVQVAE model
    mean,                   # (D,) normalization mean
    std,                    # (D,) normalization std
    motion_lengths=None,    # List[int] - target lengths in tokens
    timesteps=10,           # Number of demasking steps
    cond_scale=4.0,         # CFG guidance scale
    temperature=1.0,        # Sampling temperature
    topk_filter_thres=0.9,  # Top-k filtering threshold
    device='cuda',
    residual_transformer=None,  # Optional ResidualTransformer
    use_all_layers=True     # Use all RVQ layers
)
# Returns: List[(N, D)] numpy arrays
```

### `generate_hierarchical_tokens`

```python
from transformer.generate import generate_hierarchical_tokens

all_tokens = generate_hierarchical_tokens(
    base_transformer,       # MaskTransformer
    residual_transformer,   # ResidualTransformer (optional)
    texts,                  # List[str]
    m_lens,                 # torch.Tensor (B,)
    vq_model,               # RVQVAE
    num_quantizers=6,       # Total layers
    base_timesteps=10,      # Demasking steps for base
    base_cond_scale=4.0,    # CFG for base
    res_cond_scale=5.0      # CFG for residual
)
# Returns: List[torch.Tensor] - 6 tensors of shape (B, seq_len)
```

### `load_models`

```python
from transformer.generate import load_models

transformer, vq_model, train_args = load_models(
    transformer_path="checkpoint.pth",
    vq_path="rvq_vae.pth",
    device='cuda'
)
```

---

## 📊 Evaluation Module

### Metric Functions

```python
from transformer.evaluation_metrics import (
    compute_fid,
    compute_diversity_metric,
    compute_r_precision_metric,
    compute_matching_score_metric,
    compute_multimodality_metric,
    MotionFeatureExtractor
)
```

#### `MotionFeatureExtractor`
```python
extractor = MotionFeatureExtractor(
    input_dim=668,          # Motion dimension
    feature_dim=512,        # Output feature dimension
    device='cuda'
)

features = extractor.extract_features(
    motions,                # (N, T, D) or (N, D) numpy array
    lengths=None            # Optional (N,) array
)
# Returns: (N, 512) numpy array
```

#### `compute_fid`
```python
fid = compute_fid(
    generated_motions,      # List[(T, D)] numpy arrays
    real_motions,           # List[(T, D)] numpy arrays
    feature_extractor,      # MotionFeatureExtractor
    lengths_gen=None,       # Optional List[int]
    lengths_real=None       # Optional List[int]
)
# Returns: float (lower is better)
```

#### `compute_diversity_metric`
```python
diversity = compute_diversity_metric(
    generated_motions,      # List[(T, D)] numpy arrays
    feature_extractor,      # MotionFeatureExtractor
    lengths=None,           # Optional List[int]
    diversity_times=300     # Number of random pairs
)
# Returns: float (higher is better)
```

#### `compute_r_precision_metric`
```python
top1, top2, top3 = compute_r_precision_metric(
    generated_motions,      # List[(T, D)]
    texts,                  # List[str]
    text_embeddings,        # (N, D) numpy array
    motion_embeddings,      # (N, D) numpy array
    feature_extractor,      # MotionFeatureExtractor
    lengths=None,           # Optional List[int]
    top_k=3                 # Max k for precision
)
# Returns: (float, float, float) - precision at k=1,2,3
```

---

## 📂 Dataset Module

### `TokenizedMotionDataset`

```python
from transformer.train_transformer import TokenizedMotionDataset

dataset = TokenizedMotionDataset(
    token_data,             # Dict[str, {tokens, sentence, gloss}]
    text_source='sentence', # 'sentence' or 'gloss'
    max_token_len=200,      # Maximum sequence length
    min_token_len=6,        # Minimum sequence length
    return_all_layers=True  # Return all RVQ layers
)
```

### `SignMotionDataset`

```python
from transformer.dataset import SignMotionDataset

dataset = SignMotionDataset(
    motion_dir="data/motion-s_feats",
    metadata_dir="dataset",
    mean=mean,              # (D,) normalization mean
    std=std,                # (D,) normalization std
    split_file=None,        # Optional path to split file
    max_motion_length=320,  # Maximum frames
    min_motion_length=24,   # Minimum frames
    unit_length=4,          # Divisibility factor
    text_source='sentence', # 'sentence' or 'gloss'
    cache_data=True         # Cache in memory
)
```

---

## 🛠️ Utility Functions

### `lengths_to_mask`
```python
from transformer.mask_transformer import lengths_to_mask

mask = lengths_to_mask(
    lengths,    # (B,) tensor
    max_len     # int
)
# Returns: (B, max_len) boolean tensor (True = valid)
```

### `parse_metadata`
```python
from transformer.dataset import parse_metadata

metadata = parse_metadata("dataset/sentence_001/metadata.txt")
# Returns: {'sentence': '...', 'gloss': '...'}
```

---

## 📋 Training Commands

### Feature Extraction (BVH → Motion Features)
```bash
cd tools
python motion_process.py \
    --src ../dataset \
    --tgt ../data/motion-s_feats \
    --now-fps 24 \
    --target-fps 30 \
    --mode stitched
```

### RVQ-VAE
```bash
python -m quantization.train_rvq_vae \
    --batch_summary data/motion-s_feats \
    --output_dir models \
    --latent_dim 256 \
    --num_quantizers 6 \
    --num_embeddings 512 \
    --batch_size 32 \
    --num_epochs 500
```

### Transformer
```bash
python -m transformer.train_transformer \
    --vq_path models/rvq_vae_best.pth \
    --motion_dir data/motion-s_feats \
    --metadata_dir dataset \
    --batch_size 32 \
    --epochs 500 \
    --text_source gloss
```

### Generation
```bash
python -m transformer.generate \
    --transformer_path transformer_checkpoints/best_model.pth \
    --vq_path models/rvq_vae_best.pth \
    --text "HELLO HOW YOU TODAY" \
    --motion_length 40 \
    --output_path output.npy
```

---

## 🔧 Key Configuration

### Model Config (from checkpoint)
```python
checkpoint = torch.load("models/rvq_vae_best.pth")
config = checkpoint.get('config', {})

input_dim = config.get('input_dim', 668)
latent_dim = config.get('latent_dim', 256)
num_embeddings = config.get('num_embeddings', 512)
num_quantizers = config.get('num_quantizers', 6)
downsampling_ratio = config.get('downsampling_ratio', 4)
```

### Training Args (from checkpoint)
```python
checkpoint = torch.load("transformer_checkpoints/best_model.pth")

# Load args.json from same directory
import json
with open("transformer_checkpoints/args.json") as f:
    train_args = json.load(f)

latent_dim = train_args.get('latent_dim', 384)
num_layers = train_args.get('num_layers', 8)
num_heads = train_args.get('num_heads', 6)
```

---

## 📝 Common Patterns

### Complete Inference Pipeline
```python
import numpy as np
import torch
from transformer.generate import generate_motion, load_models

# 1. Load models
transformer, vq_model, _ = load_models(
    "transformer_checkpoints/best_model.pth",
    "models/rvq_vae_best.pth"
)

# 2. Load normalization
norm = np.load("data/motion-s_feats/normalization.npz")

# 3. Generate
motions = generate_motion(
    texts=["HELLO HOW YOU TODAY"],
    transformer=transformer,
    vq_model=vq_model,
    mean=norm['mean'],
    std=norm['std'],
    motion_lengths=[40],
    timesteps=10,
    cond_scale=4.0
)

# 4. Save
np.save("generated.npy", motions[0])
```

### Custom Evaluation Loop
```python
from transformer.evaluation_metrics import (
    compute_fid, compute_diversity_metric, MotionFeatureExtractor
)

# Create extractor
extractor = MotionFeatureExtractor(668, 512, 'cuda')

# Generate multiple samples
generated = []
ground_truth = []
for batch in test_loader:
    texts, gt_motion, lengths = batch
    gen_motion = generate_motion(texts, ...)
    generated.extend(gen_motion)
    ground_truth.extend([gt.numpy() for gt in gt_motion])

# Compute metrics
fid = compute_fid(generated, ground_truth, extractor)
diversity = compute_diversity_metric(generated, extractor)

print(f"FID: {fid:.4f}, Diversity: {diversity:.4f}")
```

