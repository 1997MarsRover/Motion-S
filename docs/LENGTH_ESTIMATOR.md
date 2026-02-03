

## Overview

The **Length Estimator** is a neural network module that predicts the appropriate motion sequence length from text descriptions. It's used in the text-to-motion generation pipeline to automatically determine how long a generated motion should be based on the input text.

**Location:** `mogen/length_estimator.py`

---

## Purpose

When generating sign language motion from text, you need to know how long the motion sequence should be. The Length Estimator solves this by:
1. Taking a text prompt (e.g., "Hello, how are you?")
2. Encoding it with CLIP
3. Predicting a discrete length bin via an MLP
4. Converting the bin to a token count

This follows the **MoMask approach** where length prediction is treated as a classification task over discrete bins.

---

## Architecture

```
CLIP text embedding (512) → MLP → Length bin logits (num_bins)
```

The MLP structure from `mogen/length_estimator.py`:

```32:91:mogen/length_estimator.py
class LengthEstimator(nn.Module):
    """
    Neural network to predict motion sequence length from text embeddings.
    
    Architecture (following MoMask):
        CLIP embedding (512) → MLP → Length bin logits (num_bins)
    ...
        # MLP following MoMask architecture
        self.net = nn.Sequential(
            nn.Linear(clip_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(dropout),
            
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(dropout),
            
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.LayerNorm(hidden_dim // 4),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Linear(hidden_dim // 4, num_bins)
        )
```

---

## Configuration

From `configs/length_estimator.json`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `hidden_dim` | 512 | Hidden layer dimension |
| `num_bins` | 50 | Number of discrete length bins |
| `min_length` | 40 | Minimum token length |
| `max_length` | 800 | Maximum token length |
| `clip_version` | ViT-B/32 | CLIP model variant |
| `dropout` | 0.3 | Dropout rate |

---

## Prediction Modes

The model supports 3 prediction modes:

| Mode | Description |
|------|-------------|
| `'sample'` | **Stochastic** - samples from the predicted distribution (more diverse) |
| `'argmax'` | **Deterministic** - takes the most likely bin |
| `'mean'` | **Expected value** - weighted average of all bins |

---

## Usage

### Loading a Trained Model

```python
from mogen.length_estimator import LengthEstimator, load_length_estimator

# Load trained estimator
estimator, config = load_length_estimator("models/length_estimator_best.pth", device)
```

### Estimating Lengths

```python
# With CLIP model
token_lengths = estimator.estimate_lengths(
    texts=["Hello, how are you?"],
    clip_model=clip_model,
    mode='sample',          # or 'argmax', 'mean'
    temperature=1.0
)
# Returns: [42]  (list of token counts)
```

### Convenience Wrapper

```python
from mogen.length_estimator import LengthEstimatorWithCLIP

# Combined module for end-to-end inference
combined = LengthEstimatorWithCLIP(length_estimator, clip_model)
lengths = combined.estimate(["Hello"], mode='sample')
```

---

## Where It's Used

### 1. `mogen/generate.py` - Main Generation Script

Used for automatic length prediction during motion generation:

```python
# Load (optional)
if args.length_estimator_path:
    length_estimator, config = load_length_estimator(args.length_estimator_path, device)

# Use neural prediction
motion_lengths = estimate_motion_length_neural(
    texts=texts,
    length_estimator=length_estimator,
    clip_model=clip_model,
    ...
)
```

CLI usage:
```bash
python -m mogen.generate \
    --transformer_path transformer_checkpoints/best_model.pth \
    --vq_path models/rvq_vae_best.pth \
    --length_estimator_path models/length_estimator_best.pth \
    --text "Hello, how are you?"
```

### 2. `scripts/generate_submission.py` - Submission Generation

```python
from mogen.length_estimator import load_length_estimator

# Load
length_estimator, _ = load_length_estimator(args.length_estimator_path, device)
clip_model = transformer.text_encoder.clip_model

# Estimate per sequence
m_len = estimate_motion_length(text, length_estimator, clip_model, default_length=50)
```

### 3. Fallback Behavior

When no length estimator is available, the system falls back to a **word-count heuristic** in `mogen/generate.py`:

```65:73:mogen/generate.py
def estimate_motion_length_from_text(
    texts: List[str],
    min_tokens: int = 40,
    max_tokens: Optional[int] = None,
    words_per_second: float = 0.8,  # Sign language is much slower than speech
    fps: int = 30,
    downsampling_ratio: int = 4,
    base_duration: float = 2.0  # Base time for motion setup/transitions
) -> List[int]:
```

---

## Training

Use `mogen/train_length.py` to train a new length estimator:

```bash
python -m mogen.train_length \
    --motion_dir data/motion-s_feats \
    --metadata_dir dataset \
    --epochs 100 \
    --batch_size 64 \
    --text_source both
```

Key training metrics:
- **Loss**: Cross-entropy classification loss
- **Accuracy**: Exact bin match rate
- **MAE**: Mean Absolute Error in tokens (primary metric for model selection)
- **Correlation**: Correlation between predicted and actual lengths

---

## Summary

| File | Purpose |
|------|---------|
| `mogen/length_estimator.py` | Model definition + inference functions |
| `mogen/train_length.py` | Training script |
| `configs/length_estimator.json` | Configuration |
| `mogen/generate.py` | Uses for generation |
| `scripts/generate_submission.py` | Uses for Kaggle submission |