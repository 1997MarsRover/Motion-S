# Text-Motion Alignment Model

## Overview

The evaluation model measures how well generated motion semantically matches the input text. It maps both text and motion into a shared embedding space and computes similarity scores.

## Training Data

- **Dataset**: Training split only (12,467 samples)
- **Motion Features**: 263-dimensional motion features at 24 FPS
- **Text**: Sentence and gloss descriptions

## Model Details

| Component | Value |
|-----------|-------|
| Text Encoder | CLIP ViT-B/32 (frozen) |
| Motion Encoder | RVQ-VAE + Projection |
| Embedding Dim | 256 |
| Loss | InfoNCE Contrastive |

## Files Required

```
models/
├── participant_evaluator/
│   └── best_model.pth      # Alignment model weights
├── rvq_vae_best.pth        # RVQ-VAE for motion encoding
data/
└── motion_stats.npz        # Normalization statistics
```

## Usage: Calculate R-Precision

```python
python eval/test_r_precision.py \
    --model_path models/participant_evaluator/best_model.pth \
    --rvq_path models/rvq_vae_best.pth \
    --motion_dir data/motion-s_feats \
    --metadata_dir dataset \
    --num_samples 100 \
    --batch_size 32
```

## Output Metrics

| Metric | Description |
|--------|-------------|
| R@1 | % of times correct motion ranked #1 among 32 candidates |
| R@2 | % ranked in top 2 |
| R@3 | % ranked in top 3 |
| Matching Score | Average cosine similarity (0-1) |

## Integration Example

```python
from eval.train_evaluator import TextMotionAlignmentModel
from quantization.encoder_rvq_vae import load_rvq_vae

# Load models
rvq_vae, _ = load_rvq_vae("models/rvq_vae_best.pth")
model = TextMotionAlignmentModel(rvq_vae=rvq_vae, ...)
model.load_state_dict(checkpoint['model_state_dict'])

# Encode
text_emb = model.encode_text(["hello world"])
motion_emb = model.encode_motion(motion_tensor)

# Similarity
score = F.cosine_similarity(text_emb, motion_emb)
```
