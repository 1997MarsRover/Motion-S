# Transformer Implementation Comparison: Mask vs Residual & Our Code vs MoMask

## Overview

This document provides a comprehensive comparison between:
1. **Mask Transformer** vs **Residual Transformer** - different roles in hierarchical motion generation
2. **Our Implementation** vs **MoMask Original** - architectural and training differences
3. **Training Strategies** - how each model is trained
4. **Evaluation During Training** - validation and metrics

---

## 1. Mask Transformer vs Residual Transformer

### Purpose and Role

| Aspect | Mask Transformer | Residual Transformer |
|--------|-----------------|---------------------|
| **Primary Role** | Generate **base layer** tokens (layer 0) | Generate **residual layer** tokens (layers 1-5) |
| **Input** | MASK tokens + text condition | Previous layer tokens + text condition |
| **Output** | Base quantized motion tokens | Residual refinement tokens |
| **Generation Process** | Iterative demasking (10+ steps) | Single-pass prediction per layer |
| **Training Target** | Predict masked tokens | Predict next layer tokens |
| **Importance** | Captures overall motion structure | Adds fine-grained details |

### Architecture Comparison

#### Mask Transformer (`transformer/mask_transformer.py`)

```python
MaskTransformer:
├── Token Embedding: num_tokens + 2 (MASK + PAD)
├── Input Process: code_dim → latent_dim
├── Positional Encoding: Sinusoidal
├── CLIP Text Encoder: Frozen ViT-B/32
├── Text Projector: clip_dim → latent_dim
├── Transformer Encoder: 8 layers, 6 heads
└── Output Process: latent_dim → num_tokens

Key Features:
- MASK token (id=num_tokens) for masking
- PAD token (id=num_tokens+1) for padding
- In-context conditioning (text + motion concatenation)
- Cosine noise schedule: cos(πt/2)
- BERT-style masking: 80% MASK, 10% random, 10% keep
- Classifier-free guidance support
```

#### Residual Transformer (`transformer/residual_transformer.py`)

```python
ResidualTransformer:
├── Token Embedding: num_tokens + 1 (PAD only, no MASK)
├── Layer Embedding: num_quantizers - 1 (layer indicator)
├── Input Process: code_dim → latent_dim
├── Positional Encoding: Sinusoidal
├── CLIP Text Encoder: Frozen ViT-B/32
├── Text Projector: clip_dim → latent_dim
├── Transformer Encoder: 8 layers, 6 heads
└── Output Process: latent_dim → num_tokens

Key Features:
- Layer indicator embedding (which layer to predict)
- Previous layer token summing (from VQ codebooks)
- Share weights across layers (optional)
- Single-pass generation per layer
- Classifier-free guidance support
```

### Generation Process Comparison

#### Mask Transformer Generation (Iterative Demasking)

```python
def generate(texts, m_lens, timesteps=10):
    # Step 1: Initialize with all MASK tokens
    ids = MASK_TOKEN * ones(B, max_len)
    
    # Step 2: Iterative demasking
    for step in range(timesteps):
        # Get mask probability from cosine schedule
        t = step / timesteps
        mask_prob = cos(π * t / 2)
        
        # Determine which tokens to unmask
        num_to_mask = round(mask_prob * length)
        
        # Forward pass with CFG
        logits = forward_with_cfg(ids, cond_emb, cond_scale=4.0)
        
        # Sample from logits
        probs = softmax(filtered_logits / temperature)
        pred_ids = multinomial(probs)
        
        # Update tokens with highest confidence
        ids = update_most_confident_tokens(ids, pred_ids, scores)
    
    return ids  # Base layer tokens
```

#### Residual Transformer Generation (Progressive Layers)

```python
def generate_hierarchical(texts, m_lens, base_tokens):
    all_tokens = [base_tokens]  # Start with base layer
    
    # Progressively predict residual layers
    for layer_idx in range(1, num_quantizers):
        # Sum embeddings from previous layers
        prev_emb = sum_codebook_embeddings(all_tokens[:layer_idx])
        
        # Single forward pass with CFG
        logits = forward_with_cfg(prev_emb, layer_idx, cond_emb, cond_scale=5.0)
        
        # Sample from logits
        pred_ids = sample_tokens(logits, temperature=1.0)
        
        all_tokens.append(pred_ids)
    
    return all_tokens  # All 6 layers
```

### Key Architectural Differences

| Feature | Mask Transformer | Residual Transformer |
|---------|-----------------|---------------------|
| **Special Tokens** | MASK + PAD | PAD only |
| **Layer Embedding** | No | Yes (layer indicator) |
| **Input Strategy** | Masked tokens | Previous layer sum |
| **Generation Steps** | Multiple (10-20) | Single per layer |
| **Weight Sharing** | N/A | Optional (share_weight) |
| **Noise Schedule** | Cosine schedule | N/A |
| **BERT Masking** | 80/10/10 strategy | N/A |

---

## 2. Our Implementation vs MoMask Original

### Our Implementation Structure

```
transformer/
├── mask_transformer.py      # MaskTransformer class
├── residual_transformer.py  # ResidualTransformer class
├── train_transformer.py     # Training script (supports both)
├── generate.py              # Generation script
├── text_encoder.py          # CLIP encoder wrapper
├── evaluation_metrics.py    # FID, R-Precision, etc.
└── dataset.py               # Data loading utilities
```

### MoMask Original Structure

```
momask-codes/
├── models/
│   └── mask_transformer/
│       ├── transformer.py         # MaskTransformer + ResidualTransformer
│       └── transformer_trainer.py  # Training with evaluation
├── train_t2m_transformer.py       # Mask Transformer training
├── train_res_transformer.py       # Residual Transformer training
├── eval_t2m_trans_res.py          # Full evaluation script
└── utils/
    └── eval_t2m.py                # Evaluation utilities
```

### Architecture Parameter Comparison

| Parameter | Our Implementation | MoMask Original |
|-----------|-------------------|-----------------|
| **Latent Dim** | 384 | 384 |
| **FF Size** | 1024 | 1024 |
| **Layers** | 8 | 6 (HumanML3D/KIT) |
| **Heads** | 6 | 6 |
| **Dropout** | 0.1 | 0.1 |
| **Cond Drop Prob** | 0.1 | 0.1 |
| **CLIP Version** | ViT-B/32 | ViT-B/32 |
| **Code Dim** | 256 (from VQ) | Variable |
| **Num Quantizers** | 6 | 6 |

### Key Implementation Differences

| Aspect | Our Implementation | MoMask Original |
|--------|-------------------|-----------------|
| **VQ Integration** | RVQVAE from `quantization/` | Custom RVQVAE |
| **Training** | Joint or separate | Separate scripts |
| **Text Encoding** | CLIPTextEncoder wrapper | Direct CLIP usage |
| **Validation** | Token-level + motion generation | Full metrics during training |
| **Logging** | WandB + TensorBoard | TensorBoard |
| **Checkpointing** | Joint model save | Separate saves |

---

## 3. Training Strategies Comparison

### Our Mask Transformer Training (`train_transformer.py`)

```python
# Training Loop
for epoch in range(epochs):
    for texts, tokens, lengths in dataloader:
        # Extract base layer tokens
        base_tokens = tokens[:, 0, :]  # (B, seq_len)
        
        # Forward pass with random masking
        loss, pred_ids, acc = model(base_tokens, texts, lengths)
        
        # Backward pass
        loss.backward()
        clip_grad_norm_(model.parameters_wo_clip(), 1.0)
        optimizer.step()

Training Features:
- Cosine noise schedule for mask ratio
- BERT-style masking (80% MASK, 10% random, 10% keep)
- Classifier-free guidance training (10% condition dropout)
- AdamW optimizer with warmup + cosine decay
- Gradient clipping (max_norm=1.0)
```

### Our Residual Transformer Training

```python
# Training Loop (when --train_residual is set)
for epoch in range(epochs):
    for texts, tokens, lengths in dataloader:
        # Train base transformer
        base_loss, _, _ = base_model(tokens[:, 0, :], texts, lengths)
        
        # Train residual transformer
        layer_idx = random.randint(1, num_quantizers - 1)
        prev_layer_tokens = [tokens[:, i, :] for i in range(layer_idx)]
        target_tokens = tokens[:, layer_idx, :]
        
        res_loss, _, _ = residual_model(
            prev_layer_tokens, target_tokens, layer_idx,
            texts, lengths, vq_model
        )

Training Features:
- Random layer selection per batch
- Previous layer embedding summation
- Layer indicator conditioning
- Optional weight sharing across layers
```

### MoMask Training Approach

```python
# From train_t2m_transformer.py
trainer = MaskTransformerTrainer(opt, t2m_transformer, vq_model)
trainer.train(train_loader, val_loader, eval_val_loader, 
              eval_wrapper=eval_wrapper, plot_eval=plot_t2m)

# From train_res_transformer.py
trainer = ResidualTransformerTrainer(opt, res_transformer, vq_model)
trainer.train(train_loader, val_loader, eval_val_loader,
              eval_wrapper=eval_wrapper, plot_eval=plot_t2m)

MoMask Training Features:
- Separate training scripts for each transformer
- EvaluatorModelWrapper for comprehensive metrics
- Periodic motion generation and visualization
- FID-based model selection (net_best_fid.tar)
```

### Training Parameters Comparison

| Parameter | Our Implementation | MoMask Original |
|-----------|-------------------|-----------------|
| **Batch Size** | 64 | Variable |
| **Learning Rate** | 2e-4 (base), 1e-4 (residual) | Variable |
| **Weight Decay** | 0.01 | 0.0 typically |
| **Warmup Epochs** | 10 | Variable |
| **Scheduler** | Cosine decay | StepLR typically |
| **Gradient Clip** | 1.0 | Not specified |
| **Epochs** | 500 | 300+ typically |

---

## 4. Evaluation During Training

### Our Current Validation

```python
# From train_transformer.py
@torch.no_grad()
def validate(model, dataloader, device, epoch, writer, vq_model, ...):
    """
    Metrics computed:
    - Token-level loss (cross-entropy on masked tokens)
    - Token-level accuracy (on masked tokens)
    - Motion MSE/MAE (optional, if generate_motions=True)
    """
    for texts, tokens, lengths in dataloader:
        # Token-level metrics
        loss, pred_ids, acc = model(base_tokens, texts, lengths)
        
        # Optional: Motion generation metrics
        if generate_motions and vq_model:
            gen_tokens = model.generate(texts, lengths, timesteps=10)
            gen_motions = vq_model.decode(gen_tokens)
            # Compute MSE, MAE, RMSE
```

**Current Validation Metrics:**
| Metric | Description | Computed |
|--------|-------------|----------|
| Loss | Cross-entropy on masked tokens | ✅ Yes |
| Accuracy | Token prediction accuracy | ✅ Yes |
| Motion MSE | Mean squared error vs ground truth | ⚠️ Optional |
| Motion MAE | Mean absolute error vs ground truth | ⚠️ Optional |
| FID | Frechet Inception Distance | ❌ No |
| R-Precision | Text-motion retrieval accuracy | ❌ No |
| Diversity | Motion variation | ❌ No |
| Multimodality | Same-text variation | ❌ No |
| Matching Score | Semantic alignment | ❌ No |

### MoMask Evaluation Approach

```python
# From eval_t2m_trans_res.py
repeat_time = 20
for i in range(repeat_time):
    best_fid, best_div, Rprecision, best_matching, best_mm = \
        eval_t2m.evaluation_mask_transformer_test_plus_res(
            eval_val_loader, vq_model, res_model, t2m_transformer,
            i, eval_wrapper=eval_wrapper,
            time_steps=opt.time_steps, cond_scale=opt.cond_scale,
            temperature=opt.temperature, topkr=opt.topkr,
            force_mask=opt.force_mask, cal_mm=True
        )

# Compute statistics with confidence intervals
msg = f"FID: {np.mean(fid):.3f}, conf. {np.std(fid)*1.96/np.sqrt(20):.3f}\n"
      f"Diversity: {np.mean(div):.3f}, conf. {np.std(div)*1.96/np.sqrt(20):.3f}\n"
      f"TOP1: {np.mean(top1):.3f}, TOP2: {np.mean(top2):.3f}, TOP3: {np.mean(top3):.3f}\n"
      f"Matching: {np.mean(matching):.3f}\n"
      f"Multimodality: {np.mean(mm):.3f}\n"
```

**MoMask Evaluation Metrics:**
| Metric | Description | Direction |
|--------|-------------|-----------|
| FID | Distribution similarity to real motions | Lower ↓ better |
| Diversity | Average pairwise distance between motions | Higher ↑ better |
| R-Precision (Top-1/2/3) | Text-motion retrieval accuracy | Higher ↑ better |
| Matching Score | Distance between paired text-motion | Lower ↓ better |
| Multimodality | Variation from same text prompt | Higher ↑ better |

### Our Evaluation Metrics Module (`evaluation_metrics.py`)

```python
# Available functions
calculate_frechet_distance(mu1, sigma1, mu2, sigma2)  # FID
calculate_R_precision(text_emb, motion_emb, top_k=3)  # R-Precision
calculate_diversity(activations, diversity_times=300)  # Diversity
calculate_multimodality(activations, mm_times=10)     # Multimodality
calculate_matching_score(text_emb, motion_emb)        # Matching

# Feature extraction
MotionFeatureExtractor(input_dim, feature_dim=512)
    .extract_features(motions, lengths)

# High-level functions
compute_fid(generated_motions, real_motions, extractor)
compute_diversity_metric(generated_motions, extractor)
compute_r_precision_metric(generated_motions, texts, text_emb, extractor)
compute_matching_score_metric(generated_motions, texts, text_emb, extractor)
compute_multimodality_metric(motions_per_text, extractor)
```

### Our Evaluation Wrapper (`transformer/eval_wrapper.py`)

**NEW: Fully Integrated Comprehensive Evaluation**

```python
# Usage in training
evaluator = EvaluationWrapper(
    motion_dim=668,    # Motion feature dimension
    feature_dim=512,   # Feature extraction dimension  
    shared_dim=256,    # Shared text-motion embedding space
    device='cuda'
)

# Evaluate model
metrics = evaluate_comprehensive(
    model=mask_transformer,
    dataloader=val_loader,
    vq_model=vq_model,
    evaluator=evaluator,
    mean=mean, std=std,
    device='cuda',
    epoch=epoch,
    residual_model=residual_model,  # Optional
    num_samples=500,
    timesteps=10,
    cond_scale=4.0
)

# Metrics returned:
# - FID (Lower ↓ better)
# - Diversity (Higher ↑ better)
# - R-Precision Top1/2/3 (Higher ↑ better)
# - Matching Score (Lower ↓ better)
# - Multimodality (Higher ↑ better)
```

**Key Components:**

| Component | Description |
|-----------|-------------|
| `MotionEncoder` | GRU-based encoder for temporal motion features |
| `TextMotionEncoder` | Projects text and motion to shared space |
| `EvaluationWrapper` | Main class coordinating all metrics |
| `evaluate_comprehensive()` | Training integration function |
| `evaluate_with_repetitions()` | Statistical evaluation with confidence intervals |

**Training Integration:**

```bash
# Enable comprehensive evaluation during training
python -m transformer.train_transformer \
    --comprehensive_eval \
    --eval_every 50 \
    --eval_samples 500 \
    --eval_timesteps 10 \
    --eval_cond_scale 4.0
```

---

## 5. Full Generation Pipeline Comparison

### Our Generation Pipeline

```python
# From generate.py
def generate_motion(text, length, mask_transformer, vq_model):
    # Step 1: Generate base layer tokens
    base_tokens = mask_transformer.generate(
        texts=[text],
        m_lens=torch.tensor([length]),
        timesteps=10,
        cond_scale=4.0
    )  # (1, seq_len)
    
    # Step 2: Decode using only base layer (current limitation)
    motion = vq_model.decode([base_tokens])
    
    return motion

# Missing: Residual layer generation for full hierarchical quality
```

### MoMask Full Pipeline

```python
# Pseudocode from MoMask
def generate_motion(text, length, mask_trans, res_trans, vq_model):
    # Step 1: Generate base layer with M-Transformer
    base_tokens = mask_trans.generate(
        texts=[text],
        m_lens=length,
        timesteps=18,
        cond_scale=4.0,
        temperature=1.0,
        topkr=0.9
    )
    
    # Step 2: Generate residual layers with R-Transformer
    all_tokens = [base_tokens]
    for layer_idx in range(1, num_quantizers):
        layer_tokens = res_trans.generate(
            all_tokens, layer_idx,
            texts=[text],
            cond_scale=5.0
        )
        all_tokens.append(layer_tokens)
    
    # Step 3: Decode all layers
    motion = vq_model.decode(all_tokens)
    
    return motion
```

### Quality Impact of Residual Layers

From MoMask paper:
| Configuration | R-Precision Top-1 | FID |
|--------------|-------------------|-----|
| MoMask (base only) | 0.504 ± 0.004 | 0.082 ± 0.008 |
| **MoMask (full)** | **0.521 ± 0.002** | **0.045 ± 0.002** |

The residual transformer provides **~45% improvement in FID** and **~3.4% improvement in R-Precision**.

---

## 6. Implementation Status & Action Items

### Current Status

| Component | Our Implementation | MoMask | Status |
|-----------|-------------------|--------|--------|
| Mask Transformer | ✅ | ✅ | Implemented |
| Residual Transformer | ✅ | ✅ | Implemented |
| Joint Training | ✅ | ❌ (separate) | Implemented |
| Token-level Validation | ✅ | ✅ | Implemented |
| Motion Generation Validation | ✅ | ✅ | Implemented |
| FID Evaluation | ✅ | ✅ | **Integrated** |
| R-Precision Evaluation | ✅ | ✅ | **Integrated** |
| Diversity Evaluation | ✅ | ✅ | **Integrated** |
| Matching Score Evaluation | ✅ | ✅ | **Integrated** |
| Multimodality Evaluation | ✅ | ✅ | **Integrated** |
| Full Hierarchical Generation | ✅ | ✅ | Implemented |

### Priority Action Items

#### Immediate (High Priority)
1. ✅ ~~Document differences~~ (this document)
2. ✅ ~~Add Residual Transformer~~ (implemented)
3. ✅ ~~Integrate evaluation metrics into training~~ (`transformer/eval_wrapper.py`)
4. ✅ ~~Add hierarchical generation to generate.py~~ (supported, **fixed token clamping issues in evaluation**)

#### Short-term (Medium Priority)
5. ✅ ~~Create evaluation wrapper~~ (`transformer/eval_wrapper.py`)
6. ✅ ~~Add FID/R-Precision computation during validation~~
7. ⬜ Implement motion feature extractor training (contrastive learning)

#### Long-term (Nice to Have)
8. ⬜ Add visualization during validation
9. ⬜ Implement temporal inpainting (MoMask application)
10. ⬜ Optimize inference for real-time generation

---

## 7. Training Commands

### Train Mask Transformer Only

```bash
python -m transformer.train_transformer \
    --vq_path models/rvq_vae_best.pth \
    --motion_dir data/motion-s_feats \
    --metadata_dir dataset \
    --batch_size 64 \
    --epochs 500 \
    --lr 2e-4 \
    --num_layers 8 \
    --num_heads 6 \
    --latent_dim 384
```

### Train Both Transformers (Hierarchical)

```bash
python -m transformer.train_transformer \
    --vq_path models/rvq_vae_best.pth \
    --motion_dir data/motion-s_feats \
    --metadata_dir dataset \
    --batch_size 64 \
    --epochs 500 \
    --train_residual \
    --res_lr 1e-4 \
    --res_num_layers 8 \
    --res_share_weight
```

### Train with Motion Validation

```bash
python -m transformer.train_transformer \
    --vq_path models/rvq_vae_best.pth \
    --motion_dir data/motion-s_feats \
    --metadata_dir dataset \
    --batch_size 64 \
    --epochs 500 \
    --train_residual \
    --validate_with_motions \
    --val_motion_samples 10
```

### Train with Comprehensive Evaluation (FID, R-Precision, etc.)

```bash
python -m transformer.train_transformer \
    --vq_path models/rvq_vae_best.pth \
    --motion_dir data/motion-s_feats \
    --metadata_dir dataset \
    --batch_size 64 \
    --epochs 500 \
    --train_residual \
    --comprehensive_eval \
    --eval_every 50 \
    --eval_samples 500
```

### Full Training with All Features

```bash
python -m transformer.train_transformer \
    --vq_path models/rvq_vae_best.pth \
    --motion_dir data/motion-s_feats \
    --metadata_dir dataset \
    --batch_size 64 \
    --epochs 500 \
    --train_residual \
    --res_share_weight \
    --comprehensive_eval \
    --eval_every 50 \
    --eval_samples 500 \
    --validate_with_motions
```

---

## 8. Key Takeaways

### Architecture
1. **Mask Transformer** generates coarse motion structure through iterative demasking
2. **Residual Transformer** adds fine-grained details through progressive refinement
3. Both use **in-context conditioning** by concatenating text and motion embeddings
4. Both support **classifier-free guidance** for improved generation quality

### Training
1. Our implementation supports **joint training** of both transformers
2. MoMask trains them **separately** with comprehensive evaluation during training
3. **Random layer selection** during residual training helps generalization
4. **Weight sharing** across residual layers reduces model size

### Evaluation
1. **Token accuracy ≠ Motion quality** - need generation-based metrics
2. **FID** is the primary metric for motion quality
3. **R-Precision** measures text-motion alignment
4. **20 repetitions** with confidence intervals for reliable results
5. ✅ **Comprehensive evaluation now integrated** into training pipeline

### Quality Impact
1. Full hierarchical generation (base + residual) significantly improves quality
2. ~45% FID improvement from residual layers
3. ✅ **Evaluation wrapper fully integrated** (`transformer/eval_wrapper.py`)

### Metrics Direction Reference
| Metric | Direction | Description |
|--------|-----------|-------------|
| FID | Lower ↓ better | Distribution similarity to real motions |
| Diversity | Higher ↑ better | Average pairwise distance between motions |
| R-Precision Top-1/2/3 | Higher ↑ better | Text-motion retrieval accuracy |
| Matching Score | Lower ↓ better | Distance between paired text-motion |
| Multimodality | Higher ↑ better | Variation from same text prompt |

---

## References

- MoMask Paper: "Generative Masked Modeling of 3D Human Motions" (arXiv:2312.00063)
- Our Mask Transformer: `transformer/mask_transformer.py`
- Our Residual Transformer: `transformer/residual_transformer.py`
- Our Training Script: `transformer/train_transformer.py`
- Our Evaluation Metrics: `transformer/evaluation_metrics.py`
- **Our Evaluation Wrapper: `transformer/eval_wrapper.py`** (NEW)
- MoMask Code Reference: `momask-codes/` (filtered by .cursorignore)
