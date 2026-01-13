# Integration Status: Residual Transformer & Evaluation Metrics

## ✅ Completed

### 1. Residual Transformer Implementation
- **File**: `transformer/residual_transformer.py`
- **Status**: ✅ Complete
- **Features**:
  - Predicts residual layer tokens (layers 1-5) given previous layers
  - Supports weight sharing across layers
  - Classifier-free guidance support
  - Properly handles our data dimensions (code_dim=256, num_tokens=512, num_quantizers=6)

### 2. Evaluation Metrics Module
- **File**: `transformer/evaluation_metrics.py`
- **Status**: ✅ Complete
- **Metrics Implemented**:
  - ✅ FID (Frechet Inception Distance)
  - ✅ R-Precision (Top-1, Top-2, Top-3)
  - ✅ Diversity
  - ✅ Matching Score
  - ✅ Multimodality
  - ✅ MotionFeatureExtractor (simple MLP-based, can be replaced with pretrained model)

### 3. Generation with All Layers
- **File**: `transformer/generate.py`
- **Status**: ✅ Complete
- **Features**:
  - `generate_hierarchical_tokens()`: Generates tokens for all 6 RVQ layers
  - `generate_motion()`: Updated to support hierarchical generation
  - `tokens_to_motion()`: Updated to decode all layers
  - Backward compatible (can still use base layer only)

### 4. Improved Validation
- **File**: `transformer/train_transformer.py`
- **Status**: ✅ Complete
- **Features**:
  - Optional motion generation during validation
  - Motion-level metrics (MSE, MAE, RMSE)
  - Configurable via `--validate_with_motions` flag

---

## 🔄 In Progress / TODO

### 1. Residual Transformer Training Integration
**Status**: ⚠️ Needs Implementation

**What's Needed**:
- Add residual transformer training to `train_transformer.py`
- Train both base and residual transformers (either jointly or sequentially)
- Handle multi-layer token data during training

**Current State**:
- Residual transformer is implemented but not integrated into training loop
- Training script only trains base transformer (layer 0)

**Implementation Plan**:
```python
# Option 1: Joint Training
# Train both transformers together
for epoch in range(epochs):
    for batch in train_loader:
        # Train base transformer
        base_loss = base_transformer(...)
        
        # Train residual transformer (random layer selection)
        layer_idx = random.randint(1, num_quantizers - 1)
        res_loss = residual_transformer(..., layer_idx=layer_idx)
        
        total_loss = base_loss + res_loss
        total_loss.backward()

# Option 2: Sequential Training
# Train base first, then residual
# 1. Train base transformer for N epochs
# 2. Freeze base transformer
# 3. Train residual transformer for M epochs
```

**Files to Modify**:
- `transformer/train_transformer.py`: Add residual transformer training
- `transformer/dataset.py`: Update to provide all layer tokens (not just base)

### 2. Full Evaluation Metrics Integration
**Status**: ⚠️ Partially Complete

**What's Done**:
- ✅ Metrics computation functions implemented
- ✅ MotionFeatureExtractor created

**What's Needed**:
- ⬜ Integrate metrics into validation function
- ⬜ Add text embeddings extraction (CLIP) for R-Precision
- ⬜ Add comprehensive evaluation function
- ⬜ Test metrics on actual generated motions

**Implementation Plan**:
```python
def comprehensive_evaluation(model, vq_model, dataloader, device, ...):
    """Full evaluation with all metrics."""
    # 1. Generate motions
    # 2. Extract features using MotionFeatureExtractor
    # 3. Extract text embeddings using CLIP
    # 4. Compute all metrics:
    #    - FID
    #    - R-Precision
    #    - Diversity
    #    - Matching Score
    #    - Multimodality (if multiple samples per text)
    # 5. Return metrics dict
```

### 3. Dataset Updates for Multi-Layer Tokens
**Status**: ⬜ Not Started

**What's Needed**:
- Update `TokenizedMotionDataset` to return all layer tokens
- Currently only returns base layer (layer 0)
- Need to return list of tokens for all 6 layers

**Current Code**:
```python
# transformer/train_transformer.py:88
'tokens': tokens[0] if len(tokens.shape) > 1 else tokens,  # Use first layer
```

**Needed**:
```python
# Return all layers
'tokens': tokens  # (num_quantizers, n) array
```

---

## 📋 Usage Examples

### Generate with All Layers

```python
from transformer.generate import generate_motion, load_models
from transformer.residual_transformer import ResidualTransformer

# Load models
base_transformer, vq_model, train_args = load_models(...)

# Load residual transformer (if trained)
res_transformer = ResidualTransformer(...)
res_transformer.load_state_dict(...)

# Generate with all layers
motions = generate_motion(
    texts=["Hello, how are you?"],
    transformer=base_transformer,
    vq_model=vq_model,
    mean=mean,
    std=std,
    residual_transformer=res_transformer,
    use_all_layers=True  # Use all 6 layers
)
```

### Compute Evaluation Metrics

```python
from transformer.evaluation_metrics import (
    compute_fid, compute_diversity_metric,
    compute_r_precision_metric, MotionFeatureExtractor
)

# Create feature extractor
feature_extractor = MotionFeatureExtractor(
    input_dim=668,  # Motion feature dimension
    feature_dim=512,
    device='cuda'
)

# Compute FID
fid = compute_fid(
    generated_motions=gen_motions,
    real_motions=gt_motions,
    feature_extractor=feature_extractor
)

# Compute Diversity
diversity = compute_diversity_metric(
    generated_motions=gen_motions,
    feature_extractor=feature_extractor
)
```

---

## 🎯 Next Steps (Priority Order)

### Priority 1: Dataset Updates
1. Update `TokenizedMotionDataset` to return all layer tokens
2. Update `tokenize_all_motions()` to save all layers
3. Test dataset loading with multi-layer tokens

### Priority 2: Residual Transformer Training
1. Add residual transformer to training script
2. Implement joint or sequential training strategy
3. Add training arguments for residual transformer
4. Test training loop

### Priority 3: Full Evaluation Integration
1. Integrate metrics into validation function
2. Add text embedding extraction (CLIP)
3. Create comprehensive evaluation function
4. Test on generated motions

### Priority 4: Testing & Validation
1. Test hierarchical generation end-to-end
2. Validate metrics computation
3. Compare with base-layer-only generation
4. Benchmark performance

---

## 📝 Notes

### FID Score Understanding

From MoMask code analysis:
1. **Motion Embeddings**: Uses `eval_wrapper.get_co_embeddings()` to extract features from motions
2. **Statistics**: Computes mean and covariance of embeddings
3. **Frechet Distance**: Measures distance between two Gaussian distributions
4. **Lower is Better**: FID measures how similar generated motion distribution is to real motion distribution

**Our Implementation**:
- Uses `MotionFeatureExtractor` (simple MLP) as placeholder
- Can be replaced with pretrained motion encoder later
- For now, provides basic feature extraction for FID computation

### Residual Transformer Training Strategy

**MoMask Approach**:
- Randomly selects layer j ∈ [1, V] to predict
- All previous layers (0:j-1) are used as input
- Trains on all residual layers progressively

**Our Approach** (to be implemented):
- Similar to MoMask: randomly select layer during training
- Can train jointly or sequentially
- Weight sharing option available

---

## 🔧 Configuration

### Training Arguments (to be added)

```python
# Residual Transformer
--train_residual          # Train residual transformer
--res_lr                  # Learning rate for residual transformer
--res_weight_decay        # Weight decay for residual transformer
--res_train_after_base    # Train residual after base (sequential)

# Evaluation
--eval_interval           # Run full evaluation every N epochs
--eval_metrics            # Which metrics to compute
--num_eval_samples        # Number of samples for evaluation
```

---

## 📚 References

- MoMask Paper: "Generative Masked Modeling of 3D Human Motions" (arXiv:2312.00063)
- MoMask Code: `momask-codes/utils/eval_t2m.py`, `momask-codes/utils/metrics.py`
- Our Implementation: `transformer/residual_transformer.py`, `transformer/evaluation_metrics.py`

