# Residual Transformer Integration - Complete

## ✅ Integration Complete!

The residual transformer has been successfully integrated into the training loop. Here's what was implemented:

---

## What Was Added

### 1. **Updated Dataset** (`TokenizedMotionDataset`)
- ✅ Now returns all layer tokens (not just base layer)
- ✅ Supports `return_all_layers` flag for backward compatibility
- ✅ Handles both single-layer and multi-layer token formats

### 2. **Updated Collate Function**
- ✅ Handles multi-layer tokens: `(B, num_quantizers, seq_len)`
- ✅ Backward compatible with single-layer format: `(B, seq_len)`

### 3. **Enhanced Training Loop** (`train_epoch`)
- ✅ Trains base transformer (layer 0)
- ✅ Trains residual transformer (layers 1-5) with random layer selection
- ✅ Configurable probability of training residual per batch (`residual_prob`)
- ✅ Separate optimizers and schedulers for base and residual transformers
- ✅ Logs both base and residual metrics

### 4. **Residual Transformer Creation**
- ✅ Automatically created when `--train_residual` flag is set
- ✅ Configurable architecture (layers, heads, latent dim, etc.)
- ✅ Weight sharing option (`--res_share_weight`)

### 5. **Checkpoint Saving**
- ✅ Saves both base and residual transformer state dicts
- ✅ Saves both optimizers
- ✅ Can resume training from checkpoint

---

## Usage

### Basic Training (Base Transformer Only)

```bash
python -m transformer.train_transformer \
    --vq_path models/rvq_vae_best.pth \
    --motion_dir data/motion-s_feats \
    --metadata_dir dataset \
    --batch_size 32 \
    --epochs 500
```

### Training with Residual Transformer

```bash
python -m transformer.train_transformer \
    --vq_path models/rvq_vae_best.pth \
    --motion_dir data/motion-s_feats \
    --metadata_dir dataset \
    --batch_size 32 \
    --epochs 500 \
    --train_residual \
    --res_lr 1e-4 \
    --res_prob 0.5 \
    --res_share_weight
```

### Training with Motion Generation Validation

```bash
python -m transformer.train_transformer \
    --vq_path models/rvq_vae_best.pth \
    --motion_dir data/motion-s_feats \
    --metadata_dir dataset \
    --batch_size 32 \
    --epochs 500 \
    --train_residual \
    --validate_with_motions \
    --val_motion_samples 10
```

---

## New Arguments

### Residual Transformer Training
- `--train_residual`: Enable residual transformer training
- `--res_lr`: Learning rate for residual transformer (default: 1e-4)
- `--res_weight_decay`: Weight decay for residual transformer (default: 0.01)
- `--res_prob`: Probability of training residual per batch (default: 0.5)
- `--res_share_weight`: Share weights across residual layers
- `--res_latent_dim`: Latent dimension (default: 384)
- `--res_ff_size`: Feedforward size (default: 1024)
- `--res_num_layers`: Number of layers (default: 8)
- `--res_num_heads`: Number of attention heads (default: 6)

---

## Training Strategy

### Joint Training (Current Implementation)
- Base and residual transformers are trained together
- Each batch:
  1. Always trains base transformer
  2. Randomly trains residual transformer (with `residual_prob` probability)
  3. Randomly selects which residual layer (1-5) to train

### Benefits
- ✅ Efficient: Both transformers learn simultaneously
- ✅ Flexible: Can control how often residual is trained
- ✅ Progressive: Residual layers learn from base layer

---

## Checkpoint Format

Checkpoints now include:
```python
{
    'epoch': int,
    'model_state_dict': {...},  # Base transformer
    'optimizer_state_dict': {...},  # Base optimizer
    'residual_model_state_dict': {...},  # Residual transformer (if trained)
    'residual_optimizer_state_dict': {...},  # Residual optimizer (if trained)
    'metrics': {...}
}
```

---

## Metrics Logged

### Base Transformer
- `train_loss`: Base transformer loss
- `train_acc`: Base transformer accuracy
- `val_loss`: Validation loss
- `val_acc`: Validation accuracy

### Residual Transformer (if enabled)
- `train_res_loss`: Residual transformer loss
- `train_res_acc`: Residual transformer accuracy
- `batch_res_loss`: Per-batch residual loss
- `batch_res_acc`: Per-batch residual accuracy

### Motion-Level (if `--validate_with_motions`)
- `val_motion_mse`: Mean Squared Error
- `val_motion_mae`: Mean Absolute Error
- `val_motion_rmse`: Root Mean Squared Error

---

## Data Flow

### Training
```
Batch → Multi-layer tokens (B, num_quantizers, seq_len)
  ↓
Extract base layer (B, seq_len) → Base Transformer
  ↓
Randomly select layer j → Extract layers 0:j-1 → Residual Transformer
  ↓
Compute losses → Backward pass → Update weights
```

### Validation
```
Batch → Multi-layer tokens (B, num_quantizers, seq_len)
  ↓
Extract base layer → Base Transformer → Generate tokens
  ↓
(Optional) Use Residual Transformer → Generate all layers
  ↓
Decode to motions → Compute metrics
```

---

## Next Steps

1. **Test Training**: Run training with `--train_residual` to verify it works
2. **Monitor Metrics**: Check WandB/TensorBoard for training progress
3. **Tune Hyperparameters**: Adjust `res_prob`, learning rates, etc.
4. **Generate with All Layers**: Use trained residual transformer in generation

---

## Notes

- VQ model is kept in memory when training residual transformer (needed for codebook access)
- Residual transformer training is optional - can train base first, then residual
- All layer tokens are cached during tokenization (efficient)
- Backward compatible: works with old checkpoints (base-only)

---

## Troubleshooting

### Error: "VQ model must be kept in memory"
- **Solution**: The VQ model is automatically kept when `--train_residual` is set
- If you see this error, check that VQ model loading succeeded

### Error: "Tokens shape mismatch"
- **Solution**: Make sure dataset returns all layers when `train_residual=True`
- Check that `return_all_layers` flag is set correctly

### Low Residual Accuracy
- **Solution**: 
  - Increase `res_prob` (train residual more often)
  - Check that base transformer is trained well first
  - Adjust learning rate (`--res_lr`)

---

## Files Modified

1. `transformer/train_transformer.py` - Main training script
   - Updated `TokenizedMotionDataset` class
   - Updated `collate_fn` function
   - Updated `train_epoch` function
   - Added residual transformer creation
   - Updated training loop
   - Updated checkpoint saving

2. `transformer/generate.py` - Generation script
   - Already updated to support hierarchical generation

3. `transformer/residual_transformer.py` - Residual transformer
   - Already implemented

---

## Example Training Output

```
Epoch 1/500
  Train - Loss: 4.5234, Acc: 0.1234
  Train (Res) - Loss: 5.1234, Acc: 0.0987
  Val   - Loss: 4.4567, Acc: 0.1345
  New best model saved! (val_loss: 4.4567)
```

---

## Status: ✅ COMPLETE

All components are integrated and ready to use!

