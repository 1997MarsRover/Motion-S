# Comparison: SnapMoGen vs Our RVQ-VAE Training

## Overview
This document compares how SnapMoGen trains its RVQ (Residual Vector Quantization) VAE versus our current implementation.

---

## Key Differences

### 1. **Loss Function** ⚠️ **MAJOR DIFFERENCE**

#### SnapMoGen (Multi-component Loss):
```python
loss = loss_rec + \
    lambda_global * loss_global + \
    lambda_fk * loss_fk + \
    lambda_commit * loss_commit + \
    lambda_explicit * loss_vel
```

**Components:**
- `loss_rec`: Smooth L1 reconstruction loss (full motion)
- `loss_global`: L1 loss on root features (first 4 dims: root rotation velocity, root linear velocity X/Z, root height)
- `loss_fk`: Forward kinematics loss (optional, lambda_fk=0 in config = disabled)
- `loss_commit`: Commitment loss from VQ
- `loss_vel`: Velocity loss on specific feature ranges (first 148 dims for SnapMoGen)

**Config values:**
- `lambda_global: 1.5`
- `lambda_fk: 0` (disabled)
- `lambda_commit: 0.02`
- `lambda_explicit: 2.0`

#### Our Implementation (Simple Loss):
```python
loss = L1(reconstruction) + beta * commitment_loss
```

**Components:**
- Only reconstruction loss (L1)
- Commitment loss (weighted by beta, default 1.0)

**Missing:**
- ❌ No global/root-specific loss
- ❌ No velocity loss
- ❌ No forward kinematics loss

---

### 2. **Loss Type**

| Aspect | SnapMoGen | Our Implementation |
|--------|-----------|-------------------|
| Reconstruction Loss | **SmoothL1Loss** | **L1Loss** |
| Why SmoothL1? | More robust to outliers, smoother gradients | Simpler, but less robust |

---

### 3. **Optimizer**

| Aspect | SnapMoGen | Our Implementation |
|--------|-----------|-------------------|
| Optimizer | **AdamW** | **Adam** |
| Learning Rate | `3.0e-4` | `2e-4` |
| Weight Decay | `0.0` (disabled) | Not specified |
| Betas | `(0.9, 0.99)` | Default `(0.9, 0.999)` |

**Note:** AdamW is generally preferred for better generalization, though weight decay is disabled in SnapMoGen.

---

### 4. **Learning Rate Schedule**

#### SnapMoGen:
- **Warm-up**: Linear warm-up for first 2000 iterations
- **Scheduler**: MultiStepLR with milestones `[300, 700]`, gamma `0.3`
- **Total epochs**: 1000

#### Our Implementation:
- ❌ **No warm-up**
- ❌ **No learning rate schedule** (constant LR)
- **Total epochs**: 100 (configurable)

---

### 5. **Gradient Clipping**

| Aspect | SnapMoGen | Our Implementation |
|--------|-----------|-------------------|
| Gradient Clipping | ✅ **Yes** (`max_norm=0.5`) | ❌ **No** |

**Why it matters:** Prevents exploding gradients, especially important for deep networks.

---

### 6. **Sequence Masking**

#### SnapMoGen:
- ✅ **Length-based masking** for variable-length sequences
- Uses `length_to_mask()` to mask padded regions
- Loss computed only on valid frames using `mean_flat()` with mask

#### Our Implementation:
- ⚠️ Sequences are padded but masking not explicitly used in loss
- Loss computed on all frames (including padding)

**Impact:** SnapMoGen's approach is more accurate for variable-length sequences.

---

### 7. **EMA (Exponential Moving Average)**

| Aspect | SnapMoGen | Our Implementation |
|--------|-----------|-------------------|
| EMA | ✅ **Optional** (configurable, default `False`) | ❌ **No** |

**Why EMA:** Provides more stable model weights for evaluation, often leads to better performance.

---

### 8. **Evaluation During Training**

#### SnapMoGen:
- ✅ **Periodic evaluation** every `eval_every_e` epochs (default: 10)
- Computes metrics: **FID, Diversity, Top-1/2/3, Matching, MPJPE**
- Saves best model based on metrics
- Visualizes reconstructions

#### Our Implementation:
- ❌ **No evaluation during training**
- Only saves checkpoints based on loss

---

### 9. **Model Architecture Differences**

#### SnapMoGen:
- Uses **attention-based encoder/decoder** (`EncoderAttn`, `DecoderAttn`)
- Configurable: `use_attn: True`
- Downsampling: `down_t=2`, `stride_t=2` (4x total)

#### Our Implementation:
- Uses **1D CNN encoder/decoder** (no attention)
- Downsampling: `downsampling_ratio=4` (similar)

---

### 10. **Data Format**

#### SnapMoGen:
- Input: `(B, T, D)` - batch, time, features
- Preprocesses to: `(B, D, T)` for conv1d
- Feature dimension: `dim_pose=296` for SnapMoGen dataset

#### Our Implementation:
- Input: `(B, T, D)` from dataset
- Transposes to: `(B, D, T)` for conv1d
- Feature dimension: Variable (from data)

---

### 11. **Quantization Details**

#### SnapMoGen:
- **Scales**: `[2, 1]` (2 quantizers)
- **Codebook size**: `2048`
- **Code dimension**: `512`
- **Temperature**: `0.5` for quantization
- **Quantization dropout**: `0` (disabled)
- **EMA decay (mu)**: `0.99`

#### Our Implementation:
- **Number of quantizers**: `6` (default)
- **Codebook size**: `512`
- **Code dimension**: `256` (latent_dim)
- **Commitment cost**: `1.0`
- **EMA decay**: `0.99`

**Key difference:** SnapMoGen uses fewer quantizers (2) with larger codebooks (2048), while we use more quantizers (6) with smaller codebooks (512).

---

## Recommendations for Improvement

### High Priority:
1. **Add multi-component loss**:
   - Global/root loss (weight root features more)
   - Velocity loss (for temporal consistency)
   - Keep commitment loss but reduce weight (SnapMoGen uses 0.02)

2. **Add learning rate warm-up and schedule**:
   - Linear warm-up for first 2000 iterations
   - MultiStepLR or CosineAnnealingLR

3. **Add gradient clipping**:
   - `torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)`

4. **Use SmoothL1Loss instead of L1Loss**:
   - More robust to outliers

### Medium Priority:
5. **Add sequence masking**:
   - Properly mask padded regions in loss computation

6. **Add evaluation during training**:
   - Compute reconstruction metrics
   - Save best model based on metrics, not just loss

7. **Consider EMA**:
   - Optional EMA model for more stable evaluation

### Low Priority:
8. **Switch to AdamW**:
   - Better generalization (though weight decay is 0 in SnapMoGen)

9. **Consider attention-based encoder/decoder**:
   - If sequence modeling quality is important

---

## Code Snippets for Implementation

### Multi-component Loss (SnapMoGen style):
```python
def compute_rvq_loss_snapmogen_style(reconstructed, target, commitment_loss, 
                                     lambda_global=1.5, lambda_commit=0.02, 
                                     lambda_vel=2.0, mask=None):
    """
    Multi-component loss like SnapMoGen.
    
    Args:
        reconstructed: (B, D, T) or (B, T, D)
        target: (B, D, T) or (B, T, D)
        commitment_loss: scalar
        mask: (B, T) - optional mask for variable-length sequences
    """
    # Ensure same format
    if reconstructed.dim() == 3 and reconstructed.shape[1] != target.shape[1]:
        # Assume (B, T, D) -> transpose to (B, D, T)
        reconstructed = reconstructed.transpose(1, 2)
        target = target.transpose(1, 2)
    
    # Reconstruction loss (Smooth L1)
    if mask is not None:
        # Masked loss
        loss_rec = mean_flat(
            F.smooth_l1_loss(reconstructed, target, reduction='none'),
            mask=mask.unsqueeze(1)  # (B, T) -> (B, 1, T)
        )
    else:
        loss_rec = F.smooth_l1_loss(reconstructed, target)
    
    # Global loss (first 4 dims: root features)
    if mask is not None:
        loss_global = mean_flat(
            F.smooth_l1_loss(reconstructed[..., :4, :], target[..., :4, :], reduction='none'),
            mask=mask.unsqueeze(1)
        )
    else:
        loss_global = F.smooth_l1_loss(reconstructed[..., :4, :], target[..., :4, :])
    
    # Velocity loss (first 148 dims for SnapMoGen, adjust for your data)
    # Compute velocity: diff along time dimension
    if reconstructed.shape[-1] > 1:  # Has time dimension
        pred_vel = reconstructed[..., 1:] - reconstructed[..., :-1]
        target_vel = target[..., 1:] - target[..., :-1]
        
        if mask is not None:
            # Adjust mask for velocity (one less frame)
            vel_mask = mask[:, 1:]  # (B, T-1)
            loss_vel = mean_flat(
                F.smooth_l1_loss(pred_vel[..., :148, :], target_vel[..., :148, :], reduction='none'),
                mask=vel_mask.unsqueeze(1)
            )
        else:
            loss_vel = F.smooth_l1_loss(pred_vel[..., :148, :], target_vel[..., :148, :])
    else:
        loss_vel = torch.tensor(0.0, device=reconstructed.device)
    
    # Total loss
    total_loss = loss_rec + \
                 lambda_global * loss_global + \
                 lambda_commit * commitment_loss + \
                 lambda_vel * loss_vel
    
    return total_loss, {
        'loss_rec': loss_rec.item(),
        'loss_global': loss_global.item(),
        'loss_vel': loss_vel.item(),
        'loss_commit': commitment_loss.item()
    }
```

### Learning Rate Warm-up:
```python
def update_lr_warm_up(optimizer, iteration, warm_up_iter, base_lr):
    """Linear warm-up for learning rate."""
    if iteration < warm_up_iter:
        current_lr = base_lr * (iteration + 1) / (warm_up_iter + 1)
        for param_group in optimizer.param_groups:
            param_group['lr'] = current_lr
        return current_lr
    return base_lr
```

### Gradient Clipping:
```python
# After loss.backward(), before optimizer.step()
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
```

---

## Summary

**SnapMoGen's training is more sophisticated with:**
- ✅ Multi-component loss (reconstruction + global + velocity + commitment)
- ✅ Learning rate warm-up and scheduling
- ✅ Gradient clipping
- ✅ Sequence masking
- ✅ Periodic evaluation with metrics
- ✅ SmoothL1Loss for robustness

**Our implementation is simpler but could benefit from:**
- Adding the multi-component loss (especially global and velocity terms)
- Learning rate warm-up and scheduling
- Gradient clipping
- Better handling of variable-length sequences

The **most impactful improvements** would be:
1. **Multi-component loss** (especially global and velocity terms)
2. **Learning rate warm-up**
3. **Gradient clipping**

