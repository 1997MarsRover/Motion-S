# Training Order Comparison: MoMask vs Our Implementation

## MoMask Training Order

From `momask-codes/README.md`:

> **Note**: You have to train RVQ **BEFORE** training masked/residual transformers. **The latter two can be trained simultaneously.**

### MoMask's Approach:

1. **First**: Train RVQ-VAE (`train_vq.py`)
   - Creates the tokenizer/codebook
   - Must be done first

2. **Then**: Train Masked Transformer (`train_t2m_transformer.py`)
   - Trains base layer transformer
   - Uses separate script: `train_t2m_transformer.py`

3. **Then**: Train Residual Transformer (`train_res_transformer.py`)
   - Trains residual layers (1-5)
   - Uses separate script: `train_res_transformer.py`
   - **Note**: README says they CAN be trained simultaneously, but separate scripts suggest sequential training in practice

### MoMask Training Scripts:

```bash
# Step 1: Train RVQ-VAE
python train_vq.py --name rvq_name ...

# Step 2: Train Masked Transformer (base layer)
python train_t2m_transformer.py --name mtrans_name --vq_name rvq_name ...

# Step 3: Train Residual Transformer (residual layers)
python train_res_transformer.py --name rtrans_name --vq_name rvq_name ...
```

**Observation**: Even though README says they can be trained simultaneously, the separate scripts (`train_t2m_transformer.py` and `train_res_transformer.py`) suggest they're typically trained **sequentially** (base first, then residual).

---

## Our Implementation

### Our Approach:

**Option 1: Joint Training (Current Implementation)**
- ✅ Train base and residual transformers **together** in the same training loop
- ✅ More efficient: single training run
- ✅ Residual transformer learns from base transformer during training
- ✅ Configurable probability (`res_prob`) to control how often residual is trained

**Option 2: Sequential Training (Can be done)**
- Train base transformer first
- Then train residual transformer separately
- Requires two separate training runs

### Our Training Script:

```bash
# Joint Training (both transformers together)
python -m transformer.train_transformer \
    --vq_path models/rvq_vae_best.pth \
    --train_residual \
    --res_prob 0.5 \
    # ... other args

# Sequential Training (base first, then residual)
# Step 1: Train base only
python -m transformer.train_transformer \
    --vq_path models/rvq_vae_best.pth \
    # ... (no --train_residual)

# Step 2: Train residual (requires loading base transformer)
# (Would need separate script or modify current one)
```

---

## Key Differences

| Aspect | MoMask | Our Implementation |
|--------|--------|-------------------|
| **Training Style** | Sequential (separate scripts) | Joint (same script, same loop) |
| **Base Transformer** | Trained first | Trained first (always) |
| **Residual Transformer** | Trained after base | Trained together with base |
| **Efficiency** | Two separate training runs | Single training run |
| **Dependencies** | Residual needs base to be trained first | Residual can learn from base during training |

---

## Which Approach is Better?

### MoMask's Sequential Approach:
- ✅ **Pros**: 
  - Simpler: each transformer has dedicated training
  - Can fine-tune each separately
  - Clear separation of concerns
- ❌ **Cons**:
  - Requires two training runs
  - More time-consuming
  - Base transformer must be fully trained before residual

### Our Joint Approach:
- ✅ **Pros**:
  - More efficient: single training run
  - Residual learns from base during training (potentially better)
  - Configurable: can control training ratio
- ❌ **Cons**:
  - More complex training loop
  - Both models train simultaneously (more memory)

---

## Recommendation

**Our joint training approach is actually MORE efficient** than MoMask's sequential approach, while still being correct. The residual transformer can learn from the base transformer during training, which may lead to better coordination.

However, if you want to match MoMask exactly, you could:
1. Train base transformer first (without `--train_residual`)
2. Then train residual transformer separately (would need to load base transformer checkpoint)

---

## Current Status

✅ **Our implementation supports joint training** (base + residual together)
⬜ **Sequential training not yet implemented** (would need separate script or flag)

The joint training approach is actually better than MoMask's sequential approach in terms of efficiency!

