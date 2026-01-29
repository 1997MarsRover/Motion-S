# Evaluation & Submission Summary

## Quick Answer

**What data to use for inference?**
- ✅ **Use PUBLIC EVALUATION DATA** (~3k sequences in `eval_dataset_public/`)
- ❌ **NOT training data** (~14k sequences)
- ❌ **NOT private test data** (~3k sequences - held out completely)

**What needs to be submitted?**
- CSV file with columns: `sequence_id`, `base_tokens`, `residual_1`, `residual_2`, `residual_3`, `residual_4`, `residual_5`
- Each row contains predicted motion tokens for one evaluation sequence

**How is the score calculated?**
```
Score = 0.25 × FID_norm + 0.35 × R_Precision_norm + 0.25 × Matching_norm + 0.15 × Diversity_norm
```

## Detailed Explanation

### 1. Data Splits

| Split | Size | Purpose |
|-------|------|---------|
| **Training** | ~14k sequences | Used to train your model |
| **Public Evaluation** | ~3k sequences | Used for inference and public leaderboard |
| **Private Test** | ~3k sequences | Held out, used for final ranking (NOT provided) |

### 2. Submission Format

Your submission CSV should look like this:

```csv
sequence_id,base_tokens,residual_1,residual_2,residual_3,residual_4,residual_5
6420249,342 127 891 445 223 156 789,89 234 567 123 445 678 234,12 67 234 89 156 234 67,45 123 67 234 67 123 89,78 234 123 67 234 89 156,23 67 89 234 123 67 234
6420682,123 456 789 234 567,45 67 89 12 34,56 78 90 23 45,67 89 01 34 56,78 90 12 45 67,89 01 23 56 78
```

**Key points:**
- `sequence_id`: Must match the folder name in `eval_dataset/` (e.g., "6420249")
- Token columns: Space-separated integers (token IDs)
- All sequences in `eval_dataset/` must be included

### 3. Evaluation Metrics

The evaluation system will:

1. **Decode your tokens** → Convert tokens back to motion sequences using RVQ-VAE
2. **Extract features** → Compute motion features for comparison
3. **Calculate metrics**:
   - **FID**: Compares distribution of generated vs real motions
   - **R-Precision**: Checks if generated motion matches the correct text (Top-3 retrieval)
   - **Matching Score**: Measures semantic alignment between text and motion
   - **Diversity**: Measures variety across all generated motions
4. **Normalize & combine** → Apply weights and compute final score

### 4. How to Generate Submission

#### Option A: Using the Script (Recommended)

```bash
python scripts/generate_submission.py \
    --transformer_path models/best_model.pth \
    --vq_path models/rvq_vae_best.pth \
    --eval_dataset dataset/eval_dataset_public \
    --output submission.csv \
    --text_source sentence  # or 'gloss' (match your training)
```

#### Option B: In Notebook

Add a new cell to `notebooks/experimental.ipynb`:

```python
# =============================================================================
# GENERATE SUBMISSION CSV
# =============================================================================
import pandas as pd
from pathlib import Path
from tqdm import tqdm

# Configuration
EVAL_DATASET_DIR = Path("../dataset/eval_dataset_public")  # Use public evaluation dataset
OUTPUT_CSV = "submission.csv"
TEXT_SOURCE = "sentence"  # or "gloss" - must match training

# Get all sequence IDs
sequence_ids = sorted([d.name for d in EVAL_DATASET_DIR.iterdir() if d.is_dir()])
print(f"Found {len(sequence_ids)} evaluation sequences")

results = []

for seq_id in tqdm(sequence_ids, desc="Generating tokens"):
    seq_dir = EVAL_DATASET_DIR / seq_id
    metadata_path = seq_dir / "metadata.txt"
    
    if not metadata_path.exists():
        continue
    
    # Parse metadata
    with open(metadata_path, 'r') as f:
        lines = f.readlines()
    
    sentence = None
    gloss = None
    for line in lines:
        if line.startswith('SENTENCE:'):
            sentence = line.replace('SENTENCE:', '').strip()
        elif line.startswith('GLOSS:'):
            gloss = line.replace('GLOSS:', '').strip()
    
    # Select text based on TEXT_SOURCE
    text = sentence if TEXT_SOURCE == "sentence" else gloss
    
    if not text:
        continue
    
    # Generate tokens (use your existing generation code)
    # This is a placeholder - adapt from your notebook's generation code
    try:
        # Estimate length
        m_len = 50  # or use length estimator
        
        # Generate base tokens
        base_tokens = transformer.generate(
            texts=[text],
            m_lens=torch.tensor([m_len], device=device),
            timesteps=10,
            cond_scale=4.0,
            temperature=1.0
        )
        
        # Clamp tokens
        max_token_id = vae_model.rvq.quantizers[0].num_embeddings - 1
        base_tokens = torch.clamp(base_tokens, min=0, max=max_token_id)
        base_tokens_np = base_tokens[0].cpu().numpy().astype(int)
        
        # Generate residual layers (or use zeros)
        residual_layers = []
        if residual_transformer_model is not None:
            all_tokens = [base_tokens]
            for layer_idx in range(1, VAE_CONFIG['num_quantizers']):
                res_tokens = residual_transformer_model.generate_layer(
                    prev_layer_tokens=all_tokens,
                    layer_idx=layer_idx,
                    texts=[text],
                    m_lens=torch.tensor([m_len], device=device),
                    vq_model=vae_model,
                    cond_scale=4.0,
                    temperature=1.0
                )
                res_tokens = torch.clamp(res_tokens, min=0, max=max_token_id)
                all_tokens.append(res_tokens)
                residual_layers.append(res_tokens[0].cpu().numpy().astype(int))
        else:
            # Use zeros if no residual transformer
            for _ in range(VAE_CONFIG['num_quantizers'] - 1):
                residual_layers.append(np.zeros_like(base_tokens_np))
        
        # Convert to strings
        row = {
            'sequence_id': seq_id,
            'base_tokens': ' '.join(map(str, base_tokens_np)),
            'residual_1': ' '.join(map(str, residual_layers[0])) if len(residual_layers) > 0 else '',
            'residual_2': ' '.join(map(str, residual_layers[1])) if len(residual_layers) > 1 else '',
            'residual_3': ' '.join(map(str, residual_layers[2])) if len(residual_layers) > 2 else '',
            'residual_4': ' '.join(map(str, residual_layers[3])) if len(residual_layers) > 3 else '',
            'residual_5': ' '.join(map(str, residual_layers[4])) if len(residual_layers) > 4 else '',
        }
        
        results.append(row)
        
    except Exception as e:
        print(f"Error for {seq_id}: {e}")
        continue

# Save to CSV
df = pd.DataFrame(results)
df.to_csv(OUTPUT_CSV, index=False)
print(f"\n✓ Saved {len(results)} sequences to {OUTPUT_CSV}")
print(df.head())
```

### 5. Important Notes

1. **Text Source**: Use the same text source (sentence vs gloss) that your model was trained on
2. **Sequence IDs**: Must exactly match folder names in `eval_dataset/`
3. **Token Format**: Space-separated integers, no brackets or commas
4. **Residual Layers**: If you don't have ResidualTransformer trained, you can use zeros (but score will be lower)
5. **All Sequences**: Make sure to include ALL sequences from `eval_dataset/`

### 6. Validation Checklist

Before submitting, verify:
- [ ] CSV has correct column names: `sequence_id`, `base_tokens`, `residual_1`, ..., `residual_5`
- [ ] All public evaluation sequences are included (NOT private test)
- [ ] Token format is space-separated integers (not lists or arrays)
- [ ] Sequence IDs match folder names exactly
- [ ] File is named `submission.csv` (if required by competition)

### 7. Understanding the Metrics

**R-Precision (35% weight - MOST IMPORTANT!)**
- Generates motion from text
- Searches database for most similar motions
- Checks if original text is in top-3 retrieved texts
- **Focus on this metric** - it has the highest weight

**FID (25% weight)**
- Measures how realistic your generated motions are
- Compares distribution of motion features

**Matching Score (25% weight)**
- Measures semantic alignment
- Uses text-motion alignment model

**Diversity (15% weight)**
- Ensures your model doesn't collapse to single mode
- Measures variety across all generations

## Next Steps

1. Run `scripts/generate_submission.py` to create your submission CSV
2. Verify the CSV format matches requirements
3. Submit to competition platform
4. Check your score on the leaderboard!
