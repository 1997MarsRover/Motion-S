# Submission Guide: Generating Evaluation CSV

## Overview

This guide explains how to generate the submission CSV file for evaluation scoring. The submission file contains predicted motion tokens for each evaluation sequence.

## What Data to Use

**Use the PUBLIC EVALUATION DATA (~3k sequences) for inference, NOT the training data.**

- **Training Data**: ~14k sequences - Used for training your model
- **Public Evaluation Data**: ~3k sequences in `eval_dataset_public/` - Used for inference and submission
- **Private Test Data**: ~3k sequences (NOT provided) - Used for final ranking after competition ends

## Submission Format

The submission file must be a CSV with the following columns:

| Column | Description | Format |
|--------|-------------|--------|
| `sequence_id` | Unique identifier for each evaluation sequence | String (e.g., "6420249") |
| `base_tokens` | Base layer motion tokens | Space-separated integers (e.g., "342 127 891 445") |
| `residual_1` | Residual layer 1 tokens | Space-separated integers |
| `residual_2` | Residual layer 2 tokens | Space-separated integers |
| `residual_3` | Residual layer 3 tokens | Space-separated integers |
| `residual_4` | Residual layer 4 tokens | Space-separated integers |
| `residual_5` | Residual layer 5 tokens | Space-separated integers |

### Example Submission CSV

```csv
sequence_id,base_tokens,residual_1,residual_2,residual_3,residual_4,residual_5
6420249,342 127 891 445 223 156 789,89 234 567 123 445 678 234,12 67 234 89 156 234 67,45 123 67 234 67 123 89,78 234 123 67 234 89 156,23 67 89 234 123 67 234
6420682,123 456 789 234 567,45 67 89 12 34,56 78 90 23 45,67 89 01 34 56,78 90 12 45 67,89 01 23 56 78
```

## Evaluation Metrics

The evaluation system will compute these metrics from your submission:

### Score Formula (Higher is Better)
```
Score = 0.25 × FID_norm + 0.35 × R_Precision_norm + 0.25 × Matching_norm + 0.15 × Diversity_norm
```

### Metrics Explained

| Metric | Weight | Direction | What It Measures |
|--------|--------|-----------|------------------|
| **FID** | 25% | ↓ Lower is better | Distribution similarity to real motions |
| **R-Precision (Top-3)** | 35% | ↑ Higher is better | Text-motion retrieval accuracy (most important!) |
| **Matching Score** | 25% | ↓ Lower is better | Semantic alignment between text and motion |
| **Diversity** | 15% | ↑ Higher is better | Variance across generated motions |

### How Metrics Are Computed

1. **FID**: Compares the distribution of generated motion features to real motion features
2. **R-Precision**: 
   - Generates motion from text
   - Retrieves top-K most similar motions from database
   - Checks if original text is in top-K retrieved texts
   - Top-3 means checking if correct text is in top 3 retrieved
3. **Matching Score**: Uses a text-motion alignment model to measure semantic similarity
4. **Diversity**: Computes average pairwise distance between all generated motions

## Pipeline Steps

1. **Load Evaluation Data**
   - Get all sequence IDs from `eval_dataset/` directory
   - For each sequence, load `metadata.txt` to get text/gloss

2. **Load Models**
   - Load trained MaskTransformer (base layer generation)
   - Load RVQ-VAE (for token decoding if needed)
   - Optionally load ResidualTransformer (for residual layers)

3. **Generate Tokens**
   - For each evaluation sequence:
     - Extract text/gloss from metadata.txt
     - Estimate motion length (or use fixed length)
     - Generate base layer tokens using MaskTransformer
     - Generate residual layers (1-5) using ResidualTransformer or zeros
     - Convert tokens to space-separated strings

4. **Save to CSV**
   - Create CSV with columns: `sequence_id`, `base_tokens`, `residual_1`, ..., `residual_5`
   - Save as `submission.csv`

## Important Notes

1. **Text Source**: Use the same text source (sentence vs gloss) that your model was trained on
2. **Token Length**: Make sure generated token lengths match expected format
3. **Residual Layers**: If you don't have a ResidualTransformer trained, you can use zeros for residual layers (but this will hurt your score)
4. **Sequence IDs**: Must match exactly the sequence IDs in the evaluation dataset

## Next Steps

Run the `generate_submission.py` script (see below) to generate your submission file.
