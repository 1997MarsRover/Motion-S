#!/usr/bin/env python3
"""
Add base and residual token columns to train.csv using the RVQ-VAE.

This script:
1. Loads the trained RVQ-VAE model
2. Reads train.csv
3. For each sample, loads the corresponding motion features from motion-s_feats/
4. Encodes the features to discrete tokens via RVQ
5. Adds base_tokens and residual_1 through residual_5 columns
6. Saves the updated CSV

Usage:
    python scripts/add_tokens_to_train.py \
        --input_csv data/train.csv \
        --output_csv data/train_with_tokens.csv \
        --features_dir data/motion-s_feats \
        --vae_path models/rvq_vae_best.pth
"""

import os
import sys
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from quantization.encoder_rvq_vae import RVQVAE, load_rvq_vae


def tokens_to_string(tokens: np.ndarray) -> str:
    """Convert numpy array of token IDs to space-separated string."""
    return ' '.join(str(int(t)) for t in tokens)


def encode_features_to_tokens(
    features: np.ndarray,
    model: RVQVAE,
    mean: np.ndarray,
    std: np.ndarray,
    device: str = 'cuda'
) -> list:
    """
    Encode motion features to discrete tokens using RVQ-VAE.
    
    Args:
        features: (N, D) motion feature array (raw, not normalized)
        model: Trained RVQ-VAE model
        mean: (D,) feature mean for normalization
        std: (D,) feature std for normalization
        device: Device to run on
    
    Returns:
        List of (n,) numpy arrays, one per quantization layer
        [base_tokens, residual_1, residual_2, ...]
    """
    model.eval()
    
    N, D = features.shape
    
    # Normalize features (VAE was trained on normalized data)
    normalized = (features - mean) / std
    
    # Prepare input: (1, D, N) - batch size 1, channels D, sequence length N
    x = torch.from_numpy(normalized.T).unsqueeze(0).float().to(device)  # (1, D, N)
    
    with torch.no_grad():
        # Encode to tokens
        tokens = model.encode_to_tokens(x)  # List of (1, n) tensors
        tokens_np = [t.squeeze(0).cpu().numpy() for t in tokens]  # List of (n,) arrays
    
    return tokens_np


def main():
    parser = argparse.ArgumentParser(
        description="Add base and residual token columns to train.csv"
    )
    parser.add_argument(
        "--input_csv",
        type=str,
        default="data/train.csv",
        help="Path to input train.csv"
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        default="data/train_with_tokens.csv",
        help="Path to output CSV with token columns"
    )
    parser.add_argument(
        "--features_dir",
        type=str,
        default="data/motion-s_feats",
        help="Directory containing .npy motion feature files"
    )
    parser.add_argument(
        "--vae_path",
        type=str,
        default="models/rvq_vae_best.pth",
        help="Path to trained RVQ-VAE checkpoint"
    )
    parser.add_argument(
        "--stats_path",
        type=str,
        default="data/motion_stats.npz",
        help="Path to normalization stats (mean/std)"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to use"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=1,
        help="Batch size (currently only supports 1)"
    )
    
    args = parser.parse_args()
    
    # Resolve paths
    input_csv = project_root / args.input_csv
    output_csv = project_root / args.output_csv
    features_dir = project_root / args.features_dir
    vae_path = project_root / args.vae_path
    stats_path = project_root / args.stats_path
    
    print("=" * 60)
    print("ADD TOKENS TO TRAIN.CSV")
    print("=" * 60)
    print(f"Input CSV: {input_csv}")
    print(f"Output CSV: {output_csv}")
    print(f"Features dir: {features_dir}")
    print(f"VAE path: {vae_path}")
    print(f"Stats path: {stats_path}")
    print(f"Device: {args.device}")
    
    # Load normalization stats
    print("\n" + "-" * 40)
    print("Loading normalization stats...")
    stats = np.load(stats_path)
    mean = stats['mean']  # (D,)
    std = stats['std']    # (D,)
    std = np.where(std < 1e-8, 1.0, std)  # Avoid division by zero
    print(f"  Mean shape: {mean.shape}, range: [{mean.min():.2f}, {mean.max():.2f}]")
    print(f"  Std shape: {std.shape}, range: [{std.min():.2f}, {std.max():.2f}]")
    
    # Load VAE model
    print("\n" + "-" * 40)
    print("Loading RVQ-VAE model...")
    model, config = load_rvq_vae(str(vae_path), args.device)
    num_quantizers = model.num_quantizers
    print(f"  Input dim: {config.get('input_dim', 'unknown')}")
    print(f"  Num quantizers: {num_quantizers}")
    print(f"  Downsampling ratio: {config.get('downsampling_ratio', 4)}")
    
    # Load train.csv
    print("\n" + "-" * 40)
    print("Loading train.csv...")
    df = pd.read_csv(input_csv)
    print(f"  Loaded {len(df)} rows")
    print(f"  Columns: {list(df.columns)}")
    
    # Initialize new columns
    df['base_tokens'] = ''
    for i in range(1, num_quantizers):
        df[f'residual_{i}'] = ''
    
    # Process each row
    print("\n" + "-" * 40)
    print("Encoding motion features to tokens...")
    
    success_count = 0
    skip_count = 0
    error_count = 0
    
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Processing"):
        sample_id = str(row['id'])
        feature_path = features_dir / f"{sample_id}.npy"
        
        # Check if feature file exists
        if not feature_path.exists():
            skip_count += 1
            continue
        
        try:
            # Load features
            features = np.load(feature_path)  # (N, D)
            
            # Check for valid features
            if len(features.shape) != 2:
                print(f"Warning: {sample_id} has invalid shape {features.shape}, skipping")
                skip_count += 1
                continue
            
            if np.isnan(features).any() or np.isinf(features).any():
                print(f"Warning: {sample_id} contains NaN/Inf, skipping")
                skip_count += 1
                continue
            
            # Encode to tokens (with normalization)
            tokens_list = encode_features_to_tokens(features, model, mean, std, args.device)
            
            # Store tokens as space-separated strings
            df.at[idx, 'base_tokens'] = tokens_to_string(tokens_list[0])
            for i in range(1, num_quantizers):
                df.at[idx, f'residual_{i}'] = tokens_to_string(tokens_list[i])
            
            success_count += 1
            
        except Exception as e:
            print(f"Error processing {sample_id}: {e}")
            error_count += 1
            continue
    
    # Summary
    print("\n" + "-" * 40)
    print("SUMMARY")
    print("-" * 40)
    print(f"  Successfully processed: {success_count}")
    print(f"  Skipped (no features): {skip_count}")
    print(f"  Errors: {error_count}")
    print(f"  Total: {len(df)}")
    
    # Filter out rows without tokens (optional - keep all for now)
    # df = df[df['base_tokens'] != '']
    
    # Save output
    print("\n" + "-" * 40)
    print(f"Saving to {output_csv}...")
    df.to_csv(output_csv, index=False)
    print("Done!")
    
    # Show sample
    print("\n" + "-" * 40)
    print("Sample output (first 3 rows with tokens):")
    sample_df = df[df['base_tokens'] != ''].head(3)
    for idx, row in sample_df.iterrows():
        print(f"\nID: {row['id']}")
        print(f"  Sentence: {row['sentence'][:50]}...")
        base_tokens = row['base_tokens'].split()
        print(f"  Base tokens ({len(base_tokens)} tokens): {row['base_tokens'][:50]}...")
        if 'residual_1' in row:
            res1_tokens = row['residual_1'].split() if row['residual_1'] else []
            print(f"  Residual_1 ({len(res1_tokens)} tokens): {row['residual_1'][:50]}...")
    
    print("\n" + "=" * 60)
    print("COMPLETE")
    print("=" * 60)
    print(f"Output saved to: {output_csv}")
    print(f"New columns: base_tokens, residual_1, ..., residual_{num_quantizers - 1}")


if __name__ == "__main__":
    main()
