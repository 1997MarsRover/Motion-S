#!/usr/bin/env python3
"""Generate solution.csv (ground truth) from test dataset."""

import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import torch
import random
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))
from quantization.encoder_rvq_vae import RVQVAE, load_rvq_vae, encode_motion_to_tokens


def parse_metadata(metadata_path: Path) -> dict:
    """Parse metadata.txt to extract SENTENCE and GLOSS."""
    result = {'sentence': '', 'gloss': ''}
    try:
        with open(metadata_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line.startswith('SENTENCE:'):
                    result['sentence'] = line[len('SENTENCE:'):].strip()
                elif line.startswith('GLOSS:'):
                    result['gloss'] = line[len('GLOSS:'):].strip()
    except Exception as e:
        print(f"Warning: Failed to parse {metadata_path}: {e}")
    return result


def generate_solution(
    test_motion_dir: Path,
    test_metadata_dir: Path,
    vq_model_path: str,
    norm_path: str,
    output_path: str = "solution.csv",
    device: str = "cuda"
):
    """
    Generate ground truth solution.csv from test motion files.
    Includes sentence and gloss columns for text-motion evaluation metrics.
    
    Args:
        test_motion_dir: Directory with test motion .npy files
        test_metadata_dir: Directory with test metadata folders
        vq_model_path: Path to RVQ-VAE checkpoint
        norm_path: Path to normalization stats
        output_path: Output CSV path
    """
    # Load VQ model
    vq_model, config = load_rvq_vae(vq_model_path, device)
    num_quantizers = vq_model.num_quantizers
    
    # Load normalization
    norm_data = np.load(norm_path)
    mean, std = norm_data['mean'], norm_data['std']
    
    # Get test sequence IDs and assign 70/30 Public/Private split
    sequence_dirs = sorted([d for d in test_metadata_dir.iterdir() if d.is_dir()])
    random.seed(42)
    shuffled = list(sequence_dirs)
    random.shuffle(shuffled)
    split_idx = int(len(shuffled) * 0.7)
    public_set = set(d.name for d in shuffled[:split_idx])
    
    results = []
    
    for seq_dir in tqdm(sequence_dirs, desc="Encoding ground truth"):
        seq_id = seq_dir.name
        motion_path = test_motion_dir / f"{seq_id}.npy"
        metadata_path = seq_dir / "metadata.txt"
        
        if not motion_path.exists():
            print(f"Warning: No motion file for {seq_id}")
            continue
        
        # Parse text from metadata
        metadata = parse_metadata(metadata_path)
        
        # Load and normalize motion
        motion = np.load(motion_path).astype(np.float32)
        motion_norm = (motion - mean) / std
        
        # Encode to tokens
        tokens = encode_motion_to_tokens(motion_norm, vq_model, device)
        # tokens is a list of arrays, one per quantizer layer
        
        # Build row
        row = {
            'id': seq_id,
            'sentence': metadata['sentence'],
            'gloss': metadata['gloss'],
            'base_tokens': ' '.join(map(str, tokens[0].tolist())),
        }
        
        for i in range(1, num_quantizers):
            col_name = f'residual_{i}'
            if i < len(tokens):
                row[col_name] = ' '.join(map(str, tokens[i].tolist()))
            else:
                row[col_name] = ' '.join(['0'] * len(tokens[0]))
        
        row['Usage'] = 'Public' if seq_id in public_set else 'Private'
        results.append(row)
    
    # Save — Usage as last column
    df = pd.DataFrame(results)
    cols = [c for c in df.columns if c != 'Usage'] + ['Usage']
    df = df[cols]
    df.to_csv(output_path, index=False)
    pub = sum(1 for r in results if r['Usage'] == 'Public')
    priv = len(results) - pub
    print(f"Solution saved to {output_path} ({len(results)} sequences: {pub} Public, {priv} Private)")
    print(f"Columns: {list(df.columns)}")
    
    return df


if __name__ == "__main__":
    generate_solution(
        test_motion_dir=Path("data/eval_motion_feats"),         # Eval motion features directory
        test_metadata_dir=Path("splits/eval_dataset_public"),   # Public test metadata (3000 sequences)
        vq_model_path="models/rvq_vae_best.pth",
        norm_path="data/motion_stats.npz",                      # Normalization stats (mean, std)
        output_path="solution.csv"
    )