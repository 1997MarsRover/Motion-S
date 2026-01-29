#!/usr/bin/env python3
"""
Evaluate Submission CSV and Compute Competition Score.

This script evaluates a submission.csv file and computes:
- FID: Distribution similarity to real motions (Lower ↓ better → inverted for score)
- Diversity: Average pairwise distance between motions (Higher ↑ better)
- R-Precision (Top-1/2/3): Text-motion retrieval accuracy (Higher ↑ better)
- Matching Score: Distance between paired text-motion (Lower ↓ better → inverted for score)

Final Leaderboard Score (Higher is Better):
    Score = 0.25 × FID_norm + 0.35 × R_Precision_norm + 0.25 × Matching_norm + 0.15 × Diversity_norm

WHY HIGHER IS BETTER FOR THE FINAL SCORE:
=========================================
The competition wants a single score where "higher = better" for ranking.
However, some metrics are naturally "lower is better" (FID, Matching Score).

The normalization process converts ALL metrics to "higher is better":
- FID: Original is "lower is better". We use FID_norm = 1 / (1 + FID) 
  → As FID decreases (gets better), FID_norm increases
- Matching: Original is "lower is better". We use Matching_norm = 1 / (1 + Matching)
  → As Matching decreases (gets better), Matching_norm increases
- R-Precision: Already "higher is better", just scaled to [0,1]
- Diversity: Already "higher is better", scaled relative to baseline

After normalization, all components are in range [0,1] where higher = better.
The weighted sum gives a final score where higher = better submission.

Usage:
    python scripts/evaluate_submission.py \
        --submission submission.csv \
        --vq_path models/rvq_vae_best.pth \
        --alignment_path models/text_motion_align_best.pth \
        --eval_dataset dataset/eval_dataset_public \
        --real_motion_dir data/motion-s_feats
"""

import os
import sys
import argparse
import json
from pathlib import Path
from tqdm import tqdm
import numpy as np
import pandas as pd
import torch

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from quantization.encoder_rvq_vae import RVQVAE, load_rvq_vae
from eval.wrapper import EvaluationWrapper, EvaluationMetrics


def parse_metadata(metadata_path: Path) -> dict:
    """Parse metadata.txt file to extract sentence and gloss."""
    with open(metadata_path, 'r') as f:
        lines = f.readlines()
    
    sentence = None
    gloss = None
    
    for line in lines:
        line = line.strip()
        if line.startswith('SENTENCE:'):
            sentence = line.replace('SENTENCE:', '').strip()
        elif line.startswith('GLOSS:'):
            gloss = line.replace('GLOSS:', '').strip()
    
    return {'sentence': sentence, 'gloss': gloss}


def tokens_from_string(token_string: str) -> np.ndarray:
    """Convert space-separated token string to numpy array."""
    if not token_string or token_string.strip() == '':
        return np.array([], dtype=np.int64)
    return np.array([int(t) for t in token_string.strip().split()], dtype=np.int64)


def decode_tokens_to_motion(
    base_tokens: np.ndarray,
    residual_tokens: list,
    vq_model: RVQVAE,
    device: str = 'cuda'
) -> np.ndarray:
    """
    Decode hierarchical tokens back to motion features.
    
    Args:
        base_tokens: (seq_len,) base layer token IDs
        residual_tokens: List of (seq_len,) residual layer token IDs
        vq_model: Trained RVQ-VAE model
        device: Device to run on
    
    Returns:
        motion: (frames, motion_dim) motion features
    """
    seq_len = len(base_tokens)
    
    # Prepare token tensors
    base_tensor = torch.from_numpy(base_tokens).long().unsqueeze(0).to(device)  # (1, seq_len)
    
    # Clamp tokens to valid range
    max_token_id = vq_model.rvq.quantizers[0].num_embeddings - 1
    base_tensor = torch.clamp(base_tensor, min=0, max=max_token_id)
    
    all_tokens = [base_tensor]
    
    # Add residual tokens
    for res_tokens in residual_tokens:
        if len(res_tokens) == 0:
            # Use zeros if residual is empty
            res_tensor = torch.zeros_like(base_tensor)
        else:
            # Ensure same length as base
            if len(res_tokens) != seq_len:
                # Pad or truncate
                if len(res_tokens) < seq_len:
                    res_tokens = np.pad(res_tokens, (0, seq_len - len(res_tokens)))
                else:
                    res_tokens = res_tokens[:seq_len]
            res_tensor = torch.from_numpy(res_tokens).long().unsqueeze(0).to(device)
            res_tensor = torch.clamp(res_tensor, min=0, max=max_token_id)
        all_tokens.append(res_tensor)
    
    # Ensure we have the right number of layers
    num_quantizers = vq_model.num_quantizers
    while len(all_tokens) < num_quantizers:
        all_tokens.append(torch.zeros_like(base_tensor))
    
    # Decode
    with torch.no_grad():
        quantized = vq_model.rvq.quantize_from_tokens(all_tokens)
        motion = vq_model.decoder(quantized)  # (1, D, N)
        motion = motion.permute(0, 2, 1).cpu().numpy()[0]  # (N, D)
    
    # Convert token length to frame length
    frames = seq_len * vq_model.downsampling_ratio
    motion = motion[:frames]
    
    return motion


def load_real_motions(
    motion_dir: Path,
    eval_dataset_dir: Path,
    mean: np.ndarray,
    std: np.ndarray,
    max_samples: int = None
) -> tuple:
    """
    Load real motion features for FID computation.
    
    Returns:
        motions: List of motion arrays
        lengths: List of motion lengths
    """
    motions = []
    lengths = []
    
    # Get sequence IDs from eval dataset
    sequence_ids = sorted([d.name for d in eval_dataset_dir.iterdir() if d.is_dir()])
    
    if max_samples:
        sequence_ids = sequence_ids[:max_samples]
    
    for seq_id in tqdm(sequence_ids, desc="Loading real motions"):
        motion_path = motion_dir / f"{seq_id}.npy"
        if motion_path.exists():
            motion = np.load(motion_path)
            # Keep in raw (denormalized) space to match generated motions
            # Note: Generated motions are denormalized after decoding, so real motions
            # should also be in raw space for fair FID comparison
            motions.append(motion)
            lengths.append(len(motion))
    
    return motions, lengths


def normalize_metrics(metrics: EvaluationMetrics, baselines: dict = None) -> dict:
    """
    Normalize metrics to [0, 1] range where HIGHER = BETTER for all.
    
    The normalization ensures that:
    - Metrics where lower is better (FID, Matching) get INVERTED
    - All normalized values are in [0, 1] with higher = better
    
    Args:
        metrics: Raw evaluation metrics
        baselines: Optional baseline values for normalization
    
    Returns:
        Dictionary of normalized metrics (all higher = better)
    """
    if baselines is None:
        # Default baselines (can be tuned based on dataset)
        baselines = {
            'fid_baseline': 50.0,        # Typical FID range 0-100+
            'matching_baseline': 5.0,     # Typical matching range 0-10+
            'diversity_baseline': 10.0,   # Typical diversity range
            'r_precision_max': 1.0,       # R-Precision is already 0-1
        }
    
    # FID: Lower is better → Invert
    # FID_norm = 1 / (1 + FID/baseline) → ranges from ~1 (FID=0) to ~0 (FID=∞)
    fid_norm = 1.0 / (1.0 + metrics.fid / baselines['fid_baseline'])
    
    # Matching Score: Lower is better → Invert  
    # Same logic as FID
    matching_norm = 1.0 / (1.0 + metrics.matching_score / baselines['matching_baseline'])
    
    # R-Precision: Higher is better → Keep as is (already 0-1)
    r_precision_norm = metrics.r_precision_top3  # Use Top-3 as the main metric
    
    # Diversity: Higher is better → Normalize relative to baseline
    # diversity_norm = min(diversity / baseline, 1.0)
    diversity_norm = min(metrics.diversity / baselines['diversity_baseline'], 1.0)
    
    return {
        'fid_norm': fid_norm,
        'matching_norm': matching_norm,
        'r_precision_norm': r_precision_norm,
        'diversity_norm': diversity_norm
    }


def compute_leaderboard_score(normalized_metrics: dict) -> float:
    """
    Compute the final leaderboard score.
    
    Formula: Score = 0.25 × FID_norm + 0.35 × R_Precision_norm + 0.25 × Matching_norm + 0.15 × Diversity_norm
    
    All normalized metrics are in [0, 1] where higher = better.
    Final score is also in [0, 1] where higher = better.
    
    Args:
        normalized_metrics: Dictionary with normalized metric values
    
    Returns:
        Final leaderboard score (higher is better, range 0-1)
    """
    weights = {
        'fid_norm': 0.25,
        'r_precision_norm': 0.35,
        'matching_norm': 0.25,
        'diversity_norm': 0.15
    }
    
    score = sum(normalized_metrics[key] * weight for key, weight in weights.items())
    return score


def main():
    parser = argparse.ArgumentParser(description='Evaluate submission CSV')
    
    # Required arguments
    parser.add_argument('--submission', type=str, required=True,
                       help='Path to submission CSV file')
    parser.add_argument('--vq_path', type=str, required=True,
                       help='Path to RVQ-VAE checkpoint')
    
    # Optional arguments
    parser.add_argument('--alignment_path', type=str, default=None,
                       help='Path to text-motion alignment model (for R-Precision/Matching)')
    parser.add_argument('--eval_dataset', type=str, default='dataset/eval_dataset_public',
                       help='Path to evaluation dataset directory')
    parser.add_argument('--real_motion_dir', type=str, default=None,
                       help='Path to real motion features (for FID). If not provided, uses eval_dataset motions.')
    parser.add_argument('--norm_path', type=str, default=None,
                       help='Path to normalization stats (mean/std)')
    parser.add_argument('--text_source', type=str, default='both',
                       choices=['sentence', 'gloss', 'both'],
                       help='Which text to use for evaluation')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use')
    parser.add_argument('--max_samples', type=int, default=None,
                       help='Maximum samples to evaluate (for quick testing)')
    parser.add_argument('--output', type=str, default=None,
                       help='Output JSON file for results')
    
    args = parser.parse_args()
    
    # Setup device
    device = args.device if torch.cuda.is_available() and args.device == 'cuda' else 'cpu'
    print(f"Using device: {device}")
    
    # ==========================================================================
    # 1. Load submission CSV
    # ==========================================================================
    print("\n" + "="*60)
    print("LOADING SUBMISSION")
    print("="*60)
    
    submission_path = Path(args.submission)
    if not submission_path.exists():
        raise FileNotFoundError(f"Submission file not found: {submission_path}")
    
    df = pd.read_csv(submission_path)
    print(f"Loaded submission: {len(df)} sequences")
    print(f"Columns: {list(df.columns)}")
    
    # Validate columns
    required_cols = ['sequence_id', 'base_tokens']
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")
    
    # ==========================================================================
    # 2. Load RVQ-VAE model
    # ==========================================================================
    print("\n" + "="*60)
    print("LOADING MODELS")
    print("="*60)
    
    print(f"Loading RVQ-VAE from {args.vq_path}...")
    vq_model, vq_config = load_rvq_vae(args.vq_path, device)
    motion_dim = vq_config.get('input_dim', 668)
    num_quantizers = vq_model.num_quantizers
    print(f"  Motion dim: {motion_dim}")
    print(f"  Num quantizers: {num_quantizers}")
    
    # ==========================================================================
    # 3. Load normalization stats
    # ==========================================================================
    if args.norm_path and Path(args.norm_path).exists():
        norm_data = np.load(args.norm_path)
        mean = norm_data['mean']
        std = norm_data['std']
        print(f"Loaded normalization from {args.norm_path}")
    else:
        # Try common paths
        possible_paths = [
            Path(args.real_motion_dir) / "normalization.npz" if args.real_motion_dir else None,
            project_root / "data" / "motion-s_feats" / "normalization.npz",
            project_root / "data" / "normalization.npz",
        ]
        mean, std = None, None
        for p in possible_paths:
            if p and p.exists():
                norm_data = np.load(p)
                mean = norm_data['mean']
                std = norm_data['std']
                print(f"Loaded normalization from {p}")
                break
        
        if mean is None:
            print("Warning: No normalization stats found, using identity")
            mean = np.zeros(motion_dim)
            std = np.ones(motion_dim)
    
    # ==========================================================================
    # 4. Initialize evaluation wrapper
    # ==========================================================================
    evaluator = EvaluationWrapper(
        motion_dim=motion_dim,
        feature_dim=512,
        shared_dim=512,
        device=device
    )
    
    # Load alignment model if provided
    if args.alignment_path and Path(args.alignment_path).exists():
        print(f"\nLoading alignment model from {args.alignment_path}...")
        evaluator.load_alignment_model(args.alignment_path, rvq_vae=vq_model)
    else:
        print("\nWarning: No alignment model provided!")
        print("R-Precision and Matching Score will be less meaningful.")
        print("Train one with: python -m eval.train_evaluator")
    
    # ==========================================================================
    # 5. Decode submission tokens to motions
    # ==========================================================================
    print("\n" + "="*60)
    print("DECODING SUBMISSION TOKENS")
    print("="*60)
    
    eval_dataset_dir = Path(args.eval_dataset)
    
    generated_motions = []
    texts = []
    gen_lengths = []
    
    # Get residual column names dynamically
    residual_cols = [c for c in df.columns if c.startswith('residual_')]
    residual_cols = sorted(residual_cols, key=lambda x: int(x.split('_')[1]))
    print(f"Found {len(residual_cols)} residual columns: {residual_cols}")
    
    rows_to_process = df if args.max_samples is None else df.head(args.max_samples)
    
    for idx, row in tqdm(rows_to_process.iterrows(), total=len(rows_to_process), desc="Decoding"):
        seq_id = str(row['sequence_id'])
        
        # Parse tokens
        base_tokens = tokens_from_string(str(row['base_tokens']))
        
        if len(base_tokens) == 0:
            print(f"Warning: Empty base tokens for {seq_id}, skipping")
            continue
        
        # Parse residual tokens
        residual_tokens = []
        for col in residual_cols:
            if col in row and pd.notna(row[col]):
                res_tokens = tokens_from_string(str(row[col]))
                residual_tokens.append(res_tokens)
            else:
                residual_tokens.append(np.array([], dtype=np.int64))
        
        # Decode to motion
        try:
            motion = decode_tokens_to_motion(
                base_tokens, residual_tokens, vq_model, device
            )
            
            # Denormalize
            motion = motion * std + mean
            
            generated_motions.append(motion)
            gen_lengths.append(len(motion))
            
            # Get text from metadata
            metadata_path = eval_dataset_dir / seq_id / "metadata.txt"
            if metadata_path.exists():
                metadata = parse_metadata(metadata_path)
                sentence = metadata.get('sentence', '')
                gloss = metadata.get('gloss', '')
                
                if args.text_source == 'both':
                    text = f"{sentence} {gloss}" if sentence and gloss else (sentence or gloss)
                elif args.text_source == 'sentence':
                    text = sentence or gloss
                else:
                    text = gloss or sentence
                
                texts.append(text)
            else:
                texts.append(f"Motion sequence {seq_id}")
                
        except Exception as e:
            print(f"Error decoding {seq_id}: {e}")
            continue
    
    print(f"\nSuccessfully decoded {len(generated_motions)} sequences")
    
    # ==========================================================================
    # 6. Load real motions for FID
    # ==========================================================================
    print("\n" + "="*60)
    print("LOADING REAL MOTIONS")
    print("="*60)
    
    if args.real_motion_dir:
        motion_dir = Path(args.real_motion_dir)
    else:
        # Try to find motion features
        possible_dirs = [
            project_root / "data" / "motion-s_feats",
            eval_dataset_dir.parent / "motion-s_feats",
        ]
        motion_dir = None
        for d in possible_dirs:
            if d.exists():
                motion_dir = d
                break
    
    if motion_dir and motion_dir.exists():
        real_motions, real_lengths = load_real_motions(
            motion_dir, eval_dataset_dir, mean, std,
            max_samples=len(generated_motions)
        )
        print(f"Loaded {len(real_motions)} real motion sequences")
    else:
        print("Warning: Could not find real motion features!")
        print("FID computation will be skipped.")
        real_motions = []
        real_lengths = []
    
    # ==========================================================================
    # 7. Pad motions to same length
    # ==========================================================================
    if len(generated_motions) > 0:
        max_len = max(m.shape[0] for m in generated_motions)
        
        gen_padded = np.zeros((len(generated_motions), max_len, motion_dim), dtype=np.float32)
        for i, m in enumerate(generated_motions):
            gen_padded[i, :m.shape[0]] = m
        
        if len(real_motions) > 0:
            real_max_len = max(m.shape[0] for m in real_motions)
            max_len = max(max_len, real_max_len)
            
            real_padded = np.zeros((len(real_motions), max_len, motion_dim), dtype=np.float32)
            for i, m in enumerate(real_motions):
                real_padded[i, :m.shape[0]] = m
        else:
            real_padded = gen_padded  # Use generated as fallback
            real_lengths = gen_lengths
    
    # ==========================================================================
    # 8. Compute evaluation metrics
    # ==========================================================================
    print("\n" + "="*60)
    print("COMPUTING EVALUATION METRICS")
    print("="*60)
    
    metrics = evaluator.evaluate(
        generated_motions=gen_padded,
        real_motions=real_padded,
        texts=texts,
        gen_lengths=np.array(gen_lengths),
        real_lengths=np.array(real_lengths),
        compute_multimodality=False
    )
    
    # ==========================================================================
    # 9. Compute normalized metrics and final score
    # ==========================================================================
    print("\n" + "="*60)
    print("COMPUTING FINAL SCORE")
    print("="*60)
    
    normalized = normalize_metrics(metrics)
    final_score = compute_leaderboard_score(normalized)
    
    # ==========================================================================
    # 10. Display results
    # ==========================================================================
    print("\n" + "="*70)
    print("                     EVALUATION RESULTS")
    print("="*70)
    
    print("\n📊 RAW METRICS:")
    print("-"*50)
    print(f"  FID:              {metrics.fid:>10.4f}  (↓ lower is better)")
    print(f"  Diversity:        {metrics.diversity:>10.4f}  (↑ higher is better)")
    print(f"  R-Precision Top-1:{metrics.r_precision_top1:>10.4f}  (↑ higher is better)")
    print(f"  R-Precision Top-2:{metrics.r_precision_top2:>10.4f}  (↑ higher is better)")
    print(f"  R-Precision Top-3:{metrics.r_precision_top3:>10.4f}  (↑ higher is better)")
    print(f"  Matching Score:   {metrics.matching_score:>10.4f}  (↓ lower is better)")
    
    print("\n📈 NORMALIZED METRICS (all higher = better):")
    print("-"*50)
    print(f"  FID_norm:         {normalized['fid_norm']:>10.4f}  (weight: 25%)")
    print(f"  R_Precision_norm: {normalized['r_precision_norm']:>10.4f}  (weight: 35%)")
    print(f"  Matching_norm:    {normalized['matching_norm']:>10.4f}  (weight: 25%)")
    print(f"  Diversity_norm:   {normalized['diversity_norm']:>10.4f}  (weight: 15%)")
    
    print("\n" + "="*70)
    print(f"🏆 FINAL LEADERBOARD SCORE: {final_score:.4f}")
    print("="*70)
    
    print("\n📝 SCORE BREAKDOWN:")
    print("-"*50)
    print(f"  0.25 × FID_norm ({normalized['fid_norm']:.4f})         = {0.25 * normalized['fid_norm']:.4f}")
    print(f"  0.35 × R_Precision_norm ({normalized['r_precision_norm']:.4f}) = {0.35 * normalized['r_precision_norm']:.4f}")
    print(f"  0.25 × Matching_norm ({normalized['matching_norm']:.4f})    = {0.25 * normalized['matching_norm']:.4f}")
    print(f"  0.15 × Diversity_norm ({normalized['diversity_norm']:.4f})   = {0.15 * normalized['diversity_norm']:.4f}")
    print("-"*50)
    print(f"  TOTAL:                              = {final_score:.4f}")
    
    print("\n💡 WHY HIGHER SCORE IS BETTER:")
    print("-"*50)
    print("  The final score combines all metrics where HIGHER = BETTER:")
    print("  - FID & Matching are inverted: 1/(1+x) so lower raw → higher norm")
    print("  - R-Precision & Diversity already have higher = better")
    print("  - Final score ranges from 0 (worst) to 1 (best)")
    
    # ==========================================================================
    # 11. Save results to JSON
    # ==========================================================================
    results = {
        'submission_file': str(submission_path),
        'num_sequences': len(generated_motions),
        'raw_metrics': {
            'fid': float(metrics.fid),
            'diversity': float(metrics.diversity),
            'r_precision_top1': float(metrics.r_precision_top1),
            'r_precision_top2': float(metrics.r_precision_top2),
            'r_precision_top3': float(metrics.r_precision_top3),
            'matching_score': float(metrics.matching_score),
        },
        'normalized_metrics': {k: float(v) for k, v in normalized.items()},
        'weights': {
            'fid_norm': 0.25,
            'r_precision_norm': 0.35,
            'matching_norm': 0.25,
            'diversity_norm': 0.15
        },
        'final_score': float(final_score)
    }
    
    if args.output:
        output_path = Path(args.output)
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\n✓ Results saved to {output_path}")
    
    return results


if __name__ == '__main__':
    main()
