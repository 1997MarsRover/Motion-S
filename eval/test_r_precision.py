#!/usr/bin/env python3
"""
Test R-Precision capability of the Text-Motion Alignment Model.

R-Precision measures: Given a text query, can the model retrieve the 
correct motion from a pool of R candidates?

Standard protocol (following HumanML3D/T2M):
- Pool size R = 32 (1 correct + 31 random distractors)
- Metrics: R@1, R@2, R@3 (precision at top-1, 2, 3)
- Run multiple times and average (reduce variance from random sampling)

Usage:
    python eval/test_r_precision.py \
        --model_path models/participant_evaluator/best_model.pth \
        --motion_dir data/motion-s_feats \
        --metadata_dir dataset \
        --pool_size 32 \
        --num_runs 10
"""

import argparse
import torch
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from tqdm import tqdm
import random
import sys

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from eval.train_evaluator import TextMotionAlignmentModel
from mogen.dataset import SignMotionDataset
from quantization.encoder_rvq_vae import RVQVAE, load_rvq_vae


def compute_r_precision(
    model: torch.nn.Module,
    dataset: SignMotionDataset,
    pool_size: int = 32,
    num_runs: int = 10,
    device: str = "cuda"
):
    """
    Compute R-Precision metrics.
    
    Protocol:
    1. For each sample, create a pool of `pool_size` motions (1 correct + pool_size-1 distractors)
    2. Compute similarity between text and all motions in pool
    3. Check if correct motion is ranked in top-1, top-2, top-3
    4. Repeat `num_runs` times with different random distractors
    
    Args:
        model: Trained alignment model
        dataset: SignMotionDataset with (text, motion, m_length) samples
        pool_size: Number of candidates in retrieval pool (default: 32)
        num_runs: Number of evaluation runs to average (default: 10)
        device: Device to run on
    
    Returns:
        Dictionary with R@1, R@2, R@3, and matching score
    """
    model.eval()
    model.to(device)
    
    all_r1, all_r2, all_r3 = [], [], []
    all_matching_scores = []
    
    num_samples = len(dataset)
    indices = list(range(num_samples))
    
    print(f"\nEvaluating R-Precision (pool_size={pool_size}, runs={num_runs})...")
    print(f"Dataset size: {num_samples} samples")
    
    for run in range(num_runs):
        r1_correct, r2_correct, r3_correct = 0, 0, 0
        matching_scores = []
        
        # Shuffle for different distractor sampling each run
        random.shuffle(indices)
        
        with torch.no_grad():
            for i in tqdm(range(num_samples), desc=f"Run {run+1}/{num_runs}", leave=False):
                # Get query sample - dataset returns (text, motion, m_length)
                query_idx = indices[i]
                text, motion, m_length = dataset[query_idx]
                
                # Sample distractors (excluding query)
                distractor_pool = [j for j in indices if j != query_idx]
                if len(distractor_pool) < pool_size - 1:
                    distractors = distractor_pool
                else:
                    distractors = random.sample(distractor_pool, pool_size - 1)
                
                # Create candidate pool: [correct_motion] + [distractor_motions]
                candidate_indices = [query_idx] + distractors
                
                # Get all motions in pool
                motions = []
                for idx in candidate_indices:
                    _, m, _ = dataset[idx]
                    motions.append(m)
                
                # Stack motions: (pool_size, seq_len, feat_dim)
                motions = torch.stack(motions).to(device)
                
                # Get text embedding
                text_emb = model.encode_text([text])  # (1, shared_dim)
                
                # Get motion embeddings
                motion_embs = model.encode_motion(motions)  # (pool_size, shared_dim)
                
                # Compute similarities
                text_emb_norm = F.normalize(text_emb, dim=-1)
                motion_embs_norm = F.normalize(motion_embs, dim=-1)
                similarities = torch.mm(text_emb_norm, motion_embs_norm.t()).squeeze(0)  # (pool_size,)
                
                # Rank by similarity (descending)
                ranked_indices = similarities.argsort(descending=True)
                
                # Check if correct motion (index 0) is in top-k
                correct_rank = (ranked_indices == 0).nonzero(as_tuple=True)[0].item()
                
                if correct_rank < 1:
                    r1_correct += 1
                if correct_rank < 2:
                    r2_correct += 1
                if correct_rank < 3:
                    r3_correct += 1
                
                # Matching score: similarity between text and correct motion
                matching_scores.append(similarities[0].item())
        
        # Compute metrics for this run
        r1 = r1_correct / num_samples
        r2 = r2_correct / num_samples
        r3 = r3_correct / num_samples
        avg_matching = np.mean(matching_scores)
        
        all_r1.append(r1)
        all_r2.append(r2)
        all_r3.append(r3)
        all_matching_scores.append(avg_matching)
        
        print(f"  Run {run+1}: R@1={r1:.4f}, R@2={r2:.4f}, R@3={r3:.4f}, Match={avg_matching:.4f}")
    
    # Average across runs
    results = {
        'R@1': np.mean(all_r1),
        'R@1_std': np.std(all_r1),
        'R@2': np.mean(all_r2),
        'R@2_std': np.std(all_r2),
        'R@3': np.mean(all_r3),
        'R@3_std': np.std(all_r3),
        'matching_score': np.mean(all_matching_scores),
        'matching_score_std': np.std(all_matching_scores),
    }
    
    return results


def compute_text_to_motion_retrieval(
    model: torch.nn.Module,
    dataset: SignMotionDataset,
    device: str = "cuda",
    batch_size: int = 64
):
    """
    Compute full retrieval metrics (all samples as candidates).
    
    This is more comprehensive but slower than R-Precision with fixed pool.
    
    Returns:
        Dictionary with retrieval metrics
    """
    model.eval()
    model.to(device)
    
    num_samples = len(dataset)
    print(f"\nComputing full retrieval metrics ({num_samples} candidates)...")
    
    # Encode all motions
    print("Encoding all motions...")
    all_motion_embs = []
    with torch.no_grad():
        for i in tqdm(range(0, num_samples, batch_size)):
            batch_motions = []
            for j in range(i, min(i + batch_size, num_samples)):
                _, m, _ = dataset[j]
                batch_motions.append(m)
            
            batch_motions = torch.stack(batch_motions).to(device)
            motion_embs = model.encode_motion(batch_motions)
            all_motion_embs.append(motion_embs.cpu())
    
    all_motion_embs = torch.cat(all_motion_embs, dim=0)  # (N, shared_dim)
    all_motion_embs = F.normalize(all_motion_embs, dim=-1)
    
    # Encode all texts and compute retrieval
    print("Computing retrieval rankings...")
    ranks = []
    
    with torch.no_grad():
        for i in tqdm(range(num_samples)):
            text, _, _ = dataset[i]
            
            # Get text embedding
            text_emb = model.encode_text([text])  # (1, shared_dim)
            text_emb = F.normalize(text_emb.cpu(), dim=-1)
            
            # Compute similarities with all motions
            similarities = torch.mm(text_emb, all_motion_embs.t()).squeeze(0)  # (N,)
            
            # Get rank of correct motion
            ranked_indices = similarities.argsort(descending=True)
            correct_rank = (ranked_indices == i).nonzero(as_tuple=True)[0].item()
            ranks.append(correct_rank)
    
    ranks = np.array(ranks)
    
    # Compute metrics
    results = {
        'R@1': (ranks < 1).mean(),
        'R@5': (ranks < 5).mean(),
        'R@10': (ranks < 10).mean(),
        'MedR': np.median(ranks) + 1,  # Median rank (1-indexed)
        'MeanR': np.mean(ranks) + 1,   # Mean rank (1-indexed)
    }
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Test R-Precision of alignment model")
    
    parser.add_argument("--model_path", type=str, required=True,
                        help="Path to trained alignment model")
    parser.add_argument("--motion_dir", type=str, required=True,
                        help="Directory with motion .npy files")
    parser.add_argument("--metadata_dir", type=str, required=True,
                        help="Directory with metadata.txt files")
    parser.add_argument("--vq_path", type=str, default=None,
                        help="Path to RVQ-VAE (optional, only if model needs it)")
    
    parser.add_argument("--pool_size", type=int, default=32,
                        help="Pool size for R-Precision (default: 32)")
    parser.add_argument("--num_runs", type=int, default=10,
                        help="Number of runs to average (default: 10)")
    parser.add_argument("--text_source", type=str, default="both",
                        choices=["sentence", "gloss", "both"],
                        help="Text source for evaluation")
    parser.add_argument("--full_retrieval", action="store_true",
                        help="Also compute full retrieval metrics")
    
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device (cuda/cpu)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Limit number of samples for faster testing")
    
    args = parser.parse_args()
    
    # Set seeds
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    
    device = args.device if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Load model checkpoint
    print(f"\nLoading model from {args.model_path}...")
    checkpoint = torch.load(args.model_path, map_location=device)
    
    # Get model config from checkpoint
    config = checkpoint.get('config', {})
    
    # Load RVQ-VAE first
    vq_path = args.vq_path or config.get('vq_path')
    if not vq_path:
        raise ValueError("RVQ-VAE path not provided. Use --vq_path or ensure config contains vq_path")
    
    print(f"Loading RVQ-VAE from {vq_path}...")
    rvq_vae, rvq_config = load_rvq_vae(vq_path, device=device)
    motion_dim = rvq_config.get('input_dim', config.get('motion_dim', 619))
    print(f"  RVQ-VAE loaded (dim={motion_dim})")
    
    # Initialize alignment model
    model = TextMotionAlignmentModel(
        rvq_vae=rvq_vae,
        clip_dim=512,
        hidden_dim=config.get('hidden_dim', 512),
        bottleneck_dim=config.get('bottleneck_dim', 256),
        shared_dim=config.get('shared_dim', 256),
        dropout=config.get('dropout', 0.1),
        loss_type=config.get('loss_type', 'infonce'),
        freeze_rvq=True,
        device=device
    )
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    print(f"  Alignment model loaded (shared_dim={config.get('shared_dim', 256)})")
    
    # Load dataset with proper normalization
    print(f"\nLoading dataset from {args.motion_dir}...")
    
    # Load normalization stats (same as training)
    motion_dir = Path(args.motion_dir)
    stats_path = motion_dir.parent / "motion_stats.npz"
    
    if stats_path.exists():
        stats = np.load(stats_path)
        mean = stats['mean']
        std = stats['std']
        print(f"  Loaded normalization stats from {stats_path}")
    else:
        print(f"  WARNING: No stats file at {stats_path}, using no normalization")
        mean = np.zeros(motion_dim, dtype=np.float32)
        std = np.ones(motion_dim, dtype=np.float32)
    
    dataset = SignMotionDataset(
        motion_dir=args.motion_dir,
        metadata_dir=args.metadata_dir,
        mean=mean,
        std=std,
        max_motion_length=150,
        min_motion_length=20,
        text_source=args.text_source,
        cache_data=False
    )
    
    if args.max_samples and args.max_samples < len(dataset):
        # Subsample for faster testing
        dataset.sentence_ids = dataset.sentence_ids[:args.max_samples]
        print(f"Limited to {args.max_samples} samples")
    
    print(f"Loaded {len(dataset)} samples")
    
    # Compute R-Precision
    print("\n" + "="*60)
    print("R-PRECISION EVALUATION")
    print("="*60)
    
    results = compute_r_precision(
        model=model,
        dataset=dataset,
        pool_size=args.pool_size,
        num_runs=args.num_runs,
        device=device
    )
    
    print("\n" + "-"*40)
    print(f"R-PRECISION RESULTS (pool_size={args.pool_size})")
    print("-"*40)
    print(f"  R@1: {results['R@1']:.4f} ± {results['R@1_std']:.4f}")
    print(f"  R@2: {results['R@2']:.4f} ± {results['R@2_std']:.4f}")
    print(f"  R@3: {results['R@3']:.4f} ± {results['R@3_std']:.4f}")
    print(f"  Matching Score: {results['matching_score']:.4f} ± {results['matching_score_std']:.4f}")
    
    # Interpretation
    print("\n" + "-"*40)
    print("INTERPRETATION")
    print("-"*40)
    
    r1 = results['R@1']
    if r1 > 0.5:
        print(f"  ✓ R@1 = {r1:.1%} - EXCELLENT for evaluation")
        print("    Model can reliably distinguish correct text-motion pairs")
    elif r1 > 0.3:
        print(f"  ~ R@1 = {r1:.1%} - GOOD for evaluation")
        print("    Model has reasonable discriminative ability")
    elif r1 > 0.1:
        print(f"  ? R@1 = {r1:.1%} - MARGINAL for evaluation")
        print("    Model may struggle with subtle differences")
    else:
        print(f"  ✗ R@1 = {r1:.1%} - POOR for evaluation")
        print("    Model cannot reliably match text to motion")
        print("    Consider more training or architecture changes")
    
    # Random baseline
    random_r1 = 1 / args.pool_size
    print(f"\n  Random baseline: R@1 = {random_r1:.4f} ({1/args.pool_size:.1%})")
    print(f"  Model improvement: {r1 / random_r1:.1f}x over random")
    
    # Full retrieval (optional)
    if args.full_retrieval:
        print("\n" + "="*60)
        print("FULL RETRIEVAL EVALUATION")
        print("="*60)
        
        full_results = compute_text_to_motion_retrieval(
            model=model,
            dataset=dataset,
            device=device
        )
        
        print("\n" + "-"*40)
        print(f"FULL RETRIEVAL RESULTS ({len(dataset)} candidates)")
        print("-"*40)
        print(f"  R@1:  {full_results['R@1']:.4f}")
        print(f"  R@5:  {full_results['R@5']:.4f}")
        print(f"  R@10: {full_results['R@10']:.4f}")
        print(f"  Median Rank: {full_results['MedR']:.1f}")
        print(f"  Mean Rank: {full_results['MeanR']:.1f}")


if __name__ == "__main__":
    main()
