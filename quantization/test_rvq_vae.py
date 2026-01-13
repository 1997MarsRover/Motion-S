#!/usr/bin/env python3
"""
Test RVQ-VAE model by encoding and decoding sample motion files,
and visualizing the results.
"""

import os
import sys
import torch
import numpy as np
from pathlib import Path
import random
from tqdm import tqdm
import json

# Add workspace root to sys.path
workspace_root = Path(__file__).parent.parent
sys.path.insert(0, str(workspace_root))

from quantization.encoder_rvq_vae import load_rvq_vae, decode_tokens_to_motion, encode_motion_to_tokens
from scripts.visualize_motion import (
    reconstruct_positions_from_motion_process_features,
    create_animation,
    find_reference_bvh
)

def main():
    # 1. Setup paths
    model_path = workspace_root / "models" / "rvq_vae_best.pth"
    motion_dir = workspace_root / "data" / "motion-s_feats"
    norm_path = motion_dir / "normalization.npz"
    output_dir = workspace_root / "test_results_rvq"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # 2. Load model
    if not model_path.exists():
        print(f"Error: Model not found at {model_path}")
        return
    
    print(f"Loading RVQ-VAE from {model_path}...")
    model, config = load_rvq_vae(str(model_path), device)
    model.eval()
    
    # 3. Load normalization stats
    if not norm_path.exists():
        print(f"Error: Normalization stats not found at {norm_path}")
        return
    
    norm_data = np.load(norm_path)
    mean = norm_data['mean']
    std = norm_data['std']
    print(f"Loaded normalization stats from {norm_path}")
    
    # 4. Find reference BVH
    bvh_path = find_reference_bvh()
    if not bvh_path or not os.path.exists(bvh_path):
        print(f"Error: No reference BVH found for visualization. Searched path: {bvh_path}")
        return
    print(f"Using reference BVH: {bvh_path}")
    
    # 5. Pick samples
    all_files = list(motion_dir.glob("*.npy"))
    # Filter out normalization.npy if it exists
    all_files = [f for f in all_files if f.name != "normalization.npy"]
    
    num_samples = min(20, len(all_files))
    samples = random.sample(all_files, num_samples)
    print(f"Selected {num_samples} random samples for testing.")
    
    metrics = []
    
    # 6. Process samples
    for i, sample_path in enumerate(tqdm(samples, desc="Processing samples")):
        sample_id = sample_path.stem
        
        # Load original
        orig_motion = np.load(sample_path).astype(np.float32)
        
        # Normalize for encoding
        norm_motion = (orig_motion - mean) / std
        
        # Encode & Decode
        try:
            tokens = encode_motion_to_tokens(norm_motion, model, device)
            recon_norm_motion = decode_tokens_to_motion(tokens, model, device)
            
            # Truncate to original length to avoid shape mismatch (due to downsampling padding)
            recon_norm_motion = recon_norm_motion[:orig_motion.shape[0]]
            
            # Denormalize
            recon_motion = recon_norm_motion * std + mean
            
            # Compute metrics
            mse = np.mean((orig_motion - recon_motion) ** 2)
            mae = np.mean(np.abs(orig_motion - recon_motion))
            metrics.append({
                'id': sample_id,
                'mse': float(mse),
                'mae': float(mae)
            })
            
            # 7. Visualize
            # Reconstruct positions for original
            orig_pos, joint_hierarchy, joint_names = reconstruct_positions_from_motion_process_features(
                orig_motion, bvh_path
            )
            
            # Reconstruct positions for reconstructed
            recon_pos, _, _ = reconstruct_positions_from_motion_process_features(
                recon_motion, bvh_path
            )
            
            # Save original animation
            orig_anim_path = output_dir / f"sample_{i+1}_orig_{sample_id}.mp4"
            create_animation(orig_pos[::2], joint_hierarchy, joint_names, str(orig_anim_path), 
                            fps=15, title=f"Original: {sample_id}")
            
            # Save reconstructed animation
            recon_anim_path = output_dir / f"sample_{i+1}_recon_{sample_id}.mp4"
            create_animation(recon_pos[::2], joint_hierarchy, joint_names, str(recon_anim_path), 
                            fps=15, title=f"Reconstructed (MSE={mse:.4f}): {sample_id}")
            
        except Exception as e:
            print(f"Error processing {sample_id}: {e}")
            import traceback
            traceback.print_exc()
            continue
            
    # 8. Save metrics and summary
    if metrics:
        avg_mse = sum(m['mse'] for m in metrics) / len(metrics)
        avg_mae = sum(m['mae'] for m in metrics) / len(metrics)
        
        summary = {
            'avg_mse': avg_mse,
            'avg_mae': avg_mae,
            'samples': metrics
        }
        
        with open(output_dir / "test_metrics.json", 'w') as f:
            json.dump(summary, f, indent=2)
            
        print("\n" + "="*50)
        print("Testing Summary:")
        print(f"Average MSE: {avg_mse:.6f}")
        print(f"Average MAE: {avg_mae:.6f}")
        print(f"Results saved to: {output_dir}")
        print("="*50)

if __name__ == "__main__":
    main()
