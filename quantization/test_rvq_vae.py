#!/usr/bin/env python3
"""
Test script for Residual Vector Quantization VAE (RVQ-VAE).
Tests the trained RVQ-VAE on sample sequences and evaluates reconstruction quality.

Usage:
    python test_rvq_vae.py --batch_summary data/batch_summary.npz --model_dir models --num_samples 5
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn as nn
import json
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from mpl_toolkits.mplot3d import Axes3D
import logging
from sklearn.decomposition import PCA
import glob

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))
from quantization.encoder_rvq_vae import (
    RVQVAE,
    load_rvq_vae,
    encode_motion_to_tokens,
    decode_tokens_to_motion
)

# Import pymotion for skeleton reconstruction
try:
    from pymotion.rotations import ortho6d
    from pymotion.ops import skeleton
    from pymotion.io.bvh import BVH
    PYMOTION_AVAILABLE = True
except ImportError:
    PYMOTION_AVAILABLE = False


def setup_logging(log_level=logging.INFO):
    """Setup basic logging."""
    logging.basicConfig(
        level=log_level,
        format='%(levelname)s - %(message)s'
    )
    return logging.getLogger('RVQVAETest')


def find_latest_checkpoint(model_dir, logger=None):
    """
    Find the most recent checkpoint in model directory.
    
    Args:
        model_dir: Directory containing checkpoints
        logger: Logger instance
    
    Returns:
        Path to latest checkpoint, or None if not found
    """
    model_dir = Path(model_dir)
    
    # Look for checkpoints
    checkpoint_patterns = [
        "rvq_vae_best.pth",
        "rvq_vae_final.pth",
        "rvq_vae_epoch_*.pth"
    ]
    
    checkpoints = []
    for pattern in checkpoint_patterns:
        if '*' in pattern:
            checkpoints.extend(model_dir.glob(pattern))
        else:
            checkpoint_path = model_dir / pattern
            if checkpoint_path.exists():
                checkpoints.append(checkpoint_path)
    
    if not checkpoints:
        return None
    
    # Sort by modification time (most recent first)
    checkpoints.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    
    # Prefer best.pth or final.pth over epoch checkpoints
    for checkpoint in checkpoints:
        if checkpoint.name in ['rvq_vae_best.pth', 'rvq_vae_final.pth']:
            if logger:
                logger.info(f"Found checkpoint: {checkpoint.name}")
            return checkpoint
    
    # Otherwise return most recent epoch checkpoint
    if logger:
        logger.info(f"Found checkpoint: {checkpoints[0].name}")
    return checkpoints[0]


def load_model(model_dir, device='cuda' if torch.cuda.is_available() else 'cpu', logger=None):
    """
    Load trained RVQ-VAE model from checkpoint.
    
    Args:
        model_dir: Directory containing saved models
        device: Device to load models on
        logger: Logger instance
    
    Returns:
        model, config
    """
    model_dir = Path(model_dir)
    
    if logger:
        logger.info(f"Loading model from {model_dir}")
    
    # Find latest checkpoint
    checkpoint_path = find_latest_checkpoint(model_dir, logger)
    if checkpoint_path is None:
        raise FileNotFoundError(f"No checkpoint found in {model_dir}")
    
    if logger:
        logger.info(f"Loading checkpoint: {checkpoint_path}")
    
    # Load model
    model, config = load_rvq_vae(checkpoint_path, device)
    
    if logger:
        logger.info(f"Model loaded successfully")
        logger.info(f"  - Input dim: {config.get('input_dim', 'N/A')}")
        logger.info(f"  - Latent dim: {config.get('latent_dim', 'N/A')}")
        logger.info(f"  - Num quantizers: {config.get('num_quantizers', 'N/A')}")
        logger.info(f"  - Codebook size: {config.get('num_embeddings', 'N/A')}")
        logger.info(f"  - Downsampling ratio: {config.get('downsampling_ratio', 'N/A')}")
    
    return model, config


def load_test_sequences(batch_summary_path, num_samples=5, random_seed=42, logger=None):
    """
    Load sample sequences for testing.
    
    Args:
        batch_summary_path: Path to batch_summary.npz
        num_samples: Number of sequences to sample
        random_seed: Random seed for reproducibility
        logger: Logger instance
    
    Returns:
        list of (sequence, length, seq_idx, info, d_pose_unnorm, mean, std) tuples
    """
    if logger:
        logger.info(f"Loading test sequences from {batch_summary_path}")
    
    data = np.load(batch_summary_path, allow_pickle=True)
    
    # Check if it's the new batch summary format or old format
    if 'all_normalized_features' in data:
        # Old format: already processed
        all_features = data['all_normalized_features']
        sequence_lengths = data['sequence_lengths']
        sequence_starts = data['sequence_starts']
        
        # Sample random sequences
        np.random.seed(random_seed)
        num_sequences = len(sequence_lengths)
        sample_indices = np.random.choice(num_sequences, size=min(num_samples, num_sequences), replace=False)
        
        sequences = []
        for idx in sample_indices:
            start_idx = sequence_starts[idx]
            length = sequence_lengths[idx]
            end_idx = start_idx + length
            
            sequence = all_features[start_idx:end_idx]
            sequences.append((sequence, length, idx, None, None, None, None))  # No info for old format
        
        if logger:
            logger.info("Loaded preprocessed data (old format)")
            logger.info(f"Loaded {len(sequences)} test sequences")
            for i, (seq, length, idx, _, _, _, _) in enumerate(sequences):
                logger.info(f"  Sample {i+1}: Sequence #{idx}, Length={length}, Shape={seq.shape}")
        
    elif 'd_pose' in data:
        # New batch summary format: need to process
        if logger:
            logger.info("Detected batch summary format - processing...")
        
        d_poses = data['d_pose']  # Object array of (N_i, D) arrays
        joint_names_list = data.get('joint_names', [None] * len(d_poses))
        info_list = data.get('info', [None] * len(d_poses))
        
        num_sequences = len(d_poses)
        
        # Sample random sequences
        np.random.seed(random_seed)
        sample_indices = np.random.choice(num_sequences, size=min(num_samples, num_sequences), replace=False)
        
        sequences = []
        for idx in sample_indices:
            d_pose = d_poses[idx]  # (N, D)
            joint_names = joint_names_list[idx] if idx < len(joint_names_list) else None
            info = info_list[idx] if idx < len(info_list) else None
            
            # Extract info if it's a numpy array (object array)
            if isinstance(info, np.ndarray) and info.dtype == object:
                info = info.item()
            elif not isinstance(info, dict):
                if hasattr(info, 'item'):
                    info = info.item()
                else:
                    info = {}
            
            # Normalize features (same as in train_tokenizer.py)
            # Compute mean and std for this sequence
            feature_mean = np.mean(d_pose, axis=0, keepdims=True)
            feature_std = np.std(d_pose, axis=0, keepdims=True)
            feature_std = np.where(feature_std < 1e-8, 1.0, feature_std)
            
            normalized_sequence = (d_pose - feature_mean) / feature_std
            length = normalized_sequence.shape[0]
            
            # Store: (normalized_seq, d_pose_unnorm, length, idx, info, mean, std)
            sequences.append((normalized_sequence, d_pose, length, idx, info, feature_mean, feature_std))
        
        if logger:
            logger.info(f"Loaded {len(sequences)} test sequences from batch summary")
            for i, (seq, d_pose, length, idx, info, mean, std) in enumerate(sequences):
                logger.info(f"  Sample {i+1}: Sequence #{idx}, Length={length}, Shape={seq.shape}")
                if info and isinstance(info, dict):
                    logger.info(f"    Feature dim: {info.get('total_dim', 'N/A')}, "
                              f"Joints: {info.get('num_joints', 'N/A')}")
    
    else:
        raise ValueError("Unknown data format. Expected 'all_normalized_features' or 'd_pose' key.")
    
    return sequences


def pad_sequence_to_divisible(sequence, downsampling_ratio=4):
    """
    Pad sequence to be divisible by downsampling ratio.
    
    Args:
        sequence: (N, D) numpy array
        downsampling_ratio: Downsampling ratio
    
    Returns:
        padded_sequence: (N', D) numpy array where N' % downsampling_ratio == 0
        original_length: Original length N
    """
    original_length = sequence.shape[0]
    
    if original_length % downsampling_ratio != 0:
        target_length = ((original_length // downsampling_ratio) + 1) * downsampling_ratio
        pad_length = target_length - original_length
        padding = np.zeros((pad_length, sequence.shape[1]))
        padded_sequence = np.vstack([sequence, padding])
    else:
        padded_sequence = sequence
    
    return padded_sequence, original_length


def reconstruct_sequence(model, sequence, device, downsampling_ratio=4, logger=None):
    """
    Encode and decode a sequence using RVQ-VAE.
    
    Args:
        model: Trained RVQ-VAE model
        sequence: (N, D) numpy array
        device: Device to run on
        downsampling_ratio: Downsampling ratio
        logger: Logger instance
    
    Returns:
        original: (N, D) numpy array (original, possibly padded)
        reconstructed: (N, D) numpy array (reconstructed)
        tokens: List of (n,) numpy arrays, one per quantization layer
        compression_ratio: Compression ratio
        original_length: Original sequence length before padding
    """
    if logger:
        logger.info("Reconstructing sequence with RVQ-VAE...")
    
    # Pad sequence
    padded_sequence, original_length = pad_sequence_to_divisible(sequence, downsampling_ratio)
    
    # Encode to tokens
    tokens = encode_motion_to_tokens(padded_sequence, model, device)
    
    # Decode from tokens
    reconstructed = decode_tokens_to_motion(tokens, model, device)
    
    # Calculate compression ratio
    n_tokens = tokens[0].shape[0]
    temporal_cr = original_length / n_tokens
    original_size = padded_sequence.shape[0] * padded_sequence.shape[1]
    latent_size = n_tokens * model.latent_dim * model.num_quantizers
    compression_ratio = original_size / latent_size
    
    # Also calculate token-level compression
    num_tokens_total = sum(t.shape[0] for t in tokens)
    token_compression = original_size / (num_tokens_total * 1)  # Each token is 1 integer
    
    if logger:
        logger.info(f"  Compression: {original_length}→{n_tokens} tokens "
                    f"({temporal_cr:.1f}× temporal)")
        logger.info(f"  Token compression: {token_compression:.2f}×")
        logger.info(f"  Number of quantization layers: {len(tokens)}")
        for v, t in enumerate(tokens):
            unique_tokens = len(np.unique(t))
            logger.info(f"    Layer {v}: {unique_tokens}/{model.rvq.quantizers[v].num_embeddings} unique tokens")
    
    return padded_sequence, reconstructed, tokens, compression_ratio, original_length


def reconstruct_positions_from_dpose(d_pose, info, bvh_path=None):
    """
    Reconstruct positions from d_pose features using the original BVH hierarchy.
    
    Args:
        d_pose: (N, D) array of d_pose features
        info: Dictionary with feature info (rot_6d_range, rotating_joint_indices, etc.)
        bvh_path: Optional path to BVH file. If None, will try to find it.
    
    Returns:
        global_positions: (N, J, 3) array of joint positions
        joint_hierarchy: Dictionary mapping joint index to parent index
        joint_names: List of joint names
    """
    if not PYMOTION_AVAILABLE:
        raise ImportError("pymotion is required for position reconstruction")
    
    # Try to find BVH file if not provided
    if bvh_path is None:
        possible_paths = [
            "/home/anthony_signvrse/KaggleXsignvrse/motion-s/War.bvh",
            "/home/anthony_signvrse/KaggleXsignvrse/motion-s/A lot.bvh",
        ]
        for path in possible_paths:
            if Path(path).exists():
                bvh_path = path
                break
        
        if bvh_path is None:
            raise FileNotFoundError("Could not find BVH file for reconstruction")
    
    # Load BVH to get hierarchy
    bvh = BVH()
    bvh.load(bvh_path)
    _, _, parents, offsets, _, _ = bvh.get_data()
    joint_names = bvh.data['names']
    
    num_frames = d_pose.shape[0]
    num_joints = info['num_joints']
    num_rot_joints = info['num_rotating_joints']
    rot_joint_indices = info['rotating_joint_indices']
    
    # Extract 6D rotations
    rot_range = info['rot_6d_range']
    rot_6d_flat = d_pose[:, rot_range[0]:rot_range[1]]  # (N, num_rot_joints * 6)
    rot_6d = rot_6d_flat.reshape(num_frames, num_rot_joints, 6)  # (N, num_rot_joints, 6)
    
    # Convert 6D to quaternions using pymotion's ortho6d
    from pymotion.rotations import quat
    
    # Create full 6D array for all joints
    all_joints_6d = np.zeros((num_frames, num_joints, 6))
    
    for f in range(num_frames):
        for ri, ji in enumerate(rot_joint_indices):
            all_joints_6d[f, ji] = rot_6d[f, ri]
        # Set identity 6D for non-rotating joints (EndSites)
        for ji in range(num_joints):
            if ji not in rot_joint_indices:
                all_joints_6d[f, ji] = [1, 0, 0, 0, 1, 0]
    
    # Convert 6D to quaternions
    local_quaternions = np.zeros((num_frames, num_joints, 4))
    
    for f in range(num_frames):
        frame_6d = all_joints_6d[f]  # (num_joints, 6)
        
        for ji in range(num_joints):
            joint_6d = frame_6d[ji]  # (6,)
            
            # Reshape to (3, 2) format that ortho6d.to_matrix expects
            joint_6d_reshaped = joint_6d.reshape(3, 2)
            joint_6d_for_matrix = joint_6d_reshaped.reshape(1, 3, 2)
            
            # Use pymotion's ortho6d.to_matrix for exact conversion
            rot_mat = ortho6d.to_matrix(joint_6d_for_matrix)[0]  # (3, 3)
            
            # Convert rotation matrix to quaternion
            quat_wxyz = quat.from_matrix(rot_mat)  # (w, x, y, z)
            local_quaternions[f, ji] = quat_wxyz
    
    # Forward kinematics
    root_positions = np.zeros((num_frames, 3))  # Centered motion (root at origin)
    global_positions, _ = skeleton.fk(
        local_quaternions, root_positions, offsets, parents
    )
    
    # Build joint hierarchy dictionary for visualization
    joint_hierarchy = {}
    for ji in range(num_joints):
        parent_idx = parents[ji]
        if parent_idx >= 0:  # Has a parent
            joint_hierarchy[ji] = int(parent_idx)
        else:  # Root joint
            joint_hierarchy[ji] = None
    
    return global_positions, joint_hierarchy, joint_names


def compute_metrics(original, reconstructed, original_length=None):
    """
    Compute reconstruction metrics.
    
    Args:
        original: (N, D) numpy array
        reconstructed: (N, D) numpy array
        original_length: If provided, only compute metrics on first N frames
    
    Returns:
        dict of metrics
    """
    # Only compute on non-padded frames
    if original_length is not None:
        original = original[:original_length]
        reconstructed = reconstructed[:original_length]
    
    # MSE (Mean Squared Error)
    mse = np.mean((original - reconstructed) ** 2)
    
    # RMSE (Root Mean Squared Error)
    rmse = np.sqrt(mse)
    
    # MAE (Mean Absolute Error)
    mae = np.mean(np.abs(original - reconstructed))
    
    # Per-frame error
    per_frame_mse = np.mean((original - reconstructed) ** 2, axis=1)
    
    # Per-dimension error
    per_dim_mse = np.mean((original - reconstructed) ** 2, axis=0)
    
    # Correlation (average across dimensions)
    correlations = []
    for i in range(original.shape[1]):
        o = original[:, i]
        r = reconstructed[:, i]
        std_o, std_r = np.std(o), np.std(r)
        if std_o > 1e-6 and std_r > 1e-6:
            corr = np.corrcoef(o, r)[0, 1]
            correlations.append(corr)
        else:
            correlations.append(0.0)
    avg_correlation = np.mean(correlations) if correlations else 0.0
    
    # R² Score (coefficient of determination)
    ss_res = np.sum((original - reconstructed) ** 2)
    ss_tot = np.sum((original - np.mean(original, axis=0)) ** 2)
    r2_score = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
    
    return {
        'mse': mse,
        'rmse': rmse,
        'mae': mae,
        'per_frame_mse': per_frame_mse,
        'per_dim_mse': per_dim_mse,
        'avg_correlation': avg_correlation,
        'r2_score': r2_score,
        'max_error': np.max(np.abs(original - reconstructed)),
        'min_error': np.min(np.abs(original - reconstructed)),
    }


def plot_reconstruction(original, reconstructed, metrics, tokens, sample_idx, 
                       original_length, output_path, num_dims_to_plot=10, num_quantizers=6):
    """
    Plot original vs reconstructed sequence.
    
    Args:
        original: (N, D) numpy array
        reconstructed: (N, D) numpy array
        metrics: dict of metrics
        tokens: List of (n,) numpy arrays, one per quantization layer
        sample_idx: Sample index for title
        original_length: Original sequence length (before padding)
        output_path: Path to save plot
        num_dims_to_plot: Number of dimensions to plot
        num_quantizers: Number of quantization layers
    """
    D = original.shape[1]
    dims_to_plot = min(num_dims_to_plot, D)
    
    fig = plt.figure(figsize=(18, 16))
    gs = GridSpec(6, 2, figure=fig, hspace=0.3, wspace=0.3)
    
    # Plot 1: First few dimensions over time
    ax1 = fig.add_subplot(gs[0, :])
    for i in range(dims_to_plot):
        ax1.plot(original[:original_length, i], alpha=0.7, linewidth=2, label=f'Orig Dim {i}')
        ax1.plot(reconstructed[:original_length, i], '--', alpha=0.7, linewidth=1.5, label=f'Recon Dim {i}')
    ax1.axvline(x=original_length, color='red', linestyle=':', linewidth=2, label='Padding starts')
    ax1.set_xlabel('Frame')
    ax1.set_ylabel('Value')
    ax1.set_title(f'Sample {sample_idx}: Original vs Reconstructed (First {dims_to_plot} dims)')
    ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8, ncol=2)
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Per-frame MSE
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.plot(metrics['per_frame_mse'][:original_length], linewidth=2)
    ax2.axvline(x=original_length, color='red', linestyle=':', linewidth=2, label='Padding starts')
    ax2.set_xlabel('Frame')
    ax2.set_ylabel('MSE')
    ax2.set_title('Per-Frame Reconstruction Error')
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Per-dimension MSE
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.bar(range(len(metrics['per_dim_mse'])), metrics['per_dim_mse'])
    ax3.set_xlabel('Dimension')
    ax3.set_ylabel('MSE')
    ax3.set_title('Per-Dimension Reconstruction Error')
    ax3.grid(True, alpha=0.3, axis='y')
    
    # Plot 4: Token distribution across layers
    ax4 = fig.add_subplot(gs[2, :])
    for v, token_seq in enumerate(tokens):
        unique_tokens, counts = np.unique(token_seq, return_counts=True)
        ax4.scatter([v] * len(unique_tokens), unique_tokens, 
                   s=counts * 2, alpha=0.6, label=f'Layer {v}')
    ax4.set_xlabel('Quantization Layer')
    ax4.set_ylabel('Token Index')
    ax4.set_title('Token Distribution Across Quantization Layers')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # Plot 5: Token usage per layer (histogram)
    ax5 = fig.add_subplot(gs[3, :])
    for v, token_seq in enumerate(tokens):
        unique_tokens, counts = np.unique(token_seq, return_counts=True)
        ax5.bar(range(len(unique_tokens)), counts, alpha=0.6, label=f'Layer {v}')
    ax5.set_xlabel('Unique Token Index')
    ax5.set_ylabel('Usage Count')
    ax5.set_title('Token Usage Frequency per Layer')
    ax5.legend()
    ax5.grid(True, alpha=0.3, axis='y')
    
    # Plot 6: Metrics text
    ax6 = fig.add_subplot(gs[4:, :])
    ax6.axis('off')
    
    # Token statistics
    token_stats = []
    for v, token_seq in enumerate(tokens):
        unique_count = len(np.unique(token_seq))
        total_count = len(token_seq)
        token_stats.append(f"  Layer {v}: {unique_count}/{total_count} unique tokens")
    
    metrics_text = f"""
    Reconstruction Metrics:
    ─────────────────────────────────────────────────
    MSE:              {metrics['mse']:.6f}
    RMSE:             {metrics['rmse']:.6f}
    MAE:              {metrics['mae']:.6f}
    R² Score:         {metrics['r2_score']:.6f}
    Avg Correlation:  {metrics['avg_correlation']:.6f}
    Max Error:        {metrics['max_error']:.6f}
    Min Error:        {metrics['min_error']:.6f}
    
    Sequence Info:
    ─────────────────────────────────────────────────
    Original Length:  {original_length} frames
    Padded Length:    {original.shape[0]} frames
    Feature Dims:     {D}
    Num Tokens:       {len(tokens[0])}
    Num Layers:       {len(tokens)}
    
    Token Statistics:
    ─────────────────────────────────────────────────
{chr(10).join(token_stats)}
    """
    ax6.text(0.1, 0.5, metrics_text, fontsize=11, family='monospace',
             verticalalignment='center')
    
    plt.suptitle(f'RVQ-VAE Test - Sample {sample_idx}', 
                 fontsize=16, fontweight='bold', y=0.998)
    
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def test_rvq_vae(
    batch_summary_path,
    model_dir,
    output_dir,
    num_samples=5,
    random_seed=42,
    device='cuda' if torch.cuda.is_available() else 'cpu',
    log_level=logging.INFO,
    bvh_path=None
):
    """
    Test the trained RVQ-VAE on sample sequences.
    
    Args:
        batch_summary_path: Path to batch_summary.npz
        model_dir: Directory containing trained models
        output_dir: Directory to save test results
        num_samples: Number of sequences to test
        random_seed: Random seed for sampling
        device: Device to run on
        log_level: Logging level
        bvh_path: Optional path to BVH file for skeleton reconstruction
    """
    logger = setup_logging(log_level)
    
    logger.info("=" * 60)
    logger.info("RVQ-VAE Testing")
    logger.info("=" * 60)
    logger.info(f"Device: {device}")
    logger.info(f"Model directory: {model_dir}")
    logger.info(f"Output directory: {output_dir}")
    logger.info(f"PyTorch version: {torch.__version__}")
    logger.info(f"CUDA available: {torch.cuda.is_available()}")
    if PYMOTION_AVAILABLE:
        logger.info("pymotion available: Yes (skeleton reconstruction enabled)")
    else:
        logger.info("pymotion available: No (skeleton reconstruction disabled)")
    
    # Create output directory
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load model
    model, config = load_model(model_dir, device, logger)
    downsampling_ratio = config.get('downsampling_ratio', 4)
    
    # Load test sequences
    test_sequences = load_test_sequences(batch_summary_path, num_samples, random_seed, logger)
    
    # Test each sequence
    logger.info("=" * 60)
    logger.info("Testing sequences...")
    logger.info("=" * 60)
    
    all_metrics = []
    
    for i, seq_data in enumerate(test_sequences):
        # Handle both old and new formats
        if len(seq_data) == 7:  # New format
            sequence, d_pose_unnorm, length, seq_idx, info, feature_mean, feature_std = seq_data
        else:  # Old format: (sequence, length, seq_idx, None, None, None, None)
            sequence, length, seq_idx, _, _, _, _ = seq_data
            d_pose_unnorm = None
            info = None
            feature_mean = None
            feature_std = None
        
        logger.info(f"\nProcessing Sample {i+1}/{len(test_sequences)} (Sequence #{seq_idx})...")
        
        # Reconstruct features
        original, reconstructed, tokens, compression_ratio, original_length = reconstruct_sequence(
            model, sequence, device, downsampling_ratio, logger
        )
        
        # Denormalize reconstructed features if we have mean/std (for skeleton reconstruction)
        reconstructed_d_pose_unnorm = None
        if feature_mean is not None and feature_std is not None:
            # Only denormalize the original length (before padding)
            reconstructed_normalized = reconstructed[:original_length]
            reconstructed_d_pose_unnorm = reconstructed_normalized * feature_std + feature_mean
        
        # Compute metrics
        metrics = compute_metrics(original, reconstructed, original_length)
        all_metrics.append(metrics)
        
        logger.info(f"  Compression ratio: {compression_ratio:.2f}x")
        logger.info(f"  MSE: {metrics['mse']:.6f}")
        logger.info(f"  RMSE: {metrics['rmse']:.6f}")
        logger.info(f"  MAE: {metrics['mae']:.6f}")
        logger.info(f"  R² Score: {metrics['r2_score']:.6f}")
        logger.info(f"  Avg Correlation: {metrics['avg_correlation']:.6f}")
        
        # Plot feature reconstruction
        plot_path = output_dir / f"reconstruction_sample_{i+1}_seq_{seq_idx}.png"
        plot_reconstruction(original, reconstructed, metrics, tokens, i+1, 
                          original_length, plot_path, num_quantizers=model.num_quantizers)
        logger.info(f"  Plot saved: {plot_path}")
        
        # If we have info and pymotion is available, reconstruct skeleton from RECONSTRUCTED d_pose
        if info and PYMOTION_AVAILABLE and reconstructed_d_pose_unnorm is not None:
            try:
                logger.info("  Reconstructing skeleton from RECONSTRUCTED features...")
                
                # Try to find BVH file if not provided
                bvh_file = bvh_path
                if bvh_file is None:
                    possible_paths = [
                        "/home/anthony_signvrse/KaggleXsignvrse/motion-s/War.bvh",
                        "/home/anthony_signvrse/KaggleXsignvrse/motion-s/A lot.bvh",
                    ]
                    for path in possible_paths:
                        if Path(path).exists():
                            bvh_file = path
                            break
                
                if bvh_file and Path(bvh_file).exists():
                    # Reconstruct positions from RECONSTRUCTED unnormalized d_pose (not original)
                    positions, joint_hierarchy, joint_names_skel = reconstruct_positions_from_dpose(
                        reconstructed_d_pose_unnorm, info, bvh_file
                    )
                    
                    logger.info(f"  Skeleton reconstructed: {positions.shape}")
                    logger.info(f"  Joints: {len(joint_names_skel)}")
                    
                    # Visualize skeleton for first frame
                    frame_idx = min(4, positions.shape[0] - 1)
                    frame_positions = positions[frame_idx]
                    
                    # Create 3D skeleton plot
                    fig = plt.figure(figsize=(12, 10))
                    ax = fig.add_subplot(111, projection='3d')
                    
                    # Calculate figure limits
                    last_joint_pos = frame_positions[-1]
                    lim_min = np.abs(np.min(last_joint_pos))
                    lim_max = np.abs(np.max(last_joint_pos))
                    figure_limit = lim_min if lim_min > lim_max else lim_max
                    
                    # Draw skeleton
                    ax.set_axis_off()
                    ax.set_xlim(-0.6*figure_limit, 0.6*figure_limit)
                    ax.set_ylim(-0.6*figure_limit, 0.6*figure_limit)
                    ax.set_zlim(-0.2*figure_limit, 1.*figure_limit)
                    
                    for child_idx in range(len(joint_names_skel)):
                        parent_idx = joint_hierarchy[child_idx]
                        if parent_idx is not None and parent_idx >= 0:
                            ax.plot(xs=[frame_positions[parent_idx, 0], frame_positions[child_idx, 0]],
                                   zs=[frame_positions[parent_idx, 1], frame_positions[child_idx, 1]],
                                   ys=[frame_positions[parent_idx, 2], frame_positions[child_idx, 2]], 
                                   c='blue', lw=2.5, alpha=0.8)
                    
                    ax.set_title(f'Reconstructed Skeleton - Sample {i+1}, Frame {frame_idx}')
                    
                    skeleton_path = output_dir / f"skeleton_sample_{i+1}_seq_{seq_idx}.png"
                    plt.savefig(skeleton_path, dpi=100, bbox_inches='tight')
                    plt.close()
                    logger.info(f"  Skeleton plot saved: {skeleton_path}")
                else:
                    logger.info("  BVH file not found - skipping skeleton reconstruction")
                    
            except Exception as e:
                logger.warning(f"  Failed to reconstruct skeleton: {e}")
                import traceback
                logger.debug(traceback.format_exc())
    
    # Aggregate metrics
    logger.info("\n" + "=" * 60)
    logger.info("Aggregate Metrics (across all samples)")
    logger.info("=" * 60)
    
    avg_metrics = {
        'mse': np.mean([m['mse'] for m in all_metrics]),
        'rmse': np.mean([m['rmse'] for m in all_metrics]),
        'mae': np.mean([m['mae'] for m in all_metrics]),
        'r2_score': np.mean([m['r2_score'] for m in all_metrics]),
        'avg_correlation': np.mean([m['avg_correlation'] for m in all_metrics]),
        'max_error': np.mean([m['max_error'] for m in all_metrics]),
    }
    
    for metric_name, metric_value in avg_metrics.items():
        logger.info(f"  {metric_name.upper()}: {metric_value:.6f}")
    
    # Save aggregate metrics
    metrics_path = output_dir / "test_metrics.json"
    with open(metrics_path, 'w') as f:
        json.dump({
            'individual_metrics': [
                {k: float(v) if not isinstance(v, np.ndarray) else v.tolist() 
                 for k, v in m.items()}
                for m in all_metrics
            ],
            'aggregate_metrics': avg_metrics,
            'config': config
        }, f, indent=2)
    logger.info(f"\nMetrics saved: {metrics_path}")
    
    logger.info("\n" + "=" * 60)
    logger.info("Testing complete!")
    logger.info("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Test trained RVQ-VAE on sample sequences."
    )
    parser.add_argument(
        "--batch_summary",
        required=True,
        help="Path to batch_summary.npz"
    )
    parser.add_argument(
        "--model_dir",
        required=True,
        help="Directory containing trained models"
    )
    parser.add_argument(
        "--output_dir",
        default="./test_results_rvq",
        help="Directory to save test results (default: ./test_results_rvq)"
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=5,
        help="Number of sequences to test (default: 5)"
    )
    parser.add_argument(
        "--random_seed",
        type=int,
        default=42,
        help="Random seed for sampling sequences (default: 42)"
    )
    parser.add_argument(
        "--log_level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level (default: INFO)"
    )
    parser.add_argument(
        "--bvh_path",
        type=str,
        default=None,
        help="Optional path to BVH file for skeleton reconstruction"
    )
    
    args = parser.parse_args()
    
    # Convert log level
    log_level = getattr(logging, args.log_level)
    
    # Validate inputs
    if not os.path.exists(args.batch_summary):
        print(f"Error: Batch summary file {args.batch_summary} does not exist")
        sys.exit(1)
    
    if not os.path.exists(args.model_dir):
        print(f"Error: Model directory {args.model_dir} does not exist")
        sys.exit(1)
    
    try:
        test_rvq_vae(
            batch_summary_path=args.batch_summary,
            model_dir=args.model_dir,
            output_dir=args.output_dir,
            num_samples=args.num_samples,
            random_seed=args.random_seed,
            log_level=log_level,
            bvh_path=args.bvh_path
        )
    except Exception as e:
        print(f"Error during testing: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

