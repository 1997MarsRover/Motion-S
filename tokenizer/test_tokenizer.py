#!/usr/bin/env python3
"""
Test script for Motion Tokenizer (Encoder-Decoder).
Tests the trained encoder-decoder on sample sequences and evaluates reconstruction quality.

Usage:
    python test_tokenizer.py --batch_summary batch_summary.npz --model_dir ./tokenizer_models --num_samples 5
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
import logging
from sklearn.decomposition import PCA

from encoder import MotionEncoder, MotionDecoder


def setup_logging(log_level=logging.INFO):
    """Setup basic logging."""
    logging.basicConfig(
        level=log_level,
        format='%(levelname)s - %(message)s'
    )
    return logging.getLogger('TokenizerTest')


def load_model(model_dir, device='cuda' if torch.cuda.is_available() else 'cpu', logger=None):
    """
    Load trained encoder and decoder models.
    
    Args:
        model_dir: Directory containing saved models
        device: Device to load models on
        logger: Logger instance
    
    Returns:
        encoder, decoder, config
    """
    model_dir = Path(model_dir)
    
    if logger:
        logger.info(f"Loading models from {model_dir}")
    
    # Load config
    config_path = model_dir / "tokenizer_config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, 'r') as f:
        config = json.load(f)
    
    if logger:
        logger.info(f"Config loaded: latent_dim={config['latent_dim']}, "
                   f"downsampling_ratio={config['downsampling_ratio']}")
    
    # Initialize models
    encoder = MotionEncoder(
        input_dim=config['D_POSE'],
        latent_dim=config['latent_dim'],
        downsampling_ratio=config['downsampling_ratio'],
        num_layers=config['num_layers'],
        hidden_dim=config['hidden_dim']
    )
    
    decoder = MotionDecoder(
        output_dim=config['D_POSE'],
        latent_dim=config['latent_dim'],
        downsampling_ratio=config['downsampling_ratio'],
        num_layers=config['num_layers'],
        hidden_dim=config['hidden_dim']
    )
    
    # Load weights
    encoder_path = model_dir / "encoder_final.pth"
    decoder_path = model_dir / "decoder_final.pth"
    
    if not encoder_path.exists() or not decoder_path.exists():
        raise FileNotFoundError(f"Model files not found in {model_dir}")
    
    encoder.load_state_dict(torch.load(encoder_path, map_location=device))
    decoder.load_state_dict(torch.load(decoder_path, map_location=device))
    
    encoder.to(device)
    decoder.to(device)
    
    encoder.eval()
    decoder.eval()
    
    if logger:
        logger.info("Models loaded and set to eval mode")
    
    return encoder, decoder, config


def load_test_sequences(batch_summary_path, num_samples=5, random_seed=42, logger=None):
    """
    Load sample sequences for testing.
    
    Args:
        batch_summary_path: Path to batch_summary.npz
        num_samples: Number of sequences to sample
        random_seed: Random seed for reproducibility
        logger: Logger instance
    
    Returns:
        list of (sequence, length) tuples
    """
    if logger:
        logger.info(f"Loading test sequences from {batch_summary_path}")
    
    data = np.load(batch_summary_path)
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
        sequences.append((sequence, length, idx))
    
    if logger:
        logger.info(f"Loaded {len(sequences)} test sequences")
        for i, (seq, length, idx) in enumerate(sequences):
            logger.info(f"  Sample {i+1}: Sequence #{idx}, Length={length}, Shape={seq.shape}")
    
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


def reconstruct_sequence(encoder, decoder, sequence, device, downsampling_ratio=4, logger=None):
    """
    Encode and decode a sequence.
    
    Args:
        encoder: Trained encoder
        decoder: Trained decoder
        sequence: (N, D) numpy array
        device: Device to run on
        downsampling_ratio: Downsampling ratio
        logger: Logger instance
    Returns:
        original: (N, D) numpy array (original, possibly padded)
        reconstructed: (N, D) numpy array (reconstructed)
        latent: (latent_dim, n) numpy array (latent representation)
        compression_ratio: Compression ratio
    """
    if logger:
        logger.info("Reconstructing sequence...")
    
    # Pad sequence
    padded_sequence, original_length = pad_sequence_to_divisible(sequence, downsampling_ratio)
    
    # Convert to tensor: (1, D, N)
    x = torch.from_numpy(padded_sequence).float().T.unsqueeze(0).to(device)
    
    with torch.no_grad():
        # Encode
        latent = encoder(x)  # (1, latent_dim, n)
        
        # Decode
        reconstructed = decoder(latent)  # (1, D, N)
    
    # Convert back to numpy: (N, D)
    original_np = x.squeeze(0).T.cpu().numpy()
    reconstructed_np = reconstructed.squeeze(0).T.cpu().numpy()
    latent_np = latent.squeeze(0).cpu().numpy()
    
    # Calculate compression ratio
    n_tokens = latent_np.shape[1]
    temporal_cr = original_length / n_tokens
    original_size = original_np.shape[0] * original_np.shape[1]
    latent_size = latent_np.shape[0] * latent_np.shape[1]
    compression_ratio = original_size / latent_size

    if logger:
        logger.info(f" Compression: {original_length}→{n_tokens} tokens "
                    f"({temporal_cr:.1f}× temporal, {compression_ratio:.2f}× overall)")
    
    return original_np, reconstructed_np, latent_np, compression_ratio, original_length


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
        if std_o > 1e-6 and std_r > 1e-6:          # <-- NEW
            corr = np.corrcoef(o, r)[0, 1]
            correlations.append(corr)
        else:
            correlations.append(0.0)               # treat as no correlation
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


def plot_reconstruction(original, reconstructed, metrics, latent, sample_idx, 
                       original_length, output_path, num_dims_to_plot=10):
    """
    Plot original vs reconstructed sequence.
    
    Args:
        original: (N, D) numpy array
        reconstructed: (N, D) numpy array
        metrics: dict of metrics
        latent: (latent_dim, n) numpy array
        sample_idx: Sample index for title
        original_length: Original sequence length (before padding)
        output_path: Path to save plot
        num_dims_to_plot: Number of dimensions to plot
    """
    D = original.shape[1]
    dims_to_plot = min(num_dims_to_plot, D)
    
    fig = plt.figure(figsize=(16, 14))
    gs = GridSpec(5, 2, figure=fig, hspace=0.3, wspace=0.3)
    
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
    
    # Plot 4: Latent representation heatmap
    ax4 = fig.add_subplot(gs[2, :])
    im = ax4.imshow(latent, aspect='auto', cmap='viridis', interpolation='nearest')
    ax4.set_xlabel('Latent Temporal Dimension')
    ax4.set_ylabel('Latent Feature Dimension')
    ax4.set_title(f'Latent Representation (Shape: {latent.shape})')
    plt.colorbar(im, ax=ax4)
    
    # Plot 5: PCA latent trajectory
    ax5 = fig.add_subplot(gs[3, :])
    # Transpose latent to (n, latent_dim) for PCA: each time step is a sample
    latent_transposed = latent.T  # (n, latent_dim)
    
    # Only use non-padded frames for PCA
    n_frames = min(original_length, latent_transposed.shape[0])
    latent_for_pca = latent_transposed[:n_frames]
    
    if latent_for_pca.shape[1] >= 2:
        # Apply PCA to reduce to 2D
        pca = PCA(n_components=2)
        latent_2d = pca.fit_transform(latent_for_pca)
        
        # Create scatter plot with trajectory colored by time
        scatter = ax5.scatter(latent_2d[:, 0], latent_2d[:, 1], 
                             c=range(n_frames), cmap='viridis', 
                             s=30, alpha=0.7, edgecolors='black', linewidths=0.5)
        
        # Draw trajectory lines
        ax5.plot(latent_2d[:, 0], latent_2d[:, 1], 
                'gray', alpha=0.3, linewidth=1, linestyle='--')
        
        # Mark start and end
        ax5.scatter(latent_2d[0, 0], latent_2d[0, 1], 
                   c='green', s=200, marker='o', 
                   edgecolors='black', linewidths=2, label='Start', zorder=5)
        ax5.scatter(latent_2d[-1, 0], latent_2d[-1, 1], 
                   c='red', s=200, marker='s', 
                   edgecolors='black', linewidths=2, label='End', zorder=5)
        
        ax5.set_xlabel(f'PC1 (explained variance: {pca.explained_variance_ratio_[0]:.2%})')
        ax5.set_ylabel(f'PC2 (explained variance: {pca.explained_variance_ratio_[1]:.2%})')
        ax5.set_title(f'PCA Latent Trajectory (2D projection, {n_frames} frames)')
        ax5.legend()
        ax5.grid(True, alpha=0.3)
        plt.colorbar(scatter, ax=ax5, label='Frame Index')
        
        # Add explained variance info to title or as text
        total_variance = pca.explained_variance_ratio_.sum()
        ax5.text(0.02, 0.98, f'Total explained variance: {total_variance:.2%}',
                transform=ax5.transAxes, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    else:
        ax5.text(0.5, 0.5, 'Insufficient dimensions for PCA\n(need at least 2)', 
                ha='center', va='center', transform=ax5.transAxes)
        ax5.set_title('PCA Latent Trajectory (Not Available)')
    
    # Plot 6: Metrics text
    ax6 = fig.add_subplot(gs[4, :])
    ax6.axis('off')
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
    Latent Shape:     {latent.shape}
    """
    ax6.axis('off')
    ax6.text(0.1, 0.5, metrics_text, fontsize=11, family='monospace',
             verticalalignment='center')
    
    plt.suptitle(f'Motion Tokenizer Test - Sample {sample_idx}', 
                 fontsize=16, fontweight='bold', y=0.998)
    
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def test_tokenizer(
    batch_summary_path,
    model_dir,
    output_dir,
    num_samples=5,
    random_seed=42,
    device='cuda' if torch.cuda.is_available() else 'cpu',
    log_level=logging.INFO
):
    """
    Test the trained tokenizer on sample sequences.
    """
    logger = setup_logging(log_level)
    
    logger.info("=" * 60)
    logger.info("Motion Tokenizer Testing")
    logger.info("=" * 60)
    logger.info(f"Device: {device}")
    logger.info(f"Model directory: {model_dir}")
    logger.info(f"Output directory: {output_dir}")
    
    # Create output directory
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load models
    encoder, decoder, config = load_model(model_dir, device, logger)
    downsampling_ratio = config['downsampling_ratio']
    
    # Load test sequences
    test_sequences = load_test_sequences(batch_summary_path, num_samples, random_seed, logger)
    
    # Test each sequence
    logger.info("=" * 60)
    logger.info("Testing sequences...")
    logger.info("=" * 60)
    
    all_metrics = []
    
    for i, (sequence, length, seq_idx) in enumerate(test_sequences):
        logger.info(f"\nProcessing Sample {i+1}/{len(test_sequences)} (Sequence #{seq_idx})...")
        
        # Reconstruct
        original, reconstructed, latent, compression_ratio, original_length = reconstruct_sequence(
            encoder, decoder, sequence, device, downsampling_ratio
        )
        
        # Compute metrics
        metrics = compute_metrics(original, reconstructed, original_length)
        all_metrics.append(metrics)
        
        logger.info(f"  Compression ratio: {compression_ratio:.2f}x")
        logger.info(f"  MSE: {metrics['mse']:.6f}")
        logger.info(f"  RMSE: {metrics['rmse']:.6f}")
        logger.info(f"  MAE: {metrics['mae']:.6f}")
        logger.info(f"  R² Score: {metrics['r2_score']:.6f}")
        logger.info(f"  Avg Correlation: {metrics['avg_correlation']:.6f}")
        
        # Plot
        plot_path = output_dir / f"reconstruction_sample_{i+1}_seq_{seq_idx}.png"
        plot_reconstruction(original, reconstructed, metrics, latent, i+1, 
                          original_length, plot_path)
        logger.info(f"  Plot saved: {plot_path}")
    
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
        description="Test trained Motion Tokenizer on sample sequences."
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
        default="./test_results",
        help="Directory to save test results (default: ./test_results)"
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
        test_tokenizer(
            batch_summary_path=args.batch_summary,
            model_dir=args.model_dir,
            output_dir=args.output_dir,
            num_samples=args.num_samples,
            random_seed=args.random_seed,
            log_level=log_level
        )
    except Exception as e:
        print(f"Error during testing: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()