#!/usr/bin/env python3
"""
Generate sign language motion from text using trained MaskTransformer.

This script:
1. Loads the trained MaskTransformer and RVQ-VAE decoder
2. Optionally loads a trained LengthEstimator for automatic length prediction
3. Encodes text using CLIP
4. Generates motion tokens via iterative demasking
5. Decodes tokens to continuous motion using RVQ-VAE decoder

Motion Length Units:
- Token length: Number of discrete tokens (after RVQ-VAE downsampling)
- Frame length: Actual motion frames = token_length × downsampling_ratio (usually 4)
- Duration: seconds = frame_length / fps (usually 30 fps)

Example:
    40 tokens → 160 frames → 5.3 seconds @ 30fps

Usage:
    # Auto-estimate length using trained neural predictor (recommended)
    python -m transformer.generate \
        --transformer_path transformer_checkpoints/best_model.pth \
        --vq_path models/rvq_vae_best.pth \
        --length_estimator_path models/length_estimator_best.pth \
        --text "Hello, how are you?" \
        --output_path generated_motion.npy
        
    # Specify length in frames (more intuitive):
    python -m transformer.generate \
        --transformer_path transformer_checkpoints/best_model.pth \
        --text "A person waves hello" \
        --motion_frames 120  # 4 seconds @ 30fps
        
    # Without length estimator (falls back to word-count heuristic)
    python -m transformer.generate \
        --transformer_path transformer_checkpoints/best_model.pth \
        --text "Hello" \
        --auto_length
"""

import os
import sys
import argparse
import json
import warnings
import numpy as np
import torch
from pathlib import Path
from typing import List, Optional, Union

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from quantization.encoder_rvq_vae import RVQVAE
from transformer.mask_transformer import MaskTransformer
from transformer.residual_transformer import ResidualTransformer
from transformer.length_estimator import LengthEstimator, load_length_estimator


# =============================================================================
# Motion Length Utilities
# =============================================================================

def estimate_motion_length_from_text(
    texts: List[str],
    min_tokens: int = 40,
    max_tokens: Optional[int] = None,  # None = use model's max capacity
    words_per_second: float = 0.8,  # Sign language is much slower than speech
    fps: int = 30,
    downsampling_ratio: int = 4,
    base_duration: float = 2.0  # Base time for motion setup/transitions
) -> List[int]:
    """
    Estimate appropriate motion length from text for SIGN LANGUAGE.
    
    Sign language is typically MUCH slower than speech due to:
    - Physical arm/hand movements take time
    - Transitions between signs
    - Facial expressions and body posture changes
    - Fingerspelling is especially slow
    
    Typical signing rates: 0.5-1.0 words per second (vs 2-3 for speech)
    
    For production use, train a dedicated length predictor network (like MoMask).
    
    Args:
        texts: List of text prompts
        min_tokens: Minimum token length (40 tokens = 160 frames = 5.3 sec)
        max_tokens: Maximum token length (None = no limit, use model's capacity)
        words_per_second: Estimated signing rate (~0.8 words/sec for sign language)
        fps: Motion capture frame rate
        downsampling_ratio: RVQ-VAE temporal downsampling
        base_duration: Base time added for setup/resting poses (2 seconds)
        
    Returns:
        List of estimated token lengths
    """
    token_lengths = []
    
    for text in texts:
        # Count words (simple heuristic)
        word_count = len(text.split())
        
        # Estimate duration in seconds
        # Sign language: ~0.8 words per second + base time for transitions
        estimated_seconds = (word_count / words_per_second) + base_duration
        
        # Minimum duration of 5 seconds for any motion
        estimated_seconds = max(estimated_seconds, 5.0)
        
        # Convert to frames, then to tokens
        estimated_frames = int(estimated_seconds * fps)
        estimated_tokens = estimated_frames // downsampling_ratio
        
        # Apply minimum
        estimated_tokens = max(min_tokens, estimated_tokens)
        
        # Apply maximum only if specified
        if max_tokens is not None:
            estimated_tokens = min(estimated_tokens, max_tokens)
        
        token_lengths.append(estimated_tokens)
    
    return token_lengths


def estimate_motion_length_neural(
    texts: List[str],
    length_estimator: LengthEstimator,
    clip_model,
    min_tokens: int = 10,
    max_tokens: int = 200,
    mode: str = 'sample',
    temperature: float = 1.0
) -> List[int]:
    """
    Estimate motion length using a trained neural network (MoMask style).
    
    This is the RECOMMENDED approach for production use as it learns
    text-to-length mapping from actual data.
    
    Args:
        texts: List of text prompts
        length_estimator: Trained LengthEstimator model
        clip_model: CLIP text encoder (for getting embeddings)
        min_tokens: Minimum allowed token length
        max_tokens: Maximum allowed token length
        mode: Prediction mode
            - 'sample': Sample from distribution (stochastic, more diverse)
            - 'argmax': Take most likely length (deterministic)
            - 'mean': Expected value (deterministic, smoother)
        temperature: Sampling temperature (only for mode='sample')
        
    Returns:
        List of estimated token lengths
    """
    length_estimator.eval()
    
    with torch.no_grad():
        # Get CLIP embeddings
        clip_emb = clip_model.encode_text(texts)
        
        # Predict lengths
        token_lengths = length_estimator.predict(
            clip_emb, 
            mode=mode, 
            temperature=temperature
        )
        
        # Clamp to valid range
        token_lengths = token_lengths.clamp(min_tokens, max_tokens)
        
    return token_lengths.tolist()


def frames_to_tokens(frames: int, downsampling_ratio: int = 4) -> int:
    """Convert frame count to token count."""
    return (frames + downsampling_ratio - 1) // downsampling_ratio


def tokens_to_frames(tokens: int, downsampling_ratio: int = 4) -> int:
    """Convert token count to frame count."""
    return tokens * downsampling_ratio


def seconds_to_tokens(seconds: float, fps: int = 30, downsampling_ratio: int = 4) -> int:
    """Convert duration in seconds to token count."""
    frames = int(seconds * fps)
    return frames_to_tokens(frames, downsampling_ratio)


def load_models(
    transformer_path: str,
    vq_path: str,
    device: str = 'cuda'
):
    """
    Load trained MaskTransformer and RVQ-VAE.
    
    Returns:
        transformer: MaskTransformer model
        vq_model: RVQVAE model
        args: Training arguments
    """
    # Load transformer checkpoint
    print(f"Loading transformer from {transformer_path}...")
    trans_ckpt = torch.load(transformer_path, map_location=device, weights_only=False)
    
    # Load training args
    args_path = Path(transformer_path).parent / "args.json"
    if args_path.exists():
        with open(args_path, 'r') as f:
            train_args = json.load(f)
    else:
        train_args = {}
    
    # Load VQ checkpoint
    print(f"Loading RVQ-VAE from {vq_path}...")
    vq_ckpt = torch.load(vq_path, map_location=device, weights_only=False)
    
    # Get VQ config
    vq_config = vq_ckpt.get('model_config', {})
    
    # Try to infer input_dim from state_dict if not in config
    state_dict_key = 'model_state_dict' if 'model_state_dict' in vq_ckpt else 'state_dict'
    state_dict = vq_ckpt[state_dict_key]
    
    if 'input_dim' not in vq_config:
        if 'encoder.encoder.0.weight' in state_dict:
            input_dim = state_dict['encoder.encoder.0.weight'].shape[1]
        else:
            input_dim = 668  # Correct default for motion-s_feats
    else:
        input_dim = vq_config['input_dim']
        
    latent_dim_vq = vq_config.get('latent_dim', 256)
    num_embeddings = vq_config.get('num_embeddings', 512)
    num_quantizers = vq_config.get('num_quantizers', 6)
    downsampling_ratio = vq_config.get('downsampling_ratio', 4)
    
    # Create and load VQ model
    vq_model = RVQVAE(
        input_dim=input_dim,
        output_dim=input_dim,
        latent_dim=latent_dim_vq,
        downsampling_ratio=downsampling_ratio,
        num_quantizers=num_quantizers,
        num_embeddings=num_embeddings
    )
    vq_model.load_state_dict(state_dict)
    vq_model.to(device)
    vq_model.eval()
    print("RVQ-VAE loaded!")
    
    # Create and load transformer
    # max_seq_len must match training: max_token_len + 77 (CLIP text tokens)
    max_token_len = train_args.get('max_token_len', 500)
    max_seq_len = max_token_len + 77
    
    transformer = MaskTransformer(
        num_tokens=num_embeddings,
        code_dim=latent_dim_vq,
        latent_dim=train_args.get('latent_dim', 384),
        ff_size=train_args.get('ff_size', 1024),
        num_layers=train_args.get('num_layers', 8),
        num_heads=train_args.get('num_heads', 6),
        dropout=0.0,  # No dropout during inference
        clip_dim=512,
        clip_version=train_args.get('clip_version', 'ViT-B/32'),
        cond_drop_prob=0.0,  # No condition dropout during inference
        device=device,
        max_seq_len=max_seq_len
    )
    transformer.load_state_dict(trans_ckpt['model_state_dict'])
    transformer.to(device)
    transformer.eval()
    print("MaskTransformer loaded!")
    
    return transformer, vq_model, train_args


def tokens_to_motion(
    tokens: torch.Tensor,
    vq_model: RVQVAE,
    mean: np.ndarray,
    std: np.ndarray,
    m_lengths: Optional[torch.Tensor] = None,
    all_layer_tokens: Optional[List[torch.Tensor]] = None
) -> List[np.ndarray]:
    """
    Decode motion tokens to continuous motion.
    
    Args:
        tokens: (B, seq_len) base layer token IDs (for backward compatibility)
        vq_model: Trained RVQVAE model
        mean: Normalization mean
        std: Normalization std
        m_lengths: (B,) sequence lengths in TOKENS (optional)
        all_layer_tokens: List of (B, seq_len) token tensors for all layers (if provided)
        
    Returns:
        List of (N, D) motion arrays where N = actual frame count
    """
    device = tokens.device
    B, seq_len = tokens.shape
    
    # Use all layers if provided, otherwise just base layer
    if all_layer_tokens is not None:
        tokens_list = all_layer_tokens
    else:
        # For backward compatibility: only use base layer
        tokens_list = [tokens]
    
    with torch.no_grad():
        # Decode all layers
        reconstructed = vq_model.decode_from_tokens(tokens_list)  # (B, D, N)
        reconstructed = reconstructed.permute(0, 2, 1)  # (B, N, D)
    
    # Denormalize
    reconstructed = reconstructed.cpu().numpy()
    reconstructed = reconstructed * std + mean
    
    # Get max available frames from reconstruction
    max_frames = reconstructed.shape[1]
    
    # Trim to actual lengths
    motions = []
    for i in range(B):
        if m_lengths is not None:
            # Convert token length to frame length
            target_frames = m_lengths[i].item() * vq_model.downsampling_ratio
            # SAFETY: Clamp to available frames to avoid index errors
            actual_frames = min(int(target_frames), max_frames)
            if actual_frames < target_frames:
                warnings.warn(
                    f"Sample {i}: Requested {target_frames} frames but only {max_frames} available. "
                    f"Truncating to {actual_frames} frames."
                )
            motions.append(reconstructed[i, :actual_frames])
        else:
            motions.append(reconstructed[i])
    
    return motions


def generate_hierarchical_tokens(
    base_transformer: MaskTransformer,
    residual_transformer: Optional[ResidualTransformer],
    texts: List[str],
    m_lens: torch.Tensor,
    vq_model: RVQVAE,
    num_quantizers: int = 6,
    base_timesteps: int = 10,
    base_cond_scale: float = 4.0,
    res_cond_scale: float = 5.0,
    temperature: float = 1.0,
    topk_filter_thres: float = 0.9
) -> List[torch.Tensor]:
    """
    Generate tokens for all RVQ layers hierarchically.
    
    Args:
        base_transformer: MaskTransformer for base layer
        residual_transformer: ResidualTransformer for residual layers (optional)
        texts: List of text prompts
        m_lens: (B,) target motion lengths
        vq_model: RVQ-VAE model (needed for residual transformer)
        num_quantizers: Total number of quantizer layers
        base_timesteps: Number of demasking steps for base layer
        base_cond_scale: CFG scale for base transformer
        res_cond_scale: CFG scale for residual transformer
        temperature: Sampling temperature
        topk_filter_thres: Top-k filtering threshold
    
    Returns:
        List of (B, seq_len) token tensors, one per layer
    """
    device = m_lens.device
    
    # 1. Generate base layer tokens
    base_tokens = base_transformer.generate(
        texts=texts,
        m_lens=m_lens,
        timesteps=base_timesteps,
        cond_scale=base_cond_scale,
        temperature=temperature,
        topk_filter_thres=topk_filter_thres
    )
    
    # Replace -1 (padding) with 0
    base_tokens = torch.clamp(base_tokens, min=0)
    
    all_tokens = [base_tokens]
    
    # 2. Generate residual layers if residual transformer is provided
    if residual_transformer is not None:
        for layer_idx in range(1, num_quantizers):
            # Generate tokens for this residual layer
            res_tokens = residual_transformer.generate_layer(
                prev_layer_tokens=all_tokens,
                layer_idx=layer_idx,
                texts=texts,
                m_lens=m_lens,
                vq_model=vq_model,
                cond_scale=res_cond_scale,
                temperature=temperature,
                topk_filter_thres=topk_filter_thres
            )
            all_tokens.append(res_tokens)
    else:
        # If no residual transformer, use zeros for residual layers
        # (This means we only use base layer)
        for layer_idx in range(1, num_quantizers):
            zero_tokens = torch.zeros_like(base_tokens)
            all_tokens.append(zero_tokens)
    
    return all_tokens


@torch.no_grad()
def generate_motion(
    texts: List[str],
    transformer: MaskTransformer,
    vq_model: RVQVAE,
    mean: np.ndarray,
    std: np.ndarray,
    motion_lengths: Optional[List[int]] = None,
    timesteps: int = 10,
    cond_scale: float = 4.0,
    temperature: float = 1.0,
    topk_filter_thres: float = 0.9,
    device: str = 'cuda',
    residual_transformer: Optional[ResidualTransformer] = None,
    use_all_layers: bool = True
) -> List[np.ndarray]:
    """
    Generate sign language motion from text descriptions.
    
    Args:
        texts: List of text prompts
        transformer: Trained MaskTransformer
        vq_model: Trained RVQVAE decoder
        mean: Normalization mean
        std: Normalization std
        motion_lengths: Target motion lengths (in tokens). If None, uses default.
        timesteps: Number of demasking iterations
        cond_scale: Classifier-free guidance scale
        temperature: Sampling temperature
        topk_filter_thres: Top-k filtering threshold
        device: Device to run on
        residual_transformer: ResidualTransformer for hierarchical generation (optional)
        use_all_layers: Whether to use all RVQ layers (requires residual_transformer)
        
    Returns:
        List of (N, D) motion arrays
    """
    B = len(texts)
    
    # Set default motion lengths if not provided
    if motion_lengths is None:
        # Default to 40 tokens (160 frames with downsampling=4)
        motion_lengths = [40] * B
    
    m_lens = torch.tensor(motion_lengths, device=device)
    
    # Generate tokens
    if use_all_layers and residual_transformer is not None:
        print(f"Generating hierarchical tokens (all {vq_model.num_quantizers} layers)...")
        all_layer_tokens = generate_hierarchical_tokens(
            base_transformer=transformer,
            residual_transformer=residual_transformer,
            texts=texts,
            m_lens=m_lens,
            vq_model=vq_model,
            num_quantizers=vq_model.num_quantizers,
            base_timesteps=timesteps,
            base_cond_scale=cond_scale,
            res_cond_scale=5.0,  # Higher CFG for residual layers
            temperature=temperature,
            topk_filter_thres=topk_filter_thres
        )
        base_tokens = all_layer_tokens[0]
    else:
        print(f"Generating base layer tokens with {timesteps} demasking steps...")
        base_tokens = transformer.generate(
            texts=texts,
            m_lens=m_lens,
            timesteps=timesteps,
            cond_scale=cond_scale,
            temperature=temperature,
            topk_filter_thres=topk_filter_thres
        )
        base_tokens = torch.clamp(base_tokens, min=0)
        all_layer_tokens = None
    
    # Decode to motion
    print("Decoding tokens to motion...")
    motions = tokens_to_motion(
        base_tokens, vq_model, mean, std, m_lens,
        all_layer_tokens=all_layer_tokens
    )
    
    return motions


def main():
    parser = argparse.ArgumentParser(
        description="Generate sign language motion from text",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Motion Length Options (use ONE of these):
  --motion_tokens 40     Specify length in tokens (internal representation)
  --motion_frames 160    Specify length in frames (160 frames @ 30fps = 5.3s)
  --motion_seconds 5.0   Specify duration in seconds
  --auto_length          Automatically estimate from text (default)

Examples:
  # Auto-estimate length from text
  python -m transformer.generate --text "Hello, how are you?" --auto_length
  
  # Specify exact duration
  python -m transformer.generate --text "A person waves" --motion_seconds 3.0
  
  # Specify frame count
  python -m transformer.generate --text "Walking forward" --motion_frames 120
        """
    )
    
    # Model paths
    parser.add_argument("--transformer_path", type=str, required=True,
                        help="Path to trained MaskTransformer checkpoint")
    parser.add_argument("--residual_path", type=str, default=None,
                        help="Path to trained ResidualTransformer checkpoint (for full quality)")
    parser.add_argument("--vq_path", type=str, default="models/rvq_vae_best.pth",
                        help="Path to trained RVQ-VAE checkpoint")
    parser.add_argument("--norm_path", type=str, default="data/motion-s_feats/normalization.npz",
                        help="Path to normalization stats")
    parser.add_argument("--length_estimator_path", type=str, default=None,
                        help="Path to trained LengthEstimator checkpoint (for neural length prediction)")
    
    # Generation parameters
    parser.add_argument("--text", type=str, nargs="+", required=True,
                        help="Text prompt(s) for generation")
    
    # Motion length options (mutually exclusive)
    length_group = parser.add_mutually_exclusive_group()
    length_group.add_argument("--motion_tokens", type=int, default=None,
                              help="Target motion length in TOKENS (1 token = 4 frames)")
    length_group.add_argument("--motion_frames", type=int, default=None,
                              help="Target motion length in FRAMES (@ 30fps)")
    length_group.add_argument("--motion_seconds", type=float, default=None,
                              help="Target motion DURATION in seconds")
    length_group.add_argument("--auto_length", action="store_true", default=True,
                              help="Automatically estimate length from text (default)")
    # Legacy support
    parser.add_argument("--motion_length", type=int, default=None,
                        help="[DEPRECATED] Use --motion_tokens instead")
    
    # Length estimation parameters (for auto_length)
    parser.add_argument("--length_mode", type=str, default='sample',
                        choices=['sample', 'argmax', 'mean'],
                        help="Length prediction mode: sample (stochastic), argmax (deterministic), mean")
    parser.add_argument("--length_temperature", type=float, default=1.0,
                        help="Temperature for stochastic length sampling (only with --length_mode sample)")
    
    # Sampling parameters
    parser.add_argument("--timesteps", type=int, default=10,
                        help="Number of demasking steps (more = higher quality, slower)")
    parser.add_argument("--cond_scale", type=float, default=4.0,
                        help="Classifier-free guidance scale (higher = more text-faithful)")
    parser.add_argument("--temperature", type=float, default=1.0,
                        help="Sampling temperature (higher = more diverse)")
    parser.add_argument("--topk", type=float, default=0.9,
                        help="Top-k filtering threshold")
    
    # Output
    parser.add_argument("--output_path", type=str, default="generated_motion.npy",
                        help="Path to save generated motion")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed for reproducibility")
    parser.add_argument("--fps", type=int, default=30,
                        help="Frame rate (for length conversion)")
    
    args = parser.parse_args()
    
    # Set seed
    if args.seed is not None:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
    
    # Device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Load models
    transformer, vq_model, train_args = load_models(
        args.transformer_path, args.vq_path, device
    )
    
    # Get downsampling ratio from VQ model
    downsampling_ratio = vq_model.downsampling_ratio
    
    # Load ResidualTransformer for full hierarchical generation
    # Check in order: 1) Same checkpoint as base model, 2) Separate --residual_path file
    residual_transformer = None
    residual_loaded = False
    
    # First, check if residual model is in the SAME checkpoint as base transformer
    trans_ckpt = torch.load(args.transformer_path, map_location=device, weights_only=False)
    if 'residual_model_state_dict' in trans_ckpt:
        print(f"\n✓ Found ResidualTransformer in {args.transformer_path}")
        
        # IMPORTANT: code_dim should be VQ-VAE's latent_dim, NOT transformer's latent_dim
        # VQ-VAE latent_dim is typically 256, transformer latent_dim is typically 384
        vq_latent_dim = vq_model.latent_dim  # This is the VQ-VAE's code dimension
        
        residual_transformer = ResidualTransformer(
            num_tokens=vq_model.rvq.quantizers[0].num_embeddings,
            code_dim=vq_latent_dim,  # ← Use VQ-VAE latent dim, NOT transformer latent dim!
            num_quantizers=vq_model.num_quantizers,
            latent_dim=train_args.get('res_latent_dim', train_args.get('latent_dim', 384)),
            ff_size=train_args.get('res_ff_size', train_args.get('ff_size', 1024)),
            num_layers=train_args.get('res_num_layers', train_args.get('num_layers', 8)),
            num_heads=train_args.get('res_num_heads', train_args.get('num_heads', 6)),
            dropout=0.0,  # No dropout during inference
            clip_version=train_args.get('clip_version', 'ViT-B/32'),
            cond_drop_prob=0.0,
            device=device,
            max_seq_len=train_args.get('max_token_len', 500) + 77,
            share_weight=train_args.get('res_share_weight', True)
        )
        
        residual_transformer.load_state_dict(trans_ckpt['residual_model_state_dict'])
        residual_transformer.to(device)
        residual_transformer.eval()
        residual_loaded = True
        print(f"  Will generate all {vq_model.num_quantizers} RVQ layers for full quality!")
    
    # Second, check if separate --residual_path is provided
    elif args.residual_path and os.path.exists(args.residual_path):
        print(f"\nLoading ResidualTransformer from separate file: {args.residual_path}...")
        res_ckpt = torch.load(args.residual_path, map_location=device, weights_only=False)
        
        # Get config from checkpoint or training args
        res_config = res_ckpt.get('config', train_args)
        
        # Determine which key has the state dict
        if 'residual_model_state_dict' in res_ckpt:
            res_state_dict = res_ckpt['residual_model_state_dict']
        elif 'model_state_dict' in res_ckpt:
            res_state_dict = res_ckpt['model_state_dict']
        else:
            raise ValueError(f"Could not find residual model state dict in {args.residual_path}")
        
        # IMPORTANT: code_dim should be VQ-VAE's latent_dim
        vq_latent_dim = vq_model.latent_dim
        
        residual_transformer = ResidualTransformer(
            num_tokens=vq_model.rvq.quantizers[0].num_embeddings,
            code_dim=vq_latent_dim,  # ← Use VQ-VAE latent dim!
            num_quantizers=vq_model.num_quantizers,
            latent_dim=res_config.get('res_latent_dim', train_args.get('latent_dim', 384)),
            ff_size=res_config.get('res_ff_size', train_args.get('ff_size', 1024)),
            num_layers=res_config.get('res_num_layers', train_args.get('num_layers', 8)),
            num_heads=res_config.get('res_num_heads', train_args.get('num_heads', 6)),
            dropout=0.0,  # No dropout during inference
            clip_version=train_args.get('clip_version', 'ViT-B/32'),
            cond_drop_prob=0.0,
            device=device,
            max_seq_len=train_args.get('max_token_len', 500) + 77,
            share_weight=res_config.get('res_share_weight', True)
        )
        
        residual_transformer.load_state_dict(res_state_dict)
        residual_transformer.to(device)
        residual_transformer.eval()
        residual_loaded = True
        print(f"✓ ResidualTransformer loaded! Will generate all {vq_model.num_quantizers} RVQ layers.")
    
    # Warning if no residual model found
    if not residual_loaded:
        if args.residual_path:
            warnings.warn(f"ResidualTransformer path not found: {args.residual_path}")
        print("\n" + "="*60)
        print("⚠️  NO ResidualTransformer found!")
        print("   Using BASE LAYER ONLY (lower quality output)")
        print("   To get full quality, train with --train_residual flag")
        print("="*60)
    
    # Load normalization
    if os.path.exists(args.norm_path):
        norm_data = np.load(args.norm_path)
        mean = norm_data['mean']
        std = norm_data['std']
    else:
        raise FileNotFoundError(f"Normalization file not found: {args.norm_path}")
    
    # Load LengthEstimator (optional, for neural length prediction)
    length_estimator = None
    length_estimator_config = {}
    
    if args.length_estimator_path and os.path.exists(args.length_estimator_path):
        print(f"\nLoading LengthEstimator from {args.length_estimator_path}...")
        length_estimator, length_estimator_config = load_length_estimator(
            args.length_estimator_path, device
        )
        print(f"✓ LengthEstimator loaded!")
        print(f"  Bins: {length_estimator.num_bins} "
              f"(tokens {length_estimator.min_tokens}-{length_estimator.max_tokens})")
    elif args.length_estimator_path:
        warnings.warn(f"LengthEstimator path not found: {args.length_estimator_path}")
    
    # Parse text prompts
    texts = args.text if isinstance(args.text, list) else [args.text]
    
    # Determine motion lengths
    # Priority: motion_tokens > motion_frames > motion_seconds > motion_length (legacy) > auto
    if args.motion_tokens is not None:
        motion_lengths = [args.motion_tokens] * len(texts)
        print(f"Using specified token length: {args.motion_tokens} tokens "
              f"({tokens_to_frames(args.motion_tokens, downsampling_ratio)} frames)")
    elif args.motion_frames is not None:
        token_len = frames_to_tokens(args.motion_frames, downsampling_ratio)
        motion_lengths = [token_len] * len(texts)
        print(f"Using specified frame length: {args.motion_frames} frames "
              f"({token_len} tokens)")
    elif args.motion_seconds is not None:
        token_len = seconds_to_tokens(args.motion_seconds, args.fps, downsampling_ratio)
        motion_lengths = [token_len] * len(texts)
        print(f"Using specified duration: {args.motion_seconds}s "
              f"({token_len} tokens, {tokens_to_frames(token_len, downsampling_ratio)} frames)")
    elif args.motion_length is not None:
        # Legacy support
        warnings.warn(
            "--motion_length is deprecated. Use --motion_tokens, --motion_frames, "
            "or --motion_seconds instead.",
            DeprecationWarning
        )
        motion_lengths = [args.motion_length] * len(texts)
    else:
        # Auto-estimate from text
        model_max_tokens = train_args.get('max_token_len', 500)
        
        if length_estimator is not None:
            # Use trained neural length predictor (RECOMMENDED)
            print(f"\n🧠 Using NEURAL length prediction (trained LengthEstimator)")
            print(f"   Mode: {args.length_mode}, Temperature: {args.length_temperature}")
            
            # Get CLIP text encoder from transformer for length estimation
            clip_model = transformer.text_encoder
            
            motion_lengths = estimate_motion_length_neural(
                texts=texts,
                length_estimator=length_estimator,
                clip_model=clip_model,
                min_tokens=length_estimator.min_tokens,
                max_tokens=min(length_estimator.max_tokens, model_max_tokens),
                mode=args.length_mode,
                temperature=args.length_temperature
            )
        else:
            # Fallback to word-count heuristic
            print(f"\n⚠️  No LengthEstimator found - using word-count HEURISTIC")
            print(f"   For better results, train a length estimator:")
            print(f"   python transformer/train_length_estimator.py \\")
            print(f"       --motion_dir data/motion-s_feats --metadata_dir dataset")
            
            motion_lengths = estimate_motion_length_from_text(
                texts, 
                min_tokens=40,  # Minimum 5.3 seconds
                max_tokens=model_max_tokens,  # Use model's full trained capacity
                fps=args.fps,
                downsampling_ratio=downsampling_ratio
            )
    
    # Print generation info
    print(f"\n{'='*60}")
    print("Generation Summary")
    print(f"{'='*60}")
    for i, (t, ml) in enumerate(zip(texts, motion_lengths)):
        frames = tokens_to_frames(ml, downsampling_ratio)
        duration = frames / args.fps
        print(f"  {i+1}. \"{t[:50]}{'...' if len(t) > 50 else ''}\"")
        print(f"     → {ml} tokens → {frames} frames → {duration:.2f}s")
    print(f"{'='*60}\n")
    
    # Generate motions
    motions = generate_motion(
        texts=texts,
        transformer=transformer,
        vq_model=vq_model,
        mean=mean,
        std=std,
        motion_lengths=motion_lengths,
        timesteps=args.timesteps,
        cond_scale=args.cond_scale,
        temperature=args.temperature,
        topk_filter_thres=args.topk,
        device=device,
        residual_transformer=residual_transformer,
        use_all_layers=(residual_transformer is not None)
    )
    
    # Save
    output_dir = Path(args.output_path).parent
    if str(output_dir) and output_dir != Path('.'):
        output_dir.mkdir(parents=True, exist_ok=True)
    
    if len(motions) == 1:
        np.save(args.output_path, motions[0])
        frames, features = motions[0].shape
        duration = frames / args.fps
        print(f"\n✓ Saved motion to {args.output_path}")
        print(f"  Shape: {motions[0].shape} ({frames} frames × {features} features)")
        print(f"  Duration: {duration:.2f}s @ {args.fps}fps")
    else:
        # Save each motion separately
        base_path = Path(args.output_path)
        for i, motion in enumerate(motions):
            path = base_path.parent / f"{base_path.stem}_{i}{base_path.suffix}"
            np.save(path, motion)
            frames, features = motion.shape
            duration = frames / args.fps
            print(f"\n✓ Saved motion {i+1} to {path}")
            print(f"  Shape: {motion.shape} ({frames} frames × {features} features)")
            print(f"  Duration: {duration:.2f}s @ {args.fps}fps")
    
    print("\n🎉 Generation complete!")


if __name__ == "__main__":
    main()

