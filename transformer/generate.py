#!/usr/bin/env python3
"""
Generate sign language motion from text using trained MaskTransformer.

This script:
1. Loads the trained MaskTransformer and RVQ-VAE decoder
2. Encodes text using CLIP
3. Generates motion tokens via iterative demasking
4. Decodes tokens to continuous motion using RVQ-VAE decoder

Usage:
    python -m transformer.generate \
        --transformer_path transformer_checkpoints/best_model.pth \
        --vq_path models/rvq_vae_best.pth \
        --text "Hello, how are you?" \
        --output_path generated_motion.npy
"""

import os
import sys
import argparse
import json
import numpy as np
import torch
from pathlib import Path
from typing import List, Optional

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from quantization.encoder_rvq_vae import RVQVAE
from transformer.mask_transformer import MaskTransformer
from transformer.residual_transformer import ResidualTransformer
from typing import Optional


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
        m_lengths: (B,) sequence lengths (optional)
        all_layer_tokens: List of (B, seq_len) token tensors for all layers (if provided)
        
    Returns:
        List of (N, D) motion arrays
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
    
    # Trim to actual lengths
    motions = []
    for i in range(B):
        if m_lengths is not None:
            length = m_lengths[i].item() * vq_model.downsampling_ratio
            motions.append(reconstructed[i, :length])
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
    parser = argparse.ArgumentParser(description="Generate sign language motion from text")
    
    # Model paths
    parser.add_argument("--transformer_path", type=str, required=True,
                        help="Path to trained MaskTransformer checkpoint")
    parser.add_argument("--vq_path", type=str, default="models/rvq_vae_best.pth",
                        help="Path to trained RVQ-VAE checkpoint")
    parser.add_argument("--norm_path", type=str, default="data/motion-s_feats/normalization.npz",
                        help="Path to normalization stats")
    
    # Generation parameters
    parser.add_argument("--text", type=str, nargs="+", required=True,
                        help="Text prompt(s) for generation")
    parser.add_argument("--motion_length", type=int, default=40,
                        help="Target motion length in tokens")
    parser.add_argument("--timesteps", type=int, default=10,
                        help="Number of demasking steps")
    parser.add_argument("--cond_scale", type=float, default=4.0,
                        help="Classifier-free guidance scale")
    parser.add_argument("--temperature", type=float, default=1.0,
                        help="Sampling temperature")
    parser.add_argument("--topk", type=float, default=0.9,
                        help="Top-k filtering threshold")
    
    # Output
    parser.add_argument("--output_path", type=str, default="generated_motion.npy",
                        help="Path to save generated motion")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed for reproducibility")
    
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
    
    # Load normalization
    if os.path.exists(args.norm_path):
        norm_data = np.load(args.norm_path)
        mean = norm_data['mean']
        std = norm_data['std']
    else:
        raise FileNotFoundError(f"Normalization file not found: {args.norm_path}")
    
    # Generate
    texts = args.text if isinstance(args.text, list) else [args.text]
    print(f"\nGenerating motion for {len(texts)} text(s):")
    for i, t in enumerate(texts):
        print(f"  {i+1}. {t}")
    
    motions = generate_motion(
        texts=texts,
        transformer=transformer,
        vq_model=vq_model,
        mean=mean,
        std=std,
        motion_lengths=[args.motion_length] * len(texts),
        timesteps=args.timesteps,
        cond_scale=args.cond_scale,
        temperature=args.temperature,
        topk_filter_thres=args.topk,
        device=device
    )
    
    # Save
    output_dir = Path(args.output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if len(motions) == 1:
        np.save(args.output_path, motions[0])
        print(f"\nSaved motion to {args.output_path}")
        print(f"  Shape: {motions[0].shape}")
    else:
        # Save each motion separately
        base_path = Path(args.output_path)
        for i, motion in enumerate(motions):
            path = base_path.parent / f"{base_path.stem}_{i}{base_path.suffix}"
            np.save(path, motion)
            print(f"\nSaved motion {i+1} to {path}")
            print(f"  Shape: {motion.shape}")
    
    print("\nGeneration complete!")


if __name__ == "__main__":
    main()

