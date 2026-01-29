#!/usr/bin/env python3
"""
Generate submission CSV file for evaluation.

This script:
1. Loads all evaluation sequences from eval_dataset_public/
2. Generates motion tokens for each sequence using trained models
3. Saves results to submission.csv

Usage:
    python scripts/generate_submission.py \
        --transformer_path models/best_model.pth \
        --vq_path models/rvq_vae_best.pth \
        --eval_dataset dataset/eval_dataset_public \
        --output submission.csv \
        --text_source sentence  # or 'gloss'
"""

import os
import sys
import argparse
import json
from pathlib import Path
from tqdm import tqdm
import torch
import numpy as np
import pandas as pd

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from mogen.mask_transformer import MaskTransformer
from quantization.encoder_rvq_vae import RVQVAE
from mogen.length_estimator import load_length_estimator
from mogen.residual_transformer import ResidualTransformer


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


def load_transformer_model(checkpoint_path: str, device: str = 'cuda'):
    """Load MaskTransformer from checkpoint."""
    print(f"Loading transformer from {checkpoint_path}...")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    # Try to load args.json from same directory
    args_path = Path(checkpoint_path).parent / "args.json"
    if args_path.exists():
        with open(args_path, 'r') as f:
            train_args = json.load(f)
    else:
        train_args = {}
    
    # Get VQ config (needed for num_embeddings)
    # Assume standard config if not found
    num_embeddings = train_args.get('num_embeddings', 512)
    latent_dim = train_args.get('latent_dim', 384)
    ff_size = train_args.get('ff_size', 1024)
    num_layers = train_args.get('num_layers', 8)
    num_heads = train_args.get('num_heads', 6)
    max_token_len = train_args.get('max_token_len', 500)
    max_seq_len = max_token_len + 77  # +77 for CLIP text tokens
    
    model = MaskTransformer(
        num_tokens=num_embeddings,
        code_dim=train_args.get('code_dim', 256),  # VQ latent dim
        latent_dim=latent_dim,
        ff_size=ff_size,
        num_layers=num_layers,
        num_heads=num_heads,
        dropout=0.0,
        clip_dim=512,
        clip_version=train_args.get('clip_version', 'ViT-B/32'),
        cond_drop_prob=0.0,
        device=device,
        max_seq_len=max_seq_len
    )
    
    model.load_state_dict(ckpt['model_state_dict'])
    model.to(device)
    model.eval()
    print("✓ Transformer loaded")
    
    return model, train_args


def load_vq_model(checkpoint_path: str, device: str = 'cuda'):
    """Load RVQ-VAE from checkpoint."""
    print(f"Loading RVQ-VAE from {checkpoint_path}...")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    config = ckpt.get('model_config', {})
    state_dict_key = 'model_state_dict' if 'model_state_dict' in ckpt else 'state_dict'
    state_dict = ckpt[state_dict_key]
    
    # Infer input_dim if not in config
    if 'input_dim' not in config:
        if 'encoder.encoder.0.weight' in state_dict:
            input_dim = state_dict['encoder.encoder.0.weight'].shape[1]
        else:
            input_dim = 668  # Default for motion-s_feats
    else:
        input_dim = config['input_dim']
    
    latent_dim = config.get('latent_dim', 256)
    num_embeddings = config.get('num_embeddings', 512)
    num_quantizers = config.get('num_quantizers', 6)
    downsampling_ratio = config.get('downsampling_ratio', 4)
    
    model = RVQVAE(
        input_dim=input_dim,
        output_dim=input_dim,
        latent_dim=latent_dim,
        downsampling_ratio=downsampling_ratio,
        num_quantizers=num_quantizers,
        num_embeddings=num_embeddings
    )
    
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    print("✓ RVQ-VAE loaded")
    
    return model, config


def load_residual_transformer(checkpoint_path: str, vq_model: RVQVAE, train_args: dict, device: str = 'cuda'):
    """Load ResidualTransformer from checkpoint (optional)."""
    if not Path(checkpoint_path).exists():
        return None
    
    print(f"Loading ResidualTransformer from {checkpoint_path}...")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    res_config = ckpt.get('config', {})
    
    # Determine state dict key
    if 'residual_model_state_dict' in ckpt:
        res_state_dict = ckpt['residual_model_state_dict']
    elif 'model_state_dict' in ckpt:
        res_state_dict = ckpt['model_state_dict']
    else:
        print("⚠ Warning: Could not find residual model state dict, skipping residual layers")
        return None
    
    model = ResidualTransformer(
        num_tokens=vq_model.rvq.quantizers[0].num_embeddings,
        code_dim=vq_model.latent_dim,
        num_quantizers=vq_model.num_quantizers,
        latent_dim=res_config.get('res_latent_dim', train_args.get('latent_dim', 384)),
        ff_size=res_config.get('res_ff_size', train_args.get('ff_size', 1024)),
        num_layers=res_config.get('res_num_layers', train_args.get('num_layers', 8)),
        num_heads=res_config.get('res_num_heads', train_args.get('num_heads', 6)),
        dropout=0.0,
        clip_version=train_args.get('clip_version', 'ViT-B/32'),
        cond_drop_prob=0.0,
        device=device,
        max_seq_len=train_args.get('max_token_len', 500) + 77,
        share_weight=res_config.get('res_share_weight', True)
    )
    
    model.load_state_dict(res_state_dict)
    model.to(device)
    model.eval()
    print("✓ ResidualTransformer loaded")
    
    return model


def estimate_motion_length(text: str, length_estimator=None, clip_model=None, default_length: int = 50) -> int:
    """Estimate motion token length from text."""
    if length_estimator is not None and clip_model is not None:
        try:
            lengths = length_estimator.estimate_lengths([text], clip_model, mode='sample')
            return lengths[0]
        except:
            pass
    
    # Fallback: simple heuristic based on text length
    # Rough estimate: ~10 tokens per word, but capped
    word_count = len(text.split())
    estimated = min(max(word_count * 8, 20), 200)
    return estimated


def generate_tokens_for_sequence(
    sequence_id: str,
    text: str,
    transformer: MaskTransformer,
    vq_model: RVQVAE,
    residual_model: ResidualTransformer = None,
    length_estimator=None,
    clip_model=None,
    device: str = 'cuda',
    timesteps: int = 10,
    cond_scale: float = 4.0,
    temperature: float = 1.0,
    default_length: int = 50
) -> dict:
    """
    Generate tokens for a single sequence.
    
    Returns:
        dict with keys: base_tokens, residual_1, ..., residual_5
        Each value is a list of token IDs (integers)
    """
    # Estimate motion length
    m_len = estimate_motion_length(text, length_estimator, clip_model, default_length)
    m_lens = torch.tensor([m_len], device=device)
    
    with torch.no_grad():
        # Generate base layer tokens
        base_tokens = transformer.generate(
            texts=[text],
            m_lens=m_lens,
            timesteps=timesteps,
            cond_scale=cond_scale,
            temperature=temperature
        )
        
        # Clamp tokens to valid range
        max_token_id = vq_model.rvq.quantizers[0].num_embeddings - 1
        base_tokens = torch.clamp(base_tokens, min=0, max=max_token_id)
        
        # Convert to numpy and extract sequence (remove batch dimension)
        base_tokens_np = base_tokens[0].cpu().numpy()  # (seq_len,)
        
        # Generate residual layers
        all_layer_tokens = [base_tokens]
        residual_tokens_list = []
        
        if residual_model is not None:
            try:
                for layer_idx in range(1, vq_model.num_quantizers):
                    res_tokens = residual_model.generate_layer(
                        prev_layer_tokens=all_layer_tokens,
                        layer_idx=layer_idx,
                        texts=[text],
                        m_lens=m_lens,
                        vq_model=vq_model,
                        cond_scale=cond_scale,
                        temperature=temperature
                    )
                    res_tokens = torch.clamp(res_tokens, min=0, max=max_token_id)
                    all_layer_tokens.append(res_tokens)
                    residual_tokens_list.append(res_tokens[0].cpu().numpy())
            except Exception as e:
                print(f"⚠ Warning: Residual generation failed for {sequence_id}: {e}")
                # Fill with zeros
                for _ in range(vq_model.num_quantizers - 1):
                    residual_tokens_list.append(np.zeros_like(base_tokens_np))
        else:
            # No residual model - use zeros
            for _ in range(vq_model.num_quantizers - 1):
                residual_tokens_list.append(np.zeros_like(base_tokens_np))
    
    # Convert to lists of integers
    result = {
        'base_tokens': base_tokens_np.astype(int).tolist(),
        'residual_1': residual_tokens_list[0].astype(int).tolist() if len(residual_tokens_list) > 0 else [],
        'residual_2': residual_tokens_list[1].astype(int).tolist() if len(residual_tokens_list) > 1 else [],
        'residual_3': residual_tokens_list[2].astype(int).tolist() if len(residual_tokens_list) > 2 else [],
        'residual_4': residual_tokens_list[3].astype(int).tolist() if len(residual_tokens_list) > 3 else [],
        'residual_5': residual_tokens_list[4].astype(int).tolist() if len(residual_tokens_list) > 4 else [],
    }
    
    return result


def tokens_to_string(tokens: list) -> str:
    """Convert list of token IDs to space-separated string."""
    return ' '.join(map(str, tokens))


def main():
    parser = argparse.ArgumentParser(description='Generate submission CSV for evaluation')
    parser.add_argument('--transformer_path', type=str, required=True,
                       help='Path to MaskTransformer checkpoint')
    parser.add_argument('--vq_path', type=str, required=True,
                       help='Path to RVQ-VAE checkpoint')
    parser.add_argument('--residual_path', type=str, default=None,
                       help='Path to ResidualTransformer checkpoint (optional)')
    parser.add_argument('--length_estimator_path', type=str, default=None,
                       help='Path to LengthEstimator checkpoint (optional)')
    parser.add_argument('--eval_dataset', type=str, default='dataset/eval_dataset_public',
                       help='Path to public evaluation dataset directory')
    parser.add_argument('--output', type=str, default='submission.csv',
                       help='Output CSV file path')
    parser.add_argument('--text_source', type=str, default='sentence',
                       choices=['sentence', 'gloss'],
                       help='Which text to use: sentence or gloss')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use (cuda or cpu)')
    parser.add_argument('--batch_size', type=int, default=1,
                       help='Batch size for generation')
    parser.add_argument('--timesteps', type=int, default=10,
                       help='Number of demasking timesteps')
    parser.add_argument('--cond_scale', type=float, default=4.0,
                       help='Classifier-free guidance scale')
    parser.add_argument('--temperature', type=float, default=1.0,
                       help='Sampling temperature')
    parser.add_argument('--default_length', type=int, default=50,
                       help='Default motion token length if length estimator not available')
    
    args = parser.parse_args()
    
    # Setup device
    device = args.device if torch.cuda.is_available() and args.device == 'cuda' else 'cpu'
    print(f"Using device: {device}")
    
    # Load models
    transformer, train_args = load_transformer_model(args.transformer_path, device)
    vq_model, vq_config = load_vq_model(args.vq_path, device)
    
    residual_model = None
    if args.residual_path:
        residual_model = load_residual_transformer(args.residual_path, vq_model, train_args, device)
    
    length_estimator = None
    clip_model = None
    if args.length_estimator_path and Path(args.length_estimator_path).exists():
        try:
            length_estimator, _ = load_length_estimator(args.length_estimator_path, device)
            # Get CLIP model from transformer
            clip_model = transformer.text_encoder.clip_model
            print("✓ LengthEstimator loaded")
        except Exception as e:
            print(f"⚠ Warning: Failed to load LengthEstimator: {e}")
    
    # Get CLIP model for length estimation
    if length_estimator is None:
        clip_model = transformer.text_encoder.clip_model
    
    # Load evaluation sequences
    eval_dataset_path = Path(args.eval_dataset)
    if not eval_dataset_path.exists():
        raise FileNotFoundError(f"Evaluation dataset not found: {eval_dataset_path}")
    
    # Get all sequence IDs (directories in eval_dataset)
    sequence_ids = sorted([d.name for d in eval_dataset_path.iterdir() if d.is_dir()])
    print(f"\nFound {len(sequence_ids)} evaluation sequences")
    
    # Generate tokens for each sequence
    results = []
    
    for seq_id in tqdm(sequence_ids, desc="Generating tokens"):
        seq_dir = eval_dataset_path / seq_id
        metadata_path = seq_dir / "metadata.txt"
        
        if not metadata_path.exists():
            print(f"⚠ Warning: No metadata.txt found for {seq_id}, skipping")
            continue
        
        # Parse metadata
        metadata = parse_metadata(metadata_path)
        
        # Select text source
        if args.text_source == 'sentence':
            text = metadata.get('sentence', '')
        else:
            text = metadata.get('gloss', '')
        
        if not text:
            print(f"⚠ Warning: No {args.text_source} found for {seq_id}, skipping")
            continue
        
        try:
            # Generate tokens
            tokens_dict = generate_tokens_for_sequence(
                sequence_id=seq_id,
                text=text,
                transformer=transformer,
                vq_model=vq_model,
                residual_model=residual_model,
                length_estimator=length_estimator,
                clip_model=clip_model,
                device=device,
                timesteps=args.timesteps,
                cond_scale=args.cond_scale,
                temperature=args.temperature,
                default_length=args.default_length
            )
            
            # Convert to CSV row format
            row = {
                'sequence_id': seq_id,
                'base_tokens': tokens_to_string(tokens_dict['base_tokens']),
                'residual_1': tokens_to_string(tokens_dict['residual_1']),
                'residual_2': tokens_to_string(tokens_dict['residual_2']),
                'residual_3': tokens_to_string(tokens_dict['residual_3']),
                'residual_4': tokens_to_string(tokens_dict['residual_4']),
                'residual_5': tokens_to_string(tokens_dict['residual_5']),
            }
            
            results.append(row)
            
        except Exception as e:
            print(f"⚠ Error generating tokens for {seq_id}: {e}")
            continue
    
    # Save to CSV
    if len(results) == 0:
        raise ValueError("No sequences processed successfully!")
    
    df = pd.DataFrame(results)
    df.to_csv(args.output, index=False)
    print(f"\n✓ Saved submission CSV to {args.output}")
    print(f"  Total sequences: {len(results)}")
    print(f"  Columns: {list(df.columns)}")
    
    # Show sample
    print("\nSample rows:")
    print(df.head(3).to_string(index=False))


if __name__ == '__main__':
    main()
