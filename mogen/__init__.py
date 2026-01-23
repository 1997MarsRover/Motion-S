"""
MoGen - Motion Generation Module for Sign Language.

This module contains the core components for text-to-motion generation:
- MaskTransformer: Cross-attention masked transformer for motion token prediction
- ResidualTransformer: Hierarchical refinement of motion tokens
- LengthEstimator: Predict motion length from text
- CLIPTextEncoder: Text encoding using CLIP

Training Scripts:
    # Train MaskTransformer
    python -m mogen.train_mask --vq_path models/rvq_vae_best.pth --epochs 500
    
    # Train LengthEstimator
    python -m mogen.train_length --motion_dir data/motion-s_feats --epochs 100

Generation:
    python -m mogen.generate --text "A person waves hello" --output output.npy

Usage:
    from mogen import MaskTransformer, CLIPTextEncoder
    from mogen.dataset import SignMotionDataset
"""

# Core models
from mogen.mask_transformer import MaskTransformer, lengths_to_mask
from mogen.residual_transformer import ResidualTransformer
from mogen.length_estimator import LengthEstimator

# Text encoder
from mogen.text_encoder import CLIPTextEncoder, TextProjector

# Dataset
from mogen.dataset import SignMotionDataset, parse_metadata, collate_fn

__all__ = [
    # Models
    'MaskTransformer',
    'ResidualTransformer',
    'LengthEstimator',
    'lengths_to_mask',
    # Encoders
    'CLIPTextEncoder',
    'TextProjector',
    # Data
    'SignMotionDataset',
    'parse_metadata',
    'collate_fn',
]
