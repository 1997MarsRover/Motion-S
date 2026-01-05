"""
Transformer module for sign language motion generation.

This module contains:
- MaskTransformer: BERT-style masked transformer for motion token prediction
- CLIPTextEncoder: CLIP-based text encoder for conditioning
- Dataset utilities: Loading and processing motion-text pairs
- Generation: Iterative demasking generation pipeline
"""

from transformer.mask_transformer import MaskTransformer
from transformer.text_encoder import CLIPTextEncoder, TextProjector
from transformer.dataset import SignMotionDataset, parse_metadata

__all__ = [
    'MaskTransformer',
    'CLIPTextEncoder', 
    'TextProjector',
    'SignMotionDataset',
    'parse_metadata'
]

