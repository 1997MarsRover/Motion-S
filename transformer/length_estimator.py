#!/usr/bin/env python3
"""
Length Estimator for Text-to-Motion Generation.

Predicts the appropriate motion sequence length from text descriptions.
Uses CLIP text embeddings to predict discrete length bins (classification approach).

This follows MoMask's approach where length prediction is a classification task
over discrete bins, allowing sampling from a learned distribution.

Usage:
    # Training
    python transformer/train_length_estimator.py \
        --motion_dir data/motion-s_feats \
        --metadata_dir dataset \
        --epochs 100
    
    # Inference
    from transformer.length_estimator import LengthEstimator, load_length_estimator
    estimator = load_length_estimator("models/length_estimator_best.pth", device)
    token_lengths = estimator.estimate_lengths(texts, clip_model)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions.categorical import Categorical
from typing import List, Optional, Tuple, Union
import numpy as np


class LengthEstimator(nn.Module):
    """
    Neural network to predict motion sequence length from text embeddings.
    
    Architecture (following MoMask):
        CLIP embedding (512) → MLP → Length bin logits (num_bins)
    
    The model predicts a distribution over discrete length bins.
    During inference, you can:
        - Sample from the distribution (stochastic, more diverse)
        - Take argmax (deterministic)
        - Use top-k sampling (balanced)
    
    Args:
        clip_dim: Dimension of CLIP text embeddings (512 for ViT-B/32)
        num_bins: Number of discrete length bins (default 50)
        hidden_dim: Hidden layer dimension (default 512)
        min_tokens: Minimum token length (bin 0 corresponds to this)
        max_tokens: Maximum token length (last bin corresponds to this)
        dropout: Dropout rate
    """
    
    def __init__(
        self,
        clip_dim: int = 512,
        num_bins: int = 50,
        hidden_dim: int = 512,
        min_tokens: int = 10,
        max_tokens: int = 200,
        dropout: float = 0.2
    ):
        super().__init__()
        
        self.clip_dim = clip_dim
        self.num_bins = num_bins
        self.min_tokens = min_tokens
        self.max_tokens = max_tokens
        self.hidden_dim = hidden_dim
        
        # Calculate bin size
        self.bin_size = (max_tokens - min_tokens) / (num_bins - 1)
        
        # MLP following MoMask architecture
        self.net = nn.Sequential(
            nn.Linear(clip_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(dropout),
            
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(dropout),
            
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.LayerNorm(hidden_dim // 4),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Linear(hidden_dim // 4, num_bins)
        )
        
        # Initialize weights
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        """Initialize weights following MoMask."""
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)
    
    def forward(self, clip_embedding: torch.Tensor) -> torch.Tensor:
        """
        Forward pass to get length bin logits.
        
        Args:
            clip_embedding: (B, clip_dim) CLIP text embeddings
            
        Returns:
            logits: (B, num_bins) unnormalized log probabilities for each bin
        """
        return self.net(clip_embedding)
    
    def tokens_to_bin(self, token_lengths: torch.Tensor) -> torch.Tensor:
        """
        Convert continuous token lengths to discrete bins.
        
        Args:
            token_lengths: (B,) token lengths
            
        Returns:
            bins: (B,) bin indices (0 to num_bins-1)
        """
        # Linear mapping from [min_tokens, max_tokens] to [0, num_bins-1]
        bins = ((token_lengths - self.min_tokens) / self.bin_size).round().long()
        bins = bins.clamp(0, self.num_bins - 1)
        return bins
    
    def bin_to_tokens(self, bins: torch.Tensor) -> torch.Tensor:
        """
        Convert discrete bins back to token lengths.
        
        Args:
            bins: (B,) bin indices
            
        Returns:
            token_lengths: (B,) token lengths
        """
        token_lengths = self.min_tokens + bins.float() * self.bin_size
        return token_lengths.round().long()
    
    @torch.no_grad()
    def predict(
        self,
        clip_embedding: torch.Tensor,
        mode: str = 'sample',
        temperature: float = 1.0
    ) -> torch.Tensor:
        """
        Predict token lengths from CLIP embeddings.
        
        Args:
            clip_embedding: (B, clip_dim) CLIP text embeddings
            mode: Prediction mode
                - 'sample': Sample from distribution (stochastic)
                - 'argmax': Take most likely bin (deterministic)
                - 'mean': Weighted average of bins (expected value)
            temperature: Sampling temperature (only for mode='sample')
            
        Returns:
            token_lengths: (B,) predicted token lengths
        """
        self.eval()
        logits = self.forward(clip_embedding)
        
        if mode == 'argmax':
            bins = logits.argmax(dim=-1)
        elif mode == 'sample':
            probs = F.softmax(logits / temperature, dim=-1)
            bins = Categorical(probs).sample()
        elif mode == 'mean':
            probs = F.softmax(logits, dim=-1)
            bin_indices = torch.arange(self.num_bins, device=logits.device, dtype=torch.float)
            bins = (probs * bin_indices).sum(dim=-1).round().long()
        else:
            raise ValueError(f"Unknown mode: {mode}. Use 'sample', 'argmax', or 'mean'.")
        
        return self.bin_to_tokens(bins)
    
    @torch.no_grad()
    def estimate_lengths(
        self,
        texts: List[str],
        clip_model: nn.Module,
        mode: str = 'sample',
        temperature: float = 1.0
    ) -> List[int]:
        """
        Estimate motion lengths from text strings.
        
        Convenience method that handles CLIP encoding internally.
        
        Args:
            texts: List of text prompts
            clip_model: CLIP text encoder with encode_text method
            mode: Prediction mode ('sample', 'argmax', 'mean')
            temperature: Sampling temperature
            
        Returns:
            List of estimated token lengths
        """
        self.eval()
        
        # Get CLIP embeddings
        clip_emb = clip_model.encode_text(texts)  # (B, clip_dim)
        
        # Predict lengths
        token_lengths = self.predict(clip_emb, mode=mode, temperature=temperature)
        
        return token_lengths.tolist()


def load_length_estimator(
    checkpoint_path: str,
    device: Union[str, torch.device] = 'cuda'
) -> Tuple[LengthEstimator, dict]:
    """
    Load a trained LengthEstimator from checkpoint.
    
    Args:
        checkpoint_path: Path to checkpoint file
        device: Device to load model on
        
    Returns:
        Tuple of (model, config_dict)
    """
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    config = checkpoint.get('config', {})
    
    model = LengthEstimator(
        clip_dim=config.get('clip_dim', 512),
        num_bins=config.get('num_bins', 50),
        hidden_dim=config.get('hidden_dim', 512),
        min_tokens=config.get('min_tokens', 10),
        max_tokens=config.get('max_tokens', 200),
        dropout=0.0  # No dropout during inference
    )
    
    # Load weights
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    elif 'estimator' in checkpoint:
        # MoMask format compatibility
        model.load_state_dict(checkpoint['estimator'])
    else:
        model.load_state_dict(checkpoint)
    
    model.to(device)
    model.eval()
    
    return model, config


class LengthEstimatorWithCLIP(nn.Module):
    """
    Combined module with CLIP encoder + Length Estimator.
    
    Convenience wrapper that includes the CLIP model for end-to-end inference.
    """
    
    def __init__(
        self,
        length_estimator: LengthEstimator,
        clip_model: nn.Module
    ):
        super().__init__()
        self.length_estimator = length_estimator
        self.clip_model = clip_model
        
        # Freeze CLIP
        for param in self.clip_model.parameters():
            param.requires_grad = False
    
    def forward(self, texts: List[str]) -> torch.Tensor:
        """Get length logits from text strings."""
        clip_emb = self.clip_model.encode_text(texts)
        return self.length_estimator(clip_emb)
    
    @torch.no_grad()
    def estimate(
        self,
        texts: List[str],
        mode: str = 'sample',
        temperature: float = 1.0
    ) -> List[int]:
        """Estimate motion lengths from text."""
        self.eval()
        clip_emb = self.clip_model.encode_text(texts)
        token_lengths = self.length_estimator.predict(clip_emb, mode=mode, temperature=temperature)
        return token_lengths.tolist()
