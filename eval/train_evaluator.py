#!/usr/bin/env python3
"""
Train Text-Motion Alignment Model using Pre-trained RVQ-VAE.

Hybrid approach combining:
- CLIP text encoder (better for sign language glosses)
- Pre-trained RVQ-VAE motion encoder (optionally fine-tunable)
- Configurable contrastive loss (InfoNCE or Margin-based)

Key features:
- Two loss types:
  * InfoNCE (default, recommended): CLIP-style all-batch negatives, B×(B-1) pairs
  * Margin: T2M-style shifted negatives, B pairs (use --loss_type margin)
- L2 normalized cosine similarity (InfoNCE) or raw Euclidean (margin)
- Learnable temperature for InfoNCE loss
- Supports all text sources: 'sentence', 'gloss', 'both', 'random'

Usage:
    # InfoNCE (recommended - more discriminative evaluator)
    python transformer/train_text_motion_align.py \
        --motion_dir data/motion-s_feats \
        --metadata_dir dataset \
        --vq_path models/rvq_vae_best.pth \
        --loss_type infonce \
        --temperature 0.07 \
        --text_source both \
        --epochs 100 \
        --batch_size 64

    # T2M-style margin loss (for comparison)
    python transformer/train_text_motion_align.py \
        --motion_dir data/motion-s_feats \
        --metadata_dir dataset \
        --vq_path models/rvq_vae_best.pth \
        --loss_type margin \
        --margin 3.0 \
        --text_source both \
        --epochs 100
"""

import os
import sys
import argparse
import json
from pathlib import Path
from datetime import datetime
from tqdm import tqdm

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from mogen.dataset import SignMotionDataset, collate_fn
from mogen.text_encoder import CLIPTextEncoder
from quantization.encoder_rvq_vae import RVQVAE, load_rvq_vae


class MotionProjectorWithResidual(nn.Module):
    """
    Motion projector that preserves input diversity using residual connections.
    
    CRITICAL FIX: The original LayerNorm-based projector collapsed motion embeddings
    by 99% (pairwise distance: 76.6 → 0.4). This residual design preserves 62% of
    diversity (76.6 → 47.2) while still learning useful representations.
    
    Architecture:
        Input → Linear → ReLU → Linear + Residual → Linear → Output
    
    The residual connection ensures that even if the learned path collapses,
    the original input information flows through.
    """
    def __init__(
        self, 
        input_dim: int, 
        hidden_dim: int, 
        output_dim: int, 
        dropout: float = 0.1
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        
        # First projection to hidden dim
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.dropout1 = nn.Dropout(dropout)
        
        # Residual block (hidden → hidden)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.dropout2 = nn.Dropout(dropout)
        
        # Final projection to output dim
        self.fc3 = nn.Linear(hidden_dim, output_dim)
        
        # Skip connection for residual (if dims don't match)
        self.skip = nn.Linear(input_dim, hidden_dim) if input_dim != hidden_dim else nn.Identity()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # First projection
        h = F.relu(self.fc1(x))
        h = self.dropout1(h)
        
        # Residual connection
        residual = self.skip(x)
        h = F.relu(self.fc2(h)) + residual
        h = self.dropout2(h)
        
        # Final projection
        out = self.fc3(h)
        return out


class ContrastiveLoss(nn.Module):
    """
    Margin-based contrastive loss (T2M style).
    
    Based on: http://yann.lecun.com/exdb/publis/pdf/hadsell-chopra-lecun-06.pdf
    
    For positive pairs (label=0): minimize distance
    For negative pairs (label=1): push apart if distance < margin
    
    Loss = (1-Y) * D^2 + Y * max(0, margin - D)^2
    where D = euclidean_distance(emb1, emb2)
    """
    def __init__(self, margin: float = 3.0):
        super().__init__()
        self.margin = margin

    def forward(
        self, 
        emb1: torch.Tensor, 
        emb2: torch.Tensor, 
        labels: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            emb1: (B, D) embeddings from modality 1
            emb2: (B, D) embeddings from modality 2
            labels: (B,) where 0 = positive pair, 1 = negative pair
        
        Returns:
            loss: scalar contrastive loss
        """
        # Compute pairwise Euclidean distance
        distance = F.pairwise_distance(emb1, emb2, keepdim=True)  # (B, 1)
        
        # Contrastive loss
        # Positive pairs (label=0): minimize distance^2
        # Negative pairs (label=1): max(0, margin - distance)^2
        loss = torch.mean(
            (1 - labels) * torch.pow(distance, 2) +
            labels * torch.pow(torch.clamp(self.margin - distance, min=0.0), 2)
        )
        return loss


class InfoNCELoss(nn.Module):
    """
    InfoNCE (Noise Contrastive Estimation) loss with All-Batch Negatives.
    
    This is the CLIP-style contrastive loss that uses ALL other samples in the
    batch as negatives, giving B × (B-1) negative pairs instead of just B.
    
    For a batch of B samples:
    - Text-to-Motion: For each text, find the matching motion among B candidates
    - Motion-to-Text: For each motion, find the matching text among B candidates
    
    Loss = 0.5 * (CE(text→motion) + CE(motion→text))
    
    Uses L2 normalization + cosine similarity for stability.
    """
    def __init__(self, temperature: float = 0.07, learnable_temp: bool = False):
        """
        Args:
            temperature: Temperature for softmax scaling (default 0.07, CLIP-style)
            learnable_temp: Whether to learn the temperature. 
                           Default False - learnable temp often gets gamed by optimizer.
        """
        super().__init__()
        
        if learnable_temp:
            # Learnable temperature (log scale for stability)
            # Clamped tightly to prevent gaming the loss
            self.log_temp = nn.Parameter(torch.log(torch.tensor(temperature)))
        else:
            # Fixed temperature (recommended for stable training)
            self.register_buffer('log_temp', torch.log(torch.tensor(temperature)))
        
        self.learnable_temp = learnable_temp
    
    @property
    def temperature(self) -> torch.Tensor:
        """Get temperature value (clamped tightly to prevent loss gaming)."""
        # Clamp to [0.01, 0.5] - prevents optimizer from gaming the loss
        return torch.exp(self.log_temp.clamp(-4.6, -0.7))  # ~[0.01, 0.5]
    
    def forward(
        self,
        text_emb: torch.Tensor,
        motion_emb: torch.Tensor,
        normalize: bool = True
    ) -> tuple:
        """
        Args:
            text_emb: (B, D) text embeddings
            motion_emb: (B, D) motion embeddings
            normalize: Whether to L2 normalize embeddings
        
        Returns:
            loss: Symmetric InfoNCE loss
            metrics: Dict with loss components and accuracy
        """
        B = text_emb.shape[0]
        device = text_emb.device
        
        # L2 normalize for cosine similarity
        if normalize:
            text_emb = F.normalize(text_emb, p=2, dim=-1)
            motion_emb = F.normalize(motion_emb, p=2, dim=-1)
        
        # Compute similarity matrix: (B, B)
        # sim[i, j] = cosine_similarity(text[i], motion[j])
        logits = torch.matmul(text_emb, motion_emb.t()) / self.temperature
        
        # Labels: diagonal elements are positives (text[i] matches motion[i])
        labels = torch.arange(B, device=device)
        
        # Symmetric cross-entropy loss
        loss_t2m = F.cross_entropy(logits, labels)  # Text → Motion
        loss_m2t = F.cross_entropy(logits.t(), labels)  # Motion → Text
        loss = (loss_t2m + loss_m2t) / 2
        
        # Compute accuracy metrics
        with torch.no_grad():
            # Top-1 accuracy
            t2m_pred = logits.argmax(dim=1)
            m2t_pred = logits.t().argmax(dim=1)
            acc_t2m = (t2m_pred == labels).float().mean()
            acc_m2t = (m2t_pred == labels).float().mean()
            acc = (acc_t2m + acc_m2t) / 2
            
            # Top-k accuracy (useful for evaluation)
            if B >= 5:
                _, topk_t2m = logits.topk(5, dim=1)
                _, topk_m2t = logits.t().topk(5, dim=1)
                top5_t2m = (topk_t2m == labels.unsqueeze(1)).any(dim=1).float().mean()
                top5_m2t = (topk_m2t == labels.unsqueeze(1)).any(dim=1).float().mean()
                top5_acc = (top5_t2m + top5_m2t) / 2
            else:
                top5_acc = acc
            
            # Mean positive/negative similarities for logging
            pos_sim = logits.diag().mean()
            # Mask out diagonal for negative similarities
            mask = ~torch.eye(B, dtype=torch.bool, device=device)
            neg_sim = logits[mask].mean()
        
        metrics = {
            'loss': loss.item(),
            'loss_t2m': loss_t2m.item(),
            'loss_m2t': loss_m2t.item(),
            'acc': acc.item(),
            'acc_t2m': acc_t2m.item(),
            'acc_m2t': acc_m2t.item(),
            'top5_acc': top5_acc.item(),
            'pos_sim': pos_sim.item(),
            'neg_sim': neg_sim.item(),
            'temperature': self.temperature.item()
        }
        
        return loss, metrics


class TextMotionAlignmentModel(nn.Module):
    """
    Text-Motion Alignment Model using Pre-trained RVQ-VAE.
    
    Hybrid approach supporting two loss types:
    
    1. T2M-style (loss_type='margin'):
       - Margin-based contrastive loss with shifted negatives
       - Raw Euclidean distance (no L2 normalization)
       - B negative pairs per batch
    
    2. CLIP-style (loss_type='infonce'):
       - InfoNCE loss with all-batch negatives
       - L2 normalized cosine similarity
       - B × (B-1) negative pairs per batch (much more discriminative)
    
    Architecture:
        Motion: RVQ-VAE Encoder (optionally fine-tunable) → Pool → Projection → shared space
        Text:   CLIP (frozen) → Projection → shared space
    """
    
    def __init__(
        self,
        rvq_vae: RVQVAE,
        clip_dim: int = 512,
        shared_dim: int = 512,
        hidden_dim: int = 1024,
        bottleneck_dim: int = 512,
        dropout: float = 0.1,
        margin: float = 3.0,
        temperature: float = 0.07,
        learnable_temp: bool = False,
        loss_type: str = 'infonce',
        freeze_rvq: bool = True,
        device: str = 'cuda'
    ):
        """
        Args:
            rvq_vae: Pre-trained RVQ-VAE model
            clip_dim: CLIP embedding dimension (512 for ViT-B/32)
            shared_dim: Shared embedding space dimension (T2M uses 512)
            hidden_dim: Hidden dimension for projectors (T2M uses 1024)
            bottleneck_dim: Bottleneck dimension for deeper projector (default 512)
            dropout: Dropout rate for projection heads (default 0.1)
            margin: Margin for contrastive loss (T2M style, default 3.0)
            temperature: Temperature for InfoNCE loss (CLIP style, default 0.07)
            learnable_temp: Whether to learn temperature (default False, prevents loss gaming)
            loss_type: 'margin' for T2M-style or 'infonce' for CLIP-style
            freeze_rvq: Whether to freeze RVQ-VAE encoder
            device: Device to use
        """
        super().__init__()
        
        self.device = device
        self.margin = margin
        self.temperature = temperature
        self.loss_type = loss_type
        self.shared_dim = shared_dim
        self.dropout = dropout
        
        # === Use existing RVQ-VAE encoder ===
        self.rvq_vae = rvq_vae
        self.rvq_latent_dim = rvq_vae.latent_dim
        self.downsampling_ratio = rvq_vae.downsampling_ratio
        
        if freeze_rvq:
            for param in self.rvq_vae.parameters():
                param.requires_grad = False
            self.rvq_vae.eval()
        self.freeze_rvq = freeze_rvq
        
        # === Motion projection (from RVQ latent to shared space) ===
        # FIXED: Removed LayerNorm which was collapsing motion embeddings!
        # Using residual connection to preserve input diversity while still learning.
        # See analysis: LayerNorm reduced pairwise distance from 76.6 to 0.4 (99% collapse!)
        self.motion_projector = MotionProjectorWithResidual(
            input_dim=self.rvq_latent_dim,
            hidden_dim=hidden_dim,
            output_dim=shared_dim,
            dropout=dropout
        )
        
        # === Text projection (from CLIP to shared space) ===
        # Deeper bottleneck: Linear → LN → LeakyReLU → Dropout → Linear → LN → LeakyReLU → Dropout → Linear
        self.text_projector = nn.Sequential(
            nn.Linear(clip_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, bottleneck_dim),
            nn.LayerNorm(bottleneck_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(dropout),
            nn.Linear(bottleneck_dim, shared_dim)
        )
        
        # === CLIP text encoder (frozen) - kept for sign language ===
        self.clip_encoder = CLIPTextEncoder(
            clip_version="ViT-B/32",
            device=device,
            freeze=True
        )
        
        # === Contrastive loss (configurable) ===
        if loss_type == 'margin':
            self.contrastive_loss = ContrastiveLoss(margin=margin)
            self.infonce_loss = None
        elif loss_type == 'infonce':
            self.contrastive_loss = None
            # Fixed temperature by default prevents optimizer from gaming the loss
            self.infonce_loss = InfoNCELoss(temperature=temperature, learnable_temp=learnable_temp)
        else:
            raise ValueError(f"Unknown loss_type: {loss_type}. Use 'margin' or 'infonce'")
        
        self.to(device)
        self._init_weights()
    
    def _init_weights(self):
        """Initialize projection head weights (T2M style: Xavier)."""
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear) and 'clip' not in name and 'rvq' not in name:
                nn.init.xavier_normal_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
    
    def encode_motion(
        self,
        motion: torch.Tensor,
        lengths: torch.Tensor = None
    ) -> torch.Tensor:
        """
        Encode motion using RVQ-VAE encoder → pool → project.
        
        Args:
            motion: (B, T, D) motion features (T=frames, D=motion_dim)
            lengths: (B,) sequence lengths
        
        Returns:
            motion_emb: (B, shared_dim) raw embeddings (no L2 norm - T2M style)
        """
        B, T, D = motion.shape
        
        # RVQ-VAE expects (B, D, T) - channels first
        motion_t = motion.permute(0, 2, 1)  # (B, D, T)
        
        # Encode through RVQ-VAE encoder
        if self.freeze_rvq:
            with torch.no_grad():
                latent = self.rvq_vae.encoder(motion_t)  # (B, latent_dim, n)
        else:
            latent = self.rvq_vae.encoder(motion_t)
        
        n = latent.shape[-1]
        
        # Pool over time dimension with length masking
        if lengths is not None:
            # Compute downsampled lengths
            ds_lengths = (lengths.float() / self.downsampling_ratio).ceil().long().clamp(min=1, max=n)
            
            # Masked mean pooling
            mask = torch.arange(n, device=latent.device).unsqueeze(0) < ds_lengths.unsqueeze(1)
            mask = mask.unsqueeze(1).float()  # (B, 1, n)
            pooled = (latent * mask).sum(dim=-1) / mask.sum(dim=-1).clamp(min=1)  # (B, latent_dim)
        else:
            pooled = latent.mean(dim=-1)  # (B, latent_dim)
        
        # Project to shared space (NO L2 normalization - T2M style)
        motion_emb = self.motion_projector(pooled)  # (B, shared_dim)
        
        return motion_emb
    
    def encode_text(self, texts: list) -> torch.Tensor:
        """
        Encode text using CLIP → project.
        
        Args:
            texts: List of B text strings
        
        Returns:
            text_emb: (B, shared_dim) raw embeddings (no L2 norm - T2M style)
        """
        with torch.no_grad():
            clip_emb = self.clip_encoder.encode_text(texts)  # (B, 512)
        
        # Project to shared space (NO L2 normalization - T2M style)
        text_emb = self.text_projector(clip_emb)  # (B, shared_dim)
        
        return text_emb
    
    def forward(
        self,
        texts: list,
        motion: torch.Tensor,
        lengths: torch.Tensor = None
    ):
        """
        Forward pass for contrastive training.
        
        Supports two loss types:
        - 'margin': T2M-style with shifted negatives (B negative pairs)
        - 'infonce': CLIP-style with all-batch negatives (B×(B-1) pairs)
        
        Args:
            texts: List of B text strings
            motion: (B, T, D) motion sequences
            lengths: (B,) motion lengths
            
        Returns:
            loss: Contrastive loss
            metrics: Dict with loss components and metrics
        """
        B = len(texts)
        
        # Encode both modalities
        text_emb = self.encode_text(texts)  # (B, shared_dim)
        motion_emb = self.encode_motion(motion, lengths)  # (B, shared_dim)
        
        if self.loss_type == 'infonce':
            # === InfoNCE: All-batch negatives ===
            # Uses L2 normalization + cosine similarity
            loss, metrics = self.infonce_loss(text_emb, motion_emb, normalize=True)
            
            # Add additional metrics for compatibility
            with torch.no_grad():
                # Compute Euclidean distances for comparison
                text_norm = F.normalize(text_emb, p=2, dim=-1)
                motion_norm = F.normalize(motion_emb, p=2, dim=-1)
                pos_dist = F.pairwise_distance(text_norm, motion_norm).mean()
                metrics['pos_dist'] = pos_dist.item()
                metrics['neg_dist'] = 0.0  # Not applicable for InfoNCE
                metrics['loss_pos'] = metrics['loss_t2m']
                metrics['loss_neg'] = metrics['loss_m2t']
            
        else:
            # === Margin-based: T2M-style shifted negatives ===
            # Uses raw Euclidean distance (no L2 norm)
            
            # Positive pairs: text[i] with motion[i]
            pos_labels = torch.zeros(B, device=self.device)  # 0 = positive pair
            loss_pos = self.contrastive_loss(text_emb, motion_emb, pos_labels)
            
            # Negative pairs: text[i] with motion[(i+shift) % B]
            shift = np.random.randint(1, B)  # Ensure shift >= 1
            neg_idx = np.arange(shift, B + shift) % B
            mis_motion_emb = motion_emb[neg_idx]
            
            neg_labels = torch.ones(B, device=self.device)  # 1 = negative pair
            loss_neg = self.contrastive_loss(text_emb, mis_motion_emb, neg_labels)
            
            # Total loss
            loss = loss_pos + loss_neg
            
            # Compute distances for logging
            with torch.no_grad():
                pos_dist = F.pairwise_distance(text_emb, motion_emb).mean()
                neg_dist = F.pairwise_distance(text_emb, mis_motion_emb).mean()
                
                # Accuracy: positive distance < negative distance
                pos_dists = F.pairwise_distance(text_emb, motion_emb)
                neg_dists = F.pairwise_distance(text_emb, mis_motion_emb)
                acc = (pos_dists < neg_dists).float().mean()
            
            metrics = {
                'loss': loss.item(),
                'loss_pos': loss_pos.item(),
                'loss_neg': loss_neg.item(),
                'pos_dist': pos_dist.item(),
                'neg_dist': neg_dist.item(),
                'acc': acc.item(),
                'margin': self.margin
            }
        
        return loss, metrics
    
    def get_co_embeddings(
        self,
        texts: list,
        motion: torch.Tensor,
        lengths: torch.Tensor = None
    ):
        """
        Get co-embeddings for evaluation (compatible interface).
        
        Note: Returns raw embeddings without L2 normalization (T2M style).
        Use Euclidean distance for similarity computation.
        
        Returns:
            text_embeddings: (B, shared_dim)
            motion_embeddings: (B, shared_dim)
        """
        text_emb = self.encode_text(texts)
        motion_emb = self.encode_motion(motion, lengths)
        return text_emb, motion_emb
    
    def get_embedding_distances(
        self,
        texts: list,
        motion: torch.Tensor,
        lengths: torch.Tensor = None
    ) -> torch.Tensor:
        """
        Compute pairwise Euclidean distances between text and motion embeddings.
        
        Useful for evaluation (R-Precision, Matching Score).
        
        Returns:
            distances: (B,) Euclidean distances for each pair
        """
        text_emb = self.encode_text(texts)
        motion_emb = self.encode_motion(motion, lengths)
        return F.pairwise_distance(text_emb, motion_emb)


def train_epoch(
    model: TextMotionAlignmentModel,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: str,
    epoch: int
) -> dict:
    """Train for one epoch using contrastive loss."""
    model.train()
    # Keep RVQ-VAE in eval mode if frozen
    if model.freeze_rvq:
        model.rvq_vae.eval()
    
    total_loss = 0
    total_loss_pos = 0
    total_loss_neg = 0
    total_pos_dist = 0
    total_neg_dist = 0
    total_acc = 0
    total_top5_acc = 0
    total_temperature = 0
    num_batches = 0
    
    is_infonce = model.loss_type == 'infonce'
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch}")
    for texts, motion, lengths in pbar:
        motion = motion.to(device)
        lengths = lengths.to(device)
        
        optimizer.zero_grad()
        
        loss, metrics = model(texts, motion, lengths)
        
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
        
        optimizer.step()
        
        total_loss += metrics['loss']
        total_loss_pos += metrics['loss_pos']
        total_loss_neg += metrics['loss_neg']
        total_pos_dist += metrics['pos_dist']
        total_neg_dist += metrics.get('neg_dist', 0)
        total_acc += metrics['acc']
        total_top5_acc += metrics.get('top5_acc', metrics['acc'])
        total_temperature += metrics.get('temperature', 0)
        num_batches += 1
        
        # Show relevant metrics based on loss type
        if is_infonce:
            pbar.set_postfix({
                'loss': f"{metrics['loss']:.4f}",
                'acc': f"{metrics['acc']:.2%}",
                'top5': f"{metrics['top5_acc']:.2%}",
                'temp': f"{metrics['temperature']:.3f}"
            })
        else:
            pbar.set_postfix({
                'loss': f"{metrics['loss']:.4f}",
                'pos_d': f"{metrics['pos_dist']:.2f}",
                'neg_d': f"{metrics['neg_dist']:.2f}",
                'acc': f"{metrics['acc']:.2%}"
            })
    
    result = {
        'loss': total_loss / num_batches,
        'loss_pos': total_loss_pos / num_batches,
        'loss_neg': total_loss_neg / num_batches,
        'pos_dist': total_pos_dist / num_batches,
        'neg_dist': total_neg_dist / num_batches,
        'acc': total_acc / num_batches
    }
    
    if is_infonce:
        result['top5_acc'] = total_top5_acc / num_batches
        result['temperature'] = total_temperature / num_batches
    
    return result


@torch.no_grad()
def validate(
    model: TextMotionAlignmentModel,
    dataloader: DataLoader,
    device: str
) -> dict:
    """Validate the model using contrastive metrics."""
    model.eval()
    
    total_loss = 0
    total_loss_pos = 0
    total_loss_neg = 0
    total_pos_dist = 0
    total_neg_dist = 0
    total_acc = 0
    total_top5_acc = 0
    total_temperature = 0
    num_batches = 0
    
    is_infonce = model.loss_type == 'infonce'
    
    for texts, motion, lengths in tqdm(dataloader, desc="Validating"):
        motion = motion.to(device)
        lengths = lengths.to(device)
        
        loss, metrics = model(texts, motion, lengths)
        
        total_loss += metrics['loss']
        total_loss_pos += metrics['loss_pos']
        total_loss_neg += metrics['loss_neg']
        total_pos_dist += metrics['pos_dist']
        total_neg_dist += metrics.get('neg_dist', 0)
        total_acc += metrics['acc']
        total_top5_acc += metrics.get('top5_acc', metrics['acc'])
        total_temperature += metrics.get('temperature', 0)
        num_batches += 1
    
    result = {
        'loss': total_loss / num_batches,
        'loss_pos': total_loss_pos / num_batches,
        'loss_neg': total_loss_neg / num_batches,
        'pos_dist': total_pos_dist / num_batches,
        'neg_dist': total_neg_dist / num_batches,
        'acc': total_acc / num_batches
    }
    
    if is_infonce:
        result['top5_acc'] = total_top5_acc / num_batches
        result['temperature'] = total_temperature / num_batches
    
    return result


def main():
    parser = argparse.ArgumentParser(description="Train Text-Motion Alignment with RVQ-VAE")
    
    # Data
    parser.add_argument("--motion_dir", type=str, required=True,
                        help="Directory containing motion .npy files")
    parser.add_argument("--metadata_dir", type=str, required=True,
                        help="Directory containing metadata")
    parser.add_argument("--extra_motion_dir", type=str, default=None,
                        help="Additional motion directory (e.g., eval data) - NO COPY needed!")
    parser.add_argument("--extra_metadata_dir", type=str, default=None,
                        help="Additional metadata directory (e.g., eval data) - NO COPY needed!")
    parser.add_argument("--text_source", type=str, default="both",
                        choices=["sentence", "gloss", "both", "random"],
                        help="Text source for training (default: both)")
    parser.add_argument("--split_file", type=str, default=None,
                        help="Optional split file for training IDs")
    
    # RVQ-VAE
    parser.add_argument("--vq_path", type=str, required=True,
                        help="Path to trained RVQ-VAE checkpoint")
    parser.add_argument("--freeze_rvq", action="store_true", default=True,
                        help="Freeze RVQ-VAE encoder (default: True)")
    parser.add_argument("--no_freeze_rvq", action="store_false", dest="freeze_rvq",
                        help="Fine-tune RVQ-VAE encoder")
    
    # Model
    parser.add_argument("--hidden_dim", type=int, default=1024,
                        help="Hidden dimension for projectors (T2M uses 1024)")
    parser.add_argument("--bottleneck_dim", type=int, default=512,
                        help="Bottleneck dimension for deeper projector (default 512)")
    parser.add_argument("--shared_dim", type=int, default=512,
                        help="Shared embedding dimension (T2M uses 512)")
    parser.add_argument("--dropout", type=float, default=0.1,
                        help="Dropout rate for projection heads (default 0.1)")
    parser.add_argument("--loss_type", type=str, default="infonce",
                        choices=["margin", "infonce"],
                        help="Loss type: 'margin' (T2M-style) or 'infonce' (CLIP-style, recommended)")
    parser.add_argument("--margin", type=float, default=3.0,
                        help="Margin for contrastive loss (only for loss_type='margin')")
    parser.add_argument("--temperature", type=float, default=0.07,
                        help="Temperature for InfoNCE loss (only for loss_type='infonce')")
    parser.add_argument("--learnable_temp", action="store_true", default=False,
                        help="Make temperature learnable (not recommended, can game the loss)")
    
    # Training
    parser.add_argument("--epochs", type=int, default=100,
                        help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=64,
                        help="Batch size")
    parser.add_argument("--lr", type=float, default=2e-4,
                        help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=0.01,
                        help="Weight decay")
    parser.add_argument("--train_split", type=float, default=0.9,
                        help="Train/val split ratio")
    parser.add_argument("--max_motion_length", type=int, default=320,
                        help="Maximum motion sequence length")
    parser.add_argument("--min_motion_length", type=int, default=24,
                        help="Minimum motion sequence length")
    
    # Output
    parser.add_argument("--output_dir", type=str, default="models",
                        help="Output directory for checkpoints")
    
    # Other
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device to use")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--num_workers", type=int, default=4,
                        help="Number of dataloader workers")
    
    # Wandb
    parser.add_argument("--wandb", action="store_true", default=True,
                        help="Enable Weights & Biases logging")
    parser.add_argument("--wandb_project", type=str, default="Motion-S Evaluator",
                        help="Wandb project name")
    parser.add_argument("--wandb_run_name", type=str, default=None,
                        help="Wandb run name (default: auto-generated)")
    
    args = parser.parse_args()
    
    # Set seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    # Setup device
    device = args.device if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # =========================================================================
    # 1. Load RVQ-VAE
    # =========================================================================
    print("\n" + "="*60)
    print("Loading RVQ-VAE model...")
    print("="*60)
    
    rvq_vae, vq_config = load_rvq_vae(args.vq_path, device)
    motion_dim = vq_config.get('input_dim', vq_config.get('D_POSE', 668))
    rvq_latent_dim = vq_config.get('latent_dim', 256)
    
    print(f"RVQ-VAE loaded:")
    print(f"  Motion dim: {motion_dim}")
    print(f"  Latent dim: {rvq_latent_dim}")
    print(f"  Downsampling ratio: {rvq_vae.downsampling_ratio}")
    print(f"  Freeze encoder: {args.freeze_rvq}")
    
    # =========================================================================
    # 2. Load normalization stats
    # =========================================================================
    motion_dir = Path(args.motion_dir)
    stats_path = motion_dir.parent / "motion_stats.npz"
    
    if stats_path.exists():
        stats = np.load(stats_path)
        mean = stats['mean']
        std = stats['std']
        print(f"\nLoaded normalization stats from {stats_path}")
    else:
        # Compute stats from data
        print("\nComputing normalization stats...")
        files = list(motion_dir.glob("*.npy"))[:1000]
        
        sample = np.load(files[0], mmap_mode='r')
        D = sample.shape[1]
        del sample
        
        # Welford's online algorithm
        n = 0
        mean = np.zeros(D, dtype=np.float64)
        M2 = np.zeros(D, dtype=np.float64)
        
        for f in tqdm(files, desc="Computing stats"):
            motion = np.load(f, mmap_mode='r')
            for frame in motion:
                n += 1
                delta = frame - mean
                mean += delta / n
                delta2 = frame - mean
                M2 += delta * delta2
            del motion
        
        variance = M2 / n if n > 0 else M2
        std = np.sqrt(variance).astype(np.float32)
        mean = mean.astype(np.float32)
        std = np.where(std < 1e-6, 1.0, std)
        np.savez(stats_path, mean=mean, std=std)
        print(f"Saved normalization stats to {stats_path}")
    
    # =========================================================================
    # 3. Create datasets
    # =========================================================================
    print("\n" + "="*60)
    print(f"Creating datasets with text_source='{args.text_source}'...")
    print("="*60)
    
    metadata_dir = Path(args.metadata_dir)
    
    # Setup extra directories if provided
    extra_motion_dir = Path(args.extra_motion_dir) if args.extra_motion_dir else None
    extra_metadata_dir = Path(args.extra_metadata_dir) if args.extra_metadata_dir else None
    
    # Get all valid IDs from primary directory
    all_ids = []
    id_to_dirs = {}  # Track which directory each ID comes from
    
    for f in motion_dir.glob("*.npy"):
        sid = f.stem
        metadata_path = metadata_dir / sid / "metadata.txt"
        if metadata_path.exists():
            try:
                motion = np.load(f, mmap_mode='r')
                if len(motion) >= args.min_motion_length:
                    all_ids.append(sid)
                    id_to_dirs[sid] = ('primary', str(motion_dir), str(metadata_dir))
                del motion
            except:
                continue
    
    print(f"Found {len(all_ids)} valid samples in primary directory")
    
    # Add IDs from extra directory if provided
    if extra_motion_dir and extra_metadata_dir and extra_motion_dir.exists():
        extra_count = 0
        for f in extra_motion_dir.glob("*.npy"):
            sid = f.stem
            if sid in id_to_dirs:  # Skip duplicates
                continue
            metadata_path = extra_metadata_dir / sid / "metadata.txt"
            if metadata_path.exists():
                try:
                    motion = np.load(f, mmap_mode='r')
                    if len(motion) >= args.min_motion_length:
                        all_ids.append(sid)
                        id_to_dirs[sid] = ('extra', str(extra_motion_dir), str(extra_metadata_dir))
                        extra_count += 1
                    del motion
                except:
                    continue
        print(f"Found {extra_count} additional samples in extra directory")
        print(f"Total combined samples: {len(all_ids)}")
    
    # Shuffle and split
    import random
    random.seed(args.seed)
    random.shuffle(all_ids)
    
    split_idx = int(len(all_ids) * args.train_split)
    train_ids = all_ids[:split_idx]
    val_ids = all_ids[split_idx:]
    
    # Separate IDs by source directory
    primary_train_ids = [sid for sid in train_ids if id_to_dirs[sid][0] == 'primary']
    primary_val_ids = [sid for sid in val_ids if id_to_dirs[sid][0] == 'primary']
    extra_train_ids = [sid for sid in train_ids if id_to_dirs[sid][0] == 'extra']
    extra_val_ids = [sid for sid in val_ids if id_to_dirs[sid][0] == 'extra']
    
    # Save split files for primary
    split_dir = motion_dir.parent / "splits"
    split_dir.mkdir(exist_ok=True)
    
    with open(split_dir / "train_align.txt", 'w') as f:
        f.write('\n'.join(primary_train_ids))
    with open(split_dir / "val_align.txt", 'w') as f:
        f.write('\n'.join(primary_val_ids))
    
    print(f"Split: {len(train_ids)} train ({len(primary_train_ids)} primary + {len(extra_train_ids)} extra)")
    print(f"       {len(val_ids)} val ({len(primary_val_ids)} primary + {len(extra_val_ids)} extra)")
    
    # Create primary datasets
    train_datasets = []
    val_datasets = []
    
    if primary_train_ids:
        train_datasets.append(SignMotionDataset(
            motion_dir=str(motion_dir),
            metadata_dir=str(metadata_dir),
            mean=mean,
            std=std,
            split_file=str(split_dir / "train_align.txt"),
            max_motion_length=args.max_motion_length,
            min_motion_length=args.min_motion_length,
            unit_length=4,
            text_source=args.text_source,
            cache_data=False
        ))
    
    if primary_val_ids:
        val_datasets.append(SignMotionDataset(
            motion_dir=str(motion_dir),
            metadata_dir=str(metadata_dir),
            mean=mean,
            std=std,
            split_file=str(split_dir / "val_align.txt"),
            max_motion_length=args.max_motion_length,
            min_motion_length=args.min_motion_length,
            unit_length=4,
            text_source=args.text_source,
            cache_data=False
        ))
    
    # Create extra datasets if we have extra directories
    if extra_motion_dir and extra_metadata_dir and extra_train_ids:
        # Save split files for extra
        extra_split_dir = extra_motion_dir.parent / "splits"
        extra_split_dir.mkdir(exist_ok=True)
        
        with open(extra_split_dir / "train_align_extra.txt", 'w') as f:
            f.write('\n'.join(extra_train_ids))
        with open(extra_split_dir / "val_align_extra.txt", 'w') as f:
            f.write('\n'.join(extra_val_ids))
        
        train_datasets.append(SignMotionDataset(
            motion_dir=str(extra_motion_dir),
            metadata_dir=str(extra_metadata_dir),
            mean=mean,
            std=std,
            split_file=str(extra_split_dir / "train_align_extra.txt"),
            max_motion_length=args.max_motion_length,
            min_motion_length=args.min_motion_length,
            unit_length=4,
            text_source=args.text_source,
            cache_data=False
        ))
        
        if extra_val_ids:
            val_datasets.append(SignMotionDataset(
                motion_dir=str(extra_motion_dir),
                metadata_dir=str(extra_metadata_dir),
                mean=mean,
                std=std,
                split_file=str(extra_split_dir / "val_align_extra.txt"),
                max_motion_length=args.max_motion_length,
                min_motion_length=args.min_motion_length,
                unit_length=4,
                text_source=args.text_source,
                cache_data=False
            ))
    
    # Combine datasets using ConcatDataset
    from torch.utils.data import ConcatDataset
    train_dataset = ConcatDataset(train_datasets) if len(train_datasets) > 1 else train_datasets[0]
    val_dataset = ConcatDataset(val_datasets) if len(val_datasets) > 1 else val_datasets[0]
    
    print(f"Final dataset sizes: {len(train_dataset)} train, {len(val_dataset)} val")
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        drop_last=True,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        drop_last=False,
        pin_memory=True
    )
    
    # =========================================================================
    # 4. Create model
    # =========================================================================
    print("\n" + "="*60)
    print("Creating Text-Motion Alignment model...")
    print("="*60)
    
    # Use specified shared dim
    shared_dim = args.shared_dim
    
    model = TextMotionAlignmentModel(
        rvq_vae=rvq_vae,
        clip_dim=512,
        hidden_dim=args.hidden_dim,
        bottleneck_dim=args.bottleneck_dim,
        shared_dim=shared_dim,
        dropout=args.dropout,
        margin=args.margin,
        temperature=args.temperature,
        learnable_temp=args.learnable_temp,
        loss_type=args.loss_type,
        freeze_rvq=args.freeze_rvq,
        device=device
    )
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params
    
    print(f"\nModel parameters:")
    print(f"  Total: {total_params:,}")
    print(f"  Trainable: {trainable_params:,}")
    print(f"  Frozen: {frozen_params:,}")
    print(f"\nContrastive Learning Settings:")
    print(f"  Loss type: {args.loss_type}")
    print(f"  Shared dim: {shared_dim}")
    print(f"  Hidden dim: {args.hidden_dim}")
    print(f"  Bottleneck dim: {args.bottleneck_dim}")
    print(f"  Dropout: {args.dropout}")
    if args.loss_type == 'margin':
        print(f"  Margin: {args.margin} (T2M-style)")
    else:
        temp_type = "learnable" if args.learnable_temp else "fixed"
        print(f"  Temperature: {args.temperature} ({temp_type})")
        print(f"  Negative pairs per batch: {args.batch_size} × {args.batch_size - 1} = {args.batch_size * (args.batch_size - 1)}")
    print(f"  Freeze RVQ: {args.freeze_rvq}")
    print(f"  Text source: {args.text_source}")
    
    # =========================================================================
    # 5. Initialize Wandb
    # =========================================================================
    use_wandb = args.wandb and WANDB_AVAILABLE
    if args.wandb and not WANDB_AVAILABLE:
        print("\nWarning: wandb requested but not installed. Install with: pip install wandb")
    
    if use_wandb:
        run_name = args.wandb_run_name or f"align_{args.loss_type}_{args.text_source}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        wandb.init(
            project=args.wandb_project,
            name=run_name,
            config={
                # Data
                "motion_dir": str(args.motion_dir),
                "metadata_dir": str(args.metadata_dir),
                "text_source": args.text_source,
                "max_motion_length": args.max_motion_length,
                "min_motion_length": args.min_motion_length,
                "train_samples": len(train_ids),
                "val_samples": len(val_ids),
                # Model
                "motion_dim": motion_dim,
                "rvq_latent_dim": rvq_latent_dim,
                "hidden_dim": args.hidden_dim,
                "bottleneck_dim": args.bottleneck_dim,
                "shared_dim": shared_dim,
                "dropout": args.dropout,
                "loss_type": args.loss_type,
                "margin": args.margin,
                "temperature": args.temperature,
                "freeze_rvq": args.freeze_rvq,
                # Training
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "lr": args.lr,
                "weight_decay": args.weight_decay,
                "train_split": args.train_split,
                # Parameters
                "total_params": total_params,
                "trainable_params": trainable_params,
                "frozen_params": frozen_params,
            }
        )
        print(f"\n✓ Wandb initialized: {args.wandb_project}/{run_name}")
    
    # =========================================================================
    # 6. Create optimizer and scheduler
    # =========================================================================
    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=args.weight_decay
    )
    
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=args.lr * 0.01
    )
    
    # =========================================================================
    # 7. Training loop
    # =========================================================================
    print("\n" + "="*60)
    loss_desc = "InfoNCE (all-batch negatives)" if args.loss_type == 'infonce' else "Margin-based (T2M-style)"
    print(f"Starting training with {loss_desc}...")
    print("="*60)
    
    best_val_loss = float('inf')
    best_val_acc = 0
    history = []
    
    for epoch in range(1, args.epochs + 1):
        # Train
        train_metrics = train_epoch(model, train_loader, optimizer, device, epoch)
        
        # Validate
        val_metrics = validate(model, val_loader, device)
        
        # Update scheduler
        scheduler.step()
        
        # Log metrics
        print(f"\nEpoch {epoch}/{args.epochs}")
        if args.loss_type == 'infonce':
            # InfoNCE logging
            print(f"  Train - Loss: {train_metrics['loss']:.4f}, "
                  f"Acc: {train_metrics['acc']:.2%}, "
                  f"Top-5: {train_metrics['top5_acc']:.2%}, "
                  f"Temp: {train_metrics['temperature']:.3f}")
            print(f"  Val   - Loss: {val_metrics['loss']:.4f}, "
                  f"Acc: {val_metrics['acc']:.2%}, "
                  f"Top-5: {val_metrics['top5_acc']:.2%}, "
                  f"Temp: {val_metrics['temperature']:.3f}")
        else:
            # Margin-based logging (T2M style)
            print(f"  Train - Loss: {train_metrics['loss']:.4f}, "
                  f"Pos Loss: {train_metrics['loss_pos']:.4f}, "
                  f"Neg Loss: {train_metrics['loss_neg']:.4f}")
            print(f"          Pos Dist: {train_metrics['pos_dist']:.3f}, "
                  f"Neg Dist: {train_metrics['neg_dist']:.3f}, "
                  f"Acc: {train_metrics['acc']:.2%}")
            print(f"  Val   - Loss: {val_metrics['loss']:.4f}, "
                  f"Pos Loss: {val_metrics['loss_pos']:.4f}, "
                  f"Neg Loss: {val_metrics['loss_neg']:.4f}")
            print(f"          Pos Dist: {val_metrics['pos_dist']:.3f}, "
                  f"Neg Dist: {val_metrics['neg_dist']:.3f}, "
                  f"Acc: {val_metrics['acc']:.2%}")
        
        # Track history
        history.append({
            'epoch': epoch,
            'train': train_metrics,
            'val': val_metrics,
            'lr': scheduler.get_last_lr()[0]
        })
        
        # Log to wandb
        if use_wandb:
            wandb_log = {
                'epoch': epoch,
                'lr': scheduler.get_last_lr()[0],
                # Train metrics
                'train/loss': train_metrics['loss'],
                'train/loss_pos': train_metrics['loss_pos'],
                'train/loss_neg': train_metrics['loss_neg'],
                'train/pos_dist': train_metrics['pos_dist'],
                'train/neg_dist': train_metrics['neg_dist'],
                'train/acc': train_metrics['acc'],
                # Val metrics
                'val/loss': val_metrics['loss'],
                'val/loss_pos': val_metrics['loss_pos'],
                'val/loss_neg': val_metrics['loss_neg'],
                'val/pos_dist': val_metrics['pos_dist'],
                'val/neg_dist': val_metrics['neg_dist'],
                'val/acc': val_metrics['acc'],
            }
            # Add InfoNCE-specific metrics
            if args.loss_type == 'infonce':
                wandb_log.update({
                    'train/top5_acc': train_metrics.get('top5_acc', train_metrics['acc']),
                    'train/temperature': train_metrics.get('temperature', args.temperature),
                    'val/top5_acc': val_metrics.get('top5_acc', val_metrics['acc']),
                    'val/temperature': val_metrics.get('temperature', args.temperature),
                })
            wandb.log(wandb_log)
        
        # Save best model (T2M saves based on lowest val loss)
        val_loss = val_metrics['loss']
        val_acc = val_metrics['acc']
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_acc
            save_path = output_dir / "text_motion_align_best.pth"
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'val_loss': val_loss,
                'val_acc': val_acc,
                'config': {
                    'motion_dim': motion_dim,
                    'rvq_latent_dim': rvq_latent_dim,
                    'hidden_dim': args.hidden_dim,
                    'bottleneck_dim': args.bottleneck_dim,
                    'shared_dim': shared_dim,
                    'dropout': args.dropout,
                    'loss_type': args.loss_type,
                    'margin': args.margin,
                    'temperature': args.temperature,
                    'freeze_rvq': args.freeze_rvq,
                    'text_source': args.text_source,
                    'vq_path': args.vq_path
                }
            }, save_path)
            print(f"  ✓ Saved best model (val_loss: {val_loss:.4f}, acc: {val_acc:.2%})")
    
    # Save final model
    save_path = output_dir / "text_motion_align_final.pth"
    torch.save({
        'epoch': args.epochs,
        'model_state_dict': model.state_dict(),
        'config': {
            'motion_dim': motion_dim,
            'rvq_latent_dim': rvq_latent_dim,
            'hidden_dim': args.hidden_dim,
            'bottleneck_dim': args.bottleneck_dim,
            'shared_dim': shared_dim,
            'dropout': args.dropout,
            'loss_type': args.loss_type,
            'margin': args.margin,
            'temperature': args.temperature,
            'freeze_rvq': args.freeze_rvq,
            'text_source': args.text_source,
            'vq_path': args.vq_path
        }
    }, save_path)
    
    # Save training history
    with open(output_dir / "text_motion_align_history.json", 'w') as f:
        json.dump(history, f, indent=2)
    
    # Finish wandb run
    if use_wandb:
        # Log final summary metrics
        wandb.summary['best_val_loss'] = best_val_loss
        wandb.summary['best_val_acc'] = best_val_acc
        wandb.summary['final_epoch'] = args.epochs
        
        # Save best model as artifact
        artifact = wandb.Artifact(
            name=f"text_motion_align_{args.loss_type}",
            type="model",
            description=f"Text-Motion Alignment model ({args.loss_type} loss)"
        )
        artifact.add_file(str(output_dir / "text_motion_align_best.pth"))
        wandb.log_artifact(artifact)
        
        wandb.finish()
        print("\n✓ Wandb run finished and model artifact saved")
    
    print("\n" + "="*60)
    print("Training complete!")
    print(f"Best validation accuracy: {best_val_acc:.2%}")
    print(f"Models saved to: {output_dir}")
    print("="*60)


if __name__ == "__main__":
    main()
