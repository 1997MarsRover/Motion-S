#!/usr/bin/env python3
"""
Evaluation Wrapper for Motion Generation Models.

Comprehensive evaluation using industry-standard metrics:
- FID: Distribution similarity to real motions (Lower ↓ better)
- Diversity: Average pairwise distance between motions (Higher ↑ better)
- R-Precision (Top-1/2/3): Text-motion retrieval accuracy (Higher ↑ better)
- Matching Score: Distance between paired text-motion (Lower ↓ better)
- Multimodality: Variation from same text prompt (Higher ↑ better)

Based on MoMask evaluation approach.

IMPORTANT: For meaningful R-Precision and Matching Score metrics, you must
train a text-motion alignment model first using:
    python transformer/train_text_motion_align.py

Then load it in this wrapper using:
    evaluator = EvaluationWrapper(motion_dim=668, ...)
    evaluator.load_alignment_model("models/text_motion_align_best.pth")
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Tuple, Optional, Union
from tqdm import tqdm
from dataclasses import dataclass
from scipy import linalg
from pathlib import Path

from transformer.evaluation_metrics import (
    calculate_activation_statistics,
    calculate_frechet_distance,
    calculate_R_precision,
    calculate_matching_score,
    calculate_diversity,
    calculate_multimodality,
    euclidean_distance_matrix
)


@dataclass
class EvaluationMetrics:
    """Container for evaluation metrics."""
    fid: float = 0.0
    diversity: float = 0.0
    r_precision_top1: float = 0.0
    r_precision_top2: float = 0.0
    r_precision_top3: float = 0.0
    matching_score: float = 0.0
    multimodality: float = 0.0
    
    def to_dict(self) -> Dict[str, float]:
        return {
            'fid': self.fid,
            'diversity': self.diversity,
            'r_precision_top1': self.r_precision_top1,
            'r_precision_top2': self.r_precision_top2,
            'r_precision_top3': self.r_precision_top3,
            'matching_score': self.matching_score,
            'multimodality': self.multimodality
        }
    
    def __str__(self) -> str:
        return (
            f"FID: {self.fid:.4f} ↓ | "
            f"Diversity: {self.diversity:.4f} ↑ | "
            f"R-Precision (Top1/2/3): {self.r_precision_top1:.4f}/{self.r_precision_top2:.4f}/{self.r_precision_top3:.4f} ↑ | "
            f"Matching: {self.matching_score:.4f} ↓ | "
            f"Multimodality: {self.multimodality:.4f} ↑"
        )


class MotionEncoder(nn.Module):
    """
    Motion feature encoder for evaluation metrics.
    
    Encodes motion sequences into a fixed-dimensional feature space
    for computing distributional metrics (FID, Diversity, etc.).
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 512,
        output_dim: int = 512,
        num_layers: int = 2,
        device: str = 'cuda'
    ):
        """
        Args:
            input_dim: Motion feature dimension (e.g., 668)
            hidden_dim: Hidden layer dimension
            output_dim: Output feature dimension
            num_layers: Number of GRU layers
            device: Device to run on
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.device = device
        
        # Temporal encoder (GRU-based)
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True
        )
        
        # Output projection
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )
        
        self.to(device)
        self._init_weights()
    
    def _init_weights(self):
        for name, param in self.named_parameters():
            if 'weight' in name and len(param.shape) >= 2:
                nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.zeros_(param)
    
    def forward(
        self,
        motions: torch.Tensor,
        lengths: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Encode motion sequences to feature vectors.
        
        Args:
            motions: (B, T, D) motion sequences
            lengths: (B,) sequence lengths (optional)
        
        Returns:
            features: (B, output_dim) feature vectors
        """
        B, T, D = motions.shape
        
        # Pack sequences if lengths provided
        if lengths is not None:
            # Sort by length for packing
            sorted_lengths, sort_idx = lengths.sort(descending=True)
            sorted_motions = motions[sort_idx]
            
            # Pack
            packed = nn.utils.rnn.pack_padded_sequence(
                sorted_motions, 
                sorted_lengths.cpu(), 
                batch_first=True,
                enforce_sorted=True
            )
            
            # Encode
            _, hidden = self.gru(packed)  # hidden: (num_layers*2, B, hidden_dim)
            
            # Unsort
            _, unsort_idx = sort_idx.sort()
            hidden = hidden[:, unsort_idx, :]
        else:
            _, hidden = self.gru(motions)
        
        # Concatenate forward and backward hidden states
        hidden_cat = torch.cat([hidden[-2], hidden[-1]], dim=-1)  # (B, hidden_dim*2)
        
        # Project
        features = self.fc(hidden_cat)  # (B, output_dim)
        
        return features
    
    @torch.no_grad()
    def extract_features(
        self,
        motions: np.ndarray,
        lengths: Optional[np.ndarray] = None,
        batch_size: int = 64
    ) -> np.ndarray:
        """
        Extract features from numpy arrays.
        
        Args:
            motions: (N, T, D) motion sequences
            lengths: (N,) sequence lengths
            batch_size: Batch size for processing
        
        Returns:
            features: (N, output_dim) feature vectors
        """
        self.eval()
        
        N = motions.shape[0]
        all_features = []
        
        for i in range(0, N, batch_size):
            batch_motions = torch.from_numpy(motions[i:i+batch_size]).float().to(self.device)
            batch_lengths = None
            if lengths is not None:
                batch_lengths = torch.from_numpy(lengths[i:i+batch_size]).long().to(self.device)
            
            features = self.forward(batch_motions, batch_lengths)
            all_features.append(features.cpu().numpy())
        
        return np.concatenate(all_features, axis=0)


class TextMotionEncoder(nn.Module):
    """
    Joint text-motion encoder for retrieval-based metrics.
    
    Projects both text and motion to a shared embedding space
    for R-Precision and Matching Score computation.
    """
    
    def __init__(
        self,
        motion_dim: int,
        text_dim: int = 512,  # CLIP embedding dim
        hidden_dim: int = 512,
        output_dim: int = 256,
        device: str = 'cuda'
    ):
        """
        Args:
            motion_dim: Motion feature dimension
            text_dim: Text embedding dimension (CLIP)
            hidden_dim: Hidden layer dimension
            output_dim: Shared embedding dimension
            device: Device to run on
        """
        super().__init__()
        
        self.motion_dim = motion_dim
        self.text_dim = text_dim
        self.output_dim = output_dim
        self.device = device
        
        # Motion encoder
        self.motion_encoder = nn.Sequential(
            nn.Linear(motion_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )
        
        # Text encoder (projects CLIP to shared space)
        self.text_encoder = nn.Sequential(
            nn.Linear(text_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )
        
        self.to(device)
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def encode_motion(self, motion_features: torch.Tensor) -> torch.Tensor:
        """Encode motion features to shared space."""
        return F.normalize(self.motion_encoder(motion_features), dim=-1)
    
    def encode_text(self, text_features: torch.Tensor) -> torch.Tensor:
        """Encode text features to shared space."""
        return F.normalize(self.text_encoder(text_features), dim=-1)


class EvaluationWrapper:
    """
    Comprehensive evaluation wrapper for motion generation models.
    
    Computes all standard metrics:
    - FID: Distribution similarity to real motions (Lower ↓ better)
    - Diversity: Average pairwise distance between motions (Higher ↑ better)
    - R-Precision (Top-1/2/3): Text-motion retrieval accuracy (Higher ↑ better)
    - Matching Score: Distance between paired text-motion (Lower ↓ better)
    - Multimodality: Variation from same text prompt (Higher ↑ better)
    
    IMPORTANT: For meaningful R-Precision and Matching Score, load a trained
    alignment model using load_alignment_model().
    """
    
    def __init__(
        self,
        motion_dim: int,
        feature_dim: int = 512,
        shared_dim: int = 512,
        device: str = 'cuda',
        diversity_times: int = 300,
        multimodality_times: int = 10
    ):
        """
        Args:
            motion_dim: Motion feature dimension (e.g., 668)
            feature_dim: Feature extraction dimension
            shared_dim: Shared text-motion embedding dimension
            device: Device to run on
            diversity_times: Number of pairs for diversity computation
            multimodality_times: Number of pairs for multimodality computation
        """
        self.device = device
        self.motion_dim = motion_dim
        self.feature_dim = feature_dim
        self.shared_dim = shared_dim
        self.diversity_times = diversity_times
        self.multimodality_times = multimodality_times
        
        # Motion feature encoder (for FID, Diversity)
        self.motion_encoder = MotionEncoder(
            input_dim=motion_dim,
            hidden_dim=feature_dim,
            output_dim=feature_dim,
            device=device
        )
        
        # Text-Motion encoder (for R-Precision, Matching)
        self.text_motion_encoder = TextMotionEncoder(
            motion_dim=feature_dim,  # Takes encoded motion features
            text_dim=512,  # CLIP dim
            hidden_dim=feature_dim,
            output_dim=shared_dim,
            device=device
        )
        
        # Text encoder (CLIP)
        self.text_encoder = None  # Lazy initialization
        
        # Trained alignment model (for proper R-Precision/Matching)
        self.alignment_model = None
        self.alignment_model_loaded = False
        
        print(f"EvaluationWrapper initialized:")
        print(f"  - Motion dim: {motion_dim}")
        print(f"  - Feature dim: {feature_dim}")
        print(f"  - Shared dim: {shared_dim}")
    
    def _ensure_text_encoder(self):
        """Lazy initialization of text encoder."""
        if self.text_encoder is None:
            from transformer.text_encoder import CLIPTextEncoder
            self.text_encoder = CLIPTextEncoder(
                clip_version="ViT-B/32",
                device=self.device,
                freeze=True
            )
    
    def load_alignment_model(self, path: str, rvq_vae=None):
        """
        Load a trained text-motion alignment model.
        
        This enables meaningful R-Precision and Matching Score metrics.
        Train the model using: python transformer/train_text_motion_align.py
        
        Args:
            path: Path to trained alignment model checkpoint
            rvq_vae: Optional pre-loaded RVQ-VAE model. If None, will load from config.
        """
        from transformer.train_text_motion_align import TextMotionAlignmentModel
        from quantization.encoder_rvq_vae import load_rvq_vae
        
        checkpoint = torch.load(path, map_location=self.device)
        config = checkpoint['config']
        
        # Check if this is the new RVQ-VAE-based model or old model
        if 'vq_path' in config or 'rvq_latent_dim' in config:
            # New model: requires RVQ-VAE
            if rvq_vae is None:
                # Load RVQ-VAE from config path
                vq_path = config.get('vq_path', 'models/rvq_vae_best.pth')
                print(f"Loading RVQ-VAE for alignment model from {vq_path}...")
                rvq_vae, _ = load_rvq_vae(vq_path, self.device)
            
            self.alignment_model = TextMotionAlignmentModel(
                rvq_vae=rvq_vae,
                hidden_dim=config.get('hidden_dim', 1024),
                bottleneck_dim=config.get('bottleneck_dim', 512),
                shared_dim=config.get('shared_dim', 512),
                dropout=config.get('dropout', 0.1),
                margin=config.get('margin', 3.0),
                temperature=config.get('temperature', 0.07),
                learnable_temp=False,  # Always fixed for evaluation
                loss_type=config.get('loss_type', 'infonce'),
                freeze_rvq=True,
                device=self.device
            )
            
            motion_dim = config.get('motion_dim', rvq_vae.input_dim)
        else:
            # Legacy model: old interface with motion_dim
            # The old model architecture is no longer supported - user needs to retrain
            print("\n" + "="*60)
            print("⚠️  WARNING: Old alignment model format detected!")
            print("="*60)
            print("The alignment model was trained with an older version that")
            print("created a separate motion encoder from scratch.")
            print("")
            print("The new version uses the pre-trained RVQ-VAE encoder, which")
            print("provides much better text-motion alignment.")
            print("")
            print("Please retrain the alignment model:")
            print("  python transformer/train_text_motion_align.py \\")
            print("      --motion_dir data/motion-s_feats \\")
            print("      --metadata_dir dataset \\")
            print("      --vq_path models/rvq_vae_best.pth \\")
            print("      --text_source both \\")
            print("      --epochs 100")
            print("="*60 + "\n")
            
            # Don't crash - just skip loading and fall back to random projections
            self.alignment_model_loaded = False
            return
        
        self.alignment_model.load_state_dict(checkpoint['model_state_dict'])
        self.alignment_model.eval()
        self.alignment_model_loaded = True
        
        # Update shared_dim to match loaded model
        self.shared_dim = config.get('shared_dim', 256)
        
        print(f"✓ Loaded alignment model from {path}")
        print(f"  - Motion dim: {motion_dim}")
        print(f"  - Hidden dim: {config.get('hidden_dim', 1024)}")
        print(f"  - Bottleneck dim: {config.get('bottleneck_dim', 512)}")
        print(f"  - Shared dim: {self.shared_dim}")
        print(f"  - Dropout: {config.get('dropout', 0.1)}")
        print(f"  - Loss type: {config.get('loss_type', 'infonce')}")
        print(f"  - Temperature: {config.get('temperature', 0.07)}")
        if 'val_acc' in checkpoint:
            print(f"  - Validation accuracy: {checkpoint['val_acc']:.2%}")
        if 'text_source' in config:
            print(f"  - Text source: {config['text_source']}")
    
    @torch.no_grad()
    def get_co_embeddings(
        self,
        texts: List[str],
        motion: torch.Tensor,
        lengths: torch.Tensor = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get co-embeddings for text and motion (MoMask-compatible interface).
        
        Uses trained alignment model if loaded, otherwise uses random projections.
        
        Args:
            texts: List of B text strings
            motion: (B, T, D) motion sequences
            lengths: (B,) motion lengths
            
        Returns:
            text_embeddings: (B, shared_dim)
            motion_embeddings: (B, shared_dim)
        """
        if self.alignment_model_loaded:
            # Use trained alignment model
            text_emb, motion_emb = self.alignment_model.get_co_embeddings(
                texts, motion, lengths
            )
            return text_emb, motion_emb
        else:
            # Fall back to untrained projections (warning: meaningless for R-Precision)
            self._ensure_text_encoder()
            
            # Encode text via CLIP
            text_features = []
            batch_size = 64
            for i in range(0, len(texts), batch_size):
                batch = texts[i:i+batch_size]
                features = self.text_encoder.encode_text(batch)
                text_features.append(features)
            text_features = torch.cat(text_features, dim=0)
            
            # Encode motion
            motion_features = self.motion_encoder(motion, lengths)
            
            # Project to shared space
            text_emb = self.text_motion_encoder.encode_text(text_features)
            motion_emb = self.text_motion_encoder.encode_motion(motion_features)
            
            return text_emb, motion_emb
    
    @torch.no_grad()
    def encode_texts(self, texts: List[str], batch_size: int = 64) -> np.ndarray:
        """
        Encode texts using CLIP.
        
        Args:
            texts: List of text strings
            batch_size: Batch size for encoding
        
        Returns:
            text_features: (N, 512) CLIP embeddings
        """
        self._ensure_text_encoder()
        
        all_features = []
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i+batch_size]
            features = self.text_encoder.encode_text(batch_texts)
            all_features.append(features.cpu().numpy())
        
        return np.concatenate(all_features, axis=0)
    
    @torch.no_grad()
    def extract_motion_features(
        self,
        motions: np.ndarray,
        lengths: Optional[np.ndarray] = None,
        batch_size: int = 64
    ) -> np.ndarray:
        """
        Extract motion features for FID and Diversity.
        
        Args:
            motions: (N, T, D) motion sequences
            lengths: (N,) sequence lengths
            batch_size: Batch size for processing
        
        Returns:
            features: (N, feature_dim) feature vectors
        """
        return self.motion_encoder.extract_features(motions, lengths, batch_size)
    
    def compute_fid(
        self,
        generated_features: np.ndarray,
        real_features: np.ndarray
    ) -> float:
        """
        Compute FID between generated and real motion features.
        
        Args:
            generated_features: (N, D) generated motion features
            real_features: (M, D) real motion features
        
        Returns:
            FID score (Lower ↓ better)
        """
        gen_mu, gen_cov = calculate_activation_statistics(generated_features)
        real_mu, real_cov = calculate_activation_statistics(real_features)
        
        fid = calculate_frechet_distance(real_mu, real_cov, gen_mu, gen_cov)
        return float(fid)
    
    def compute_diversity(
        self,
        features: np.ndarray,
        diversity_times: Optional[int] = None
    ) -> float:
        """
        Compute diversity metric.
        
        Args:
            features: (N, D) motion features
            diversity_times: Number of random pairs
        
        Returns:
            Diversity score (Higher ↑ better)
        """
        if diversity_times is None:
            diversity_times = self.diversity_times
        
        # Ensure we have enough samples
        if features.shape[0] <= diversity_times:
            diversity_times = max(features.shape[0] // 2, 10)
        
        return calculate_diversity(features, diversity_times)
    
    def compute_r_precision(
        self,
        motion_features: np.ndarray,
        text_features: np.ndarray,
        top_k: int = 3,
        batch_size: int = 32
    ) -> Tuple[float, float, float]:
        """
        Compute R-Precision metrics using batch-wise evaluation (MoMask standard).
        
        For each batch of 32 samples, we check if the correct motion is in the
        top-k matches for each text. This gives comparable results to MoMask paper.
        
        Random chance baseline: Top-1 ≈ 3.1% (1/32), Top-3 ≈ 9.4% (3/32)
        
        Args:
            motion_features: (N, D) motion features in shared space
            text_features: (N, D) text features in shared space
            top_k: Maximum k for R-Precision
            batch_size: Batch size for evaluation (default 32, MoMask standard)
        
        Returns:
            Tuple of (top1, top2, top3) precision scores (Higher ↑ better)
        """
        num_samples = motion_features.shape[0]
        
        if num_samples == 0:
            return 0.0, 0.0, 0.0
        
        # Shuffle indices for random batching
        indices = np.arange(num_samples)
        np.random.shuffle(indices)
        
        # Accumulate results across batches
        total_top1 = 0
        total_top2 = 0
        total_top3 = 0
        total_count = 0
        
        # Process in batches of 32 (MoMask standard)
        for i in range(0, num_samples - batch_size + 1, batch_size):
            batch_idx = indices[i:i + batch_size]
            
            batch_text = text_features[batch_idx]
            batch_motion = motion_features[batch_idx]
            
            # Compute R-Precision for this batch
            r_precision = calculate_R_precision(
                batch_text, batch_motion, 
                top_k=top_k, sum_all=True
            )
            
            total_top1 += r_precision[0] if top_k >= 1 else 0
            total_top2 += r_precision[1] if top_k >= 2 else 0
            total_top3 += r_precision[2] if top_k >= 3 else 0
            total_count += batch_size
        
        # Compute averages
        if total_count == 0:
            return 0.0, 0.0, 0.0
        
        top1 = float(total_top1 / total_count)
        top2 = float(total_top2 / total_count)
        top3 = float(total_top3 / total_count)
        
        return top1, top2, top3
    
    def compute_matching_score(
        self,
        motion_features: np.ndarray,
        text_features: np.ndarray
    ) -> float:
        """
        Compute matching score using trace of distance matrix (MoMask-compatible).
        
        Args:
            motion_features: (N, D) motion features in shared space
            text_features: (N, D) text features in shared space
        
        Returns:
            Matching score (Lower ↓ better)
        """
        # MoMask approach: trace of distance matrix, then divide by N
        dist_matrix = euclidean_distance_matrix(text_features, motion_features)
        matching_score = np.trace(dist_matrix) / motion_features.shape[0]
        return float(matching_score)
    
    def compute_multimodality(
        self,
        features_per_text: np.ndarray,
        multimodality_times: Optional[int] = None
    ) -> float:
        """
        Compute multimodality metric.
        
        Args:
            features_per_text: (num_texts, num_samples_per_text, D) features
            multimodality_times: Number of random pairs per text
        
        Returns:
            Multimodality score (Higher ↑ better)
        """
        if multimodality_times is None:
            multimodality_times = self.multimodality_times
        
        # Ensure we have enough samples per text
        if features_per_text.shape[1] <= multimodality_times:
            multimodality_times = max(features_per_text.shape[1] // 2, 2)
        
        return calculate_multimodality(features_per_text, multimodality_times)
    
    @torch.no_grad()
    def evaluate(
        self,
        generated_motions: np.ndarray,
        real_motions: np.ndarray,
        texts: List[str],
        gen_lengths: Optional[np.ndarray] = None,
        real_lengths: Optional[np.ndarray] = None,
        compute_multimodality: bool = False,
        motions_per_text: Optional[int] = None,
        batch_size: int = 64
    ) -> EvaluationMetrics:
        """
        Compute all evaluation metrics.
        
        Args:
            generated_motions: (N, T, D) generated motion sequences
            real_motions: (M, T, D) real motion sequences
            texts: List of N text prompts
            gen_lengths: (N,) generated motion lengths
            real_lengths: (M,) real motion lengths
            compute_multimodality: Whether to compute multimodality
            motions_per_text: Number of motions per text (for multimodality)
            batch_size: Batch size for feature extraction
        
        Returns:
            EvaluationMetrics object with all computed metrics
        """
        metrics = EvaluationMetrics()
        
        # 1. Extract motion features (for FID and Diversity)
        print("  Extracting generated motion features...")
        gen_features = self.extract_motion_features(
            generated_motions, gen_lengths, batch_size
        )
        
        print("  Extracting real motion features...")
        real_features = self.extract_motion_features(
            real_motions, real_lengths, batch_size
        )
        
        # 2. Compute FID
        print("  Computing FID...")
        metrics.fid = self.compute_fid(gen_features, real_features)
        
        # 3. Compute Diversity
        print("  Computing Diversity...")
        metrics.diversity = self.compute_diversity(gen_features)
        
        # 4. Compute R-Precision and Matching Score
        # Use trained alignment model if available (CRITICAL for meaningful metrics!)
        if self.alignment_model_loaded:
            print("  Computing R-Precision & Matching Score using TRAINED alignment model...")
            
            # Process in batches to avoid OOM
            all_text_embeddings = []
            all_motion_embeddings = []
            
            for i in range(0, len(texts), batch_size):
                batch_texts = texts[i:i+batch_size]
                batch_motions = torch.from_numpy(generated_motions[i:i+batch_size]).float().to(self.device)
                batch_lengths = None
                if gen_lengths is not None:
                    batch_lengths = torch.from_numpy(gen_lengths[i:i+batch_size]).long().to(self.device)
                
                # Get embeddings from trained alignment model
                text_emb, motion_emb = self.alignment_model.get_co_embeddings(
                    batch_texts, batch_motions, batch_lengths
                )
                
                all_text_embeddings.append(text_emb.cpu().numpy())
                all_motion_embeddings.append(motion_emb.cpu().numpy())
            
            text_shared = np.concatenate(all_text_embeddings, axis=0)
            motion_shared = np.concatenate(all_motion_embeddings, axis=0)
            
        else:
            # Fall back to untrained projections (WARNING: metrics will be meaningless!)
            print("  WARNING: No alignment model loaded! R-Precision & Matching Score will be MEANINGLESS.")
            print("  Train an alignment model: python transformer/train_text_motion_align.py")
            print("  Then load it: evaluator.load_alignment_model('path/to/model.pth')")
            
            # Encode texts via CLIP
            print("  Encoding texts...")
            text_features = self.encode_texts(texts, batch_size)
            
            # Project to shared space using untrained encoder
            print("  Projecting to shared space (UNTRAINED)...")
            gen_features_torch = torch.from_numpy(gen_features).float().to(self.device)
            text_features_torch = torch.from_numpy(text_features).float().to(self.device)
            
            motion_shared = self.text_motion_encoder.encode_motion(gen_features_torch).cpu().numpy()
            text_shared = self.text_motion_encoder.encode_text(text_features_torch).cpu().numpy()
        
        # 5. Compute R-Precision
        print("  Computing R-Precision...")
        top1, top2, top3 = self.compute_r_precision(motion_shared, text_shared)
        metrics.r_precision_top1 = top1
        metrics.r_precision_top2 = top2
        metrics.r_precision_top3 = top3
        
        # 6. Compute Matching Score
        print("  Computing Matching Score...")
        metrics.matching_score = self.compute_matching_score(motion_shared, text_shared)
        
        # 7. Compute Multimodality (if requested)
        if compute_multimodality and motions_per_text is not None and motions_per_text > 1:
            print("  Computing Multimodality...")
            num_texts = len(texts) // motions_per_text
            features_per_text = gen_features[:num_texts * motions_per_text].reshape(
                num_texts, motions_per_text, -1
            )
            metrics.multimodality = self.compute_multimodality(features_per_text)
        
        return metrics
    
    def evaluate_model(
        self,
        model: nn.Module,
        vq_model: nn.Module,
        dataloader,
        mean: np.ndarray,
        std: np.ndarray,
        num_samples: int = 1000,
        timesteps: int = 10,
        cond_scale: float = 4.0,
        temperature: float = 1.0,
        device: str = 'cuda',
        residual_model: Optional[nn.Module] = None
    ) -> EvaluationMetrics:
        """
        Evaluate a generation model using the dataloader.
        
        Args:
            model: MaskTransformer model
            vq_model: RVQ-VAE model for decoding
            dataloader: DataLoader with (texts, tokens, lengths)
            mean: Normalization mean
            std: Normalization std
            num_samples: Number of samples to generate
            timesteps: Number of demasking steps
            cond_scale: Classifier-free guidance scale
            temperature: Sampling temperature
            device: Device to run on
            residual_model: Optional ResidualTransformer for hierarchical generation
        
        Returns:
            EvaluationMetrics object
        """
        model.eval()
        vq_model.eval()
        if residual_model is not None:
            residual_model.eval()
        
        generated_motions = []
        real_motions = []
        all_texts = []
        gen_lengths = []
        real_lengths = []
        
        samples_collected = 0
        
        print(f"Generating {num_samples} samples for evaluation...")
        
        for batch_idx, (texts, tokens, lengths) in enumerate(tqdm(dataloader, desc="Generating")):
            if samples_collected >= num_samples:
                break
            
            tokens = tokens.to(device)
            lengths = lengths.to(device)
            
            batch_size = len(texts)
            
            # Generate motions
            with torch.no_grad():
                # Generate base layer tokens
                gen_tokens = model.generate(
                    texts=texts,
                    m_lens=lengths,
                    timesteps=timesteps,
                    cond_scale=cond_scale,
                    temperature=temperature
                )
                
                # Generate residual layers if model available
                if residual_model is not None:
                    all_layer_tokens = [gen_tokens]
                    num_quantizers = vq_model.rvq.num_quantizers
                    
                    for layer_idx in range(1, num_quantizers):
                        layer_tokens = residual_model.generate_layer(
                            prev_layer_tokens=all_layer_tokens,
                            layer_idx=layer_idx,
                            texts=texts,
                            m_lens=lengths,
                            vq_model=vq_model,
                            cond_scale=5.0,
                            temperature=1.0
                        )
                        all_layer_tokens.append(layer_tokens)
                    
                    # Decode all layers
                    gen_tokens = torch.clamp(gen_tokens, min=0)
                    all_layer_tokens = [torch.clamp(t, min=0) for t in all_layer_tokens]
                    gen_quantized = vq_model.rvq.quantize_from_tokens(all_layer_tokens)
                else:
                    # Decode only base layer
                    gen_tokens = torch.clamp(gen_tokens, min=0)
                    gen_quantized = vq_model.rvq.quantize_from_tokens([gen_tokens])
                
                gen_motion = vq_model.decoder(gen_quantized)  # (B, D, N)
                gen_motion = gen_motion.permute(0, 2, 1).cpu().numpy()  # (B, N, D)
                
                # Decode ground truth
                if len(tokens.shape) == 3:
                    gt_tokens_list = [tokens[:, i, :] for i in range(tokens.shape[1])]
                else:
                    gt_tokens_list = [tokens]
                
                gt_quantized = vq_model.rvq.quantize_from_tokens(gt_tokens_list)
                gt_motion = vq_model.decoder(gt_quantized)
                gt_motion = gt_motion.permute(0, 2, 1).cpu().numpy()
            
            # Denormalize
            gen_motion = gen_motion * std + mean
            gt_motion = gt_motion * std + mean
            
            # Collect samples
            for i in range(batch_size):
                if samples_collected >= num_samples:
                    break
                
                # Get valid length (in motion frames)
                token_len = lengths[i].item()
                motion_len = token_len * vq_model.downsampling_ratio
                
                generated_motions.append(gen_motion[i, :motion_len])
                real_motions.append(gt_motion[i, :motion_len])
                all_texts.append(texts[i])
                gen_lengths.append(motion_len)
                real_lengths.append(motion_len)
                
                samples_collected += 1
        
        # Pad to same length
        max_len = max(m.shape[0] for m in generated_motions)
        
        gen_padded = np.zeros((len(generated_motions), max_len, self.motion_dim))
        real_padded = np.zeros((len(real_motions), max_len, self.motion_dim))
        
        for i, (gen, real) in enumerate(zip(generated_motions, real_motions)):
            gen_padded[i, :gen.shape[0]] = gen
            real_padded[i, :real.shape[0]] = real
        
        # Evaluate
        print("\nComputing evaluation metrics...")
        metrics = self.evaluate(
            generated_motions=gen_padded,
            real_motions=real_padded,
            texts=all_texts,
            gen_lengths=np.array(gen_lengths),
            real_lengths=np.array(real_lengths),
            compute_multimodality=False
        )
        
        return metrics
    
    def save(self, path: str):
        """Save encoder weights."""
        torch.save({
            'motion_encoder': self.motion_encoder.state_dict(),
            'text_motion_encoder': self.text_motion_encoder.state_dict()
        }, path)
        print(f"Saved evaluation wrapper to {path}")
    
    def load(self, path: str):
        """Load encoder weights."""
        checkpoint = torch.load(path, map_location=self.device)
        self.motion_encoder.load_state_dict(checkpoint['motion_encoder'])
        self.text_motion_encoder.load_state_dict(checkpoint['text_motion_encoder'])
        print(f"Loaded evaluation wrapper from {path}")


def evaluate_with_repetitions(
    evaluator: EvaluationWrapper,
    model: nn.Module,
    vq_model: nn.Module,
    dataloader,
    mean: np.ndarray,
    std: np.ndarray,
    num_repetitions: int = 20,
    num_samples: int = 1000,
    **generation_kwargs
) -> Tuple[EvaluationMetrics, Dict[str, Tuple[float, float]]]:
    """
    Evaluate model with multiple repetitions for statistical confidence.
    
    Args:
        evaluator: EvaluationWrapper instance
        model: MaskTransformer model
        vq_model: RVQ-VAE model
        dataloader: DataLoader
        mean: Normalization mean
        std: Normalization std
        num_repetitions: Number of evaluation repetitions
        num_samples: Number of samples per repetition
        **generation_kwargs: Additional arguments for generation
    
    Returns:
        mean_metrics: EvaluationMetrics with mean values
        confidence_intervals: Dict mapping metric name to (mean, 95% CI)
    """
    all_metrics = []
    
    for rep in range(num_repetitions):
        print(f"\nRepetition {rep + 1}/{num_repetitions}")
        metrics = evaluator.evaluate_model(
            model, vq_model, dataloader, mean, std,
            num_samples=num_samples, **generation_kwargs
        )
        all_metrics.append(metrics.to_dict())
    
    # Compute mean and confidence intervals
    mean_metrics = EvaluationMetrics()
    confidence_intervals = {}
    
    for key in all_metrics[0].keys():
        values = np.array([m[key] for m in all_metrics])
        mean_val = np.mean(values)
        std_val = np.std(values)
        ci = 1.96 * std_val / np.sqrt(num_repetitions)
        
        setattr(mean_metrics, key, mean_val)
        confidence_intervals[key] = (mean_val, ci)
    
    # Print results
    print("\n" + "="*80)
    print("FINAL EVALUATION RESULTS")
    print("="*80)
    print(f"\nFID: {confidence_intervals['fid'][0]:.4f} ± {confidence_intervals['fid'][1]:.4f} ↓")
    print(f"Diversity: {confidence_intervals['diversity'][0]:.4f} ± {confidence_intervals['diversity'][1]:.4f} ↑")
    print(f"R-Precision Top-1: {confidence_intervals['r_precision_top1'][0]:.4f} ± {confidence_intervals['r_precision_top1'][1]:.4f} ↑")
    print(f"R-Precision Top-2: {confidence_intervals['r_precision_top2'][0]:.4f} ± {confidence_intervals['r_precision_top2'][1]:.4f} ↑")
    print(f"R-Precision Top-3: {confidence_intervals['r_precision_top3'][0]:.4f} ± {confidence_intervals['r_precision_top3'][1]:.4f} ↑")
    print(f"Matching Score: {confidence_intervals['matching_score'][0]:.4f} ± {confidence_intervals['matching_score'][1]:.4f} ↓")
    print(f"Multimodality: {confidence_intervals['multimodality'][0]:.4f} ± {confidence_intervals['multimodality'][1]:.4f} ↑")
    print("="*80)
    
    return mean_metrics, confidence_intervals


if __name__ == "__main__":
    # Test the evaluation wrapper
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    print("Testing EvaluationWrapper...")
    
    # Create wrapper
    evaluator = EvaluationWrapper(
        motion_dim=668,
        feature_dim=512,
        shared_dim=256,
        device=device
    )
    
    # Create dummy data
    num_samples = 100
    seq_len = 64
    motion_dim = 668
    
    generated_motions = np.random.randn(num_samples, seq_len, motion_dim).astype(np.float32)
    real_motions = np.random.randn(num_samples, seq_len, motion_dim).astype(np.float32)
    texts = [f"A person performs action {i}" for i in range(num_samples)]
    lengths = np.full(num_samples, seq_len)
    
    # Evaluate
    metrics = evaluator.evaluate(
        generated_motions=generated_motions,
        real_motions=real_motions,
        texts=texts,
        gen_lengths=lengths,
        real_lengths=lengths
    )
    
    print("\nEvaluation Results:")
    print(metrics)
    print("\nMetrics dict:", metrics.to_dict())
