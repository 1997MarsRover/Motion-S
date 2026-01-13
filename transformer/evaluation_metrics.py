#!/usr/bin/env python3
"""
Evaluation Metrics for Motion Generation.

Implements FID, R-Precision, Diversity, Matching Score, and Multimodality metrics
based on MoMask evaluation approach.
"""

import os
import numpy as np
from scipy import linalg
from typing import List, Tuple, Optional
import torch
import torch.nn.functional as F


def calculate_activation_statistics(activations: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Calculate mean and covariance of activations.
    
    Args:
        activations: (num_samples, dim_feat) array of feature vectors
    
    Returns:
        mu: (dim_feat,) mean vector
        sigma: (dim_feat, dim_feat) covariance matrix
    """
    mu = np.mean(activations, axis=0)
    cov = np.cov(activations, rowvar=False)
    return mu, cov


def calculate_frechet_distance(mu1: np.ndarray, sigma1: np.ndarray, 
                               mu2: np.ndarray, sigma2: np.ndarray, 
                               eps: float = 1e-6) -> float:
    """
    Numpy implementation of the Frechet Distance (FID).
    
    The Frechet distance between two multivariate Gaussians X_1 ~ N(mu_1, C_1)
    and X_2 ~ N(mu_2, C_2) is:
        d^2 = ||mu_1 - mu_2||^2 + Tr(C_1 + C_2 - 2*sqrt(C_1*C_2))
    
    Args:
        mu1: Mean of first distribution
        sigma1: Covariance of first distribution
        mu2: Mean of second distribution
        sigma2: Covariance of second distribution
        eps: Small value for numerical stability
    
    Returns:
        FID score (lower is better)
    """
    mu1 = np.atleast_1d(mu1)
    mu2 = np.atleast_1d(mu2)
    
    sigma1 = np.atleast_2d(sigma1)
    sigma2 = np.atleast_2d(sigma2)
    
    assert mu1.shape == mu2.shape, \
        'Training and test mean vectors have different lengths'
    assert sigma1.shape == sigma2.shape, \
        'Training and test covariances have different dimensions'
    
    diff = mu1 - mu2
    
    # Product might be almost singular
    covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
    if not np.isfinite(covmean).all():
        msg = ('fid calculation produces singular product; '
               'adding %s to diagonal of cov estimates') % eps
        print(msg)
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))
    
    # Numerical error might give slight imaginary component
    if np.iscomplexobj(covmean):
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            m = np.max(np.abs(covmean.imag))
            raise ValueError('Imaginary component {}'.format(m))
        covmean = covmean.real
    
    tr_covmean = np.trace(covmean)
    
    return (diff.dot(diff) + np.trace(sigma1) +
            np.trace(sigma2) - 2 * tr_covmean)


def euclidean_distance_matrix(matrix1: np.ndarray, matrix2: np.ndarray) -> np.ndarray:
    """
    Compute pairwise Euclidean distances between two matrices.
    
    Args:
        matrix1: (N1, D) array
        matrix2: (N2, D) array
    
    Returns:
        dist: (N1, N2) distance matrix
    """
    assert matrix1.shape[1] == matrix2.shape[1]
    d1 = -2 * np.dot(matrix1, matrix2.T)    # shape (N1, N2)
    d2 = np.sum(np.square(matrix1), axis=1, keepdims=True)    # shape (N1, 1)
    d3 = np.sum(np.square(matrix2), axis=1)     # shape (N2,)
    dists = np.sqrt(d1 + d2 + d3)  # broadcasting
    return dists


def calculate_top_k(mat: np.ndarray, top_k: int) -> np.ndarray:
    """
    Calculate top-k accuracy matrix.
    
    Args:
        mat: (N, N) distance matrix (sorted indices)
        top_k: Number of top matches to consider
    
    Returns:
        top_k_mat: (N, top_k) boolean matrix
    """
    size = mat.shape[0]
    gt_mat = np.expand_dims(np.arange(size), 1).repeat(size, 1)
    bool_mat = (mat == gt_mat)
    correct_vec = False
    top_k_list = []
    for i in range(top_k):
        correct_vec = (correct_vec | bool_mat[:, i])
        top_k_list.append(correct_vec[:, None])
    top_k_mat = np.concatenate(top_k_list, axis=1)
    return top_k_mat


def calculate_R_precision(embedding1: np.ndarray, embedding2: np.ndarray, 
                          top_k: int = 3, sum_all: bool = False) -> np.ndarray:
    """
    Calculate R-Precision (Retrieval Precision).
    
    For each embedding in embedding1, find top-k nearest neighbors in embedding2.
    Check if the corresponding index is in top-k.
    
    Args:
        embedding1: (N, D) text embeddings
        embedding2: (N, D) motion embeddings
        top_k: Number of top matches to consider
        sum_all: If True, return sum across all samples; else return per-sample
    
    Returns:
        R-precision scores: (N, top_k) if sum_all=False, else (top_k,)
    """
    dist_mat = euclidean_distance_matrix(embedding1, embedding2)
    argmax = np.argsort(dist_mat, axis=1)
    top_k_mat = calculate_top_k(argmax, top_k)
    if sum_all:
        return top_k_mat.sum(axis=0)
    else:
        return top_k_mat


def calculate_matching_score(embedding1: np.ndarray, embedding2: np.ndarray, 
                            sum_all: bool = False) -> float:
    """
    Calculate matching score using trace of distance matrix (MoMask-compatible).
    
    This computes the trace of the distance matrix, which is the sum of
    distances between paired (text[i], motion[i]) embeddings.
    
    Args:
        embedding1: (N, D) text embeddings
        embedding2: (N, D) motion embeddings
        sum_all: If True, return sum (for batch accumulation); else return mean
    
    Returns:
        Matching score (lower is better)
    """
    assert len(embedding1.shape) == 2
    assert embedding1.shape[0] == embedding2.shape[0]
    assert embedding1.shape[1] == embedding2.shape[1]
    
    # MoMask approach: trace of distance matrix = sum of diagonal elements
    # The diagonal contains distances between matched pairs
    dist_matrix = euclidean_distance_matrix(embedding1, embedding2)
    matching_score = np.trace(dist_matrix)  # Sum of diagonal elements
    
    if sum_all:
        return matching_score
    else:
        return matching_score / embedding1.shape[0]


def calculate_diversity(activation: np.ndarray, diversity_times: int = 300) -> float:
    """
    Calculate diversity metric (average pairwise distance).
    
    Args:
        activation: (num_samples, dim_feat) feature vectors
        diversity_times: Number of random pairs to sample
    
    Returns:
        Diversity score (higher is better)
    """
    assert len(activation.shape) == 2
    
    num_samples = activation.shape[0]
    
    # Handle edge case: adjust diversity_times if not enough samples (MoMask approach)
    if num_samples <= diversity_times:
        diversity_times = max(num_samples // 2, 10)
    
    first_indices = np.random.choice(num_samples, diversity_times, replace=False)
    second_indices = np.random.choice(num_samples, diversity_times, replace=False)
    dist = linalg.norm(activation[first_indices] - activation[second_indices], axis=1)
    return dist.mean()


def calculate_multimodality(activation: np.ndarray, multimodality_times: int = 10) -> float:
    """
    Calculate multimodality metric (diversity within same text prompt).
    
    Args:
        activation: (num_texts, num_samples_per_text, dim_feat) feature vectors
        multimodality_times: Number of random pairs to sample per text
    
    Returns:
        Multimodality score (higher is better)
    """
    assert len(activation.shape) == 3
    
    num_per_sent = activation.shape[1]
    
    # Handle edge case: adjust if not enough samples per text
    if num_per_sent <= multimodality_times:
        multimodality_times = max(num_per_sent // 2, 2)
    
    first_dices = np.random.choice(num_per_sent, multimodality_times, replace=False)
    second_dices = np.random.choice(num_per_sent, multimodality_times, replace=False)
    dist = linalg.norm(activation[:, first_dices] - activation[:, second_dices], axis=2)
    return dist.mean()


class MotionFeatureExtractor:
    """
    Simple motion feature extractor for evaluation metrics.
    
    Uses a simple MLP to extract features from motion sequences.
    Can be replaced with a more sophisticated model later.
    """
    
    def __init__(self, input_dim: int, feature_dim: int = 512, device: str = 'cuda'):
        """
        Args:
            input_dim: Motion feature dimension (e.g., 668)
            feature_dim: Output feature dimension (default 512)
            device: Device to run on
        """
        self.device = device
        self.feature_dim = feature_dim
        
        # Simple feature extractor: average pooling + MLP
        self.extractor = torch.nn.Sequential(
            torch.nn.Linear(input_dim, feature_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(feature_dim, feature_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(feature_dim, feature_dim)
        ).to(device)
        
        # Initialize weights
        for m in self.extractor.modules():
            if isinstance(m, torch.nn.Linear):
                torch.nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    torch.nn.init.zeros_(m.bias)
    
    def extract_features(self, motions: np.ndarray, lengths: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Extract features from motion sequences.
        
        Args:
            motions: (N, T, D) motion sequences or (N, D) single frames
            lengths: (N,) sequence lengths (optional, for variable-length sequences)
        
        Returns:
            features: (N, feature_dim) feature vectors
        """
        if len(motions.shape) == 2:
            # Single frames: (N, D)
            motions_tensor = torch.from_numpy(motions).float().to(self.device)
            features = self.extractor(motions_tensor)
        else:
            # Sequences: (N, T, D)
            N, T, D = motions.shape
            motions_tensor = torch.from_numpy(motions).float().to(self.device)
            
            # Average pool over time dimension
            if lengths is not None:
                # Mask out padding
                lengths_tensor = torch.from_numpy(lengths).long().to(self.device)
                mask = torch.arange(T, device=self.device).unsqueeze(0) < lengths_tensor.unsqueeze(1)
                motions_tensor = motions_tensor * mask.unsqueeze(-1).float()
                pooled = motions_tensor.sum(dim=1) / lengths_tensor.unsqueeze(-1).float()
            else:
                pooled = motions_tensor.mean(dim=1)
            
            features = self.extractor(pooled)
        
        return features.cpu().numpy()
    
    def load_pretrained(self, path: str):
        """Load pretrained weights (if available)."""
        if path and os.path.exists(path):
            self.extractor.load_state_dict(torch.load(path, map_location=self.device))
            print(f"Loaded pretrained feature extractor from {path}")


def compute_fid(generated_motions: List[np.ndarray], 
                real_motions: List[np.ndarray],
                feature_extractor: MotionFeatureExtractor,
                lengths_gen: Optional[List[int]] = None,
                lengths_real: Optional[List[int]] = None) -> float:
    """
    Compute FID score between generated and real motions.
    
    Args:
        generated_motions: List of (T, D) generated motion sequences
        real_motions: List of (T, D) real motion sequences
        feature_extractor: MotionFeatureExtractor instance
        lengths_gen: List of sequence lengths for generated motions
        lengths_real: List of sequence lengths for real motions
    
    Returns:
        FID score (lower is better)
    """
    # Extract features
    gen_features = feature_extractor.extract_features(
        np.array(generated_motions), 
        np.array(lengths_gen) if lengths_gen else None
    )
    real_features = feature_extractor.extract_features(
        np.array(real_motions),
        np.array(lengths_real) if lengths_real else None
    )
    
    # Compute statistics
    gen_mu, gen_cov = calculate_activation_statistics(gen_features)
    real_mu, real_cov = calculate_activation_statistics(real_features)
    
    # Compute FID
    fid = calculate_frechet_distance(real_mu, real_cov, gen_mu, gen_cov)
    
    return fid


def compute_diversity_metric(generated_motions: List[np.ndarray],
                             feature_extractor: MotionFeatureExtractor,
                             lengths: Optional[List[int]] = None,
                             diversity_times: int = 300) -> float:
    """
    Compute diversity metric for generated motions.
    
    Args:
        generated_motions: List of (T, D) generated motion sequences
        feature_extractor: MotionFeatureExtractor instance
        lengths: List of sequence lengths
        diversity_times: Number of random pairs to sample
    
    Returns:
        Diversity score (higher is better)
    """
    features = feature_extractor.extract_features(
        np.array(generated_motions),
        np.array(lengths) if lengths else None
    )
    
    return calculate_diversity(features, diversity_times)


def compute_r_precision_metric(generated_motions: List[np.ndarray],
                               texts: List[str],
                               text_embeddings: np.ndarray,
                               feature_extractor: MotionFeatureExtractor,
                               lengths: Optional[List[int]] = None,
                               top_k: int = 3,
                               motion_embeddings: Optional[np.ndarray] = None) -> Tuple[float, float, float]:
    """
    Compute R-Precision (Top-1, Top-2, Top-3).
    
    Args:
        generated_motions: List of (T, D) generated motion sequences
        texts: List of text prompts
        text_embeddings: (N, D) text embeddings (from CLIP or similar)
        feature_extractor: MotionFeatureExtractor instance
        lengths: List of sequence lengths
        top_k: Maximum k for R-Precision
        motion_embeddings: (N, D) pre-computed motion embeddings (optional, will be computed if not provided)
    
    Returns:
        Tuple of (top1, top2, top3) precision scores
    """
    # Extract features from generated motions
    gen_features = feature_extractor.extract_features(
        np.array(generated_motions),
        np.array(lengths) if lengths else None
    )
    
    # Compute R-Precision
    r_precision = calculate_R_precision(text_embeddings, gen_features, top_k=top_k, sum_all=True)
    
    # Normalize by number of samples
    num_samples = len(generated_motions)
    top1 = r_precision[0] / num_samples if top_k >= 1 else 0.0
    top2 = r_precision[1] / num_samples if top_k >= 2 else 0.0
    top3 = r_precision[2] / num_samples if top_k >= 3 else 0.0
    
    return top1, top2, top3


def compute_matching_score_metric(generated_motions: List[np.ndarray],
                                 texts: List[str],
                                 text_embeddings: np.ndarray,
                                 feature_extractor: MotionFeatureExtractor,
                                 lengths: Optional[List[int]] = None) -> float:
    """
    Compute matching score between text and generated motions.
    
    Args:
        generated_motions: List of (T, D) generated motion sequences
        texts: List of text prompts
        text_embeddings: (N, D) text embeddings
        feature_extractor: MotionFeatureExtractor instance
        lengths: List of sequence lengths
    
    Returns:
        Matching score (lower is better)
    """
    # Extract features from generated motions
    gen_features = feature_extractor.extract_features(
        np.array(generated_motions),
        np.array(lengths) if lengths else None
    )
    
    # Compute matching score
    matching = calculate_matching_score(text_embeddings, gen_features, sum_all=False)
    
    return matching


def compute_multimodality_metric(generated_motions_per_text: List[List[np.ndarray]],
                                feature_extractor: MotionFeatureExtractor,
                                lengths_per_text: Optional[List[List[int]]] = None,
                                multimodality_times: int = 10) -> float:
    """
    Compute multimodality metric (diversity within same text prompt).
    
    Args:
        generated_motions_per_text: List of lists, where each inner list contains
            multiple motions generated from the same text
        feature_extractor: MotionFeatureExtractor instance
        lengths_per_text: List of lists of sequence lengths
        multimodality_times: Number of random pairs to sample per text
    
    Returns:
        Multimodality score (higher is better)
    """
    # Extract features for all motions
    all_features = []
    for i, motions in enumerate(generated_motions_per_text):
        lengths = lengths_per_text[i] if lengths_per_text else None
        features = feature_extractor.extract_features(
            np.array(motions),
            np.array(lengths) if lengths else None
        )
        all_features.append(features)
    
    # Stack: (num_texts, num_samples_per_text, feature_dim)
    all_features = np.stack(all_features, axis=0)
    
    # Compute multimodality
    multimodality = calculate_multimodality(all_features, multimodality_times)
    
    return multimodality

