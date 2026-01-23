#!/usr/bin/env python3
"""
Evaluation Metrics for Motion Generation.

Implements FID, R-Precision, Diversity, Matching Score, and Multimodality metrics
based on MoMask evaluation approach.

ROBUST VERSION: Handles edge cases for Kaggle competition submissions:
- Singular/near-singular covariance matrices
- Empty arrays
- Division by zero
- Negative values under sqrt
- Too few samples for diversity/multimodality
"""

import os
import warnings
import numpy as np
from scipy import linalg
from typing import List, Tuple, Optional, Union
import torch
import torch.nn.functional as F


# =============================================================================
# Constants
# =============================================================================
EPS = 1e-6  # Global epsilon for numerical stability
MIN_SAMPLES_FOR_COV = 2  # Minimum samples needed for covariance


# =============================================================================
# Utility Functions
# =============================================================================

def _safe_check_array(arr: np.ndarray, name: str = "array") -> bool:
    """
    Check if array is valid for computation.
    
    Returns:
        True if array is valid, False otherwise
    """
    if arr is None:
        warnings.warn(f"{name} is None")
        return False
    if arr.size == 0:
        warnings.warn(f"{name} is empty")
        return False
    if not np.isfinite(arr).all():
        warnings.warn(f"{name} contains NaN or Inf values")
        return False
    return True


def _ensure_2d(arr: np.ndarray) -> np.ndarray:
    """Ensure array is 2D."""
    if arr.ndim == 1:
        return arr.reshape(1, -1)
    return arr


# =============================================================================
# Core Metric Functions (Robust Versions)
# =============================================================================

def calculate_activation_statistics(
    activations: np.ndarray,
    eps: float = EPS
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Calculate mean and covariance of activations with robust handling.
    
    Args:
        activations: (num_samples, dim_feat) array of feature vectors
        eps: Small value for regularization
    
    Returns:
        mu: (dim_feat,) mean vector
        sigma: (dim_feat, dim_feat) covariance matrix
    """
    activations = _ensure_2d(activations)
    
    if not _safe_check_array(activations, "activations"):
        # Return zeros with proper shape
        dim = activations.shape[1] if activations.ndim > 1 else 1
        return np.zeros(dim), np.eye(dim) * eps
    
    num_samples, dim_feat = activations.shape
    
    # Compute mean
    mu = np.mean(activations, axis=0)
    
    # Handle edge cases for covariance
    if num_samples < MIN_SAMPLES_FOR_COV:
        # Can't compute meaningful covariance with < 2 samples
        # Return identity matrix scaled by variance estimate
        warnings.warn(f"Only {num_samples} sample(s) for covariance. Using regularized identity.")
        sigma = np.eye(dim_feat) * eps
    else:
        # Compute covariance with bias correction
        sigma = np.cov(activations, rowvar=False)
        
        # Handle 1D case (scalar covariance)
        if sigma.ndim == 0:
            sigma = np.array([[sigma]])
        
        # Add regularization to diagonal for numerical stability
        sigma = sigma + np.eye(dim_feat) * eps
    
    return mu, sigma


def calculate_frechet_distance(
    mu1: np.ndarray, 
    sigma1: np.ndarray, 
    mu2: np.ndarray, 
    sigma2: np.ndarray, 
    eps: float = EPS
) -> float:
    """
    Robust Frechet Distance (FID) implementation.
    
    Uses Tikhonov regularization to handle singular/near-singular matrices.
    
    Args:
        mu1: Mean of first distribution
        sigma1: Covariance of first distribution
        mu2: Mean of second distribution
        sigma2: Covariance of second distribution
        eps: Small value for numerical stability (Tikhonov regularization)
    
    Returns:
        FID score (lower is better), or float('inf') on failure
    """
    try:
        mu1 = np.atleast_1d(mu1).astype(np.float64)
        mu2 = np.atleast_1d(mu2).astype(np.float64)
        sigma1 = np.atleast_2d(sigma1).astype(np.float64)
        sigma2 = np.atleast_2d(sigma2).astype(np.float64)
        
        # Validate inputs
        if not (_safe_check_array(mu1, "mu1") and _safe_check_array(mu2, "mu2") and
                _safe_check_array(sigma1, "sigma1") and _safe_check_array(sigma2, "sigma2")):
            return float('inf')
        
        # Check shape compatibility
        if mu1.shape != mu2.shape:
            warnings.warn(f"Mean shape mismatch: {mu1.shape} vs {mu2.shape}")
            return float('inf')
        if sigma1.shape != sigma2.shape:
            warnings.warn(f"Covariance shape mismatch: {sigma1.shape} vs {sigma2.shape}")
            return float('inf')
        
        diff = mu1 - mu2
        
        # ROBUST: Always add regularization (Tikhonov) BEFORE computing sqrt
        # This prevents singular matrix issues proactively
        dim = sigma1.shape[0]
        offset = np.eye(dim) * eps
        sigma1_reg = sigma1 + offset
        sigma2_reg = sigma2 + offset
        
        # Compute matrix square root
        # Using scipy.linalg.sqrtm with disp=False to suppress warnings
        covmean_sq = sigma1_reg.dot(sigma2_reg)
        covmean, info = linalg.sqrtm(covmean_sq, disp=False)
        
        # Check for numerical issues
        if not np.isfinite(covmean).all():
            # Fallback: use larger regularization
            warnings.warn("FID: sqrtm produced non-finite values, increasing regularization")
            offset = np.eye(dim) * (eps * 1000)
            covmean_sq = (sigma1 + offset).dot(sigma2 + offset)
            covmean, _ = linalg.sqrtm(covmean_sq, disp=False)
        
        # Handle imaginary component from numerical errors
        if np.iscomplexobj(covmean):
            # Check if imaginary part is negligible
            imag_max = np.max(np.abs(covmean.imag))
            if imag_max > 1e-2:
                # Significant imaginary component - this is a problem
                # But for competition, we return a large value instead of crashing
                warnings.warn(f"FID: Large imaginary component ({imag_max:.4f}), returning inf")
                return float('inf')
            # Small imaginary part is just numerical noise
            covmean = covmean.real
        
        # Ensure trace is non-negative (can be slightly negative due to numerical errors)
        tr_covmean = np.trace(covmean)
        tr_covmean = max(tr_covmean, 0.0)
        
        # Compute FID
        fid = float(diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * tr_covmean)
        
        # FID should be non-negative
        fid = max(fid, 0.0)
        
        return fid
        
    except Exception as e:
        warnings.warn(f"FID calculation failed: {e}")
        return float('inf')


def euclidean_distance_matrix(
    matrix1: np.ndarray, 
    matrix2: np.ndarray,
    eps: float = EPS
) -> np.ndarray:
    """
    Compute pairwise Euclidean distances with numerical stability.
    
    Args:
        matrix1: (N1, D) array
        matrix2: (N2, D) array
        eps: Small value for numerical stability
    
    Returns:
        dist: (N1, N2) distance matrix
    """
    matrix1 = _ensure_2d(matrix1).astype(np.float64)
    matrix2 = _ensure_2d(matrix2).astype(np.float64)
    
    if matrix1.shape[1] != matrix2.shape[1]:
        raise ValueError(f"Dimension mismatch: {matrix1.shape[1]} vs {matrix2.shape[1]}")
    
    # Compute squared distances using the identity:
    # ||a - b||^2 = ||a||^2 + ||b||^2 - 2*a·b
    d1 = -2 * np.dot(matrix1, matrix2.T)    # shape (N1, N2)
    d2 = np.sum(np.square(matrix1), axis=1, keepdims=True)    # shape (N1, 1)
    d3 = np.sum(np.square(matrix2), axis=1)     # shape (N2,)
    
    squared_dists = d1 + d2 + d3
    
    # ROBUST: Clamp to avoid negative values due to numerical errors
    # This prevents NaN from sqrt of negative numbers
    squared_dists = np.maximum(squared_dists, eps)
    
    dists = np.sqrt(squared_dists)
    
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
    
    if size == 0:
        return np.zeros((0, top_k), dtype=bool)
    
    # Clamp top_k to valid range
    top_k = min(top_k, size)
    
    gt_mat = np.expand_dims(np.arange(size), 1).repeat(size, 1)
    bool_mat = (mat == gt_mat)
    correct_vec = False
    top_k_list = []
    for i in range(top_k):
        correct_vec = (correct_vec | bool_mat[:, i])
        top_k_list.append(correct_vec[:, None])
    top_k_mat = np.concatenate(top_k_list, axis=1)
    return top_k_mat


def calculate_R_precision(
    embedding1: np.ndarray, 
    embedding2: np.ndarray, 
    top_k: int = 3, 
    sum_all: bool = False
) -> np.ndarray:
    """
    Calculate R-Precision (Retrieval Precision) with robust handling.
    
    Args:
        embedding1: (N, D) text embeddings
        embedding2: (N, D) motion embeddings
        top_k: Number of top matches to consider
        sum_all: If True, return sum across all samples; else return per-sample
    
    Returns:
        R-precision scores: (N, top_k) if sum_all=False, else (top_k,)
    """
    embedding1 = _ensure_2d(embedding1)
    embedding2 = _ensure_2d(embedding2)
    
    if embedding1.shape[0] == 0 or embedding2.shape[0] == 0:
        return np.zeros(top_k) if sum_all else np.zeros((0, top_k))
    
    dist_mat = euclidean_distance_matrix(embedding1, embedding2)
    argmax = np.argsort(dist_mat, axis=1)
    top_k_mat = calculate_top_k(argmax, top_k)
    
    if sum_all:
        return top_k_mat.sum(axis=0)
    else:
        return top_k_mat


def calculate_matching_score(
    embedding1: np.ndarray, 
    embedding2: np.ndarray, 
    sum_all: bool = False
) -> float:
    """
    Calculate matching score with robust handling.
    
    Args:
        embedding1: (N, D) text embeddings
        embedding2: (N, D) motion embeddings
        sum_all: If True, return sum; else return mean
    
    Returns:
        Matching score (lower is better)
    """
    embedding1 = _ensure_2d(embedding1)
    embedding2 = _ensure_2d(embedding2)
    
    if embedding1.shape[0] == 0 or embedding2.shape[0] == 0:
        return 0.0
    
    if embedding1.shape[0] != embedding2.shape[0]:
        warnings.warn(f"Embedding count mismatch: {embedding1.shape[0]} vs {embedding2.shape[0]}")
        # Use minimum size
        min_size = min(embedding1.shape[0], embedding2.shape[0])
        embedding1 = embedding1[:min_size]
        embedding2 = embedding2[:min_size]
    
    if embedding1.shape[1] != embedding2.shape[1]:
        warnings.warn(f"Embedding dimension mismatch: {embedding1.shape[1]} vs {embedding2.shape[1]}")
        return float('inf')
    
    # Compute distance matrix and extract diagonal
    dist_matrix = euclidean_distance_matrix(embedding1, embedding2)
    matching_score = np.trace(dist_matrix)
    
    if sum_all:
        return float(matching_score)
    else:
        return float(matching_score / max(embedding1.shape[0], 1))


def calculate_diversity(
    activation: np.ndarray, 
    diversity_times: int = 300,
    seed: Optional[int] = None
) -> float:
    """
    Calculate diversity metric with robust handling.
    
    Args:
        activation: (num_samples, dim_feat) feature vectors
        diversity_times: Number of random pairs to sample
        seed: Random seed for reproducibility
    
    Returns:
        Diversity score (higher is better)
    """
    activation = _ensure_2d(activation)
    
    if not _safe_check_array(activation, "activation"):
        return 0.0
    
    num_samples = activation.shape[0]
    
    # Need at least 2 samples for diversity
    if num_samples < 2:
        warnings.warn(f"Only {num_samples} sample(s) for diversity. Returning 0.")
        return 0.0
    
    # ROBUST: Adjust diversity_times if not enough samples
    # Maximum possible pairs without replacement
    max_pairs = num_samples // 2
    diversity_times = min(diversity_times, max_pairs)
    diversity_times = max(diversity_times, 1)  # At least 1 pair
    
    # Set seed for reproducibility
    if seed is not None:
        np.random.seed(seed)
    
    # ROBUST: If we have exactly diversity_times samples, use replace=True
    # Otherwise, sample without replacement
    if num_samples <= diversity_times * 2:
        # Use all samples with replacement to avoid ValueError
        first_indices = np.random.choice(num_samples, diversity_times, replace=True)
        second_indices = np.random.choice(num_samples, diversity_times, replace=True)
        # Ensure we don't compare same sample
        for i in range(diversity_times):
            while second_indices[i] == first_indices[i]:
                second_indices[i] = np.random.randint(0, num_samples)
    else:
        # Normal case: sample without replacement
        all_indices = np.random.permutation(num_samples)
        first_indices = all_indices[:diversity_times]
        second_indices = all_indices[diversity_times:2*diversity_times]
    
    dist = linalg.norm(activation[first_indices] - activation[second_indices], axis=1)
    
    return float(dist.mean())


def calculate_multimodality(
    activation: np.ndarray, 
    multimodality_times: int = 10,
    seed: Optional[int] = None
) -> float:
    """
    Calculate multimodality metric with robust handling.
    
    Args:
        activation: (num_texts, num_samples_per_text, dim_feat) feature vectors
        multimodality_times: Number of random pairs to sample per text
        seed: Random seed for reproducibility
    
    Returns:
        Multimodality score (higher is better)
    """
    if not _safe_check_array(activation, "activation"):
        return 0.0
    
    if activation.ndim != 3:
        warnings.warn(f"Expected 3D array for multimodality, got {activation.ndim}D")
        return 0.0
    
    num_texts, num_per_sent, dim_feat = activation.shape
    
    # Need at least 2 samples per text for multimodality
    if num_per_sent < 2:
        warnings.warn(f"Only {num_per_sent} sample(s) per text. Returning 0.")
        return 0.0
    
    if num_texts == 0:
        return 0.0
    
    # ROBUST: Adjust multimodality_times
    max_pairs = num_per_sent // 2
    multimodality_times = min(multimodality_times, max_pairs)
    multimodality_times = max(multimodality_times, 1)
    
    # Set seed
    if seed is not None:
        np.random.seed(seed)
    
    # ROBUST: Handle edge cases
    if num_per_sent <= multimodality_times * 2:
        first_dices = np.random.choice(num_per_sent, multimodality_times, replace=True)
        second_dices = np.random.choice(num_per_sent, multimodality_times, replace=True)
        for i in range(multimodality_times):
            while second_dices[i] == first_dices[i]:
                second_dices[i] = np.random.randint(0, num_per_sent)
    else:
        all_indices = np.random.permutation(num_per_sent)
        first_dices = all_indices[:multimodality_times]
        second_dices = all_indices[multimodality_times:2*multimodality_times]
    
    dist = linalg.norm(activation[:, first_dices] - activation[:, second_dices], axis=2)
    
    return float(dist.mean())


# =============================================================================
# Feature Extractor Class
# =============================================================================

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
        self.input_dim = input_dim
        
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
    
    @torch.no_grad()
    def extract_features(
        self, 
        motions: np.ndarray, 
        lengths: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Extract features from motion sequences with robust handling.
        
        Args:
            motions: (N, T, D) motion sequences or (N, D) single frames
            lengths: (N,) sequence lengths (optional)
        
        Returns:
            features: (N, feature_dim) feature vectors
        """
        self.extractor.eval()
        
        # Handle empty input
        if motions is None or motions.size == 0:
            warnings.warn("Empty motion input to feature extractor")
            return np.zeros((0, self.feature_dim), dtype=np.float32)
        
        # Ensure numpy array
        if isinstance(motions, torch.Tensor):
            motions = motions.cpu().numpy()
        
        motions = np.asarray(motions, dtype=np.float32)
        
        # Handle NaN/Inf in input
        if not np.isfinite(motions).all():
            warnings.warn("Motion contains NaN/Inf, replacing with zeros")
            motions = np.nan_to_num(motions, nan=0.0, posinf=0.0, neginf=0.0)
        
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
                lengths = np.asarray(lengths)
                # ROBUST: Ensure lengths are at least 1 to avoid division by zero
                lengths = np.maximum(lengths, 1)
                lengths_tensor = torch.from_numpy(lengths).long().to(self.device)
                
                # Create mask
                mask = torch.arange(T, device=self.device).unsqueeze(0) < lengths_tensor.unsqueeze(1)
                motions_tensor = motions_tensor * mask.unsqueeze(-1).float()
                
                # ROBUST: Clamp lengths to avoid division by zero
                lengths_clamped = lengths_tensor.unsqueeze(-1).float().clamp(min=1.0)
                pooled = motions_tensor.sum(dim=1) / lengths_clamped
            else:
                pooled = motions_tensor.mean(dim=1)
            
            # Handle potential NaN from pooling
            if torch.isnan(pooled).any():
                warnings.warn("NaN detected after pooling, replacing with zeros")
                pooled = torch.nan_to_num(pooled, nan=0.0)
            
            features = self.extractor(pooled)
        
        return features.cpu().numpy()
    
    def load_pretrained(self, path: str):
        """Load pretrained weights (if available)."""
        if path and os.path.exists(path):
            self.extractor.load_state_dict(torch.load(path, map_location=self.device))
            print(f"Loaded pretrained feature extractor from {path}")


# =============================================================================
# High-Level Metric Functions
# =============================================================================

def compute_fid(
    generated_motions: Union[List[np.ndarray], np.ndarray], 
    real_motions: Union[List[np.ndarray], np.ndarray],
    feature_extractor: MotionFeatureExtractor,
    lengths_gen: Optional[Union[List[int], np.ndarray]] = None,
    lengths_real: Optional[Union[List[int], np.ndarray]] = None
) -> float:
    """
    Compute FID score between generated and real motions.
    
    Args:
        generated_motions: List of (T, D) generated motion sequences
        real_motions: List of (T, D) real motion sequences
        feature_extractor: MotionFeatureExtractor instance
        lengths_gen: List of sequence lengths for generated motions
        lengths_real: List of sequence lengths for real motions
    
    Returns:
        FID score (lower is better), or float('inf') on failure
    """
    try:
        # Convert to arrays
        gen_arr = np.array(generated_motions) if isinstance(generated_motions, list) else generated_motions
        real_arr = np.array(real_motions) if isinstance(real_motions, list) else real_motions
        
        # Check for empty inputs
        if gen_arr.size == 0 or real_arr.size == 0:
            warnings.warn("Empty motion arrays for FID computation")
            return float('inf')
        
        # Extract features
        gen_features = feature_extractor.extract_features(
            gen_arr, 
            np.array(lengths_gen) if lengths_gen is not None else None
        )
        real_features = feature_extractor.extract_features(
            real_arr,
            np.array(lengths_real) if lengths_real is not None else None
        )
        
        # Check for empty features
        if gen_features.size == 0 or real_features.size == 0:
            return float('inf')
        
        # Compute statistics
        gen_mu, gen_cov = calculate_activation_statistics(gen_features)
        real_mu, real_cov = calculate_activation_statistics(real_features)
        
        # Compute FID
        fid = calculate_frechet_distance(real_mu, real_cov, gen_mu, gen_cov)
        
        return fid
        
    except Exception as e:
        warnings.warn(f"FID computation failed: {e}")
        return float('inf')


def compute_diversity_metric(
    generated_motions: Union[List[np.ndarray], np.ndarray],
    feature_extractor: MotionFeatureExtractor,
    lengths: Optional[Union[List[int], np.ndarray]] = None,
    diversity_times: int = 300,
    seed: Optional[int] = None
) -> float:
    """
    Compute diversity metric for generated motions.
    
    Returns:
        Diversity score (higher is better)
    """
    try:
        gen_arr = np.array(generated_motions) if isinstance(generated_motions, list) else generated_motions
        
        if gen_arr.size == 0:
            return 0.0
        
        features = feature_extractor.extract_features(
            gen_arr,
            np.array(lengths) if lengths is not None else None
        )
        
        if features.size == 0:
            return 0.0
        
        return calculate_diversity(features, diversity_times, seed)
        
    except Exception as e:
        warnings.warn(f"Diversity computation failed: {e}")
        return 0.0


def compute_r_precision_metric(
    generated_motions: Union[List[np.ndarray], np.ndarray],
    texts: List[str],
    text_embeddings: np.ndarray,
    feature_extractor: MotionFeatureExtractor,
    lengths: Optional[Union[List[int], np.ndarray]] = None,
    top_k: int = 3,
    motion_embeddings: Optional[np.ndarray] = None
) -> Tuple[float, float, float]:
    """
    Compute R-Precision (Top-1, Top-2, Top-3).
    
    Returns:
        Tuple of (top1, top2, top3) precision scores
    """
    try:
        gen_arr = np.array(generated_motions) if isinstance(generated_motions, list) else generated_motions
        
        if gen_arr.size == 0 or text_embeddings.size == 0:
            return 0.0, 0.0, 0.0
        
        # Extract features from generated motions
        gen_features = feature_extractor.extract_features(
            gen_arr,
            np.array(lengths) if lengths is not None else None
        )
        
        if gen_features.size == 0:
            return 0.0, 0.0, 0.0
        
        # Compute R-Precision
        r_precision = calculate_R_precision(text_embeddings, gen_features, top_k=top_k, sum_all=True)
        
        # Normalize by number of samples (ROBUST: avoid division by zero)
        num_samples = max(len(generated_motions), 1)
        top1 = float(r_precision[0] / num_samples) if top_k >= 1 else 0.0
        top2 = float(r_precision[1] / num_samples) if top_k >= 2 else 0.0
        top3 = float(r_precision[2] / num_samples) if top_k >= 3 else 0.0
        
        return top1, top2, top3
        
    except Exception as e:
        warnings.warn(f"R-Precision computation failed: {e}")
        return 0.0, 0.0, 0.0


def compute_matching_score_metric(
    generated_motions: Union[List[np.ndarray], np.ndarray],
    texts: List[str],
    text_embeddings: np.ndarray,
    feature_extractor: MotionFeatureExtractor,
    lengths: Optional[Union[List[int], np.ndarray]] = None
) -> float:
    """
    Compute matching score between text and generated motions.
    
    Returns:
        Matching score (lower is better)
    """
    try:
        gen_arr = np.array(generated_motions) if isinstance(generated_motions, list) else generated_motions
        
        if gen_arr.size == 0 or text_embeddings.size == 0:
            return float('inf')
        
        # Extract features from generated motions
        gen_features = feature_extractor.extract_features(
            gen_arr,
            np.array(lengths) if lengths is not None else None
        )
        
        if gen_features.size == 0:
            return float('inf')
        
        # Compute matching score
        matching = calculate_matching_score(text_embeddings, gen_features, sum_all=False)
        
        return matching
        
    except Exception as e:
        warnings.warn(f"Matching score computation failed: {e}")
        return float('inf')


def compute_multimodality_metric(
    generated_motions_per_text: List[List[np.ndarray]],
    feature_extractor: MotionFeatureExtractor,
    lengths_per_text: Optional[List[List[int]]] = None,
    multimodality_times: int = 10,
    seed: Optional[int] = None
) -> float:
    """
    Compute multimodality metric (diversity within same text prompt).
    
    Returns:
        Multimodality score (higher is better)
    """
    try:
        if not generated_motions_per_text:
            return 0.0
        
        # Extract features for all motions
        all_features = []
        for i, motions in enumerate(generated_motions_per_text):
            if not motions:
                continue
            lengths = lengths_per_text[i] if lengths_per_text else None
            features = feature_extractor.extract_features(
                np.array(motions),
                np.array(lengths) if lengths else None
            )
            if features.size > 0:
                all_features.append(features)
        
        if not all_features:
            return 0.0
        
        # Check all have same number of samples per text
        samples_per_text = [f.shape[0] for f in all_features]
        if len(set(samples_per_text)) > 1:
            # Pad or truncate to minimum
            min_samples = min(samples_per_text)
            all_features = [f[:min_samples] for f in all_features]
        
        # Stack: (num_texts, num_samples_per_text, feature_dim)
        all_features = np.stack(all_features, axis=0)
        
        # Compute multimodality
        multimodality = calculate_multimodality(all_features, multimodality_times, seed)
        
        return multimodality
        
    except Exception as e:
        warnings.warn(f"Multimodality computation failed: {e}")
        return 0.0
