"""
Evaluation Module for Motion Generation.

This module provides comprehensive evaluation tools for text-to-motion generation:
- Metrics: FID, Diversity, R-Precision, Matching Score, Multimodality
- Wrapper: Easy-to-use evaluation interface
- Evaluator Training: Train text-motion alignment models

Usage:
    from eval import EvaluationWrapper, EvaluationMetrics
    from eval.metrics import calculate_fid, calculate_diversity
    
    # Create evaluator
    evaluator = EvaluationWrapper(motion_dim=668, device='cuda')
    
    # Load trained alignment model for meaningful R-Precision metrics
    evaluator.load_alignment_model('models/text_motion_align_best.pth')
    
    # Evaluate
    metrics = evaluator.evaluate(generated_motions, real_motions, texts)

Training the Evaluator:
    python -m eval.train_evaluator \\
        --motion_dir data/motion-s_feats \\
        --metadata_dir dataset \\
        --vq_path models/rvq_vae_best.pth \\
        --text_source both \\
        --epochs 100
"""

# Main wrapper and metrics container
from eval.wrapper import (
    EvaluationWrapper,
    EvaluationMetrics,
    MotionEncoder,
    TextMotionEncoder,
    evaluate_with_repetitions
)

# Individual metric functions
from eval.metrics import (
    calculate_activation_statistics,
    calculate_frechet_distance,
    calculate_R_precision,
    calculate_matching_score,
    calculate_diversity,
    calculate_multimodality,
    euclidean_distance_matrix
)

# Alignment model for training
from eval.train_evaluator import (
    TextMotionAlignmentModel,
    ContrastiveLoss,
    InfoNCELoss
)

__all__ = [
    # Wrapper
    'EvaluationWrapper',
    'EvaluationMetrics',
    'MotionEncoder',
    'TextMotionEncoder',
    'evaluate_with_repetitions',
    # Metrics
    'calculate_activation_statistics',
    'calculate_frechet_distance',
    'calculate_R_precision',
    'calculate_matching_score',
    'calculate_diversity',
    'calculate_multimodality',
    'euclidean_distance_matrix',
    # Alignment Model
    'TextMotionAlignmentModel',
    'ContrastiveLoss',
    'InfoNCELoss',
]
