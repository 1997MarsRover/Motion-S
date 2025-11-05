#!/usr/bin/env python3
"""
Example usage of main.py for batch processing BVH files.

This script demonstrates how to use the main.py pipeline to process
a directory of BVH files and prepare them for encoder training.
"""

import os
import sys
from pathlib import Path

def create_example_usage():
    """Create example usage instructions."""
    
    print("=" * 80)
    print("BVH Batch Processing Pipeline - Usage Example")
    print("=" * 80)
    print()
    print("1. Basic usage:")
    print("   python main.py --bvh_dir /path/to/bvh/files --output_dir /path/to/output")
    print()
    print("2. With aggregate normalization (recommended for training):")
    print("   python main.py --bvh_dir ./bvh_data --output_dir ./processed_features")
    print()
    print("3. With per-sequence normalization:")
    print("   python main.py --bvh_dir ./bvh_data --output_dir ./processed_features --no_aggregate")
    print()
    print("Output files:")
    print("  - {filename}_normalized_pose_features.npz: Individual processed files")
    print("  - batch_summary.npz: Concatenated features for training")
    print()
    print("The batch_summary.npz contains:")
    print("  - all_normalized_features: Concatenated normalized pose features")
    print("  - sequence_lengths: Length of each sequence")
    print("  - sequence_starts: Starting indices for each sequence")
    print("  - num_sequences: Number of processed sequences")
    print("  - feature_dim: Dimension of pose features")
    print("  - aggregate_mean/std: Normalization statistics")
    print("  - bvh_files: List of processed BVH filenames")
    print()
    print("Pipeline stages:")
    print("  1. Parse BVH → Extract FK (positions, rotations)")
    print("  2. Feature extraction → 6D rotations, velocities, foot contacts")
    print("  3. Centering → Remove root X/Z translation")
    print("  4. Normalization → Z-score normalization")
    print("  5. Save → Ready for encoder training")
    print("=" * 80)


def check_dependencies():
    """Check if all required modules are available."""
    try:
        import numpy as np
        import torch
        from scipy.spatial.transform import Rotation as R
        print("✓ All dependencies available")
        return True
    except ImportError as e:
        print(f"✗ Missing dependency: {e}")
        print("Please install required packages:")
        print("  pip install numpy torch scipy")
        return False


def main():
    """Main example function."""
    print("BVH Batch Processing Pipeline - Example")
    print("=" * 50)
    
    # Check dependencies
    if not check_dependencies():
        sys.exit(1)
    
    # Show usage
    create_example_usage()
    
    # Example directory structure
    print("\nExample directory structure:")
    print("bvh_data/")
    print("├── walk_01.bvh")
    print("├── run_02.bvh")
    print("├── jump_03.bvh")
    print("└── ...")
    print()
    print("processed_features/")
    print("├── walk_01_normalized_pose_features.npz")
    print("├── run_02_normalized_pose_features.npz")
    print("├── jump_03_normalized_pose_features.npz")
    print("├── ...")
    print("└── batch_summary.npz")
    print()
    
    # Show how to load the results
    print("Loading results in Python:")
    print("```python")
    print("import numpy as np")
    print()
    print("# Load batch summary")
    print("data = np.load('processed_features/batch_summary.npz')")
    print("all_features = data['all_normalized_features']")
    print("sequence_lengths = data['sequence_lengths']")
    print("sequence_starts = data['sequence_starts']")
    print()
    print("print(f'Total frames: {all_features.shape[0]}')")
    print("print(f'Feature dimension: {all_features.shape[1]}')")
    print("print(f'Number of sequences: {len(sequence_lengths)}')")
    print("```")


if __name__ == "__main__":
    main()
