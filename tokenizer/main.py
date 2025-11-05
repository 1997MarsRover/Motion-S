#!/usr/bin/env python3
"""
Main script for batch processing BVH files through the motion tokenization pipeline.
Processes multiple BVH files: parser -> feat_ext -> center -> normalize -> encoder training data.

Usage:
    python main.py --bvh_dir /path/to/bvh/files --output_dir /path/to/output
"""

import os
import sys
import argparse
import numpy as np
import json
import logging
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import glob
from tqdm import tqdm

# Import pipeline modules
from parser import parse_bvh, compute_channel_starts, forward_kinematics
from feat_ext import (
    compute_local_rotations, rotation_to_6d, compute_velocities, 
    estimate_foot_contacts
)
from center import compute_centered_positions
from normalize import zscore_normalize

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


def process_single_bvh(bvh_path: str, output_dir: str) -> Dict[str, np.ndarray]:
    """
    Process a single BVH file through the pipeline up to normalization.
    Returns the normalized pose features and metadata.
    """
    logger.info(f"Processing: {bvh_path}")
    
    # Step 1: Parse BVH and compute FK
    logger.debug(f"Parsing BVH file: {bvh_path}")
    hierarchy, channels_order, motion_data, num_frames, frame_time = parse_bvh(bvh_path)
    root_name = next(k for k, v in hierarchy.items() if v['parent'] is None)
    channel_start = compute_channel_starts(hierarchy, channels_order, root_name)
    logger.debug(f"Parsed {num_frames} frames, frame time: {frame_time:.6f}s")
    
    # Compute positions and rotations for all frames
    all_positions = {}
    all_rotations = {}
    logger.debug("Computing forward kinematics for all frames...")
    for f in tqdm(range(num_frames), desc="FK computation", leave=False, disable=num_frames < 100):
        all_positions[f], all_rotations[f] = forward_kinematics(
            hierarchy, channels_order, motion_data, channel_start, root_name, f
        )
    
    # Get joint order (pre-order traversal)
    joint_order = []
    def collect_joints(joint):
        joint_order.append(joint)
        for child in hierarchy[joint]['children']:
            collect_joints(child)
    collect_joints(root_name)
    
    num_joints = len(joint_order)
    
    # Stack into arrays
    positions_array = np.zeros((num_frames, num_joints, 3))
    rotations_array = np.zeros((num_frames, num_joints, 3, 3))
    
    for f in range(num_frames):
        pos_dict = all_positions[f]
        rot_dict = all_rotations[f]
        for ji, joint in enumerate(joint_order):
            positions_array[f, ji, :] = pos_dict[joint]
            rotations_array[f, ji, :, :] = rot_dict[joint]
    
    # Step 2: Feature extraction
    parent_dict = {joint: hierarchy[joint]['parent'] for joint in joint_order 
                   if hierarchy[joint]['parent'] is not None}
    children_dict = {joint: hierarchy[joint]['children'] for joint in joint_order}
    
    # Rebuild hierarchy for local rotations
    hierarchy_minimal = {joint: {'parent': parent_dict.get(joint), 'children': children_dict[joint]} 
                        for joint in joint_order}
    
    # Compute local rotations
    local_rots = compute_local_rotations(hierarchy_minimal, rotations_array, joint_order)
    
    # Identify rotating joints (exclude End Sites)
    rot_joint_indices = [i for i, joint in enumerate(joint_order) 
                        if not joint.endswith('_EndSite')]
    num_rot_joints = len(rot_joint_indices)
    
    # Compute 6D continuous rotations for rotating joints
    logger.debug(f"Computing 6D rotations for {num_rot_joints} rotating joints...")
    rot_6d = np.zeros((num_frames, num_rot_joints * 6))
    for f in tqdm(range(num_frames), desc="6D rotations", leave=False, disable=num_frames < 100):
        for ri, j_idx in enumerate(rot_joint_indices):
            mat = local_rots[f, j_idx]
            six_d = rotation_to_6d(mat)
            rot_6d[f, ri*6 : (ri+1)*6] = six_d
    
    # Compute velocities
    velocities = compute_velocities(positions_array, frame_time)
    vels_flat = velocities.reshape(num_frames, -1)  # (N, J*3)
    
    # Estimate foot contacts
    contacts, left_foot_idx, right_foot_idx = estimate_foot_contacts(
        positions_array, velocities, joint_order
    )
    
    # Construct D_POSE: [6D_rots | velocities | foot_contacts]
    d_pose = np.hstack([rot_6d, vels_flat, contacts])  # (N, D_POSE)
    
    # Step 3: Center positions
    root_idx = 0  # Assume root is first in joint_order
    centered_positions = compute_centered_positions(positions_array, root_idx)
    
    # Recompute velocities from centered positions
    centered_velocities = compute_velocities(centered_positions, frame_time)
    centered_vels_flat = centered_velocities.reshape(num_frames, -1)  # (N, J * 3)
    
    # Update D_POSE: [rot_6d | centered_vels | contacts]
    d_pose_centered = np.hstack([rot_6d, centered_vels_flat, contacts])
    
    return {
        'd_pose_centered': d_pose_centered,
        'rot_6d': rot_6d,
        'centered_velocities': centered_vels_flat,
        'foot_contacts': contacts,
        'centered_positions': centered_positions,
        'joint_order': joint_order,
        'root_idx': root_idx,
        'frame_time': frame_time,
        'num_frames': num_frames,
        'num_joints': num_joints,
        'num_rot_joints': num_rot_joints,
        'left_foot_idx': left_foot_idx,
        'right_foot_idx': right_foot_idx,
        'bvh_path': bvh_path
    }


def compute_aggregate_normalization(all_features: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute mean and std across all sequences for proper normalization.
    """
    logger.info("Computing aggregate normalization statistics...")
    
    # Concatenate all features
    logger.debug(f"Concatenating {len(all_features)} feature arrays...")
    all_features_concat = np.vstack(all_features)
    logger.debug(f"Total features shape: {all_features_concat.shape}")
    
    # Compute mean and std across all frames and dimensions
    flat_features = all_features_concat.reshape(-1)
    overall_mean = np.mean(flat_features)
    overall_std = np.std(flat_features)
    
    # Use same mean/std for all dimensions (as in normalize.py)
    feature_dim = all_features[0].shape[1]
    mean = np.full(feature_dim, overall_mean)
    std = np.full(feature_dim, overall_std)
    
    # Avoid division by zero
    eps = 1e-8
    std[std < eps] = eps
    
    logger.info(f"Aggregate stats: mean={overall_mean:.6f}, std={overall_std:.6f}")
    return mean, std


def process_bvh_directory(bvh_dir: str, output_dir: str, 
                         normalize_aggregate: bool = True) -> None:
    """
    Process all BVH files in a directory through the pipeline.
    Handles both flat directory structure and alphabetical subdirectories (A/, B/, C/, etc.).
    """
    bvh_dir = Path(bvh_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Find all BVH files (including in subdirectories)
    bvh_files = []
    
    # First, check for BVH files directly in the main directory
    direct_bvh_files = list(bvh_dir.glob("*.bvh"))
    bvh_files.extend(direct_bvh_files)
    
    # Then, check for alphabetical subdirectories (A/, B/, C/, etc.)
    subdirs = [d for d in bvh_dir.iterdir() if d.is_dir() and len(d.name) == 1 and d.name.isalpha()]
    
    if subdirs:
        logger.info(f"Found alphabetical subdirectories: {[d.name for d in subdirs]}")
        for subdir in sorted(subdirs):
            subdir_bvh_files = list(subdir.glob("*.bvh"))
            bvh_files.extend(subdir_bvh_files)
            logger.debug(f"  {subdir.name}/: {len(subdir_bvh_files)} BVH files")
    
    if not bvh_files:
        logger.error(f"No BVH files found in {bvh_dir} or its subdirectories")
        return
    
    logger.info(f"Found {len(bvh_files)} BVH files total to process")
    
    # Process each BVH file
    all_processed_data = []
    all_features = []
    
    logger.info("Starting batch processing...")
    for bvh_file in tqdm(bvh_files, desc="Processing BVH files"):
        try:
            logger.debug(f"Processing {bvh_file.name}")
            processed_data = process_single_bvh(str(bvh_file), str(output_dir))
            all_processed_data.append(processed_data)
            all_features.append(processed_data['d_pose_centered'])
            logger.debug(f"Successfully processed {bvh_file.name}")
        except Exception as e:
            logger.error(f"Error processing {bvh_file.name}: {str(e)}", exc_info=True)
            continue
    
    if not all_processed_data:
        logger.error("No files were successfully processed!")
        return
    
    logger.info(f"Successfully processed {len(all_processed_data)} files")
    
    # Compute aggregate normalization if requested
    if normalize_aggregate and len(all_features) > 1:
        mean, std = compute_aggregate_normalization(all_features)
    else:
        # Use per-sequence normalization (fallback)
        logger.info("Using per-sequence normalization")
        mean, std = None, None
    
    # Apply normalization and save results
    logger.info("Applying normalization and saving results...")
    normalized_features_list = []
    
    for processed_data, features in tqdm(zip(all_processed_data, all_features), 
                                          desc="Normalizing & saving", 
                                          total=len(all_processed_data)):
        # Apply normalization
        normalized_features, computed_mean, computed_std = zscore_normalize(features, mean, std)
        normalized_features_list.append(normalized_features)
        
        # Save individual normalized features
        bvh_path = Path(processed_data['bvh_path'])
        bvh_name = bvh_path.stem
        
        # Include subdirectory in filename if BVH is in a subdirectory
        relative_path = bvh_path.relative_to(bvh_dir)
        if len(relative_path.parts) > 1:  # File is in a subdirectory
            subdir_name = relative_path.parts[0]
            safe_filename = f"{subdir_name}_{bvh_name}_normalized_pose_features.npz"
        else:  # File is in root directory
            safe_filename = f"{bvh_name}_normalized_pose_features.npz"
        
        output_file = output_dir / safe_filename
        
        np.savez(output_file,
                 d_pose=normalized_features,
                 mean=computed_mean,
                 std=computed_std,
                 original_d_pose=features,
                 frame_time=processed_data['frame_time'],
                 joint_order=processed_data['joint_order'],
                 num_frames=processed_data['num_frames'],
                 num_joints=processed_data['num_joints'],
                 num_rot_joints=processed_data['num_rot_joints'],
                 left_foot_idx=processed_data['left_foot_idx'],
                 right_foot_idx=processed_data['right_foot_idx'],
                 bvh_path=processed_data['bvh_path'])
        
        logger.debug(f"Saved normalized features: {output_file}")
    
    # Save batch summary
    batch_summary_file = output_dir / "batch_summary.npz"
    
    # Concatenate all normalized features for training
    all_normalized_features = np.vstack(normalized_features_list)
    
    # Create sequence boundaries for training
    sequence_lengths = [feat.shape[0] for feat in normalized_features_list]
    sequence_starts = np.cumsum([0] + sequence_lengths[:-1])
    
    logger.info("Saving batch summary...")
    np.savez(batch_summary_file,
             all_normalized_features=all_normalized_features,
             sequence_lengths=np.array(sequence_lengths),
             sequence_starts=np.array(sequence_starts),
             num_sequences=len(normalized_features_list),
             feature_dim=normalized_features_list[0].shape[1],
             aggregate_mean=computed_mean if normalize_aggregate else None,
             aggregate_std=computed_std if normalize_aggregate else None,
             bvh_files=[str(Path(data['bvh_path']).name) for data in all_processed_data],
             bvh_paths=[str(data['bvh_path']) for data in all_processed_data])
    
    logger.info("Batch processing complete!")
    logger.info(f"Processed {len(all_processed_data)} BVH files")
    logger.info(f"Total frames: {all_normalized_features.shape[0]}")
    logger.info(f"Feature dimension: {all_normalized_features.shape[1]}")
    logger.info(f"Saved batch summary: {batch_summary_file}")
    logger.info("Ready for encoder training with normalized pose features!")


def main():
    parser = argparse.ArgumentParser(
        description="Batch process BVH files through motion tokenization pipeline. "
                   "Supports both flat directories and alphabetical subdirectories (A/, B/, C/, etc.)"
    )
    parser.add_argument(
        "--bvh_dir", 
        required=True,
        help="Directory containing BVH files to process (supports alphabetical subdirectories)"
    )
    parser.add_argument(
        "--output_dir", 
        required=True,
        help="Directory to save processed features"
    )
    parser.add_argument(
        "--normalize_aggregate", 
        action="store_true", 
        default=True,
        help="Use aggregate normalization across all sequences (default: True)"
    )
    parser.add_argument(
        "--no_aggregate", 
        action="store_true",
        help="Disable aggregate normalization (use per-sequence normalization)"
    )
    parser.add_argument(
        "--log_level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Set the logging level (default: INFO)"
    )
    parser.add_argument(
        "--log_file",
        type=str,
        default=None,
        help="Optional log file path (logs to console if not specified)"
    )
    
    args = parser.parse_args()
    
    # Configure logging level
    log_level = getattr(logging, args.log_level.upper())
    
    # Update root logger level
    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)
    
    # Update console handler if it exists
    for handler in root_logger.handlers:
        handler.setLevel(log_level)
    
    # Add file handler if log file is specified
    if args.log_file:
        file_handler = logging.FileHandler(args.log_file)
        file_handler.setLevel(log_level)
        file_handler.setFormatter(logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        ))
        root_logger.addHandler(file_handler)
        logger.info(f"Logging to file: {args.log_file}")
    
    # Handle normalization flag
    normalize_aggregate = args.normalize_aggregate and not args.no_aggregate
    
    # Validate input directory
    if not os.path.exists(args.bvh_dir):
        logger.error(f"BVH directory {args.bvh_dir} does not exist")
        sys.exit(1)
    
    logger.info("=" * 60)
    logger.info("BVH Batch Processing Pipeline")
    logger.info("=" * 60)
    logger.info(f"Input directory: {args.bvh_dir}")
    logger.info(f"Output directory: {args.output_dir}")
    logger.info(f"Aggregate normalization: {normalize_aggregate}")
    logger.info("=" * 60)
    
    try:
        process_bvh_directory(args.bvh_dir, args.output_dir, normalize_aggregate)
    except Exception as e:
        logger.exception(f"Error during batch processing: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
