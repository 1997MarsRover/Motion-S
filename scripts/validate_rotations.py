#!/usr/bin/env python3
"""
Validate reconstructed rotations against original BVH file.
Compares local rotations extracted from BVH with rotations reconstructed from 6D representation.
"""

import argparse
import numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation as R

# Import from pipeline
from tokenizer.parser import parse_bvh, compute_channel_starts, forward_kinematics
from tokenizer.feat_ext import compute_local_rotations, rotation_to_6d
# Note: sixd_to_rotation needs to be defined or imported
# from utils.quaternion import cont6d_to_matrix
def sixd_to_rotation(sixd):
    """Convert 6D rotation representation to 3x3 rotation matrix."""
    import torch
    import numpy as np
    from utils.quaternion import cont6d_to_matrix
    if isinstance(sixd, np.ndarray):
        sixd_tensor = torch.from_numpy(sixd).float()
        return cont6d_to_matrix(sixd_tensor).numpy()
    return cont6d_to_matrix(sixd)

def extract_bvh_local_rotations(bvh_path):
    """
    Extract local rotations from BVH file using the same method as preprocessing.
    Returns: local_rots (num_frames, num_joints, 3, 3), joint_order, hierarchy
    """
    hierarchy, channels_order, motion_data, num_frames, frame_time = parse_bvh(bvh_path)
    root_name = next(k for k, v in hierarchy.items() if v['parent'] is None)
    channel_start = compute_channel_starts(hierarchy, channels_order, root_name)
    
    # Get joint order (pre-order traversal)
    joint_order = []
    def collect_joints(joint):
        joint_order.append(joint)
        for child in hierarchy[joint]['children']:
            collect_joints(child)
    collect_joints(root_name)
    
    num_joints = len(joint_order)
    
    # Compute global rotations for all frames
    all_rotations = {}
    for f in range(num_frames):
        _, rotations = forward_kinematics(hierarchy, channels_order, motion_data, channel_start, root_name, f)
        all_rotations[f] = rotations
    
    # Stack into arrays
    rotations_array = np.zeros((num_frames, num_joints, 3, 3))
    for f in range(num_frames):
        rot_dict = all_rotations[f]
        for ji, joint in enumerate(joint_order):
            rotations_array[f, ji, :, :] = rot_dict[joint]
    
    # Build hierarchy for local rotations
    parent_dict = {joint: hierarchy[joint]['parent'] for joint in joint_order 
                   if hierarchy[joint]['parent'] is not None}
    children_dict = {joint: hierarchy[joint]['children'] for joint in joint_order}
    hierarchy_minimal = {joint: {'parent': parent_dict.get(joint), 'children': children_dict[joint]} 
                        for joint in joint_order}
    
    # Compute local rotations (same as preprocessing)
    local_rots = compute_local_rotations(hierarchy_minimal, rotations_array, joint_order)
    
    return local_rots, joint_order, hierarchy_minimal, frame_time

def load_reconstructed_rotations(npz_path, bvh_path):
    """
    Load and reconstruct local rotations from NPZ file.
    Returns: local_rots (num_frames, num_joints, 3, 3), joint_order
    """
    data = np.load(npz_path, allow_pickle=True)
    original_d_pose = data['original_d_pose']
    joint_order = list(data['joint_order'])
    num_frames = original_d_pose.shape[0]
    num_joints = data['num_joints'].item()
    num_rot_joints = data['num_rot_joints'].item()
    
    # Check if BVH path is saved in NPZ
    if 'bvh_path' in data.files:
        saved_bvh_path = data['bvh_path'].item() if isinstance(data['bvh_path'].item(), str) else str(data['bvh_path'].item())
        if Path(saved_bvh_path).exists():
            bvh_path = Path(saved_bvh_path)
            print(f"  Using BVH path from NPZ: {bvh_path}")
    
    # Parse BVH for hierarchy
    hierarchy, _, _, _, _ = parse_bvh(bvh_path)
    
    # Rotating joint indices (exclude EndSites)
    rot_joint_indices = [i for i, joint in enumerate(joint_order) 
                        if not joint.endswith('_EndSite')]
    
    # Reconstruct local rotations
    local_rots = np.zeros((num_frames, num_joints, 3, 3))
    local_rots[:] = np.eye(3)  # Identity for EndSites
    
    for f in range(num_frames):
        rot_6d_f = original_d_pose[f, :num_rot_joints * 6].reshape(num_rot_joints, 6)
        for ri, ji in enumerate(rot_joint_indices):
            sixd = rot_6d_f[ri]
            mat = sixd_to_rotation(sixd)
            local_rots[f, ji] = mat
    
    return local_rots, joint_order

def compare_rotations(bvh_local, recon_local, joint_order, joint_names=None, frames_to_check=None):
    """
    Compare rotations and report differences.
    """
    num_frames = bvh_local.shape[0]
    
    if joint_names is None:
        # Find arm joints
        joint_names = [j for j in joint_order 
                      if any(keyword in j.lower() for keyword in 
                            ['arm', 'shoulder', 'elbow', 'wrist', 'hand', 'clavicle'])]
    
    if frames_to_check is None:
        frames_to_check = [0, num_frames // 2, num_frames - 1]
    
    joint_indices = [joint_order.index(j) for j in joint_names if j in joint_order]
    
    print(f"\n{'='*80}")
    print(f"Rotation Comparison: BVH vs Reconstructed")
    print(f"{'='*80}")
    print(f"Checking {len(joint_names)} joints across {len(frames_to_check)} frames")
    print(f"\nJoints to check: {joint_names}")
    print(f"Frames to check: {frames_to_check}")
    
    max_error = 0.0
    mean_error = 0.0
    error_count = 0
    
    for frame_idx in frames_to_check:
        print(f"\n{'-'*80}")
        print(f"Frame {frame_idx}:")
        print(f"{'-'*80}")
        
        for joint_name in joint_names:
            if joint_name not in joint_order:
                continue
            
            ji = joint_order.index(joint_name)
            bvh_rot = bvh_local[frame_idx, ji]
            recon_rot = recon_local[frame_idx, ji]
            
            # Compute rotation difference
            # R_diff = R_recon^T @ R_bvh (relative rotation)
            rot_diff = recon_rot.T @ bvh_rot
            
            # Convert to axis-angle for easier interpretation
            try:
                r_diff = R.from_matrix(rot_diff)
                angle_deg = np.degrees(r_diff.magnitude())
                axis = r_diff.as_rotvec()
                axis_norm = np.linalg.norm(axis)
                if axis_norm > 1e-6:
                    axis = axis / axis_norm
                else:
                    axis = np.array([0, 0, 1])
            except:
                angle_deg = 0.0
                axis = np.array([0, 0, 1])
            
            # Also compute Frobenius norm difference
            frob_diff = np.linalg.norm(bvh_rot - recon_rot, 'fro')
            
            max_error = max(max_error, angle_deg)
            mean_error += angle_deg
            error_count += 1
            
            status = "✓" if angle_deg < 1.0 else "⚠" if angle_deg < 5.0 else "✗"
            
            print(f"  {status} {joint_name:25s}: "
                  f"Angle error: {angle_deg:6.2f}° | "
                  f"Frobenius: {frob_diff:.6f}")
            
            if angle_deg > 1.0:
                print(f"      Axis: [{axis[0]:6.3f}, {axis[1]:6.3f}, {axis[2]:6.3f}]")
    
    if error_count > 0:
        mean_error /= error_count
    
    print(f"\n{'='*80}")
    print(f"Summary:")
    print(f"  Max rotation error: {max_error:.2f}°")
    print(f"  Mean rotation error: {mean_error:.2f}°")
    print(f"  Joints checked: {len(joint_indices)}")
    print(f"  Frames checked: {len(frames_to_check)}")
    
    if max_error < 1.0:
        print(f"  ✓ All rotations match within 1° tolerance")
    elif max_error < 5.0:
        print(f"  ⚠ Some rotations differ by 1-5° (may be numerical precision)")
    else:
        print(f"  ✗ Significant rotation differences detected (>5°)")
    
    return max_error, mean_error

def find_bvh_from_npz(npz_path, output_dir):
    """
    Find the corresponding BVH file from NPZ filename using batch_summary.
    """
    summary_path = Path(output_dir) / "batch_summary.npz"
    if not summary_path.exists():
        return None
    
    summary = np.load(summary_path, allow_pickle=True)
    npz_name = Path(npz_path).name
    
    # Try to match NPZ filename with BVH paths
    bvh_paths = summary['bvh_paths']
    npz_stem = Path(npz_path).stem
    
    # Remove normalization suffix if present
    if '_normalized_pose_features' in npz_stem:
        bvh_name = npz_stem.replace('_normalized_pose_features', '')
        # Also handle subdirectory prefix (e.g., "A_Improve" -> "Improve")
        if '_' in bvh_name and len(bvh_name.split('_')[0]) == 1:
            bvh_name = '_'.join(bvh_name.split('_')[1:])
    else:
        bvh_name = npz_stem
    
    # Find matching BVH path
    for bvh_path in bvh_paths:
        if Path(bvh_path).stem == bvh_name or bvh_name in str(bvh_path):
            return Path(bvh_path)
    
    return None

def main():
    parser = argparse.ArgumentParser(
        description="Validate reconstructed rotations against original BVH file"
    )
    parser.add_argument("--bvh_path", default=None,
                       help="Path to original BVH file (auto-detected from NPZ if not provided)")
    parser.add_argument("--npz_path", required=True,
                       help="Path to NPZ file with reconstructed rotations")
    parser.add_argument("--output_dir", default=None,
                       help="Output directory to find BVH path from batch_summary")
    parser.add_argument("--joints", nargs="+", default=None,
                       help="Specific joints to check (default: all arm joints)")
    parser.add_argument("--frames", nargs="+", type=int, default=None,
                       help="Specific frames to check (default: first, middle, last)")
    args = parser.parse_args()
    
    npz_path = Path(args.npz_path)
    
    # Try to find BVH path
    bvh_path = None
    
    # First, try to load from NPZ file
    if npz_path.exists():
        data = np.load(npz_path, allow_pickle=True)
        if 'bvh_path' in data.files:
            saved_bvh_path = data['bvh_path'].item() if isinstance(data['bvh_path'].item(), str) else str(data['bvh_path'].item())
            if Path(saved_bvh_path).exists():
                bvh_path = Path(saved_bvh_path)
                print(f"Found BVH path in NPZ: {bvh_path}")
    
    # If not found, try other methods
    if bvh_path is None:
        if args.bvh_path:
            bvh_path = Path(args.bvh_path)
        elif args.output_dir:
            bvh_path = find_bvh_from_npz(npz_path, args.output_dir)
            if bvh_path is None:
                print(f"Error: Could not find BVH file for {npz_path.name}")
                print(f"  Please provide --bvh_path explicitly")
                return 1
        else:
            print(f"Error: Must provide either --bvh_path or --output_dir")
            return 1
    
    if not bvh_path.exists():
        print(f"Error: BVH file not found: {bvh_path}")
        return 1
    
    if not npz_path.exists():
        print(f"Error: NPZ file not found: {npz_path}")
        return 1
    
    print(f"Loading BVH file: {bvh_path}")
    bvh_local, bvh_joint_order, _, _ = extract_bvh_local_rotations(bvh_path)
    print(f"  ✓ Loaded {bvh_local.shape[0]} frames, {len(bvh_joint_order)} joints")
    
    print(f"\nLoading NPZ file: {npz_path}")
    recon_local, recon_joint_order = load_reconstructed_rotations(npz_path, bvh_path)
    print(f"  ✓ Loaded {recon_local.shape[0]} frames, {len(recon_joint_order)} joints")
    
    # Verify joint orders match
    if bvh_joint_order != recon_joint_order:
        print(f"\n⚠ WARNING: Joint orders differ!")
        print(f"  BVH joints: {len(bvh_joint_order)}")
        print(f"  NPZ joints: {len(recon_joint_order)}")
        
        # Find common joints
        common = set(bvh_joint_order) & set(recon_joint_order)
        print(f"  Common joints: {len(common)}")
        
        if len(common) == 0:
            print("  ✗ No common joints found! Cannot compare.")
            return
        
        # Reorder to match
        bvh_indices = [bvh_joint_order.index(j) for j in recon_joint_order if j in bvh_joint_order]
        recon_indices = [recon_joint_order.index(j) for j in recon_joint_order if j in bvh_joint_order]
        
        bvh_local = bvh_local[:, bvh_indices, :, :]
        recon_local = recon_local[:, recon_indices, :, :]
        joint_order = [j for j in recon_joint_order if j in bvh_joint_order]
    else:
        joint_order = bvh_joint_order
    
    # Compare rotations
    max_error, mean_error = compare_rotations(
        bvh_local, recon_local, joint_order,
        joint_names=args.joints,
        frames_to_check=args.frames
    )
    
    if max_error > 5.0:
        print(f"\n⚠ Large rotation differences detected!")
        print(f"  This may indicate:")
        print(f"    1. Joint indexing mismatch")
        print(f"    2. 6D rotation conversion error")
        print(f"    3. Coordinate system mismatch")
        return 1
    else:
        print(f"\n✓ Rotations match well!")
        return 0

if __name__ == "__main__":
    import sys
    sys.exit(main())

