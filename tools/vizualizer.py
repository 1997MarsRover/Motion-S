#!/usr/bin/env python3
"""
Enhanced 3D skeleton animation with correct motion reconstruction.
Handles centered motion data from the preprocessing pipeline.

Features:
- Validates reconstruction against original positions
- Color-coded bone groups (spine, arms, legs)
- Ground plane with shadows
- Trajectory tracking
- Better visual quality
- Optional root translation restoration from original BVH

Note on Root Translation:
- By default, the visualization shows "centered" motion (root at origin)
- Use --restore_root_translation to extract and apply original root translation
  from the BVH file, which will show the full motion path through space

Coordinate System:
- Assumes Z-up convention (Z-axis is height/vertical)
- BVH parser uses ZYX Euler order
- If your BVH uses Y-up, you may need coordinate system conversion
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from mpl_toolkits.mplot3d import Axes3D
from pathlib import Path
from scipy.spatial.transform import Rotation as R

# Import from your pipeline
from tokenizer.parser import parse_bvh, compute_channel_starts

# Try to import bvhio
try:
    import bvhio
    BVHIO_AVAILABLE = True
except ImportError:
    BVHIO_AVAILABLE = False
    print("Warning: bvhio not available. Install with: pip install bvhio.python")

def sixd_to_rotation(sixd):
    """Convert 6D rotation representation to 3x3 rotation matrix using Gram-Schmidt."""
    x_raw = sixd[:3]
    y_raw = sixd[3:]
    x_norm = np.linalg.norm(x_raw)
    if x_norm < 1e-8:
        x = np.array([1.0, 0.0, 0.0])
    else:
        x = x_raw / x_norm
    z_raw = np.cross(x, y_raw)
    z_norm = np.linalg.norm(z_raw)
    if z_norm < 1e-8:
        z = np.array([0.0, 0.0, 1.0])
    else:
        z = z_raw / z_norm
    y = np.cross(z, x)
    return np.column_stack([x, y, z])

def compute_fk_from_local_rots(hierarchy, joint_order, local_rots):
    """
    Compute joint positions using forward kinematics from local rotation matrices.
    This reconstructs the skeleton from the 6D rotation representation.
    """
    num_joints = len(joint_order)
    positions = np.zeros((num_joints, 3))
    global_rots = np.zeros((num_joints, 3, 3))
    
    # Root starts at origin (centered motion)
    root_idx = 0
    positions[root_idx] = np.array([0.0, 0.0, 0.0])
    global_rots[root_idx] = local_rots[root_idx]
    
    # Traverse hierarchy in order
    for i in range(1, num_joints):
        joint = joint_order[i]
        parent = hierarchy[joint]['parent']
        parent_idx = joint_order.index(parent)
        
        local_rot = local_rots[i]
        # Child's global rotation = Parent's global rotation × Child's local rotation
        global_rot = global_rots[parent_idx] @ local_rot
        global_rots[i] = global_rot
        
        offset = np.array(hierarchy[joint]['offset'])
        # Child's position = Parent's position + (Parent's global rotation × Offset)
        positions[i] = positions[parent_idx] + (global_rots[parent_idx] @ offset)
        
    return positions

def categorize_bones(joint_order, bones):
    """Categorize bones into groups for color coding."""
    spine_bones = []
    left_arm_bones = []
    right_arm_bones = []
    left_leg_bones = []
    right_leg_bones = []
    other_bones = []
    
    for parent_idx, child_idx in bones:
        parent_name = joint_order[parent_idx].lower()
        child_name = joint_order[child_idx].lower()
        
        # Spine/torso (includes hips, spine, chest, neck, head)
        if any(keyword in parent_name or keyword in child_name 
               for keyword in ['spine', 'chest', 'neck', 'head', 'hips', 'pelvis']):
            spine_bones.append((parent_idx, child_idx))
        # Left arm
        elif any(keyword in parent_name or keyword in child_name 
                 for keyword in ['leftarm', 'leftshoulder', 'lefthand', 'leftforearm', 
                                'left_arm', 'left_shoulder', 'left_hand', 'left_forearm',
                                'l_arm', 'l_shoulder', 'l_hand', 'l_forearm',
                                'leftclavicle', 'left_clavicle']):
            left_arm_bones.append((parent_idx, child_idx))
        # Right arm
        elif any(keyword in parent_name or keyword in child_name 
                 for keyword in ['rightarm', 'rightshoulder', 'righthand', 'rightforearm',
                                'right_arm', 'right_shoulder', 'right_hand', 'right_forearm',
                                'r_arm', 'r_shoulder', 'r_hand', 'r_forearm',
                                'rightclavicle', 'right_clavicle']):
            right_arm_bones.append((parent_idx, child_idx))
        # Left leg
        elif any(keyword in parent_name or keyword in child_name 
                 for keyword in ['leftleg', 'leftfoot', 'leftupleg', 'left_leg', 
                                'left_foot', 'left_upleg', 'l_leg', 'l_foot', 'l_upleg',
                                'lefttoe', 'left_toe']):
            left_leg_bones.append((parent_idx, child_idx))
        # Right leg
        elif any(keyword in parent_name or keyword in child_name 
                 for keyword in ['rightleg', 'rightfoot', 'rightupleg', 'right_leg',
                                'right_foot', 'right_upleg', 'r_leg', 'r_foot', 'r_upleg',
                                'righttoe', 'right_toe']):
            right_leg_bones.append((parent_idx, child_idx))
        else:
            other_bones.append((parent_idx, child_idx))
    
    return {
        'spine': spine_bones,
        'left_arm': left_arm_bones,
        'right_arm': right_arm_bones,
        'left_leg': left_leg_bones,
        'right_leg': right_leg_bones,
        'other': other_bones
    }

def extract_root_translation(bvh_path, num_frames):
    """
    Extract root translation (X, Y, Z) from BVH file for all frames.
    Returns: root_translations (num_frames, 3) - original root positions
    
    Raises ValueError if root position channels are not found in BVH.
    """
    hierarchy, channels_order, motion_data, _, _ = parse_bvh(bvh_path)
    root_name = next(k for k, v in hierarchy.items() if v['parent'] is None)
    channel_start = compute_channel_starts(hierarchy, channels_order, root_name)
    
    root_translations = np.zeros((num_frames, 3))
    root_channels = channels_order[root_name]
    
    # Find position channel indices
    pos_local_idx = [root_channels.index(c) for c in root_channels if 'position' in c]
    
    if not pos_local_idx:
        raise ValueError(f"Root joint '{root_name}' has no position channels in BVH file. "
                        f"Available channels: {root_channels}. "
                        f"This BVH may only contain rotations (in-place motion).")
    
    # Map position channels to X, Y, Z axes
    # BVH typically uses: Xposition, Yposition, Zposition (in that order)
    for local_idx in pos_local_idx:
        channel = root_channels[local_idx].lower()
        global_idx = channel_start[root_name] + local_idx
        
        # Determine which axis this channel corresponds to
        if 'xposition' in channel:
            axis_idx = 0
        elif 'yposition' in channel:
            axis_idx = 1
        elif 'zposition' in channel:
            axis_idx = 2
        else:
            # Fallback: assume order is X, Y, Z if channel name is unclear
            axis_idx = pos_local_idx.index(local_idx)
            if axis_idx >= 3:
                continue  # Skip if more than 3 position channels
        
        # Extract position for all frames
        for f in range(num_frames):
            root_translations[f, axis_idx] = motion_data[f][global_idx]
    
    return root_translations

def load_and_reconstruct(output_dir, bvh_path, verify=True, restore_root_translation=False, debug_joints=False):
    """
    Load the individual NPZ and BVH, reconstruct positions for all frames.
    Optionally verify reconstruction against original centered positions.
    If restore_root_translation=True, extract and apply original root translation from BVH.
    If debug_joints=True, print detailed joint order and rotation mapping information.
    """
    summary_path = Path(output_dir) / "batch_summary.npz"
    
    if not summary_path.exists():
        raise FileNotFoundError(f"batch_summary.npz not found in {output_dir}")
    
    summary = np.load(summary_path, allow_pickle=True)
    
    # Use the first path from the summary if no specific BVH is provided
    first_bvh_path = bvh_path or summary['bvh_paths'][0]
    bvh_name = Path(first_bvh_path).stem
    
    # Try to find the corresponding NPZ file (handle subdirectory prefixes)
    possible_names = [
        f"{bvh_name}_normalized_pose_features.npz",
        f"*_{bvh_name}_normalized_pose_features.npz"
    ]
    
    ind_npz_path = None
    for pattern in possible_names:
        matches = list(Path(output_dir).glob(pattern))
        if matches:
            ind_npz_path = matches[0]
            break
    
    if ind_npz_path is None or not ind_npz_path.exists():
        raise FileNotFoundError(
            f"Individual NPZ not found for {bvh_name}. "
            f"Looked for: {possible_names}"
        )
    
    print(f"Loading data from: {ind_npz_path}")
    data = np.load(ind_npz_path, allow_pickle=True)
    
    # Load the ORIGINAL (unnormalized) d_pose for accurate reconstruction
    original_d_pose = data['original_d_pose']
    frame_time = data['frame_time'].item()
    joint_order = list(data['joint_order'])
    
    num_frames = original_d_pose.shape[0]
    num_joints = data['num_joints'].item()
    num_rot_joints = data['num_rot_joints'].item()
    
    # Parse BVH for hierarchy (offsets and structure)
    hierarchy, _, _, _, _ = parse_bvh(first_bvh_path)
    
    # Rotating joint indices (exclude EndSites)
    # IMPORTANT: Must match the convention used in preprocessing (main.py uses '_EndSite')
    rot_joint_indices = [i for i, joint in enumerate(joint_order) 
                        if not joint.endswith('_EndSite')]
    
    # Verify against saved rot_joint_indices if available
    if 'rot_joint_indices' in data.files:
        saved_rot_indices = list(data['rot_joint_indices'])
        if saved_rot_indices != rot_joint_indices:
            print(f"⚠ WARNING: Computed rot_joint_indices differs from saved!")
            print(f"  Computed: {rot_joint_indices[:10]}... (first 10)")
            print(f"  Saved:    {saved_rot_indices[:10]}... (first 10)")
            print(f"  Using saved rot_joint_indices for consistency")
            rot_joint_indices = saved_rot_indices
    
    # Debug: Print joint order and arm joints for verification
    if debug_joints:
        print(f"\nJoint order verification:")
        print(f"  Total joints: {len(joint_order)}")
        print(f"  Rotating joints: {len(rot_joint_indices)} (expected: {num_rot_joints})")
        
        # Find arm-related joints
        arm_joints = [(i, joint) for i, joint in enumerate(joint_order) 
                      if any(keyword in joint.lower() for keyword in 
                            ['arm', 'shoulder', 'elbow', 'wrist', 'hand', 'clavicle'])]
        if arm_joints:
            print(f"\n  Arm-related joints:")
            for idx, joint_name in arm_joints:
                is_rotating = idx in rot_joint_indices
                if is_rotating:
                    rot_idx = rot_joint_indices.index(idx)
                    print(f"    [{idx:2d}] {joint_name:30s} ROT (rot_idx: {rot_idx})")
                else:
                    print(f"    [{idx:2d}] {joint_name:30s} END")
    
    assert len(rot_joint_indices) == num_rot_joints, \
        f"Mismatch: {len(rot_joint_indices)} rotating joints found, expected {num_rot_joints}. " \
        f"Check EndSite naming convention (expected '_EndSite')"
    
    # Reconstruct all positions from 6D rotations
    print(f"Reconstructing {num_frames} frames...")
    all_positions = np.zeros((num_frames, num_joints, 3))
    
    # Verify rotation mapping for first frame (debug)
    debug_frame = 0
    rot_6d_debug = original_d_pose[debug_frame, :num_rot_joints * 6].reshape(num_rot_joints, 6)
    
    # Check for potential left/right arm rotation issues
    left_arm_rot_indices = []
    right_arm_rot_indices = []
    for ri, ji in enumerate(rot_joint_indices):
        joint_name = joint_order[ji].lower()
        if any(keyword in joint_name for keyword in ['leftarm', 'leftshoulder', 'leftelbow', 
                                                      'leftwrist', 'lefthand', 'left_arm', 
                                                      'left_shoulder', 'left_elbow', 'left_wrist', 
                                                      'left_hand', 'l_arm', 'l_shoulder', 
                                                      'l_elbow', 'l_wrist', 'l_hand']):
            left_arm_rot_indices.append((ri, ji, joint_order[ji]))
        elif any(keyword in joint_name for keyword in ['rightarm', 'rightshoulder', 'rightelbow',
                                                        'rightwrist', 'righthand', 'right_arm',
                                                        'right_shoulder', 'right_elbow', 'right_wrist',
                                                        'right_hand', 'r_arm', 'r_shoulder',
                                                        'r_elbow', 'r_wrist', 'r_hand']):
            right_arm_rot_indices.append((ri, ji, joint_order[ji]))
    
    if left_arm_rot_indices and right_arm_rot_indices and debug_joints:
        print(f"\n  Left/Right arm rotation mapping (first frame):")
        print(f"    Left arm joints:  {len(left_arm_rot_indices)}")
        print(f"    Right arm joints: {len(right_arm_rot_indices)}")
        if len(left_arm_rot_indices) == len(right_arm_rot_indices):
            print(f"    ✓ Symmetric arm structure detected")
            # Check if rotation magnitudes are similar (should be for symmetric motion)
            for (l_ri, l_ji, l_name), (r_ri, r_ji, r_name) in zip(left_arm_rot_indices, right_arm_rot_indices):
                l_6d = rot_6d_debug[l_ri]
                r_6d = rot_6d_debug[r_ri]
                l_mag = np.linalg.norm(l_6d)
                r_mag = np.linalg.norm(r_6d)
                print(f"      {l_name:20s} (rot_idx {l_ri:2d}) vs {r_name:20s} (rot_idx {r_ri:2d}): "
                      f"mag {l_mag:.3f} vs {r_mag:.3f}")
        else:
            print(f"    ⚠ Asymmetric arm structure - may indicate indexing issue")
    
    for f in range(num_frames):
        # Extract 6D rotations for this frame
        rot_6d_f = original_d_pose[f, :num_rot_joints * 6].reshape(num_rot_joints, 6)
        
        # Convert to local rotation matrices
        local_rots_f = np.zeros((num_joints, 3, 3))
        local_rots_f[:] = np.eye(3)  # Identity for EndSites
        
        for ri, ji in enumerate(rot_joint_indices):
            sixd = rot_6d_f[ri]
            mat = sixd_to_rotation(sixd)
            
            # Verify rotation matrix is valid (orthonormal)
            if f == 0 and ri < 5 and debug_joints:  # Check first few joints in first frame
                det = np.linalg.det(mat)
                is_ortho = np.allclose(mat @ mat.T, np.eye(3), atol=1e-5)
                if not is_ortho or abs(det - 1.0) > 0.01:
                    print(f"    ⚠ Warning: Invalid rotation matrix for joint {joint_order[ji]} "
                          f"(rot_idx {ri}): det={det:.6f}, ortho={is_ortho}")
            
            local_rots_f[ji] = mat
        
        # Forward kinematics to get positions
        positions_f = compute_fk_from_local_rots(hierarchy, joint_order, local_rots_f)
        all_positions[f] = positions_f
    
    # Optionally restore root translation from original BVH
    if restore_root_translation:
        print("Extracting root translation from BVH file...")
        try:
            root_translations = extract_root_translation(first_bvh_path, num_frames)
            # Apply root translation to all joints (centered motion + original root position)
            for f in range(num_frames):
                # Root translation affects all joints equally (global translation)
                all_positions[f] += root_translations[f]
            print(f"✓ Root translation restored (range: X[{root_translations[:, 0].min():.2f}, {root_translations[:, 0].max():.2f}], "
                  f"Y[{root_translations[:, 1].min():.2f}, {root_translations[:, 1].max():.2f}], "
                  f"Z[{root_translations[:, 2].min():.2f}, {root_translations[:, 2].max():.2f}])")
        except Exception as e:
            print(f"⚠ Warning: Could not extract root translation from BVH: {e}")
            print("  Continuing with centered motion (root at origin)")
    else:
        print("Using centered motion (root translation removed)")
    
    # Verify reconstruction if requested and centered_positions available
    # Note: Verification only works for centered motion (without root translation)
    if verify and not restore_root_translation and 'centered_positions' in data.files:
        centered_positions = data['centered_positions']
        diff = np.abs(all_positions - centered_positions)
        max_error = np.max(diff)
        mean_error = np.mean(diff)
        print(f"Reconstruction verification:")
        print(f"  Max error: {max_error:.6f}")
        print(f"  Mean error: {mean_error:.6f}")
        if max_error > 0.01:
            print(f"  WARNING: Reconstruction error is high! Check 6D conversion.")
        else:
            print(f"  ✓ Reconstruction matches centered positions")
    elif verify and restore_root_translation:
        print("  Note: Verification skipped (root translation restored - comparing against original BVH)")
    
    # Build bone list from hierarchy
    bones = []
    joint_to_idx = {joint: i for i, joint in enumerate(joint_order)}
    for joint in joint_order:
        j_idx = joint_to_idx[joint]
        if joint in hierarchy and 'children' in hierarchy[joint]:
            for child in hierarchy[joint]['children']:
                if child in joint_to_idx:
                    c_idx = joint_to_idx[child]
                    bones.append((j_idx, c_idx))
    
    bone_groups = categorize_bones(joint_order, bones)
    
    return all_positions, bone_groups, frame_time, joint_order, first_bvh_path

def animate_skeleton(frame, all_positions, bone_groups, ax, title, limits, num_frames, 
                     root_trajectory, show_trajectory):
    """Render a single frame of the skeleton animation."""
    ax.clear()
    
    # Color scheme - modern and vibrant
    colors = {
        'spine': '#FF6B6B',      # Coral red
        'left_arm': '#4ECDC4',   # Turquoise
        'right_arm': '#45B7D1',  # Sky blue
        'left_leg': '#FFA07A',   # Light salmon
        'right_leg': '#FFD93D',  # Yellow
        'other': '#95E1D3'       # Mint
    }
    
    # Draw ground plane (subtle grid)
    ground_z = limits['z'][0]
    xx, yy = np.meshgrid(
        np.linspace(limits['x'][0], limits['x'][1], 10),
        np.linspace(limits['y'][0], limits['y'][1], 10)
    )
    zz = np.ones_like(xx) * ground_z
    ax.plot_surface(xx, yy, zz, alpha=0.08, color='gray', linewidth=0.3, 
                    edgecolors='gray', antialiased=True)
    
    # Draw root trajectory if requested
    if show_trajectory and frame > 0:
        traj = root_trajectory[:frame+1]
        ax.plot(traj[:, 0], traj[:, 1], traj[:, 2], 
               'k-', linewidth=1.5, alpha=0.4, label='Root path')
        # Mark current position
        ax.scatter([traj[frame, 0]], [traj[frame, 1]], [traj[frame, 2]], 
                  c='red', s=100, marker='o', edgecolors='white', linewidths=2)
    
    # Draw bones by category
    for category, bone_list in bone_groups.items():
        color = colors.get(category, '#95E1D3')
        linewidth = 4.5 if category == 'spine' else 3.5
        
        for parent_idx, child_idx in bone_list:
            p_pos = all_positions[frame, parent_idx]
            c_pos = all_positions[frame, child_idx]
            
            # Main bone with rounded caps
            ax.plot([p_pos[0], c_pos[0]], 
                   [p_pos[1], c_pos[1]], 
                   [p_pos[2], c_pos[2]], 
                   color=color, linewidth=linewidth, alpha=0.9, 
                   solid_capstyle='round', zorder=2)
            
            # Subtle shadow on ground
            ax.plot([p_pos[0], c_pos[0]], 
                   [p_pos[1], c_pos[1]], 
                   [ground_z, ground_z], 
                   color='black', linewidth=1, alpha=0.15, zorder=1)
    
    # Draw joints
    # positions = all_positions[frame]
    
    # # Root joint (larger, distinctive)
    # ax.scatter([positions[0, 0]], [positions[0, 1]], [positions[0, 2]], 
    #           c='#FF1744', s=180, edgecolors='white', linewidths=2.5, 
    #           alpha=1.0, depthshade=True, zorder=3)
    
    # Other joints
    # ax.scatter(positions[1:, 0], positions[1:, 1], positions[1:, 2], 
    #           c='#FFFFFF', s=90, edgecolors='#333333', linewidths=1.5, 
    #           alpha=0.95, depthshade=True, zorder=3)
    
    # # Joint shadows
    # ax.scatter(positions[:, 0], positions[:, 1], 
    #           np.ones(len(positions)) * ground_z,
    #           c='black', s=25, alpha=0.12, zorder=1)
    
    # Apply limits
    ax.set_xlim(limits['x'])
    ax.set_ylim(limits['y'])
    ax.set_zlim(limits['z'])
    
    # Styling
    ax.set_xlabel('X', fontsize=11, labelpad=10)
    ax.set_ylabel('Y', fontsize=11, labelpad=10)
    ax.set_zlabel('Z (Height)', fontsize=11, labelpad=10)
    ax.set_title(f"{title}\nFrame {frame + 1}/{num_frames}", 
                fontsize=13, pad=15, fontweight='bold')
    
    # Clean look
    ax.grid(False)
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.xaxis.pane.set_edgecolor('lightgray')
    ax.yaxis.pane.set_edgecolor('lightgray')
    ax.zaxis.pane.set_edgecolor('lightgray')
    ax.xaxis.pane.set_alpha(0.1)
    ax.yaxis.pane.set_alpha(0.1)
    ax.zaxis.pane.set_alpha(0.1)
    
    # Equal aspect ratio
    ax.set_box_aspect([1, 1, 1])
    
    # Dynamic camera rotation
    azim = 45 + (frame / num_frames) * 360
    ax.view_init(elev=15, azim=azim)
    
    # Background
    ax.set_facecolor('#F8F9FA')

def rotation_matrix_to_euler_zyx(rot_matrix):
    """Convert 3x3 rotation matrix to ZYX Euler angles in degrees."""
    # scipy uses 'ZYX' order by default
    rot = R.from_matrix(rot_matrix)
    euler_rad = rot.as_euler('ZYX', degrees=False)
    euler_deg = np.degrees(euler_rad)
    return euler_deg  # Returns [Z, Y, X] in degrees

def reconstruct_bvh_from_processed(output_dir, bvh_path, output_bvh_path, 
                                   restore_root_translation=False):
    """
    Reconstruct BVH file from processed data.
    
    Steps:
    1. Load 6D rotations from processed NPZ
    2. Convert 6D → rotation matrices → local rotations
    3. Convert local rotations to Euler angles (ZYX)
    4. Add root translation if needed
    5. Write BVH using bvhio
    
    Args:
        output_dir: Directory containing processed NPZ files
        bvh_path: Original BVH path (for hierarchy structure)
        output_bvh_path: Path to save reconstructed BVH
        restore_root_translation: If True, restore root translation from original BVH
    """
    # Note: We write BVH manually, but bvhio could be used for validation
    # if BVHIO_AVAILABLE:
    #     # Could use bvhio for validation or alternative writing method
    
    print(f"Reconstructing BVH from processed data...")
    print(f"  Output: {output_bvh_path}")
    
    # Load processed data
    summary_path = Path(output_dir) / "batch_summary.npz"
    if not summary_path.exists():
        raise FileNotFoundError(f"batch_summary.npz not found in {output_dir}")
    
    summary = np.load(summary_path, allow_pickle=True)
    first_bvh_path = bvh_path or summary['bvh_paths'][0]
    bvh_name = Path(first_bvh_path).stem
    
    # Find corresponding NPZ file
    possible_names = [
        f"{bvh_name}_normalized_pose_features.npz",
        f"*_{bvh_name}_normalized_pose_features.npz"
    ]
    
    ind_npz_path = None
    for pattern in possible_names:
        matches = list(Path(output_dir).glob(pattern))
        if matches:
            ind_npz_path = matches[0]
            break
    
    if ind_npz_path is None or not ind_npz_path.exists():
        raise FileNotFoundError(
            f"Individual NPZ not found for {bvh_name}. "
            f"Looked for: {possible_names}"
        )
    
    print(f"Loading data from: {ind_npz_path}")
    data = np.load(ind_npz_path, allow_pickle=True)
    
    # Load original (unnormalized) d_pose
    original_d_pose = data['original_d_pose']
    frame_time = data['frame_time'].item()
    joint_order = list(data['joint_order'])
    
    num_frames = original_d_pose.shape[0]
    num_joints = data['num_joints'].item()
    num_rot_joints = data['num_rot_joints'].item()
    
    # Parse original BVH for hierarchy structure
    hierarchy, channels_order, _, _, _ = parse_bvh(first_bvh_path)
    root_name = next(k for k, v in hierarchy.items() if v['parent'] is None)
    
    # Get rotating joint indices
    rot_joint_indices = [i for i, joint in enumerate(joint_order) 
                        if not joint.endswith('_EndSite')]
    
    if 'rot_joint_indices' in data.files:
        saved_rot_indices = list(data['rot_joint_indices'])
        if len(saved_rot_indices) == len(rot_joint_indices):
            # Use saved indices for consistency
            rot_joint_indices = saved_rot_indices
    
    assert len(rot_joint_indices) == num_rot_joints, \
        f"Mismatch: {len(rot_joint_indices)} rotating joints found, expected {num_rot_joints}"
    
    # Extract root translation if needed
    root_translations = None
    if restore_root_translation:
        print("Extracting root translation from original BVH...")
        try:
            root_translations = extract_root_translation(first_bvh_path, num_frames)
            print(f"✓ Root translation extracted")
        except Exception as e:
            print(f"⚠ Warning: Could not extract root translation: {e}")
            print("  Continuing without root translation")
            root_translations = np.zeros((num_frames, 3))
    else:
        root_translations = np.zeros((num_frames, 3))
    
    # Reconstruct local rotations for all frames
    print(f"Reconstructing local rotations for {num_frames} frames...")
    local_rotations = {}  # joint_name -> list of (num_frames, 3, 3) rotation matrices
    
    for ji, joint_name in enumerate(joint_order):
        if ji in rot_joint_indices:
            # This joint has rotation
            ri = rot_joint_indices.index(ji)
            local_rots = np.zeros((num_frames, 3, 3))
            
            for f in range(num_frames):
                # Extract 6D rotation
                rot_6d_f = original_d_pose[f, :num_rot_joints * 6].reshape(num_rot_joints, 6)
                sixd = rot_6d_f[ri]
                
                # Convert to rotation matrix
                rot_matrix = sixd_to_rotation(sixd)
                local_rots[f] = rot_matrix
            
            local_rotations[joint_name] = local_rots
        else:
            # EndSite or non-rotating joint - identity rotation
            local_rotations[joint_name] = np.tile(np.eye(3), (num_frames, 1, 1))
    
    # Convert local rotations to Euler angles (ZYX order)
    print("Converting rotations to Euler angles (ZYX)...")
    euler_angles = {}  # joint_name -> (num_frames, 3) [Z, Y, X] in degrees
    
    for joint_name in joint_order:
        local_rots = local_rotations[joint_name]
        eulers = np.zeros((num_frames, 3))
        
        for f in range(num_frames):
            euler_deg = rotation_matrix_to_euler_zyx(local_rots[f])
            eulers[f] = euler_deg
        
        euler_angles[joint_name] = eulers
    
    # Build BVH structure manually
    # Note: We write BVH directly instead of using bvhio for simplicity
    # bvhio could be used for validation or alternative writing methods
    print("Building BVH structure...")
    
    # Build hierarchy string and motion data
    bvh_lines = []
    bvh_lines.append("HIERARCHY")
    
    # Recursive function to build hierarchy
    def build_hierarchy(joint_name, indent_level=0):
        indent = "  " * indent_level
        joint_info = hierarchy[joint_name]
        
        # Determine if root or joint
        if joint_info['parent'] is None:
            bvh_lines.append(f"{indent}ROOT {joint_name}")
        else:
            bvh_lines.append(f"{indent}JOINT {joint_name}")
        
        bvh_lines.append(f"{indent}{{")
        
        # Offset
        offset = joint_info['offset']
        bvh_lines.append(f"{indent}  OFFSET {offset[0]:.6f} {offset[1]:.6f} {offset[2]:.6f}")
        
        # Channels
        channels = channels_order.get(joint_name, [])
        if channels:
            channel_str = " ".join(channels)
            bvh_lines.append(f"{indent}  CHANNELS {len(channels)} {channel_str}")
        
        # Recursively add children
        for child in joint_info['children']:
            build_hierarchy(child, indent_level + 1)
        
        bvh_lines.append(f"{indent}}}")
    
    # Build hierarchy
    build_hierarchy(root_name)
    
    # Add motion section
    bvh_lines.append("")
    bvh_lines.append("MOTION")
    bvh_lines.append(f"Frames: {num_frames}")
    bvh_lines.append(f"Frame Time: {frame_time:.6f}")
    
    # Build motion data for each frame
    channel_start = compute_channel_starts(hierarchy, channels_order, root_name)
    
    print("Writing motion data...")
    for f in range(num_frames):
        frame_data = []
        
        # Traverse joints in order (pre-order traversal)
        def collect_frame_data(joint_name):
            channels = channels_order.get(joint_name, [])
            
            for channel in channels:
                channel_lower = channel.lower()
                
                if 'position' in channel_lower:
                    # Root translation (only root has position channels)
                    # Channel names: Xposition, Yposition, Zposition
                    if 'xposition' in channel_lower:
                        frame_data.append(root_translations[f, 0])
                    elif 'yposition' in channel_lower:
                        frame_data.append(root_translations[f, 1])
                    elif 'zposition' in channel_lower:
                        frame_data.append(root_translations[f, 2])
                    else:
                        # Fallback: assume order X, Y, Z
                        pos_channels = [c for c in channels if 'position' in c.lower()]
                        pos_idx = pos_channels.index(channel)
                        if pos_idx < 3:
                            frame_data.append(root_translations[f, pos_idx])
                        else:
                            frame_data.append(0.0)  # Default if more than 3 position channels
                            
                elif 'rotation' in channel_lower:
                    # Rotation channel
                    # Euler angles are in [Z, Y, X] order
                    euler = euler_angles[joint_name][f]  # [Z, Y, X] in degrees
                    
                    # Channel names: Zrotation, Yrotation, Xrotation (BVH standard ZYX order)
                    if 'zrotation' in channel_lower:
                        frame_data.append(euler[0])  # Z
                    elif 'yrotation' in channel_lower:
                        frame_data.append(euler[1])  # Y
                    elif 'xrotation' in channel_lower:
                        frame_data.append(euler[2])  # X
                    else:
                        # Fallback: assume order Z, Y, X
                        rot_channels = [c for c in channels if 'rotation' in c.lower()]
                        rot_idx = rot_channels.index(channel)
                        if rot_idx < 3:
                            frame_data.append(euler[rot_idx])
                        else:
                            frame_data.append(0.0)  # Default if more than 3 rotation channels
            
            # Recursively process children
            for child in hierarchy[joint_name]['children']:
                collect_frame_data(child)
        
        collect_frame_data(root_name)
        
        # Write frame data
        frame_str = " ".join(f"{val:.6f}" for val in frame_data)
        bvh_lines.append(frame_str)
    
    # Write BVH file
    output_path = Path(output_bvh_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        f.write("\n".join(bvh_lines))
    
    print(f"✓ BVH reconstructed and saved to: {output_bvh_path}")
    print(f"  Frames: {num_frames}")
    print(f"  Frame time: {frame_time:.6f}s")
    print(f"  Joints: {num_joints}")
    if restore_root_translation and root_translations is not None:
        print(f"  Root translation: restored")
    else:
        print(f"  Root translation: centered (at origin)")

def main():
    parser = argparse.ArgumentParser(
        description="Enhanced 3D skeleton visualization with correct motion reconstruction and BVH reconstruction"
    )
    parser.add_argument("--output_dir", required=True, 
                       help="Path to output directory with batch_summary.npz")
    parser.add_argument("--bvh_path", default=None, 
                       help="Specific BVH path to visualize (overrides first)")
    parser.add_argument("--save_path", default=None, 
                       help="Path to save animation (e.g., animation.gif)")
    parser.add_argument("--dpi", type=int, default=100, 
                       help="DPI for saved animation")
    parser.add_argument("--no_verify", action="store_true",
                       help="Skip reconstruction verification")
    parser.add_argument("--show_trajectory", action="store_true",
                       help="Show root joint trajectory path")
    parser.add_argument("--restore_root_translation", action="store_true",
                       help="Restore original root translation from BVH file (reconstructs full motion path)")
    parser.add_argument("--debug_joints", action="store_true",
                       help="Print detailed joint order and rotation mapping information")
    parser.add_argument("--reconstruct_bvh", default=None,
                       help="Reconstruct BVH file from processed data and save to this path")
    args = parser.parse_args()
    
    output_dir = Path(args.output_dir)
    
    if not (output_dir / "batch_summary.npz").exists():
        print(f"Error: batch_summary.npz not found in {output_dir}")
        print("Please ensure preprocessing has completed successfully.")
        return
    
    # If reconstructing BVH, do that and exit
    if args.reconstruct_bvh:
        try:
            reconstruct_bvh_from_processed(
                output_dir, args.bvh_path, args.reconstruct_bvh,
                restore_root_translation=args.restore_root_translation
            )
            print("✓ BVH reconstruction complete!")
            return
        except Exception as e:
            print(f"Error during BVH reconstruction: {e}")
            import traceback
            traceback.print_exc()
            return

    try:
        all_positions, bone_groups, frame_time, joint_order, bvh_path = load_and_reconstruct(
            output_dir, args.bvh_path, verify=not args.no_verify, 
            restore_root_translation=args.restore_root_translation,
            debug_joints=args.debug_joints)
    except Exception as e:
        print(f"Error during data loading/reconstruction: {e}")
        import traceback
        traceback.print_exc()
        return
    
    num_frames = all_positions.shape[0]
    title = f"{Path(bvh_path).stem}"
    
    # Extract root trajectory for visualization
    root_trajectory = all_positions[:, 0, :]  # (num_frames, 3)
    
    # Calculate limits with good padding
    min_coords = np.min(all_positions, axis=(0, 1))
    max_coords = np.max(all_positions, axis=(0, 1))
    center = (min_coords + max_coords) / 2
    span = np.max(max_coords - min_coords) * 1.4
    
    limits = {
        'x': [center[0] - span/2, center[0] + span/2],
        'y': [center[1] - span/2, center[1] + span/2],
        'z': [center[2] - span/2, center[2] + span/2],
    }
    
    print(f"\nAnimation info:")
    print(f"  Frames: {num_frames}")
    print(f"  Frame time: {frame_time:.4f}s")
    print(f"  FPS: {1.0/frame_time:.2f}")
    print(f"  Duration: {num_frames * frame_time:.2f}s")
    print(f"  Joints: {len(joint_order)}")

    # Create figure
    fig = plt.figure(figsize=(12, 10), facecolor='white')
    ax = fig.add_subplot(111, projection='3d')
    
    interval_ms = max(1, int(frame_time * 1000))
    
    ani = FuncAnimation(
        fig, animate_skeleton, frames=num_frames,
        fargs=(all_positions, bone_groups, ax, title, limits, num_frames, 
               root_trajectory, args.show_trajectory),
        interval=interval_ms,
        repeat=True, blit=False
    )
    
    if args.save_path:
        print(f"\nSaving animation to {args.save_path}...")
        try:
            ani.save(args.save_path, writer=PillowWriter(fps=1.0/frame_time), 
                    dpi=args.dpi)
            print("✓ Animation saved successfully.")
        except Exception as e:
            print(f"✗ Error saving animation: {e}")
            print("You may need to install 'Pillow' for GIF or 'ffmpeg' for MP4.")
    else:
        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    main()