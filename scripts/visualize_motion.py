#!/usr/bin/env python3
"""
Visualize motion from .npy feature files as skeleton animation video.

Takes motion features (668D) and produces an animated video of the skeleton.
Uses reconstruction logic compatible with motion_process.py format.

Usage:
    python scripts/visualize_motion.py \
        --input generated_motion.npy \
        --output generated_motion.mp4 \
        --bvh_path dataset/sentence_0001/sentence_0001.bvh
        
    # With normalization:
    python scripts/visualize_motion.py \
        --input generated_motion.npy \
        --output generated_motion.mp4 \
        --norm_path data/motion-s_feats/normalization.npz \
        --downsample 2
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter, PillowWriter
from mpl_toolkits.mplot3d import Axes3D
import torch





def qinv(q):
    assert q.shape[-1] == 4, 'q must be a tensor of shape (*, 4)'
    mask = torch.ones_like(q)
    mask[..., 1:] = -mask[..., 1:]
    return q * mask

def qrot(q, v):
    """
    Rotate vector(s) v about the rotation described by quaternion(s) q.
    Expects a tensor of shape (*, 4) for q and a tensor of shape (*, 3) for v,
    where * denotes any number of dimensions.
    Returns a tensor of shape (*, 3).
    """
    assert q.shape[-1] == 4
    assert v.shape[-1] == 3
    assert q.shape[:-1] == v.shape[:-1]

    original_shape = list(v.shape)
    # print(q.shape)
    q = q.contiguous().view(-1, 4)
    v = v.contiguous().view(-1, 3)

    qvec = q[:, 1:]
    uv = torch.cross(qvec, v, dim=1)
    uuv = torch.cross(qvec, uv, dim=1)
    return (v + 2 * (q[:, :1] * uv + uuv)).view(original_shape)

    
def qinv_np(q):
    assert q.shape[-1] == 4, 'q must be a tensor of shape (*, 4)'
    return qinv(torch.from_numpy(q).float()).numpy()


def qrot_np(q, v):
    q = torch.from_numpy(q).contiguous().float()
    v = torch.from_numpy(v).contiguous().float()
    return qrot(q, v).numpy()
# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    from pymotion.io.bvh import BVH
    PYMOTION_AVAILABLE = True
except ImportError:
    PYMOTION_AVAILABLE = False


# ============================================================================
# Motion Reconstruction Functions
# ============================================================================

def recover_root_rot_pos_motion_process(data):
    """
    Recover root rotation and position from motion_process.py format features.
    
    Feature layout: [r_velocity (1D), l_velocity (2D: X, Z), root_y (1D), ...]
    
    Args:
        data: (N, D) numpy array with motion_process.py format features
    
    Returns:
        r_rot_quat: (N, 4) root rotation quaternions
        r_pos: (N, 3) root positions
    """
    # Root rotation velocity (Y-axis angular velocity)
    rot_vel = data[:, 0:1]  # (N, 1)
    
    # Integrate velocity to get rotation angle
    r_rot_ang = np.zeros_like(rot_vel)
    r_rot_ang[1:] = rot_vel[:-1]
    r_rot_ang = np.cumsum(r_rot_ang / 2, axis=0)
    
    # Convert angle to quaternion (Y-axis rotation)
    # q = [cos(θ/2), 0, sin(θ/2), 0]
    r_rot_quat = np.zeros((data.shape[0], 4))
    r_rot_quat[:, 0] = np.cos(r_rot_ang[:, 0])  # w
    r_rot_quat[:, 2] = np.sin(r_rot_ang[:, 0])  # y
    
    # Root linear velocity (X, Z) in root-rotated space
    l_velocity = data[:, 1:3]  # (N, 2)
    
    # Recover root positions
    r_pos = np.zeros((data.shape[0], 3))
    r_pos[1:, [0, 2]] = l_velocity[:-1]
    
    # Convert from root-rotated to world space
    r_pos = qrot_np(qinv_np(r_rot_quat), r_pos)
    
    # Integrate to get absolute positions
    r_pos = np.cumsum(r_pos, axis=0)
    
    # Set Y position (directly stored)
    r_pos[:, 1] = data[:, 3]
    
    return r_rot_quat, r_pos




def infer_num_joints_from_feature_dim(feature_dim):
    """
    Infer number of joints from feature dimension.
    
    Format: D = 4 + joint_num*6 + joint_num*3 + joint_num*3 + 4
           D = 8 + joint_num*12
    """
    return (feature_dim - 8) // 12


def reconstruct_positions_from_motion_process_features(d_pose, bvh_path, num_joints=None):
    """
    Reconstruct 3D positions from motion_process.py format features.
    
    Feature layout:
    - [0:1] = root rotation velocity
    - [1:3] = root linear velocity (X, Z)
    - [3:4] = root height (Y)
    - [4:4+J*6] = joint rotations (6D, root-removed)
    - [4+J*6:4+J*9] = RIC positions (root-invariant)
    - [4+J*9:4+J*12] = joint velocities
    - [4+J*12:] = foot contacts (4D)
    
    Args:
        d_pose: (N, D) array of motion features
        bvh_path: Path to BVH file for hierarchy
        num_joints: Number of joints (if None, inferred from BVH)
    
    Returns:
        global_positions: (N, J, 3) array of joint positions
        joint_hierarchy: Dict mapping joint index to parent index
        joint_names: List of joint names
    """
    if not PYMOTION_AVAILABLE:
        raise ImportError("pymotion required. Install: pip install pymotion")
    
    # Load BVH for hierarchy
    bvh = BVH()
    bvh.load(bvh_path)
    _, _, parents, _, _, _ = bvh.get_data()
    joint_names = bvh.data['names']
    
    # Determine number of joints
    if num_joints is None:
        num_joints = len(joint_names)
    
    num_frames = d_pose.shape[0]
    
    # Recover root rotation and position
    r_rot_quat, r_pos = recover_root_rot_pos_motion_process(d_pose)
    
    # Extract RIC (Root-Invariant) positions
    ric_start = 4 + num_joints * 6
    ric_end = ric_start + num_joints * 3
    ric_data = d_pose[:, ric_start:ric_end]
    ric_positions = ric_data.reshape(num_frames, num_joints, 3)
    
    # Convert RIC to global positions
    # 1. Rotate by inverse root rotation
    r_rot_quat_expanded = np.repeat(
        np.expand_dims(r_rot_quat, axis=1), 
        num_joints, 
        axis=1
    )
    global_positions = qrot_np(qinv_np(r_rot_quat_expanded), ric_positions)
    
    # 2. Add root XZ translation
    global_positions[:, :, 0] += r_pos[:, 0:1]
    global_positions[:, :, 2] += r_pos[:, 2:3]
    
    # Build joint hierarchy
    joint_hierarchy = {
        ji: int(parents[ji]) if parents[ji] >= 0 else None
        for ji in range(num_joints)
    }
    
    return global_positions, joint_hierarchy, joint_names


# ============================================================================
# Utility Functions
# ============================================================================

def find_reference_bvh():
    """Find a reference BVH file for skeleton structure."""
    possible_paths = [
        "dataset/1433/1433.bvh",
        "dataset/sentence_0001/sentence_0001.bvh",
        "dataset/sentence_0002/sentence_0002.bvh",
        "motion-s/War.bvh",
        "motion-s/A lot.bvh",
        "/home/anthony_signvrse/KaggleXsignvrse/dataset/1433/1433.bvh",
    ]
    
    for path in possible_paths:
        if Path(path).exists():
            # Check if it's a valid BVH (has HIERARCHY)
            try:
                with open(path, 'r') as f:
                    content = f.read(100)
                    if "HIERARCHY" in content:
                        return path
            except:
                continue
    
    # Search dataset folder for any valid BVH
    dataset_path = Path("dataset")
    if dataset_path.exists():
        for bvh_file in dataset_path.glob("**/*.bvh"):
            try:
                with open(bvh_file, 'r') as f:
                    content = f.read(100)
                    if "HIERARCHY" in content:
                        return str(bvh_file)
            except:
                continue
    
    return None


def load_motion_features(input_path, norm_path=None):
    """
    Load and optionally denormalize motion features.
    
    Args:
        input_path: Path to .npy file
        norm_path: Optional path to normalization.npz
        
    Returns:
        features: (N, D) numpy array
    """
    features = np.load(input_path)
    
    if len(features.shape) != 2:
        raise ValueError(f"Expected 2D array, got shape {features.shape}")
    
    print(f"Loaded: {features.shape[0]} frames, {features.shape[1]} features")
    
    if norm_path is not None:
        norm_data = np.load(norm_path)
        features = features * norm_data['std'] + norm_data['mean']
        print(f"Denormalized using {norm_path}")
    
    return features


def get_bone_connections(joint_hierarchy):
    """Get list of (parent, child) bone connections."""
    return [
        (parent_idx, child_idx)
        for child_idx, parent_idx in joint_hierarchy.items()
        if parent_idx is not None and parent_idx >= 0
    ]


# ============================================================================
# Visualization Functions
# ============================================================================

def create_animation(positions, joint_hierarchy, joint_names, output_path, 
                    fps=30, title="Motion Visualization", tracking=True):
    """
    Create animated video of skeleton motion.
    
    Args:
        positions: (N, J, 3) array of joint positions
        joint_hierarchy: Dict mapping child -> parent indices
        joint_names: List of joint names
        output_path: Path to save video
        fps: Frames per second
        title: Video title
        tracking: If True, camera follows root joint
    """
    num_frames = positions.shape[0]
    bones = get_bone_connections(joint_hierarchy)
    
    print(f"Creating animation: {num_frames} frames at {fps} fps")
    
    # Calculate zoom based on skeleton size
    root_pos = positions[0, 0]
    dists = np.linalg.norm(positions[0] - root_pos, axis=1)
    radius = np.max(dists) * 1.5
    
    # Setup figure
    fig = plt.figure(figsize=(10, 8))
    fig.patch.set_facecolor('white')
    ax = fig.add_subplot(111, projection='3d')
    ax.set_facecolor('white')
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.set_zticklabels([])
    
    # Initialize plot elements
    joint_scatter = ax.scatter([], [], [], c='#c0392b', s=15, depthshade=True)
    bone_lines = [
        ax.plot([], [], [], c='#2980b9', lw=2, alpha=1.0)[0]
        for _ in bones
    ]
    frame_text = ax.text2D(0.05, 0.95, '', transform=ax.transAxes, 
                           color='#333333', fontsize=12, family='monospace')

    def init():
        ax.set_xlabel('X')
        ax.set_ylabel('Z')
        ax.set_zlabel('Y')
        ax.grid(False)
        ax.view_init(elev=15, azim=45)
        return [joint_scatter] + bone_lines + [frame_text]

    def update(frame):
        pos = positions[frame]
        
        # Update joints (X, Z, Y -> X, Y, Z for matplotlib)
        joint_scatter._offsets3d = (pos[:, 0], pos[:, 2], pos[:, 1])
        
        # Update bones
        for i, (parent_idx, child_idx) in enumerate(bones):
            p, c = pos[parent_idx], pos[child_idx]
            bone_lines[i].set_data([p[0], c[0]], [p[2], c[2]])
            bone_lines[i].set_3d_properties([p[1], c[1]])
        
        # Update camera
        if tracking:
            target = pos[0]
            center_x, center_z, center_y = target[0], target[2], target[1]
        else:
            center_x, center_z, center_y = 0, 0, 0
        
        ax.set_xlim(center_x - radius, center_x + radius)
        ax.set_ylim(center_z - radius, center_z + radius)
        ax.set_zlim(center_y - radius, center_y + radius)
        
        frame_text.set_text(f'Frame: {frame}/{num_frames-1}')
        return [joint_scatter] + bone_lines + [frame_text]

    anim = FuncAnimation(fig, update, init_func=init, 
                        frames=num_frames, interval=1000/fps, blit=False)
    ax.set_title(title, pad=20)
    
    # Save animation
    output_path = Path(output_path)
    print("Saving video...")
    
    if output_path.suffix.lower() == '.gif':
        writer = PillowWriter(fps=fps)
        anim.save(str(output_path), writer=writer)
    else:
        try:
            writer = FFMpegWriter(fps=fps, metadata={'title': title}, bitrate=3000)
            anim.save(str(output_path), writer=writer)
        except Exception as e:
            print(f"FFMpeg failed ({e}). Saving as GIF instead.")
            output_path = output_path.with_suffix('.gif')
            writer = PillowWriter(fps=fps)
            anim.save(str(output_path), writer=writer)
    
    plt.close()
    print(f"Saved: {output_path}")
    return output_path


def create_frame_grid(positions, joint_hierarchy, output_path, 
                     num_frames=9, title="Motion Frames"):
    """
    Create a grid of frames showing the motion sequence.
    """
    total_frames = positions.shape[0]
    frame_indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
    bones = get_bone_connections(joint_hierarchy)
    
    # Calculate grid dimensions
    cols = min(3, num_frames)
    rows = (num_frames + cols - 1) // cols
    
    # Calculate view bounds
    min_vals = np.min(positions, axis=(0, 1))
    max_vals = np.max(positions, axis=(0, 1))
    center = (min_vals + max_vals) / 2
    limit = np.max(max_vals - min_vals) * 0.6
    
    # Create figure
    fig = plt.figure(figsize=(5 * cols, 5 * rows))
    fig.patch.set_facecolor('white')
    
    for idx, frame_idx in enumerate(frame_indices):
        ax = fig.add_subplot(rows, cols, idx + 1, projection='3d')
        ax.set_facecolor('white')
        pos = positions[frame_idx]
        
        # Draw joints and bones
        ax.scatter(pos[:, 0], pos[:, 2], pos[:, 1], 
                  c='#e74c3c', s=6, alpha=0.9)
        
        for parent_idx, child_idx in bones:
            p, c = pos[parent_idx], pos[child_idx]
            ax.plot([p[0], c[0]], [p[2], c[2]], [p[1], c[1]], 
                   c='#2c3e50', lw=1.2, alpha=0.9)
        
        # Set view
        ax.set_xlim(center[0] - limit, center[0] + limit)
        ax.set_ylim(center[2] - limit, center[2] + limit)
        ax.set_zlim(center[1] - limit, center[1] + limit)
        ax.set_title(f'Frame {frame_idx}', color='black', fontsize=10)
        ax.set_axis_off()
        ax.view_init(elev=10, azim=90)
    
    plt.suptitle(title, color='black', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, facecolor='white', 
                bbox_inches='tight', pad_inches=0.5)
    plt.close()
    print(f"Saved frame grid: {output_path}")


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Visualize motion from .npy feature files as skeleton animation."
    )
    parser.add_argument("--input", "-i", required=True,
                       help="Path to input .npy motion file")
    parser.add_argument("--output", "-o", default=None,
                       help="Path to output video (default: input_name.mp4)")
    parser.add_argument("--bvh_path", default=None,
                       help="Path to reference BVH file")
    parser.add_argument("--norm_path", default=None,
                       help="Path to normalization.npz for denormalization")
    parser.add_argument("--fps", type=int, default=30,
                       help="Frames per second (default: 30)")
    parser.add_argument("--title", default=None,
                       help="Title for visualization")
    parser.add_argument("--grid", action="store_true",
                       help="Also save frame grid as PNG")
    parser.add_argument("--grid_frames", type=int, default=9,
                       help="Number of frames in grid (default: 9)")
    parser.add_argument("--downsample", type=int, default=1,
                       help="Downsample factor for faster rendering")
    parser.add_argument("--static_camera", action="store_true",
                       help="Use fixed camera instead of tracking")
    
    args = parser.parse_args()
    
    # Validate dependencies
    if not PYMOTION_AVAILABLE:
        print("Error: pymotion required. Install: pip install pymotion")
        sys.exit(1)
    
    # Setup paths
    input_path = Path(args.input)
    output_path = Path(args.output) if args.output else input_path.with_suffix('.mp4')
    title = args.title or f"Motion: {input_path.stem}"
    
    # Find BVH
    bvh_path = args.bvh_path or find_reference_bvh()
    if not bvh_path:
        print("Error: No BVH file found. Provide with --bvh_path")
        sys.exit(1)
    print(f"Using BVH: {bvh_path}")
    
    # Load and reconstruct
    try:
        features = load_motion_features(args.input, args.norm_path)
        print("Reconstructing skeleton positions...")
        positions, joint_hierarchy, joint_names = \
            reconstruct_positions_from_motion_process_features(features, bvh_path)
        
        print(f"Reconstructed: {positions.shape[0]} frames, {positions.shape[1]} joints")
        
        # Downsample if requested
        if args.downsample > 1:
            positions = positions[::args.downsample]
            print(f"Downsampled by {args.downsample}x to {positions.shape[0]} frames")
        
        # Create animation
        create_animation(positions, joint_hierarchy, joint_names, output_path,
                        fps=args.fps, title=title, tracking=not args.static_camera)
        
        # Optional frame grid
        if args.grid:
            grid_path = output_path.with_name(f"{output_path.stem}_frames.png")
            create_frame_grid(positions, joint_hierarchy, grid_path,
                            num_frames=args.grid_frames, title=title)
        
        print("\nDone!")
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()