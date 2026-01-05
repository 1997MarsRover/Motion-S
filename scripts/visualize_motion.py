#!/usr/bin/env python3
"""
Visualize motion from .npy feature files as skeleton animation video.

Takes motion features (668D) and produces an animated video of the skeleton.
Uses the same reconstruction logic as test_rvq_vae.py.

Usage:
    python scripts/visualize_motion.py \
        --input generated_motion.npy \
        --output generated_motion.mp4 \
        --bvh_path dataset/sentence_0001/sentence_0001.bvh
        
    # If motion is normalized, provide normalization stats:
    python scripts/visualize_motion.py \
        --input generated_motion.npy \
        --output generated_motion.mp4 \
        --norm_path data/motion-s_feats/normalization.npz
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter, PillowWriter
from mpl_toolkits.mplot3d import Axes3D
from pathlib import Path
import sys

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

# Import reconstruction functions from test_rvq_vae
from quantization.test_rvq_vae import (
    reconstruct_positions_from_motion_process_features,
    infer_num_joints_from_feature_dim
)

# Try to import pymotion
try:
    from pymotion.io.bvh import BVH
    PYMOTION_AVAILABLE = True
except ImportError:
    PYMOTION_AVAILABLE = False
    print("Warning: pymotion not found. Install with: pip install pymotion")


def find_reference_bvh():
    """Find a reference BVH file for skeleton structure."""
    possible_paths = [
        # Common locations
        "dataset/sentence_0001/sentence_0001.bvh",
        "dataset/sentence_0002/sentence_0002.bvh",
        "motion-s/War.bvh",
        "motion-s/A lot.bvh",
        # Absolute paths
        "/home/anthony_signvrse/KaggleXsignvrse/dataset/sentence_0001/sentence_0001.bvh",
        "/home/anthony_signvrse/KaggleXsignvrse/motion-s/War.bvh",
    ]
    
    for path in possible_paths:
        if Path(path).exists():
            return path
    
    # Try to find any BVH in dataset folder
    dataset_path = Path("dataset")
    if dataset_path.exists():
        bvh_files = list(dataset_path.glob("**/*.bvh"))
        if bvh_files:
            return str(bvh_files[0])
    
    return None


def load_motion_features(input_path, norm_path=None):
    """
    Load motion features from .npy file.
    
    Args:
        input_path: Path to .npy file
        norm_path: Optional path to normalization.npz for denormalization
        
    Returns:
        features: (N, D) numpy array of motion features
    """
    features = np.load(input_path)
    
    if len(features.shape) != 2:
        raise ValueError(f"Expected 2D array, got shape {features.shape}")
    
    print(f"Loaded motion: {features.shape[0]} frames, {features.shape[1]} features")
    
    # Check if denormalization is needed
    if norm_path is not None:
        norm_data = np.load(norm_path)
        mean = norm_data['mean']
        std = norm_data['std']
        
        # Denormalize: x = x_norm * std + mean
        features = features * std + mean
        print(f"Denormalized using stats from {norm_path}")
    
    return features


def get_bone_connections(joint_hierarchy):
    """Get list of (parent, child) bone connections."""
    bones = []
    for child_idx, parent_idx in joint_hierarchy.items():
        if parent_idx is not None and parent_idx >= 0:
            bones.append((parent_idx, child_idx))
    return bones


def create_animation(positions, joint_hierarchy, joint_names, output_path, 
                    fps=30, title="Motion Visualization"):
    """
    Create animated video of skeleton motion.
    
    Args:
        positions: (N, J, 3) array of joint positions
        joint_hierarchy: Dict mapping child_idx -> parent_idx
        joint_names: List of joint names
        output_path: Path to save video
        fps: Frames per second
        title: Title for the animation
    """
    num_frames = positions.shape[0]
    num_joints = positions.shape[1]
    
    print(f"Creating animation: {num_frames} frames at {fps} fps")
    print(f"Duration: {num_frames / fps:.2f} seconds")
    
    # Get bone connections
    bones = get_bone_connections(joint_hierarchy)
    
    # Calculate global bounds for consistent view
    min_vals = np.min(positions, axis=(0, 1))
    max_vals = np.max(positions, axis=(0, 1))
    center = (min_vals + max_vals) / 2
    max_range = np.max(max_vals - min_vals)
    limit = max_range * 0.6  # Add buffer
    
    # Create figure
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # Style settings - white background
    ax.set_facecolor('white')
    fig.patch.set_facecolor('white')
    
    # Initialize plot elements - smaller joints for finger visibility
    joint_scatter = ax.scatter([], [], [], c='#e74c3c', s=8, alpha=0.9)
    bone_lines = []
    for _ in bones:
        line, = ax.plot([], [], [], c='#2c3e50', lw=1.5, alpha=0.9)
        bone_lines.append(line)
    
    # Frame counter text
    frame_text = ax.text2D(0.02, 0.95, '', transform=ax.transAxes, 
                           color='black', fontsize=12, fontweight='bold')
    
    def init():
        """Initialize animation."""
        ax.set_xlim(center[0] - limit, center[0] + limit)
        ax.set_ylim(center[2] - limit, center[2] + limit)  # Z as depth
        ax.set_zlim(center[1] - limit, center[1] + limit)  # Y as up
        
        ax.set_xlabel('X', color='black')
        ax.set_ylabel('Z', color='black')
        ax.set_zlabel('Y', color='black')
        ax.tick_params(colors='black')
        
        # Light grid on white background
        ax.grid(True, alpha=0.3)
        ax.xaxis.pane.fill = True
        ax.yaxis.pane.fill = True
        ax.zaxis.pane.fill = True
        ax.xaxis.pane.set_facecolor('white')
        ax.yaxis.pane.set_facecolor('white')
        ax.zaxis.pane.set_facecolor('white')
        
        # Set fixed view angle (front view to see hands/fingers)
        ax.view_init(elev=10, azim=90)
        
        return [joint_scatter] + bone_lines + [frame_text]
    
    def update(frame):
        """Update animation for each frame."""
        pos = positions[frame]  # (J, 3)
        
        # Update joints - swap Y and Z for visualization (Y-up to Z-up)
        joint_scatter._offsets3d = (pos[:, 0], pos[:, 2], pos[:, 1])
        
        # Update bones
        for i, (parent_idx, child_idx) in enumerate(bones):
            parent_pos = pos[parent_idx]
            child_pos = pos[child_idx]
            bone_lines[i].set_data([parent_pos[0], child_pos[0]], 
                                   [parent_pos[2], child_pos[2]])  # X, Z
            bone_lines[i].set_3d_properties([parent_pos[1], child_pos[1]])  # Y as up
        
        # Update frame counter
        frame_text.set_text(f'Frame: {frame}/{num_frames-1}')
        
        # Fixed camera - no rotation
        # View is set in init() for consistent perspective
        
        return [joint_scatter] + bone_lines + [frame_text]
    
    # Create animation
    anim = FuncAnimation(fig, update, init_func=init, 
                        frames=num_frames, interval=1000/fps, blit=False)
    
    # Add title
    ax.set_title(title, color='black', fontsize=14, fontweight='bold', pad=20)
    
    # Save animation
    output_path = Path(output_path)
    
    if output_path.suffix.lower() == '.gif':
        print("Saving as GIF...")
        writer = PillowWriter(fps=fps)
        anim.save(str(output_path), writer=writer)
    else:
        print("Saving as MP4...")
        try:
            writer = FFMpegWriter(fps=fps, metadata={'title': title}, bitrate=2000)
            anim.save(str(output_path), writer=writer)
        except Exception as e:
            print(f"FFMpeg failed: {e}")
            print("Trying to save as GIF instead...")
            output_path = output_path.with_suffix('.gif')
            writer = PillowWriter(fps=fps)
            anim.save(str(output_path), writer=writer)
    
    plt.close()
    print(f"Saved animation to: {output_path}")
    return output_path


def create_frame_grid(positions, joint_hierarchy, output_path, 
                     num_frames=9, title="Motion Frames"):
    """
    Create a grid of frames showing the motion sequence.
    
    Args:
        positions: (N, J, 3) array of joint positions
        joint_hierarchy: Dict mapping child_idx -> parent_idx
        output_path: Path to save image
        num_frames: Number of frames to show in grid
        title: Title for the image
    """
    total_frames = positions.shape[0]
    frame_indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
    
    # Calculate grid size
    cols = min(3, num_frames)
    rows = (num_frames + cols - 1) // cols
    
    # Get bone connections
    bones = get_bone_connections(joint_hierarchy)
    
    # Calculate global bounds
    min_vals = np.min(positions, axis=(0, 1))
    max_vals = np.max(positions, axis=(0, 1))
    center = (min_vals + max_vals) / 2
    max_range = np.max(max_vals - min_vals)
    limit = max_range * 0.6
    
    # Create figure - white background
    fig = plt.figure(figsize=(5 * cols, 5 * rows))
    fig.patch.set_facecolor('white')
    
    for idx, frame_idx in enumerate(frame_indices):
        ax = fig.add_subplot(rows, cols, idx + 1, projection='3d')
        ax.set_facecolor('white')
        
        pos = positions[frame_idx]
        
        # Draw joints - smaller for finger visibility
        ax.scatter(pos[:, 0], pos[:, 2], pos[:, 1], 
                  c='#e74c3c', s=6, alpha=0.9)
        
        # Draw bones
        for parent_idx, child_idx in bones:
            parent_pos = pos[parent_idx]
            child_pos = pos[child_idx]
            ax.plot([parent_pos[0], child_pos[0]], 
                   [parent_pos[2], child_pos[2]],
                   [parent_pos[1], child_pos[1]], 
                   c='#2c3e50', lw=1.2, alpha=0.9)
        
        # Set limits
        ax.set_xlim(center[0] - limit, center[0] + limit)
        ax.set_ylim(center[2] - limit, center[2] + limit)
        ax.set_zlim(center[1] - limit, center[1] + limit)
        
        ax.set_title(f'Frame {frame_idx}', color='black', fontsize=10)
        ax.set_axis_off()
        ax.view_init(elev=10, azim=90)  # Front view for finger visibility
    
    plt.suptitle(title, color='black', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, facecolor='white', 
                bbox_inches='tight', pad_inches=0.5)
    plt.close()
    print(f"Saved frame grid to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Visualize motion from .npy feature files as skeleton animation."
    )
    parser.add_argument(
        "--input", "-i",
        required=True,
        help="Path to input .npy motion file"
    )
    parser.add_argument(
        "--output", "-o",
        default=None,
        help="Path to output video file (default: input_name.mp4)"
    )
    parser.add_argument(
        "--bvh_path",
        default=None,
        help="Path to reference BVH file for skeleton structure"
    )
    parser.add_argument(
        "--norm_path",
        default=None,
        help="Path to normalization.npz for denormalization (if motion is normalized)"
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=30,
        help="Frames per second for output video (default: 30)"
    )
    parser.add_argument(
        "--title",
        default=None,
        help="Title for the visualization"
    )
    parser.add_argument(
        "--grid",
        action="store_true",
        help="Also save a grid of frames as PNG"
    )
    parser.add_argument(
        "--grid_frames",
        type=int,
        default=9,
        help="Number of frames in grid (default: 9)"
    )
    
    args = parser.parse_args()
    
    # Validate pymotion
    if not PYMOTION_AVAILABLE:
        print("Error: pymotion is required for skeleton reconstruction")
        print("Install with: pip install pymotion")
        sys.exit(1)
    
    # Set default output path
    input_path = Path(args.input)
    if args.output is None:
        output_path = input_path.with_suffix('.mp4')
    else:
        output_path = Path(args.output)
    
    # Set default title
    if args.title is None:
        args.title = f"Motion: {input_path.stem}"
    
    # Find reference BVH
    bvh_path = args.bvh_path or find_reference_bvh()
    if bvh_path is None:
        print("Error: No reference BVH file found.")
        print("Please provide one with --bvh_path")
        sys.exit(1)
    print(f"Using reference BVH: {bvh_path}")
    
    # Load motion features
    try:
        features = load_motion_features(args.input, args.norm_path)
    except Exception as e:
        print(f"Error loading motion: {e}")
        sys.exit(1)
    
    # Reconstruct positions
    print("Reconstructing skeleton positions...")
    try:
        positions, joint_hierarchy, joint_names = reconstruct_positions_from_motion_process_features(
            features, bvh_path=bvh_path
        )
        print(f"Reconstructed: {positions.shape[0]} frames, {positions.shape[1]} joints")
    except Exception as e:
        print(f"Error reconstructing positions: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    # Create animation
    try:
        create_animation(
            positions, 
            joint_hierarchy, 
            joint_names,
            output_path,
            fps=args.fps,
            title=args.title
        )
    except Exception as e:
        print(f"Error creating animation: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    # Optionally create frame grid
    if args.grid:
        grid_path = output_path.with_name(f"{output_path.stem}_frames.png")
        create_frame_grid(
            positions,
            joint_hierarchy,
            grid_path,
            num_frames=args.grid_frames,
            title=args.title
        )
    
    print("\nDone!")


if __name__ == "__main__":
    main()

