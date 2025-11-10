import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import sys
from pathlib import Path

# Import pymotion for BVH loading and FK
try:
    import pymotion as pm
    from pymotion.rotations import ortho6d
    from pymotion.ops import skeleton
    from pymotion.io.bvh import BVH
    PYMOTION_AVAILABLE = True
except ImportError:
    PYMOTION_AVAILABLE = False
    print("Warning: pymotion not available. Install with: pip install pymotion")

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

def reconstruct_positions_from_dpose(d_pose, info, bvh_path):
    """
    Reconstruct positions from d_pose features using the original BVH hierarchy.
    Returns positions and joint hierarchy for proper skeleton visualization.
    """
    if not PYMOTION_AVAILABLE:
        raise ImportError("pymotion is required for position reconstruction")
    
    # Load BVH to get hierarchy
    bvh = BVH()
    bvh.load(bvh_path)
    _, _, parents, offsets, _, _ = bvh.get_data()
    joint_names = bvh.data['names']
    
    num_frames = d_pose.shape[0]
    num_joints = info['num_joints']
    num_rot_joints = info['num_rotating_joints']
    rot_joint_indices = info['rotating_joint_indices']
    
    # Extract 6D rotations
    rot_range = info['rot_6d_range']
    rot_6d_flat = d_pose[:, rot_range[0]:rot_range[1]]  # (N, num_rot_joints * 6)
    rot_6d = rot_6d_flat.reshape(num_frames, num_rot_joints, 6)  # (N, num_rot_joints, 6)
    
    # Convert 6D to quaternions using pymotion's ortho6d (same as extraction)
    # Create full 6D array for all joints (not just rotating ones)
    all_joints_6d = np.zeros((num_frames, num_joints, 6))
    
    for f in range(num_frames):
        for ri, ji in enumerate(rot_joint_indices):
            all_joints_6d[f, ji] = rot_6d[f, ri]
        # Set identity 6D for non-rotating joints (EndSites)
        # Identity 6D: first 3 = [1,0,0], last 3 = [0,1,0]
        for ji in range(num_joints):
            if ji not in rot_joint_indices:
                all_joints_6d[f, ji] = [1, 0, 0, 0, 1, 0]
    
    # Convert 6D to quaternions using pymotion's ortho6d.to_matrix
    # This ensures we use the exact same conversion as extraction
    from pymotion.rotations import quat
    
    # Convert frame by frame to avoid shape issues
    local_quaternions = np.zeros((num_frames, num_joints, 4))
    
    for f in range(num_frames):
        # Get 6D rotations for this frame
        frame_6d = all_joints_6d[f]  # (num_joints, 6)
        
        # Convert each joint's 6D to rotation matrix using pymotion
        # ortho6d.from_quat returns (N, J, 3, 2) shape, so we need to reshape
        for ji in range(num_joints):
            joint_6d = frame_6d[ji]  # (6,)
            
            # Reshape to (3, 2) format that ortho6d.to_matrix expects
            joint_6d_reshaped = joint_6d.reshape(3, 2)  # (3, 2)
            # Reshape to (1, 3, 2) for to_matrix
            joint_6d_for_matrix = joint_6d_reshaped.reshape(1, 3, 2)
            
            # Use pymotion's ortho6d.to_matrix for exact conversion
            rot_mat = ortho6d.to_matrix(joint_6d_for_matrix)  # (1, 3, 3)
            rot_mat = rot_mat[0]  # (3, 3)
            
            # Convert rotation matrix to quaternion using pymotion's quat module
            quat_wxyz = quat.from_matrix(rot_mat)  # (w, x, y, z)
            local_quaternions[f, ji] = quat_wxyz
    
    # Forward kinematics
    root_positions = np.zeros((num_frames, 3))  # Centered motion (root at origin)
    global_positions, _ = skeleton.fk(
        local_quaternions, root_positions, offsets, parents
    )
    
    # Build joint hierarchy dictionary for visualization
    # parents is a numpy array where parents[i] is the parent index of joint i
    joint_hierarchy = {}
    for ji in range(num_joints):
        parent_idx = parents[ji]
        if parent_idx >= 0:  # Has a parent
            joint_hierarchy[ji] = int(parent_idx)
        else:  # Root joint
            joint_hierarchy[ji] = None
    
    return global_positions, joint_hierarchy, joint_names

# Load processed data
npz_path = '/home/anthony_signvrse/KaggleXsignvrse/d_pose.npz'
data = np.load(npz_path, allow_pickle=True)
d_pose = data['d_pose']  # Shape: (frames, features)
joint_names = data['joint_names']  # Joint names

# Load info - handle both dict and array formats
try:
    info = data['info']
    if isinstance(info, np.ndarray) and info.dtype == object:
        info = info.item()
    elif not isinstance(info, dict):
        if hasattr(info, 'item'):
            info = info.item()
        else:
            info = {}
except Exception as e:
    print(f"Warning: Could not load info: {e}")
    info = {}

print(f"Loaded d_pose data:")
print(f"  Shape: {d_pose.shape}")
print(f"  Joint names: {len(joint_names)} joints")
print(f"  Feature info keys: {list(info.keys()) if isinstance(info, dict) else 'N/A'}")

# Try to find the original BVH file
# Check common locations
bvh_path = None
possible_paths = [
    "/home/anthony_signvrse/KaggleXsignvrse/motion-s/War.bvh",
    "/home/anthony_signvrse/KaggleXsignvrse/motion-s/A lot.bvh",
]

for path in possible_paths:
    if Path(path).exists():
        bvh_path = path
        break

if bvh_path is None:
    print("\nWarning: Could not find original BVH file.")
    print("Please provide the BVH path as a command-line argument:")
    print("  python tools/vizualizer_v2.py <path_to_bvh_file>")
    print("\nFalling back to feature visualization...")
    
    # Simple visualization: plot feature values over time
    fig, axes = plt.subplots(3, 1, figsize=(12, 10))
    
    # Plot rotation features
    rot_range = info.get('rot_6d_range', (0, info.get('rot_6d_dim', 0)))
    rot_features = d_pose[:, rot_range[0]:rot_range[1]]
    axes[0].plot(rot_features[:, :6])
    axes[0].set_title('Rotation Features (6D) - First Joint')
    axes[0].set_xlabel('Frame')
    axes[0].set_ylabel('Feature Value')
    
    # Plot velocity features
    vel_range = info.get('velocities_range', (rot_range[1], rot_range[1] + info.get('velocities_dim', 0)))
    vel_features = d_pose[:, vel_range[0]:vel_range[1]]
    axes[1].plot(vel_features[:, :3])
    axes[1].set_title('Velocity Features - First Joint')
    axes[1].set_xlabel('Frame')
    axes[1].set_ylabel('Feature Value')
    
    # Plot foot contacts if available
    if 'foot_contacts_range' in info:
        contact_range = info['foot_contacts_range']
        contact_features = d_pose[:, contact_range[0]:contact_range[1]]
        axes[2].plot(contact_features)
        axes[2].set_title('Foot Contacts')
        axes[2].set_xlabel('Frame')
        axes[2].set_ylabel('Contact (0/1)')
        axes[2].set_ylim(-0.1, 1.1)
    else:
        axes[2].text(0.5, 0.5, 'Foot contacts not available', 
                     ha='center', va='center', transform=axes[2].transAxes)
        axes[2].set_title('Foot Contacts (Not Available)')
    
    plt.tight_layout()
    plt.show()
else:
    print(f"\nFound BVH file: {bvh_path}")
    print("Reconstructing positions from d_pose features...")
    
    if not PYMOTION_AVAILABLE:
        print("Error: pymotion is required for skeleton visualization")
        sys.exit(1)
    
    try:
        # Reconstruct positions and get hierarchy
        positions, joint_hierarchy, joint_names = reconstruct_positions_from_dpose(d_pose, info, bvh_path)
        num_frames, num_joints, _ = positions.shape
        
        print(f"Reconstructed positions: {positions.shape}")
        print(f"Joint hierarchy loaded for {num_joints} joints")
        
        # DEBUG: Compare with original BVH positions
        print("\n=== DEBUGGING: Comparing with original BVH ===")
        bvh = BVH()
        bvh.load(bvh_path)
        orig_local_quaternions, orig_local_positions, parents, offsets, _, _ = bvh.get_data()
        
        # Compare first frame
        frame_idx = 0
        
        # Test: Reconstruct using original quaternions to verify FK works
        print("\n=== Testing FK with original quaternions ===")
        test_root_positions = np.zeros((num_frames, 3))  # Centered
        test_global_positions, _ = skeleton.fk(
            orig_local_quaternions, test_root_positions, offsets, parents
        )
        test_centered = test_global_positions - test_global_positions[:, 0:1, :]
        
        # Compare test with original centered
        test_frame = test_centered[frame_idx]
        orig_root_positions = orig_local_positions[:, 0, :]
        orig_global_positions, _ = skeleton.fk(
            orig_local_quaternions, orig_root_positions, offsets, parents
        )
        orig_centered_positions = orig_global_positions - orig_global_positions[:, 0:1, :]
        orig_frame = orig_centered_positions[frame_idx]
        
        print(f"FK test (centered root) vs Original (centered):")
        for i in range(min(5, num_joints)):
            diff = np.linalg.norm(test_frame[i] - orig_frame[i])
            print(f"  Joint {i}: Test={test_frame[i]}, Orig={orig_frame[i]}, Diff={diff:.4f}")
        
        # Test: Check if 6D->quaternion conversion is correct
        print("\n=== Testing 6D->Quaternion conversion ===")
        # Get original quaternions for first frame
        orig_quats_frame = orig_local_quaternions[frame_idx]  # (J, 4)
        
        # Convert to 6D
        orig_6d_frame = ortho6d.from_quat(orig_local_quaternions[frame_idx:frame_idx+1])[0]  # (J, 6)
        
        # Get rot_joint_indices from info
        rot_joint_indices = info['rotating_joint_indices']
        rot_range = info['rot_6d_range']
        rot_6d_flat = d_pose[frame_idx, rot_range[0]:rot_range[1]]
        rot_6d_frame = rot_6d_flat.reshape(-1, 6)
        
        # Convert back to quaternion using our method
        from scipy.spatial.transform import Rotation as R
        recon_quats_frame = np.zeros((num_joints, 4))
        for ji in range(num_joints):
            if ji in rot_joint_indices:
                ri = rot_joint_indices.index(ji)
                sixd = rot_6d_frame[ri]
                rot_mat = sixd_to_rotation(sixd)
                quat_xyzw = R.from_matrix(rot_mat).as_quat()
                recon_quats_frame[ji] = [quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]]
            else:
                recon_quats_frame[ji] = [1, 0, 0, 0]
        
        # Compare quaternions (accounting for double cover: q == -q)
        print("Quaternion comparison (first 5 joints):")
        for ji in range(min(5, num_joints)):
            orig_q = orig_quats_frame[ji]
            recon_q = recon_quats_frame[ji]
            # Check both q and -q
            diff1 = np.linalg.norm(orig_q - recon_q)
            diff2 = np.linalg.norm(orig_q + recon_q)
            min_diff = min(diff1, diff2)
            print(f"  Joint {ji}: Diff={min_diff:.6f}")
            if min_diff > 0.01:
                print(f"    Orig Q: {orig_q}")
                print(f"    Recon Q: {recon_q}")
                # Also check the 6D values
                if ji in rot_joint_indices:
                    ri = rot_joint_indices.index(ji)
                    orig_6d = orig_6d_frame[ji].flatten()  # Flatten (3,2) to (6,)
                    recon_6d = rot_6d_frame[ri]  # (6,)
                    print(f"    6D diff: {np.linalg.norm(orig_6d - recon_6d):.6f}")
                    if np.linalg.norm(orig_6d - recon_6d) > 0.01:
                        print(f"    Orig 6D: {orig_6d}")
                        print(f"    Recon 6D: {recon_6d}")
        recon_pos = positions[frame_idx]
        orig_pos = orig_centered_positions[frame_idx]
        
        print(f"\nFrame {frame_idx} comparison:")
        print(f"  Reconstructed positions shape: {recon_pos.shape}")
        print(f"  Original centered positions shape: {orig_pos.shape}")
        
        # Find spine and leg joints
        spine_keywords = ['spine', 'chest', 'neck', 'head', 'hips', 'pelvis', 'torso', 'back']
        leg_keywords = ['leg', 'foot', 'ankle', 'knee', 'thigh', 'toe', 'hip']
        
        spine_joints = []
        leg_joints = []
        for i, name in enumerate(joint_names):
            name_lower = name.lower()
            if any(kw in name_lower for kw in spine_keywords):
                spine_joints.append((i, name))
            if any(kw in name_lower for kw in leg_keywords):
                leg_joints.append((i, name))
        
        print(f"\nSpine joints found: {len(spine_joints)}")
        for idx, name in spine_joints[:10]:  # Show first 10
            diff = np.linalg.norm(recon_pos[idx] - orig_pos[idx])
            print(f"  {idx:2d}: {name:20s} - Diff: {diff:.4f}")
            print(f"      Recon: [{recon_pos[idx, 0]:7.3f}, {recon_pos[idx, 1]:7.3f}, {recon_pos[idx, 2]:7.3f}]")
            print(f"      Orig:  [{orig_pos[idx, 0]:7.3f}, {orig_pos[idx, 1]:7.3f}, {orig_pos[idx, 2]:7.3f}]")
        
        print(f"\nLeg joints found: {len(leg_joints)}")
        for idx, name in leg_joints[:10]:  # Show first 10
            diff = np.linalg.norm(recon_pos[idx] - orig_pos[idx])
            print(f"  {idx:2d}: {name:20s} - Diff: {diff:.4f}")
            print(f"      Recon: [{recon_pos[idx, 0]:7.3f}, {recon_pos[idx, 1]:7.3f}, {recon_pos[idx, 2]:7.3f}]")
            print(f"      Orig:  [{orig_pos[idx, 0]:7.3f}, {orig_pos[idx, 1]:7.3f}, {orig_pos[idx, 2]:7.3f}]")
        
        # Check overall differences
        all_diffs = np.linalg.norm(recon_pos - orig_pos, axis=1)
        print(f"\nOverall position differences:")
        print(f"  Mean difference: {np.mean(all_diffs):.4f}")
        print(f"  Max difference: {np.max(all_diffs):.4f}")
        print(f"  Min difference: {np.min(all_diffs):.4f}")
        print(f"  Joints with diff > 0.1: {np.sum(all_diffs > 0.1)}")
        
        # Check rotation differences for spine and leg joints
        print(f"\n=== Checking rotations ===")
        rot_range = info['rot_6d_range']
        rot_6d_flat = d_pose[frame_idx, rot_range[0]:rot_range[1]]
        rot_6d_frame = rot_6d_flat.reshape(-1, 6)
        
        # Get original rotations for rotating joints
        rot_joint_indices = info['rotating_joint_indices']
        orig_rot_6d = ortho6d.from_quat(orig_local_quaternions[frame_idx:frame_idx+1])
        # orig_rot_6d shape: (1, num_joints, 6)
        # Select only rotating joints
        orig_rot_6d_rotating = orig_rot_6d[0, rot_joint_indices, :]  # Shape: (num_rot_joints, 6)
        
        print(f"\nRotation differences for spine/leg joints:")
        print(f"  rot_6d_frame shape: {rot_6d_frame.shape}")
        print(f"  orig_rot_6d_rotating shape: {orig_rot_6d_rotating.shape}")
        
        for idx, name in spine_joints + leg_joints:
            if idx in rot_joint_indices:
                ri = rot_joint_indices.index(idx)
                recon_6d = rot_6d_frame[ri]  # Shape: (6,)
                orig_6d = orig_rot_6d_rotating[ri]  # Shape: (6,)
                
                # Ensure both are 1D arrays
                recon_6d = np.array(recon_6d).flatten()
                orig_6d = np.array(orig_6d).flatten()
                
                if len(recon_6d) == 6 and len(orig_6d) == 6:
                    rot_diff = np.linalg.norm(recon_6d - orig_6d)
                    print(f"  {idx:2d}: {name:20s} - 6D rot diff: {rot_diff:.4f}")
                    if rot_diff > 0.1:
                        print(f"      Recon 6D: {recon_6d}")
                        print(f"      Orig 6D:  {orig_6d}")
                else:
                    print(f"  {idx:2d}: {name:20s} - Shape mismatch! Recon: {recon_6d.shape}, Orig: {orig_6d.shape}")
        
        # Create 3D skeleton visualization with comparison
        fig = plt.figure(figsize=(16, 10))
        
        # Create two subplots: reconstructed and original
        ax1 = fig.add_subplot(121, projection='3d')
        ax2 = fig.add_subplot(122, projection='3d')
        
        # Plot a single frame (first frame)
        frame_idx = 0
        frame_positions = positions[frame_idx]
        orig_frame_positions = orig_centered_positions[frame_idx]
        
        # Calculate figure limits similar to the provided code
        # Use the last joint (usually a foot) to determine limits
        last_joint_pos = frame_positions[-1]
        lim_min = np.abs(np.min(last_joint_pos))
        lim_max = np.abs(np.max(last_joint_pos))
        figure_limit = lim_min if lim_min > lim_max else lim_max
        
        # Helper function to draw skeleton
        def draw_skeleton(ax, frame_pos, title, color='blue', highlight_joints=None):
            # Set up the view with the same style as the provided code
            ax.set_axis_off()  # Hide axes like in the provided code
            ax.set_xlim(-0.6*figure_limit, 0.6*figure_limit)
            ax.set_ylim(-0.6*figure_limit, 0.6*figure_limit)
            ax.set_zlim(-0.2*figure_limit, 1.*figure_limit)
            
            # Connect joints based on hierarchy (parent-child relationships)
            for child_idx in range(num_joints):
                parent_idx = joint_hierarchy[child_idx]
                if parent_idx is not None and parent_idx >= 0:
                    # Use different colors for spine and legs
                    joint_name = joint_names[child_idx].lower()
                    is_spine = any(kw in joint_name for kw in spine_keywords)
                    is_leg = any(kw in joint_name for kw in leg_keywords)
                    
                    if is_spine:
                        line_color = 'red'
                        line_width = 3.0
                    elif is_leg:
                        line_color = 'green'
                        line_width = 3.0
                    else:
                        line_color = color
                        line_width = 2.5
                    
                    # Draw line from parent to child
                    ax.plot(xs=[frame_pos[parent_idx, 0], frame_pos[child_idx, 0]],
                           zs=[frame_pos[parent_idx, 1], frame_pos[child_idx, 1]],
                           ys=[frame_pos[parent_idx, 2], frame_pos[child_idx, 2]], 
                           c=line_color, lw=line_width, alpha=0.8)
            
            # Highlight specific joints if provided
            if highlight_joints:
                for idx in highlight_joints:
                    ax.scatter([frame_pos[idx, 0]], [frame_pos[idx, 1]], [frame_pos[idx, 2]],
                              s=100, c='yellow', alpha=0.9, marker='o')
            
            ax.set_title(title)
        
        # Draw reconstructed skeleton
        spine_indices = [idx for idx, _ in spine_joints]
        leg_indices = [idx for idx, _ in leg_joints]
        draw_skeleton(ax1, frame_positions, f'Reconstructed - Frame {frame_idx}', 
                     color='blue', highlight_joints=spine_indices + leg_indices)
        
        # Draw original skeleton for comparison
        draw_skeleton(ax2, orig_frame_positions, f'Original BVH (Centered) - Frame {frame_idx}', 
                     color='cyan', highlight_joints=spine_indices + leg_indices)
        
        # Save single frame to file
        output_path = 'skeleton_frame.png'
        print(f"Saving frame {frame_idx} to {output_path}...")
        plt.tight_layout()
        fig.savefig(output_path, dpi=100, bbox_inches='tight')
        print(f"Frame saved successfully to {output_path}")
        
        # Close figure to free memory
        plt.close(fig)
        
    except Exception as e:
        print(f"Error reconstructing positions: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
