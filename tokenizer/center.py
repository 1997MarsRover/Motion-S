import numpy as np
import argparse
import json

def compute_centered_positions(positions, root_idx=0):
    """
    Center the motion by removing global X/Z translation: subtract root's X/Z from all joints' X/Z per frame.
    Y is unchanged (preserves height). Returns centered_positions (N, J, 3)
    """
    num_frames, num_joints, _ = positions.shape
    centered = np.zeros_like(positions)
    
    for f in range(num_frames):
        offset = np.zeros(3)
        offset[0] = positions[f, root_idx, 0]  # Root X
        offset[2] = positions[f, root_idx, 2]  # Root Z
        centered[f] = positions[f] - offset
    
    return centered

def compute_velocities(positions, frame_time):
    """
    Compute linear velocities using finite differences.
    Returns: velocities (N, J, 3)
    """
    num_frames = positions.shape[0]
    velocities = np.zeros_like(positions)
    if num_frames > 1:
        diffs = np.diff(positions, axis=0)
        velocities[1:] = diffs / frame_time
    return velocities

def main(fk_npz='fk_output.npz', feat_npz='pose_features.npz'):
    """
    Load FK and feature NPZs, center positions, recompute velocities, and update D_POSE.
    Saves to 'centered_pose_features.npz'.
    """
    # Load FK data (positions)
    fk_data = np.load(fk_npz)
    positions = fk_data['positions']  # (N, J, 3)
    joint_order = fk_data['joint_order']
    frame_time = fk_data['frame_time']
    root_idx = 0  # Assume root is first in joint_order
    
    # Load feature data (rot_6d, old_vels, contacts)
    feat_data = np.load(feat_npz)
    rot_6d = feat_data['rot_6d']  # (N, 6 * num_rot_joints)
    contacts = feat_data['foot_contacts']  # (N, 2)
    num_frames, _ = rot_6d.shape  # N
    
    # Compute centered positions
    centered_positions = compute_centered_positions(positions, root_idx)
    
    # Recompute velocities from centered positions
    centered_velocities = compute_velocities(centered_positions, frame_time)
    centered_vels_flat = centered_velocities.reshape(num_frames, -1)  # (N, J * 3)
    
    # Update D_POSE: [rot_6d | centered_vels | contacts]
    d_pose_centered = np.hstack([rot_6d, centered_vels_flat, contacts])
    
    # Save
    output_file = 'centered_pose_features.npz'
    np.savez(output_file,
             d_pose=d_pose_centered,
             rot_6d=rot_6d,
             centered_velocities=centered_vels_flat,
             foot_contacts=contacts,
             centered_positions=centered_positions,  # Optional: save for downstream
             joint_order=joint_order,
             root_idx=root_idx,
             frame_time=frame_time)
    
    print(f"Saved centered D_POSE features (shape: {d_pose_centered.shape}) to {output_file}")
    print("Root X/Z translation removed; Y unchanged. Rotations and contacts preserved.")
    print("Velocities recomputed from centered positions.")
    print("Load example: data = np.load('centered_pose_features.npz'); d_pose = data['d_pose']")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Center and orient motion to root-centric (remove X/Z translation).")
    parser.add_argument("--fk_npz", default="fk_output.npz", help="Path to FK output .npz (positions).")
    parser.add_argument("--feat_npz", default="pose_features.npz", help="Path to feature .npz (rots, contacts).")
    args = parser.parse_args()
    main(args.fk_npz, args.feat_npz)