import numpy as np
from scipy.spatial.transform import Rotation as R
import argparse


def compute_local_rotations(hierarchy, rotations, joint_order):
    """
    Compute local rotation matrices from global rotation matrices using hierarchy.
    Returns: local_rots (num_frames, num_joints, 3, 3)
    """
    num_frames, num_joints, _, _ = rotations.shape
    local_rots = np.zeros_like(rotations)
    parent_dict = {joint: data['parent'] for joint, data in hierarchy.items() if data['parent'] is not None}
    joint_to_idx = {joint: idx for idx, joint in enumerate(joint_order)}
    
    # Assume root is first in joint_order
    root_idx = 0
    root_name = joint_order[root_idx]
    
    for f in range(num_frames):
        # Root local = global
        local_rots[f, root_idx] = rotations[f, root_idx].copy()
        
        # DFS to compute locals for children
        stack = [(root_name, root_idx)]
        while stack:
            curr_joint, curr_idx = stack.pop()
            # Compute local for current (if not root)
            if curr_joint in parent_dict:
                par_joint = parent_dict[curr_joint]
                par_idx = joint_to_idx[par_joint]
                par_global = rotations[f, par_idx]
                curr_global = rotations[f, curr_idx]
                local = par_global.T @ curr_global
                local_rots[f, curr_idx] = local
            
            # Push children
            for child_joint in hierarchy[curr_joint]['children']:
                child_idx = joint_to_idx[child_joint]
                stack.append((child_joint, child_idx))
    
    return local_rots

def rotation_to_6d(rot_mat):
    """
    Convert 3x3 rotation matrix to 6D continuous representation.
    Returns: 6D vector (first two columns of the matrix, flattened).
    """
    return np.concatenate([rot_mat[:, 0], rot_mat[:, 1]])

def compute_velocities(positions, frame_time):
    """
    Compute linear velocities for all joint positions using finite differences.
    Returns: velocities (num_frames, num_joints, 3)
    """
    num_frames, num_joints, _ = positions.shape
    velocities = np.zeros_like(positions)
    if num_frames > 1:
        diffs = np.diff(positions, axis=0)
        velocities[1:] = diffs / frame_time
    return velocities

def estimate_foot_contacts(positions, velocities, joint_order, vel_threshold=0.1, height_threshold=0.05):
    """
    Estimate binary foot contact flags based on foot height and vertical velocity.
    Assumes ground at y=0. Identifies left/right foot joints by name.
    Returns: contacts (num_frames, 2), left_foot_idx (int), right_foot_idx (int)
    """
    num_frames = positions.shape[0]
    joint_to_idx = {joint: idx for idx, joint in enumerate(joint_order)}
    
    left_foot_idx = None
    right_foot_idx = None
    
    # Find left foot joint (first match with keywords)
    for joint in joint_order:
        j_lower = joint.lower()
        if ('left' in j_lower or 'l' in j_lower) and ('foot' in j_lower or 'toe' in j_lower or 'ankle' in j_lower):
            left_foot_idx = joint_to_idx[joint]
            break
    
    # Find right foot joint
    for joint in joint_order:
        j_lower = joint.lower()
        if ('right' in j_lower or 'r' in j_lower) and ('foot' in j_lower or 'toe' in j_lower or 'ankle' in j_lower):
            right_foot_idx = joint_to_idx[joint]
            break
    
    if left_foot_idx is None or right_foot_idx is None:
        raise ValueError("Could not identify left/right foot joints from joint names. Adjust keywords or provide manually.")
    
    contacts = np.zeros((num_frames, 2))
    for f in range(num_frames):
        # Left foot contact
        left_y = positions[f, left_foot_idx, 1]
        left_vel_y = velocities[f, left_foot_idx, 1]
        contacts[f, 0] = 1 if abs(left_vel_y) < vel_threshold and left_y < height_threshold else 0
        
        # Right foot contact
        right_y = positions[f, right_foot_idx, 1]
        right_vel_y = velocities[f, right_foot_idx, 1]
        contacts[f, 1] = 1 if abs(right_vel_y) < vel_threshold and right_y < height_threshold else 0
    
    return contacts, left_foot_idx, right_foot_idx

def main(npz_file='fk_output.npz'):
    """
    Main function to extract D_POSE features and save to .npz.
    """
    # Parse hierarchy from BVH (needed for local rotations)

    # Load FK output
    data = np.load(npz_file)
    positions = data['positions']  # (N, J, 3)
    rotations = data['rotations']  # (N, J, 3, 3) global
    joint_order = data['joint_order']
    frame_time = data['frame_time']

    
    parent_str = data['parent_json'].item().decode('utf-8')
    children_str = data['children_json'].item().decode('utf-8')
    import json
    parent_dict = json.loads(parent_str)
    children_dict = json.loads(children_str)

    # Rebuild hierarchy minimally (just for compute_local_rotations)
    hierarchy = {joint: {'parent': parent_dict.get(joint), 'children': children_dict[joint]} for joint in joint_order}
    root_name = joint_order[0]  # Assuming root first
    
    
    num_frames, num_joints, _ = positions.shape
    
    # Compute local rotations
    local_rots = compute_local_rotations(hierarchy, rotations, joint_order)
    
    # Identify rotating joints (exclude End Sites)
    rot_joint_indices = [i for i, joint in enumerate(joint_order) if not joint.endswith('_EndSite')]
    num_rot_joints = len(rot_joint_indices)
    
    # Compute 6D continuous rotations for rotating joints
    rot_6d = np.zeros((num_frames, num_rot_joints * 6))
    for f in range(num_frames):
        for ri, j_idx in enumerate(rot_joint_indices):
            mat = local_rots[f, j_idx]
            six_d = rotation_to_6d(mat)
            rot_6d[f, ri*6 : (ri+1)*6] = six_d
    
    # Compute velocities (all joints, including root and end sites)
    velocities = compute_velocities(positions, frame_time)
    vels_flat = velocities.reshape(num_frames, -1)  # (N, J*3)
    
    # Estimate foot contacts
    contacts, left_foot_idx, right_foot_idx = estimate_foot_contacts(positions, velocities, joint_order)
    
    # Construct D_POSE: [6D_rots | velocities | foot_contacts]
    d_pose = np.hstack([rot_6d, vels_flat, contacts])  # (N, D_POSE)
    
    # Save to .npz
    output_file = 'pose_features.npz'
    np.savez(output_file,
             d_pose=d_pose,
             rot_6d=rot_6d,
             velocities=vels_flat,
             foot_contacts=contacts,
             rot_joint_indices=np.array(rot_joint_indices),
             all_joint_order=joint_order,
             left_foot_idx=left_foot_idx,
             right_foot_idx=right_foot_idx,
             frame_time=frame_time)
    
    print(f"Saved D_POSE features (shape: {d_pose.shape}) to {output_file}")
    print(f"Breakdown: 6D rotations ({num_rot_joints * 6}), velocities ({num_joints * 3}), foot contacts (2)")
    print(f"Load example: data = np.load('{output_file}'); d_pose = data['d_pose']")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract D_POSE features from FK .npz file.")
    parser.add_argument("--npz_file", default="fk_output.npz", help="Path to FK output .npz file.")
    args = parser.parse_args()
    main(args.npz_file)