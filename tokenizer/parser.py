import numpy as np
from scipy.spatial.transform import Rotation as R
import sys
import argparse

def parse_bvh(file_path):
    """
    Parse a BVH file into hierarchy, channels, motion data.
    Returns: hierarchy (dict), channels_order (dict), motion_data (list of lists), num_frames (int), frame_time (float)
    """
    with open(file_path, 'r') as f:
        lines = [line.strip() for line in f.readlines() if line.strip()]
    
    i = 0
    hierarchy = {}
    channels_order = {}
    stack = []
    
    # Parse HIERARCHY
    while i < len(lines) and 'MOTION' not in lines[i].upper():
        line = lines[i]
        if line.startswith('ROOT ') or line.startswith('JOINT '):
            name = line.split()[1]
            parent = stack[-1] if stack else None
            hierarchy[name] = {'parent': parent, 'children': [], 'offset': [0.0, 0.0, 0.0], 'channels': []}
            if parent:
                hierarchy[parent]['children'].append(name)
            stack.append(name)
        elif line.startswith('End Site'):
            name = stack[-1] + '_EndSite'
            parent = stack[-1]
            hierarchy[name] = {'parent': parent, 'children': [], 'offset': [0.0, 0.0, 0.0], 'channels': []}
            hierarchy[parent]['children'].append(name)
            stack.append(name)
        elif line.startswith('OFFSET'):
            parts = line.split()[1:]
            offset = [float(p) for p in parts]
            current = stack[-1]
            hierarchy[current]['offset'] = offset
            
        elif line.startswith('CHANNELS'):
            parts = line.split()[2:]
            current = stack[-1]
            hierarchy[current]['channels'] = parts
            channels_order[current] = parts
        elif line == '{':
            pass
        elif line == '}':
            if stack:
                stack.pop()
        i += 1
    
    # Parse MOTION
    i += 1  # Skip MOTION
    # Skip to Frames:
    while i < len(lines) and lines[i].startswith('Frames:') == False:
        i += 1
    num_frames = int(lines[i].split(':')[1].strip())
    i += 1
    # Frame Time
    while i < len(lines) and lines[i].startswith('Frame Time:') == False:
        i += 1
    frame_time = float(lines[i].split(':')[1].strip())
    i += 1
    
    # Read frames
    motion_data = []
    for j in range(num_frames):
        frame_line = lines[i + j].split()
        motion_data.append([float(x) for x in frame_line])
    
    return hierarchy, channels_order, motion_data, num_frames, frame_time

def compute_channel_starts(hierarchy, channels_order, root_name):
    """
    Compute starting index for each joint's channels in the motion data row.
    """
    channel_start = {}
    def dfs(joint, current_start):
        channel_start[joint] = current_start
        num_ch = len(channels_order.get(joint, []))
        next_start = current_start + num_ch
        for child in hierarchy[joint]['children']:
            next_start = dfs(child, next_start)
        return next_start
    dfs(root_name, 0)
    return channel_start

def forward_kinematics(hierarchy, channels_order, motion_data, channel_start, root_name, frame_idx):
    """
    Compute global 3D positions and rotations for all joints in the given frame using FK.
    Returns: dict of joint_name -> [x, y, z], dict of joint_name -> 3x3 rotation matrix
    """
    positions = {}
    rotations = {}
    frame_data = motion_data[frame_idx]
    
    def compute_joint(joint_name, parent_pos, parent_global_rot):
        offset = np.array(hierarchy[joint_name]['offset']).reshape(3, 1)
        local_offset_global = parent_global_rot @ offset
        joint_pos = parent_pos + local_offset_global.flatten()
        positions[joint_name] = joint_pos
        
        # Local rotation (ZYX Euler order, assuming standard BVH)
        local_rot = np.eye(3)
        if joint_name in channels_order:
            joint_channels = channels_order[joint_name]
            rot_local_idx = [joint_channels.index(c) for c in joint_channels if 'rotation' in c]
            if rot_local_idx:
                global_rot_idx = [channel_start[joint_name] + lidx for lidx in rot_local_idx]
                rots_deg = [frame_data[gidx] for gidx in global_rot_idx]
                rots_rad = np.radians(rots_deg)
                local_rot = R.from_euler('ZYX', rots_rad).as_matrix()
        
        global_rot = parent_global_rot @ local_rot
        rotations[joint_name] = global_rot
        
        for child in hierarchy[joint_name]['children']:
            compute_joint(child, joint_pos, global_rot)
    
    # Root position channels (only root has them)
    root_channels = channels_order[root_name]
    pos_local_idx = [root_channels.index(c) for c in root_channels if 'position' in c]
    global_pos_idx = [channel_start[root_name] + lidx for lidx in pos_local_idx]
    root_pos = np.array([frame_data[gidx] for gidx in global_pos_idx])
    
    # Root rotation
    rot_local_idx = [root_channels.index(c) for c in root_channels if 'rotation' in c]
    global_rot_idx = [channel_start[root_name] + lidx for lidx in rot_local_idx]
    root_rots_deg = [frame_data[gidx] for gidx in global_rot_idx]
    root_rots_rad = np.radians(root_rots_deg)
    root_local_rot = R.from_euler('ZYX', root_rots_rad).as_matrix()
    
    # Start FK from root with identity as parent rot
    compute_joint(root_name, root_pos, np.eye(3))
    
    return positions, rotations

def main(bvh_file):
    hierarchy, channels_order, motion_data, num_frames, frame_time = parse_bvh(bvh_file)
    root_name = next(k for k, v in hierarchy.items() if v['parent'] is None)
    channel_start = compute_channel_starts(hierarchy, channels_order, root_name)
    
    # Compute positions and rotations for all frames
    all_positions = {}
    all_rotations = {}
    for f in range(num_frames):
        all_positions[f], all_rotations[f] = forward_kinematics(hierarchy, channels_order, motion_data, channel_start, root_name, f)
    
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
    parent_dict = {joint: hierarchy[joint]['parent'] for joint in joint_order if hierarchy[joint]['parent'] is not None}
    children_dict = {joint: hierarchy[joint]['children'] for joint in joint_order}
    import json
    # Save to .npz
    output_file = 'fk_output.npz'
    np.savez(output_file, 
             positions=positions_array,
             rotations=rotations_array,
             joint_order=np.array(joint_order, dtype=str),
             frame_time=frame_time,
            parent_json=json.dumps(parent_dict).encode(),
         children_json=json.dumps(children_dict).encode())
    
    print(f"Saved global positions (shape: {positions_array.shape}) and rotations (shape: {rotations_array.shape}) to {output_file}")
    print("To load: data = np.load('fk_output.npz'); joint_order = data['joint_order']")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BVH Forward Kinematics: Compute and save global joint positions and rotations to .npz.")
    parser.add_argument("bvh_file", help="Path to the BVH file.")
    args = parser.parse_args()
    main(args.bvh_file)