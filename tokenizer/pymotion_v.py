import numpy as np
import pymotion as pm
from pymotion.rotations import quat, ortho6d
from pymotion.ops import skeleton
from pymotion.io.bvh import BVH
import os

# Add logging
import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)
    
def calculate_velocities(positions, frame_time):
    """
    Calculate velocities using finite differences.
    velocity[t] = (pos[t] - pos[t-1]) / frame_time
    
    Args:
        positions: (N, J, 3) array of positions
        frame_time: Time between frames in seconds
    
    Returns:
        velocities: (N, J, 3) array of velocities
    """
    N, J, _ = positions.shape
    logger.debug(f"Calculating velocities for {N} frames, {J} joints with frame_time={frame_time}s")
    velocities = np.zeros_like(positions)
    
    # For t=0, use forward difference
    velocities[0] = (positions[1] - positions[0]) / frame_time
    
    # For t=1 to N-1, use backward difference
    velocities[1:] = (positions[1:] - positions[:-1]) / frame_time
    
    logger.debug(f"Velocities calculated - shape: {velocities.shape}, range: [{velocities.min():.3f}, {velocities.max():.3f}]")
    return velocities


def find_joint_index(joint_names, search_terms):
    """
    Find joint index by searching for common naming patterns.
    
    Args:
        joint_names: List of joint names
        search_terms: List of possible name patterns (case-insensitive)
    
    Returns:
        Joint index or None if not found
    """
    for i, name in enumerate(joint_names):
        name_lower = name.lower()
        for term in search_terms:
            if term.lower() in name_lower:
                logger.debug(f"Found joint '{name}' (index {i}) matching search term '{term}'")
                return i
    logger.warning(f"No joint found matching search terms: {search_terms}")
    return None


def estimate_foot_contacts(global_positions, velocities, left_foot_idx, right_foot_idx,
                           height_threshold=0.04, velocity_threshold=0.1):
    """
    Estimate foot contacts based on height and vertical velocity.
    
    Args:
        global_positions: (N, J, 3) global joint positions
        velocities: (N, J, 3) joint velocities
        left_foot_idx: Index of left foot joint
        right_foot_idx: Index of right foot joint
        height_threshold: Maximum height for contact (meters)
        velocity_threshold: Maximum vertical velocity for contact (m/s)
    
    Returns:
        foot_contacts: (N, 2) binary array [left_contact, right_contact]
    """
    N = global_positions.shape[0]
    foot_contacts = np.zeros((N, 2), dtype=np.float32)
    
    logger.debug(f"Estimating foot contacts with height_threshold={height_threshold}m, velocity_threshold={velocity_threshold}m/s")
    
    if left_foot_idx is not None:
        left_height = global_positions[:, left_foot_idx, 1]  # Y-axis is typically up
        left_vel_y = np.abs(velocities[:, left_foot_idx, 1])
        foot_contacts[:, 0] = ((left_height < height_threshold) & 
                               (left_vel_y < velocity_threshold)).astype(np.float32)
        left_contact_frames = np.sum(foot_contacts[:, 0])
        logger.debug(f"Left foot contacts: {left_contact_frames}/{N} frames ({left_contact_frames/N*100:.1f}%)")
    else:
        logger.warning("Left foot index not found - skipping left foot contacts")
    
    if right_foot_idx is not None:
        right_height = global_positions[:, right_foot_idx, 1]
        right_vel_y = np.abs(velocities[:, right_foot_idx, 1])
        foot_contacts[:, 1] = ((right_height < height_threshold) & 
                                (right_vel_y < velocity_threshold)).astype(np.float32)
        right_contact_frames = np.sum(foot_contacts[:, 1])
        logger.debug(f"Right foot contacts: {right_contact_frames}/{N} frames ({right_contact_frames/N*100:.1f}%)")
    else:
        logger.warning("Right foot index not found - skipping right foot contacts")
    
    return foot_contacts


def get_d_pose_features(bvh_path, frame_time=1/30.0, include_foot_contacts=True):
    """
    Extract D-Pose features from a BVH file.
    
    D-Pose features consist of:
    - 6D rotation representations for rotating joints
    - Centered velocities for all joints
    - Foot contact labels (optional)
    
    Args:
        bvh_path: Path to BVH file
        frame_time: Time between frames in seconds (default: 1/30 for 30fps)
        include_foot_contacts: Whether to include foot contact features
    
    Returns:
        d_pose: (N, D) feature array where D = num_rot_joints*6 + num_joints*3 + 2
        joint_names: List of joint names
        feature_info: Dictionary with feature dimensions and indices
    """
    logger.info(f"Processing BVH file: {bvh_path}")
    
    # --- 1. SETUP & PARSING ---
    try:
        bvh = BVH()
        bvh.load(bvh_path)
        logger.info(f"Successfully loaded BVH file")
    except Exception as e:
        logger.error(f"Failed to load BVH file: {e}")
        raise
    
    # Extract core motion data
    local_quaternions, local_positions, parents, offsets, _, _ = bvh.get_data()
    num_frames = local_quaternions.shape[0]
    num_joints = local_quaternions.shape[1]
    
    logger.info(f"BVH data - Frames: {num_frames}, Joints: {num_joints}")
    
    # Get joint names from BVH data
    joint_names = bvh.data['names']
    logger.debug(f"Joint names: {joint_names}")
    
    # Determine rotating joints (exclude End Sites)
    rotating_joint_indices = [i for i, name in enumerate(joint_names) 
                             if not name.endswith('_EndSite')]
    num_rotating_joints = len(rotating_joint_indices)
    logger.info(f"Rotating joints: {num_rotating_joints}/{num_joints}")
    
    # --- 2. 6D ROTATIONS ---
    logger.info("Converting quaternions to 6D rotation representations")
    all_joints_6d = ortho6d.from_quat(local_quaternions)
    
    # Select only rotating joints
    rot_6d = all_joints_6d[:, rotating_joint_indices, :]
    
    # Flatten to feature vector
    rot_6d_feature = rot_6d.reshape(num_frames, -1)
    logger.info(f"6D rotation features shape: {rot_6d_feature.shape}")
    
    # --- 3. CENTERED VELOCITIES ---
    logger.info("Computing forward kinematics and centered velocities")
    # Calculate global positions using Forward Kinematics
    root_positions = local_positions[:, 0, :]
    global_positions, global_rotations = skeleton.fk(
        local_quaternions, root_positions, offsets, parents
    )
    
    # Center positions by subtracting root translation
    root_index = 0
    centered_positions = global_positions - global_positions[:, root_index:root_index+1, :]
    
    # Calculate velocities
    centered_velocities_3d = calculate_velocities(centered_positions, frame_time)
    
    # Flatten to feature vector
    centered_velocities_feature = centered_velocities_3d.reshape(num_frames, -1)
    logger.info(f"Centered velocities features shape: {centered_velocities_feature.shape}")
    
    # --- 4. FOOT CONTACTS (Optional) ---
    foot_contacts_feature = None
    if include_foot_contacts:
        logger.info("Computing foot contact labels")
        # Find foot joints with multiple possible naming conventions
        left_foot_terms = ['leftfoot', 'l_foot', 'foot_l', 'lfoot', 'leftankle', 'l_ankle']
        right_foot_terms = ['rightfoot', 'r_foot', 'foot_r', 'rfoot', 'rightankle', 'r_ankle']
        
        left_foot_idx = find_joint_index(joint_names, left_foot_terms)
        right_foot_idx = find_joint_index(joint_names, right_foot_terms)
        
        # Estimate contacts
        foot_contacts_feature = estimate_foot_contacts(
            global_positions, centered_velocities_3d, 
            left_foot_idx, right_foot_idx
        )
        logger.info(f"Foot contacts features shape: {foot_contacts_feature.shape}")
    
    # --- 5. AGGREGATION ---
    logger.info("Aggregating all features")
    features = [rot_6d_feature, centered_velocities_feature]
    if foot_contacts_feature is not None:
        features.append(foot_contacts_feature)
    
    d_pose = np.concatenate(features, axis=1)
    
    # Create feature info dictionary
    rot_6d_dim = num_rotating_joints * 6
    vel_dim = num_joints * 3
    contact_dim = 2 if include_foot_contacts else 0
    
    feature_info = {
        'total_dim': d_pose.shape[1],
        'rot_6d_dim': rot_6d_dim,
        'rot_6d_range': (0, rot_6d_dim),
        'velocities_dim': vel_dim,
        'velocities_range': (rot_6d_dim, rot_6d_dim + vel_dim),
        'num_rotating_joints': num_rotating_joints,
        'num_joints': num_joints,
        'rotating_joint_indices': rotating_joint_indices
    }
    
    if include_foot_contacts:
        feature_info['foot_contacts_dim'] = contact_dim
        feature_info['foot_contacts_range'] = (rot_6d_dim + vel_dim, 
                                                rot_6d_dim + vel_dim + contact_dim)
    
    logger.info(f"D-Pose features extracted - Total shape: {d_pose.shape}, Total dim: {d_pose.shape[1]}")
    logger.info(f"Feature breakdown - 6D rot: {rot_6d_dim}, Velocities: {vel_dim}, Foot contacts: {contact_dim}")
    
    return d_pose, joint_names, feature_info


def batch_process_bvh_files(folder_path, output_folder):
    """
    Batch process BVH files in a folder and save npz files in output folder.
    """
    logger.info(f"Starting batch processing")
    logger.info(f"Input folder: {folder_path}")
    logger.info(f"Output folder: {output_folder}")
    
    # Create output folder if it doesn't exist
    os.makedirs(output_folder, exist_ok=True)
    logger.info(f"Output folder ready")
    
    # Get list of BVH files
    bvh_files = [f for f in os.listdir(folder_path) if f.endswith('.bvh')]
    total_files = len(bvh_files)
    logger.info(f"Found {total_files} BVH files to process")
    
    if total_files == 0:
        logger.warning("No BVH files found in input folder!")
        return
    
    processed_count = 0
    failed_count = 0
    
    for idx, file in enumerate(bvh_files, 1):
        logger.info(f"[{idx}/{total_files}] Processing: {file}")
        bvh_path = os.path.join(folder_path, file)
        output_path = os.path.join(output_folder, file.replace('.bvh', '.npz'))
        
        try:
            d_pose, joint_names, info = get_d_pose_features(bvh_path, frame_time=1/30.0, include_foot_contacts=True)
            np.savez(output_path, d_pose=d_pose, joint_names=joint_names, info=info)
            logger.info(f"✓ Saved to: {output_path}")
            processed_count += 1
        except Exception as e:
            logger.error(f"✗ Failed to process {file}: {e}")
            failed_count += 1
            continue
    
    logger.info(f"Individual file processing complete - Success: {processed_count}, Failed: {failed_count}")
    
    # Concatenate all npz files in output folder into a single npz file
    logger.info("Creating batch summary file")
    all_npz_files = [f for f in os.listdir(output_folder) if f.endswith('.npz') and f != 'batch_summary.npz']
    all_npz_files.sort()
    
    logger.info(f"Found {len(all_npz_files)} NPZ files to concatenate")
    
    if len(all_npz_files) == 0:
        logger.warning("No NPZ files found for batch summary!")
        return
    
    all_d_poses = []
    all_joint_names = []
    all_info = []
    
    for idx, file in enumerate(all_npz_files, 1):
        try:
            logger.debug(f"[{idx}/{len(all_npz_files)}] Loading {file}")
            data = np.load(os.path.join(output_folder, file), allow_pickle=True)
            all_d_poses.append(data['d_pose'])
            all_joint_names.append(data['joint_names'])
            all_info.append(data['info'])
        except Exception as e:
            logger.error(f"Failed to load {file} for batch summary: {e}")
            continue
    
    batch_summary_path = os.path.join(output_folder, 'batch_summary.npz')
    # Convert lists to object arrays since arrays have different shapes
    # This allows saving inhomogeneous data
    d_pose_array = np.empty(len(all_d_poses), dtype=object)
    d_pose_array[:] = all_d_poses
    
    joint_names_array = np.empty(len(all_joint_names), dtype=object)
    joint_names_array[:] = all_joint_names
    
    info_array = np.empty(len(all_info), dtype=object)
    info_array[:] = all_info
    
    np.savez(batch_summary_path, 
             d_pose=d_pose_array, 
             joint_names=joint_names_array, 
             info=info_array)
    logger.info(f"✓ Batch summary saved to: {batch_summary_path}")
    logger.info(f"Batch summary contains {len(all_d_poses)} motion sequences")
    logger.info("=" * 60)
    logger.info("BATCH PROCESSING COMPLETE")
    logger.info(f"Total files processed: {processed_count}/{total_files}")
    logger.info(f"Failed: {failed_count}")
    logger.info("=" * 60)


# Example usage
if __name__ == "__main__":
    batch_process_bvh_files('/home/anthony_signvrse/KaggleXsignvrse/motion-s', '/home/anthony_signvrse/KaggleXsignvrse/data')