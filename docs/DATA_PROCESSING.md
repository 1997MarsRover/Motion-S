# Data Processing: BVH → NPZ

## Overview
Converts BVH motion capture files to NPZ format containing D-Pose features: 6D rotations, centered velocities, and foot contacts.

## Pipeline

### 1. BVH Parsing
- Load BVH file using `pymotion.io.bvh.BVH`
- Extract: `local_quaternions` (N, J, 4), `local_positions` (N, J, 3), joint hierarchy (`parents`, `offsets`), `joint_names`
- Filter rotating joints: exclude joints ending with `_EndSite`
- Default frame rate: 30fps (`frame_time=1/30.0`)

### 2. 6D Rotation Features
- Convert local quaternions → 6D orthonormal representation (`ortho6d.from_quat`)
- Select only rotating joints (exclude End Sites)
- Shape: `(N, num_rotating_joints * 6)`

### 3. Centered Velocity Features
- Forward kinematics: compute global positions from local quaternions + root positions
- Center positions: subtract root translation (`global_pos - global_pos[:, root_idx, :]`)
- Calculate velocities: finite differences `(pos[t] - pos[t-1]) / frame_time`
  - Frame 0: forward difference
  - Frames 1+: backward difference
- Shape: `(N, num_joints * 3)`

### 4. Foot Contact Features (Optional)
- Find foot joints via name matching (case-insensitive):
  - Left: `['leftfoot', 'l_foot', 'foot_l', 'lfoot', 'leftankle', 'l_ankle']`
  - Right: `['rightfoot', 'r_foot', 'foot_r', 'rfoot', 'rightankle', 'r_ankle']`
- Contact detection: `(height < 0.04m) & (|vertical_velocity| < 0.1 m/s)`
- Shape: `(N, 2)` binary array `[left_contact, right_contact]`

### 5. Feature Aggregation
- Concatenate: `[rot_6d, centered_velocities, foot_contacts]`
- Final shape: `(N, D)` where `D = num_rotating_joints*6 + num_joints*3 + 2`

### 6. NPZ Output
Each NPZ file contains:
- `d_pose`: `(N, D)` float array - D-Pose feature matrix
- `joint_names`: array of joint name strings
- `info`: dict with feature dimensions and index ranges:
  - `rot_6d_dim`, `rot_6d_range`
  - `velocities_dim`, `velocities_range`
  - `foot_contacts_dim`, `foot_contacts_range` (if included)
  - `num_rotating_joints`, `num_joints`, `rotating_joint_indices`

## Batch Processing
- Processes all `.bvh` files in input folder
- Saves individual NPZ files: `{filename}.npz`
- Creates `batch_summary.npz` with object arrays containing all sequences (for variable-length data)

