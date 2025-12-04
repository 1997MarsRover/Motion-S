# Detailed Explanation of Motion Processing Pipeline

This module converts raw BVH motion capture files into **learnable motion features** suitable for training the RVQ-VAE. Let me break down the entire pipeline:

---

## 1. **Overview: BVH to Feature Representation**

```
Raw BVH Motion File
    ↓
[Load & Parse] → Local Quaternions + Positions
    ↓
[Downsample] → Target FPS
    ↓
[Forward Kinematics] → Global Positions + Orientations
    ↓
[Floor Alignment] → Put character on ground
    ↓
[Forward Direction] → Extract & smooth facing direction
    ↓
[Root Normalization] → Align all poses to face Z+
    ↓
[Feature Extraction] → Velocities, rotations, contacts
    ↓
Final Feature Vector (N-1, D_POSE)
```

---

## 2. **Input: BVH File Structure**

BVH (Biovision Hierarchy) files contain:
- **Skeleton hierarchy**: Parent-child relationships between joints
- **Joint offsets**: Static bone lengths
- **Animation data**: 
  - Local rotations (quaternions/Euler angles)
  - Root position (X, Y, Z translation)

**Loaded Data:**
```python
local_quaternions: (N, num_joints, 4)  # Local rotations per frame
local_positions: (N, num_joints, 3)    # Only root has position, rest have offsets
parents: (num_joints,)                 # Parent index for each joint
offsets: (num_joints, 3)               # Bone lengths
joint_names: List[str]                 # Joint name mapping
```

---

## 3. **Step 1: Downsampling to Target FPS**

```python
ds_rate = now_fps // target_fps  # e.g., 60 FPS → 30 FPS = 2x downsampling
rotations = local_quaternions[::ds_rate]
positions = local_positions[::ds_rate]
```

**Purpose:** 
- Reduce computational cost
- Standard frame rate (30 FPS typical for animation)
- Must be integer divisor: 60→30, 120→30, etc.

---

## 4. **Step 2: Forward Kinematics**

Converts **local joint rotations** → **global joint positions** in world space.

```python
skeleton = Skeleton(offsets, parents, device="cpu")
global_quat, global_pos = skeleton.fk_local_quat_np(rotations, positions[:, 0])
```

**Math:**
```
For each joint j with parent p:
  global_pos[j] = global_pos[p] + rotate(global_quat[p], offset[j])
  global_quat[j] = global_quat[p] * local_quat[j]
```

**Output:**
- `global_pos`: (N, num_joints, 3) - 3D positions in world space
- `global_quat`: (N, num_joints, 4) - Global orientations

---

## 5. **Step 3: Floor Alignment**

Places the character on the ground plane (Y = 0).

```python
# Find foot contact joints (ankles, toes)
seq = np.sort(global_pos[:, contact_ids, 1].flatten())  # All Y positions
nmin_seq = int(len(seq) * 0.1)  # Bottom 10%
floor_height = seq[:nmin_seq].mean()  # Average lowest points

# Shift entire motion down
global_pos[:, :, 1] -= floor_height
```

**Why?**
- Removes recording artifacts (character floating/underground)
- Standardizes height reference
- Critical for foot contact detection

---

## 6. **Step 4: Extract Forward Direction**

Determines which way the character is facing at each frame.

### 6a. Calculate "Across" Vector (Left-Right Axis)
```python
# Vector from right to left
across = (global_pos[:, l_hip] - global_pos[:, r_hip]) + 
         (global_pos[:, l_sdr] - global_pos[:, r_sdr])
across = normalize(across)  # Unit vector
```

Uses **hips** and **shoulders** because they're stable indicators of body orientation.

### 6b. Calculate Forward Direction
```python
# Cross product: across × up = forward
forward = np.cross(across, [0, 1, 0])  # Y-up convention
forward = normalize(forward)
```

### 6c. Smooth Forward Direction
```python
forward = gaussian_filter1d(forward, sigma=5, axis=0, mode="nearest")
```

**Why smooth?**
- Raw forward vectors are noisy (jittery limb movements)
- Gaussian filter removes high-frequency noise
- Preserves intentional turns/rotations

---

## 7. **Step 5: Root Rotation Normalization**

**Goal:** Align all poses to face the **Z+ direction** (forward axis).

### 7a. Compute Rotation to Z+
```python
target = np.array([[0, 0, 1]])  # Z+ direction (repeated N times)
root_rotations = qbetween_np(forward, target)  # Quaternion rotating forward → Z+
```

**Math:** `qbetween(A, B)` finds the shortest rotation from vector A to vector B.

### 7b. Apply Root-Invariant Rotation
```python
# Store initial rotation
root_rotation_init = root_rotations[0:1].repeat(N, axis=0)

# Make relative to initial frame (first frame → no rotation)
root_rotations = qmul(qinv(root_rotation_init), root_rotations)

# Apply rotation to all joints
global_quat = qmul(root_rotation_init, global_quat)
global_pos = qrot(root_rotation_init, global_pos)
```

**Effect:**
- Frame 0: Character faces Z+ with zero rotation
- Frame t: Character still faces Z+, rotation = how much they've turned since frame 0
- **Critical for learning:** Model learns motion patterns independent of starting orientation

### 7c. Re-compute Global Positions
```python
# Update positions after rotation normalization
global_pos = skeleton.fk_global_quat_np(global_quat, global_pos[:, 0])
```

---

## 8. **Step 6: Foot Contact Detection**

Detects when feet are touching the ground (binary labels).

### Algorithm
```python
def detect_contact(positions, thres=0.11):
    # For each foot joint (e.g., left ankle):
    velocity_squared = (pos[t+1] - pos[t])^2  # Frame-to-frame movement
    height = pos[t, Y]  # Y position
    
    # Contact if:
    contact = (velocity_squared < thres) AND (height < threshold)
```

**Parameters:**
- **Velocity threshold**: 0.11 (low movement = likely grounded)
- **Height thresholds**: 
  - Ankle: 9.0 units (higher tolerance)
  - Toe: 4.0 units (stricter, closer to ground)

**Output:** 4D binary vector per frame
```python
[left_ankle_contact, left_toe_contact, right_ankle_contact, right_toe_contact]
```

**Why important?**
- Foot contacts are **hard constraints** during motion generation
- Prevents foot sliding/skating artifacts
- Used in physics-based animation

---

## 9. **Step 7: Feature Extraction**

Constructs the final **D_POSE-dimensional** feature vector.

### 9a. Root Angular Velocity (1D)
```python
# Rotation between consecutive frames
r_velocity = qmul(r_rot[t+1], qinv(r_rot[t]))

# Convert to angle (Y-axis rotation only)
angle = arctan2(r_velocity.z, r_velocity.x) * 2
```

**Range:** (-π, π) radians/frame
- Positive = turning left
- Negative = turning right

### 9b. Root Linear Velocity (2D)
```python
# XZ displacement in character's local frame
velocity = (root_pos[t+1] - root_pos[t])  # World space
velocity = qrot(r_rot[t], velocity)       # Rotate to local frame
velocity_xz = velocity[[X, Z]]            # Only horizontal (ignore Y)
```

**Why local frame?**
- Independent of character's orientation
- Forward velocity = always positive Z
- Sideways velocity = X component

### 9c. Root Height (1D)
```python
root_y = global_pos[:, root_joint, Y]
```

Captures:
- Crouching (lower Y)
- Jumping (higher Y)
- Terrain following

### 9d. Joint Rotations (num_joints × 6)
```python
# Remove root rotation influence
joint_quat_local = qmul(root_rotation, joint_quat_global)

# Convert quaternion (4D) → continuous 6D representation
cont6d = quaternion_to_cont6d(joint_quat_local)  # (N, num_joints, 6)
```

**Why 6D instead of quaternions?**
- **Continuous:** No discontinuities (quaternion q and -q represent same rotation)
- **Easy to learn:** Neural networks struggle with quaternion constraints (unit norm)
- **No gimbal lock:** Unlike Euler angles

**6D Representation:**
```python
# First two columns of rotation matrix
R = quat_to_matrix(q)
cont6d = [R[:, 0], R[:, 1]]  # Shape: (6,) per joint
```

### 9e. Root-Invariant Positions (RIC) (num_joints × 3)
```python
# Remove root XZ translation
local_pos = global_pos.copy()
local_pos[:, :, X] -= global_pos[:, root, X]
local_pos[:, :, Z] -= global_pos[:, root, Z]

# Rotate to face Z+
local_pos = qrot(root_rotation, local_pos)
```

**Effect:**
- All joints expressed relative to root
- Root always at origin (X=0, Z=0)
- Captures body shape/posture

### 9f. Joint Velocities (num_joints × 3)
```python
local_velocity = local_pos[t+1] - local_pos[t]
```

Captures:
- Limb speeds
- Ballistic motions (punching, kicking)
- Temporal dynamics

### 9g. Foot Contacts (4D)
Binary labels from contact detection (see Step 6).

---

## 10. **Final Feature Vector Assembly**

```python
data = np.concatenate([
    r_velocity,      # (N-1, 1)   Root angular velocity
    l_velocity_xz,   # (N-1, 2)   Root linear velocity (X, Z)
    root_y,          # (N-1, 1)   Root height
    rot_data,        # (N-1, J*6) Joint rotations (6D)
    ric_data,        # (N-1, J*3) Root-invariant positions
    vel_data,        # (N-1, J*3) Joint velocities
    foot_contacts    # (N-1, 4)   Foot contact labels
], axis=-1)
```

**Total Dimensions:**
```
D_POSE = 1 + 2 + 1 + (num_joints × 6) + (num_joints × 3) + (num_joints × 3) + 4
       = 4 + num_joints × 12 + 4
       = 8 + 12 × num_joints

Example (22 joints): D_POSE = 8 + 12×22 = 272 dimensions
```

**Why N-1 frames?**
- Velocities require consecutive frames: `v[t] = pos[t+1] - pos[t]`
- Lose one frame when computing derivatives

---

## 11. **Joint Name Matching (Flexible Skeleton Support)**

Handles different skeleton naming conventions:

```python
CONTACT_JOINT_PATTERNS = {
    'left': ['leftankle', 'l_ankle', 'LAnkle', 'foot_l', ...],
    'right': ['rightankle', 'r_ankle', 'RAnkle', 'foot_r', ...]
}

FACE_JOINT_PATTERNS = {
    'r_hip': ['righthip', 'R_hip', 'RightHip', 'r_legupper', ...],
    'l_hip': ['lefthip', 'L_hip', 'LeftHip', 'l_legupper', ...]
}
```

**Matching algorithm:**
1. Try exact name match
2. Try case-insensitive partial match
3. Fallback to heuristics if not found

---

## 12. **Batch Processing Pipeline**

```python
batch_process_bvh_files(
    src_root="/path/to/bvh/files/",
    tgt_root="/path/to/output/features/",
    now_fps=30,
    target_fps=30,
    feet_thre=0.11
)
```

**Process:**
1. **Scan directories:** Find all `.bvh` files recursively
2. **Process each file:**
   - Extract features using `process_bvh_motion()`
   - Save as `.npy` (NumPy binary format)
3. **Skip existing:** Only process new files (resume capability)
4. **Error handling:** Log failures, continue processing

**Output structure:**
```
output/
  ├── walk/
  │   ├── walk_001.npy  # (N-1, D_POSE)
  │   ├── walk_002.npy
  │   └── ...
  ├── run/
  │   ├── run_001.npy
  │   └── ...
  └── ...
```

---

## 13. **Key Design Decisions**

### Root-Invariant Representation
✅ **Advantage:** Model learns motion patterns independent of:
- Starting position (XZ translation removed)
- Starting orientation (rotation normalized to Z+)
- Camera viewpoint

### Velocity-Based Features
✅ **Advantage:** Captures dynamics explicitly
- Easier for models to learn temporal patterns
- Reduces reliance on implicit differentiation

### 6D Rotation Representation
✅ **Advantage:** Avoids common pitfalls:
- **Quaternions:** q = -q ambiguity, norm constraint
- **Euler angles:** Gimbal lock, discontinuities
- **Rotation matrices:** 9D (redundant), orthogonality constraint

### Multi-Component Features
✅ **Advantage:** Modular design allows:
- Selective feature usage (e.g., ignore foot contacts)
- Weighted loss terms (e.g., emphasize root motion)
- Task-specific adaptations

---

## 14. **Example Feature Dimensions**

For a typical human skeleton (22 joints):

| Feature Component | Dimensions | Description |
|-------------------|------------|-------------|
| Root angular velocity | 1 | Y-axis rotation speed |
| Root linear velocity | 2 | XZ translation speed |
| Root height | 1 | Y position |
| Joint rotations (6D) | 22 × 6 = 132 | Continuous rotation representation |
| Root-invariant positions | 22 × 3 = 66 | Local joint positions |
| Joint velocities | 22 × 3 = 66 | Joint movement speeds |
| Foot contacts | 4 | Binary contact labels |
| **Total (D_POSE)** | **272** | Complete motion descriptor |

---

## 15. **Usage in RVQ-VAE Pipeline**

```python
# Step 1: Process BVH → Features
batch_process_bvh_files(src_root, tgt_root, now_fps=30, target_fps=30)
# Output: .npy files with shape (N-1, 272)

# Step 2: Normalize features (mean=0, std=1)
# See normalization script

# Step 3: Train RVQ-VAE on normalized features
# Input: (B, 272, N) 
# Output: Discrete tokens (B, n) where n = N/4
```

---

## 16. **Error Handling & Edge Cases**

### Missing Joint Names
```python
if len(face_joint_ids) < 4:
    logger.warning("Using alternative method for forward direction")
    # Fallback: duplicate existing joints or use first 4 joints
```

### No Foot Joints Found
```python
if len(contact_ids) == 0:
    foot_contacts = np.zeros((N-1, 4))  # All zeros (no contacts)
```

### Variable Skeleton Sizes
- Automatically adapts to any number of joints
- Feature dimension = 8 + 12 × num_joints

---

## Summary

This pipeline transforms **raw motion capture data** into a **learnable representation** that:
1. **Removes variability:** Root-invariant, rotation-normalized
2. **Captures dynamics:** Velocities, accelerations
3. **Preserves constraints:** Foot contacts, bone lengths (implicit in positions)
4. **Enables learning:** Continuous, differentiable features
5. **Supports reconstruction:** All information needed to rebuild poses

The output features are then **normalized** and fed into the **RVQ-VAE encoder** to create compact discrete token representations suitable for transformer-based motion generation models like MoMask.