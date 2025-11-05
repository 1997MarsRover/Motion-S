import numpy as np
import argparse

def zscore_normalize(features, mean=None, std=None, eps=1e-8):
    """
    Apply Z-score normalization: (features - mean) / std.
    If mean/std not provided, compute them across all frames and features (flattens to 1D).
    Returns: normalized_features (N, D), computed_mean (1, D), computed_std (1, D)
    """
    if mean is None or std is None:
        # Compute across entire dataset (all frames, all dims)
        flat = features.reshape(-1)
        overall_mean = np.mean(flat)
        overall_std = np.std(flat)
        mean = np.full(features.shape[1], overall_mean)
        std = np.full(features.shape[1], overall_std)
        std[std < eps] = eps  # Avoid div by zero
    
    normalized = (features - mean) / std
    return normalized, mean, std

def main(input_npz='centered_pose_features.npz'):
    """
    Load centered D_POSE features, apply Z-score normalization (compute mean/std across all frames/dims),
    and save to 'normalized_pose_features.npz'.
    Note: In practice, load pre-computed mean/std from full training set (multiple sequences).
    Here, computes per-sequence for demo.
    """
    # Load input
    data = np.load(input_npz)
    d_pose = data['d_pose']  # (N, D_POSE)
    num_frames, d_pose_dim = d_pose.shape
    
    # Normalize
    normalized_d_pose, mean, std = zscore_normalize(d_pose)
    
    # Save
    output_file = 'normalized_pose_features.npz'
    np.savez(output_file,
             d_pose=normalized_d_pose,
             mean=mean,  # (D_POSE,)
             std=std,    # (D_POSE,)
             original_d_pose=d_pose,  # Optional: for verification
             frame_time=data['frame_time'],
             joint_order=data['joint_order'])
    
    print(f"Saved normalized D_POSE features (shape: {normalized_d_pose.shape}) to {output_file}")
    print(f"Applied Z-score: mean={np.mean(mean):.3f}, std={np.mean(std):.3f} (per-dim scalars across all frames)")
    print("Verification: post-norm mean={:.3f}, std={:.3f}".format(
          np.mean(normalized_d_pose), np.std(normalized_d_pose)))
    print("Load example: data = np.load('normalized_pose_features.npz'); d_pose = data['d_pose']")
    print("For full training: compute aggregate mean/std across all sequences, then apply.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Apply Z-score normalization to D_POSE features.")
    parser.add_argument("--input_npz", default="centered_pose_features.npz",
                        help="Path to centered features .npz.")
    args = parser.parse_args()
    main(args.input_npz)