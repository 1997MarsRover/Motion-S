#!/usr/bin/env python3
"""
BVH Static Frame Analyzer
Identifies static/frozen frames at start and end of BVH motion clips.

Static frames are detected by:
1. Consecutive identical frames (pose held)
2. Frames with minimal velocity (near-zero motion)

This helps trim idle poses before stitching animations together.
"""

import os
import numpy as np
from pathlib import Path
from typing import Tuple, List, Dict
import argparse
from tqdm import tqdm
import json


def parse_bvh_motion(bvh_path: str) -> Tuple[np.ndarray, float, int]:
    """Parse BVH file and extract motion data.
    
    Returns:
        motion_data: numpy array of shape (frames, channels)
        frame_time: time per frame in seconds
        motion_start_line: line number where motion data begins
    """
    with open(bvh_path, 'r') as f:
        lines = f.readlines()
    
    motion_idx = 0
    frame_time = 0.033333
    
    for i, line in enumerate(lines):
        if 'Frame Time:' in line:
            frame_time = float(line.split(':')[-1])
            motion_idx = i + 1
            break
    
    motion_data = np.array([
        list(map(float, l.split())) 
        for l in lines[motion_idx:] if l.strip()
    ])
    
    return motion_data, frame_time, motion_idx


def find_static_frames_start(motion_data: np.ndarray, 
                              velocity_threshold: float = 0.1,
                              min_static_frames: int = 3) -> int:
    """Find the number of static frames at the start of the clip.
    
    Uses frame-to-frame velocity to detect when motion begins.
    Ignores root position (first 3 channels) for velocity calculation.
    
    Returns:
        Number of static frames at the start (to be trimmed)
    """
    if len(motion_data) < 2:
        return 0
    
    # Calculate frame-to-frame differences (velocity), ignoring root position
    # Root = channels 0-2 (position), 3-5 (rotation) - we ignore position
    pose_data = motion_data[:, 6:]  # Skip root position and rotation
    
    velocities = np.abs(np.diff(pose_data, axis=0))
    max_velocity_per_frame = np.max(velocities, axis=1)
    
    # Find first frame where motion exceeds threshold
    static_count = 0
    for i, vel in enumerate(max_velocity_per_frame):
        if vel < velocity_threshold:
            static_count += 1
        else:
            break
    
    # Also check for identical frames (exact duplicates)
    for i in range(min(static_count + 5, len(motion_data) - 1)):
        if np.allclose(motion_data[i], motion_data[i + 1], atol=1e-6):
            if i >= static_count:
                static_count = i + 1
        else:
            break
    
    return static_count


def find_static_frames_end(motion_data: np.ndarray,
                            velocity_threshold: float = 0.1,
                            min_static_frames: int = 3) -> int:
    """Find the number of static frames at the end of the clip.
    
    Returns:
        Number of static frames at the end (to be trimmed)
    """
    if len(motion_data) < 2:
        return 0
    
    # Flip and use same logic as start
    reversed_data = motion_data[::-1]
    return find_static_frames_start(reversed_data, velocity_threshold, min_static_frames)


def find_identical_frame_runs(motion_data: np.ndarray) -> Tuple[int, int]:
    """Find runs of completely identical frames at start and end.
    
    Returns:
        (identical_at_start, identical_at_end)
    """
    n_frames = len(motion_data)
    
    # Find identical frames at start
    start_identical = 0
    for i in range(n_frames - 1):
        if np.allclose(motion_data[i], motion_data[i + 1], atol=1e-6):
            start_identical = i + 1
        else:
            break
    
    # Find identical frames at end
    end_identical = 0
    for i in range(n_frames - 1, 0, -1):
        if np.allclose(motion_data[i], motion_data[i - 1], atol=1e-6):
            end_identical = n_frames - i
        else:
            break
    
    return start_identical, end_identical


def analyze_bvh_file(bvh_path: str, 
                      velocity_threshold: float = 0.1) -> Dict:
    """Analyze a single BVH file for static frames.
    
    Returns:
        Dictionary with analysis results
    """
    try:
        motion_data, frame_time, _ = parse_bvh_motion(bvh_path)
        
        total_frames = len(motion_data)
        
        # Find identical frame runs
        identical_start, identical_end = find_identical_frame_runs(motion_data)
        
        # Find low-motion frames
        static_start = find_static_frames_start(motion_data, velocity_threshold)
        static_end = find_static_frames_end(motion_data, velocity_threshold)
        
        # Use max of identical and low-motion detection
        trim_start = max(identical_start, static_start)
        trim_end = max(identical_end, static_end)
        
        active_frames = total_frames - trim_start - trim_end
        
        return {
            'file': bvh_path,
            'total_frames': total_frames,
            'frame_time': frame_time,
            'duration_sec': total_frames * frame_time,
            'identical_start': identical_start,
            'identical_end': identical_end,
            'static_start': static_start,
            'static_end': static_end,
            'recommended_trim_start': trim_start,
            'recommended_trim_end': trim_end,
            'active_frames': max(0, active_frames),
            'active_duration_sec': max(0, active_frames * frame_time),
        }
    
    except Exception as e:
        return {
            'file': bvh_path,
            'error': str(e)
        }


def analyze_directory(dataset_dir: str, 
                       velocity_threshold: float = 0.1,
                       sample_size: int = None) -> List[Dict]:
    """Analyze all BVH files in a dataset directory.
    
    Args:
        dataset_dir: Path to dataset directory
        velocity_threshold: Threshold for detecting motion
        sample_size: If set, only analyze this many files (for quick check)
    
    Returns:
        List of analysis results
    """
    bvh_files = []
    
    for root, dirs, files in os.walk(dataset_dir):
        for f in files:
            if f.endswith('.bvh'):
                # Skip stitched output files (named after their parent directory)
                parent_name = os.path.basename(root)
                if f == f"{parent_name}.bvh":
                    continue
                bvh_files.append(os.path.join(root, f))
    
    if sample_size:
        import random
        bvh_files = random.sample(bvh_files, min(sample_size, len(bvh_files)))
    
    results = []
    for bvh_path in tqdm(bvh_files, desc="Analyzing BVH files"):
        results.append(analyze_bvh_file(bvh_path, velocity_threshold))
    
    return results


def print_summary(results: List[Dict]):
    """Print summary statistics of the analysis."""
    valid_results = [r for r in results if 'error' not in r]
    
    if not valid_results:
        print("No valid results to summarize.")
        return
    
    print("\n" + "="*60)
    print("STATIC FRAME ANALYSIS SUMMARY")
    print("="*60)
    
    print(f"\nFiles analyzed: {len(valid_results)}")
    
    # Identical frames stats
    identical_starts = [r['identical_start'] for r in valid_results]
    identical_ends = [r['identical_end'] for r in valid_results]
    
    print(f"\n--- Identical Frame Runs ---")
    print(f"At START: min={min(identical_starts)}, max={max(identical_starts)}, "
          f"avg={np.mean(identical_starts):.1f}, median={np.median(identical_starts):.1f}")
    print(f"At END:   min={min(identical_ends)}, max={max(identical_ends)}, "
          f"avg={np.mean(identical_ends):.1f}, median={np.median(identical_ends):.1f}")
    
    # Low motion frames stats
    static_starts = [r['static_start'] for r in valid_results]
    static_ends = [r['static_end'] for r in valid_results]
    
    print(f"\n--- Low-Motion Frames (velocity < threshold) ---")
    print(f"At START: min={min(static_starts)}, max={max(static_starts)}, "
          f"avg={np.mean(static_starts):.1f}, median={np.median(static_starts):.1f}")
    print(f"At END:   min={min(static_ends)}, max={max(static_ends)}, "
          f"avg={np.mean(static_ends):.1f}, median={np.median(static_ends):.1f}")
    
    # Recommended trims
    trim_starts = [r['recommended_trim_start'] for r in valid_results]
    trim_ends = [r['recommended_trim_end'] for r in valid_results]
    
    print(f"\n--- Recommended Trim Frames ---")
    print(f"At START: min={min(trim_starts)}, max={max(trim_starts)}, "
          f"avg={np.mean(trim_starts):.1f}, median={np.median(trim_starts):.1f}")
    print(f"At END:   min={min(trim_ends)}, max={max(trim_ends)}, "
          f"avg={np.mean(trim_ends):.1f}, median={np.median(trim_ends):.1f}")
    
    # Duration stats
    total_durations = [r['duration_sec'] for r in valid_results]
    active_durations = [r['active_duration_sec'] for r in valid_results]
    
    print(f"\n--- Duration Impact ---")
    print(f"Average total duration:  {np.mean(total_durations):.2f}s")
    print(f"Average active duration: {np.mean(active_durations):.2f}s")
    print(f"Average time saved:      {np.mean(total_durations) - np.mean(active_durations):.2f}s per clip")
    
    # Show distribution of trim amounts
    print(f"\n--- Trim Distribution ---")
    for thresh in [0, 5, 10, 15, 20, 30, 50]:
        start_above = sum(1 for t in trim_starts if t > thresh)
        end_above = sum(1 for t in trim_ends if t > thresh)
        print(f">{thresh} frames: START={start_above} ({100*start_above/len(valid_results):.1f}%), "
              f"END={end_above} ({100*end_above/len(valid_results):.1f}%)")
    
    # Show some examples with high trim counts
    print(f"\n--- Files with Most Static Frames ---")
    sorted_by_total_trim = sorted(valid_results, 
                                   key=lambda x: x['recommended_trim_start'] + x['recommended_trim_end'],
                                   reverse=True)
    for r in sorted_by_total_trim[:5]:
        print(f"  {os.path.basename(r['file'])}: "
              f"start={r['recommended_trim_start']}, end={r['recommended_trim_end']}, "
              f"total={r['total_frames']}")


def main():
    parser = argparse.ArgumentParser(description="Analyze BVH files for static frames")
    parser.add_argument('--dataset-dir', 
                        default='/home/anthony_signvrse/KaggleXsignvrse/dataset',
                        help='Path to dataset directory')
    parser.add_argument('--velocity-threshold', type=float, default=0.5,
                        help='Velocity threshold for motion detection (degrees/frame)')
    parser.add_argument('--sample', type=int, default=None,
                        help='Only analyze this many random files (for quick check)')
    parser.add_argument('--output', type=str, default=None,
                        help='Save detailed results to JSON file')
    parser.add_argument('--single-file', type=str, default=None,
                        help='Analyze a single BVH file')
    
    args = parser.parse_args()
    
    if args.single_file:
        result = analyze_bvh_file(args.single_file, args.velocity_threshold)
        print(json.dumps(result, indent=2))
        return
    
    print(f"Analyzing BVH files in: {args.dataset_dir}")
    print(f"Velocity threshold: {args.velocity_threshold}")
    if args.sample:
        print(f"Sampling {args.sample} files")
    
    results = analyze_directory(args.dataset_dir, 
                                 args.velocity_threshold,
                                 args.sample)
    
    print_summary(results)
    
    if args.output:
        with open(args.output, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nDetailed results saved to: {args.output}")


if __name__ == "__main__":
    main()

