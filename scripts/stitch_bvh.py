#!/usr/bin/env python3
"""
BVH Animation Stitching Script - Smart Trimming Version
- Automatic detection and removal of frozen/static frames
- No trimming at start (motion begins immediately)
- Dynamic trimming at end (removes idle pose holds)
- Root position/rotation zeroing
"""

import os
import csv
import numpy as np
from scipy.signal import savgol_filter
from pathlib import Path
from typing import List, Tuple, Dict, Optional
import argparse
from tqdm import tqdm
import logging

# Setup basic logging to a file so the console stays clean for TQDM
logging.basicConfig(
    filename='stitching_errors.log',
    level=logging.ERROR,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

# --- STATIC FRAME DETECTION ---

def find_frozen_frames_end(motion_data: np.ndarray, min_keep: int = 10) -> int:
    """Find number of frozen/identical frames at the end of clip.
    
    Returns:
        Number of frames to trim from end
    """
    n_frames = len(motion_data)
    if n_frames < min_keep + 2:
        return 0
    
    # Count identical frames from the end
    frozen_count = 0
    for i in range(n_frames - 1, 0, -1):
        if np.allclose(motion_data[i], motion_data[i - 1], atol=1e-5):
            frozen_count += 1
        else:
            break
    
    # Keep at least min_keep frames
    max_trim = n_frames - min_keep
    return min(frozen_count, max_trim)


def find_static_frames_end(motion_data: np.ndarray, 
                           velocity_threshold: float = 0.1,
                           min_keep: int = 10) -> int:
    """Find number of low-motion frames at the end of clip.
    
    Uses frame-to-frame velocity to detect when motion stops.
    
    Returns:
        Number of frames to trim from end
    """
    n_frames = len(motion_data)
    if n_frames < min_keep + 2:
        return 0
    
    # Calculate velocities (ignore root position channels 0-2)
    pose_data = motion_data[:, 6:]  # Skip root pos and rot
    velocities = np.abs(np.diff(pose_data, axis=0))
    max_vel_per_frame = np.max(velocities, axis=1)
    
    # Count static frames from the end
    static_count = 0
    for i in range(len(max_vel_per_frame) - 1, -1, -1):
        if max_vel_per_frame[i] < velocity_threshold:
            static_count += 1
        else:
            break
    
    max_trim = n_frames - min_keep
    return min(static_count, max_trim)


def smart_trim_clip(motion_data: np.ndarray, 
                    velocity_threshold: float = 0.5,
                    min_keep: int = 15) -> np.ndarray:
    """Smart trim: remove frozen/static frames from end only.
    
    Based on analysis: clips have ~100 frozen frames at end, 0 at start.
    """
    if len(motion_data) <= min_keep:
        return motion_data
    
    # Detect frozen frames (identical consecutive frames)
    frozen_end = find_frozen_frames_end(motion_data, min_keep)
    
    # Detect static frames (low velocity)
    static_end = find_static_frames_end(motion_data, velocity_threshold, min_keep)
    
    # Use the larger of the two detections
    trim_end = max(frozen_end, static_end)
    
    if trim_end > 0:
        return motion_data[:-trim_end]
    return motion_data


# --- CORE STITCHING LOGIC ---

def stitch_clips_list(clips: List[np.ndarray]) -> np.ndarray:
    """Concatenate clips with root zeroing."""
    if not clips:
        return np.array([])
    
    result_clips = []
    for clip in clips:
        # Zero root position and rotation for each clip
        clip = clip.copy()
        clip[:, :6] = 0.0
        result_clips.append(clip)
    
    return np.vstack(result_clips)


# --- UTILITIES ---

def parse_bvh_motion(bvh_path: str) -> Tuple[np.ndarray, float, List[str]]:
    with open(bvh_path, 'r') as f:
        lines = f.readlines()
    
    motion_idx = 0
    frame_time = 0.033333
    header = []
    
    for i, line in enumerate(lines):
        header.append(line)
        if 'MOTION' in line:
            motion_idx = i
        if 'Frame Time:' in line:
            frame_time = float(line.split(':')[-1])
            motion_idx = i + 1
            break
            
    motion_data = np.array([list(map(float, l.split())) for l in lines[motion_idx:] if l.strip()])
    return motion_data, frame_time, header

def write_bvh(output_path: str, header: List[str], motion_data: np.ndarray, frame_time: float):
    with open(output_path, 'w') as f:
        for line in header:
            if 'Frames:' in line: break
            f.write(line)
        f.write(f"Frames: {len(motion_data)}\n")
        f.write(f"Frame Time: {frame_time}\n")
        for frame in motion_data:
            f.write(" ".join(f"{v:.6f}" for v in frame) + "\n")


# --- PROCESSING ---

def process_sentence(sentence_id, sentence_dir, bvh_sequence, args) -> Tuple[bool, int]:
    """Process a sentence and return (success, frames_trimmed)."""
    output_path = Path(sentence_dir) / f"{sentence_id}.bvh"
    
    # Check if we should skip
    if output_path.exists() and not args.overwrite:
        return True, 0  # Count as success because it exists

    clips = []
    header = None
    frame_time = 0.033333
    total_trimmed = 0

    for bvh_name in bvh_sequence:
        # Handle case-insensitivity: try original, lowercase, and uppercase
        path = Path(sentence_dir) / bvh_name
        if not path.exists():
            path = Path(sentence_dir) / bvh_name.lower()
        if not path.exists():
            path = Path(sentence_dir) / bvh_name.upper()
        if not path.exists():
            logging.warning(f"File {bvh_name} missing in {sentence_id}")
            continue

        try:
            data, ft, head = parse_bvh_motion(str(path))
            original_frames = len(data)
            
            # Smart trim: detect and remove frozen frames from end
            trimmed_data = smart_trim_clip(
                data, 
                velocity_threshold=args.velocity_threshold,
                min_keep=args.min_keep_frames
            )
            
            total_trimmed += original_frames - len(trimmed_data)
            clips.append(trimmed_data)
            
            if header is None:
                header = head
                frame_time = ft
        except Exception as e:
            logging.error(f"Failed to parse {bvh_name}: {e}")
            continue

    if not clips:
        return False, 0

    stitched = stitch_clips_list(clips)

    if len(stitched) > args.window_length:
        # polyorder 3 for cubic smoothing
        stitched = savgol_filter(stitched, args.window_length, 3, axis=0)

    # Zero out root position (0-2) and rotation (3-5) for final output
    stitched[:, :6] = 0.0

    write_bvh(str(output_path), header, stitched, frame_time)
    return True, total_trimmed


def main():
    parser = argparse.ArgumentParser(
        description="Stitch BVH animations with smart static frame removal"
    )
    parser.add_argument('--dataset-dir', default='/home/anthony_signvrse/KaggleXsignvrse/dataset')
    parser.add_argument('--csv-file', default='/home/anthony_signvrse/KaggleXsignvrse/scripts/filtered_low_fingerspelling.csv')
    parser.add_argument('--velocity-threshold', type=float, default=0.5,
                        help='Velocity threshold for detecting static frames (default: 0.5)')
    parser.add_argument('--min-keep-frames', type=int, default=15,
                        help='Minimum frames to keep per clip after trimming (default: 15)')
    parser.add_argument('--window-length', type=int, default=11,
                        help='Savgol filter window length for smoothing (default: 11)')
    parser.add_argument('--overwrite', action='store_true', 
                        help="Replace files if they already exist")
    args = parser.parse_args()

    # Load CSV data
    tasks = []
    if not os.path.exists(args.csv_file):
        print(f"Error: CSV file {args.csv_file} not found.")
        return

    with open(args.csv_file, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            tasks.append({
                'id': row['id'],
                'seq': [n.strip() + ".bvh" for n in row['bvh_files'].split(',')]
            })

    print(f"Starting stitcher: Processing {len(tasks)} items...")
    print(f"Smart trimming: velocity_threshold={args.velocity_threshold}, min_keep={args.min_keep_frames}")
    if args.overwrite:
        print("Overwrite mode: ON (Replacing existing files)")
    else:
        print("Overwrite mode: OFF (Skipping existing files)")

    success_count = 0
    total_frames_trimmed = 0
    
    for task in tqdm(tasks, desc="Stitching BVHs", unit="sent"):
        s_dir = Path(args.dataset_dir) / task['id']
        
        if s_dir.exists():
            success, trimmed = process_sentence(task['id'], s_dir, task['seq'], args)
            if success:
                success_count += 1
                total_frames_trimmed += trimmed
        else:
            logging.error(f"Directory missing: {s_dir}")

    print(f"\nDone! Processed: {success_count} / {len(tasks)}")
    print(f"Total frozen frames removed: {total_frames_trimmed:,}")
    print(f"Time saved: ~{total_frames_trimmed * 0.0417:.1f} seconds (at 24fps)")
    print(f"Check 'stitching_errors.log' for any issues.")

if __name__ == "__main__":
    main()