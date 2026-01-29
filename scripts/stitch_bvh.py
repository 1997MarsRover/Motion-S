#!/usr/bin/env python3
import os
import csv
import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.signal import savgol_filter
from pathlib import Path
from typing import List, Tuple, Dict
import argparse
from tqdm import tqdm
import logging

# Setup logging
logging.basicConfig(
    filename='stitching_pro.log',
    level=logging.ERROR,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

def get_rotation_order(header: List[str]) -> str:
    for line in header:
        if 'CHANNELS 3' in line:
            parts = line.split('CHANNELS 3')[-1].strip().split()
            return "".join([p[0] for p in parts if 'rotation' in p.lower()]).upper()
    return 'XYZ'

def find_static_frames_end(motion_data: np.ndarray, threshold: float = 0.5, min_keep: int = 15) -> int:
    n_frames = len(motion_data)
    if n_frames < min_keep + 2: return 0
    pose_data = motion_data[:, 6:]
    velocities = np.abs(np.diff(pose_data, axis=0))
    max_vel_per_frame = np.max(velocities, axis=1)
    static_count = 0
    for i in range(len(max_vel_per_frame) - 1, -1, -1):
        if max_vel_per_frame[i] < threshold:
            static_count += 1
        else: break
    return min(static_count, n_frames - min_keep)

def blend_clips_quaternion(clip_a: np.ndarray, clip_b: np.ndarray, order: str, blend_range: int = 10) -> np.ndarray:
    if len(clip_a) < blend_range or len(clip_b) < blend_range:
        return np.vstack([clip_a, clip_b])
    trans_a, trans_b = clip_a[-blend_range:], clip_b[:blend_range]
    weights = np.linspace(0, 1, blend_range)
    weights = weights * weights * (3.0 - 2.0 * weights)
    blended = np.zeros_like(trans_a)
    for i in range(3):
        blended[:, i] = (1 - weights) * trans_a[:, i] + weights * trans_b[:, i]
    for j in range(3, clip_a.shape[1], 3):
        rot_a = R.from_euler(order, trans_a[:, j:j+3], degrees=True)
        rot_b = R.from_euler(order, trans_b[:, j:j+3], degrees=True)
        for f in range(blend_range):
            q_a, q_b = rot_a[f].as_quat(), rot_b[f].as_quat()
            if np.dot(q_a, q_b) < 0: q_b = -q_b
            q_blend = (1 - weights[f]) * q_a + weights[f] * q_b
            q_norm = np.linalg.norm(q_blend)
            if q_norm > 0: q_blend /= q_norm
            blended[f, j:j+3] = R.from_quat(q_blend).as_euler(order, degrees=True)
    return np.vstack([clip_a[:-blend_range], blended, clip_b[blend_range:]])

def parse_bvh_motion(bvh_path: str):
    with open(bvh_path, 'r') as f:
        lines = f.readlines()
    motion_idx, frame_time, header = 0, 0.033333, []
    for i, line in enumerate(lines):
        header.append(line)
        if 'MOTION' in line: motion_idx = i
        if 'Frame Time:' in line:
            frame_time = float(line.split(':')[-1])
            motion_idx = i + 1
            break
    data = np.array([list(map(float, l.split())) for l in lines[motion_idx:] if l.strip()])
    return data, frame_time, header

def write_bvh(path, header, data, ft):
    with open(path, 'w') as f:
        for line in header:
            if 'Frames:' in line: break
            f.write(line)
        f.write(f"Frames: {len(data)}\nFrame Time: {ft}\n")
        for frame in data:
            f.write(" ".join(f"{v:.6f}" for v in frame) + "\n")

def process_sentence(task: Dict, args, output_dir: Path = None):
    s_id = task['id']
    s_dir = Path(args.dataset_dir) / s_id
    
    # Use custom output directory if provided, otherwise use source directory
    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"{s_id}.bvh"
    else:
        output_path = s_dir / f"{s_id}.bvh"

    if not s_dir.exists():
        logging.error(f"Directory missing: {s_dir}")
        return False

    if output_path.exists() and not args.overwrite:
        return True

    clips, header, ft, rot_order = [], None, 0.033333, 'XYZ'
    
    for bvh_name in task['seq']:
        # restored case-insensitive path logic
        path = s_dir / bvh_name
        if not path.exists(): path = s_dir / bvh_name.lower()
        if not path.exists(): path = s_dir / bvh_name.upper()
        if not path.exists():
            logging.warning(f"File {bvh_name} missing in {s_id}")
            continue

        try:
            data, frame_t, head = parse_bvh_motion(str(path))
            if len(data) == 0: continue
            
            trimmed = data[:-find_static_frames_end(data, args.velocity_threshold, args.min_keep_frames)] if len(data) > args.min_keep_frames else data
            trimmed = trimmed.copy()
            trimmed[:, :6] = 0.0
            clips.append(trimmed)
            if header is None:
                header, ft = head, frame_t
                rot_order = get_rotation_order(header)
        except Exception as e:
            logging.error(f"Error parsing {path}: {e}")

    if not clips:
        return False

    stitched = clips[0]
    for i in range(1, len(clips)):
        stitched = blend_clips_quaternion(stitched, clips[i], rot_order, args.blend_frames)

    if len(stitched) > args.window_length:
        stitched[:, 6:] = savgol_filter(stitched[:, 6:], args.window_length, 3, axis=0)
    
    stitched[:, :6] = 0.0
    write_bvh(str(output_path), header, stitched, ft)
    return True

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset-dir', default='/home/anthony_signvrse/KaggleXsignvrse/dataset')
    parser.add_argument('--csv-file', default='/home/anthony_signvrse/KaggleXsignvrse/scripts/filtered_low_fingerspelling.csv')
    parser.add_argument('--output-dir', type=str, default=None, help='Custom output directory for stitched BVH files')
    parser.add_argument('--sample-size', type=int, default=None, help='Number of samples to process (for testing)')
    parser.add_argument('--velocity-threshold', type=float, default=1.0)
    parser.add_argument('--min-keep-frames', type=int, default=15)
    parser.add_argument('--blend-frames', type=int, default=60)
    parser.add_argument('--window-length', type=int, default=60)
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()

    tasks = []
    with open(args.csv_file, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            tasks.append({'id': row['id'], 'seq': [n.strip() + ".bvh" for n in row['bvh_files'].split(',')]})

    # Filter to only tasks where the directory actually exists
    dataset_path = Path(args.dataset_dir)
    original_count = len(tasks)
    tasks = [t for t in tasks if (dataset_path / t['id']).exists()]
    print(f"Found {len(tasks)} sentence directories in {args.dataset_dir} (out of {original_count} in CSV)")

    # Limit to sample size if specified
    if args.sample_size:
        tasks = tasks[:args.sample_size]
        print(f"Processing sample of {len(tasks)} items")
    
    # Setup output directory
    output_dir = Path(args.output_dir) if args.output_dir else None
    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        print(f"Output directory: {output_dir}")

    success_count = 0
    for task in tqdm(tasks, desc="Stitching BVHs"):
        if process_sentence(task, args, output_dir):
            success_count += 1
            
    print(f"Completed: {success_count}/{len(tasks)}")

if __name__ == "__main__":
    main()