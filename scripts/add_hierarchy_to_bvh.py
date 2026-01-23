#!/usr/bin/env python3
"""
Add Skeleton Hierarchy to Stitched BVH Files

This script adds the skeleton hierarchy from utils/hierarchy.txt to all
stitched BVH files that are missing it. Stitched files are identified as
BVH files named after their parent directory (e.g., dataset/1630/1630.bvh).
"""

import os
from pathlib import Path
from tqdm import tqdm
import argparse


def load_hierarchy(hierarchy_path: str) -> str:
    """Load the skeleton hierarchy from file."""
    with open(hierarchy_path, 'r') as f:
        return f.read()


def check_has_hierarchy(bvh_path: str) -> bool:
    """Check if a BVH file already has a HIERARCHY section."""
    with open(bvh_path, 'r') as f:
        first_line = f.readline().strip()
    return first_line.upper() == "HIERARCHY"


def add_hierarchy_to_bvh(bvh_path: str, hierarchy: str) -> bool:
    """
    Add hierarchy to a BVH file that's missing it.
    
    Returns:
        True if file was modified, False if skipped
    """
    # Check if already has hierarchy
    if check_has_hierarchy(bvh_path):
        return False
    
    # Read current content (should start with MOTION)
    with open(bvh_path, 'r') as f:
        content = f.read()
    
    # Verify it starts with MOTION (our stitched files)
    if not content.strip().startswith("MOTION"):
        return False
    
    # Write hierarchy + content
    with open(bvh_path, 'w') as f:
        f.write(hierarchy)
        if not hierarchy.endswith('\n'):
            f.write('\n')
        f.write(content)
    
    return True


def find_stitched_bvh_files(dataset_dir: str) -> list:
    """
    Find all stitched BVH files in the dataset directory.
    
    Stitched files are named after their parent directory:
    dataset/1630/1630.bvh, dataset/1885/1885.bvh, etc.
    """
    stitched_files = []
    dataset_path = Path(dataset_dir)
    
    for folder in os.listdir(dataset_path):
        folder_path = dataset_path / folder
        if not folder_path.is_dir():
            continue
        
        # Look for stitched BVH file (named after the folder)
        stitched_bvh = folder_path / f"{folder}.bvh"
        if stitched_bvh.exists():
            stitched_files.append(str(stitched_bvh))
    
    return stitched_files


def main():
    parser = argparse.ArgumentParser(
        description="Add skeleton hierarchy to stitched BVH files"
    )
    parser.add_argument('--dataset-dir', 
                        default='/home/anthony_signvrse/KaggleXsignvrse/dataset',
                        help='Directory containing stitched BVH files')
    parser.add_argument('--hierarchy-file',
                        default='/home/anthony_signvrse/KaggleXsignvrse/utils/hierarchy.txt',
                        help='Path to skeleton hierarchy file')
    parser.add_argument('--dry-run', action='store_true',
                        help='Show what would be done without making changes')
    
    args = parser.parse_args()
    
    # Load hierarchy
    print(f"Loading hierarchy from: {args.hierarchy_file}")
    if not os.path.exists(args.hierarchy_file):
        print(f"Error: Hierarchy file not found: {args.hierarchy_file}")
        return
    
    hierarchy = load_hierarchy(args.hierarchy_file)
    print(f"Hierarchy loaded ({len(hierarchy)} characters)")
    
    # Find stitched BVH files
    print(f"\nScanning for stitched BVH files in: {args.dataset_dir}")
    stitched_files = find_stitched_bvh_files(args.dataset_dir)
    print(f"Found {len(stitched_files)} stitched BVH files")
    
    if len(stitched_files) == 0:
        print("No stitched BVH files found.")
        return
    
    # Process files
    modified = 0
    skipped = 0
    errors = 0
    
    for bvh_path in tqdm(stitched_files, desc="Adding hierarchy"):
        try:
            if args.dry_run:
                has_hierarchy = check_has_hierarchy(bvh_path)
                if not has_hierarchy:
                    modified += 1
                else:
                    skipped += 1
            else:
                if add_hierarchy_to_bvh(bvh_path, hierarchy):
                    modified += 1
                else:
                    skipped += 1
        except Exception as e:
            errors += 1
            print(f"\nError processing {bvh_path}: {e}")
    
    # Summary
    print(f"\n{'DRY RUN - ' if args.dry_run else ''}Done!")
    print(f"  Modified: {modified}")
    print(f"  Skipped (already has hierarchy): {skipped}")
    print(f"  Errors: {errors}")


if __name__ == "__main__":
    main()


