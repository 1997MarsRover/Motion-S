#!/usr/bin/env python3
"""
Script to add hierarchy.txt to all BVH files in motion-s directory.
This creates complete BVH files with both HIERARCHY and MOTION sections.
"""

import os
from pathlib import Path


def construct_bvh_files():
    """Add hierarchy.txt to all BVH files in motion-s directory."""
    
    # Get the script directory and project root
    script_dir = Path(__file__).parent
    project_root = script_dir.parent
    
    # Paths
    hierarchy_file = project_root / "utils" / "hierarchy.txt"
    motion_dir = project_root / "motion-s"
    
    # Check if hierarchy file exists
    if not hierarchy_file.exists():
        print(f"Error: {hierarchy_file} not found!")
        return
    
    # Check if motion-s directory exists
    if not motion_dir.exists():
        print(f"Error: {motion_dir} directory not found!")
        return
    
    # Read hierarchy content
    print(f"Reading hierarchy from {hierarchy_file}...")
    with open(hierarchy_file, 'r') as f:
        hierarchy_content = f.read()
    
    # Ensure hierarchy ends with a newline
    if not hierarchy_content.endswith('\n'):
        hierarchy_content += '\n'
    
    # Get all BVH files
    bvh_files = list(motion_dir.glob("*.bvh"))
    
    if not bvh_files:
        print(f"No BVH files found in {motion_dir}")
        return
    
    print(f"Found {len(bvh_files)} BVH files to process...")
    
    # Process each BVH file
    processed = 0
    errors = 0
    
    for bvh_file in sorted(bvh_files):
        try:
            # Read the existing BVH file (which contains MOTION section)
            with open(bvh_file, 'r') as f:
                motion_content = f.read()
            
            # Check if file already has HIERARCHY section
            if motion_content.strip().startswith('HIERARCHY'):
                print(f"  Skipping {bvh_file.name} - already has HIERARCHY section")
                continue
            
            # Combine hierarchy and motion sections
            complete_bvh = hierarchy_content + motion_content
            
            # Write back to the file
            with open(bvh_file, 'w') as f:
                f.write(complete_bvh)
            
            processed += 1
            if processed % 100 == 0:
                print(f"  Processed {processed} files...")
                
        except Exception as e:
            print(f"  Error processing {bvh_file.name}: {e}")
            errors += 1
    
    print(f"\nDone! Processed {processed} files, {errors} errors.")


if __name__ == "__main__":
    construct_bvh_files()

