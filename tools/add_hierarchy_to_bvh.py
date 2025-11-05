#!/usr/bin/env python3
"""
Script to add hierarchy.txt content above the motion data for all BVH files in motion-s directory.
"""

import os
from pathlib import Path

def add_hierarchy_to_bvh():
    # Get the script directory
    script_dir = Path(__file__).parent
    project_root = script_dir.parent
    
    # Paths
    hierarchy_file = script_dir / "hierarchy.txt"
    motion_s_dir = project_root / "motion-s"
    
    # Check if hierarchy.txt exists
    if not hierarchy_file.exists():
        print(f"Error: {hierarchy_file} not found!")
        return
    
    # Check if motion-s directory exists
    if not motion_s_dir.exists():
        print(f"Error: {motion_s_dir} not found!")
        return
    
    # Read hierarchy content
    with open(hierarchy_file, 'r', encoding='utf-8') as f:
        hierarchy_content = f.read().rstrip() + '\n'
    
    # Find all BVH files in motion-s directory
    bvh_files = list(motion_s_dir.glob("*.bvh"))
    
    if not bvh_files:
        print(f"No BVH files found in {motion_s_dir}")
        return
    
    print(f"Found {len(bvh_files)} BVH files to process...")
    
    # Process each BVH file
    processed = 0
    for bvh_file in sorted(bvh_files):
        try:
            # Read the existing BVH file
            with open(bvh_file, 'r', encoding='utf-8') as f:
                motion_data = f.read()
            
            # Check if hierarchy already exists (starts with HIERARCHY)
            if motion_data.strip().startswith('HIERARCHY'):
                # Remove blank lines between HIERARCHY and MOTION sections
                lines = motion_data.splitlines(keepends=True)
                new_lines = []
                found_motion_section = False
                
                for i, line in enumerate(lines):
                    # Check if this line starts the MOTION section
                    if line.strip().startswith('MOTION'):
                        found_motion_section = True
                        # Add MOTION line
                        new_lines.append(line)
                    elif found_motion_section:
                        # After MOTION section, add all lines
                        new_lines.append(line)
                    elif line.strip():  # Non-blank line before MOTION
                        new_lines.append(line)
                    # Skip blank lines between HIERARCHY and MOTION
                
                new_content = ''.join(new_lines)
                processed += 1
                print(f"  ✓ Cleaned blank lines in {bvh_file.name}")
            else:
                # Remove leading blank lines from motion data
                lines = motion_data.splitlines(keepends=True)
                # Find first non-blank line
                start_idx = 0
                for i, line in enumerate(lines):
                    if line.strip():  # Non-blank line found
                        start_idx = i
                        break
                motion_data = ''.join(lines[start_idx:])
                
                # Check if it starts with MOTION
                if not motion_data.strip().startswith('MOTION'):
                    print(f"  Warning: {bvh_file.name} doesn't start with MOTION, skipping")
                    continue
                
                # Combine hierarchy and motion data
                new_content = hierarchy_content + motion_data
                processed += 1
                print(f"  ✓ Processed {bvh_file.name}")
            
            # Write back to file
            with open(bvh_file, 'w', encoding='utf-8') as f:
                f.write(new_content)
            
        except Exception as e:
            print(f"  ✗ Error processing {bvh_file.name}: {e}")
    
    print(f"\nDone! Processed {processed} out of {len(bvh_files)} BVH files.")

if __name__ == "__main__":
    add_hierarchy_to_bvh()

