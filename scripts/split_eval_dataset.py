#!/usr/bin/env python3
"""
Split evaluation dataset into public evaluation and private test sets.

This script:
1. Takes all sequences from eval_dataset/
2. Randomly shuffles them
3. Splits into public evaluation (~3000) and private test (remaining)
4. Creates separate directories for each split
5. Copies sequences to respective directories

Usage:
    python scripts/split_eval_dataset.py \
        --eval_dataset eval_dataset \
        --public_size 3000 \
        --seed 42 \
        --output_base dataset
"""

import argparse
import random
import shutil
from pathlib import Path
from tqdm import tqdm
import json


def get_all_sequence_ids(eval_dataset_dir: Path) -> list:
    """Get all sequence IDs from eval_dataset directory."""
    sequence_ids = []
    for item in eval_dataset_dir.iterdir():
        if item.is_dir():
            # Check if it has metadata.txt (valid sequence)
            metadata_path = item / "metadata.txt"
            if metadata_path.exists():
                sequence_ids.append(item.name)
    
    return sorted(sequence_ids)


def copy_sequence(source_dir: Path, dest_dir: Path, seq_id: str):
    """Copy a sequence directory from source to destination."""
    source_seq_dir = source_dir / seq_id
    dest_seq_dir = dest_dir / seq_id
    
    # Create destination directory
    dest_seq_dir.mkdir(parents=True, exist_ok=True)
    
    # Copy all files in the sequence directory
    for file_path in source_seq_dir.iterdir():
        if file_path.is_file():
            shutil.copy2(file_path, dest_seq_dir / file_path.name)
        elif file_path.is_dir():
            # Copy subdirectories recursively
            shutil.copytree(file_path, dest_seq_dir / file_path.name, dirs_exist_ok=True)


def create_split_info(public_ids: list, private_ids: list, output_dir: Path, seed: int):
    """Create a JSON file documenting the split."""
    info = {
        "split_info": {
            "total_sequences": len(public_ids) + len(private_ids),
            "public_evaluation": {
                "count": len(public_ids),
                "description": "Provided to competitors during competition for public leaderboard"
            },
            "private_test": {
                "count": len(private_ids),
                "description": "Held out completely, used for final ranking after competition ends"
            },
            "random_seed": seed,
            "split_date": str(Path(__file__).stat().st_mtime)
        },
        "public_sequence_ids": sorted(public_ids),
        "private_sequence_ids": sorted(private_ids)
    }
    
    info_path = output_dir / "split_info.json"
    with open(info_path, 'w') as f:
        json.dump(info, f, indent=2)
    
    print(f"✓ Saved split info to {info_path}")


def create_readme(output_dir: Path, public_count: int, private_count: int):
    """Create a README explaining the dataset split."""
    readme_content = f"""# Evaluation Dataset Split

This directory contains the split evaluation datasets for the competition.

## Dataset Structure

- **Public Evaluation Dataset** (~{public_count:,} sequences)
  - Provided to competitors during the competition
  - Contains `metadata.txt` files with sentences and glosses
  - Used for public leaderboard scoring
  - Competitors can iterate and see public scores

- **Private Test Dataset** (~{private_count:,} sequences)
  - **NOT provided to competitors** (completely held out)
  - Same format as public evaluation
  - Used for final ranking and prize determination
  - Scores revealed only after competition ends

## Split Information

See `split_info.json` for detailed information about:
- Exact sequence counts
- Which sequences are in which split
- Random seed used for splitting

## Usage

### Public Evaluation Dataset
```python
from pathlib import Path
eval_dataset = Path("dataset/eval_dataset_public")
# Load metadata.txt files to get text/gloss for generation
```

### Private Test Dataset
- Keep this dataset secure and separate
- Only use for final evaluation after competition ends
- Do NOT share with competitors

## Notes

- Both datasets have the same structure: `sequence_id/metadata.txt`
- Ground truth motion tokens are NOT included (competitors predict these)
- Sequence IDs are unique across both splits (no overlap)
"""
    
    readme_path = output_dir / "README.md"
    with open(readme_path, 'w') as f:
        f.write(readme_content)
    
    print(f"✓ Created README at {readme_path}")


def main():
    parser = argparse.ArgumentParser(
        description='Split evaluation dataset into public and private sets'
    )
    parser.add_argument(
        '--eval_dataset',
        type=str,
        default='eval_dataset',
        help='Path to evaluation dataset directory'
    )
    parser.add_argument(
        '--public_size',
        type=int,
        default=3000,
        help='Number of sequences for public evaluation set'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed for reproducible splitting'
    )
    parser.add_argument(
        '--output_base',
        type=str,
        default='evals',
        help='Base directory for output (will create eval_dataset_public and eval_dataset_private)'
    )
    parser.add_argument(
        '--copy',
        action='store_true',
        help='Copy files instead of moving (default: copy)'
    )
    
    args = parser.parse_args()
    
    # Setup paths
    eval_dataset_dir = Path(args.eval_dataset)
    if not eval_dataset_dir.exists():
        raise FileNotFoundError(f"Evaluation dataset not found: {eval_dataset_dir}")
    
    output_base = Path(args.output_base)
    output_base.mkdir(parents=True, exist_ok=True)
    
    public_dir = output_base / "eval_dataset_public"
    private_dir = output_base / "eval_dataset_private"
    
    # Get all sequence IDs
    print(f"Scanning {eval_dataset_dir} for sequences...")
    all_sequence_ids = get_all_sequence_ids(eval_dataset_dir)
    total_count = len(all_sequence_ids)
    
    print(f"Found {total_count} sequences")
    
    if total_count < args.public_size:
        raise ValueError(
            f"Not enough sequences! Found {total_count}, but requested {args.public_size} for public set"
        )
    
    # Shuffle with seed
    print(f"Shuffling sequences with seed {args.seed}...")
    random.seed(args.seed)
    shuffled_ids = all_sequence_ids.copy()
    random.shuffle(shuffled_ids)
    
    # Split
    public_ids = shuffled_ids[:args.public_size]
    private_ids = shuffled_ids[args.public_size:]
    
    print(f"\nSplit:")
    print(f"  Public Evaluation: {len(public_ids)} sequences")
    print(f"  Private Test:      {len(private_ids)} sequences")
    
    # Create output directories
    public_dir.mkdir(parents=True, exist_ok=True)
    private_dir.mkdir(parents=True, exist_ok=True)
    
    # Copy public sequences
    print(f"\nCopying public evaluation sequences to {public_dir}...")
    for seq_id in tqdm(public_ids, desc="Public"):
        copy_sequence(eval_dataset_dir, public_dir, seq_id)
    
    # Copy private sequences
    print(f"\nCopying private test sequences to {private_dir}...")
    for seq_id in tqdm(private_ids, desc="Private"):
        copy_sequence(eval_dataset_dir, private_dir, seq_id)
    
    # Create split info file
    print(f"\nCreating split documentation...")
    create_split_info(public_ids, private_ids, output_base, args.seed)
    
    # Create README
    create_readme(output_base, len(public_ids), len(private_ids))
    
    # Summary
    print(f"\n{'='*60}")
    print("SPLIT COMPLETE!")
    print(f"{'='*60}")
    print(f"Public Evaluation: {public_dir}")
    print(f"  - {len(public_ids)} sequences")
    print(f"  - Provide to competitors")
    print()
    print(f"Private Test: {private_dir}")
    print(f"  - {len(private_ids)} sequences")
    print(f"  - KEEP SECURE - Do not share with competitors")
    print(f"  - Use only for final evaluation")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
