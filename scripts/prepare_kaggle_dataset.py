#!/usr/bin/env python3
"""
Prepare Kaggle Competition Dataset

Creates the standard 4 CSV files for a Kaggle competition:
- train.csv: Training data with inputs (text) and ground truth (motion path)
- test.csv: Test data with inputs only (text)
- solution.csv: Hidden ground truth for scoring with Usage column
- sample_submission.csv: Placeholder submission format

Uses only the stitched BVH files (ID.bvh in each folder).

Dataset structure:
- dataset/ → Training data
- splits/eval_dataset_public/ → Public test data
- splits/eval_dataset_private/ → Private test data
"""

import csv
import random
import shutil
from pathlib import Path
from typing import List, Dict, Tuple

# Configuration
BASE_DIR = Path("/home/anthony_signvrse/KaggleXsignvrse")
TRAIN_DIR = BASE_DIR / "dataset"
TEST_PUBLIC_DIR = BASE_DIR / "splits" / "eval_dataset_public"
TEST_PRIVATE_DIR = BASE_DIR / "splits" / "eval_dataset_private"
OUTPUT_DIR = BASE_DIR / "data"

# Move 510 samples from private test to train (balances private to 3000 like public)
SAMPLES_TO_MOVE_TO_TRAIN = 510
RANDOM_SEED = 42


def parse_metadata(metadata_path: Path) -> Dict[str, str]:
    """Parse metadata.txt file to extract SENTENCE and GLOSS."""
    metadata = {"sentence": "", "gloss": ""}
    
    if not metadata_path.exists():
        return metadata
    
    with open(metadata_path, "r", encoding="utf-8") as f:
        content = f.read()
    
    for line in content.strip().split("\n"):
        if line.startswith("SENTENCE:"):
            metadata["sentence"] = line[len("SENTENCE:"):].strip()
        elif line.startswith("GLOSS:"):
            metadata["gloss"] = line[len("GLOSS:"):].strip()
    
    return metadata


def collect_samples_from_dir(data_dir: Path, usage: str = None) -> List[Dict]:
    """Collect all samples that have stitched BVH files (ID.bvh) from a directory."""
    samples = []
    
    print(f"Scanning directory: {data_dir}")
    
    if not data_dir.exists():
        print(f"  Warning: Directory does not exist!")
        return samples
    
    for folder in sorted(data_dir.iterdir()):
        if not folder.is_dir():
            continue
        
        sample_id = folder.name
        stitched_bvh = folder / f"{sample_id}.bvh"
        metadata_file = folder / "metadata.txt"
        
        # Only include samples with stitched BVH
        if not stitched_bvh.exists():
            continue
        
        # Parse metadata
        metadata = parse_metadata(metadata_file)
        
        # Skip samples without sentence/gloss
        if not metadata["sentence"] or not metadata["gloss"]:
            print(f"  Warning: Skipping {sample_id} - missing sentence or gloss")
            continue
        
        sample = {
            "id": sample_id,
            "sentence": metadata["sentence"],
            "gloss": metadata["gloss"],
            "bvh_path": str(stitched_bvh.relative_to(BASE_DIR))
        }
        
        if usage:
            sample["Usage"] = usage
        
        samples.append(sample)
    
    print(f"  Found {len(samples)} samples with stitched BVH files")
    return samples


def collect_train_samples() -> List[Dict]:
    """Collect training samples from dataset/ directory."""
    return collect_samples_from_dir(TRAIN_DIR)


def copy_samples_to_train(samples: List[Dict], source_dir: Path, dest_dir: Path):
    """
    Copy sample folders from source directory to train directory.
    
    Args:
        samples: List of sample dicts containing 'id' field
        source_dir: Source directory (e.g., splits/eval_dataset_private)
        dest_dir: Destination directory (e.g., dataset)
    """
    copied = 0
    skipped = 0
    
    for sample in samples:
        sample_id = sample["id"]
        src_folder = source_dir / sample_id
        dst_folder = dest_dir / sample_id
        
        if not src_folder.exists():
            print(f"  Warning: Source folder not found: {src_folder}")
            continue
        
        if dst_folder.exists():
            print(f"  Skipping {sample_id} - already exists in destination")
            skipped += 1
            continue
        
        # Copy entire folder
        shutil.copytree(src_folder, dst_folder)
        copied += 1
    
    print(f"  Copied {copied} sample folders, skipped {skipped} (already exist)")


def collect_test_samples() -> Tuple[List[Dict], List[Dict]]:
    """
    Collect test samples from splits/ directory (public and private).
    
    Returns:
        Tuple of (samples_to_add_to_train, test_samples)
    """
    public_samples = collect_samples_from_dir(TEST_PUBLIC_DIR, usage="Public")
    private_samples = collect_samples_from_dir(TEST_PRIVATE_DIR, usage="Private")
    
    # Move some private samples to train to balance the split
    random.seed(RANDOM_SEED)
    random.shuffle(private_samples)
    
    samples_to_train = private_samples[:SAMPLES_TO_MOVE_TO_TRAIN]
    remaining_private = private_samples[SAMPLES_TO_MOVE_TO_TRAIN:]
    
    # Combine remaining test samples
    all_test_samples = public_samples + remaining_private
    
    print(f"\nMoving {len(samples_to_train)} samples from private to train")
    print(f"Test set: {len(public_samples)} Public, {len(remaining_private)} Private")
    print(f"Total test samples: {len(all_test_samples)}")
    
    return samples_to_train, all_test_samples


def write_train_csv(samples: List[Dict], output_path: Path):
    """Write train.csv with id, sentence, gloss, bvh_path."""
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "sentence", "gloss", "bvh_path"])
        writer.writeheader()
        for sample in samples:
            writer.writerow({
                "id": sample["id"],
                "sentence": sample["sentence"],
                "gloss": sample["gloss"],
                "bvh_path": sample["bvh_path"]
            })
    print(f"Written: {output_path} ({len(samples)} rows)")


def write_test_csv(samples: List[Dict], output_path: Path):
    """Write test.csv with id, sentence, gloss (no ground truth)."""
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "sentence", "gloss"])
        writer.writeheader()
        for sample in samples:
            writer.writerow({
                "id": sample["id"],
                "sentence": sample["sentence"],
                "gloss": sample["gloss"]
            })
    print(f"Written: {output_path} ({len(samples)} rows)")


def write_solution_csv(samples: List[Dict], output_path: Path):
    """Write solution.csv with id, bvh_path, Usage."""
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "bvh_path", "Usage"])
        writer.writeheader()
        for sample in samples:
            writer.writerow({
                "id": sample["id"],
                "bvh_path": sample["bvh_path"],
                "Usage": sample["Usage"]
            })
    print(f"Written: {output_path} ({len(samples)} rows)")


def write_sample_submission_csv(samples: List[Dict], output_path: Path, num_examples: int = 5):
    """
    Write sample_submission.csv with tokenized motion format.
    
    Only includes a few examples to show the expected format.
    
    Format matches the RVQ tokenized motion output:
    - id: sample identifier
    - base_tokens: space-separated base layer tokens
    - residual_1 through residual_5: space-separated residual layer tokens
    """
    fieldnames = ["id", "base_tokens", "residual_1", "residual_2", "residual_3", "residual_4", "residual_5"]
    
    # Placeholder tokens (participants replace with their model output)
    placeholder_tokens = "0 0 0 0 0 0 0 0 0 0"
    
    # Only use first N samples as examples
    example_samples = samples[:num_examples]
    
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for sample in example_samples:
            writer.writerow({
                "id": sample["id"],
                "base_tokens": placeholder_tokens,
                "residual_1": placeholder_tokens,
                "residual_2": placeholder_tokens,
                "residual_3": placeholder_tokens,
                "residual_4": placeholder_tokens,
                "residual_5": placeholder_tokens,
            })
    print(f"Written: {output_path} ({len(example_samples)} example rows)")


def main():
    print("=" * 60)
    print("Kaggle Competition Dataset Preparation")
    print("=" * 60)
    
    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {OUTPUT_DIR}\n")
    
    # Collect training samples from dataset/
    print("Collecting training samples...")
    train_samples = collect_train_samples()
    
    if not train_samples:
        print("ERROR: No training samples found!")
        return
    
    # Collect test samples from splits/ (public and private)
    print("\nCollecting test samples...")
    samples_to_add_to_train, test_samples = collect_test_samples()
    
    if not test_samples:
        print("ERROR: No test samples found!")
        return
    
    # Copy sample folders from private test to train directory
    print(f"\nCopying {len(samples_to_add_to_train)} sample folders to train directory...")
    copy_samples_to_train(samples_to_add_to_train, TEST_PRIVATE_DIR, TRAIN_DIR)
    
    # Add moved samples to train (remove Usage field and update bvh_path)
    for sample in samples_to_add_to_train:
        sample.pop("Usage", None)
        # Update bvh_path to point to new location in dataset/
        sample_id = sample["id"]
        sample["bvh_path"] = f"dataset/{sample_id}/{sample_id}.bvh"
    train_samples.extend(samples_to_add_to_train)
    
    print(f"\nFinal train set: {len(train_samples)} samples")
    
    # Write CSV files
    print("\nWriting CSV files...")
    write_train_csv(train_samples, OUTPUT_DIR / "train.csv")
    write_test_csv(test_samples, OUTPUT_DIR / "test.csv")
    write_solution_csv(test_samples, OUTPUT_DIR / "solution.csv")
    write_sample_submission_csv(test_samples, OUTPUT_DIR / "sample_submission.csv")
    
    print("\n" + "=" * 60)
    print("Dataset preparation complete!")
    print("=" * 60)
    print(f"\nFiles created in {OUTPUT_DIR}:")
    print(f"  - train.csv: {len(train_samples)} samples (with ground truth)")
    print(f"  - test.csv: {len(test_samples)} samples (inputs only)")
    print(f"  - solution.csv: {len(test_samples)} samples (hidden ground truth)")
    print(f"  - sample_submission.csv: 5 example rows (submission format)")


if __name__ == "__main__":
    main()
