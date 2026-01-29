# Bucket Upload Guide

## Overview

The `push_to_hub.py` script has been updated to support uploading:
1. **Eval Public Dataset** - Only metadata.txt files (no BVH files)
2. **Training Data** - All files from dataset/ directory to bucket/Train/ folder

## New Features

### 1. Push Eval Public Dataset (Metadata Only)

Uploads `eval_dataset_public` to the bucket but **ONLY includes metadata.txt files** (excludes BVH files).

```bash
python scripts/push_to_hub.py \
    --eval-public \
    --eval-public-dir evals/eval_dataset_public \
    --eval-public-folder eval_dataset_public \
    --bucket_name kagglexsignvrse \
    --skip-existing
```

**What it does:**
- Scans `evals/eval_dataset_public/` for all sequence directories
- Uploads ONLY `metadata.txt` files from each sequence
- Preserves structure: `eval_dataset_public/{seq_id}/metadata.txt`
- Skips BVH files and other files

### 2. Push Training Data to Train/ Folder

Uploads all training data from `dataset/` directory to `bucket/Train/` folder.

```bash
python scripts/push_to_hub.py \
    --train-data \
    --train-dir dataset \
    --train-folder Train \
    --bucket_name kagglexsignvrse \
    --skip-existing
```

**What it does:**
- Scans `dataset/` directory recursively
- Uploads all files (metadata.txt, BVH files, etc.)
- Places them in `Train/{seq_id}/...` structure in bucket
- Previous sequences are already in `Train/` folder

## Bucket Structure

After uploading, your bucket will have this structure:

```
kagglexsignvrse/
├── Train/                          # Training data (all files)
│   ├── 1000648/
│   │   ├── metadata.txt
│   │   ├── 1000648.bvh
│   │   └── ...
│   └── ...
├── eval_dataset_public/            # Public evaluation (metadata only)
│   ├── 6420249/
│   │   └── metadata.txt            # Only metadata, no BVH
│   └── ...
└── motion-s_feats/                 # Motion features (.npy files)
    ├── 1000648.npy
    └── ...
```

## Command Line Options

### Eval Public Options

- `--eval-public`: Enable eval public upload mode
- `--eval-public-dir`: Path to eval_dataset_public directory (default: `evals/eval_dataset_public`)
- `--eval-public-folder`: Target folder in bucket (default: `eval_dataset_public`)

### Training Data Options

- `--train-data`: Enable training data upload mode
- `--train-dir`: Path to dataset directory (default: `dataset`)
- `--train-folder`: Target folder in bucket (default: `Train`)

### Common Options

- `--bucket_name`: GCP bucket name (default: `kagglexsignvrse`)
- `--project`: GCP project ID (optional)
- `--max_workers`: Number of parallel upload workers (default: 8)
- `--skip-existing`: Skip files that already exist (default: replace)

## Examples

### Upload Eval Public Dataset

```bash
# Basic usage
python scripts/push_to_hub.py --eval-public

# With custom paths
python scripts/push_to_hub.py \
    --eval-public \
    --eval-public-dir /path/to/eval_dataset_public \
    --eval-public-folder eval_public \
    --bucket_name my-bucket \
    --skip-existing
```

### Upload Training Data

```bash
# Basic usage
python scripts/push_to_hub.py --train-data

# With custom paths
python scripts/push_to_hub.py \
    --train-data \
    --train-dir /path/to/dataset \
    --train-folder Train \
    --bucket_name my-bucket \
    --max_workers 16 \
    --skip-existing
```

### Upload Both (Sequential)

```bash
# Upload eval public first
python scripts/push_to_hub.py --eval-public --skip-existing

# Then upload training data
python scripts/push_to_hub.py --train-data --skip-existing
```

## Important Notes

1. **Eval Public**: Only metadata.txt files are uploaded (BVH files are excluded)
   - This is intentional - competitors only need text/gloss, not motion files
   - Ground truth motion tokens are not included

2. **Training Data**: All files are uploaded to `Train/` folder
   - Includes metadata.txt, BVH files, and all other files
   - Previous sequences are already in `Train/` folder

3. **Bucket Structure**: 
   - `Train/` - Complete training dataset (all files)
   - `eval_dataset_public/` - Public evaluation (metadata only)
   - `motion-s_feats/` - Motion feature files (.npy)

4. **Skip Existing**: Use `--skip-existing` to avoid re-uploading files that haven't changed

## Verification

After uploading, verify the structure:

```bash
# List eval public files (should only see metadata.txt)
gsutil ls -r gs://kagglexsignvrse/eval_dataset_public/ | grep metadata.txt | wc -l

# List training data files
gsutil ls -r gs://kagglexsignvrse/Train/ | head -20
```

## Troubleshooting

### Permission Errors
```bash
# Authenticate with GCP
gcloud auth application-default login

# Verify bucket access
gsutil ls gs://kagglexsignvrse/
```

### Missing Files
- Check that source directories exist
- Verify paths are correct (use absolute paths if needed)
- Check file permissions

### Upload Failures
- Check network connection
- Verify bucket exists and is accessible
- Check GCP quota limits
- Review error messages in output
