# Dataset Split Setup

## Overview

The evaluation dataset has been split into **public evaluation** and **private test** sets to follow standard Kaggle competition practices.

## What Was Created

### 1. Split Script: `scripts/split_eval_dataset.py`

A Python script that:
- Reads all sequences from `eval_dataset/` (~6,510 sequences)
- Randomly shuffles them (with seed 42 for reproducibility)
- Splits into:
  - **Public Evaluation**: ~3,000 sequences
  - **Private Test**: ~3,510 sequences (remaining)
- Creates separate directories:
  - `dataset/eval_dataset_public/`
  - `dataset/eval_dataset_private/`
- Copies sequences to respective directories
- Generates `split_info.json` documenting the split

### 2. Documentation Files

- `dataset/EVAL_DATASET_SPLIT.md` - Explains the split structure
- Updated `docs/SUBMISSION_GUIDE.md` - References public evaluation dataset
- Updated `docs/EVALUATION_SUMMARY.md` - Updated with split information

### 3. Updated Submission Script

`scripts/generate_submission.py` now defaults to using `dataset/eval_dataset_public/`

## How to Use

### Step 1: Run the Split Script

```bash
python scripts/split_eval_dataset.py \
    --eval_dataset eval_dataset \
    --public_size 3000 \
    --seed 42 \
    --output_base dataset
```

This will:
1. Scan `eval_dataset/` for all sequences
2. Shuffle and split them
3. Create `dataset/eval_dataset_public/` and `dataset/eval_dataset_private/`
4. Copy sequences to respective directories
5. Generate `dataset/split_info.json` with split details
6. Create `dataset/README.md` explaining the structure

### Step 2: Verify the Split

Check the output:
```bash
# Count sequences in each split
ls dataset/eval_dataset_public | wc -l
ls dataset/eval_dataset_private | wc -l

# View split info
cat dataset/split_info.json
```

### Step 3: Use Public Dataset for Submissions

```bash
python scripts/generate_submission.py \
    --transformer_path models/best_model.pth \
    --vq_path models/rvq_vae_best.pth \
    --eval_dataset dataset/eval_dataset_public \
    --output submission.csv \
    --text_source sentence
```

## Dataset Structure After Split

```
dataset/
├── eval_dataset_public/          # ~3,000 sequences
│   ├── 6420249/
│   │   ├── metadata.txt
│   │   └── ...
│   └── ...
├── eval_dataset_private/         # ~3,510 sequences
│   ├── 6420682/
│   │   ├── metadata.txt
│   │   └── ...
│   └── ...
├── split_info.json               # Split documentation
└── README.md                     # Dataset explanation
```

## Important Notes

### For Competition Organizers

1. **Public Evaluation Dataset** (`eval_dataset_public/`)
   - ✅ Share with competitors
   - ✅ Use for public leaderboard
   - ✅ Competitors can iterate on this

2. **Private Test Dataset** (`eval_dataset_private/`)
   - ⚠️ **KEEP SECURE** - Do NOT share with competitors
   - ⚠️ Use only for final evaluation after competition ends
   - ⚠️ Final rankings based on this dataset

### For Competitors

- You will receive: `eval_dataset_public/` (~3k sequences)
- You will NOT receive: `eval_dataset_private/` (held out completely)
- Generate predictions for all sequences in public evaluation dataset
- Submit CSV with predictions for public evaluation sequences only

## Split Information

After running the script, `split_info.json` contains:
- Total sequence count
- Public evaluation count
- Private test count
- List of sequence IDs in each split
- Random seed used
- Split date

## Verification Checklist

- [ ] Split script runs successfully
- [ ] Public dataset has ~3,000 sequences
- [ ] Private dataset has remaining sequences
- [ ] No overlap between public and private sequences
- [ ] Both datasets have same structure (metadata.txt files)
- [ ] `split_info.json` generated correctly
- [ ] Public dataset ready to share with competitors
- [ ] Private dataset stored securely

## Next Steps

1. Run the split script to create the datasets
2. Verify the split is correct
3. Update competition documentation to reference public evaluation dataset
4. Prepare public evaluation dataset for distribution
5. Keep private test dataset secure for final evaluation
