#!/bin/bash
# =============================================================================
# Push Kaggle Evaluation Dataset to GCP Bucket
# =============================================================================
# 
# Usage:
#   ./scripts/push_eval_to_gcp.sh
#
# This script uploads the kaggle_eval_dataset folder to the kaggle_evaluation
# GCP bucket, preserving the directory structure.
# =============================================================================

set -e  # Exit on error

# Configuration
BUCKET_NAME="kaggle_evaluation"
SOURCE_DIR="/home/anthony_signvrse/KaggleXsignvrse/kaggle_eval_dataset"
DESTINATION="gs://${BUCKET_NAME}"

echo "=============================================="
echo "Pushing Kaggle Evaluation Dataset to GCP"
echo "=============================================="
echo "Source:      ${SOURCE_DIR}"
echo "Destination: ${DESTINATION}"
echo "=============================================="

# Check if source directory exists
if [ ! -d "${SOURCE_DIR}" ]; then
    echo "ERROR: Source directory not found: ${SOURCE_DIR}"
    exit 1
fi

# Check if gsutil is available
if ! command -v gsutil &> /dev/null; then
    echo "ERROR: gsutil not found. Please install Google Cloud SDK."
    echo "  Install: https://cloud.google.com/sdk/docs/install"
    exit 1
fi

# Show what will be uploaded
echo ""
echo "Files to upload:"
du -sh ${SOURCE_DIR}/*
echo ""
echo "Total size:"
du -sh ${SOURCE_DIR}
echo ""

# Confirm before upload
read -p "Proceed with upload? (y/N): " confirm
if [[ "${confirm}" != "y" && "${confirm}" != "Y" ]]; then
    echo "Upload cancelled."
    exit 0
fi

echo ""
echo "Starting upload..."

# Upload with parallel composite uploads for large files
# -m: parallel upload
# -r: recursive
gsutil -m cp -r ${SOURCE_DIR}/* ${DESTINATION}/

echo ""
echo "=============================================="
echo "Upload complete!"
echo "=============================================="
echo ""
echo "Uploaded to: ${DESTINATION}/"
echo ""
echo "Verify with:"
echo "  gsutil ls ${DESTINATION}/"
echo "  gsutil ls ${DESTINATION}/models/"
echo ""
