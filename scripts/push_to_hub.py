## push everything in dataset dir to GCP bucket in the same structure

import os
import sys
from pathlib import Path
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import partial

# Add parent directory to path for imports
sys.path.insert(0, str(Path().resolve().parent))

from google.cloud import storage
from google.api_core import exceptions


def delete_npy_outside_folder(bucket, npy_folder, max_workers=8, dry_run=False):
    """
    Delete all .npy files in the bucket that are NOT inside the specified folder.
    
    Args:
        bucket: GCS bucket object
        npy_folder: The folder where npy files should live (e.g., "motion-s_feats")
        max_workers: Number of parallel delete workers
        dry_run: If True, only list files that would be deleted without actually deleting
        
    Returns:
        int: Number of files deleted
    """
    print(f"\n{'='*60}")
    print(f"Cleaning up .npy files outside '{npy_folder}/'")
    print(f"{'='*60}")
    
    # Normalize folder path (ensure no leading/trailing slashes for comparison)
    npy_folder = npy_folder.strip("/")
    
    # List all blobs in bucket
    print("Scanning bucket for .npy files...")
    all_blobs = list(bucket.list_blobs())
    
    # Find npy files outside the designated folder
    npy_to_delete = []
    for blob in all_blobs:
        if blob.name.endswith(".npy"):
            # Check if this blob is NOT inside the npy_folder
            if not blob.name.startswith(f"{npy_folder}/"):
                npy_to_delete.append(blob.name)
    
    if not npy_to_delete:
        print(f"✓ No .npy files found outside '{npy_folder}/'")
        return 0
    
    print(f"Found {len(npy_to_delete)} .npy files outside '{npy_folder}/':")
    for name in npy_to_delete[:10]:
        print(f"  - {name}")
    if len(npy_to_delete) > 10:
        print(f"  ... and {len(npy_to_delete) - 10} more")
    
    if dry_run:
        print(f"\n[DRY RUN] Would delete {len(npy_to_delete)} files")
        return 0
    
    # Delete files
    deleted = 0
    failed = 0
    
    def delete_blob(blob_name):
        try:
            bucket.blob(blob_name).delete()
            return (True, blob_name)
        except Exception as e:
            return (False, blob_name, str(e))
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(delete_blob, name): name for name in npy_to_delete}
        
        with tqdm(total=len(npy_to_delete), desc="Deleting .npy files") as pbar:
            for future in as_completed(futures):
                result = future.result()
                if result[0]:
                    deleted += 1
                else:
                    failed += 1
                    print(f"  Failed to delete {result[1]}: {result[2]}")
                pbar.update(1)
    
    print(f"\n✓ Deleted {deleted} .npy files, {failed} failed")
    return deleted


def push_npy_to_folder(source_dir, bucket, npy_folder, max_workers=8, skip_existing=False):
    """
    Push all .npy files from source_dir to a specific folder in the bucket.
    
    Args:
        source_dir: Local directory containing .npy files
        bucket: GCS bucket object
        npy_folder: Target folder in bucket for .npy files
        max_workers: Number of parallel upload workers
        skip_existing: If True, skip files that already exist
        
    Returns:
        tuple: (uploaded, skipped, failed)
    """
    print(f"\n{'='*60}")
    print(f"Pushing .npy files to '{npy_folder}/'")
    print(f"{'='*60}")
    
    # Normalize folder path
    npy_folder = npy_folder.strip("/")
    
    # Collect all .npy files
    source_path = Path(source_dir)
    if not source_path.exists():
        raise FileNotFoundError(f"Source directory not found: {source_dir}")
    
    npy_files = []
    for root, dirs, files in os.walk(source_dir):
        for file in files:
            if file.endswith(".npy"):
                file_path = Path(root) / file
                # Just use the filename, put all in the target folder
                blob_path = f"{npy_folder}/{file}"
                npy_files.append((str(file_path), blob_path))
    
    if not npy_files:
        print(f"No .npy files found in {source_dir}")
        return 0, 0, 0
    
    print(f"Found {len(npy_files)} .npy files to upload")
    
    # Upload files
    uploaded = 0
    skipped = 0
    failed = 0
    
    upload_func = partial(upload_file, bucket=bucket, skip_existing=skip_existing)
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(upload_func, file_path, blob_path): (file_path, blob_path)
            for file_path, blob_path in npy_files
        }
        
        with tqdm(total=len(npy_files), desc="Uploading .npy files") as pbar:
            for future in as_completed(futures):
                try:
                    success, blob_path, message = future.result()
                    if success:
                        if "skipped" in message:
                            skipped += 1
                        else:
                            uploaded += 1
                    else:
                        failed += 1
                except Exception as e:
                    failed += 1
                pbar.update(1)
    
    print(f"\n✓ Uploaded: {uploaded}, Skipped: {skipped}, Failed: {failed}")
    return uploaded, skipped, failed


def upload_file(file_path, blob_path, bucket, skip_existing=False):
    """
    Upload a single file to GCS bucket.
    
    Args:
        file_path: Local file path
        blob_path: Destination blob path in bucket
        bucket: GCS bucket object
        skip_existing: If True, skip files that already exist
        
    Returns:
        tuple: (success: bool, blob_path: str, message: str)
    """
    try:
        blob = bucket.blob(blob_path)
        
        # Check if file already exists
        if skip_existing and blob.exists():
            # Compare file sizes to ensure they match
            local_size = os.path.getsize(file_path)
            remote_size = blob.size
            
            if local_size == remote_size:
                return (True, blob_path, "skipped (already exists)")
            # If sizes differ, re-upload
            # Could also compare MD5 hashes for more accuracy
        
        # Upload the file
        blob.upload_from_filename(file_path)
        return (True, blob_path, "uploaded")
        
    except Exception as e:
        return (False, blob_path, f"error: {str(e)}")

def push_eval_public_metadata_only(eval_public_dir, bucket_name, bucket_folder="eval_dataset_public", project=None, max_workers=8, skip_existing=False):
    """
    Push eval_dataset_public to bucket but ONLY metadata.txt files (no BVH files).
    
    Args:
        eval_public_dir: Path to eval_dataset_public directory
        bucket_name: Name of the GCP bucket
        bucket_folder: Target folder in bucket (default: "eval_dataset_public")
        project: Optional GCP project ID
        max_workers: Number of parallel upload workers
        skip_existing: If True, skip files that already exist
    """
    try:
        # Initialize client
        if project:
            client = storage.Client(project=project)
        else:
            client = storage.Client()
        
        bucket = client.bucket(bucket_name)
        if not bucket.exists():
            raise ValueError(f"Bucket '{bucket_name}' does not exist or is not accessible")
        
        # Collect only metadata.txt files
        eval_path = Path(eval_public_dir)
        if not eval_path.exists():
            raise FileNotFoundError(f"Eval public directory not found: {eval_public_dir}")
        
        metadata_files = []
        for seq_dir in eval_path.iterdir():
            if seq_dir.is_dir():
                metadata_path = seq_dir / "metadata.txt"
                if metadata_path.exists():
                    # Preserve structure: eval_dataset_public/{seq_id}/metadata.txt
                    rel_path = metadata_path.relative_to(eval_path)
                    blob_path = f"{bucket_folder}/{rel_path}"
                    metadata_files.append((str(metadata_path), blob_path))
        
        if not metadata_files:
            print(f"No metadata.txt files found in {eval_public_dir}")
            return
        
        print(f"\n{'='*60}")
        print(f"Pushing eval_dataset_public (METADATA ONLY)")
        print(f"  Source: {eval_public_dir}")
        print(f"  Target: {bucket_folder}/")
        print(f"  Files: {len(metadata_files)} metadata.txt files")
        print(f"{'='*60}")
        
        # Upload files
        uploaded = 0
        skipped = 0
        failed = 0
        failed_files = []
        
        upload_func = partial(upload_file, bucket=bucket, skip_existing=skip_existing)
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_file = {
                executor.submit(upload_func, file_path, blob_path): (file_path, blob_path)
                for file_path, blob_path in metadata_files
            }
            
            with tqdm(total=len(metadata_files), desc="Uploading metadata files") as pbar:
                for future in as_completed(future_to_file):
                    file_path, blob_path = future_to_file[future]
                    try:
                        success, blob_path_result, message = future.result()
                        if success:
                            if "skipped" in message:
                                skipped += 1
                            else:
                                uploaded += 1
                        else:
                            failed += 1
                            failed_files.append((blob_path_result, message))
                    except Exception as e:
                        failed += 1
                        failed_files.append((blob_path, f"exception: {str(e)}"))
                    finally:
                        pbar.update(1)
        
        print(f"\n✓ Uploaded: {uploaded}, Skipped: {skipped}, Failed: {failed}")
        if failed_files:
            print("\nFailed files:")
            for blob_path, error in failed_files[:10]:
                print(f"  - {blob_path}: {error}")
        
    except Exception as e:
        print(f"Error pushing eval public: {e}")
        raise


def cleanup_bucket_for_participants(bucket, train_folder="Train", dry_run=False, max_workers=8):
    """
    Delete all files in bucket EXCEPT participant data:
    - train.csv, test.csv, sample_submission.csv (at root)
    - Train/{seq_id}/{seq_id}.bvh and Train/{seq_id}/metadata.txt
    
    Args:
        bucket: GCS bucket object
        train_folder: Name of training folder (default: "Train")
        dry_run: If True, only list files that would be deleted
        max_workers: Number of parallel delete workers
        
    Returns:
        int: Number of files deleted
    """
    print(f"\n{'='*60}")
    print("Cleaning up bucket - keeping only participant data")
    print(f"{'='*60}")
    
    # Define what to KEEP
    keep_csv_files = {"train.csv", "test.csv", "sample_submission.csv"}
    
    # List all blobs in bucket
    print("Scanning bucket for files to delete...")
    all_blobs = list(bucket.list_blobs())
    
    blobs_to_delete = []
    blobs_to_keep = []
    
    for blob in all_blobs:
        name = blob.name
        
        # Keep CSV files at root
        if name in keep_csv_files:
            blobs_to_keep.append(name)
            continue
        
        # Keep Train/{seq_id}/{seq_id}.bvh and Train/{seq_id}/metadata.txt
        if name.startswith(f"{train_folder}/"):
            parts = name.split("/")
            if len(parts) == 3:
                seq_id = parts[1]
                filename = parts[2]
                # Keep only {seq_id}.bvh and metadata.txt
                if filename == f"{seq_id}.bvh" or filename == "metadata.txt":
                    blobs_to_keep.append(name)
                    continue
        
        # Everything else should be deleted
        blobs_to_delete.append(blob.name)
    
    print(f"  Files to keep: {len(blobs_to_keep)}")
    print(f"  Files to delete: {len(blobs_to_delete)}")
    
    if not blobs_to_delete:
        print("✓ No files to delete - bucket is clean")
        return 0
    
    # Show some examples of what will be deleted
    print("\nFiles to delete (first 20):")
    for name in blobs_to_delete[:20]:
        print(f"  - {name}")
    if len(blobs_to_delete) > 20:
        print(f"  ... and {len(blobs_to_delete) - 20} more")
    
    if dry_run:
        print(f"\n[DRY RUN] Would delete {len(blobs_to_delete)} files")
        return 0
    
    # Delete files
    deleted = 0
    failed = 0
    
    def delete_blob(blob_name):
        try:
            bucket.blob(blob_name).delete()
            return (True, blob_name)
        except Exception as e:
            return (False, blob_name, str(e))
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(delete_blob, name): name for name in blobs_to_delete}
        
        with tqdm(total=len(blobs_to_delete), desc="Deleting files") as pbar:
            for future in as_completed(futures):
                result = future.result()
                if result[0]:
                    deleted += 1
                else:
                    failed += 1
                    print(f"  Failed to delete {result[1]}: {result[2]}")
                pbar.update(1)
    
    print(f"\n✓ Deleted {deleted} files, {failed} failed")
    return deleted


def push_csv_files(data_dir, bucket_name, project=None, skip_existing=False):
    """
    Push CSV files (train.csv, test.csv, sample_submission.csv) to bucket root.
    
    Args:
        data_dir: Path to data directory containing CSV files
        bucket_name: Name of the GCP bucket
        project: Optional GCP project ID
        skip_existing: If True, skip files that already exist
    """
    try:
        # Initialize client
        if project:
            client = storage.Client(project=project)
        else:
            client = storage.Client()
        
        bucket = client.bucket(bucket_name)
        if not bucket.exists():
            raise ValueError(f"Bucket '{bucket_name}' does not exist or is not accessible")
        
        data_path = Path(data_dir)
        if not data_path.exists():
            raise FileNotFoundError(f"Data directory not found: {data_dir}")
        
        # CSV files to upload (for participants)
        csv_files = ["train.csv", "test.csv", "sample_submission.csv"]
        
        print(f"\n{'='*60}")
        print(f"Pushing CSV files to bucket root")
        print(f"  Source: {data_dir}")
        print(f"  Files: {csv_files}")
        print(f"{'='*60}")
        
        uploaded = 0
        skipped = 0
        
        for csv_file in csv_files:
            csv_path = data_path / csv_file
            if not csv_path.exists():
                print(f"  Warning: {csv_file} not found, skipping")
                continue
            
            success, _, message = upload_file(str(csv_path), csv_file, bucket, skip_existing)
            if success:
                if "skipped" in message:
                    print(f"  Skipped: {csv_file} (already exists)")
                    skipped += 1
                else:
                    print(f"  Uploaded: {csv_file}")
                    uploaded += 1
            else:
                print(f"  Failed: {csv_file} - {message}")
        
        print(f"\n✓ Uploaded: {uploaded}, Skipped: {skipped}")
        
    except Exception as e:
        print(f"Error pushing CSV files: {e}")
        raise


def push_training_data_to_train_folder(dataset_dir, bucket_name, bucket_folder="Train", project=None, max_workers=8, skip_existing=False):
    """
    Push training data from dataset/ directory to bucket/Train/ folder.
    Only uploads id.bvh and metadata.txt per folder (no other BVH files).
    
    Args:
        dataset_dir: Path to dataset directory (contains sequence folders)
        bucket_name: Name of the GCP bucket
        bucket_folder: Target folder in bucket (default: "Train")
        project: Optional GCP project ID
        max_workers: Number of parallel upload workers
        skip_existing: If True, skip files that already exist
    """
    try:
        # Initialize client
        if project:
            client = storage.Client(project=project)
        else:
            client = storage.Client()
        
        bucket = client.bucket(bucket_name)
        if not bucket.exists():
            raise ValueError(f"Bucket '{bucket_name}' does not exist or is not accessible")
        
        # Collect only id.bvh and metadata.txt from each sequence folder
        dataset_path = Path(dataset_dir)
        if not dataset_path.exists():
            raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")
        
        all_files = []
        for seq_dir in dataset_path.iterdir():
            if not seq_dir.is_dir():
                continue
            
            seq_id = seq_dir.name
            
            # Only include: {seq_id}.bvh (stitched) and metadata.txt
            stitched_bvh = seq_dir / f"{seq_id}.bvh"
            metadata_file = seq_dir / "metadata.txt"
            
            if stitched_bvh.exists():
                blob_path = f"{bucket_folder}/{seq_id}/{seq_id}.bvh"
                all_files.append((str(stitched_bvh), blob_path))
            
            if metadata_file.exists():
                blob_path = f"{bucket_folder}/{seq_id}/metadata.txt"
                all_files.append((str(metadata_file), blob_path))
        
        if not all_files:
            print(f"No files found in {dataset_dir}")
            return
        
        print(f"\n{'='*60}")
        print(f"Pushing training data to '{bucket_folder}/'")
        print(f"  Source: {dataset_dir}")
        print(f"  Target: {bucket_folder}/")
        print(f"  Files: {len(all_files)} (only id.bvh + metadata.txt per folder)")
        print(f"{'='*60}")
        
        # Upload files
        uploaded = 0
        skipped = 0
        failed = 0
        failed_files = []
        
        upload_func = partial(upload_file, bucket=bucket, skip_existing=skip_existing)
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_file = {
                executor.submit(upload_func, file_path, blob_path): (file_path, blob_path)
                for file_path, blob_path in all_files
            }
            
            with tqdm(total=len(all_files), desc="Uploading training data") as pbar:
                for future in as_completed(future_to_file):
                    file_path, blob_path = future_to_file[future]
                    try:
                        success, blob_path_result, message = future.result()
                        if success:
                            if "skipped" in message:
                                skipped += 1
                            else:
                                uploaded += 1
                        else:
                            failed += 1
                            failed_files.append((blob_path_result, message))
                    except Exception as e:
                        failed += 1
                        failed_files.append((blob_path, f"exception: {str(e)}"))
                    finally:
                        pbar.update(1)
        
        print(f"\n✓ Uploaded: {uploaded}, Skipped: {skipped}, Failed: {failed}")
        if failed_files:
            print("\nFailed files:")
            for blob_path, error in failed_files[:10]:
                print(f"  - {blob_path}: {error}")
        
    except Exception as e:
        print(f"Error pushing training data: {e}")
        raise


def push_to_hub(dataset_dir, bucket_name, project=None, max_workers=8, skip_existing=False):
    """
    Push a dataset directory to a GCP bucket in the same structure.
    
    Args:
        dataset_dir: Path to the dataset directory to upload
        bucket_name: Name of the GCP bucket
        project: Optional GCP project ID (if not set, uses default from credentials)
        max_workers: Number of parallel upload workers (default: 8)
        skip_existing: If True, skip files that already exist in bucket (default: False - replaces existing)
    """
    try:
        # Initialize client with explicit project if provided
        if project:
            client = storage.Client(project=project)
        else:
            client = storage.Client()
        
        # Check if bucket exists and is accessible
        bucket = client.bucket(bucket_name)
        if not bucket.exists():
            raise ValueError(f"Bucket '{bucket_name}' does not exist or is not accessible")
        
        # Test write permissions
        try:
            test_blob = bucket.blob("__test_write_permission__")
            test_blob.upload_from_string("test", content_type="text/plain")
            test_blob.delete()
        except exceptions.Forbidden:
            raise PermissionError(
                f"Permission denied: Your credentials do not have write access to bucket '{bucket_name}'. "
                f"Please ensure:\n"
                f"1. You are authenticated with 'gcloud auth application-default login' or set GOOGLE_APPLICATION_CREDENTIALS\n"
                f"2. Your account has 'Storage Object Admin' or 'Storage Admin' role on the bucket\n"
                f"3. The bucket exists and you have access to it"
            )
        
        # Collect all files first
        all_files = []
        dataset_path = Path(dataset_dir)
        if not dataset_path.exists():
            raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")
        
        for root, dirs, files in os.walk(dataset_dir):
            for file in files:
                file_path = Path(root) / file
                # Get relative path from dataset_dir to preserve structure
                rel_path = file_path.relative_to(dataset_path)
                all_files.append((str(file_path), str(rel_path)))
        
        if not all_files:
            print(f"No files found in {dataset_dir}")
            return
        
        print(f"Found {len(all_files)} files to upload to bucket '{bucket_name}'")
        if skip_existing:
            print("Will skip files that already exist in the bucket")
        else:
            print("Will replace files that already exist in the bucket")
        print(f"Using {max_workers} parallel workers")
        
        # Create upload function with bucket bound
        upload_func = partial(upload_file, bucket=bucket, skip_existing=skip_existing)
        
        # Upload files in parallel with progress bar
        uploaded = 0
        skipped = 0
        failed = 0
        failed_files = []
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all upload tasks
            future_to_file = {
                executor.submit(upload_func, file_path, blob_path): (file_path, blob_path)
                for file_path, blob_path in all_files
            }
            
            # Process completed tasks with progress bar
            with tqdm(total=len(all_files), desc="Uploading files") as pbar:
                for future in as_completed(future_to_file):
                    file_path, blob_path = future_to_file[future]
                    try:
                        success, blob_path_result, message = future.result()
                        if success:
                            if "skipped" in message:
                                skipped += 1
                            else:
                                uploaded += 1
                        else:
                            failed += 1
                            failed_files.append((blob_path_result, message))
                    except Exception as e:
                        failed += 1
                        failed_files.append((blob_path, f"exception: {str(e)}"))
                    finally:
                        pbar.update(1)
        
        # Print summary
        print(f"\n{'='*60}")
        print(f"Upload complete!")
        print(f"  Uploaded: {uploaded} files")
        print(f"  Skipped:  {skipped} files (already exist)")
        print(f"  Failed:   {failed} files")
        print(f"{'='*60}")
        
        if failed_files:
            print("\nFailed files:")
            for blob_path, error in failed_files[:10]:  # Show first 10 failures
                print(f"  - {blob_path}: {error}")
            if len(failed_files) > 10:
                print(f"  ... and {len(failed_files) - 10} more")
        
    except exceptions.Forbidden as e:
        raise PermissionError(
            f"Access forbidden: {e}\n"
            f"Please check:\n"
            f"1. Authentication: Run 'gcloud auth application-default login'\n"
            f"2. Permissions: Ensure your account has write access to bucket '{bucket_name}'\n"
            f"3. Project: Verify you're using the correct GCP project"
        ) from e
    except Exception as e:
        print(f"Error: {e}")
        raise

if __name__ == "__main__":
    import argparse
    
    # Default directories to push
    DEFAULT_DIRS = [
        "/home/anthony_signvrse/KaggleXsignvrse/dataset",
        "/home/anthony_signvrse/KaggleXsignvrse/data/motion-s_feats",
    ]
    
    parser = argparse.ArgumentParser(description="Push dataset to GCP bucket")
    parser.add_argument(
        "--dataset_dir",
        type=str,
        nargs="+",
        default=DEFAULT_DIRS,
        help="Path(s) to dataset directory(ies) to upload"
    )
    parser.add_argument(
        "--bucket_name",
        type=str,
        default="kagglexsignvrse",
        help="GCP bucket name"
    )
    parser.add_argument(
        "--project",
        type=str,
        default=None,
        help="GCP project ID (optional)"
    )
    parser.add_argument(
        "--max_workers",
        type=int,
        default=8,
        help="Number of parallel upload workers (default: 8)"
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip files that already exist in bucket (default: replace existing)"
    )
    parser.add_argument(
        "--npy-only",
        action="store_true",
        help="Only push .npy files to a dedicated folder and clean up .npy files elsewhere"
    )
    parser.add_argument(
        "--npy-folder",
        type=str,
        default="motion-s_feats",
        help="Target folder for .npy files in bucket (default: motion-s_feats)"
    )
    parser.add_argument(
        "--npy-source",
        type=str,
        default="/home/anthony_signvrse/KaggleXsignvrse/data/motion-s_feats",
        help="Source directory for .npy files (default: data/motion-s_feats)"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be deleted without actually deleting"
    )
    parser.add_argument(
        "--eval-public",
        action="store_true",
        help="Push eval_dataset_public (metadata.txt only) to bucket"
    )
    parser.add_argument(
        "--eval-public-dir",
        type=str,
        default="/home/anthony_signvrse/KaggleXsignvrse/splits/eval_dataset_public",
        help="Path to eval_dataset_public directory"
    )
    parser.add_argument(
        "--eval-public-folder",
        type=str,
        default="Test",
        help="Target folder in bucket for eval public (default: eval_dataset_public)"
    )
    parser.add_argument(
        "--train-data",
        action="store_true",
        help="Push training data from dataset/ to bucket/Train/ folder"
    )
    parser.add_argument(
        "--train-dir",
        type=str,
        default="/home/anthony_signvrse/KaggleXsignvrse/dataset",
        help="Path to dataset directory with training sequences"
    )
    parser.add_argument(
        "--train-folder",
        type=str,
        default="Train",
        help="Target folder in bucket for training data (default: Train)"
    )
    parser.add_argument(
        "--csv-files",
        action="store_true",
        help="Push CSV files (train.csv, test.csv, sample_submission.csv) to bucket root"
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="/home/anthony_signvrse/KaggleXsignvrse/data",
        help="Path to data directory containing CSV files"
    )
    parser.add_argument(
        "--participant-data",
        action="store_true",
        help="Push all participant data: CSVs + training BVH files (use with --skip-existing for updates)"
    )
    parser.add_argument(
        "--clean-bucket",
        action="store_true",
        help="Delete all files in bucket EXCEPT participant data (CSVs + Train folder with only id.bvh and metadata.txt)"
    )
    parser.add_argument(
        "--motion-feats",
        action="store_true",
        help="Push motion features (.npy files) to bucket"
    )
    parser.add_argument(
        "--motion-feats-source",
        type=str,
        default="/home/anthony_signvrse/KaggleXsignvrse/data/motion-s_feats",
        help="Source directory for motion features (default: data/motion-s_feats)"
    )
    parser.add_argument(
        "--motion-feats-folder",
        type=str,
        default="motion-s_feats",
        help="Target folder in bucket for motion features (default: motion-s_feats)"
    )
    parser.add_argument(
        "--include-motion-feats",
        action="store_true",
        help="Include motion features when pushing participant data (use with --participant-data)"
    )
    
    args = parser.parse_args()
    
    # Initialize GCS client
    if args.project:
        client = storage.Client(project=args.project)
    else:
        client = storage.Client()
    
    bucket = client.bucket(args.bucket_name)
    if not bucket.exists():
        raise ValueError(f"Bucket '{args.bucket_name}' does not exist or is not accessible")
    
    if args.participant_data:
        # =================================================================
        # PARTICIPANT DATA MODE: Push CSVs + Training BVH files
        # =================================================================
        print(f"\n{'='*60}")
        print("PARTICIPANT DATA MODE")
        print("Pushing all data needed by competition participants")
        if args.include_motion_feats:
            print("Including motion features")
        if args.clean_bucket:
            print("Will clean bucket after upload (delete non-participant data)")
        print(f"{'='*60}")
        
        # Step 1: Push CSV files
        push_csv_files(
            data_dir=args.data_dir,
            bucket_name=args.bucket_name,
            project=args.project,
            skip_existing=args.skip_existing
        )
        
        # Step 2: Push training BVH files (only id.bvh + metadata.txt)
        push_training_data_to_train_folder(
            dataset_dir=args.train_dir,
            bucket_name=args.bucket_name,
            bucket_folder=args.train_folder,
            project=args.project,
            max_workers=args.max_workers,
            skip_existing=args.skip_existing
        )
        
        # Step 3: Push motion features if requested
        if args.include_motion_feats:
            push_npy_to_folder(
                source_dir=args.motion_feats_source,
                bucket=bucket,
                npy_folder=args.motion_feats_folder,
                max_workers=args.max_workers,
                skip_existing=args.skip_existing
            )
        
        # Step 4: Clean bucket if requested
        if args.clean_bucket:
            cleanup_bucket_for_participants(
                bucket=bucket,
                train_folder=args.train_folder,
                dry_run=args.dry_run,
                max_workers=args.max_workers
            )
        
        print(f"\n{'='*60}")
        print("PARTICIPANT DATA COMPLETE")
        print("Bucket now contains:")
        print("  - train.csv, test.csv, sample_submission.csv")
        print(f"  - {args.train_folder}/{{seq_id}}/{{seq_id}}.bvh + metadata.txt")
        if args.include_motion_feats:
            print(f"  - {args.motion_feats_folder}/*.npy")
        print(f"{'='*60}")
    
    elif args.clean_bucket and not args.participant_data:
        # =================================================================
        # CLEAN BUCKET MODE (standalone): Delete non-participant data
        # =================================================================
        cleanup_bucket_for_participants(
            bucket=bucket,
            train_folder=args.train_folder,
            dry_run=args.dry_run,
            max_workers=args.max_workers
        )
    
    elif args.csv_files:
        # =================================================================
        # CSV FILES MODE: Push train.csv, test.csv, sample_submission.csv
        # =================================================================
        push_csv_files(
            data_dir=args.data_dir,
            bucket_name=args.bucket_name,
            project=args.project,
            skip_existing=args.skip_existing
        )
    
    elif args.eval_public:
        # =================================================================
        # EVAL PUBLIC MODE: Push eval_dataset_public (metadata.txt only)
        # =================================================================
        push_eval_public_metadata_only(
            eval_public_dir=args.eval_public_dir,
            bucket_name=args.bucket_name,
            bucket_folder=args.eval_public_folder,
            project=args.project,
            max_workers=args.max_workers,
            skip_existing=args.skip_existing
        )
    
    elif args.train_data:
        # =================================================================
        # TRAIN DATA MODE: Push training data to Train/ folder
        # =================================================================
        push_training_data_to_train_folder(
            dataset_dir=args.train_dir,
            bucket_name=args.bucket_name,
            bucket_folder=args.train_folder,
            project=args.project,
            max_workers=args.max_workers,
            skip_existing=args.skip_existing
        )
    
    elif args.motion_feats:
        # =================================================================
        # MOTION FEATS MODE: Push motion features (.npy files) to bucket
        # =================================================================
        print(f"\n{'='*60}")
        print(f"MOTION FEATURES MODE")
        print(f"  Source: {args.motion_feats_source}")
        print(f"  Target folder: {args.motion_feats_folder}/")
        print(f"  Bucket: {args.bucket_name}")
        print(f"{'='*60}")
        
        push_npy_to_folder(
            source_dir=args.motion_feats_source,
            bucket=bucket,
            npy_folder=args.motion_feats_folder,
            max_workers=args.max_workers,
            skip_existing=args.skip_existing
        )
        
        print(f"\n{'='*60}")
        print("MOTION FEATURES COMPLETE")
        print(f"{'='*60}")
    
    elif args.npy_only:
        # =================================================================
        # NPY-ONLY MODE: Push .npy to folder and clean up others
        # =================================================================
        print(f"\n{'='*60}")
        print(f"NPY-ONLY MODE")
        print(f"  Source: {args.npy_source}")
        print(f"  Target folder: {args.npy_folder}/")
        print(f"  Bucket: {args.bucket_name}")
        print(f"{'='*60}")
        
        # Step 1: Upload .npy files to the designated folder
        push_npy_to_folder(
            source_dir=args.npy_source,
            bucket=bucket,
            npy_folder=args.npy_folder,
            max_workers=args.max_workers,
            skip_existing=args.skip_existing
        )
        
        # Step 2: Delete .npy files outside the designated folder
        delete_npy_outside_folder(
            bucket=bucket,
            npy_folder=args.npy_folder,
            max_workers=args.max_workers,
            dry_run=args.dry_run
        )
        
        print(f"\n{'='*60}")
        print("NPY-ONLY MODE COMPLETE")
        print(f"{'='*60}")
    else:
        # =================================================================
        # STANDARD MODE: Push entire directories
        # =================================================================
        for dataset_dir in args.dataset_dir:
            print(f"\n{'='*60}")
            print(f"Pushing directory: {dataset_dir}")
            print(f"{'='*60}\n")
            push_to_hub(
                dataset_dir=dataset_dir,
                bucket_name=args.bucket_name,
                project=args.project,
                max_workers=args.max_workers,
                skip_existing=args.skip_existing
            )