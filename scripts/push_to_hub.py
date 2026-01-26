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
    
    args = parser.parse_args()
    
    # Push each directory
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