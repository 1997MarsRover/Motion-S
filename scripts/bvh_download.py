from google.cloud import storage
import os
import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# === Configuration ===
CREDENTIALS_PATH = "/home/anthony_signvrse/KaggleXsignvrse/signvrse.json"
BUCKET_NAME = "motion-s"
SOURCE_FOLDER = "bvhs-processed"
DEST_FOLDER = "/home/anthony_signvrse/KaggleXsignvrse/dataset"  # Existing downloads
EVAL_FOLDER = "/home/anthony_signvrse/KaggleXsignvrse/eval_dataset"  # New downloads go here
CSV_PATH = "/home/anthony_signvrse/KaggleXsignvrse/scripts/filtered_low_fingerspelling.csv"
MAX_WORKERS = 12  # Number of parallel downloads
# CREDENTIALS_PATH = "/home/anthony_signvrse/KaggleXsignvrse/signvrse.json"
# BUCKET_NAME = "motion-s"
# SOURCE_FOLDER = "bvhs-processed"
# DEST_FOLDER = "/home/anthony_signvrse/KaggleXsignvrse/dataset"
# EVAL_FOLDER = "/home/anthony_signvrse/KaggleXsignvrse/eval_dataset"
# CSV_PATH = "/home/anthony_signvrse/KaggleXsignvrse/scripts/filtered_low_fingerspelling.csv"
# MAX_WORKERS = 12  # Number of parallel downloads

# Authenticate with Google Cloud*-
os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = CREDENTIALS_PATH

# Initialize the storage client
client = storage.Client()
bucket = client.bucket(BUCKET_NAME)

# Ensure destination folders exist
os.makedirs(DEST_FOLDER, exist_ok=True)
os.makedirs(EVAL_FOLDER, exist_ok=True)

# Get already downloaded sentence IDs (from both folders)
def get_existing_sentence_ids():
    existing_ids = set()
    for folder in [DEST_FOLDER, EVAL_FOLDER]:
        if os.path.exists(folder):
            for name in os.listdir(folder):
                folder_path = os.path.join(folder, name)
                if os.path.isdir(folder_path):
                    existing_ids.add(name)
    return existing_ids

# Build case-insensitive lookup of available BVH files
print("Building BVH file index from bucket (case-insensitive)...")
blobs = client.list_blobs(BUCKET_NAME, prefix=SOURCE_FOLDER + "/")
# Map: lowercase filename (without path) -> actual blob name (full path)
bvh_lookup = {}
for blob in blobs:
    if blob.name.endswith(".bvh"):
        filename = os.path.basename(blob.name)
        bvh_lookup[filename.lower()] = blob.name
print(f"Indexed {len(bvh_lookup)} BVH files in bucket")


def download_bvh_for_sentence(row):
    """Download BVH files for a single sentence and create metadata file"""
    sentence_id = row['id']
    sentence = row['sentence']
    gloss = row['gloss']
    bvh_files_str = row['bvh_files']
    
    # Create folder for this sentence ID in EVAL_FOLDER (new downloads)
    sentence_folder = os.path.join(EVAL_FOLDER, str(sentence_id))
    os.makedirs(sentence_folder, exist_ok=True)
    
    # Create metadata text file with sentence and gloss
    metadata_path = os.path.join(sentence_folder, "metadata.txt")
    with open(metadata_path, 'w', encoding='utf-8') as f:
        f.write(f"SENTENCE: {sentence}\n")
        f.write(f"GLOSS: {gloss.upper()}\n")
    
    # Parse BVH file names (comma-separated)
    bvh_names = [name.strip() for name in bvh_files_str.split(',') if name.strip()]
    
    downloaded = []
    errors = []
    
    for bvh_name in bvh_names:
        # Add .bvh extension if not present
        if not bvh_name.endswith('.bvh'):
            bvh_filename = f"{bvh_name}.bvh"
        else:
            bvh_filename = bvh_name
        
        # Case-insensitive lookup
        lookup_key = bvh_filename.lower()
        
        if lookup_key in bvh_lookup:
            # Found the file (case-insensitive match)
            actual_blob_path = bvh_lookup[lookup_key]
            actual_filename = os.path.basename(actual_blob_path)
            local_path = os.path.join(sentence_folder, actual_filename)
            
            try:
                blob = bucket.blob(actual_blob_path)
                blob.download_to_filename(local_path)
                downloaded.append(actual_filename)
            except Exception as e:
                errors.append(f"{bvh_filename} ({str(e)})")
        else:
            errors.append(f"{bvh_filename} (not found)")
    
    return {
        'id': sentence_id,
        'downloaded': downloaded,
        'errors': errors,
        'total_expected': len(bvh_names)
    }


def main():
    # Read CSV file
    print(f"Reading CSV from: {CSV_PATH}")
    rows = []
    with open(CSV_PATH, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    
    print(f"Found {len(rows)} sentences in CSV")
    
    # Skip already downloaded sentences
    existing_ids = get_existing_sentence_ids()
    print(f"Found {len(existing_ids)} already downloaded sentence IDs")
    
    rows = [row for row in rows if str(row['id']) not in existing_ids]
    print(f"New sentences to download: {len(rows)}")
    
    if len(rows) == 0:
        print("No new sentences to download. Exiting.")
        return
    
    # Process all sentences in parallel
    print(f"Starting parallel download with {MAX_WORKERS} workers...")
    
    completed = 0
    total_downloaded = 0
    total_errors = 0
    
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_to_row = {executor.submit(download_bvh_for_sentence, row): row for row in rows}
        
        for future in as_completed(future_to_row):
            result = future.result()
            completed += 1
            
            downloaded_count = len(result['downloaded'])
            error_count = len(result['errors'])
            total_downloaded += downloaded_count
            total_errors += error_count
            
            status = "✅" if error_count == 0 else "⚠️"
            print(f"[{completed}/{len(rows)}] {status} ID {result['id']}: {downloaded_count}/{result['total_expected']} files downloaded", end="")
            
            if result['errors']:
                print(f" | Errors: {', '.join(result['errors'])}")
            else:
                print()
    
    print("\n" + "="*60)
    print(f"✅ Processing complete!")
    print(f"   📁 New sentences processed: {len(rows)}")
    print(f"   📥 BVH files downloaded: {total_downloaded}")
    print(f"   ❌ Errors: {total_errors}")
    print(f"   📂 Output folder: {EVAL_FOLDER}")


if __name__ == "__main__":
    main()
