from google.cloud import storage
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

# === Configuration ===
CREDENTIALS_PATH = "/home/anthony_signvrse/KaggleXsignvrse/signvrse.json"
BUCKET_NAME = "motion-s"
SOURCE_FOLDER = "bvhs-processed"
DEST_FOLDER = "motion-s"
MAX_WORKERS = 8  # Number of parallel downloads

# Authenticate with Google Cloud
os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = CREDENTIALS_PATH

# Initialize the storage client
client = storage.Client()
bucket = client.bucket(BUCKET_NAME)

# Ensure destination folder exists
os.makedirs(DEST_FOLDER, exist_ok=True)

# List and download all .bvh files
blobs = client.list_blobs(BUCKET_NAME, prefix=SOURCE_FOLDER + "/")

# First, collect all .bvh files
bvh_files = [blob for blob in blobs if blob.name.endswith(".bvh")]

# Display count
print(f"📊 Found {len(bvh_files)} .bvh file(s)")

def download_file(blob):
    """Download a single file from GCS"""
    filename = os.path.basename(blob.name)
    local_path = os.path.join(DEST_FOLDER, filename)
    try:
        blob.download_to_filename(local_path)
        return f"✅ Downloaded: {filename}"
    except Exception as e:
        return f"❌ Error downloading {filename}: {str(e)}"

# Download all .bvh files in parallel
print(f"🚀 Starting parallel download with {MAX_WORKERS} workers...")
with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
    # Submit all download tasks
    future_to_blob = {executor.submit(download_file, blob): blob for blob in bvh_files}
    
    # Process completed downloads
    completed = 0
    for future in as_completed(future_to_blob):
        result = future.result()
        completed += 1
        print(f"[{completed}/{len(bvh_files)}] {result}")

print("✅ All .bvh files downloaded successfully!")
