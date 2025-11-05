from google.cloud import storage
import os

# === Configuration ===
CREDENTIALS_PATH = "signvrse.json"
BUCKET_NAME = "animations-bvhx"
SOURCE_FOLDER = "Animations"
DEST_FOLDER = "motion-s"

# Authenticate with Google Cloud
os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = CREDENTIALS_PATH

# Initialize the storage client
client = storage.Client()
bucket = client.bucket(BUCKET_NAME)

# Ensure destination folder exists
os.makedirs(DEST_FOLDER, exist_ok=True)

# List and download all .bvh files
blobs = client.list_blobs(BUCKET_NAME, prefix=SOURCE_FOLDER + "/")

for blob in blobs:
    if blob.name.endswith(".bvh"):
        # Keep only the filename (without full path)
        filename = os.path.basename(blob.name)
        local_path = os.path.join(DEST_FOLDER, filename)

        print(f"Downloading: {blob.name} → {local_path}")
        blob.download_to_filename(local_path)

print("✅ All .bvh files downloaded successfully!")
