#!/usr/bin/env python3
"""
Upload CSV sentences to Firestore database.
Fixed: Handles Batch creation correctly and prevents error loops.
"""

import csv
import os
import sys
from pathlib import Path
from typing import Dict, Any
import logging
from tqdm import tqdm

try:
    from google.cloud import firestore
    from google.oauth2 import service_account
except ImportError:
    print("Error: google-cloud-firestore is not installed.")
    print("Please install it with: pip install google-cloud-firestore")
    sys.exit(1)

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def initialize_firestore(credentials_path: str = "signvrse.json", 
                        database_id: str = "engsentences100000"):
    """Initialize Firestore client."""
    script_dir = Path(__file__).parent
    project_root = script_dir.parent
    creds_path = project_root / credentials_path
    
    if not creds_path.exists():
        # Fallback: check current directory
        creds_path = Path(credentials_path)
        
    if not creds_path.exists():
        raise FileNotFoundError(f"Credentials file not found at: {creds_path}")
    
    logger.info(f"Loading credentials from: {creds_path}")
    credentials = service_account.Credentials.from_service_account_file(
        str(creds_path)
    )
    
    logger.info(f"Connecting to Firestore database: {database_id}")
    
    # Handle the specific case for the default database
    db_arg = database_id
    if database_id == "(default)":
        db_arg = "(default)"

    db = firestore.Client(
        credentials=credentials,
        project=credentials.project_id,
        database=db_arg
    )
    
    return db


def upload_sentences_to_firestore(
    csv_path: str,
    collection_name: str = "sentences",
    batch_size: int = 400, # Lowered to 400 to be safe (Limit is 500)
    credentials_path: str = "signvrse.json",
    database_id: str = "engsentences100000",
    use_csv_id: bool = True
):
    # Initialize Firestore
    try:
        db = initialize_firestore(credentials_path, database_id)
        collection_ref = db.collection(collection_name)
        logger.info("✅ Successfully connected to Firestore")
    except Exception as e:
        logger.error(f"Failed to initialize Firestore: {e}")
        return

    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")
    
    # Count rows
    with open(csv_path, 'r', encoding='utf-8') as f:
        total_rows = sum(1 for line in f) - 1
    
    logger.info(f"Found {total_rows} sentences to upload")
    
    uploaded_count = 0
    skipped_count = 0
    batch = []
    
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        
        with tqdm(total=total_rows, desc="Uploading sentences") as pbar:
            for row_num, row in enumerate(reader, start=1):
                try:
                    doc_data = {
                        'id': int(row['id']),
                        'language': row['language'],
                        'sentence': row['sentence']
                    }
                    
                    doc_id = str(row['id']) if use_csv_id else None
                    batch.append((doc_id, doc_data))
                    
                    # Upload batch when it reaches batch_size
                    if len(batch) >= batch_size:
                        _upload_batch(db, collection_ref, batch, use_csv_id)
                        uploaded_count += len(batch)
                        batch = [] # Clear batch immediately after success
                        pbar.update(batch_size)
                
                except Exception as e:
                    logger.error(f"Error on row {row_num}: {e}")
                    skipped_count += len(batch) # Count the whole batch as skipped
                    batch = [] # CRITICAL FIX: Clear batch so we don't retry it infinitely
                    continue
            
            # Upload remaining documents
            if batch:
                try:
                    _upload_batch(db, collection_ref, batch, use_csv_id)
                    uploaded_count += len(batch)
                    pbar.update(len(batch))
                except Exception as e:
                    logger.error(f"Error uploading final batch: {e}")
                    skipped_count += len(batch)

    logger.info(f"\n✅ Upload complete!")
    logger.info(f"   Uploaded: {uploaded_count}")
    logger.info(f"   Skipped: {skipped_count}")


def _upload_batch(db, collection_ref, batch: list, use_csv_id: bool):
    """Helper to upload a batch using the DB client."""
    # FIX: Use db.batch(), NOT collection_ref.firestore.batch()
    batch_write = db.batch()
    
    for doc_id, doc_data in batch:
        if use_csv_id and doc_id:
            doc_ref = collection_ref.document(doc_id)
        else:
            doc_ref = collection_ref.document()
        batch_write.set(doc_ref, doc_data)
    
    batch_write.commit()


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('csv_file', type=str)
    parser.add_argument('--collection', type=str, default='sentences')
    parser.add_argument('--batch-size', type=int, default=400)
    parser.add_argument('--credentials', type=str, default='signvrse.json')
    # Changed default database to (default) as it is most common
    parser.add_argument('--database', type=str, default='(default)') 
    parser.add_argument('--no-use-csv-id', action='store_true')
    
    args = parser.parse_args()
    
    upload_sentences_to_firestore(
        csv_path=args.csv_file,
        collection_name=args.collection,
        batch_size=args.batch_size,
        credentials_path=args.credentials,
        database_id=args.database,
        use_csv_id=not args.no_use_csv_id
    )

if __name__ == "__main__":
    main()