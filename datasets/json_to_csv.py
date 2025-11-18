import json
import pandas as pd
import argparse
from pathlib import Path
from typing import List, Dict, Any
from collections import defaultdict
import logging

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def extract_bvh_files_by_gloss(search_results: List[Dict[str, Any]], query_glosses: List[str]) -> Dict[str, Any]:
    """
    Extract BVH files found for each query gloss
    
    Returns a dictionary with:
    - bvh_files: comma-separated list of all BVH files found
    - gloss_bvh_mapping: mapping of each query gloss to its BVH files
    """
    # Group results by query_gloss
    gloss_to_bvh = defaultdict(list)
    
    for result in search_results:
        query_gloss = result.get('query_gloss', '').upper()
        bvh_file = result.get('bvh_file', '')
        if bvh_file and query_gloss:
            gloss_to_bvh[query_gloss].append(bvh_file)
    
    # Remove duplicates while preserving order
    for gloss in gloss_to_bvh:
        gloss_to_bvh[gloss] = list(dict.fromkeys(gloss_to_bvh[gloss]))
    
    # Create mapping string for each query gloss
    gloss_bvh_mapping = {}
    for gloss in query_glosses:
        bvh_files = gloss_to_bvh.get(gloss.upper(), [])
        gloss_bvh_mapping[f"{gloss}_bvh_files"] = ', '.join(bvh_files) if bvh_files else ''
    
    # Get all unique BVH files and remove the "animations/" prefix and .bvh extension
    all_bvh_files = []
    for bvh_list in gloss_to_bvh.values():
        all_bvh_files.extend(bvh_list)
    all_bvh_files = [bvh_file.replace('animations/', '').replace('.bvh', '') for bvh_file in all_bvh_files]
    all_bvh_files = list(dict.fromkeys(all_bvh_files))
    
    result = {
        'bvh_files': ', '.join(all_bvh_files),
        'num_bvh_files': len(all_bvh_files)
    }
    result.update(gloss_bvh_mapping)
    
    return result


def extract_metadata(metadata: Dict[str, Any]) -> Dict[str, Any]:
    """Extract relevant metadata fields"""
    return {
        'total_glosses': len(metadata.get('query_glosses', [])),
        'found_signs': metadata.get('total_results', 0),
        'query_glosses': ' '.join(metadata.get('query_glosses', []))
    }


def convert_json_to_csv(json_file: Path, output_csv: Path = None):
    """
    Convert JSON results file to clean CSV format
    
    Args:
        json_file: Path to input JSON file
        output_csv: Path to output CSV file (default: same name as JSON with .csv extension)
    """
    logger.info(f"Reading JSON file: {json_file}")
    
    # Read JSON
    with open(json_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    if not isinstance(data, list):
        logger.error("JSON file must contain a list of results")
        return
    
    logger.info(f"Found {len(data)} results in JSON file")
    
    # Convert to DataFrame rows
    rows = []
    for item in data:
        row = {
            'sentence': item.get('sentence', ''),
            'context': item.get('context', ''),
            'gloss': item.get('gloss', ''),
            'match_rate': item.get('match_rate', 0.0)
        }
        
        # Add metadata
        query_glosses = []
        if 'search_metadata' in item:
            metadata_fields = extract_metadata(item['search_metadata'])
            row.update(metadata_fields)
            query_glosses = item['search_metadata'].get('query_glosses', [])
        
        # Extract BVH files for each query gloss
        if 'search_results' in item and query_glosses:
            bvh_fields = extract_bvh_files_by_gloss(item['search_results'], query_glosses)
            row.update(bvh_fields)
        elif 'search_results' in item:
            # Fallback if no query_glosses in metadata
            row['bvh_files'] = ', '.join([r.get('bvh_file', '') for r in item['search_results'] if r.get('bvh_file')])
            row['num_bvh_files'] = len([r for r in item['search_results'] if r.get('bvh_file')])
        
        rows.append(row)
    
    # Create DataFrame
    df = pd.DataFrame(rows)
    
    # Reorder columns: sentence, context, gloss, query_glosses, bvh_files, then others
    preferred_order = ['sentence', 'context', 'gloss', 'query_glosses', 'bvh_files', 'num_bvh_files']
    other_cols = [col for col in df.columns if col not in preferred_order]
    column_order = [col for col in preferred_order if col in df.columns] + sorted(other_cols)
    df = df[column_order]
    
    # Determine output path
    if output_csv is None:
        output_csv = json_file.with_suffix('.csv')
    
    # Save to CSV
    logger.info(f"Saving CSV to: {output_csv}")
    df.to_csv(output_csv, index=False, encoding='utf-8')
    logger.info(f"✅ Successfully converted {len(df)} rows to CSV")
    
    return df


def convert_all_batches(dataset_dir: Path, base_name: str, output_dir: Path = None):
    """
    Convert all batch JSON files and final JSON file to CSV
    
    Args:
        dataset_dir: Directory containing the JSON files
        base_name: Base name of the files (e.g., 'eng_sentences_sample10000_seed123')
        output_dir: Directory to save CSV files (default: same as dataset_dir)
    """
    if output_dir is None:
        output_dir = dataset_dir
    
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)
    
    # Find all batch files
    batch_files = sorted(dataset_dir.glob(f"{base_name}_batch*_results.json"))
    logger.info(f"Found {len(batch_files)} batch files")
    
    # Convert each batch
    for batch_file in batch_files:
        output_csv = output_dir / batch_file.with_suffix('.csv').name
        convert_json_to_csv(batch_file, output_csv)
    
    # Find and convert final results file
    final_json_patterns = [
        f"{base_name}_gloss_results*.json",
        f"{base_name}_*_results.json"
    ]
    
    final_files = []
    for pattern in final_json_patterns:
        files = list(dataset_dir.glob(pattern))
        # Exclude batch files
        final_files.extend([f for f in files if 'batch' not in f.name])
    
    if final_files:
        # Use the first matching file (should be the final one)
        final_file = sorted(final_files)[-1]  # Get the last one (most likely the final)
        output_csv = output_dir / final_file.with_suffix('.csv').name
        logger.info(f"Converting final results file: {final_file}")
        convert_json_to_csv(final_file, output_csv)
    else:
        logger.warning("No final results file found")


def main():
    parser = argparse.ArgumentParser(
        description='Convert JSON results files to CSV format',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Convert a single JSON file
  python json_to_csv.py results.json
  
  # Convert with custom output name
  python json_to_csv.py results.json --output results.csv
  
  # Convert all batch files for a dataset
  python json_to_csv.py --all-batches --base-name eng_sentences_sample10000_seed123 --dataset-dir datasets
        """
    )
    
    parser.add_argument('json_file', type=str, nargs='?', default=None,
                        help='Input JSON file to convert')
    parser.add_argument('--output', '-o', type=str, default=None,
                        help='Output CSV file path (default: same as JSON with .csv extension)')
    parser.add_argument('--all-batches', action='store_true',
                        help='Convert all batch files for a dataset')
    parser.add_argument('--base-name', type=str, default=None,
                        help='Base name for batch files (required with --all-batches)')
    parser.add_argument('--dataset-dir', type=str, default='datasets',
                        help='Directory containing JSON files (default: datasets)')
    parser.add_argument('--output-dir', type=str, default=None,
                        help='Directory to save CSV files (default: same as dataset-dir)')
    
    args = parser.parse_args()
    
    if args.all_batches:
        if args.base_name is None:
            logger.error("--base-name is required when using --all-batches")
            return
        
        dataset_dir = Path(args.dataset_dir)
        if not dataset_dir.exists():
            logger.error(f"Dataset directory does not exist: {dataset_dir}")
            return
        
        output_dir = Path(args.output_dir) if args.output_dir else None
        convert_all_batches(dataset_dir, args.base_name, output_dir)
    else:
        if args.json_file is None:
            parser.error("json_file is required (or use --all-batches)")
            return
        
        json_file = Path(args.json_file)
        if not json_file.exists():
            logger.error(f"JSON file does not exist: {json_file}")
            return
        
        output_csv = Path(args.output) if args.output else None
        convert_json_to_csv(json_file, output_csv)
    
    logger.info("✅ Conversion completed!")


if __name__ == "__main__":
    main()

