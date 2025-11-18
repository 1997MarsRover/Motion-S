import pandas as pd
import argparse
import logging
from pathlib import Path
from tqdm import tqdm
import sys

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('tsv_to_csv_converter.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


def convert_tsv_to_csv(input_tsv, output_csv, sample_size=15000, random_seed=42):
    """
    Convert TSV file to CSV with random sampling.
    
    Args:
        input_tsv (str): Path to input TSV file
        output_csv (str): Path to output CSV file
        sample_size (int): Number of rows to sample (default: 15000)
        random_seed (int): Random seed for reproducibility (default: 42)
    """
    try:
        logger.info(f"Starting conversion: {input_tsv} -> {output_csv}")
        logger.info(f"Sample size: {sample_size}, Random seed: {random_seed}")
        
        # Read TSV file with progress bar
        logger.info("Reading TSV file...")
        df = pd.read_csv(
            input_tsv, 
            sep='\t', 
            header=None,
            names=['id', 'language', 'sentence'],
            encoding='utf-8'
        )
        
        total_rows = len(df)
        logger.info(f"Total rows in TSV: {total_rows}")
        
        # Validate sample size
        if sample_size > total_rows:
            logger.warning(f"Sample size ({sample_size}) exceeds total rows ({total_rows}). Using all rows.")
            sample_size = total_rows
        
        # Random sampling with progress tracking
        logger.info(f"Sampling {sample_size} rows randomly...")
        sampled_df = df.sample(n=sample_size, random_state=random_seed)
        
        # Sort by original index to maintain some order
        sampled_df = sampled_df.sort_index()
        
        # Save to CSV with progress bar
        logger.info(f"Writing to CSV: {output_csv}")
        
        # Use tqdm to show progress during write
        with tqdm(total=sample_size, desc="Writing CSV", unit="rows") as pbar:
            sampled_df.to_csv(output_csv, index=False, encoding='utf-8')
            pbar.update(sample_size)
        
        logger.info(f"✓ Successfully created CSV with {sample_size} rows")
        logger.info(f"Output file: {output_csv}")
        
        # Log some statistics
        logger.info(f"Sample statistics:")
        logger.info(f"  - Unique languages: {sampled_df['language'].nunique()}")
        logger.info(f"  - Average sentence length: {sampled_df['sentence'].str.len().mean():.2f} characters")
        
        return True
        
    except FileNotFoundError:
        logger.error(f"File not found: {input_tsv}")
        return False
    except pd.errors.EmptyDataError:
        logger.error("TSV file is empty")
        return False
    except Exception as e:
        logger.error(f"Error during conversion: {str(e)}", exc_info=True)
        return False


def main():
    parser = argparse.ArgumentParser(
        description='Convert TSV to CSV with random sampling',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python converter.py input.tsv
  python converter.py input.tsv --sample-size 10000 --seed 123
  python converter.py input.tsv --output custom_name.csv
        """
    )
    
    parser.add_argument('input_tsv', type=str, help='Input TSV file path')
    parser.add_argument('--output', type=str, default=None,
                        help='Output CSV file path (default: auto-generated with sample size and seed)')
    parser.add_argument('--sample-size', type=int, default=15000, 
                        help='Number of rows to sample (default: 15000)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility (default: 42)')
    
    args = parser.parse_args()
    
    # Validate input file exists
    if not Path(args.input_tsv).exists():
        logger.error(f"Input file does not exist: {args.input_tsv}")
        sys.exit(1)
    
    # Generate output filename if not provided and save in datasets folder
    if args.output is None:
        input_path = Path(args.input_tsv)
        base_name = input_path.stem
        output_csv = f"datasets/{base_name}_sample{args.sample_size}_seed{args.seed}.csv"
    else:
        output_csv = args.output
    
    logger.info(f"Output file will be: {output_csv}")
    
    # Convert
    success = convert_tsv_to_csv(
        args.input_tsv,
        output_csv,
        args.sample_size,
        args.seed
    )
    
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()