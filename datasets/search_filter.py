import logging
import pandas as pd
import torch
import json
import argparse
from pathlib import Path
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from search import SignDatabaseSearcher
import sys

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('sentence_filter.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

# KSL chat template components
SYSTEM_MESSAGE = """You are a glossification assistant translating English sentences into Kenyan Sign Language (KSL) gloss. Follow these guidelines:
- Output glosses in UPPERCASE.
- Use KSL word order: subject-verb-object.
- Preserve semantic meaning, adapting for cultural and contextual nuances.
- Handle out-of-vocabulary words by using the most common gloss or a descriptive equivalent.
- Avoid repetition errors by ensuring diverse vocabulary usage.
- If context is provided, use it to inform the gloss (e.g., question, narrative, command).
If the context or sentence is ambiguous, prioritize semantic clarity and standard KSL conventions.
- Mask Proper Noun in <PN> Mask eg. How are you John  to be. YOU HOW <JOHN>"""

USER_PROMPT = """Given the <ENGLISH_SENTENCE> and the <CONTEXT>, generate the corresponding sign language gloss, ensuring semantic accuracy.

<CONTEXT>
{context}
</CONTEXT>

<ENGLISH_SENTENCE>
{content}
</ENGLISH_SENTENCE>"""


class SentenceGlossifier:
    def __init__(self, model_path, db_file, emb_file, ids_file, gloss_file):
        """Initialize the glossification model and searcher"""
        logger.info("🚀 Initializing Glossifier...")
        
        # Load model and tokenizer
        logger.info(f"Loading model from: {model_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype="auto",
            device_map="auto",
            trust_remote_code=True
        )
        logger.info("✅ Model loaded successfully!")
        
        # Initialize searcher
        logger.info("🔍 Initializing searcher...")
        self.searcher = SignDatabaseSearcher(
            db_file=db_file,
            emb_file=emb_file,
            ids_file=ids_file,
            gloss_file=gloss_file
        )
        logger.info("✅ Searcher initialized successfully!")
    
    def glossify_and_search(self, sentence, context="Neutral narrative"):
        """Generate gloss and search for matching signs"""
        try:
            # Generate gloss
            user_message = USER_PROMPT.format(
                context=context,
                content=sentence
            )
            prompt = f"{SYSTEM_MESSAGE}\nUser: {user_message}\nAssistant:"
            
            # Tokenize
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
            
            # Generate
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=50,
                    temperature=0.1,
                    do_sample=True,
                    eos_token_id=self.tokenizer.eos_token_id,
                    pad_token_id=self.tokenizer.eos_token_id
                )
            
            # Decode
            generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            gloss = generated_text[len(prompt):].strip().upper()
            
            # Search for signs
            results, metadata = self.searcher.search(gloss, top_k=1, batch_semantic=True)
            
            return {
                "sentence": sentence,
                "context": context,
                "gloss": gloss,
                "search_results": [result.to_dict() for result in results],
                "search_metadata": metadata
            }
            
        except Exception as e:
            logger.error(f"Error processing sentence '{sentence}': {e}")
            return None


def calculate_match_rate(result):
    """Calculate the percentage of glosses that have matching signs"""
    if result is None:
        return 0.0
    
    metadata = result["search_metadata"]
    total_glosses = len(metadata["query_glosses"])
    found_signs = metadata["total_results"]
    
    if total_glosses == 0:
        return 0.0
    
    return found_signs / total_glosses


def filter_sentences(
    input_csv,
    output_csv,
    results_json,
    model_path="Signvrse/Glosser_Gemma2_2B",
    db_file="data/sign_database.json",
    emb_file="data/embeddings.npy",
    ids_file="data/sign_ids.json",
    gloss_file="data/gloss_to_index.json",
    min_match_rate=0.75,
    context="Neutral narrative"
):
    """
    Filter sentences based on glossification match rate
    
    Args:
        input_csv: Path to input CSV with sentences
        output_csv: Path to save filtered sentences
        results_json: Path to save all glossification results
        model_path: Path to glossification model
        db_file: Path to sign database JSON
        emb_file: Path to embeddings numpy file
        ids_file: Path to sign IDs JSON
        gloss_file: Path to gloss to index JSON
        min_match_rate: Minimum match rate to keep sentence (0.0-1.0)
        context: Context for glossification
    """
    logger.info(f"Starting sentence filtering with min_match_rate={min_match_rate}")
    
    # Determine dataset directory (where input CSV is located)
    input_path = Path(input_csv)
    dataset_dir = input_path.parent if input_path.parent.name else Path("datasets")
    dataset_dir.mkdir(exist_ok=True)
    
    # Initialize glossifier
    glossifier = SentenceGlossifier(model_path, db_file, emb_file, ids_file, gloss_file)
    
    # Load sentences
    logger.info(f"Loading sentences from: {input_csv}")
    df = pd.read_csv(input_csv)
    total_sentences = len(df)
    logger.info(f"Total sentences to process: {total_sentences}")
    
    # Process each sentence
    results = []
    filtered_sentences = []
    filtered_indices = []  # Track which result indices correspond to filtered sentences
    batch_size = 500
    batch_num = 0
    processed_count = 0
    
    logger.info("Processing sentences...")
    for idx, row in tqdm(df.iterrows(), total=total_sentences, desc="Glossifying"):
        sentence = row['sentence']
        
        # Glossify and search
        result = glossifier.glossify_and_search(sentence, context)
        
        if result:
            # Calculate match rate
            match_rate = calculate_match_rate(result)
            result['match_rate'] = match_rate
            result_index = len(results)  # Index in results list
            results.append(result)
            processed_count += 1
            
            # Keep if match rate is high enough
            if match_rate >= min_match_rate:
                filtered_row = row.copy()
                filtered_row['gloss'] = result['gloss']
                filtered_row['match_rate'] = match_rate
                filtered_row['total_glosses'] = len(result['search_metadata']['query_glosses'])
                filtered_row['found_signs'] = result['search_metadata']['total_results']
                filtered_sentences.append(filtered_row)
                filtered_indices.append(result_index)
        
        # Save batch every 500 processed results
        if processed_count > 0 and processed_count % batch_size == 0:
            batch_num += 1
            batch_start = (batch_num - 1) * batch_size
            batch_end = batch_num * batch_size
            
            # Save batch results JSON
            batch_results_json = dataset_dir / f"{input_path.stem}_batch{batch_num:03d}_results.json"
            batch_results = results[batch_start:batch_end]
            logger.info(f"Saving batch {batch_num} results ({len(batch_results)} items) to: {batch_results_json}")
            with open(batch_results_json, 'w', encoding='utf-8') as f:
                json.dump(batch_results, f, indent=2, ensure_ascii=False)
            
            # Save batch filtered CSV - get filtered sentences that correspond to this batch
            batch_filtered = []
            for i, filtered_idx in enumerate(filtered_indices):
                if batch_start <= filtered_idx < batch_end:
                    batch_filtered.append(filtered_sentences[i])
            
            if batch_filtered:
                batch_output_csv = dataset_dir / f"{input_path.stem}_batch{batch_num:03d}_filtered.csv"
                batch_df = pd.DataFrame(batch_filtered)
                logger.info(f"Saving batch {batch_num} filtered sentences ({len(batch_df)} items) to: {batch_output_csv}")
                batch_df.to_csv(batch_output_csv, index=False, encoding='utf-8')
    
    # Save final partial batch if there are remaining results
    if processed_count > 0 and processed_count % batch_size != 0:
        batch_num += 1
        batch_start = (batch_num - 1) * batch_size
        batch_end = len(results)
        
        if batch_start < len(results):
            # Save final batch results JSON
            batch_results_json = dataset_dir / f"{input_path.stem}_batch{batch_num:03d}_results.json"
            batch_results = results[batch_start:batch_end]
            logger.info(f"Saving final batch {batch_num} results ({len(batch_results)} items) to: {batch_results_json}")
            with open(batch_results_json, 'w', encoding='utf-8') as f:
                json.dump(batch_results, f, indent=2, ensure_ascii=False)
            
            # Save final batch filtered CSV
            batch_filtered = []
            for i, filtered_idx in enumerate(filtered_indices):
                if batch_start <= filtered_idx < batch_end:
                    batch_filtered.append(filtered_sentences[i])
            
            if batch_filtered:
                batch_output_csv = dataset_dir / f"{input_path.stem}_batch{batch_num:03d}_filtered.csv"
                batch_df = pd.DataFrame(batch_filtered)
                logger.info(f"Saving final batch {batch_num} filtered sentences ({len(batch_df)} items) to: {batch_output_csv}")
                batch_df.to_csv(batch_output_csv, index=False, encoding='utf-8')
    
    # Save final complete results
    final_results_json = dataset_dir / results_json if not Path(results_json).is_absolute() else Path(results_json)
    logger.info(f"Saving all final results ({len(results)} items) to: {final_results_json}")
    with open(final_results_json, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    # Save final filtered sentences
    final_output_csv = dataset_dir / output_csv if not Path(output_csv).is_absolute() else Path(output_csv)
    filtered_df = pd.DataFrame(filtered_sentences)
    logger.info(f"Saving final filtered sentences ({len(filtered_df)} items) to: {final_output_csv}")
    filtered_df.to_csv(final_output_csv, index=False, encoding='utf-8')
    
    # Statistics
    kept = len(filtered_sentences)
    dropped = total_sentences - kept
    keep_rate = (kept / total_sentences * 100) if total_sentences > 0 else 0
    
    logger.info(f"\n{'='*50}")
    logger.info(f"📊 FILTERING STATISTICS")
    logger.info(f"{'='*50}")
    logger.info(f"Total sentences processed: {total_sentences}")
    logger.info(f"Sentences kept: {kept} ({keep_rate:.2f}%)")
    logger.info(f"Sentences dropped: {dropped}")
    logger.info(f"Min match rate threshold: {min_match_rate:.2%}")
    
    if kept > 0:
        avg_match_rate = filtered_df['match_rate'].mean()
        logger.info(f"Average match rate (kept): {avg_match_rate:.2%}")
    
    logger.info(f"{'='*50}\n")


def main():
    parser = argparse.ArgumentParser(
        description='Filter sentences based on glossification match rate',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python filter_sentences.py input.csv --min-match-rate 0.8
  python filter_sentences.py input.csv --output filtered.csv --results results.json
        """
    )
    
    parser.add_argument('input_csv', type=str, help='Input CSV file with sentences')
    parser.add_argument('--output', type=str, default=None,
                        help='Output CSV file (default: auto-generated)')
    parser.add_argument('--results', type=str, default=None,
                        help='Output JSON file for all results (default: auto-generated)')
    parser.add_argument('--min-match-rate', type=float, default=0.75,
                        help='Minimum match rate threshold (0.0-1.0, default: 0.75)')
    parser.add_argument('--model-path', type=str, default="Signvrse/Glosser_Gemma2_2B",
                        help='Path to glossification model')
    parser.add_argument('--db-file', type=str, default="data/sign_database.json",
                        help='Path to sign database JSON')
    parser.add_argument('--emb-file', type=str, default="data/embeddings.npy",
                        help='Path to embeddings numpy file')
    parser.add_argument('--ids-file', type=str, default="data/sign_ids.json",
                        help='Path to sign IDs JSON')
    parser.add_argument('--gloss-file', type=str, default="data/gloss_to_index.json",
                        help='Path to gloss to index JSON')
    parser.add_argument('--context', type=str, default="Neutral narrative",
                        help='Context for glossification')
    
    args = parser.parse_args()
    
    # Validate input file
    if not Path(args.input_csv).exists():
        logger.error(f"Input file does not exist: {args.input_csv}")
        sys.exit(1)
    
    # Generate output filenames if not provided
    input_path = Path(args.input_csv)
    base_name = input_path.stem
    
    if args.output is None:
        output_csv = f"{base_name}_filtered_match{int(args.min_match_rate*100)}.csv"
    else:
        output_csv = args.output
    
    if args.results is None:
        results_json = f"{base_name}_gloss_results_match{int(args.min_match_rate*100)}.json"
    else:
        results_json = args.results
    
    # Filter sentences
    try:
        filter_sentences(
            input_csv=args.input_csv,
            output_csv=output_csv,
            results_json=results_json,
            model_path=args.model_path,
            db_file=args.db_file,
            emb_file=args.emb_file,
            ids_file=args.ids_file,
            gloss_file=args.gloss_file,
            min_match_rate=args.min_match_rate,
            context=args.context
        )
        logger.info("✅ Filtering completed successfully!")
    except Exception as e:
        logger.error(f"❌ Filtering failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()