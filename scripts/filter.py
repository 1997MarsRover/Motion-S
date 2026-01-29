import pandas as pd
import os

# ----------------------------- CONFIG -----------------------------
INPUT_CSV = "/home/anthony_signvrse/KaggleXsignvrse/scripts/glossed_sentences_output.csv"   # Your processed gloss CSV
OUTPUT_CSV = "/home/anthony_signvrse/KaggleXsignvrse/scripts/filtered_low_fingerspelling.csv"

# Threshold: keep sentences where number of fingerspelled letters <= X% of total gloss tokens
# Example: 30% → fingerspelling makes up at most 30% of the signs
MAX_FINGERSPELL_RATIO = 0.30  # Adjust this value as needed (0.3 = 30%)

# Alternative strict mode: require at least N real signs
MIN_REAL_SIGNS = 3  # Optional: ensure there are at least this many non-fingerspelled signs

# -----------------------------------------------------------------

def count_gloss_tokens(gloss):
    if not gloss or pd.isna(gloss):
        return 0
    # Split by space and remove // or empty parts
    tokens = [t.strip() for t in gloss.replace("//", "").split() if t.strip()]
    return len(tokens)

def count_fingerspelled(bvh_str):
    if not bvh_str or pd.isna(bvh_str):
        return 0
    files = [f.strip() for f in bvh_str.split(",") if f.strip()]
    # Count only single uppercase letters (A-Z)
    fingerspelled = [f for f in files if len(f) == 1 and f.isalpha() and f.isupper()]
    return len(fingerspelled)

def main():
    print(f"Loading {INPUT_CSV}...")
    df = pd.read_csv(INPUT_CSV)

    print(f"Total sentences in input: {len(df)}")

    # Skip already filtered sentences
    if os.path.exists(OUTPUT_CSV):
        existing_df = pd.read_csv(OUTPUT_CSV)
        existing_sentences = set(existing_df['sentence'].dropna().tolist())
        before_skip = len(df)
        df = df[~df['sentence'].isin(existing_sentences)]
        print(f"Skipping {before_skip - len(df)} already filtered sentences")
        print(f"Sentences to process: {len(df)}")
    else:
        existing_df = None

    if len(df) == 0:
        print("No new sentences to filter.")
        return

    # Clean and compute stats
    df['gloss_count'] = df['gloss'].apply(count_gloss_tokens)
    df['fingerspell_count'] = df['bvh_files'].apply(count_fingerspelled)
    df['total_signs'] = df['gloss_count']  # approximate total signs
    df['fingerspell_ratio'] = df['fingerspell_count'] / df['gloss_count'].replace(0, 1)  # avoid div by zero

    # Filter condition
    condition = (
        (df['fingerspell_ratio'] <= MAX_FINGERSPELL_RATIO) &
        (df['gloss_count'] - df['fingerspell_count'] >= MIN_REAL_SIGNS)  # at least N real signs
        & (df['gloss_count'] > 0)  # valid gloss
    )

    filtered_df = df[condition].copy()

    # Sort by fingerspell ratio (lowest first) for best quality at top
    filtered_df = filtered_df.sort_values('fingerspell_ratio').reset_index(drop=True)

    # Drop helper columns if you don't want them in output
    filtered_df = filtered_df.drop(columns=[
        'gloss_count', 'fingerspell_count', 'total_signs', 'fingerspell_ratio'
    ])

    print(f"\nFiltering complete!")
    print(f"Kept {len(filtered_df)} new sentences (out of {len(df)} processed)")
    print(f"Max allowed fingerspelling ratio: {MAX_FINGERSPELL_RATIO*100}%")
    print(f"Min real signs required: {MIN_REAL_SIGNS}")

    # Combine with existing filtered data
    if existing_df is not None and len(filtered_df) > 0:
        combined_df = pd.concat([existing_df, filtered_df], ignore_index=True)
        print(f"Total filtered sentences (existing + new): {len(combined_df)}")
    elif existing_df is not None:
        combined_df = existing_df
        print(f"No new sentences passed filter. Keeping {len(combined_df)} existing.")
    else:
        combined_df = filtered_df

    print(f"\nTop 5 best (lowest fingerspelling):")
    print(filtered_df[['sentence', 'gloss', 'bvh_files']].head())

    # Save
    combined_df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nSaved {len(combined_df)} total filtered sentences to: {OUTPUT_CSV}")

if __name__ == "__main__":
    main()