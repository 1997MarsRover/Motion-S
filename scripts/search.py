import requests
import pandas as pd
import time
import os

# ----------------------------- CONFIG -----------------------------
CSV_INPUT_PATH = "/home/anthony_signvrse/KaggleXsignvrse/scripts/eng_sentences_sample100000_seed42.csv"
CSV_OUTPUT_PATH = "/home/anthony_signvrse/KaggleXsignvrse/scripts/glossed_sentences_output.csv"

API_URL = "https://glosser-api-817689209292.europe-west4.run.app/v2/gloss-and-search"

MAX_SENTENCES = 70000
REQUEST_DELAY = 0.2  # seconds between requests
BATCH_SAVE_SIZE = 10  # save to CSV every 10 new results

# -----------------------------------------------------------------

def gloss_sentence(sentence):
    headers = {"Content-Type": "application/json"}
    payload = {
        "sentence": sentence,
        "context": ""
    }
    
    try:
        response = requests.post(API_URL, json=payload, headers=headers, timeout=30)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        print(f"Error requesting API for sentence: {sentence[:50]}... | Error: {e}")
        return None

def extract_gloss_and_bvh(data):
    if not data or "sentences" not in data or len(data["sentences"]) == 0:
        return "", ""
    
    first_sentence = data["sentences"][0]
    gloss = first_sentence.get("gloss", "").strip()
    
    items = first_sentence.get("items", [])
    bvh_files = []
    for item in items:
        bvh_file = item.get("bvh_file", "")
        if bvh_file:
            filename = os.path.basename(bvh_file)
            name_without_ext = os.path.splitext(filename)[0]
            bvh_files.append(name_without_ext)
    
    bvh_string = ",".join(bvh_files)
    return gloss, bvh_string

def main():
    print("Loading input CSV...")
    df = pd.read_csv(CSV_INPUT_PATH)
    
    # Filter English sentences and limit to first 15k
    eng_df = df[df['language'] == 'eng'].reset_index(drop=True)
    eng_df = eng_df.head(MAX_SENTENCES)
    print(f"Found {len(eng_df)} English sentences to process (max {MAX_SENTENCES}).")

    # Load existing results if any
    if os.path.exists(CSV_OUTPUT_PATH):
        print(f"Loading existing results from {CSV_OUTPUT_PATH}...")
        result_df = pd.read_csv(CSV_OUTPUT_PATH)
        processed_ids = set(result_df['id'].astype(int))
        print(f"Already processed {len(processed_ids)} sentences. Resuming...")
    else:
        result_df = pd.DataFrame(columns=["id", "sentence", "gloss", "bvh_files"])
        processed_ids = set()

    # Filter out already processed sentences
    todo_df = eng_df[~eng_df['id'].isin(processed_ids)].reset_index(drop=True)
    print(f"{len(todo_df)} sentences left to process.")

    if len(todo_df) == 0:
        print("All sentences already processed! Nothing to do.")
        return

    # Temporary list for new results
    new_results = []

    for idx, row in todo_df.iterrows():
        sentence_id = row['id']
        sentence = row['sentence']
        
        print(f"Processing {idx + 1}/{len(todo_df)} | Total progress: {len(processed_ids) + len(new_results) + 1}/{MAX_SENTENCES} | ID: {sentence_id}")

        api_response = gloss_sentence(sentence)
        
        if api_response:
            gloss, bvh_list = extract_gloss_and_bvh(api_response)
        else:
            gloss, bvh_list = "", ""

        new_results.append({
            "id": int(sentence_id),
            "sentence": sentence,
            "gloss": gloss,
            "bvh_files": bvh_list
        })

        # Save every BATCH_SAVE_SIZE new results
        if len(new_results) >= BATCH_SAVE_SIZE:
            print(f"Saving batch of {len(new_results)} new results to CSV...")
            batch_df = pd.DataFrame(new_results)
            
            # Append to existing result_df
            updated_result_df = pd.concat([result_df, batch_df], ignore_index=True)
            updated_result_df.to_csv(CSV_OUTPUT_PATH, index=False)
            
            # Update main structures
            result_df = updated_result_df
            processed_ids.update(batch_df['id'])
            new_results = []  # clear batch

        time.sleep(REQUEST_DELAY)

    # Final save for any remaining results
    if len(new_results) > 0:
        print(f"Saving final {len(new_results)} results...")
        batch_df = pd.DataFrame(new_results)
        updated_result_df = pd.concat([result_df, batch_df], ignore_index=True)
        updated_result_df.to_csv(CSV_OUTPUT_PATH, index=False)
        print(f"Final save complete.")

    print(f"\nALL DONE! Total processed: {len(result_df)} sentences saved to {CSV_OUTPUT_PATH}")

if __name__ == "__main__":
    main()