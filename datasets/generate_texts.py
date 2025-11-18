import os
import time
import re
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from google import genai
from google.genai.errors import APIError 
from sentence_transformers import SentenceTransformer

# --- Setup and Configuration (remains largely the same) ---
GEMINI_API_KEY = os.environ.get('GEMINI_API_KEY')
if not GEMINI_API_KEY:
    if 'GEMINI_API_KEY' in os.environ:
        GEMINI_API_KEY = os.environ['GEMINI_API_KEY']
    else:
        print("FATAL ERROR: GEMINI_API_KEY environment variable not set.")
        exit()

try:
    client = genai.Client(api_key=GEMINI_API_KEY)
except Exception as e:
    print(f"Error creating GenAI client: {e}")
    exit()

MODEL_NAME = 'gemini-2.5-flash' 
embedder = SentenceTransformer('google/embeddinggemma-300m') 

try:
    # Assuming 'data_words.csv' only contains the 'word' column
    df = pd.read_csv('datasets/data_words.csv') 
    # Check if 'word' column exists, if not, raise a helpful error
    if 'word' not in df.columns:
         raise ValueError("CSV must contain a column named 'word'.")
except (FileNotFoundError, ValueError) as e:
    print(f"FATAL ERROR: {e}")
    exit()

sentences = []
sentence_prefix_pattern = re.compile(r'^\s*[\d\.\-]+\s*') 

print(f"Starting generation for {len(df)} words...")

# --- 2. Content Generation Loop (Updated) ---

for idx, row in df.iterrows():
    # 🌟 CHANGE 1: Only extract the 'word'
    word = row['word']
    
    # 🌟 CHANGE 2: Remove references to {domain} in the prompt
    prompt = f"""
    Generate 5 diverse short sentences (5-10 words each) using '{word}' as the key term.
    Add necessary stop words and joiners for natural flow. Vary starters (e.g., The/She/It), actions, and contexts.
    Make them concrete and action-oriented. No similar structures or phrasing.
    Output as a numbered list, one sentence per line.
    """
    
    try:
        response = client.models.generate_content(
            model=MODEL_NAME, 
            contents=prompt,
            config=genai.types.GenerateContentConfig(
                temperature=0.9,
                top_p=0.95,
                top_k=50,
                max_output_tokens=200
            )
        )
        
        # Parse and Clean Response
        generated = response.text.strip().split('\n')
        
        for sent in generated[:5]:
            cleaned_sent = sentence_prefix_pattern.sub('', sent).strip()
            
            if cleaned_sent and word.lower() in cleaned_sent.lower():
                sentences.append({
                    'word': word,
                    # 🌟 CHANGE 3: The 'domain' column is now missing or replaced with a placeholder
                    'domain': 'general', # Use a placeholder value
                    'sentence': cleaned_sent
                })
                
    except APIError as e:
        print(f"\nAPI Error on word '{word}' (Index {idx}): {e}. Retrying after 2 seconds...")
        time.sleep(2) 
        continue
    except Exception as e:
        print(f"\nGeneral Error on word '{word}' (Index {idx}): {e}")
        continue
        
    if (idx + 1) % 50 == 0:
        print(f"Processed {idx + 1} words...")

# Convert collected sentences to DataFrame
sent_df = pd.DataFrame(sentences)
print(f"Initial generation completed. Total sentences: {len(sent_df)}")

# --- 3. Deduplication via Embeddings (Remains the same) ---

if len(sent_df) > 1:
    print("Starting semantic deduplication...")
    embeds = embedder.encode(sent_df['sentence'].tolist(), show_progress_bar=False)
    sim_matrix = cosine_similarity(embeds)
    
    mask = np.triu(np.fill_diagonal(sim_matrix, 0), k=1) 
    high_sim = np.where(mask > 0.85) 
    
    to_drop = set()
    for i, j in zip(*high_sim):
        if j not in to_drop:
            to_drop.add(j) 
    
    sent_df = sent_df.drop(to_drop).reset_index(drop=True)

sent_df.to_csv('generated_sentences.csv', index=False)
print(f"---")
print(f"✅ FINAL RESULT: Generated {len(sent_df)} unique sentences. Saved to 'generated_sentences.csv'.")