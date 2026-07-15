
import re
import time
import pandas as pd
from datasets import load_dataset
from nlp_core import TruthLensPreprocessor

def clean_leakage(text):
    """
    Removes publisher prefixes like '(Reuters) - ' or 'WASHINGTON (Reuters) - '
    to prevent data leakage where the model learns the publisher instead of linguistic features.
    """
    if not isinstance(text, str):
        return ""
    
    
    text = re.sub(r'^.*?\(Reuters\)\s*-\s*', '', text, flags=re.IGNORECASE)
    
    text = re.sub(r'^.*?\-\s*', '', text) if '(Reuters)' in text else text
    return text.strip()

def run_pipeline_pipeline(sample_size=5000):
    print("TruthLens AI - Starting NLP Pipeline...")
    print("1. Downloading ISOT Fake News dataset from HuggingFace...")
    
    dataset = load_dataset("GonzaloA/fake_news", split="train")
    df = dataset.to_pandas()
    assert isinstance(df, pd.DataFrame)

    
    
    
    

    print(f"Total dataset size: {len(df)} records. Sampling {sample_size} for speed...")
    
    df = df.groupby('label', group_keys=False).apply(lambda x: x.sample(n=sample_size//2, random_state=42)).reset_index(drop=True)

    print("2. Cleaning Data Leakage (Publisher Prefix Removal)...")
    df['text'] = df['text'].apply(clean_leakage)

    print("3. Initializing NLP Preprocessor (Extracting Features)...")
    preprocessor = TruthLensPreprocessor()

    print("   This will take a few minutes as NLTK runs POS tagging and NER on thousands of articles...")
    start_time = time.time()

    
    features_list = df['text'].apply(preprocessor.extract_linguistic_features)
    features_df = pd.DataFrame(features_list.tolist())

    print(f"   Feature extraction completed in {time.time() - start_time:.2f} seconds.")

    
    
    final_df = pd.concat([df[['title', 'text', 'label']], features_df], axis=1)

    output_filename = "truthlens_features.csv"
    print(f"4. Saving extracted features to {output_filename}...")
    final_df.to_csv(output_filename, index=False)
    print("NLP Pipeline Complete! Ready for Model Training.")

if __name__ == "__main__":
    
    
    run_pipeline_pipeline(sample_size=2000)
