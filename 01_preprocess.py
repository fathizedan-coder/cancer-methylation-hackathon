
import pandas as pd
import numpy as np
import os
import gc

# CONFIGURATION
INPUT_FILE = "data.tsv"  # User must place data.tsv here
OUTPUT_FILE = "data_fast.pkl"

def convert_to_optimized_pickle():
    print(f"--- Optimizing & Converting {INPUT_FILE} ---")
    
    if not os.path.exists(INPUT_FILE):
        print(f"Error: {INPUT_FILE} not found. Please download it from TCGA.")
        return

    # Chunk size reduced to 5000 to fit in 12GB RAM
    chunk_size = 5000 
    chunks = []
    
    try:
        print("Reading and compressing chunks...")
        reader = pd.read_csv(INPUT_FILE, sep='\t', index_col=0, chunksize=chunk_size, low_memory=False)
        
        for i, chunk in enumerate(reader):
            # Transpose: (CpG x Patients) -> (Patients x CpG)
            t_chunk = chunk.T
            # Downcast to float32 to save 50% RAM
            t_chunk = t_chunk.astype(np.float32)
            chunks.append(t_chunk)
            
            if i % 10 == 0: 
                print(f" - Processed chunk {i}...")
                gc.collect()

        print("Merging chunks...")
        df = pd.concat(chunks, axis=1)
        df = df.astype(np.float32)

        print(f"Saving to {OUTPUT_FILE}...")
        df.to_pickle(OUTPUT_FILE)
        print("✅ SUCCESS! Preprocessing complete.")
        
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    convert_to_optimized_pickle()
