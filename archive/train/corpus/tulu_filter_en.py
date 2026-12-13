from datasets import load_dataset
import os
from tqdm import tqdm
from langdetect import detect, DetectorFactory

# Seed language detection for reproducible filtering.
DetectorFactory.seed = 0

def download_english_tulu():
    """Download Tulu 3 and write English user queries to a text file."""
    print("Loading the Tulu 3 SFT mixture...")
    # Stream the source dataset to avoid retaining all records in memory.
    dataset = load_dataset("allenai/tulu-3-sft-mixture", split="train")

    output_path = "data/tulu3_en_queries.txt"
    os.makedirs("data", exist_ok=True)

    count_en = 0
    count_total = 0

    with open(output_path, "w", encoding="utf-8") as f:
        for entry in tqdm(dataset, desc="Filtering English"):
            count_total += 1
            messages = entry.get("messages", [])
            
            if messages and messages[0]["role"] == "user":
                query = messages[0]["content"].strip()
                if not query:
                    continue

                # Detect the language from a short normalized prefix.
                try:
                    # Replace newlines and inspect only 200 characters for speed.
                    if detect(query[:200].replace("\n", " ")) == 'en':
                        clean_query = query.replace("\n", " ").replace("\r", " ")
                        f.write(clean_query + "\n")
                        count_en += 1
                except:
                    # Skip strings for which language detection is undefined.
                    continue

    print("\nFiltering complete.")
    print(f"Total records: {count_total}")
    print(f"English queries: {count_en}")
    print(f"Saved to: {output_path}")

if __name__ == "__main__":
    download_english_tulu()
