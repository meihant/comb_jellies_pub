from datasets import load_dataset
import os
from tqdm import tqdm

def download_full_tulu():
    """Download Tulu 3 user queries and write one normalized query per line."""
    # Load the complete default training split.
    print("Connecting to Hugging Face and loading the Tulu 3 SFT mixture...")
    dataset = load_dataset("allenai/tulu-3-sft-mixture", split="train")

    output_path = "tulu3_full_queries.txt"
    os.makedirs("data", exist_ok=True)

    print(f"Total records: {len(dataset)}")
    print(f"Extracting user queries to {output_path}...")

    count = 0
    with open(output_path, "w", encoding="utf-8") as f:
        # Display progress while scanning the source records.
        for entry in tqdm(dataset, desc="Processing"):
            messages = entry.get("messages", [])
            
            # Tulu 3 stores conversations as message lists, normally user-first.
            if messages and messages[0]["role"] == "user":
                content = messages[0]["content"]
                
                # Normalize newlines so each output record occupies one line.
                clean_query = content.replace("\n", " ").replace("\r", " ").strip()
                
                if clean_query:
                    f.write(clean_query + "\n")
                    count += 1

    print(f"\nSaved {count} queries.")

if __name__ == "__main__":
    download_full_tulu()
