# Training corpus preprocessing

The released `train_queries.txt` contains the query-only training corpus.
The scripts in this directory reproduce the preprocessing stages:

1. `download_data.py` downloads the source instruction data.
2. `tulu_filter_en.py` keeps English queries.
3. `prepare_tulu3_stratified_sample.py` creates the math/code/other stratified
   sample and writes both JSONL metadata and query text.
4. `split_tulu3_supervised_rl.py` makes deterministic supervised and RL
   partitions.
5. `count_tulu_query_len.py` reports tokenizer-length statistics.

Run each script with `--help` before execution. Inputs are source JSON/JSONL
records and a tokenizer ID or local path; outputs are JSONL, text, and summary
JSON files selected through command-line arguments.

