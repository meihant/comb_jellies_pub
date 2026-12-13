import argparse
import numpy as np
from pathlib import Path
from transformers import AutoTokenizer


def main():
    """Execute main.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/tulu3_en_queries.txt")
    parser.add_argument("--tokenizer", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--max_query_len", type=int, default=512)
    parser.add_argument("--save_filtered", default="data/tulu3_en_queries_max512.txt")
    parser.add_argument("--save_long", default=None)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer,
        local_files_only=True,
        trust_remote_code=True,
    )

    lengths = []
    kept = []
    long_rows = []

    with open(args.input, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            q = line.strip()
            if not q:
                continue

            n_tok = len(tokenizer.encode(q, add_special_tokens=False))
            lengths.append(n_tok)

            if n_tok <= args.max_query_len:
                kept.append(q)
            else:
                long_rows.append((idx, n_tok, q))

    arr = np.array(lengths)

    print(f"file = {args.input}")
    print(f"tokenizer = {args.tokenizer}")
    print(f"num_queries = {len(arr)}")
    print(f"min = {arr.min()}")
    print(f"p50 = {int(np.percentile(arr, 50))}")
    print(f"p75 = {int(np.percentile(arr, 75))}")
    print(f"p90 = {int(np.percentile(arr, 90))}")
    print(f"p95 = {int(np.percentile(arr, 95))}")
    print(f"p99 = {int(np.percentile(arr, 99))}")
    print(f"max = {arr.max()}")
    print()

    for th in [128, 256, 512, 768, 1024, 1280, 1536, 1800, 2048]:
        c = int((arr <= th).sum())
        print(f"<= {th:4d}: {c:7d} / {len(arr)} = {c / len(arr) * 100:.2f}%")

    print()
    print(f"max_query_len = {args.max_query_len}")
    print(f"kept = {len(kept)}")
    print(f"filtered_long = {len(long_rows)}")

    print("\nTop 10 longest queries:")
    for idx, n_tok, q in sorted(long_rows, key=lambda x: x[1], reverse=True)[:10]:
        preview = q[:300].replace("\n", " ")
        print(f"[line={idx}] tokens={n_tok} text={preview!r}")

    if args.save_filtered:
        Path(args.save_filtered).parent.mkdir(parents=True, exist_ok=True)
        with open(args.save_filtered, "w", encoding="utf-8") as f:
            for q in kept:
                f.write(q + "\n")
        print(f"\nSaved filtered queries to: {args.save_filtered}")

    if args.save_long:
        Path(args.save_long).parent.mkdir(parents=True, exist_ok=True)
        with open(args.save_long, "w", encoding="utf-8") as f:
            for idx, n_tok, q in long_rows:
                f.write(f"{idx}\t{n_tok}\t{q}\n")
        print(f"Saved long queries to: {args.save_long}")


if __name__ == "__main__":
    main()
