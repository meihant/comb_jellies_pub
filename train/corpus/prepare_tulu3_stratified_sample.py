#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Prepare a source-stratified Tulu3 query sample.

Pipeline:
1. Download the full Tulu3 SFT mixture from Hugging Face.
2. Extract the first user prompt from each example.
3. Keep only English prompts.
4. Keep only prompts whose token length is <= max_query_len.
5. Save ALL filtered examples with source metadata. No sampling is done before this point.
6. Perform source-stratified sampling with group ratio:
   math : code : other = 25 : 25 : 50

Default final sample size is 100,000.

# filter+sample
python data/prepare_tulu3_source_stratified_sample.py \
  --tokenizer Qwen/Qwen3-0.6B \
  --local_files_only \
  --sample_total 100000 \
  --output_dir data/tulu3_source_stratified

# filter
python data/prepare_tulu3_source_stratified_sample.py \
  --tokenizer Qwen/Qwen3-0.6B \
  --local_files_only \
  --skip_sampling \
  --output_dir data/tulu3_source_stratified

# sample
python data/prepare_tulu3_source_stratified_sample.py \
  --filtered_jsonl data/tulu3_source_stratified/tulu3_en_max512_with_source_all.jsonl \
  --sample_total 100000 \
  --output_dir data/tulu3_source_stratified

"""

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Any, Tuple

import numpy as np
from datasets import load_dataset
from langdetect import detect, DetectorFactory
from tqdm import tqdm
from transformers import AutoTokenizer


# Make langdetect deterministic.
DetectorFactory.seed = 0


MATH_SOURCE_PATTERNS = [
    "persona math",
    "persona gsm",
    "persona algebra",
    "numinamath",
    "numina math",
]

CODE_SOURCE_PATTERNS = [
    "persona python",
    "evol codealpaca",
    "evol code alpaca",
    "codealpaca",
]


def normalize_space(text: str) -> str:
    """Normalize whitespace and keep each prompt in a single line."""
    return re.sub(r"\s+", " ", text.replace("\r", " ").replace("\n", " ")).strip()


def normalize_source(source: str) -> str:
    """Normalize source names for robust pattern matching."""
    source = str(source or "").lower()
    source = re.sub(r"[^a-z0-9]+", " ", source)
    return re.sub(r"\s+", " ", source).strip()


def source_to_group(source: str) -> str:
    """
    Map a Tulu3 source name to one of three groups:
    math, code, or other.

    The matching is intentionally pattern-based because source names may use
    slightly different punctuation or separators across versions.
    """
    s = normalize_source(source)

    for pattern in MATH_SOURCE_PATTERNS:
        if pattern in s:
            return "math"

    for pattern in CODE_SOURCE_PATTERNS:
        if pattern in s:
            return "code"

    return "other"


def get_first_user_prompt(messages: Any) -> str:
    """
    Extract the first user message from a Tulu-style messages list.
    Returns an empty string if no user message exists.
    """
    if not isinstance(messages, list):
        return ""

    for msg in messages:
        if not isinstance(msg, dict):
            continue
        if msg.get("role") == "user":
            content = msg.get("content", "")
            if isinstance(content, str):
                return content.strip()

    return ""


def looks_english(text: str, min_chars_for_langdetect: int = 20) -> bool:
    """
    Return True if the prompt is likely English.

    For very short prompts, langdetect is unstable, so we use an ASCII-heavy
    fallback. This helps avoid dropping short English math/code prompts.
    """
    text = text.strip()
    if not text:
        return False

    # Skip obvious CJK text early.
    if re.search(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]", text):
        return False

    visible_chars = [c for c in text if not c.isspace()]
    if not visible_chars:
        return False

    ascii_ratio = sum(ord(c) < 128 for c in visible_chars) / len(visible_chars)

    # Very short prompts are hard for langdetect. Keep them if they are mostly ASCII.
    if len(text) < min_chars_for_langdetect:
        return ascii_ratio >= 0.90

    try:
        sample = text[:500]
        return detect(sample) == "en"
    except Exception:
        # Fallback for code-like or symbol-heavy prompts.
        return ascii_ratio >= 0.90


def compute_token_len(tokenizer, text: str) -> int:
    """Compute prompt length using the target tokenizer."""
    return len(tokenizer.encode(text, add_special_tokens=False))


def largest_remainder_allocation(total: int, ratios: Dict[str, float]) -> Dict[str, int]:
    """
    Allocate an integer total according to ratios using the largest remainder method.
    This ensures the allocated counts sum exactly to total.
    """
    raw = {k: total * v for k, v in ratios.items()}
    floor_counts = {k: int(np.floor(v)) for k, v in raw.items()}

    remainder = total - sum(floor_counts.values())
    fractional = sorted(
        ((k, raw[k] - floor_counts[k]) for k in ratios),
        key=lambda x: x[1],
        reverse=True,
    )

    for i in range(remainder):
        floor_counts[fractional[i % len(fractional)][0]] += 1

    return floor_counts


def allocate_by_source(
    examples: List[Dict[str, Any]],
    target_n: int,
    source_allocation: str = "proportional",
) -> Dict[str, int]:
    """
    Decide how many examples to sample from each source within a group.

    source_allocation:
    - proportional: preserve the original source distribution within the group.
    - equal: allocate approximately equally across sources.
    """
    source_counts = Counter(ex["source"] for ex in examples)

    if not source_counts:
        return {}

    if source_allocation == "proportional":
        ratios = {src: cnt / len(examples) for src, cnt in source_counts.items()}
    elif source_allocation == "equal":
        ratios = {src: 1.0 / len(source_counts) for src in source_counts}
    else:
        raise ValueError(f"Unknown source_allocation: {source_allocation}")

    allocated = largest_remainder_allocation(target_n, ratios)

    # Do not allocate more than available for any source.
    capped = {src: min(n, source_counts[src]) for src, n in allocated.items()}

    # Redistribute any leftover to sources that still have capacity.
    leftover = target_n - sum(capped.values())
    while leftover > 0:
        candidates = [
            src for src in source_counts
            if capped[src] < source_counts[src]
        ]
        if not candidates:
            break

        # Fill sources with the largest remaining capacity first.
        candidates.sort(key=lambda src: source_counts[src] - capped[src], reverse=True)
        for src in candidates:
            if leftover <= 0:
                break
            capped[src] += 1
            leftover -= 1

    return capped


def stratified_sample_group(
    examples: List[Dict[str, Any]],
    target_n: int,
    rng: random.Random,
    source_allocation: str = "proportional",
    allow_smaller: bool = False,
) -> List[Dict[str, Any]]:
    """
    Sample target_n examples from a group, stratified by source.

    No replacement is used.
    """
    if len(examples) < target_n:
        if not allow_smaller:
            raise ValueError(
                f"Not enough examples for requested sample size: "
                f"available={len(examples)}, requested={target_n}. "
                f"Use --allow_smaller if you want to keep all available examples."
            )
        target_n = len(examples)

    by_source = defaultdict(list)
    for ex in examples:
        by_source[ex["source"]].append(ex)

    source_targets = allocate_by_source(
        examples=examples,
        target_n=target_n,
        source_allocation=source_allocation,
    )

    sampled = []
    for src, n_src in source_targets.items():
        pool = by_source[src]
        sampled.extend(rng.sample(pool, n_src))

    if len(sampled) != target_n:
        raise RuntimeError(
            f"Internal sampling error: sampled={len(sampled)}, target={target_n}"
        )

    return sampled


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    """Write a list of dictionaries to a JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_txt(path: Path, rows: List[Dict[str, Any]]) -> None:
    """Write one prompt per line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(row["query"] + "\n")


def save_stats(path: Path, rows: List[Dict[str, Any]], title: str) -> None:
    """Save summary statistics for auditing."""
    path.parent.mkdir(parents=True, exist_ok=True)

    group_counts = Counter(row["group"] for row in rows)
    source_counts = Counter(row["source"] for row in rows)
    source_group_counts = Counter((row["group"], row["source"]) for row in rows)

    lengths = np.array([row["n_tokens"] for row in rows], dtype=np.int64)

    stats = {
        "title": title,
        "total": len(rows),
        "group_counts": dict(group_counts),
        "source_counts": dict(source_counts),
        "source_group_counts": {
            f"{group} || {source}": count
            for (group, source), count in source_group_counts.items()
        },
        "token_length": {
            "min": int(lengths.min()) if len(lengths) else None,
            "p50": int(np.percentile(lengths, 50)) if len(lengths) else None,
            "p75": int(np.percentile(lengths, 75)) if len(lengths) else None,
            "p90": int(np.percentile(lengths, 90)) if len(lengths) else None,
            "p95": int(np.percentile(lengths, 95)) if len(lengths) else None,
            "p99": int(np.percentile(lengths, 99)) if len(lengths) else None,
            "max": int(lengths.max()) if len(lengths) else None,
            "mean": float(lengths.mean()) if len(lengths) else None,
        },
    }

    with path.open("w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)


def prepare_filtered_data(args) -> List[Dict[str, Any]]:
    """
    Download and filter the full dataset.

    Important:
    This function does NOT do any random sampling.
    It keeps all examples that pass English and length filtering.
    """
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer,
        local_files_only=args.local_files_only,
        trust_remote_code=True,
    )

    print("Loading Tulu3 SFT mixture from Hugging Face...")
    dataset = load_dataset(args.dataset_name, split=args.split)

    print(f"Loaded split: {args.split}")
    try:
        print(f"Raw dataset size: {len(dataset)}")
    except TypeError:
        print("Raw dataset size: unknown")

    filtered = []
    raw_total = 0
    no_user_prompt = 0
    non_english = 0
    too_long = 0
    empty_after_clean = 0

    for idx, entry in enumerate(tqdm(dataset, desc="Filtering full dataset")):
        raw_total += 1

        messages = entry.get("messages", [])
        query = get_first_user_prompt(messages)
        if not query:
            no_user_prompt += 1
            continue

        query = normalize_space(query)
        if not query:
            empty_after_clean += 1
            continue

        if not looks_english(query):
            non_english += 1
            continue

        n_tokens = compute_token_len(tokenizer, query)
        if n_tokens > args.max_query_len:
            too_long += 1
            continue

        source = entry.get("source", "unknown")
        group = source_to_group(source)

        filtered.append({
            "query": query,
            "source": str(source),
            "group": group,
            "source_idx": idx,
            "n_tokens": n_tokens,
        })

    print("\nFiltering summary")
    print(f"raw_total          = {raw_total}")
    print(f"kept               = {len(filtered)}")
    print(f"no_user_prompt     = {no_user_prompt}")
    print(f"empty_after_clean  = {empty_after_clean}")
    print(f"non_english        = {non_english}")
    print(f"too_long           = {too_long}")
    print(f"group_counts       = {dict(Counter(x['group'] for x in filtered))}")

    all_jsonl = Path(args.output_dir) / "tulu3_en_max512_with_source_all.jsonl"
    all_txt = Path(args.output_dir) / "tulu3_en_max512_all.txt"
    all_stats = Path(args.output_dir) / "tulu3_en_max512_all_stats.json"

    write_jsonl(all_jsonl, filtered)
    write_txt(all_txt, filtered)
    save_stats(all_stats, filtered, title="all_filtered_examples_before_sampling")

    print(f"\nSaved all filtered JSONL to: {all_jsonl}")
    print(f"Saved all filtered TXT to:   {all_txt}")
    print(f"Saved all filtered stats to: {all_stats}")

    return filtered


def load_filtered_jsonl(path: str) -> List[Dict[str, Any]]:
    """Load previously filtered JSONL data."""
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in tqdm(f, desc=f"Loading {path}"):
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def make_final_sample(rows: List[Dict[str, Any]], args) -> List[Dict[str, Any]]:
    """
    Make the final math/code/other stratified sample.

    Ratio:
    math  = 25%
    code  = 25%
    other = 50%

    The total number is controlled by --sample_total.
    """
    rng = random.Random(args.seed)

    group_ratios = {
        "math": args.math_ratio,
        "code": args.code_ratio,
        "other": args.other_ratio,
    }

    ratio_sum = sum(group_ratios.values())
    if abs(ratio_sum - 1.0) > 1e-8:
        raise ValueError(f"Ratios must sum to 1.0, got {ratio_sum}")

    group_targets = largest_remainder_allocation(args.sample_total, group_ratios)
    by_group = defaultdict(list)

    for row in rows:
        group = row.get("group")
        if group not in group_ratios:
            # Recompute group if an older filtered file does not have it.
            group = source_to_group(row.get("source", "unknown"))
            row["group"] = group
        by_group[group].append(row)

    print("\nFinal sampling plan")
    print(f"sample_total       = {args.sample_total}")
    print(f"group_targets      = {group_targets}")
    print(f"available_by_group = {dict((g, len(v)) for g, v in by_group.items())}")
    print(f"source_allocation  = {args.source_allocation}")

    sampled = []
    for group, target_n in group_targets.items():
        group_sample = stratified_sample_group(
            examples=by_group[group],
            target_n=target_n,
            rng=rng,
            source_allocation=args.source_allocation,
            allow_smaller=args.allow_smaller,
        )
        sampled.extend(group_sample)

    rng.shuffle(sampled)

    # Add sample index after shuffling.
    for i, row in enumerate(sampled):
        row["sample_idx"] = i

    return sampled


def parse_args():
    """Execute parse args.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    parser = argparse.ArgumentParser()

    # Dataset and tokenizer.
    parser.add_argument(
        "--dataset_name",
        default="allenai/tulu-3-sft-mixture",
        help="Hugging Face dataset name.",
    )
    parser.add_argument(
        "--split",
        default="train",
        help="Dataset split to load.",
    )
    parser.add_argument(
        "--tokenizer",
        default="Qwen/Qwen3-0.6B",
        help="Tokenizer path or Hugging Face tokenizer name.",
    )
    parser.add_argument(
        "--local_files_only",
        action="store_true",
        help="Use only local tokenizer files.",
    )

    # Filtering.
    parser.add_argument(
        "--max_query_len",
        type=int,
        default=512,
        help="Maximum allowed prompt length in tokenizer tokens.",
    )

    # Sampling.
    parser.add_argument(
        "--sample_total",
        type=int,
        default=100000,
        help="Total number of examples in the final stratified sample.",
    )
    parser.add_argument(
        "--math_ratio",
        type=float,
        default=0.25,
        help="Final sample ratio for math sources.",
    )
    parser.add_argument(
        "--code_ratio",
        type=float,
        default=0.25,
        help="Final sample ratio for code sources.",
    )
    parser.add_argument(
        "--other_ratio",
        type=float,
        default=0.50,
        help="Final sample ratio for all non-math/non-code sources.",
    )
    parser.add_argument(
        "--source_allocation",
        choices=["proportional", "equal"],
        default="proportional",
        help=(
            "How to allocate samples across sources within each group. "
            "'proportional' preserves the original source distribution; "
            "'equal' samples approximately equally from each source."
        ),
    )
    parser.add_argument(
        "--allow_smaller",
        action="store_true",
        help="Allow using fewer examples if a group has fewer samples than requested.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for sampling.",
    )

    # I/O.
    parser.add_argument(
        "--output_dir",
        default="data/tulu3_source_stratified",
        help="Output directory.",
    )
    parser.add_argument(
        "--filtered_jsonl",
        default=None,
        help=(
            "Optional path to a pre-filtered JSONL file. "
            "If provided, the script skips download/filtering and only samples."
        ),
    )
    parser.add_argument(
        "--skip_sampling",
        action="store_true",
        help="Only download/filter and save all eligible examples; do not sample.",
    )

    return parser.parse_args()


def main():
    """Execute main.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.filtered_jsonl:
        rows = load_filtered_jsonl(args.filtered_jsonl)
        print(f"Loaded pre-filtered rows: {len(rows)}")
    else:
        rows = prepare_filtered_data(args)

    if args.skip_sampling:
        print("\n--skip_sampling is set. Stop after saving all filtered examples.")
        return

    sampled = make_final_sample(rows, args)

    sample_tag = f"n{args.sample_total}_math25_code25_other50_seed{args.seed}"
    sample_jsonl = output_dir / f"tulu3_sample_{sample_tag}.jsonl"
    sample_txt = output_dir / f"tulu3_sample_{sample_tag}.txt"
    sample_stats = output_dir / f"tulu3_sample_{sample_tag}_stats.json"

    write_jsonl(sample_jsonl, sampled)
    write_txt(sample_txt, sampled)
    save_stats(sample_stats, sampled, title=f"final_stratified_sample_{sample_tag}")

    print("\nFinal sample saved")
    print(f"sample_jsonl = {sample_jsonl}")
    print(f"sample_txt   = {sample_txt}")
    print(f"sample_stats = {sample_stats}")
    print(f"sample_size  = {len(sampled)}")
    print(f"group_counts = {dict(Counter(x['group'] for x in sampled))}")


if __name__ == "__main__":
    main()
