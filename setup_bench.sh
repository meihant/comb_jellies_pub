#!/usr/bin/env bash
set -euo pipefail

# Prepare only the benchmarks retained in this release.
BENCH_DATA="${1:-bench_data}"
BENCHMARKS="${BENCHMARKS:-gsm8k,humaneval,ifeval}"
mkdir -p "$BENCH_DATA"

use_benchmark() {
  local name="$1"
  [[ ",${BENCHMARKS// /}," == *",$name,"* ]] || [[ "$BENCHMARKS" == "all" ]]
}

if use_benchmark gsm8k; then
  python3 - "$BENCH_DATA" <<'PY'
import json
import sys
from pathlib import Path
from datasets import load_dataset

root = Path(sys.argv[1]) / "gsm8k"
root.mkdir(parents=True, exist_ok=True)
rows = load_dataset("openai/gsm8k", "main", split="test")
with (root / "prompts.jsonl").open("w", encoding="utf-8") as prompts, \
     (root / "gold.jsonl").open("w", encoding="utf-8") as gold:
    for index, row in enumerate(rows):
        item_id = f"gsm8k-{index:05d}"
        prompts.write(json.dumps({"id": item_id, "prompt": row["question"]}) + "\n")
        gold.write(json.dumps({"id": item_id, "answer": row["answer"]}) + "\n")
PY
fi

if use_benchmark humaneval; then
  python3 - "$BENCH_DATA" <<'PY'
import gzip
import json
import sys
from pathlib import Path
from urllib.request import urlretrieve

root = Path(sys.argv[1]) / "humaneval"
root.mkdir(parents=True, exist_ok=True)
archive = root / "HumanEval.jsonl.gz"
urlretrieve(
    "https://github.com/openai/human-eval/raw/master/data/HumanEval.jsonl.gz",
    archive,
)
with gzip.open(str(archive), "rt", encoding="utf-8") as source, \
     (root / "prompts.jsonl").open("w", encoding="utf-8") as target:
    for line in source:
        row = json.loads(line)
        target.write(json.dumps({"id": row["task_id"], "prompt": row["prompt"]}) + "\n")
PY
fi

if use_benchmark ifeval; then
  python3 - "$BENCH_DATA" <<'PY'
import json
import sys
from pathlib import Path
from urllib.request import urlretrieve

root = Path(sys.argv[1]) / "ifeval"
root.mkdir(parents=True, exist_ok=True)
source = root / "input_data.jsonl"
urlretrieve(
    "https://raw.githubusercontent.com/google-research/google-research/master/"
    "instruction_following_eval/data/input_data.jsonl",
    source,
)
with source.open(encoding="utf-8") as rows, \
     (root / "prompts.jsonl").open("w", encoding="utf-8") as target:
    for index, line in enumerate(rows):
        row = json.loads(line)
        target.write(json.dumps({"id": row.get("key", index), "prompt": row["prompt"]}) + "\n")
PY
fi

echo "Prepared benchmarks: $BENCHMARKS"
