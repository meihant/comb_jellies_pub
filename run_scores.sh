#!/usr/bin/env bash
set -euo pipefail

# Score the three benchmarks retained in the public release.
BENCH_DATA="${BENCH_DATA:-bench_data}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
RESULTS_DIR="${RESULTS_DIR:-$BENCH_DATA/results}"
mkdir -p "$RESULTS_DIR"

if [[ "${RUN_GSM8K:-0}" == "1" ]]; then
  "$PYTHON_BIN" "$BENCH_DATA/gsm8k/eval.py" \
    "${GSM8K_PREDS:-$BENCH_DATA/gsm8k/preds.jsonl}" \
    "$BENCH_DATA/gsm8k/gold.jsonl" | tee "$RESULTS_DIR/gsm8k.json"
fi

if [[ "${RUN_HUMANEVAL:-0}" == "1" ]]; then
  (
    cd "$BENCH_DATA/humaneval/code/human-eval"
    "$PYTHON_BIN" -m human_eval.evaluate_functional_correctness \
      "../../${HUMANEVAL_SAMPLES##*/}"
  ) | tee "$RESULTS_DIR/humaneval.txt"
fi

if [[ "${RUN_IFEVAL:-0}" == "1" ]]; then
  (
    cd "$BENCH_DATA/ifeval/code/google-research"
    "$PYTHON_BIN" -m instruction_following_eval.evaluation_main \
      --input_data=instruction_following_eval/data/input_data.jsonl \
      --input_response_data="../../../${IFEVAL_RESPONSES##*/}" \
      --output_dir=../../../out
  ) | tee "$RESULTS_DIR/ifeval.txt"
fi
