#!/bin/bash
#SBATCH --job-name=evaluate_baselines
#SBATCH --gpus=1
#SBATCH --time=02:00:00
#SBATCH --mem=128G
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
BENCH_DATA="${BENCH_DATA:-$REPO_ROOT/bench_data}"
SCORER_BIN="$REPO_ROOT/hf_eval/run_scores.sh"

# 2. Generate benchmark predictions.
#echo ">>> Starting Inference with Baseline Model"
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3-0.6B}"
MODEL_NAME="$(basename "$MODEL_PATH")"
"$PYTHON_BIN" "$REPO_ROOT/archive/experiments/baselines/generate_baseline_predictions.py" \
  --model_path "$MODEL_PATH" \
  --bench_root "$BENCH_DATA" \
  --task all

# 3. Score generated predictions.
echo ">>> Starting Scoring..."
export PYTHON_BIN
export RUN_GSM8K=1
export RUN_HUMANEVAL=1
export RUN_IFEVAL=1
export GSM8K_PREDS="$BENCH_DATA/gsm8k/preds_$MODEL_NAME.jsonl"
export HUMANEVAL_SAMPLES="$BENCH_DATA/humaneval/samples_$MODEL_NAME.jsonl"
export IFEVAL_RESPONSES="$BENCH_DATA/ifeval/responses_$MODEL_NAME.jsonl"

# Make the scorer executable.
chmod +x "$SCORER_BIN"

# Run the evaluation script.
# The scorer resolves benchmark paths relative to BENCH_DATA.
bash "$SCORER_BIN"
