#!/bin/bash
#SBATCH --job-name=run_full_eval
#SBATCH --gpus=1
#SBATCH --time=02:00:00
#SBATCH --mem=128G
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -e

# 1. Prepare the environment.
WORK="."
NEWENV="$WORK/envs/bench_eval_py311"
BENCH_DATA="$WORK/bench_data"
SCORER_BIN="$WORK/run_scores.sh" # Path to the scoring script.

# download code and data
#echo ">>> Starting download data"

# 2. Generate benchmark predictions.
#echo ">>> Starting Inference with Baseline Model"
MODEL_PATH=Qwen/Qwen3-0.6B
MODEL_NAME=$(basename "$MODEL_PATH")
echo $MODEL_NAME
$NEWENV/bin/python3 generate_preds_baseline.py --model_path $MODEL_PATH --task all 
#--max_new_tokens 16


# comb-jelly prediction generation see run_sanity_test_router.sh
#python3 generate_preds_ours.py \
#  --router_ckpt tulu_checkpoint/grpo_switch_policy_2600.pt \
#  --task gsm8k \
#  --bench_root bench_data \
#  --max_new_tokens 128

# 3. Score generated predictions.
echo ">>> Starting Scoring..."
export PYTHON_BIN="$NEWENV/bin/python3"
export RUN_GSM8K=1 
export RUN_HUMANEVAL=1 
export RUN_IFEVAL=1
export INSTALL_DEPS=0 # Set to 0 when dependencies are already installed.
export LOCAL_JUDGE_MODEL=google/gemma-3-27b-it
#Llama-3.3-70B-Instruct
#Qwen/Qwen3-8B 
export GSM8K_PREDS=bench_data/gsm8k/preds_$MODEL_NAME.jsonl 
export HUMANEVAL_SAMPLES=bench_data/humaneval/samples_$MODEL_NAME.jsonl 
export IFEVAL_RESPONSES=bench_data/ifeval/responses_$MODEL_NAME.jsonl 

#comb-jelly
#export GSM8K_PREDS=bench_data/gsm8k/preds.jsonl
#export HUMANEVAL_SAMPLES=bench_data/humaneval/samples.jsonl
#export IFEVAL_RESPONSES=bench_data/ifeval/responses.jsonl

# Make the scorer executable.
chmod +x "$SCORER_BIN"

# Run the evaluation script.
# The scorer resolves benchmark paths relative to BENCH_DATA.
bash "$SCORER_BIN" "$BENCH_DATA"
