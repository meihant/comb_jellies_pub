#!/bin/bash -l
#SBATCH --job-name=v2_grpo_06B8B_s5
#SBATCH --nodes=2
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=24
#SBATCH --mem=240G
#SBATCH --time=7-00:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

WORKDIR="${WORKDIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
OUTPUT_DIR="${OUTPUT_DIR:-$WORKDIR/outputs/router_v2}"

export TRAIN_SCRIPT=train/router_train_v2.py
export MAX_NEW_TOKENS=512
export MAX_PIECE_TOKENS=5
export TRAIN_QUESTIONS_PATH=train/corpus/train_queries.txt
export SAVE_PT="$OUTPUT_DIR/big_router_span_level_v2.pt"

export LAMBDA_LLM_COST=0.002
export COST_AGGREGATION_MODE=per_rollout
export TARGET_COST_QUALITY_GRAD_RATIO=0.5
export MODEL_ENTROPY_COEF=0.02
export LENGTH_ENTROPY_COEF=0.002
export GRPO_CLIP_EPS=0.2
export GRPO_EPOCHS=2
export LR=3e-5
export SEED=42

export PYTORCH_ALLOC_CONF=expandable_segments:True

cd "$WORKDIR"
bash train/run_train_v2.slurm
