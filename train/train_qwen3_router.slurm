#!/bin/bash -l
#SBATCH --job-name=train_qwen06_8b
#SBATCH --nodes=2
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=24
#SBATCH --mem=240G
#SBATCH --time=7-00:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

WORKDIR="${WORKDIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
OUTPUT_DIR="${OUTPUT_DIR:-$WORKDIR/outputs/router}"

export TRAIN_SCRIPT=train/train_router.py
export MAX_NEW_TOKENS=512
export ENABLE_THINKING=0
export MAX_PIECE_TOKENS=5
export TRAIN_QUESTIONS_PATH=train/corpus/train_queries.txt
export SAVE_PT="$OUTPUT_DIR/router_checkpoint.pt"

export TOTAL_STEPS="${TOTAL_STEPS:-150}"
export W_LLM_USAGE=0.8
export W_SWITCH=0.0
export LR=1e-4
export ENTROPY_COEF=0.01
export PIPELINE_MICRO_N=64
export UPDATE_MICROS=8
export GROUP_SIZE=4
export SAVE_EVERY=10

cd "$WORKDIR"
bash train/launch_training.slurm
