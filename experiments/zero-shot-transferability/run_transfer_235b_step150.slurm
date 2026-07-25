#!/bin/bash -l
#SBATCH --job-name=cj_transfer_235b
#SBATCH --nodes=1
#SBATCH --gpus=4
#SBATCH --cpus-per-task=32
#SBATCH --mem=480G
#SBATCH --time=3-00:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

WORKDIR=.
CKPT=$WORKDIR/model/qwen3-0.6b-to-8b-step150-v1/grpo_switch_len_policy_150.pt
SLM=Qwen/Qwen3-0.6B
LLM=Qwen/Qwen3-235B-A22B
TAG=qwen06_qwen235B_transfer_v1_step150

export WORKDIR
export SINGLE_COMBO_SPEC="${TAG}|$WORKDIR/model/qwen3-0.6b-to-8b-step150-v1|${SLM}|${LLM}|2|1"
export CKPT_MODE=path
export CKPT_PATH="$CKPT"
export OUT_ROOT="${OUT_ROOT:-$WORKDIR/transfer_eval_step150_235b_three_tasks_20260724}"
export TASKS="${TASKS:-gsm8k,humaneval,ifeval}"
export RUN_BASELINES=1
export RUN_DOWNLOAD=0
export RUN_GENERATE=1
export RUN_EVAL=1

# The node uses Exclusive Process compute mode, so the SLM cannot share a GPU
# with an LLM tensor-parallel worker. Keep the LLM on GPUs 0--1, offload most
# of each BF16 shard to host memory, and serve the 0.6B SLM on GPU 2.
export VLLM_LLM_EXTRA_ARGS="--cpu-offload-gb 150 --gpu-memory-utilization 0.75"
export VLLM_SLM_EXTRA_ARGS="--gpu-memory-utilization 0.80"
export GEN_BATCH_SIZE=32
export GEN_MAX_NEW_TOKENS=512
export MAX_PIECE_TOKENS=5
export VLLM_MAX_NUM_BATCHED_TOKENS=4096
export VLLM_MAX_NUM_SEQS=16
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
export VLLM_ENFORCE_EAGER=1

cd "$WORKDIR"
bash experiments/zero-shot-transferability/run_transfer_evaluation.slurm
