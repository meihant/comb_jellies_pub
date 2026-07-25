#!/bin/bash -l
#SBATCH --job-name=cj_transfer_v1_150
#SBATCH --nodes=1
#SBATCH --gpus=4
#SBATCH --cpus-per-task=16
#SBATCH --mem=240G
#SBATCH --time=3-00:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err
#SBATCH --array=0-1

set -euo pipefail

# Zero-shot router transfer: the router was trained with Qwen3-0.6B--8B,
# and is evaluated unchanged after replacing only the target LLM.
WORKDIR=.
CKPT=$WORKDIR/model/qwen3-0.6b-to-8b-step150-v1/grpo_switch_len_policy_150.pt
SLM=Qwen/Qwen3-0.6B

case "${SLURM_ARRAY_TASK_ID}" in
  0)
    TAG=qwen06_qwen14B_transfer_v1_step150
    LLM=Qwen/Qwen3-14B
    LLM_TP=1
    ;;
  1)
    TAG=qwen06_qwen32B_transfer_v1_step150
    LLM=Qwen/Qwen3-32B
    LLM_TP=2
    # vLLM 0.12.0's TP=2 TRITON_ATTN path crashes on GH200 with an illegal
    # memory access. Use the stable FlashAttention eager path for this model.
    GEN_BATCH_SIZE=128
    VLLM_MAX_NUM_SEQS=64
    VLLM_ATTENTION_BACKEND=FLASH_ATTN
    VLLM_ENFORCE_EAGER=1
    ;;
  *)
    echo "Unexpected array index: ${SLURM_ARRAY_TASK_ID}" >&2
    exit 2
    ;;
esac

export WORKDIR
export SINGLE_COMBO_SPEC="${TAG}|$WORKDIR/model/qwen3-0.6b-to-8b-step150-v1|${SLM}|${LLM}|${LLM_TP}|1"
export CKPT_MODE=path
export CKPT_PATH="$CKPT"
export OUT_ROOT="${OUT_ROOT:-$WORKDIR/transfer_eval_v1_step150/${TAG}}"
export TASKS="${TASKS:-gsm8k,humaneval,ifeval}"
export RUN_BASELINES=1
export RUN_DOWNLOAD=0
export RUN_GENERATE=1
export RUN_EVAL=1
export GEN_BATCH_SIZE="${GEN_BATCH_SIZE:-512}"
export GEN_MAX_NEW_TOKENS=512
export MAX_PIECE_TOKENS=5
export VLLM_MAX_NUM_BATCHED_TOKENS=8192
export VLLM_MAX_NUM_SEQS="${VLLM_MAX_NUM_SEQS:-128}"
export VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-TRITON_ATTN}"
export VLLM_ENFORCE_EAGER="${VLLM_ENFORCE_EAGER:-0}"

cd "$WORKDIR"
bash experiments/zero-shot-transferability/run_transfer_evaluation.slurm
