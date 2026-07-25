#!/bin/bash -l
#SBATCH --job-name=router_eval_v2
#SBATCH --nodes=1
#SBATCH --gpus=4
#SBATCH --cpus-per-task=16
#SBATCH --mem=240G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

echo "Job $SLURM_JOB_ID started on $(hostname) at $(date)"
mkdir -p logs
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
# ============================================================
# Global controller
# ============================================================
# RUN_DOWNLOAD=1  -> run setup_bench.sh only; no vLLM server
# RUN_SANITY=1    -> start vLLM servers, then run sanity_test_router.py
# RUN_GENERATE=1  -> start vLLM servers, then run the V2 prediction script
# RUN_EVAL=1      -> run run_scores.sh only; no vLLM server needed
#
# TASKS choices:
#   gsm8k, humaneval, ifeval, alpacaeval, mmlu_pro, all
# Also supports comma-separated list:
#   TASKS=gsm8k,mmlu_pro
# ============================================================

export RUN_DOWNLOAD="${RUN_DOWNLOAD:-0}"
export RUN_SANITY="${RUN_SANITY:-0}"
export RUN_GENERATE="${RUN_GENERATE:-1}"
export RUN_EVAL="${RUN_EVAL:-1}"

export TASKS="${TASKS:-gsm8k,humaneval,ifeval,mmlu_pro}"
TASKS_CLEAN="${TASKS// /}"
TASKS_CLEAN="${TASKS_CLEAN//-/_}"

# Fail fast on typos such as gms8k.
IFS=',' read -ra _TASK_CHECK_ARRAY <<< "$TASKS_CLEAN"
for _t in "${_TASK_CHECK_ARRAY[@]}"; do
  _t="${_t// /}"
  [[ -z "$_t" ]] && continue
  case "$_t" in
    gsm8k|humaneval|ifeval|alpacaeval|mmlu_pro|all) ;;
    *)
      echo "ERROR: Unknown TASKS item: $_t"
      echo "Allowed: gsm8k, humaneval, ifeval, alpacaeval, mmlu_pro, all"
      exit 1
      ;;
  esac
done
unset _t _TASK_CHECK_ARRAY

# Generation / sanity settings
export GEN_SCRIPT="${GEN_SCRIPT:-generate_predictions.py}"
export FORCE_ACTION="${FORCE_ACTION:-router}"   # router / slm / llm
export ROUTER_CKPT="${ROUTER_CKPT:-model/qwen3-0.6b-to-8b-step150-v1/grpo_switch_len_policy_150.pt}"
export GEN_BATCH_SIZE="${GEN_BATCH_SIZE:-512}"
export GEN_MAX_INPUT_LENGTH="${GEN_MAX_INPUT_LENGTH:--1}"

# Span-level router options.
# MAX_PIECE_TOKENS must match the checkpoint length_head size.
# FORCE_PIECE_LEN=-1 means use the learned length_head.
# For pure SLM/LLM baselines, you may set FORCE_PIECE_LEN=5 to reduce HTTP calls.
export MAX_PIECE_TOKENS="${MAX_PIECE_TOKENS:-5}"
export FORCE_PIECE_LEN="${FORCE_PIECE_LEN:--1}"

#using different max_new_tokens for mmlu and others, others use GEN_MAX_NEW_TOKENS, mmlu use MMLU_PRO_MAX_NEW_TOKENS
export GEN_MAX_NEW_TOKENS="${GEN_MAX_NEW_TOKENS:-512}"
# Use a smaller generation budget for MMLU-Pro.
# direct_likelihood ignores this because it scores one label token.
# direct_generate usually only needs 8--32.
# think_generate may need 128--256.
export MMLU_PRO_MAX_NEW_TOKENS="${MMLU_PRO_MAX_NEW_TOKENS:-16}"

export VLLM_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-8192}"
export VLLM_MAX_NUM_SEQS="${VLLM_MAX_NUM_SEQS:-128}"
export VLLM_MAX_NUM_BATCHED_TOKENS="${VLLM_MAX_NUM_BATCHED_TOKENS:-8192}"

# Limit number of examples for debugging/sampling.
# Use GEN_LIMIT=-1 for full MMLU-Pro. 500 for first 500 examples
export GEN_LIMIT="${GEN_LIMIT:--1}"
export INNER_LOG_INTERVAL="${INNER_LOG_INTERVAL:-20}"

# MMLU-Pro evaluation mode:
#   direct_likelihood  -> no-think label likelihood
#   direct_generate    -> no-think short generation + final answer parsing
#   think_generate     -> think-mode generation + final answer parsing
export MMLU_PRO_EVAL_MODE="${MMLU_PRO_EVAL_MODE:-direct_generate}"
export MMLU_PRO_LABEL_TOP_LOGPROBS="${MMLU_PRO_LABEL_TOP_LOGPROBS:-20}"

# Single-node layout:
#   GPU 0: LLM server
#   GPU 1: SLM server
#   GPU 2: RM server, only if START_RM=1
#   GPU 3: sanity/generation client
#
# Inside CUDA_VISIBLE_DEVICES=3, only one GPU is visible as cuda:0.
# So for prediction/sanity, ROUTER_DEVICES should usually be empty or 0.
export PRED_ROUTER_DEVICES="${PRED_ROUTER_DEVICES:-}"

# Router settings used by the V2 prediction/training module.
export ROUTER_NUM_LAYERS="${ROUTER_NUM_LAYERS:--1}"
export ROUTER_PREFILL_MAX_LEN="${ROUTER_PREFILL_MAX_LEN:--1}"
export ROUTER_COMPACT_QUERY_TOKENS="${ROUTER_COMPACT_QUERY_TOKENS:--1}"
export ROUTER_COMPACT_ANSWER_TOKENS="${ROUTER_COMPACT_ANSWER_TOKENS:--1}"
export ROUTER_MAX_PROMPT_LEN="${ROUTER_MAX_PROMPT_LEN:--1}"

# Reward server is only needed for sanity check in this script.
# generate_preds_ours.py does not use RM.
if [[ -z "${START_RM:-}" ]]; then
  if [[ "$RUN_SANITY" == "1" ]]; then
    export START_RM=1
  else
    export START_RM=0
  fi
fi

echo "========== Pipeline config =========="
echo "RUN_DOWNLOAD=$RUN_DOWNLOAD"
echo "RUN_SANITY=$RUN_SANITY"
echo "RUN_GENERATE=$RUN_GENERATE"
echo "RUN_EVAL=$RUN_EVAL"
echo "TASKS=$TASKS_CLEAN"
echo "GEN_SCRIPT=$GEN_SCRIPT"
echo "FORCE_ACTION=$FORCE_ACTION"
echo "ROUTER_CKPT=$ROUTER_CKPT"
echo "GEN_BATCH_SIZE=$GEN_BATCH_SIZE"
echo "GEN_MAX_INPUT_LENGTH=$GEN_MAX_INPUT_LENGTH"
echo "MAX_PIECE_TOKENS=$MAX_PIECE_TOKENS"
echo "FORCE_PIECE_LEN=$FORCE_PIECE_LEN"
echo "GEN_MAX_NEW_TOKENS=$GEN_MAX_NEW_TOKENS"
echo "MMLU_PRO_MAX_NEW_TOKENS=$MMLU_PRO_MAX_NEW_TOKENS"
echo "GEN_LIMIT=$GEN_LIMIT"
echo "VLLM_MAX_MODEL_LEN=$VLLM_MAX_MODEL_LEN"
echo "VLLM_MAX_NUM_SEQS=$VLLM_MAX_NUM_SEQS"
echo "VLLM_MAX_NUM_BATCHED_TOKENS=$VLLM_MAX_NUM_BATCHED_TOKENS"
echo "INNER_LOG_INTERVAL=$INNER_LOG_INTERVAL"
echo "MMLU_PRO_EVAL_MODE=$MMLU_PRO_EVAL_MODE"
echo "MMLU_PRO_LABEL_TOP_LOGPROBS=$MMLU_PRO_LABEL_TOP_LOGPROBS"
echo "START_RM=$START_RM"
echo "PRED_ROUTER_DEVICES=$PRED_ROUTER_DEVICES"
echo "ROUTER_NUM_LAYERS=$ROUTER_NUM_LAYERS"
echo "ROUTER_PREFILL_MAX_LEN=$ROUTER_PREFILL_MAX_LEN"
echo "====================================="

# ============================================================
# Paths / container environment
# ============================================================

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
export NO_PROXY=localhost,127.0.0.1
export no_proxy=localhost,127.0.0.1

export IMG_VLLM="${IMG_VLLM:-vllm-openai.sif}"
export WORKDIR="${WORKDIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
BIND_ARGS=()
if [[ -n "${APPTAINER_BIND:-}" ]]; then
  BIND_ARGS+=(--bind "$APPTAINER_BIND")
fi

cd "$WORKDIR"

if [[ "$RUN_GENERATE" == "1" && ! -f "$GEN_SCRIPT" ]]; then
  echo "ERROR: GEN_SCRIPT not found: $WORKDIR/$GEN_SCRIPT"
  exit 1
fi

run_vllm () {
  apptainer exec --nv "${BIND_ARGS[@]}" "$IMG_VLLM" bash -lc "$*"
}

# ============================================================
# Models / ports
# ============================================================

export LLM_MODEL="${LLM_MODEL:-Qwen/Qwen3-8B}"
export SLM_MODEL="${SLM_MODEL:-Qwen/Qwen3-0.6B}"
export TOKENIZER_NAME="${TOKENIZER_NAME:-$LLM_MODEL}"
export RM_MODEL="${RM_MODEL:-Skywork/Skywork-Reward-V2-Qwen3-0.6B}"

echo "========== Model config =========="
echo "LLM_MODEL=$LLM_MODEL"
echo "SLM_MODEL=$SLM_MODEL"
echo "TOKENIZER_NAME=$TOKENIZER_NAME"
echo "RM_MODEL=$RM_MODEL"
echo "=================================="

export LLM_PORT="${LLM_PORT:-8001}"
export SLM_PORT="${SLM_PORT:-8002}"
export RM_PORT="${RM_PORT:-8003}"

export LLM_BASE_URL="http://127.0.0.1:${LLM_PORT}/v1/completions"
export SLM_BASE_URL="http://127.0.0.1:${SLM_PORT}/v1/completions"
export RM_BASE_URL="http://127.0.0.1:${RM_PORT}/score"

# ============================================================
# Process management
# ============================================================

PIDS=()
SERVICES_STARTED=0

cleanup () {
  echo "Cleaning up at $(date)"
  set +e
  for p in "${PIDS[@]:-}"; do
    kill "$p" 2>/dev/null || true
  done
  wait 2>/dev/null || true
}
trap cleanup EXIT


stop_services () {
  echo "Stopping background services at $(date)"
  set +e

  # 1. Gracefully stop recorded background jobs first.
  echo "[cleanup] Sending TERM to recorded PIDs: ${PIDS[*]:-none}"
  for p in "${PIDS[@]:-}"; do
    kill -TERM "$p" 2>/dev/null || true
  done

  sleep 10

  # 2. Force kill recorded jobs if still alive.
  echo "[cleanup] Sending KILL to recorded PIDs if still alive..."
  for p in "${PIDS[@]:-}"; do
    kill -KILL "$p" 2>/dev/null || true
  done

  wait 2>/dev/null || true

  # 3. Kill leftover vLLM / RM processes inside apptainer by command pattern.
  # This is needed because killing the outer apptainer process may not always
  # cleanly remove python3 -m vllm.entrypoints.openai.api_server children.
  echo "[cleanup] Killing possible leftover generation services..."

  pkill -TERM -u "$USER" -f "vllm.entrypoints.openai.api_server.*--port[[:space:]]*${LLM_PORT}" 2>/dev/null || true
  pkill -TERM -u "$USER" -f "vllm.entrypoints.openai.api_server.*--port[[:space:]]*${SLM_PORT}" 2>/dev/null || true
  pkill -TERM -u "$USER" -f "skywork_reward_hf_server.py.*--port[[:space:]]*${RM_PORT}" 2>/dev/null || true

  sleep 10

  pkill -KILL -u "$USER" -f "vllm.entrypoints.openai.api_server.*--port[[:space:]]*${LLM_PORT}" 2>/dev/null || true
  pkill -KILL -u "$USER" -f "vllm.entrypoints.openai.api_server.*--port[[:space:]]*${SLM_PORT}" 2>/dev/null || true
  pkill -KILL -u "$USER" -f "skywork_reward_hf_server.py.*--port[[:space:]]*${RM_PORT}" 2>/dev/null || true

  # 4. Extra safety: kill any process still listening on the three ports.
  # lsof may not exist on every node, so guard it.
  if command -v lsof >/dev/null 2>&1; then
    for port in "$LLM_PORT" "$SLM_PORT" "$RM_PORT"; do
      leftover_pids="$(lsof -ti tcp:${port} 2>/dev/null || true)"
      if [[ -n "$leftover_pids" ]]; then
        echo "[cleanup] Killing leftover process on port ${port}: ${leftover_pids}"
        kill -TERM $leftover_pids 2>/dev/null || true
        sleep 3
        kill -KILL $leftover_pids 2>/dev/null || true
      fi
    done
  fi

  # 5. Give CUDA a little time to release contexts.
  echo "[cleanup] GPU status after stopping generation services:"
  nvidia-smi || true

  PIDS=()
  SERVICES_STARTED=0

  sleep 20
  set -e
}



# ============================================================
# Task helpers
# ============================================================

need_task () {
  local t="$1"

  if [[ "$TASKS_CLEAN" == "all" ]]; then
    return 0
  fi

  if [[ ",$TASKS_CLEAN," == *",$t,"* ]]; then
    return 0
  fi

  return 1
}

benchmarks_for_setup () {
  if [[ "$TASKS_CLEAN" == "all" ]]; then
    echo "gsm8k,humaneval,ifeval,alpacaeval,mmlu_pro"
  else
    echo "$TASKS_CLEAN"
  fi
}

tasks_for_generation () {
  if [[ "$TASKS_CLEAN" == "all" ]]; then
    # Run tasks one by one so MMLU-Pro can use its own max_new_tokens.
    echo "gsm8k,humaneval,ifeval,alpacaeval,mmlu_pro"
  else
    echo "$TASKS_CLEAN"
  fi
}

flag_for_task () {
  local t="$1"

  if need_task "$t"; then
    echo 1
  else
    echo 0
  fi
}

# ============================================================
# Health checks
# ============================================================

wait_for_http_200 () {
  local url="$1"
  local name="$2"
  local log_file="$3"

  for i in $(seq 1 60); do
    if curl -sS -m 5 --noproxy "*" "$url" > /dev/null 2>&1; then
      echo "$name is UP: $url"
      return 0
    fi

    echo "Waiting for $name... ($i/60)"
    sleep 10

    if [[ -f "$log_file" ]]; then
      tail -n 5 "$log_file" || true
    fi
  done

  echo "ERROR: $name failed to start."
  echo "Last 100 lines of $log_file:"
  tail -n 100 "$log_file" || true
  return 1
}

wait_for_rm () {
  local url="$1"
  local log_file="$2"

  for i in $(seq 1 60); do
    if curl -sS -m 10 --noproxy "*" -X POST "$url" \
        -H "Content-Type: application/json" \
        -d '{"prompt": "ping", "answer": "pong"}' > /dev/null 2>&1; then
      echo "Reward server is UP: $url"
      return 0
    fi

    echo "Waiting for RM... ($i/60)"
    sleep 10

    if [[ -f "$log_file" ]]; then
      tail -n 5 "$log_file" || true
    fi
  done

  echo "ERROR: Reward server failed to start."
  echo "Last 100 lines of $log_file:"
  tail -n 100 "$log_file" || true
  return 1
}

# ============================================================
# Step 1: download/setup benchmark data
# No vLLM server needed.
# ============================================================

run_download_data () {
  echo ">>> Step 1: download/setup benchmark data"

  local BENCHMARKS
  BENCHMARKS="$(benchmarks_for_setup)"

  echo "BENCHMARKS=$BENCHMARKS"
  BENCHMARKS="$BENCHMARKS" bash setup_bench.sh bench_data
}

# ============================================================
# Start vLLM services
# Only called by sanity/generation.
# ============================================================

start_services () {
  if [[ "$SERVICES_STARTED" == "1" ]]; then
    echo "Services already started."
    return 0
  fi

  echo ">>> Starting vLLM services"

  echo "Serving LLM on GPU 0, port $LLM_PORT"
  CUDA_VISIBLE_DEVICES=0 run_vllm \
    "cd \"$WORKDIR\" && python3 -m vllm.entrypoints.openai.api_server \
      --model \"$LLM_MODEL\" \
      --tensor-parallel-size 1 \
      --dtype bfloat16 \
      --port \"$LLM_PORT\" \
      --host 0.0.0.0 \
      --max-model-len "$VLLM_MAX_MODEL_LEN" \
      --max-num-seqs "$VLLM_MAX_NUM_SEQS" \
      --max-num-batched-tokens "$VLLM_MAX_NUM_BATCHED_TOKENS" \
      --enable-prefix-caching \
      --disable-log-requests" \
    > "logs/llm_server_${SLURM_JOB_ID}.log" 2>&1 &
  PIDS+=("$!")

  echo "Serving SLM on GPU 1, port $SLM_PORT"
  CUDA_VISIBLE_DEVICES=1 run_vllm \
    "cd \"$WORKDIR\" && python3 -m vllm.entrypoints.openai.api_server \
      --model \"$SLM_MODEL\" \
      --tensor-parallel-size 1 \
      --dtype bfloat16 \
      --port \"$SLM_PORT\" \
      --host 0.0.0.0 \
      --max-model-len "$VLLM_MAX_MODEL_LEN" \
      --max-num-seqs "$VLLM_MAX_NUM_SEQS" \
      --max-num-batched-tokens "$VLLM_MAX_NUM_BATCHED_TOKENS" \
      --enable-prefix-caching \
      --disable-log-requests" \
    > "logs/slm_server_${SLURM_JOB_ID}.log" 2>&1 &
  PIDS+=("$!")

  if [[ "$START_RM" == "1" ]]; then
    echo "Serving RM on GPU 2, port $RM_PORT"
    CUDA_VISIBLE_DEVICES=2 run_vllm \
      "cd \"$WORKDIR\" && python3 skywork_reward_hf_server.py \
        --model \"$RM_MODEL\" \
        --port \"$RM_PORT\" \
        --host 0.0.0.0" \
      > "logs/skywork_rm_${SLURM_JOB_ID}.log" 2>&1 &
    PIDS+=("$!")
  else
    echo "START_RM=0, skip reward server."
  fi

  wait_for_http_200 \
    "http://127.0.0.1:${LLM_PORT}/v1/models" \
    "LLM server" \
    "logs/llm_server_${SLURM_JOB_ID}.log"

  wait_for_http_200 \
    "http://127.0.0.1:${SLM_PORT}/v1/models" \
    "SLM server" \
    "logs/slm_server_${SLURM_JOB_ID}.log"

  if [[ "$START_RM" == "1" ]]; then
    wait_for_rm \
      "http://127.0.0.1:${RM_PORT}/score" \
      "logs/skywork_rm_${SLURM_JOB_ID}.log"
  fi

  SERVICES_STARTED=1
  echo "All requested services are healthy."
}

# ============================================================
# Step 2a: sanity check
# Needs vLLM services.
# ============================================================

run_sanity_check () {
  echo ">>> Step 2a: run sanity check"

  export ROUTER_DEVICES="$PRED_ROUTER_DEVICES"

  CUDA_VISIBLE_DEVICES=3 run_vllm \
    "cd \"$WORKDIR\" && python3 sanity_test_router.py \
      --router_ckpt \"$ROUTER_CKPT\""
}

# ============================================================
# Step 2b: generate predictions
# Needs vLLM services.
# ============================================================
run_generate_one_task () {
  local task="$1"

  echo ">>> Generating task=$task"
  echo "GEN_SCRIPT=$GEN_SCRIPT"
  echo "FORCE_ACTION=$FORCE_ACTION"
  echo "ROUTER_CKPT=$ROUTER_CKPT"
  echo "GEN_LIMIT=$GEN_LIMIT"
  echo "MMLU_PRO_EVAL_MODE=$MMLU_PRO_EVAL_MODE"

  export ROUTER_DEVICES="$PRED_ROUTER_DEVICES"

  local TASK_MAX_NEW_TOKENS="$GEN_MAX_NEW_TOKENS"
  if [[ "$task" == "mmlu_pro" ]]; then
    TASK_MAX_NEW_TOKENS="$MMLU_PRO_MAX_NEW_TOKENS"
  fi

  echo "TASK_MAX_NEW_TOKENS=$TASK_MAX_NEW_TOKENS"
  echo "MAX_PIECE_TOKENS=$MAX_PIECE_TOKENS"
  echo "FORCE_PIECE_LEN=$FORCE_PIECE_LEN"

  local GEN_CMD
  GEN_CMD=$(cat <<EOF
cd "$WORKDIR" && python3 "$GEN_SCRIPT" \
  --router_ckpt "$ROUTER_CKPT" \
  --task "$task" \
  --batch_size "$GEN_BATCH_SIZE" \
  --max_input_length "$GEN_MAX_INPUT_LENGTH" \
  --max_new_tokens "$TASK_MAX_NEW_TOKENS" \
  --max_piece_tokens "$MAX_PIECE_TOKENS" \
  --force_piece_len "$FORCE_PIECE_LEN" \
  --limit "$GEN_LIMIT" \
  --inner_log_interval "$INNER_LOG_INTERVAL" \
  --force_action "$FORCE_ACTION" \
  --mmlu_pro_eval_mode "$MMLU_PRO_EVAL_MODE" \
  --mmlu_pro_label_top_logprobs "$MMLU_PRO_LABEL_TOP_LOGPROBS"
EOF
)

  echo "Generation command:"
  echo "$GEN_CMD"

  CUDA_VISIBLE_DEVICES=3 run_vllm "$GEN_CMD"
}


run_generate_predictions () {
  echo ">>> Step 2b: generate predictions"

  local gen_tasks
  gen_tasks="$(tasks_for_generation)"

  IFS=',' read -ra TASK_ARRAY <<< "$gen_tasks"

  for t in "${TASK_ARRAY[@]}"; do
    t="${t// /}"
    t="${t//-/_}"

    if [[ -z "$t" ]]; then
      continue
    fi

    case "$t" in
      gsm8k|humaneval|ifeval|alpacaeval|mmlu_pro)
        run_generate_one_task "$t"
        ;;
      *)
        echo "ERROR: Unknown generation task: $t"
        echo "Allowed: gsm8k, humaneval, ifeval, alpacaeval, mmlu_pro, all"
        exit 1
        ;;
    esac
  done
}

# ============================================================
# Step 3: evaluation
# Does NOT need vLLM services.
# ============================================================

run_evaluation_score () {
  echo ">>> Step 3: run evaluation score"

  local WORK="$WORKDIR"
  local NEWENV="$WORK/envs/bench_eval_py311"
  local BENCH_DATA="$WORK/bench_data"
  local SCORER_BIN="$WORK/run_scores.sh"

  export PYTHON_BIN="$NEWENV/bin/python3"

  export RUN_GSM8K
  export RUN_HUMANEVAL
  export RUN_IFEVAL
  export RUN_ALPACAEVAL
  export RUN_MMLU_PRO

  RUN_GSM8K="$(flag_for_task gsm8k)"
  RUN_HUMANEVAL="$(flag_for_task humaneval)"
  RUN_IFEVAL="$(flag_for_task ifeval)"
  RUN_ALPACAEVAL="$(flag_for_task alpacaeval)"
  RUN_MMLU_PRO="$(flag_for_task mmlu_pro)"

  export RUN_GSM8K RUN_HUMANEVAL RUN_IFEVAL RUN_ALPACAEVAL RUN_MMLU_PRO

  export INSTALL_DEPS="${INSTALL_DEPS:-0}"

  export GSM8K_PREDS="${GSM8K_PREDS:-bench_data/gsm8k/preds.jsonl}"
  export HUMANEVAL_SAMPLES="${HUMANEVAL_SAMPLES:-bench_data/humaneval/samples.jsonl}"
  export IFEVAL_RESPONSES="${IFEVAL_RESPONSES:-bench_data/ifeval/responses.jsonl}"
  export ALPACAEVAL_OUTPUTS="${ALPACAEVAL_OUTPUTS:-bench_data/alpacaeval/model_outputs_ours.json}"
  export MMLU_PRO_PREDS="${MMLU_PRO_PREDS:-bench_data/mmlu_pro/preds.jsonl}"

  # Only set up AlpacaEval local judge when AlpacaEval is actually requested.
  if [[ "$RUN_ALPACAEVAL" == "1" ]]; then
    #export ALPACAEVAL_OUTPUTS="${ALPACAEVAL_OUTPUTS:-bench_data/alpacaeval/model_outputs.json}"
    # This job requests 240G RAM; default judge batch is still conservative.
    #export LOCAL_JUDGE_MODEL="${LOCAL_JUDGE_MODEL:-meta-llama/Llama-3.1-70B-Instruct}"
    #export ALPACA_JUDGE_BATCH_SIZE="${ALPACA_JUDGE_BATCH_SIZE:-4}"
    #export ALPACA_MAX_NEW_TOKENS="${ALPACA_MAX_NEW_TOKENS:-8}"
    export ALPACA_REFERENCE_OUTPUTS="${ALPACA_REFERENCE_OUTPUTS:-bench_data/alpacaeval/model_outputs_llm.json}"
    #export ALPACA_REFERENCE_OUTPUTS="${ALPACA_REFERENCE_OUTPUTS:-bench_data/alpacaeval/llama31_8b_instruct_outputs.json}"
    #export ALPACA_LOCAL_JUDGE_SCRIPT="${ALPACA_LOCAL_JUDGE_SCRIPT:-./alpaca_local_judge.py}"

    export LOCAL_JUDGE_MODEL="${LOCAL_JUDGE_MODEL:-google/gemma-3-27b-it}"
    export ALPACA_JUDGE_BATCH_SIZE="${ALPACA_JUDGE_BATCH_SIZE:-32}"
    export ALPACA_MAX_NEW_TOKENS="${ALPACA_MAX_NEW_TOKENS:-8}"
    #export ALPACA_REFERENCE_OUTPUTS="${ALPACA_REFERENCE_OUTPUTS:-bench_data/alpacaeval/deepseek_v4_flash_outputs.json}"
    export ALPACA_LOCAL_JUDGE_SCRIPT="${ALPACA_LOCAL_JUDGE_SCRIPT:-./alpaca_local_judge.py}"
  else
    echo "AlpacaEval disabled; skip local judge model setup."
  fi


  echo "========== Eval flags =========="
  echo "RUN_GSM8K=$RUN_GSM8K"
  echo "RUN_HUMANEVAL=$RUN_HUMANEVAL"
  echo "RUN_IFEVAL=$RUN_IFEVAL"
  echo "RUN_ALPACAEVAL=$RUN_ALPACAEVAL"
  echo "RUN_MMLU_PRO=$RUN_MMLU_PRO"
  if [[ "$RUN_ALPACAEVAL" == "1" ]]; then
    echo "ALPACA_JUDGE_BATCH_SIZE=$ALPACA_JUDGE_BATCH_SIZE"
    echo "ALPACA_MAX_NEW_TOKENS=$ALPACA_MAX_NEW_TOKENS"
    echo "LOCAL_JUDGE_MODEL=$LOCAL_JUDGE_MODEL"
    echo "ALPACA_REFERENCE_OUTPUTS=$ALPACA_REFERENCE_OUTPUTS"
  else
    echo "AlpacaEval judge: disabled"
  fi 
  echo "================================"

  chmod +x "$SCORER_BIN"

  # If MMLU-Pro is generated with GEN_LIMIT>0, evaluate only the generated subset.
  # Otherwise the default scorer uses the full 12032-example denominator and
  # incorrectly treats ungenerated examples as missing.
  if [[ "$RUN_MMLU_PRO" == "1" && "${GEN_LIMIT:- -1}" != "-1" && "${GEN_LIMIT:-0}" != "0" ]]; then
    echo "MMLU-Pro sample evaluation enabled: GEN_LIMIT=$GEN_LIMIT"
    echo "Use score_mmlu_pro_subset.py so total = number of predictions."

    # If other tasks are requested together with MMLU-Pro, score them first
    # with MMLU-Pro temporarily disabled.
    if [[ "$RUN_GSM8K" == "1" || "$RUN_HUMANEVAL" == "1" || "$RUN_IFEVAL" == "1" || "$RUN_ALPACAEVAL" == "1" ]]; then
      OLD_RUN_MMLU_PRO="$RUN_MMLU_PRO"
      export RUN_MMLU_PRO=0
      bash "$SCORER_BIN" "$BENCH_DATA"
      export RUN_MMLU_PRO="$OLD_RUN_MMLU_PRO"
    else
      echo "Only MMLU-Pro requested; skip full run_scores.sh."
    fi

    "$PYTHON_BIN" score_mmlu_pro_subset.py \
      --preds "$MMLU_PRO_PREDS" \
      --bench_root "$BENCH_DATA/mmlu_pro" \
      --max_new_tokens "$MMLU_PRO_MAX_NEW_TOKENS" \
      --save "$BENCH_DATA/results/mmlu_pro_sample_eval.json"
  else
    bash "$SCORER_BIN" "$BENCH_DATA"
  fi
}

# ============================================================
# Main controller
# ============================================================

main () {
  # Step 1: download/setup data. No vLLM.
  if [[ "$RUN_DOWNLOAD" == "1" ]]; then
    run_download_data
  else
    echo ">>> Step 1: skip download/setup data"
  fi

  # Start vLLM only for sanity/generation.
  NEED_VLLM=0

  if [[ "$RUN_SANITY" == "1" ]]; then
    NEED_VLLM=1
  fi

  if [[ "$RUN_GENERATE" == "1" ]]; then
    NEED_VLLM=1
  fi

  if [[ "$NEED_VLLM" == "1" ]]; then
    start_services
  else
    echo ">>> No sanity/generation requested; skip vLLM servers."
  fi

  # Step 2a: sanity check.
  if [[ "$RUN_SANITY" == "1" ]]; then
    run_sanity_check
  else
    echo ">>> Step 2a: skip sanity check"
  fi

  # Step 2b: prediction generation.
  if [[ "$RUN_GENERATE" == "1" ]]; then
    run_generate_predictions
  else
    echo ">>> Step 2b: skip prediction generation"
  fi

  # Step 3: evaluation. No vLLM needed.
  # If vLLM was started, stop it first to free GPU/CPU memory for scorers/judges.
  if [[ "$RUN_EVAL" == "1" ]]; then
    if [[ "$SERVICES_STARTED" == "1" ]]; then
      echo ">>> Stop vLLM servers before evaluation."
      stop_services
    fi

    run_evaluation_score
  else
    echo ">>> Step 3: skip evaluation"
  fi

  echo "Job finished at $(date)"
}

main "$@"
