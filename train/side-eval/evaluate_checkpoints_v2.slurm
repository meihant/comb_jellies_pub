#!/bin/bash -l
#SBATCH --job-name=eval_span_v2_ckpts
#SBATCH --nodes=1
#SBATCH --gpus=4
#SBATCH --cpus-per-task=16
#SBATCH --mem=240G
#SBATCH --time=3-00:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

# ============================================================
# This script evaluates all router checkpoints for each model combo,
# then evaluates pure SLM and pure LLM baselines once per combo.
#
# Output tables:
#   $OUT_ROOT/summary_index.tsv
#   $OUT_ROOT/summary_wide.tsv
#   $OUT_ROOT/<combo_tag>/summary_wide.tsv
#
# Wide table format:
#   checkpoint_name  metric  gsm8k  humaneval  ifeval  mmlu_pro
# where metric is one of:
#   score, llm_ratio, switch_ratio, avg_req_span
# ============================================================

echo "Job $SLURM_JOB_ID started on $(hostname) at $(date)"
mkdir -p logs
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

# ============================================================
# Global controller / task config, mostly aligned with
# run_ours_full_eval_span_level.slurm
# ============================================================

export RUN_DOWNLOAD="${RUN_DOWNLOAD:-0}"
export RUN_GENERATE="${RUN_GENERATE:-1}"
export RUN_EVAL="${RUN_EVAL:-1}"

export TASKS="${TASKS:-gsm8k,humaneval,ifeval,mmlu_pro}"
#gsm8k,humaneval,ifeval,mmlu_pro
TASKS_CLEAN="${TASKS// /}"
TASKS_CLEAN="${TASKS_CLEAN//-/_}"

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

# ============================================================
# Paths / container environment
# ============================================================

export WORKDIR="${WORKDIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
export IMG_VLLM="${IMG_VLLM:-vllm-openai.sif}"
BIND_ARGS=()
if [[ -n "${APPTAINER_BIND:-}" ]]; then
  BIND_ARGS+=(--bind "$APPTAINER_BIND")
fi

cd "$WORKDIR"
mkdir -p logs

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
export NO_PROXY=localhost,127.0.0.1
export no_proxy=localhost,127.0.0.1

run_vllm () {
  apptainer exec --nv "${BIND_ARGS[@]}" "$IMG_VLLM" bash -lc "$*"
}

# ============================================================
# Model-combo config
# Format:
#   combo_tag|ckpt_dir|slm_model|llm_model|llm_tp|slm_tp
# ============================================================

COMBOS=(
  "qwen06_qwen8B_v2|model/qwen3-0.6b-to-8b-step150-v1|Qwen/Qwen3-0.6B|Qwen/Qwen3-8B|1|1"
  #"qwen06_qwen8B|tulu_checkpoint_span_len_qwen0.6_8B_0.1_0.0|Qwen/Qwen3-0.6B|Qwen/Qwen3-8B|1|1"
  #"qwen06_qwen8B|tulu_checkpoint_incremental_qwen0.6_8B_0.2_0.0|Qwen/Qwen3-0.6B|Qwen/Qwen3-8B|1|1"
  #"qwen06_qwen8B|tulu_checkpoint_incremental_qwen0.6_8B_0.4_0|Qwen/Qwen3-0.6B|Qwen/Qwen3-8B|1|1"
  #"qwen06_qwen8B|tulu_checkpoint_incremental_qwen0.6_8B_0.6_0|Qwen/Qwen3-0.6B|Qwen/Qwen3-8B|1|1"
  #"qwen06_qwen8B|tulu_checkpoint_incremental_qwen0.6_8B_0.8_0|Qwen/Qwen3-0.6B|Qwen/Qwen3-8B|1|1"
  #"qwen06_qwen8B|tulu_checkpoint_span_len_qwen0.6_8B_0.1_0.0|Qwen/Qwen3-0.6B|Qwen/Qwen3-8B|1|1"
  #"qwen06_qwen14B|tulu_checkpoint_incremental_14B|Qwen/Qwen3-0.6B|Qwen/Qwen3-14B|1|1"
  #"qwen06_qwen32B|tulu_checkpoint_incremental_32B|Qwen/Qwen3-0.6B|Qwen/Qwen3-32B|2|1"
  #"gemma1B_gemma12B|tulu_checkpoint_incremental_gemma1_12B|google/gemma-3-1b-it|google/gemma-3-12b-it|1|1"
  #"gemma1B_gemma4B|tulu_checkpoint_incremental_gemma1_4B|google/gemma-3-1b-it|google/gemma-3-4b-it|1|1"
)

# Optional one-off override without editing the COMBOS table. Format is the
# same six-field string used above:
#   combo_tag|ckpt_dir|slm_model|llm_model|llm_tp|slm_tp
if [[ -n "${SINGLE_COMBO_SPEC:-}" ]]; then
  COMBOS=("$SINGLE_COMBO_SPEC")
fi

# ============================================================
# Ports / endpoints
# ============================================================

export LLM_PORT="${LLM_PORT:-8001}"
export SLM_PORT="${SLM_PORT:-8002}"
export RM_PORT="${RM_PORT:-8003}"

export LLM_BASE_URL="http://127.0.0.1:${LLM_PORT}/v1/completions"
export SLM_BASE_URL="http://127.0.0.1:${SLM_PORT}/v1/completions"
export RM_BASE_URL="http://127.0.0.1:${RM_PORT}/score"

# ============================================================
# Generation settings, aligned with run_ours_full_eval_span_level.slurm
# ============================================================

export GEN_SCRIPT="${GEN_SCRIPT:-train/side-eval/generate_predictions_v2.py}"
export GEN_BATCH_SIZE="${GEN_BATCH_SIZE:-512}"
export GEN_MAX_INPUT_LENGTH="${GEN_MAX_INPUT_LENGTH:--1}"

export MAX_PIECE_TOKENS="${MAX_PIECE_TOKENS:-5}"
export FORCE_PIECE_LEN="${FORCE_PIECE_LEN:--1}"
# For pure SLM/LLM baselines, fixed chunks are usually faster and safer.
export BASELINE_FORCE_PIECE_LEN="${BASELINE_FORCE_PIECE_LEN:-$MAX_PIECE_TOKENS}"
export RUN_BASELINES="${RUN_BASELINES:-0}"

export GEN_MAX_NEW_TOKENS="${GEN_MAX_NEW_TOKENS:-512}"
export MMLU_PRO_MAX_NEW_TOKENS="${MMLU_PRO_MAX_NEW_TOKENS:-16}"
export GEN_LIMIT="${GEN_LIMIT:--1}"
export INNER_LOG_INTERVAL="${INNER_LOG_INTERVAL:-20}"

export MMLU_PRO_EVAL_MODE="${MMLU_PRO_EVAL_MODE:-direct_generate}"
export MMLU_PRO_LABEL_TOP_LOGPROBS="${MMLU_PRO_LABEL_TOP_LOGPROBS:-20}"

export VLLM_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-8192}"
export VLLM_MAX_NUM_SEQS="${VLLM_MAX_NUM_SEQS:-128}"
export VLLM_MAX_NUM_BATCHED_TOKENS="${VLLM_MAX_NUM_BATCHED_TOKENS:-8192}"
# Hopper/ARM nodes can fail in the FlashAttention TMA kernel at runtime.
export VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-TRITON_ATTN}"
# Disable CUDA Graphs when an attention backend is unstable with dynamic
# per-router batches. This is slower, but useful as a compatibility fallback.
export VLLM_ENFORCE_EAGER="${VLLM_ENFORCE_EAGER:-0}"
VLLM_EAGER_FLAG=""
if [[ "$VLLM_ENFORCE_EAGER" == "1" ]]; then
  VLLM_EAGER_FLAG="--enforce-eager"
fi

# Router generation runs on GPU 3. Inside CUDA_VISIBLE_DEVICES=3,
# only one GPU is visible as cuda:0, so this should usually be empty or 0.
export PRED_ROUTER_DEVICES="${PRED_ROUTER_DEVICES:-}"

# Router settings used by the V2 prediction/training module.
export ROUTER_NUM_LAYERS="${ROUTER_NUM_LAYERS:--1}"
export ROUTER_PREFILL_MAX_LEN="${ROUTER_PREFILL_MAX_LEN:--1}"
export ROUTER_COMPACT_QUERY_TOKENS="${ROUTER_COMPACT_QUERY_TOKENS:--1}"
export ROUTER_COMPACT_ANSWER_TOKENS="${ROUTER_COMPACT_ANSWER_TOKENS:--1}"
export ROUTER_MAX_PROMPT_LEN="${ROUTER_MAX_PROMPT_LEN:--1}"

# Checkpoint selection:
#   all     -> evaluate every *.pt checkpoint in the combo directory
#   latest  -> evaluate only the newest numbered checkpoint, falling back to mtime
#   path    -> evaluate only CKPT_PATH
export CKPT_MODE="${CKPT_MODE:-all}"
export CKPT_PATH="${CKPT_PATH:-}"

# ============================================================
# Evaluation settings
# ============================================================

export BENCH_DATA="$WORKDIR/bench_data"
export PYTHON_BIN="${PYTHON_BIN:-$WORKDIR/envs/bench_eval_py311/bin/python3}"
export INSTALL_DEPS="${INSTALL_DEPS:-0}"

export GSM8K_PREDS="${GSM8K_PREDS:-bench_data/gsm8k/preds.jsonl}"
export HUMANEVAL_SAMPLES="${HUMANEVAL_SAMPLES:-bench_data/humaneval/samples.jsonl}"
export IFEVAL_RESPONSES="${IFEVAL_RESPONSES:-bench_data/ifeval/responses.jsonl}"
export ALPACAEVAL_OUTPUTS="${ALPACAEVAL_OUTPUTS:-bench_data/alpacaeval/model_outputs_ours.json}"
export MMLU_PRO_PREDS="${MMLU_PRO_PREDS:-bench_data/mmlu_pro/preds.jsonl}"

# ============================================================
# Output
# ============================================================

OUT_ROOT="${OUT_ROOT:-all_combo_eval_results}"
mkdir -p "$OUT_ROOT"

INDEX_TSV="$OUT_ROOT/summary_index.tsv"
GLOBAL_WIDE_TSV="$OUT_ROOT/summary_wide.tsv"

echo -e "combo_tag\tmode\tcheckpoint_name\tckpt_path\tslm_model\tllm_model\tresult_dir" > "$INDEX_TSV"
echo -e "combo_tag\tcheckpoint_name\tmetric\tgsm8k\thumaneval\tifeval\talpacaeval\tmmlu_pro" > "$GLOBAL_WIDE_TSV"

# ============================================================
# Task helpers
# ============================================================

need_task () {
  local t="$1"
  if [[ "$TASKS_CLEAN" == "all" ]]; then
    return 0
  fi
  [[ ",$TASKS_CLEAN," == *",$t,"* ]]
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
# Process management
# ============================================================

PIDS=()

kill_port_if_busy () {
  local port="$1"

  if command -v fuser >/dev/null 2>&1; then
    fuser -k "${port}/tcp" 2>/dev/null || true
  fi

  if command -v lsof >/dev/null 2>&1; then
    local pids
    pids="$(lsof -ti tcp:"$port" 2>/dev/null || true)"
    if [[ -n "$pids" ]]; then
      echo "Killing pids on port $port: $pids"
      kill -TERM $pids 2>/dev/null || true
      sleep 3
      kill -KILL $pids 2>/dev/null || true
    fi
  fi
}

wait_port_free () {
  local port="$1"
  for i in $(seq 1 30); do
    if curl -sS -m 2 --noproxy "*" "http://127.0.0.1:${port}/v1/models" >/dev/null 2>&1; then
      echo "Port $port still has an HTTP service, wait... ($i/30)"
      kill_port_if_busy "$port"
      sleep 2
    else
      echo "Port $port is free."
      return 0
    fi
  done
  echo "WARNING: port $port may still be busy."
  return 0
}

cleanup () {
  echo "Cleaning up at $(date)"
  set +e
  for p in "${PIDS[@]:-}"; do
    kill -TERM "$p" 2>/dev/null || true
  done
  sleep 5
  for p in "${PIDS[@]:-}"; do
    kill -KILL "$p" 2>/dev/null || true
  done
  wait 2>/dev/null || true
  kill_port_if_busy "$LLM_PORT"
  kill_port_if_busy "$SLM_PORT"
}
trap cleanup EXIT

stop_services () {
  echo ">>> Stopping current services"
  set +e

  for p in "${PIDS[@]:-}"; do
    kill -TERM "$p" 2>/dev/null || true
  done
  sleep 10
  for p in "${PIDS[@]:-}"; do
    kill -KILL "$p" 2>/dev/null || true
  done
  wait 2>/dev/null || true

  pkill -TERM -u "$USER" -f "vllm.entrypoints.openai.api_server.*--port[[:space:]]*${LLM_PORT}" 2>/dev/null || true
  pkill -TERM -u "$USER" -f "vllm.entrypoints.openai.api_server.*--port[[:space:]]*${SLM_PORT}" 2>/dev/null || true
  sleep 5
  pkill -KILL -u "$USER" -f "vllm.entrypoints.openai.api_server.*--port[[:space:]]*${LLM_PORT}" 2>/dev/null || true
  pkill -KILL -u "$USER" -f "vllm.entrypoints.openai.api_server.*--port[[:space:]]*${SLM_PORT}" 2>/dev/null || true

  kill_port_if_busy "$LLM_PORT"
  kill_port_if_busy "$SLM_PORT"
  wait_port_free "$LLM_PORT"
  wait_port_free "$SLM_PORT"

  echo "[cleanup] GPU status after stopping services:"
  nvidia-smi || true

  PIDS=()
  set -e
  sleep 10
}

# ============================================================
# Health checks
# ============================================================

wait_for_http_200 () {
  local url="$1"
  local name="$2"
  local log_file="$3"

  for i in $(seq 1 90); do
    if curl -sS -m 5 --noproxy "*" "$url" > /dev/null 2>&1; then
      echo "$name is UP: $url"
      return 0
    fi

    echo "Waiting for $name... ($i/90)"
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

check_served_model () {
  local url="$1"
  local expected_model="$2"
  local name="$3"
  local log_file="$4"

  echo ">>> Checking served model for $name"
  echo "expected_model=$expected_model"

  local body
  body="$(curl -sS -m 10 --noproxy "*" "$url" || true)"
  echo "$body"

  if echo "$body" | grep -F "$expected_model" >/dev/null 2>&1; then
    echo "$name served model OK: $expected_model"
    return 0
  fi

  echo "ERROR: $name is reachable, but it is not serving the expected model."
  echo "Expected model: $expected_model"
  echo "Response body:"
  echo "$body"
  echo "Last 100 lines of $log_file:"
  tail -n 100 "$log_file" || true
  return 1
}

validate_model_dir () {
  local model_path="$1"
  local role="$2"
  if [[ ! -f "$model_path/config.json" ]]; then
    echo "ERROR: $role model path does not contain config.json:"
    echo "$model_path"
    exit 1
  fi
  echo "$role model path OK: $model_path"
}

start_services_for_combo () {
  local combo_tag="$1"
  local slm_model="$2"
  local llm_model="$3"
  local llm_tp="$4"
  local slm_tp="$5"

  export SLM_MODEL="$slm_model"
  export LLM_MODEL="$llm_model"

  validate_model_dir "$SLM_MODEL" "SLM"
  validate_model_dir "$LLM_MODEL" "LLM"

  # Keep client-side model names identical to the served names.
  export SLM_MODEL_NAME="$SLM_MODEL"
  export LLM_MODEL_NAME="$LLM_MODEL"
  export TOKENIZER_NAME="${TOKENIZER_NAME_OVERRIDE:-$LLM_MODEL}"

  local llm_log="logs/llm_server_${combo_tag}_${SLURM_JOB_ID}.log"
  local slm_log="logs/slm_server_${combo_tag}_${SLURM_JOB_ID}.log"

  echo
  echo ">>> Starting vLLM services for combo=$combo_tag"
  echo "SLM_MODEL=$SLM_MODEL"
  echo "LLM_MODEL=$LLM_MODEL"
  echo "LLM_TP=$llm_tp"
  echo "SLM_TP=$slm_tp"

  local llm_cuda
  local slm_cuda
  if [[ "$llm_tp" == "1" ]]; then
    llm_cuda="0"
    slm_cuda="1"
  elif [[ "$llm_tp" == "2" ]]; then
    llm_cuda="0,1"
    slm_cuda="2"
  else
    echo "ERROR: unsupported llm_tp=$llm_tp. Use 1 or 2."
    exit 1
  fi

  echo "Serving LLM on GPU(s) $llm_cuda, port $LLM_PORT"
  CUDA_VISIBLE_DEVICES="$llm_cuda" run_vllm \
    "cd \"$WORKDIR\" && python3 -m vllm.entrypoints.openai.api_server \
      --model \"$LLM_MODEL\" \
      --tensor-parallel-size \"$llm_tp\" \
      --dtype bfloat16 \
      --port \"$LLM_PORT\" \
      --host 0.0.0.0 \
      --max-model-len \"$VLLM_MAX_MODEL_LEN\" \
      --max-num-seqs \"$VLLM_MAX_NUM_SEQS\" \
      --max-num-batched-tokens \"$VLLM_MAX_NUM_BATCHED_TOKENS\" \
      --served-model-name \"$LLM_MODEL\" \
      --enable-prefix-caching \
      --disable-custom-all-reduce \
      $VLLM_EAGER_FLAG \
      --disable-log-requests" \
    > "$llm_log" 2>&1 &
  PIDS+=("$!")

  echo "Serving SLM on GPU(s) $slm_cuda, port $SLM_PORT"
  CUDA_VISIBLE_DEVICES="$slm_cuda" run_vllm \
    "cd \"$WORKDIR\" && python3 -m vllm.entrypoints.openai.api_server \
      --model \"$SLM_MODEL\" \
      --tensor-parallel-size \"$slm_tp\" \
      --dtype bfloat16 \
      --port \"$SLM_PORT\" \
      --host 0.0.0.0 \
      --max-model-len \"$VLLM_MAX_MODEL_LEN\" \
      --max-num-seqs \"$VLLM_MAX_NUM_SEQS\" \
      --max-num-batched-tokens \"$VLLM_MAX_NUM_BATCHED_TOKENS\" \
      --served-model-name \"$SLM_MODEL\" \
      --enable-prefix-caching \
      $VLLM_EAGER_FLAG \
      --disable-log-requests" \
    > "$slm_log" 2>&1 &
  PIDS+=("$!")

  wait_for_http_200 "http://127.0.0.1:${LLM_PORT}/v1/models" "LLM server" "$llm_log"
  wait_for_http_200 "http://127.0.0.1:${SLM_PORT}/v1/models" "SLM server" "$slm_log"

  check_served_model "http://127.0.0.1:${LLM_PORT}/v1/models" "$LLM_MODEL" "LLM server" "$llm_log"
  check_served_model "http://127.0.0.1:${SLM_PORT}/v1/models" "$SLM_MODEL" "SLM server" "$slm_log"

  echo "All vLLM services are healthy for combo=$combo_tag."
}

# ============================================================
# Checkpoint helpers
# ============================================================

make_tag () {
  local x="$1"
  echo "$x" \
    | sed 's#^\./##' \
    | sed 's#/#__#g' \
    | sed 's#\.pt$##' \
    | sed 's#[^A-Za-z0-9._-]#_#g'
}

checkpoint_display_name () {
  local ckpt="$1"
  basename "$ckpt" .pt
}

find_ckpts_in_dir () {
  local ckpt_dir="$1"
  if [[ ! -d "$ckpt_dir" ]]; then
    echo "[warn] checkpoint dir not found: $ckpt_dir" >&2
    return 0
  fi
  # Evaluate numbered training checkpoints only. This excludes the unnumbered
  # final alias such as grpo_switch_len_policy.pt, avoiding duplicate evals.
  # Follow symlinks so a lightweight evaluation set can reference selected
  # checkpoints without copying multi-hundred-MB files.
  find -L "$ckpt_dir" -maxdepth 1 -type f -name "*.pt" \
    | awk '/_[0-9]+\.pt$/ {print}' \
    | sort -V
}

select_ckpts_for_eval () {
  local ckpt_dir="$1"
  case "$CKPT_MODE" in
    all)
      find_ckpts_in_dir "$ckpt_dir"
      ;;
    latest)
      find_ckpts_in_dir "$ckpt_dir" \
        | awk '
            {
              path=$0
              base=path
              sub(/^.*\//, "", base)
              step=-1
              if (base ~ /_[0-9]+\.pt$/) {
                tmp=base
                sub(/^.*_/, "", tmp)
                sub(/\.pt$/, "", tmp)
                step=tmp+0
              }
              print step "\t" path
            }
          ' \
        | sort -k1,1n -k2,2V \
        | tail -n 1 \
        | cut -f2-
      ;;
    path)
      if [[ -z "$CKPT_PATH" ]]; then
        echo "ERROR: CKPT_MODE=path requires CKPT_PATH" >&2
        exit 1
      fi
      if [[ ! -f "$CKPT_PATH" ]]; then
        echo "ERROR: CKPT_PATH not found: $CKPT_PATH" >&2
        exit 1
      fi
      echo "$CKPT_PATH"
      ;;
    *)
      echo "ERROR: unknown CKPT_MODE=$CKPT_MODE; expected all/latest/path" >&2
      exit 1
      ;;
  esac
}

# ============================================================
# Step 1: download/setup benchmark data
# ============================================================

run_download_data () {
  echo ">>> Step 1: download/setup benchmark data"
  local BENCHMARKS
  BENCHMARKS="$(benchmarks_for_setup)"
  echo "BENCHMARKS=$BENCHMARKS"
  BENCHMARKS="$BENCHMARKS" bash setup_bench.sh bench_data
}

# ============================================================
# Generation
# ============================================================

run_generate_one_task () {
  local task="$1"
  local ckpt="$2"
  local force_action="$3"      # router / slm / llm
  local force_piece_len="$4"   # -1 for learned length head, or fixed span length

  echo
  echo ">>> Generating task=$task"
  echo "checkpoint=$ckpt"
  echo "force_action=$force_action"
  echo "force_piece_len=$force_piece_len"
  echo "GEN_LIMIT=$GEN_LIMIT"
  echo "MMLU_PRO_EVAL_MODE=$MMLU_PRO_EVAL_MODE"

  export ROUTER_DEVICES="$PRED_ROUTER_DEVICES"

  local TASK_MAX_NEW_TOKENS="$GEN_MAX_NEW_TOKENS"
  if [[ "$task" == "mmlu_pro" ]]; then
    TASK_MAX_NEW_TOKENS="$MMLU_PRO_MAX_NEW_TOKENS"
  fi

  local GEN_CMD
  GEN_CMD=$(cat <<EOC
cd "$WORKDIR" && python3 "$GEN_SCRIPT" \
  --router_ckpt "$ckpt" \
  --task "$task" \
  --batch_size "$GEN_BATCH_SIZE" \
  --max_input_length "$GEN_MAX_INPUT_LENGTH" \
  --max_new_tokens "$TASK_MAX_NEW_TOKENS" \
  --max_piece_tokens "$MAX_PIECE_TOKENS" \
  --force_piece_len "$force_piece_len" \
  --limit "$GEN_LIMIT" \
  --inner_log_interval "$INNER_LOG_INTERVAL" \
  --force_action "$force_action" \
  --mmlu_pro_eval_mode "$MMLU_PRO_EVAL_MODE" \
  --mmlu_pro_label_top_logprobs "$MMLU_PRO_LABEL_TOP_LOGPROBS"
EOC
)

  echo "Generation command:"
  echo "$GEN_CMD"

  CUDA_VISIBLE_DEVICES=3 run_vllm "$GEN_CMD"
}

run_generate_all_tasks () {
  local ckpt="$1"
  local force_action="$2"
  local force_piece_len="$3"

  if [[ "$RUN_GENERATE" != "1" ]]; then
    echo ">>> RUN_GENERATE=0, skip generation."
    return 0
  fi

  local gen_tasks
  gen_tasks="$(tasks_for_generation)"
  IFS=',' read -ra TASK_ARRAY <<< "$gen_tasks"

  for t in "${TASK_ARRAY[@]}"; do
    t="${t// /}"
    t="${t//-/_}"
    [[ -z "$t" ]] && continue
    case "$t" in
      gsm8k|humaneval|ifeval|alpacaeval|mmlu_pro)
        run_generate_one_task "$t" "$ckpt" "$force_action" "$force_piece_len"
        ;;
      *)
        echo "ERROR: Unknown generation task: $t"
        exit 1
        ;;
    esac
  done
}

# ============================================================
# Evaluation, copied from the run_ours_full_eval_span_level logic
# ============================================================

run_evaluation_score () {
  if [[ "$RUN_EVAL" != "1" ]]; then
    echo ">>> RUN_EVAL=0, skip evaluation."
    return 0
  fi

  echo
  echo ">>> Running evaluation"

  local WORK="$WORKDIR"
  local BENCH_DATA_LOCAL="$WORK/bench_data"
  local SCORER_BIN="$WORK/run_scores.sh"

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

  if [[ "$RUN_ALPACAEVAL" == "1" ]]; then
    export ALPACA_REFERENCE_OUTPUTS="${ALPACA_REFERENCE_OUTPUTS:-bench_data/alpacaeval/model_outputs_llm.json}"
    export LOCAL_JUDGE_MODEL="${LOCAL_JUDGE_MODEL:-google/gemma-3-27b-it}"
    export ALPACA_JUDGE_BATCH_SIZE="${ALPACA_JUDGE_BATCH_SIZE:-32}"
    export ALPACA_MAX_NEW_TOKENS="${ALPACA_MAX_NEW_TOKENS:-8}"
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
  echo "================================"

  chmod +x "$SCORER_BIN"

  if [[ "$RUN_MMLU_PRO" == "1" && "${GEN_LIMIT:- -1}" != "-1" && "${GEN_LIMIT:-0}" != "0" ]]; then
    echo "MMLU-Pro sample evaluation enabled: GEN_LIMIT=$GEN_LIMIT"

    if [[ "$RUN_GSM8K" == "1" || "$RUN_HUMANEVAL" == "1" || "$RUN_IFEVAL" == "1" || "$RUN_ALPACAEVAL" == "1" ]]; then
      OLD_RUN_MMLU_PRO="$RUN_MMLU_PRO"
      export RUN_MMLU_PRO=0
      bash "$SCORER_BIN" "$BENCH_DATA_LOCAL"
      export RUN_MMLU_PRO="$OLD_RUN_MMLU_PRO"
    else
      echo "Only MMLU-Pro requested; skip full run_scores.sh."
    fi

    "$PYTHON_BIN" score_mmlu_pro_subset.py \
      --preds "$MMLU_PRO_PREDS" \
      --bench_root "$BENCH_DATA_LOCAL/mmlu_pro" \
      --max_new_tokens "$MMLU_PRO_MAX_NEW_TOKENS" \
      --save "$BENCH_DATA_LOCAL/results/mmlu_pro_sample_eval.json"
  else
    bash "$SCORER_BIN" "$BENCH_DATA_LOCAL"
  fi
}

# ============================================================
# Save raw outputs and append wide summary rows
# ============================================================

copy_if_exists () {
  local src="$1"
  local dst="$2"
  if [[ -f "$src" ]]; then
    cp "$src" "$dst"
  fi
}

append_wide_rows () {
  local combo_tag="$1"
  local checkpoint_name="$2"
  local out_dir="$3"
  local combo_wide_tsv="$4"

  "$PYTHON_BIN" - \
    "$combo_tag" \
    "$checkpoint_name" \
    "$out_dir" \
    "$TASKS_CLEAN" \
    "$combo_wide_tsv" \
    "$GLOBAL_WIDE_TSV" <<'PY'
import json
import math
import os
import re
import sys
from pathlib import Path

combo_tag, checkpoint_name, out_dir, tasks_clean, combo_wide_tsv, global_wide_tsv = sys.argv[1:7]
out_dir = Path(out_dir)

if tasks_clean == "all":
    tasks = ["gsm8k", "humaneval", "ifeval", "alpacaeval", "mmlu_pro"]
else:
    tasks = [t.strip().replace("-", "_") for t in tasks_clean.split(",") if t.strip()]

all_tasks = ["gsm8k", "humaneval", "ifeval", "alpacaeval", "mmlu_pro"]
# Keep a stable column schema. Empty cells mean task not run / metric not found.
columns = all_tasks

score_key_priority = {
    "gsm8k": [
        "exact_match", "accuracy", "acc", "score", "correct", "pass_rate"
    ],
    "humaneval": [
        "pass@1", "pass_at_1", "pass_1", "accuracy", "acc", "score"
    ],
    "ifeval": [
        "prompt_level_strict_acc", "prompt_strict_acc", "strict_acc",
        "instruction_level_strict_acc", "inst_level_strict_acc",
        "loose_acc", "accuracy", "acc", "score"
    ],
    "alpacaeval": [
        "win_rate", "length_controlled_winrate", "lc_win_rate", "score"
    ],
    "mmlu_pro": [
        "accuracy", "acc", "exact_match", "score", "correct_ratio"
    ],
}

pred_files = {
    "gsm8k": out_dir / "preds" / "gsm8k_preds.jsonl",
    "humaneval": out_dir / "preds" / "humaneval_samples.jsonl",
    "ifeval": out_dir / "preds" / "ifeval_responses.jsonl",
    "alpacaeval": out_dir / "preds" / "alpacaeval_outputs.json",
    "mmlu_pro": out_dir / "preds" / "mmlu_pro_preds.jsonl",
}

num_re = re.compile(r"^-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?$")

def to_float(x):
    if isinstance(x, bool):
        return float(x)
    if isinstance(x, (int, float)) and math.isfinite(float(x)):
        return float(x)
    if isinstance(x, str):
        s = x.strip().rstrip("%")
        if num_re.match(s):
            val = float(s)
            if x.strip().endswith("%"):
                val /= 100.0
            return val
    return None

def iter_json_files(root):
    if not root.exists():
        return []
    return sorted([p for p in root.rglob("*.json") if p.is_file()])

def flatten_json(obj, prefix=""):
    items = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            items.extend(flatten_json(v, key))
    elif isinstance(obj, list):
        # Do not flatten huge lists of per-example predictions for score extraction.
        if len(obj) <= 20:
            for i, v in enumerate(obj):
                key = f"{prefix}.{i}" if prefix else str(i)
                items.extend(flatten_json(v, key))
    else:
        items.append((prefix, obj))
    return items

def load_json(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None

def extract_score(task):
    results_root = out_dir / "results"
    files = [p for p in iter_json_files(results_root) if task in p.name.lower() or task in str(p.parent).lower()]
    if not files and task == "mmlu_pro":
        files = [p for p in iter_json_files(results_root) if "mmlu" in p.name.lower() or "mmlu" in str(p.parent).lower()]
    if not files:
        return ""

    candidates = []
    for p in files:
        obj = load_json(p)
        if obj is None:
            continue
        for key, value in flatten_json(obj):
            val = to_float(value)
            if val is None:
                continue
            k = key.lower().replace("-", "_").replace(" ", "_")
            candidates.append((p, k, val))

    if not candidates:
        return ""

    prefs = score_key_priority.get(task, ["score", "accuracy", "acc"])
    for pref in prefs:
        pref_norm = pref.lower().replace("-", "_").replace(" ", "_")
        exact = [c for c in candidates if c[1].split(".")[-1] == pref_norm]
        if exact:
            return fmt(exact[0][2])
        contains = [c for c in candidates if pref_norm in c[1]]
        if contains:
            return fmt(contains[0][2])

    # Conservative fallback: first numeric result from the most relevant result file.
    return fmt(candidates[0][2])

def read_records(path):
    if not path.exists():
        return []
    records = []
    try:
        if path.suffix == ".jsonl":
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        records.append(json.loads(line))
                    except Exception:
                        pass
        else:
            obj = load_json(path)
            if isinstance(obj, list):
                records = [x for x in obj if isinstance(x, dict)]
            elif isinstance(obj, dict):
                # Common AlpacaEval style: either a list under a key or one dict.
                for v in obj.values():
                    if isinstance(v, list) and v and isinstance(v[0], dict):
                        records.extend(v)
                if not records:
                    records = [obj]
    except Exception:
        return []
    return records

def get_by_path(obj, path):
    cur = obj
    for part in path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return None
    return cur

def find_first_value(obj, names):
    if not isinstance(obj, dict):
        return None
    stack = [obj]
    wanted = {n.lower() for n in names}
    while stack:
        cur = stack.pop()
        if isinstance(cur, dict):
            for k, v in cur.items():
                kl = str(k).lower()
                if kl in wanted:
                    return v
                if isinstance(v, (dict, list)):
                    stack.append(v)
        elif isinstance(cur, list):
            for v in cur:
                if isinstance(v, (dict, list)):
                    stack.append(v)
    return None

def collect_numeric(records, names):
    vals = []
    for r in records:
        v = find_first_value(r, names)
        val = to_float(v)
        if val is not None:
            vals.append(val)
    return vals

def collect_list_values(records, names):
    vals = []
    for r in records:
        v = find_first_value(r, names)
        if isinstance(v, list):
            vals.extend(v)
    return vals

def mean(xs):
    xs = [x for x in xs if isinstance(x, (int, float)) and math.isfinite(float(x))]
    if not xs:
        return None
    return sum(map(float, xs)) / len(xs)

def actions_to_metrics(actions):
    if not isinstance(actions, list) or not actions:
        return None, None
    norm = []
    for a in actions:
        if isinstance(a, str):
            al = a.lower()
            if "llm" in al:
                norm.append("llm")
            elif "slm" in al or "small" in al:
                norm.append("slm")
        elif isinstance(a, (int, float)):
            norm.append("llm" if int(a) == 1 else "slm")
    if not norm:
        return None, None
    llm_ratio = sum(1 for a in norm if a == "llm") / len(norm)
    if len(norm) <= 1:
        switch_ratio = 0.0
    else:
        switch_ratio = sum(1 for a, b in zip(norm, norm[1:]) if a != b) / (len(norm) - 1)
    return llm_ratio, switch_ratio

def extract_pred_metrics(task):
    path = pred_files.get(task)
    if path is None:
        return {"llm_ratio": "", "switch_ratio": "", "avg_req_span": ""}
    records = read_records(path)
    if not records:
        # Deterministic defaults for pure baselines if the generator does not write routing stats.
        if checkpoint_name == "SLM":
            return {"llm_ratio": "0", "switch_ratio": "0", "avg_req_span": ""}
        if checkpoint_name == "LLM":
            return {"llm_ratio": "1", "switch_ratio": "0", "avg_req_span": ""}
        return {"llm_ratio": "", "switch_ratio": "", "avg_req_span": ""}

    llm_vals = collect_numeric(records, [
        "llm_ratio", "avg_llm_ratio", "llm_usage_ratio", "llm_token_ratio",
        "large_model_ratio", "llm_frac", "llm_fraction"
    ])
    switch_vals = collect_numeric(records, [
        "switch_ratio", "avg_switch_ratio", "switch_rate", "switch_frac", "switch_fraction"
    ])
    span_vals = collect_numeric(records, [
        "avg_req_span", "avg_request_span", "request_span", "req_span",
        "avg_span", "avg_piece_len", "mean_piece_len", "piece_len_mean"
    ])

    # Fallback: compute from token counters if available.
    if not llm_vals:
        ratios = []
        for r in records:
          llm_tok = to_float(find_first_value(r, ["llm_tokens", "num_llm_tokens", "n_llm_tokens", "large_tokens"]))
          slm_tok = to_float(find_first_value(r, ["slm_tokens", "num_slm_tokens", "n_slm_tokens", "small_tokens"]))
          total_tok = to_float(find_first_value(r, ["total_tokens", "num_total_tokens", "generated_tokens", "num_generated_tokens"]))
          if llm_tok is not None:
              denom = total_tok if total_tok not in (None, 0) else ((llm_tok or 0) + (slm_tok or 0))
              if denom and denom > 0:
                  ratios.append(llm_tok / denom)
        llm_vals = ratios

    # Fallback: compute from action traces if available.
    action_lists = collect_list_values(records, ["actions", "route_actions", "model_actions", "selected_models", "model_choices"])
    if action_lists and not isinstance(action_lists[0], list):
        # collect_list_values flattened list values across examples; not useful here.
        action_lists = []
    if not action_lists:
        for r in records:
            v = find_first_value(r, ["actions", "route_actions", "model_actions", "selected_models", "model_choices"])
            if isinstance(v, list):
                action_lists.append(v)
    if action_lists:
        llm_from_actions = []
        switch_from_actions = []
        for acts in action_lists:
            lr, sr = actions_to_metrics(acts)
            if lr is not None:
                llm_from_actions.append(lr)
            if sr is not None:
                switch_from_actions.append(sr)
        if not llm_vals:
            llm_vals = llm_from_actions
        if not switch_vals:
            switch_vals = switch_from_actions

    # Fallback: avg_req_span from span lists.
    if not span_vals:
        per_ex = []
        for r in records:
            spans = find_first_value(r, ["req_spans", "request_spans", "span_lens", "piece_lens", "requested_spans"])
            if isinstance(spans, list):
                nums = [to_float(x) for x in spans]
                nums = [x for x in nums if x is not None]
                m = mean(nums)
                if m is not None:
                    per_ex.append(m)
        span_vals = per_ex

    llm_m = mean(llm_vals)
    sw_m = mean(switch_vals)
    sp_m = mean(span_vals)

    # Deterministic pure baseline defaults.
    if llm_m is None and checkpoint_name == "SLM":
        llm_m = 0.0
    if llm_m is None and checkpoint_name == "LLM":
        llm_m = 1.0
    if sw_m is None and checkpoint_name in {"SLM", "LLM"}:
        sw_m = 0.0

    return {
        "llm_ratio": fmt(llm_m) if llm_m is not None else "",
        "switch_ratio": fmt(sw_m) if sw_m is not None else "",
        "avg_req_span": fmt(sp_m) if sp_m is not None else "",
    }

def fmt(x):
    if x is None:
        return ""
    try:
        x = float(x)
    except Exception:
        return ""
    if not math.isfinite(x):
        return ""
    return f"{x:.6g}"

score_by_task = {t: extract_score(t) if t in tasks else "" for t in columns}
pred_by_task = {t: extract_pred_metrics(t) if t in tasks else {"llm_ratio":"", "switch_ratio":"", "avg_req_span":""} for t in columns}

rows = []
rows.append([checkpoint_name, "score"] + [score_by_task[t] for t in columns])
for metric in ["llm_ratio", "switch_ratio", "avg_req_span"]:
    rows.append([checkpoint_name, metric] + [pred_by_task[t][metric] for t in columns])

with open(combo_wide_tsv, "a", encoding="utf-8") as f:
    for r in rows:
        f.write("\t".join(r) + "\n")

with open(global_wide_tsv, "a", encoding="utf-8") as f:
    for r in rows:
        f.write("\t".join([combo_tag] + r) + "\n")
PY
}

save_outputs () {
  local combo_tag="$1"
  local mode="$2"
  local ckpt="$3"
  local checkpoint_name="$4"
  local tag="$5"
  local slm_model="$6"
  local llm_model="$7"
  local combo_wide_tsv="$8"

  local out_dir="$OUT_ROOT/${combo_tag}/${tag}"
  mkdir -p "$out_dir"

  echo ">>> Saving outputs to $out_dir"

  if [[ -d "$BENCH_DATA/results" ]]; then
    rm -rf "$out_dir/results"
    cp -a "$BENCH_DATA/results" "$out_dir/"
  fi

  mkdir -p "$out_dir/preds"
  copy_if_exists "$GSM8K_PREDS" "$out_dir/preds/gsm8k_preds.jsonl"
  copy_if_exists "$HUMANEVAL_SAMPLES" "$out_dir/preds/humaneval_samples.jsonl"
  copy_if_exists "$IFEVAL_RESPONSES" "$out_dir/preds/ifeval_responses.jsonl"
  copy_if_exists "$ALPACAEVAL_OUTPUTS" "$out_dir/preds/alpacaeval_outputs.json"
  copy_if_exists "$MMLU_PRO_PREDS" "$out_dir/preds/mmlu_pro_preds.jsonl"

  {
    echo "combo_tag=$combo_tag"
    echo "mode=$mode"
    echo "checkpoint_name=$checkpoint_name"
    echo "ckpt=$ckpt"
    echo "slm_model=$slm_model"
    echo "llm_model=$llm_model"
    echo "GEN_BATCH_SIZE=$GEN_BATCH_SIZE"
    echo "GEN_MAX_INPUT_LENGTH=$GEN_MAX_INPUT_LENGTH"
    echo "GEN_MAX_NEW_TOKENS=$GEN_MAX_NEW_TOKENS"
    echo "MMLU_PRO_MAX_NEW_TOKENS=$MMLU_PRO_MAX_NEW_TOKENS"
    echo "GEN_SCRIPT=$GEN_SCRIPT"
    echo "MAX_PIECE_TOKENS=$MAX_PIECE_TOKENS"
    echo "FORCE_PIECE_LEN=$FORCE_PIECE_LEN"
    echo "BASELINE_FORCE_PIECE_LEN=$BASELINE_FORCE_PIECE_LEN"
    echo "GEN_LIMIT=$GEN_LIMIT"
    echo "MMLU_PRO_EVAL_MODE=$MMLU_PRO_EVAL_MODE"
    echo "TASKS=$TASKS_CLEAN"
  } > "$out_dir/metadata.env"

  echo -e "${combo_tag}\t${mode}\t${checkpoint_name}\t${ckpt}\t${slm_model}\t${llm_model}\t${out_dir}" >> "$INDEX_TSV"
  append_wide_rows "$combo_tag" "$checkpoint_name" "$out_dir" "$combo_wide_tsv"

  echo
  echo "========== Completed checkpoint summary =========="
  echo "combo=$combo_tag"
  echo "checkpoint_name=$checkpoint_name"
  echo "ckpt=$ckpt"
  awk -v ck="$checkpoint_name" 'NR==1 || $1==ck {print}' "$combo_wide_tsv" || true
  echo "=================================================="
}

# ============================================================
# Main
# ============================================================

echo "========== Config =========="
echo "WORKDIR=$WORKDIR"
echo "TASKS=$TASKS_CLEAN"
echo "RUN_DOWNLOAD=$RUN_DOWNLOAD"
echo "RUN_GENERATE=$RUN_GENERATE"
echo "RUN_EVAL=$RUN_EVAL"
echo "GEN_SCRIPT=$GEN_SCRIPT"
echo "GEN_BATCH_SIZE=$GEN_BATCH_SIZE"
echo "GEN_MAX_NEW_TOKENS=$GEN_MAX_NEW_TOKENS"
echo "MMLU_PRO_MAX_NEW_TOKENS=$MMLU_PRO_MAX_NEW_TOKENS"
echo "MAX_PIECE_TOKENS=$MAX_PIECE_TOKENS"
echo "FORCE_PIECE_LEN=$FORCE_PIECE_LEN"
echo "BASELINE_FORCE_PIECE_LEN=$BASELINE_FORCE_PIECE_LEN"
echo "RUN_BASELINES=$RUN_BASELINES"
echo "GEN_LIMIT=$GEN_LIMIT"
echo "MMLU_PRO_EVAL_MODE=$MMLU_PRO_EVAL_MODE"
echo "VLLM_MAX_MODEL_LEN=$VLLM_MAX_MODEL_LEN"
echo "VLLM_MAX_NUM_SEQS=$VLLM_MAX_NUM_SEQS"
echo "VLLM_MAX_NUM_BATCHED_TOKENS=$VLLM_MAX_NUM_BATCHED_TOKENS"
echo "VLLM_ATTENTION_BACKEND=$VLLM_ATTENTION_BACKEND"
echo "VLLM_ENFORCE_EAGER=$VLLM_ENFORCE_EAGER"
echo "OUT_ROOT=$OUT_ROOT"
echo "============================"

if [[ "$RUN_GENERATE" == "1" && ! -f "$WORKDIR/$GEN_SCRIPT" ]]; then
  echo "ERROR: generation script not found: $WORKDIR/$GEN_SCRIPT"
  exit 1
fi

if [[ "$RUN_DOWNLOAD" == "1" ]]; then
  run_download_data
else
  echo ">>> Step 1: skip download/setup data"
fi

for combo in "${COMBOS[@]}"; do
  IFS='|' read -r combo_tag ckpt_dir slm_model llm_model llm_tp slm_tp <<< "$combo"

  echo
  echo "================================================================"
  echo "Combo: $combo_tag"
  echo "Checkpoint dir: $ckpt_dir"
  echo "SLM: $slm_model"
  echo "LLM: $llm_model"
  echo "================================================================"

  mkdir -p "$OUT_ROOT/${combo_tag}"
  combo_ckpt_list="$OUT_ROOT/${combo_tag}/ckpt_list.txt"
  combo_wide_tsv="$OUT_ROOT/${combo_tag}/summary_wide.tsv"

  echo -e "checkpoint_name\tmetric\tgsm8k\thumaneval\tifeval\talpacaeval\tmmlu_pro" > "$combo_wide_tsv"

  select_ckpts_for_eval "$ckpt_dir" | tee "$combo_ckpt_list"

  if [[ ! -s "$combo_ckpt_list" ]]; then
    echo "ERROR: no checkpoints found for combo=$combo_tag, dir=$ckpt_dir"
    exit 1
  fi

  stop_services
  if [[ "$RUN_GENERATE" == "1" ]]; then
    start_services_for_combo "$combo_tag" "$slm_model" "$llm_model" "$llm_tp" "$slm_tp"
  else
    echo ">>> RUN_GENERATE=0, skip starting vLLM services."
  fi

  # ------------------------------------------------------------
  # 1. Evaluate all router checkpoints under this combo.
  # ------------------------------------------------------------
  while IFS= read -r ckpt; do
    [[ -z "$ckpt" ]] && continue

    ckpt_tag="$(make_tag "$ckpt")"
    ckpt_name="$(checkpoint_display_name "$ckpt")"

    echo
    echo "------------------------------------------------------------"
    echo "Evaluating router checkpoint"
    echo "combo=$combo_tag"
    echo "ckpt=$ckpt"
    echo "checkpoint_name=$ckpt_name"
    echo "tag=$ckpt_tag"
    echo "------------------------------------------------------------"

    run_generate_all_tasks "$ckpt" "router" "$FORCE_PIECE_LEN"
    run_evaluation_score
    save_outputs "$combo_tag" "router" "$ckpt" "$ckpt_name" "$ckpt_tag" "$slm_model" "$llm_model" "$combo_wide_tsv"
  done < "$combo_ckpt_list"

  if [[ "$RUN_BASELINES" == "1" ]]; then
    # ------------------------------------------------------------
    # 2. Evaluate pure SLM and pure LLM baselines once per combo.
    #    The reference checkpoint is only used to satisfy the CLI.
    # ------------------------------------------------------------
    ref_ckpt="$(head -n 1 "$combo_ckpt_list")"

    echo
    echo "------------------------------------------------------------"
    echo "Evaluating pure SLM baseline once for combo=$combo_tag"
    echo "ref_ckpt=$ref_ckpt"
    echo "------------------------------------------------------------"
    run_generate_all_tasks "$ref_ckpt" "slm" "$BASELINE_FORCE_PIECE_LEN"
    run_evaluation_score
    save_outputs "$combo_tag" "pure_slm" "$ref_ckpt" "SLM" "SLM" "$slm_model" "$llm_model" "$combo_wide_tsv"

    echo
    echo "------------------------------------------------------------"
    echo "Evaluating pure LLM baseline once for combo=$combo_tag"
    echo "ref_ckpt=$ref_ckpt"
    echo "------------------------------------------------------------"
    run_generate_all_tasks "$ref_ckpt" "llm" "$BASELINE_FORCE_PIECE_LEN"
    run_evaluation_score
    save_outputs "$combo_tag" "pure_llm" "$ref_ckpt" "LLM" "LLM" "$slm_model" "$llm_model" "$combo_wide_tsv"
  else
    echo ">>> RUN_BASELINES=0, skip pure SLM/LLM baselines."
  fi

done

stop_services

echo
echo "All model combos evaluated."
echo "Index summary: $INDEX_TSV"
echo "Global wide summary: $GLOBAL_WIDE_TSV"
echo "Per-combo wide summaries: $OUT_ROOT/<combo_tag>/summary_wide.tsv"
echo "Results under: $OUT_ROOT"
echo "Job finished at $(date)"
