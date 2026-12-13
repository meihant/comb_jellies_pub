#!/bin/bash -l
#SBATCH --job-name=router_training
#SBATCH --nodes=2
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=24
#SBATCH --mem=240G
#SBATCH --time=7-00:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

echo "Job $SLURM_JOB_ID started at $(date)"
echo "SLURM_JOB_NODELIST=$SLURM_JOB_NODELIST"

mkdir -p logs

# ---------fix client disconnect bug--------------
export GENERATION_WORKERS=1
export ROUTER_REQUEST_TIMEOUT=600
export VLLM_REQUEST_RETRIES=8

# ---------- nodes ----------
mapfile -t NODES < <(scontrol show hostnames "$SLURM_JOB_NODELIST")

if [[ "${#NODES[@]}" -lt 2 ]]; then
  echo "ERROR: Need 2 nodes, got: ${NODES[*]}"
  exit 1
fi

# Node 0: LLM + SLM + RM
# Node 1: Router
export SERVICE_NODE="${NODES[0]}"
export ROUTER_NODE="${NODES[1]}"

echo "SERVICE_NODE=$SERVICE_NODE"
echo "ROUTER_NODE=$ROUTER_NODE"

# ---------- proxy ----------
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
export NO_PROXY="localhost,127.0.0.1,${SERVICE_NODE},${ROUTER_NODE}"
export no_proxy="localhost,127.0.0.1,${SERVICE_NODE},${ROUTER_NODE}"

# The active Conda environment must be available on both nodes.
export WORKDIR="${WORKDIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PYTHON_BIN="${PYTHON_BIN:-$(command -v python)}"

cd "$WORKDIR"

# ---------- models and ports ----------
export LLM_MODEL="${LLM_MODEL:-Qwen/Qwen3-8B}"
#"Qwen/Qwen3-8B,14B,32B,gemma-3-27b-it"
export SLM_MODEL="${SLM_MODEL:-Qwen/Qwen3-0.6B}"
#"Qwen/Qwen3-0.6B,gemma-3-1b-it"
export RM_MODEL="${RM_MODEL:-Skywork/Skywork-Reward-V2-Qwen3-8B}"

export LLM_PORT=8001
export SLM_PORT=8002
export RM_PORT=8003

# ---------- service URLs ----------
export LLM_BASE_URL="http://${SERVICE_NODE}:${LLM_PORT}/v1/completions"
export SLM_BASE_URL="http://${SERVICE_NODE}:${SLM_PORT}/v1/completions"
export RM_BASE_URL="http://${SERVICE_NODE}:${RM_PORT}/score"

echo "LLM_BASE_URL=$LLM_BASE_URL"
echo "SLM_BASE_URL=$SLM_BASE_URL"
echo "RM_BASE_URL=$RM_BASE_URL"

# ---------- cleanup ----------
PIDS=()

cleanup() {
  echo "Cleaning up background processes at $(date)"
  set +e
  for p in "${PIDS[@]:-}"; do
    kill "$p" 2>/dev/null || true
  done
  wait 2>/dev/null || true
}
trap cleanup EXIT

# ---------- LLM server: SERVICE_NODE, 1 GPU ----------
echo "Starting LLM server on ${SERVICE_NODE}:${LLM_PORT}"

srun --exact --exclusive --cpu-bind=none \
  --nodes=1 --ntasks=1 --nodelist="$SERVICE_NODE" \
  --gpus=2 --cpus-per-task=8 --mem=80G \
  bash -c '
    cd "$WORKDIR"
    echo "[LLM] host=$(hostname)"
    echo "[LLM] CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"

    "$PYTHON_BIN" -m vllm.entrypoints.openai.api_server \
      --model "$LLM_MODEL" \
      --tensor-parallel-size 2 \
      --disable-custom-all-reduce \
      --dtype bfloat16 \
      --port "$LLM_PORT" \
      --host 0.0.0.0 \
      --max-model-len 2048 \
      --enable-prefix-caching \
      --disable-log-requests
  ' > "logs/llm_server_${SLURM_JOB_ID}.log" 2>&1 &

LLM_PID=$!
PIDS+=("$LLM_PID")

# ---------- SLM server: SERVICE_NODE, 1 GPU ----------
echo "Starting SLM server on ${SERVICE_NODE}:${SLM_PORT}"

srun --exact --exclusive --cpu-bind=none \
  --nodes=1 --ntasks=1 --nodelist="$SERVICE_NODE" \
  --gpus=1 --cpus-per-task=8 --mem=80G \
  bash -c '
    cd "$WORKDIR"
    echo "[SLM] host=$(hostname)"
    echo "[SLM] CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"

    "$PYTHON_BIN" -m vllm.entrypoints.openai.api_server \
      --model "$SLM_MODEL" \
      --tensor-parallel-size 1 \
      --dtype bfloat16 \
      --port "$SLM_PORT" \
      --host 0.0.0.0 \
      --max-model-len 2048 \
      --enable-prefix-caching \
      --disable-log-requests
  ' > "logs/slm_server_${SLURM_JOB_ID}.log" 2>&1 &

SLM_PID=$!
PIDS+=("$SLM_PID")

# ---------- RM server: SERVICE_NODE, 1 GPU ----------
echo "Starting RM server on ${SERVICE_NODE}:${RM_PORT}"

srun --exact --exclusive --cpu-bind=none \
  --nodes=1 --ntasks=1 --nodelist="$SERVICE_NODE" \
  --gpus=1 --cpus-per-task=8 --mem=80G \
  bash -c '
    cd "$WORKDIR"
    echo "[RM] host=$(hostname)"
    echo "[RM] CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"

    "$PYTHON_BIN" train/skywork_reward_server.py \
      --model "$RM_MODEL" \
      --port "$RM_PORT" \
      --host 0.0.0.0
  ' > "logs/skywork_rm_${SLURM_JOB_ID}.log" 2>&1 &

RM_PID=$!
PIDS+=("$RM_PID")

# ---------- health checks ----------
wait_for_http_200() {
  local url="$1"
  local name="$2"
  local log_file="$3"

  for i in $(seq 1 90); do
    if curl --fail -sS -m 5 --noproxy "*" "$url" > /dev/null 2>&1; then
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

wait_for_rm() {
  local url="$1"
  local log_file="$2"

  for i in $(seq 1 90); do
    if curl -sS -m 10 --noproxy "*" -X POST "$url" \
        -H "Content-Type: application/json" \
        -d "{\"prompt\": \"ping\", \"answer\": \"pong\"}" > /dev/null 2>&1; then
      echo "Reward server is UP: $url"
      return 0
    fi

    echo "Waiting for RM... ($i/90)"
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

wait_for_http_200 "http://${SERVICE_NODE}:${LLM_PORT}/v1/models" \
  "LLM server" \
  "logs/llm_server_${SLURM_JOB_ID}.log"

wait_for_http_200 "http://${SERVICE_NODE}:${SLM_PORT}/v1/models" \
  "SLM server" \
  "logs/slm_server_${SLURM_JOB_ID}.log"

wait_for_rm "http://${SERVICE_NODE}:${RM_PORT}/score" \
  "logs/skywork_rm_${SLURM_JOB_ID}.log"

echo "All servers are healthy."
# ---------- span-length router training config ----------
# MAX_NEW_TOKENS is still the total generation budget.
# MAX_PIECE_TOKENS is the max span length per router decision, sampled in [1, MAX_PIECE_TOKENS].
export TRAIN_SCRIPT="${TRAIN_SCRIPT:-train/train_router.py}"
export MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-512}"
export MAX_PIECE_TOKENS="${MAX_PIECE_TOKENS:-5}"
export TRAIN_QUESTIONS_PATH="${TRAIN_QUESTIONS_PATH:-train/corpus/train_queries.txt}"

export SAVE_PT="${SAVE_PT:-$WORKDIR/outputs/router/router_checkpoint.pt}"
export TOTAL_STEPS="${TOTAL_STEPS:-150}"
export PIPELINE_MICRO_N="${PIPELINE_MICRO_N:-64}"
export UPDATE_MICROS="${UPDATE_MICROS:-8}"
export GROUP_SIZE="${GROUP_SIZE:-4}"
export W_LLM_USAGE="${W_LLM_USAGE:-0.8}"
export W_SWITCH="${W_SWITCH:-0.0}"
export LR="${LR:-1e-4}"
export ENTROPY_COEF="${ENTROPY_COEF:-0.01}"
export SAVE_EVERY="${SAVE_EVERY:-10}"

echo "Starting GRPO span-length client on ${ROUTER_NODE}"

# ---------- training client: ROUTER_NODE, 4 GPUs ----------
srun --exact --exclusive --cpu-bind=none \
  --nodes=1 --ntasks=1 --nodelist="$ROUTER_NODE" \
  --gpus=4 --cpus-per-task=24 --mem=240G \
  bash -c '
    cd "$WORKDIR"

    export GATE_DEVICE="cuda:0"
    export ROUTER_DEVICES="0,1,2,3"

    echo "[CLIENT] host=$(hostname)"
    echo "[CLIENT] CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
    echo "[CLIENT] GATE_DEVICE=$GATE_DEVICE"
    echo "[CLIENT] ROUTER_DEVICES=$ROUTER_DEVICES"
    echo "[CLIENT] LLM_BASE_URL=$LLM_BASE_URL"
    echo "[CLIENT] SLM_BASE_URL=$SLM_BASE_URL"
    echo "[CLIENT] RM_BASE_URL=$RM_BASE_URL"
    echo "[CLIENT] TRAIN_SCRIPT=$TRAIN_SCRIPT"
    echo "[CLIENT] MAX_NEW_TOKENS=$MAX_NEW_TOKENS"
    echo "[CLIENT] MAX_PIECE_TOKENS=$MAX_PIECE_TOKENS"
    echo "[CLIENT] LR=$LR"
    echo "[CLIENT] LOAD_PT=${LOAD_PT:-}"

    "$PYTHON_BIN" -u "$TRAIN_SCRIPT"
  ' > "logs/comb_jelly_span_len_${SLURM_JOB_ID}.log" 2>&1 &

CLIENT_PID=$!
PIDS+=("$CLIENT_PID")

wait "$CLIENT_PID"
CLIENT_EXIT=$?

echo "Client finished with exit code $CLIENT_EXIT at $(date)"
exit "$CLIENT_EXIT"
