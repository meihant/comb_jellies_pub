#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${1:-bench}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
INSTALL_DEPS="${INSTALL_DEPS:-0}"
RUN_GSM8K="${RUN_GSM8K:-1}"
RUN_HUMANEVAL="${RUN_HUMANEVAL:-1}"
RUN_IFEVAL="${RUN_IFEVAL:-1}"
RUN_ALPACAEVAL="${RUN_ALPACAEVAL:-0}"
RUN_MMLU_PRO="${RUN_MMLU_PRO:-0}"

# configurable prediction files
#GSM8K_PREDS="${GSM8K_PREDS:-$ROOT_DIR/gsm8k/preds.jsonl}"
#HUMANEVAL_SAMPLES="${HUMANEVAL_SAMPLES:-$ROOT_DIR/humaneval/samples.jsonl}"
#IFEVAL_RESPONSES="${IFEVAL_RESPONSES:-$ROOT_DIR/ifeval/responses.jsonl}"
#ALPACAEVAL_OUTPUTS="${ALPACAEVAL_OUTPUTS:-$ROOT_DIR/alpacaeval/model_outputs.json}"
#MMLU_PRO_PREDS="${MMLU_PRO_PREDS:-$ROOT_DIR/mmlu_pro/preds.jsonl}"
#LOCAL_JUDGE_MODEL="${LOCAL_JUDGE_MODEL:-}"
#ALPACA_REFERENCE_OUTPUTS="${ALPACA_REFERENCE_OUTPUTS:-}"
#ALPACA_JUDGE_BATCH_SIZE="${ALPACA_JUDGE_BATCH_SIZE:-4}"
#ALPACA_MAX_NEW_TOKENS="${ALPACA_MAX_NEW_TOKENS:-128}"
#ALPACA_LOCAL_JUDGE_SCRIPT="${ALPACA_LOCAL_JUDGE_SCRIPT:-./alpaca_local_judge.py}"

RESULTS_DIR="$ROOT_DIR/results"
mkdir -p "$RESULTS_DIR"

need_cmd() {
  command -v "$1" >/dev/null 2>&1 || {
    echo "Error: required command '$1' not found in PATH" >&2
    exit 1
  }
}

need_path() {
  [[ -e "$1" ]] || {
    echo "Error: required path not found: $1" >&2
    exit 1
  }
}

count_filled_jsonl_key() {
  "$PYTHON_BIN" - "$1" "$2" <<'PY'
import json, sys
from pathlib import Path
path = Path(sys.argv[1])
key = sys.argv[2]
count = 0
with path.open('r', encoding='utf-8') as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        value = row.get(key, "")
        if isinstance(value, str):
            if value.strip():
                count += 1
        elif value is not None:
            count += 1
print(count)
PY
}

count_filled_json_key() {
  "$PYTHON_BIN" - "$1" "$2" <<'PY'
import json, sys
from pathlib import Path
path = Path(sys.argv[1])
key = sys.argv[2]
rows = json.loads(path.read_text(encoding='utf-8'))
count = 0
for row in rows:
    value = row.get(key, "")
    if isinstance(value, str):
        if value.strip():
            count += 1
    elif value is not None:
        count += 1
print(count)
PY
}

install_if_needed() {
  local desc="$1"
  shift
  if [[ "$INSTALL_DEPS" == "1" ]]; then
    echo "[install] $desc"
    "$PYTHON_BIN" -m pip install -q "$@"
  fi
}

section() {
  echo
  echo "================================================================"
  echo "$1"
  echo "================================================================"
}

need_cmd "$PYTHON_BIN"
need_path "$ROOT_DIR"

# ------------------------------------------------------------------
# GSM8K
# ------------------------------------------------------------------
if [[ "$RUN_GSM8K" == "1" ]]; then
  section "GSM8K"
  #need_path "$ROOT_DIR/gsm8k/preds.jsonl"
  need_path "$GSM8K_PREDS"
  need_path "$ROOT_DIR/gsm8k/gold.jsonl"
  need_path "$ROOT_DIR/gsm8k/eval.py"
  filled=$(count_filled_jsonl_key "$GSM8K_PREDS" response)
  echo "Prediction file: $GSM8K_PREDS"
  echo "Filled predictions: $filled"
  
  if [[ "$filled" == "0" ]]; then
    echo "[skip] "$GSM8K_PREDS" does not contain a non-empty response yet"
  else
    "$PYTHON_BIN" "$ROOT_DIR/gsm8k/eval.py" \
      "$GSM8K_PREDS" \
      "$ROOT_DIR/gsm8k/gold.jsonl" | tee "$RESULTS_DIR/gsm8k.json"
  fi
fi

# ------------------------------------------------------------------
# HumanEval
# ------------------------------------------------------------------
if [[ "$RUN_HUMANEVAL" == "1" ]]; then
  section "HumanEval"
  #need_path "$ROOT_DIR/humaneval/samples.jsonl"
  need_path "$HUMANEVAL_SAMPLES"
  need_path "$ROOT_DIR/humaneval/code/human-eval"
  filled=$(count_filled_jsonl_key "$HUMANEVAL_SAMPLES" completion)
  echo "Filled completions: $filled"
  if [[ "$filled" == "0" ]]; then
    echo "[skip] $HUMANEVAL_SAMPLES does not contain a non-empty completion yet"
  else
    install_if_needed "install human-eval" -e "$ROOT_DIR/humaneval/code/human-eval"
    "$PYTHON_BIN" -m human_eval.evaluate_functional_correctness "$HUMANEVAL_SAMPLES" | tee "$RESULTS_DIR/humaneval.txt"
    echo "[info] detailed per-sample file: ${HUMANEVAL_SAMPLES}_results.jsonl.gz"
  fi
fi

# ------------------------------------------------------------------
# IFEval
# ------------------------------------------------------------------
if [[ "$RUN_IFEVAL" == "1" ]]; then
  section "IFEval"
  need_path "$ROOT_DIR/ifeval/prompts.jsonl"
  need_path "$IFEVAL_RESPONSES"
  #need_path "$ROOT_DIR/ifeval/responses.jsonl"
  need_path "$ROOT_DIR/ifeval/code/google-research"
  filled=$(count_filled_jsonl_key "$IFEVAL_RESPONSES" response)
  echo "Filled responses: $filled"
  IFEVAL_RESPONSES=$(realpath "$IFEVAL_RESPONSES")
  IFEVAL_PROMPTS=$(realpath "$ROOT_DIR/ifeval/prompts.jsonl")
  IFEVAL_OUT_DIR=$(mkdir -p "$ROOT_DIR/ifeval/out" && realpath "$ROOT_DIR/ifeval/out")
  
  if [[ "$filled" == "0" ]]; then
    echo "[skip] $IFEVAL_RESPONSES does not contain a non-empty response yet"
  else
    if [[ "$INSTALL_DEPS" == "1" ]]; then
      if [[ -f "$ROOT_DIR/ifeval/code/google-research/instruction_following_eval/requirements.txt" ]]; then
        install_if_needed "install instruction_following_eval requirements" \
          -r "$ROOT_DIR/ifeval/code/google-research/instruction_following_eval/requirements.txt"
      else
        install_if_needed "install minimal IFEval deps" absl-py tqdm
      fi
    fi
    mkdir -p "$ROOT_DIR/ifeval/out"
    (
      "$PYTHON_BIN" -c "import nltk; nltk.download('punkt_tab')"
      cd "$ROOT_DIR/ifeval/code/google-research"
      "$PYTHON_BIN" -m instruction_following_eval.evaluation_main \
        --input_data="$IFEVAL_PROMPTS" \
        --input_response_data="$IFEVAL_RESPONSES" \
        --output_dir="$IFEVAL_OUT_DIR"
    ) | tee "$RESULTS_DIR/ifeval.txt"
    echo "[info] strict/loose result files: $ROOT_DIR/ifeval/out/eval_results_strict.jsonl, $ROOT_DIR/ifeval/out/eval_results_loose.jsonl"
  fi
fi

# ------------------------------------------------------------------
# AlpacaEval (local judge)
# ------------------------------------------------------------------
if [[ "$RUN_ALPACAEVAL" == "1" ]]; then
  section "AlpacaEval (Local Judge)"
  #need_path "$ROOT_DIR/alpacaeval/model_outputs.json"
  need_path "$ALPACAEVAL_OUTPUTS"
  need_path "$ALPACA_LOCAL_JUDGE_SCRIPT"

  filled=$(count_filled_json_key "$ALPACAEVAL_OUTPUTS" output)
  echo "Filled outputs: $filled"

  if [[ "$filled" == "0" ]]; then
    echo "[skip] $ROOT_DIR/alpacaeval/model_outputs.json does not contain a non-empty output yet"
  elif [[ -z "$LOCAL_JUDGE_MODEL" ]]; then
    echo "[skip] Set LOCAL_JUDGE_MODEL=/path/to/local/judge_model"
  elif [[ -z "$ALPACA_REFERENCE_OUTPUTS" ]]; then
    echo "[skip] Set ALPACA_REFERENCE_OUTPUTS=/path/to/reference_outputs.json"
  else
    need_path "$LOCAL_JUDGE_MODEL"
    need_path "$ALPACA_REFERENCE_OUTPUTS"

    if [[ "$INSTALL_DEPS" == "1" ]]; then
      install_if_needed "install local judge deps" transformers accelerate tqdm
    fi

    mkdir -p "$ROOT_DIR/alpacaeval/out"

    LOCAL_JUDGE_MODEL="$LOCAL_JUDGE_MODEL" \
    ALPACA_REFERENCE_OUTPUTS="$ALPACA_REFERENCE_OUTPUTS" \
    ALPACA_JUDGE_BATCH_SIZE="$ALPACA_JUDGE_BATCH_SIZE" \
    ALPACA_MAX_NEW_TOKENS="$ALPACA_MAX_NEW_TOKENS" \
    "$PYTHON_BIN" "$ALPACA_LOCAL_JUDGE_SCRIPT" \
      "$ALPACAEVAL_OUTPUTS" \
      "$ROOT_DIR/alpacaeval/out/alpacaeval_local_judge.json" \
      | tee "$RESULTS_DIR/alpacaeval_local_judge.txt"

    echo "[info] saved local judge results to: $ROOT_DIR/alpacaeval/out/alpacaeval_local_judge.json"
  fi
fi

# ------------------------------------------------------------------
# MMLU-Pro
# ------------------------------------------------------------------
if [[ "$RUN_MMLU_PRO" == "1" ]]; then
  section "MMLU-Pro"

  need_path "$MMLU_PRO_PREDS"
  need_path "$ROOT_DIR/mmlu_pro/gold.jsonl"
  need_path "$ROOT_DIR/mmlu_pro/eval.py"

  filled=$(count_filled_jsonl_key "$MMLU_PRO_PREDS" response)

  echo "Prediction file: $MMLU_PRO_PREDS"
  echo "Filled predictions: $filled"

  if [[ "$filled" == "0" ]]; then
    echo "[skip] $MMLU_PRO_PREDS does not contain a non-empty response yet"
  else
    "$PYTHON_BIN" "$ROOT_DIR/mmlu_pro/eval.py" \
      "$MMLU_PRO_PREDS" \
      "$ROOT_DIR/mmlu_pro/gold.jsonl" | tee "$RESULTS_DIR/mmlu_pro.json"
  fi
fi
section "Done"
echo "Logs saved under: $RESULTS_DIR"
