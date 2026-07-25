#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${1:-bench_data}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
SKIP_PIP="${SKIP_PIP:-0}"
BENCHMARKS="${BENCHMARKS:-gsm8k,humaneval,ifeval,alpacaeval,mmlu_pro}"
SKIP_PIP=1
export BENCHMARKS

need_cmd() {
  command -v "$1" >/dev/null 2>&1 || {
    echo "Error: required command '$1' not found in PATH" >&2
    exit 1
  }
}

clone_or_update() {
  local url="$1"
  local dir="$2"
  if [[ -d "$dir/.git" ]]; then
    echo "[repo] updating $dir"
    git -C "$dir" pull --ff-only
  else
    echo "[repo] cloning $url -> $dir"
    git clone --depth 1 "$url" "$dir"
  fi
}

clone_or_update_google_sparse() {
  local dir="$1"
  if [[ -d "$dir/.git" ]]; then
    echo "[repo] updating sparse checkout $dir"
    git -C "$dir" pull --ff-only
    git -C "$dir" sparse-checkout set instruction_following_eval
  else
    echo "[repo] sparse-cloning google-research -> $dir"
    git clone --depth 1 --filter=blob:none --sparse https://github.com/google-research/google-research.git "$dir"
    git -C "$dir" sparse-checkout init --cone
    git -C "$dir" sparse-checkout set instruction_following_eval
  fi
}

use_bench() {
  [[ ",$BENCHMARKS," == *",$1,"* || "$BENCHMARKS" == "all" ]]
}

need_cmd git
need_cmd "$PYTHON_BIN"

mkdir -p "$ROOT_DIR"

if use_bench "gsm8k"; then
  mkdir -p "$ROOT_DIR/gsm8k"
fi

if use_bench "humaneval"; then
  mkdir -p "$ROOT_DIR/humaneval/code"
  clone_or_update "https://github.com/openai/human-eval.git" "$ROOT_DIR/humaneval/code/human-eval"
fi

if use_bench "ifeval"; then
  mkdir -p "$ROOT_DIR/ifeval/code"
  clone_or_update_google_sparse "$ROOT_DIR/ifeval/code/google-research"
fi

if use_bench "alpacaeval"; then
  mkdir -p "$ROOT_DIR/alpacaeval/code"
  clone_or_update "https://github.com/tatsu-lab/alpaca_eval.git" "$ROOT_DIR/alpacaeval/code/alpaca_eval"
fi

if use_bench "mmlu_pro"; then
  mkdir -p "$ROOT_DIR/mmlu_pro"
fi

if [[ "$SKIP_PIP" != "1" ]]; then
  echo "[pip] checking minimal Python dependencies"
  "$PYTHON_BIN" -m pip install -q -U datasets tqdm
else
  echo "[pip] SKIP_PIP=1 -> skipping pip install"
fi

"$PYTHON_BIN" - "$ROOT_DIR" <<'PY'
from __future__ import annotations

import json
import os
import sys
import textwrap
from pathlib import Path

from datasets import load_dataset

root = Path(sys.argv[1]).resolve()

benchmarks = set(
    os.environ.get(
        "BENCHMARKS",
        "gsm8k,humaneval,ifeval,alpacaeval,mmlu_pro",
    ).split(",")
)
benchmarks = {b.strip() for b in benchmarks if b.strip()}

print(f"Selected benchmarks: {', '.join(sorted(benchmarks))}\n")


def use(name: str) -> bool:
    return name in benchmarks or "all" in benchmarks


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


# ------------------------------------------------------------------
# GSM8K
# ------------------------------------------------------------------
if use("gsm8k"):
    print("[build] GSM8K")
    gsm_dir = root / "gsm8k"
    gsm_ds = load_dataset("openai/gsm8k", "main", split="test", trust_remote_code=True)

    def extract_gold(raw: str) -> str:
        if "####" in raw:
            return raw.rsplit("####", 1)[-1].strip()
        return raw.strip()

    gsm_prompts = []
    gsm_preds = []
    gsm_gold = []

    for i, ex in enumerate(gsm_ds):
        qid = f"gsm8k-{i:04d}"
        gsm_prompts.append({"id": qid, "query": ex["question"]})
        gsm_preds.append({"id": qid, "response": ""})
        gsm_gold.append({
            "id": qid,
            "gold": extract_gold(ex["answer"]),
            "answer": ex["answer"],
        })

    write_jsonl(gsm_dir / "prompts.jsonl", gsm_prompts)
    write_jsonl(gsm_dir / "preds.jsonl", gsm_preds)
    write_jsonl(gsm_dir / "gold.jsonl", gsm_gold)

    (gsm_dir / "eval.py").write_text(
        textwrap.dedent(
            '''\
            #!/usr/bin/env python3
            from __future__ import annotations

            import json
            import re
            import sys
            from decimal import Decimal, InvalidOperation
            from pathlib import Path


            def read_jsonl(path: Path):
                with path.open("r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            yield json.loads(line)


            def clean(s: str) -> str:
                return s.replace(",", "").strip().rstrip(".")


            def try_decimal(s: str):
                s = clean(s)
                if not s:
                    return None
                try:
                    return Decimal(s)
                except InvalidOperation:
                    return None


            def extract_answer(text: str) -> str:
                text = (text or "").strip()
                if "####" in text:
                    text = text.rsplit("####", 1)[-1].strip()
                text = text.replace("\\\\boxed{", "").replace("}", " ")
                matches = re.findall(r"-?\\d[\\d,]*\\.?\\d*", text)
                if matches:
                    return clean(matches[-1])
                return clean(text)


            def main(pred_path: str = "preds.jsonl", gold_path: str = "gold.jsonl"):
                pred_rows = list(read_jsonl(Path(pred_path)))
                gold_rows = list(read_jsonl(Path(gold_path)))
                pred_by_id = {row["id"]: row.get("response", "") for row in pred_rows}

                total = len(gold_rows)
                correct = 0
                missing = 0
                wrong_examples = []

                for row in gold_rows:
                    qid = row["id"]
                    gold = extract_answer(row.get("gold", ""))
                    pred_raw = pred_by_id.get(qid, "")
                    pred = extract_answer(pred_raw)

                    if qid not in pred_by_id or not str(pred_raw).strip():
                        missing += 1

                    gold_num = try_decimal(gold)
                    pred_num = try_decimal(pred)

                    ok = (
                        gold_num is not None
                        and pred_num is not None
                        and gold_num == pred_num
                    ) or (
                        gold_num is None
                        and pred_num is None
                        and gold.lower() == pred.lower()
                    )

                    if ok:
                        correct += 1
                    elif len(wrong_examples) < 20:
                        wrong_examples.append({
                            "id": qid,
                            "gold": gold,
                            "pred": pred,
                        })

                summary = {
                    "total": total,
                    "correct": correct,
                    "accuracy": correct / total if total else 0.0,
                    "missing": missing,
                    "first_wrong_examples": wrong_examples,
                }
                print(json.dumps(summary, ensure_ascii=False, indent=2))


            if __name__ == "__main__":
                main(*sys.argv[1:])
            '''
        ),
        encoding="utf-8",
    )
    (gsm_dir / "eval.py").chmod(0o755)


# ------------------------------------------------------------------
# HumanEval
# ------------------------------------------------------------------
if use("humaneval"):
    print("[build] HumanEval")
    hum_dir = root / "humaneval"
    sys.path.insert(0, str(hum_dir / "code" / "human-eval"))

    from human_eval.data import read_problems  # type: ignore

    problems = read_problems()
    hum_prompts = []
    hum_samples = []

    for task_id, ex in problems.items():
        hum_prompts.append({"task_id": task_id, "query": ex["prompt"]})
        hum_samples.append({"task_id": task_id, "completion": ""})

    write_jsonl(hum_dir / "prompts.jsonl", hum_prompts)
    write_jsonl(hum_dir / "samples.jsonl", hum_samples)

    (hum_dir / "README.txt").write_text(
        "Official scorer repo: code/human-eval\n\n"
        "Expected prediction format:\n"
        '{"task_id": "HumanEval/0", "completion": "<completion only, no prompt>"}\n\n'
        "Example evaluation:\n"
        "  cd code/human-eval && pip install -e .\n"
        "  evaluate_functional_correctness ../../humaneval/samples.jsonl\n",
        encoding="utf-8",
    )


# ------------------------------------------------------------------
# IFEval
# ------------------------------------------------------------------
if use("ifeval"):
    print("[build] IFEval")
    ifeval_dir = root / "ifeval"
    ifeval_input = (
        ifeval_dir
        / "code"
        / "google-research"
        / "instruction_following_eval"
        / "data"
        / "input_data.jsonl"
    )

    inputs = list(read_jsonl(ifeval_input))
    write_jsonl(ifeval_dir / "prompts.jsonl", inputs)
    write_jsonl(
        ifeval_dir / "responses.jsonl",
        [{"prompt": row["prompt"], "response": ""} for row in inputs],
    )

    (ifeval_dir / "README.txt").write_text(
        "Official scorer code: code/google-research/instruction_following_eval\n\n"
        "Expected response format:\n"
        '{"prompt": "<prompt text>", "response": "<model response>"}\n\n'
        "Example evaluation:\n"
        "  cd code/google-research\n"
        "  pip install -r instruction_following_eval/requirements.txt\n"
        "  python -m instruction_following_eval.evaluation_main "
        "--input_data=../../ifeval/prompts.jsonl "
        "--input_response_data=../../ifeval/responses.jsonl "
        "--output_dir=../../ifeval/out\n",
        encoding="utf-8",
    )


# ------------------------------------------------------------------
# AlpacaEval
# ------------------------------------------------------------------
if use("alpacaeval"):
    print("[build] AlpacaEval")
    alpaca_dir = root / "alpacaeval"
    alpaca_ds = load_dataset(
        "tatsu-lab/alpaca_eval",
        "alpaca_eval",
        split="eval",
        trust_remote_code=True,
    )

    alpaca_outputs = []
    for ex in alpaca_ds:
        row = {
            "instruction": ex["instruction"],
            "output": "",
            "generator": "YOUR_MODEL_NAME",
        }
        if ex.get("input"):
            row["input"] = ex["input"]
        alpaca_outputs.append(row)

    (alpaca_dir / "model_outputs.json").write_text(
        json.dumps(alpaca_outputs, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    (alpaca_dir / "README.txt").write_text(
        "Official evaluator repo: code/alpaca_eval\n\n"
        "Expected output JSON format: a list of objects with at least\n"
        '  {"instruction": "...", "output": "..."}\n\n'
        "Example evaluation:\n"
        "  cd code/alpaca_eval && pip install -e .\n"
        "  alpaca_eval --model_outputs ../../alpacaeval/model_outputs.json "
        "--annotators_config alpaca_eval_gpt4_turbo_fn\n",
        encoding="utf-8",
    )


# ------------------------------------------------------------------
# MMLU-Pro
# ------------------------------------------------------------------
if use("mmlu_pro"):
    print("[build] MMLU-Pro")
    mmlu_dir = root / "mmlu_pro"
    mmlu_ds = load_dataset(
        "TIGER-Lab/MMLU-Pro",
        split="test",
        trust_remote_code=True,
    )

    mmlu_prompts = []
    mmlu_gold = []

    for i, ex in enumerate(mmlu_ds):
        qid = f"mmlu-pro-{i:05d}"

        options = ex["options"]
        options_str = "\n".join(
            [f"{chr(65 + j)}. {opt}" for j, opt in enumerate(options)]
        )

        full_query = (
            f"{ex['question']}\n\n"
            f"Options:\n{options_str}\n\n"
            "Please answer with the option letter only."
        )

        category = ex.get("category", "unknown")

        mmlu_prompts.append({
            "id": qid,
            "query": full_query,
            "subject": category,
        })

        mmlu_gold.append({
            "id": qid,
            "gold": str(ex["answer"]).strip(),
            "subject": category,
        })

    write_jsonl(mmlu_dir / "prompts.jsonl", mmlu_prompts)
    write_jsonl(
        mmlu_dir / "preds.jsonl",
        [{"id": row["id"], "response": ""} for row in mmlu_prompts],
    )
    write_jsonl(mmlu_dir / "gold.jsonl", mmlu_gold)

    (mmlu_dir / "eval.py").write_text(
        textwrap.dedent(
            '''\
            #!/usr/bin/env python3
            import json
            import re
            import sys
            from pathlib import Path


            def read_jsonl(path: Path):
                with path.open("r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            yield json.loads(line)


            def extract_answer(text: str) -> str:
                text = (text or "").strip()

                patterns = [
                    r"(?:answer is|ANSWER:|Answer:|answer:)\\s*\\(?([A-P])\\)?",
                    r"\\(([A-P])\\)",
                    r"^\\s*([A-P])\\s*$",
                    r"^\\s*([A-P])[\\.:\\)]",
                ]

                for pat in patterns:
                    m = re.search(pat, text)
                    if m:
                        return m.group(1)

                matches = re.findall(r"\\b([A-P])\\b", text)
                if matches:
                    return matches[-1]

                return ""


            def main(pred_path="preds.jsonl", gold_path="gold.jsonl"):
                preds = {
                    row["id"]: row.get("response", "")
                    for row in read_jsonl(Path(pred_path))
                }
                golds = list(read_jsonl(Path(gold_path)))

                correct = 0
                missing = 0
                subject_stats = {}
                wrong_examples = []

                for row in golds:
                    qid = row["id"]
                    subj = row.get("subject", "unknown")
                    gold_letter = str(row["gold"]).strip()
                    pred_raw = preds.get(qid, "")
                    pred_letter = extract_answer(pred_raw)

                    if not pred_raw.strip():
                        missing += 1

                    if subj not in subject_stats:
                        subject_stats[subj] = {"correct": 0, "total": 0}

                    subject_stats[subj]["total"] += 1

                    if pred_letter == gold_letter:
                        correct += 1
                        subject_stats[subj]["correct"] += 1
                    elif len(wrong_examples) < 20:
                        wrong_examples.append({
                            "id": qid,
                            "subject": subj,
                            "gold": gold_letter,
                            "pred": pred_letter,
                            "raw_response": pred_raw[:300],
                        })

                total = len(golds)

                summary = {
                    "total": total,
                    "correct": correct,
                    "accuracy": correct / total if total else 0.0,
                    "missing": missing,
                    "subject_accuracy": {
                        subject: stat["correct"] / stat["total"]
                        for subject, stat in subject_stats.items()
                    },
                    "first_wrong_examples": wrong_examples,
                }

                print(json.dumps(summary, ensure_ascii=False, indent=2))


            if __name__ == "__main__":
                main(*sys.argv[1:])
            '''
        ),
        encoding="utf-8",
    )
    (mmlu_dir / "eval.py").chmod(0o755)

    (mmlu_dir / "README.txt").write_text(
        "Dataset: TIGER-Lab/MMLU-Pro\n\n"
        "Expected files:\n"
        "  prompts.jsonl: {id, query, subject}\n"
        "  preds.jsonl: {id, response}\n"
        "  gold.jsonl: {id, gold, subject}\n\n"
        "Example evaluation:\n"
        "  cd mmlu_pro\n"
        "  python eval.py preds.jsonl gold.jsonl\n",
        encoding="utf-8",
    )


# ------------------------------------------------------------------
# Top-level README
# ------------------------------------------------------------------
readme = (
    "# Benchmark scaffold\n\n"
    "Generated by setup_bench.sh.\n\n"
    f"Selected benchmarks: {', '.join(sorted(benchmarks))}\n\n"
    "## Layout\n\n"
    "```\n"
    f"{root.name}/\n"
)

if use("gsm8k"):
    readme += (
        "  gsm8k/\n"
        "    prompts.jsonl\n"
        "    preds.jsonl\n"
        "    gold.jsonl\n"
        "    eval.py\n"
    )

if use("humaneval"):
    readme += (
        "  humaneval/\n"
        "    prompts.jsonl\n"
        "    samples.jsonl\n"
        "    code/human-eval/\n"
    )

if use("ifeval"):
    readme += (
        "  ifeval/\n"
        "    prompts.jsonl\n"
        "    responses.jsonl\n"
        "    code/google-research/instruction_following_eval/\n"
    )

if use("alpacaeval"):
    readme += (
        "  alpacaeval/\n"
        "    model_outputs.json\n"
        "    code/alpaca_eval/\n"
    )

if use("mmlu_pro"):
    readme += (
        "  mmlu_pro/\n"
        "    prompts.jsonl\n"
        "    preds.jsonl\n"
        "    gold.jsonl\n"
        "    eval.py\n"
    )

readme += (
    "```\n\n"
    "## Quick notes\n\n"
    "- `gsm8k/prompts.jsonl`: fill `preds.jsonl`, then run `python gsm8k/eval.py`.\n"
    "- `humaneval/samples.jsonl`: one completion per task placeholder.\n"
    "- `ifeval/prompts.jsonl`: fill `responses.jsonl` with `{prompt, response}`.\n"
    "- `alpacaeval/model_outputs.json`: fill `output` fields and run AlpacaEval or local judge.\n"
    "- `mmlu_pro/prompts.jsonl`: fill `preds.jsonl`, then run `python mmlu_pro/eval.py`.\n"
)

(root / "README.md").write_text(readme, encoding="utf-8")

print(f"Created benchmark scaffold under: {root}")
PY

echo
echo "Done. Files created under: $ROOT_DIR"
echo "See $ROOT_DIR/README.md for quick usage notes."
