# Comb-Jellies

### Quality-Aware Span-Level Routing Between Small and Large Language Models

[⚙️ Technical Details](docs/TECHNICAL_DETAILS.md) ·
[🤗 Pretrained Routers](#-pretrained-routers) ·
[📊 Evaluation](#-evaluation) ·
[🧪 Training](#-train-your-own-router)

Comb-Jellies lets a small and a large language model write **one response
together**. At every step, a learned router chooses both the model and the
generation span, spending large-model compute only where it is useful.

<p align="center">
  <img src="assets/comb_jellies_overview.svg" width="100%" alt="Comb-Jellies span-level routing overview"/>
</p>

## ✨ Highlights

- **Model + span routing.** Each action selects `SLM` or `LLM` and a span
  length from `1` to `K`.
- **Quality-aware training.** The router balances reward-model quality against
  explicit LLM-token usage.
- **OpenAI-compatible serving.** Both language models run behind vLLM
  completion endpoints.
- **End-to-end release.** Inference, training, checkpoint selection,
  benchmarks, baselines, and transfer experiments are included.
- **Ready-to-use checkpoint.** The Qwen3-0.6B + Qwen3-8B router is shipped in
  this repository.

## 🛠️ Environment Setup

Python 3.11 and a recent CUDA/PyTorch stack are recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Download the main model pair:

```bash
huggingface-cli download Qwen/Qwen3-0.6B
huggingface-cli download Qwen/Qwen3-8B
```

The launchers use a vLLM OpenAI-compatible Apptainer image:

```bash
export IMG_VLLM=/path/to/vllm-openai.sif
```

> [!TIP]
> Local model directories can be passed through `SLM_MODEL`, `LLM_MODEL`, and
> `RM_MODEL`. See [Technical Details](docs/TECHNICAL_DETAILS.md) for direct
> vLLM installation, GPU layouts, and all configuration options.

## 🚀 Quick Start

### 1. Assemble the router

```bash
bash model/qwen3-0.6b-to-8b-step-150/assemble.sh
```

The script joins the four GitHub-compatible parts and verifies the checkpoint
checksum.

### 2. Prepare the evaluation data

```bash
BENCHMARKS=gsm8k,humaneval,ifeval bash two-engine-eval/setup_bench.sh
```

### 3. Run Comb-Jellies

Run all commands from the repository root. The two-engine evaluation code
lives in `two-engine-eval/`; shared benchmark data and checkpoints remain in
`bench_data/` and `model/`. Set `WORKDIR` to the repository root when
submitting jobs from another directory.

```bash
export SLM_MODEL=Qwen/Qwen3-0.6B
export LLM_MODEL=Qwen/Qwen3-8B
export ROUTER_CKPT=model/qwen3-0.6b-to-8b-step-150/router_checkpoint_step_150.pt
export TASKS=gsm8k,humaneval,ifeval

sbatch two-engine-eval/evaluate_router.slurm
```

Pure-model comparisons use the same pipeline:

```bash
FORCE_ACTION=slm sbatch two-engine-eval/evaluate_router.slurm
FORCE_ACTION=llm sbatch two-engine-eval/evaluate_router.slurm
```

## 💬 Run Mixed Inference

The SLM and LLM are served independently by vLLM. The router runs on the
client, observes the prompt and partial answer, and repeatedly dispatches the
next span:

```text
prompt → router → {SLM or LLM, span length} → generated span → router → ...
```

The main prediction entry point is:

```bash
python two-engine-eval/generate_predictions.py --help
```

For the fully orchestrated multi-GPU workflow, use `two-engine-eval/evaluate_router.slurm`.
The script starts both model servers, loads the router checkpoint, generates
responses, and invokes the selected benchmark scorers.

## 📊 Evaluation

| Benchmark | Capability | Metric |
|---|---|---|
| GSM8K | Mathematical reasoning | Exact match |
| HumanEval | Code generation | Pass@1 |
| IFEval | Instruction following | Strict and loose accuracy |

Run any subset:

```bash
TASKS=gsm8k sbatch two-engine-eval/evaluate_router.slurm
TASKS=humaneval,ifeval sbatch two-engine-eval/evaluate_router.slurm
TASKS=all sbatch two-engine-eval/evaluate_router.slurm
```

Outputs include task scores together with router statistics such as LLM-token
ratio, switch ratio, and average requested span length.

## 🤗 Pretrained Routers

| Small model | Large model | Max span | Checkpoint | Status |
|---|---|---:|---|---|
| Qwen3-0.6B | Qwen3-8B | 5 | [step 150](model/qwen3-0.6b-to-8b-step-150) | ✅ Available |

The included checkpoint is split only to satisfy GitHub's per-file size
limit. `assemble.sh` reconstructs the original `.pt` file and checks:

```text
SHA256  64ee42a866cd6fa3ca09b1fa090d5881892248d1c327ba360289f3b776d1dd54
```

## 🧪 Train Your Own Router

Training jointly learns model selection and conditional span length. It uses:

1. query-wise normalized reward-model quality;
2. a differentiable LLM-token usage objective;
3. separate entropy regularization for model and span actions.

Download the reward model:

```bash
huggingface-cli download Skywork/Skywork-Reward-V2-Qwen3-8B
```

Launch the published recipe:

```bash
export SLM_MODEL=Qwen/Qwen3-0.6B
export LLM_MODEL=Qwen/Qwen3-8B
export RM_MODEL=Skywork/Skywork-Reward-V2-Qwen3-8B
export OUTPUT_DIR="$PWD/outputs/router"

sbatch train/train_qwen3_router.slurm
```

The query corpus and reproducible preprocessing pipeline live in
[`train/corpus/`](train/corpus/). Full objectives, hyperparameters, service
placement, and recovery options are documented in
[Technical Details](docs/TECHNICAL_DETAILS.md).

<details>
<summary><b>Evaluate and select the best checkpoint</b></summary>

```bash
export WORKDIR="$PWD"
export SINGLE_COMBO_SPEC="qwen06_qwen8b|$PWD/outputs/router|Qwen/Qwen3-0.6B|Qwen/Qwen3-8B|1|1"
export CKPT_MODE=all

sbatch train/checkpoint_selection/evaluate_checkpoints.slurm
```

The selector writes wide TSV tables combining benchmark quality and router
usage statistics.

</details>

## 🔬 More Experiments

| Experiment | Location | What it measures |
|---|---|---|
| SLM/LLM and speculative baselines | [`experiments/baselines/`](experiments/baselines/) | Quality and decoding comparisons |
| Zero-shot transferability | [`experiments/transferability/`](experiments/transferability/) | Reusing the router with 14B, 32B, and 235B target models |
| Router case study | [`experiments/case_study/`](experiments/case_study/) | Color-coded model choices over generated spans |

```bash
# Baselines
sbatch experiments/baselines/evaluate_baselines.sh

# Transfer the unchanged router to larger target models
sbatch experiments/transferability/evaluate_transfer_14b_32b.slurm
sbatch experiments/transferability/evaluate_transfer_235b.slurm

# Visualize router decisions
python experiments/case_study/render_router_decisions.py --help
```

## 📁 Repository Structure

```text
.
├── two-engine-eval/              # Dual-vLLM evaluation pipeline
│   ├── router_policy.py          # Frozen backbone and routing policy
│   ├── generate_predictions.py   # Span-level inference entry point
│   ├── evaluate_router.slurm     # Service startup and evaluation
│   ├── setup_bench.sh            # Benchmark preparation
│   └── run_scores.sh             # Benchmark scoring
├── model/                        # Pretrained router
├── train/
│   ├── train_router.py
│   ├── checkpoint_selection/
│   └── corpus/
├── experiments/
│   ├── baselines/
│   ├── transferability/
│   └── case_study/
└── docs/
    └── TECHNICAL_DETAILS.md
```

## 📖 Documentation

- [Technical details and configuration reference](docs/TECHNICAL_DETAILS.md)
- [Training overview](train/README.md)
- [Corpus preprocessing](train/corpus/README.md)
- [Checkpoint selection](train/checkpoint_selection/README.md)
- [Pretrained router files](model/qwen3-0.6b-to-8b-step-150/README.md)

## 🙌 Acknowledgements

Comb-Jellies builds on public model implementations, vLLM serving, and
open-source benchmark evaluators. Third-party licenses are included alongside
the corresponding code.
