# Comb-Jellies Technical Details

[← Back to the main README](../../README.md)

This document contains the full environment, evaluation, training,
checkpoint-selection, resource, and troubleshooting reference.

## Method

Comb-Jellies combines a small language model (SLM) and a large language model
(LLM) within a single response. A learned router selects both **which model
generates next** and **how many tokens it generates**, allowing the system to
use the LLM selectively while retaining much of the SLM's efficiency.

This repository provides:

- span-level router inference with OpenAI-compatible vLLM servers;
- the router checkpoint for Qwen3-0.6B and Qwen3-8B;
- quality evaluation on GSM8K, HumanEval, and IFEval;
- router training and checkpoint-selection code;
- baseline, transferability, and case-study experiments.

## Quick Start

### 1. Install the environment

Python 3.11 and a recent CUDA/PyTorch stack are recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The provided launchers run vLLM inside Apptainer. Set `IMG_VLLM` to a local
vLLM OpenAI-compatible image:

```bash
export IMG_VLLM=/path/to/vllm-openai.sif
```

If vLLM is installed directly, use the same
`python -m vllm.entrypoints.openai.api_server` commands without the
`apptainer exec` wrapper.

### 2. Download the base models

The main configuration uses:

```bash
huggingface-cli download Qwen/Qwen3-0.6B
huggingface-cli download Qwen/Qwen3-8B
```

Training additionally requires:

```bash
huggingface-cli download Skywork/Skywork-Reward-V2-Qwen3-8B
```

Model IDs can be replaced with local paths through `SLM_MODEL`, `LLM_MODEL`,
and `RM_MODEL`. Set `HF_TOKEN` when a selected model requires authentication.

### 3. Reassemble the router checkpoint

The pretrained router checkpoint is split into GitHub-compatible parts. Reassemble and
verify it with:

```bash
bash model/qwen3-0.6b-to-8b/assemble.sh
```

This creates:

```text
model/qwen3-0.6b-to-8b/router_checkpoint_step_150.pt
```

### 4. Prepare the benchmarks

```bash
BENCHMARKS=gsm8k,humaneval,ifeval bash hf_eval/setup_bench.sh
```

### 5. Run the main quality evaluation

```bash
export SLM_MODEL=Qwen/Qwen3-0.6B
export LLM_MODEL=Qwen/Qwen3-8B
export ROUTER_CKPT=model/qwen3-0.6b-to-8b/router_checkpoint_step_150.pt
export TASKS=gsm8k,humaneval,ifeval

sbatch hf_eval/evaluate_router.slurm
```

Use `FORCE_ACTION` to select the evaluated system:

```bash
export FORCE_ACTION=router  # Comb-Jellies
export FORCE_ACTION=slm     # SLM-only baseline
export FORCE_ACTION=llm     # LLM-only baseline
```

## How It Works

Comb-Jellies separates routing from text generation:

1. The SLM and LLM are served independently through OpenAI-compatible vLLM
   completion endpoints.
2. The router backbone runs locally with Hugging Face Transformers and
   incrementally tracks the current prompt and partial answer.
3. At each routing step, the policy predicts:
   - a model action: SLM or LLM;
   - a conditional span length from `1` to `MAX_PIECE_TOKENS`.
4. The selected vLLM server generates that span.
5. The generated span updates the router state, and routing continues until
   the response ends or reaches the token budget.

During evaluation, the router is frozen and normally uses greedy decisions.
During training, actions are sampled and optimized using reward-model quality
scores together with an explicit LLM-token usage objective.

## Quality Evaluation

The public quality pipeline supports:

| Benchmark | Capability | Metric |
|---|---|---|
| GSM8K | Mathematical reasoning | Exact-match accuracy |
| HumanEval | Code generation | Pass@1 |
| IFEval | Instruction following | Strict/loose constraint accuracy |

The main entry point is `hf_eval/evaluate_router.slurm`. It starts:

- one vLLM server for the LLM;
- one vLLM server for the SLM;
- the local router inference client;
- an optional reward service only when reward-based sanity checks are enabled.

Generated responses are written under `bench_data/`. `hf_eval/run_scores.sh` invokes
the task-specific evaluators and writes summaries under `bench_data/results/`.

Useful evaluation variables:

| Variable | Default | Description |
|---|---|---|
| `TASKS` | `gsm8k,humaneval,ifeval` | Benchmarks to run |
| `ROUTER_CKPT` | included pretrained checkpoint | Router checkpoint path |
| `FORCE_ACTION` | `router` | `router`, `slm`, or `llm` |
| `MAX_PIECE_TOKENS` | `5` | Maximum routed span length |
| `FORCE_PIECE_LEN` | `-1` | `-1` uses the learned span policy |
| `GEN_BATCH_SIZE` | `512` | Prediction batch size |
| `GEN_MAX_NEW_TOKENS` | `512` | Per-example generation budget |

## Training the Router

The training corpus and its preprocessing programs are under `train/corpus/`.
The released query-only corpus is:

```text
train/corpus/train_queries.txt
```

Launch the published Qwen3-0.6B/Qwen3-8B configuration with:

```bash
export IMG_VLLM=/path/to/vllm-openai.sif
export SLM_MODEL=Qwen/Qwen3-0.6B
export LLM_MODEL=Qwen/Qwen3-8B
export RM_MODEL=Skywork/Skywork-Reward-V2-Qwen3-8B
export OUTPUT_DIR="$PWD/outputs/router"

sbatch train/train_qwen3_router.slurm
```

The launcher starts the SLM, LLM, and reward-model services before executing
`train/train_router.py`.

Important training variables:

| Variable | Description |
|---|---|
| `PIPELINE_MICRO_N` | Number of queries processed per micro-step |
| `UPDATE_MICROS` | Gradient-accumulation micro-steps per update |
| `GROUP_SIZE` | Rollouts sampled for each query |
| `MAX_PIECE_TOKENS` | Largest action span predicted by the router |
| `LAMBDA_LLM_COST` | Weight of the LLM-token usage objective |
| `MODEL_ENTROPY_COEF` | Entropy regularization for model selection |
| `LENGTH_ENTROPY_COEF` | Entropy regularization for span selection |
| `GRPO_CLIP_EPS` | Policy clipping range |
| `GRPO_EPOCHS` | Optimization passes over each rollout batch |
| `LR` | Router learning rate |

## Selecting a Checkpoint

The checkpoint-selection pipeline evaluates every saved router checkpoint and
combines task quality with routing statistics:

```bash
export WORKDIR="$PWD"
export IMG_VLLM=/path/to/vllm-openai.sif
export SINGLE_COMBO_SPEC="qwen06_qwen8b|$PWD/outputs/router|Qwen/Qwen3-0.6B|Qwen/Qwen3-8B|1|1"
export CKPT_MODE=all

sbatch train/checkpoint_selection/evaluate_checkpoints.slurm
```

`CKPT_MODE` accepts:

- `all`: evaluate every numbered checkpoint;
- `latest`: evaluate the checkpoint with the largest step number;
- `path`: evaluate the file specified by `CKPT_PATH`.

The pipeline produces TSV summaries containing benchmark scores, LLM-token
ratios, switch ratios, and average routed span lengths.

## Additional Experiments

### Baselines

`archive/experiments/baselines/` contains pure-model generation and speculative
decoding benchmarks.

```bash
sbatch archive/experiments/baselines/evaluate_baselines.sh
```

### Zero-shot transferability

`archive/experiments/transferability/` evaluates the unchanged router after replacing
the target LLM with Qwen3-14B, Qwen3-32B, or Qwen3-235B-A22B.

```bash
sbatch archive/experiments/transferability/evaluate_transfer_14b_32b.slurm
sbatch archive/experiments/transferability/evaluate_transfer_235b.slurm
```

### Case study

`archive/experiments/case_study/render_router_decisions.py` renders routed spans with
different colors for qualitative analysis.

## GPU Requirements

GPU memory is the primary constraint. CPU and host-memory requests can be
adjusted for the local cluster.

| Workflow | Recommended resources | Service layout |
|---|---|---|
| Main 0.6B/8B evaluation | 4 GPUs, at least 40 GB each | 8B server, 0.6B server, router client, optional service/spare GPU |
| Checkpoint selection | 4 GPUs, at least 40 GB each | Same as main evaluation |
| Router training | 8 GPUs across 2 nodes, 80 GB each recommended | Node 1 serves SLM/LLM/reward model; node 2 trains the router |
| 14B transfer | 4 GPUs, at least 40 GB each | 14B server, 0.6B server, router client, spare GPU |
| 32B transfer | 4 GPUs, at least 80 GB each | Two-way tensor parallel for 32B, one SLM GPU, one router GPU |
| 235B-A22B transfer | Hardware dependent | Configure tensor parallelism for the local serving stack |

## Repository Layout

```text
.
├── hf_eval/              # Dual-vLLM evaluation pipeline
│   ├── router_policy.py          # Frozen backbone and routing policy
│   ├── generate_predictions.py   # Span-level inference entry point
│   ├── evaluate_router.slurm     # Service startup and evaluation
│   ├── setup_bench.sh            # Benchmark preparation
│   └── run_scores.sh             # Benchmark scoring
├── bench_data/                        # Benchmark data and evaluators
├── model/                             # Published router checkpoint parts
├── train/
│   ├── train_router.py                # Router training implementation
│   ├── launch_training.slurm          # Model services and trainer launcher
│   ├── train_qwen3_router.slurm       # Published training configuration
│   ├── checkpoint_selection/          # Checkpoint evaluation pipeline
│   └── corpus/                        # Corpus and preprocessing programs
└── archive/
    ├── assets/
    ├── docs/
    └── experiments/
        ├── baselines/
        ├── transferability/
        └── case_study/
```

## Troubleshooting

### A model server does not become healthy

Check the corresponding log under `logs/`, confirm that the requested model
fits in GPU memory, and reduce `VLLM_MAX_NUM_SEQS` or
`VLLM_MAX_NUM_BATCHED_TOKENS` when necessary.

### The router checkpoint cannot be loaded

Confirm that:

- all four checkpoint parts were downloaded;
- `assemble.sh` completed its SHA256 check;
- `MAX_PIECE_TOKENS` matches the checkpoint's span-length head;
- the SLM tokenizer matches the model pair used for router training.

### Evaluation runs out of memory

Reduce `GEN_BATCH_SIZE` first. For model-server memory pressure, reduce
`VLLM_MAX_NUM_SEQS` and `VLLM_MAX_NUM_BATCHED_TOKENS`. For larger LLMs,
increase tensor parallelism.

## Acknowledgements

This repository uses public model implementations and benchmark evaluators
from their respective upstream projects. See the included third-party
licenses for details.
