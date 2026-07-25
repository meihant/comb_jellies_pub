# Comb-Jellies

Comb-Jellies learns a span-level router that alternates between a small
language model (SLM) and a large language model (LLM) while generating one
answer. This release contains the main quality-evaluation pipeline at the
repository root, the latest V2 training and checkpoint-selection code under
`train/`, the Qwen3-0.6B-to-Qwen3-8B step-150 V1 checkpoint under `model/`,
and secondary experiments under `experiments/`.

## Repository layout

```text
.
├── big_router_span_level_v2.py       # Router policy used by evaluation
├── generate_predictions.py           # Main benchmark inference entry point
├── run_main_evaluation.slurm          # Main quality evaluation
├── setup_bench.sh / run_scores.sh     # Benchmark setup and scoring
├── bench_data/                        # Benchmark prompts/gold data and evaluators
├── model/                             # Published router checkpoint
├── train/
│   ├── router_train_v2.py             # Latest V2 trainer
│   ├── run_train_v2.slurm             # Two-node training launcher
│   ├── side-eval/                     # V2 checkpoint selection
│   └── corpus/                        # Corpus preprocessing and released queries
└── experiments/
    ├── baselines/
    ├── zero-shot-transferability/
    └── case-study/
```

## GPU requirements

The provided launchers reproduce the resource layout used by the code. GPU
memory is the binding constraint; CPU and RAM values can be reduced after
profiling on another system.

| Workflow | GPUs | Recommended GPU memory | Layout |
|---|---:|---:|---|
| Main 0.6B/8B quality evaluation | 4 | at least 40 GB each | GPU 0: 8B vLLM, GPU 1: 0.6B vLLM, GPU 2: optional reward/judge, GPU 3: router client |
| V2 checkpoint side-evaluation | 4 | at least 40 GB each | same as main evaluation |
| V2 router training | 8 across 2 nodes | at least 80 GB each recommended | node 1: 2 GPUs for 8B vLLM, 1 for 0.6B vLLM, 1 for reward model; node 2: 4 router GPUs |
| Qwen3-14B transfer | 4 | at least 40 GB each | one GPU for 14B when it fits, one for 0.6B, one router client, one spare/judge |
| Qwen3-32B transfer | 4 | at least 80 GB each | two-way tensor parallel for 32B, one for 0.6B, one router client |
| Qwen3-235B-A22B transfer | cluster dependent | 80 GB-class GPUs | set tensor parallelism according to the local serving stack |

Training uses a two-node Slurm job because model serving and router
optimization run concurrently. The main evaluation does not require the
reward model unless reward-based sanity checks are enabled.

## Installation

Python 3.11 and a recent CUDA/PyTorch stack are recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The Slurm launchers use Apptainer for vLLM by default. Set `IMG_VLLM` to a
vLLM OpenAI-compatible image available on your system. If vLLM is installed
directly, replace the small `apptainer exec` wrapper in the launcher with the
same `python -m vllm.entrypoints.openai.api_server` command.

## Models

Download or allow Hugging Face to cache these models:

```bash
huggingface-cli download Qwen/Qwen3-0.6B
huggingface-cli download Qwen/Qwen3-8B
huggingface-cli download Skywork/Skywork-Reward-V2-Qwen3-8B
```

The reward model is needed for training, not ordinary router inference.
Override `SLM_MODEL`, `LLM_MODEL`, and `RM_MODEL` with local paths if the
models are pre-downloaded. Some gated models require `HF_TOKEN`.

Reassemble the published router checkpoint:

```bash
bash model/qwen3-0.6b-to-8b-step150-v1/assemble.sh
```

The script verifies the checkpoint SHA256 after joining its GitHub-compatible
parts.

## Main router inference and quality evaluation

Prepare benchmark inputs once:

```bash
BENCHMARKS=gsm8k,humaneval,ifeval,mmlu_pro bash setup_bench.sh
```

Run the main experiment:

```bash
export IMG_VLLM=/path/to/vllm-openai.sif
export SLM_MODEL=Qwen/Qwen3-0.6B
export LLM_MODEL=Qwen/Qwen3-8B
export ROUTER_CKPT=model/qwen3-0.6b-to-8b-step150-v1/grpo_switch_len_policy_150.pt
export TASKS=gsm8k,humaneval,ifeval,mmlu_pro
sbatch run_main_evaluation.slurm
```

`FORCE_ACTION=router` runs Comb-Jellies. Use `FORCE_ACTION=slm` or
`FORCE_ACTION=llm` for controlled pure-model comparisons. Generated answers,
scores, LLM-token ratios, switch ratios, and requested span lengths are saved
under the configured output directory.

## Training

The released training query file is
`train/corpus/train_queries.txt`. See `train/corpus/README.md` to rebuild it.

```bash
export IMG_VLLM=/path/to/vllm-openai.sif
export SLM_MODEL=Qwen/Qwen3-0.6B
export LLM_MODEL=Qwen/Qwen3-8B
export RM_MODEL=Skywork/Skywork-Reward-V2-Qwen3-8B
export OUTPUT_DIR="$PWD/outputs/router_v2"
sbatch train/train_qwen3_0.6b_8b.slurm
```

The launcher starts the three model services and executes
`train/router_train_v2.py`. Important hyperparameters are exposed as
environment variables in the launcher, including `LAMBDA_LLM_COST`,
`MODEL_ENTROPY_COEF`, `LENGTH_ENTROPY_COEF`, `MAX_PIECE_TOKENS`, `LR`,
`GROUP_SIZE`, `PIPELINE_MICRO_N`, and `UPDATE_MICROS`.

To choose a checkpoint with the latest V2 evaluator:

```bash
export WORKDIR="$PWD"
export IMG_VLLM=/path/to/vllm-openai.sif
export SINGLE_COMBO_SPEC="qwen06_qwen8b|$PWD/outputs/router_v2|Qwen/Qwen3-0.6B|Qwen/Qwen3-8B|1|1"
export CKPT_MODE=all
sbatch train/side-eval/evaluate_checkpoints_v2.slurm
```

The evaluator writes wide TSV summaries that combine benchmark quality with
router usage statistics.

## Secondary experiments

- `experiments/baselines/` contains pure-model and speculative-decoding
  baselines.
- `experiments/zero-shot-transferability/` evaluates the unchanged step-150
  router with larger target LLMs.
- `experiments/case-study/` visualizes token spans and router decisions for
  qualitative examples.

All paths and scheduler-specific choices are configurable. No institution,
cluster account, private filesystem path, token, or internal endpoint is
embedded in this release.

