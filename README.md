<div align="center">

  <h1>Comb-Jellies</h1>
  <h3>Quality-Aware Span-Level Routing Between Small and Large Language Models</h3>

</div>

Comb-Jellies combines small and large language models by learning **which model
to use and how many tokens it should generate** at each step. The router balances
response quality with large-model token usage.

<p align="center">
  <img src="assets/comb_jellies_overview.svg" width="100%" alt="Comb-Jellies span-level routing overview"/>
</p>

## 🛠️ Environment Setup

Use Python 3.11 with CUDA-enabled PyTorch:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The provided launchers use Slurm and an Apptainer image containing vLLM:

```bash
export IMG_VLLM=/path/to/vllm-openai.sif
```

Run the following commands from the repository root. See
[Technical Details](docs/TECHNICAL_DETAILS.md) for GPU requirements and configuration.

## 🚀 Quick Start

Download the model pair and assemble the pretrained router:

```bash
huggingface-cli download Qwen/Qwen3-0.6B
huggingface-cli download Qwen/Qwen3-8B
bash model/qwen3-0.6b-to-8b-step-150/assemble.sh
```

Prepare GSM8K and run evaluation:

```bash
BENCHMARKS=gsm8k bash two-engine-eval/setup_bench.sh
mkdir -p logs
TASKS=gsm8k sbatch two-engine-eval/evaluate_router.slurm
```

The launcher starts the small and large vLLM model servers, generates routed
responses, and scores them. Predictions and scores are saved under `bench_data/`.

## 📚 Usage

### 1. 💬 Run Mixed Inference

With both vLLM servers running, use the prediction entry point:

```bash
export SLM_MODEL=Qwen/Qwen3-0.6B
export LLM_MODEL=Qwen/Qwen3-8B
export SLM_BASE_URL=http://localhost:8002/v1/completions
export LLM_BASE_URL=http://localhost:8001/v1/completions

python two-engine-eval/generate_predictions.py \
  --router_ckpt model/qwen3-0.6b-to-8b-step-150/router_checkpoint_step_150.pt \
  --task gsm8k
```

Use `--help` for generation options.

### 2. 📊 Benchmark Performance

The evaluation pipeline supports GSM8K, HumanEval, and IFEval:

```bash
BENCHMARKS=gsm8k,humaneval,ifeval bash two-engine-eval/setup_bench.sh
TASKS=all sbatch two-engine-eval/evaluate_router.slurm
```

Set `FORCE_ACTION=slm` or `FORCE_ACTION=llm` to evaluate a single model.
See [Experiments](experiments/README.md) for baselines, transfer evaluation,
and routing visualizations.

### 3. 🧪 Train Your Own Router

Download the reward model and launch training:

```bash
huggingface-cli download Skywork/Skywork-Reward-V2-Qwen3-8B
export RM_MODEL=Skywork/Skywork-Reward-V2-Qwen3-8B
sbatch train/train_qwen3_router.slurm
```

See [Training](train/README.md) for the training workflow,
[Corpus Preparation](train/corpus/README.md) for data processing, and
[Checkpoint Selection](train/checkpoint_selection/README.md) for evaluating
saved checkpoints.

## 🔗 Pretrained Routers

| Small Language Model | Large Language Model | Router |
|---|---|---|
| Qwen3-0.6B | Qwen3-8B | [Step 150](model/qwen3-0.6b-to-8b-step-150/) |

## 🙌 Acknowledgements

Comb-Jellies builds on public model implementations, vLLM, and open-source
benchmark evaluators. Third-party licenses accompany the corresponding code.
