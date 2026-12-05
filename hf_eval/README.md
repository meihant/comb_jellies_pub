# Hugging Face Router Evaluation

The original evaluation pipeline runs the span router with Hugging Face
Transformers and generates text through two vLLM servers. It supports the
pretrained router checkpoint. Run commands from the repository root.

[Back to the main README](../README.md)

## Environment Setup

Use Python 3.11 with CUDA-enabled PyTorch:

```bash
conda create -n comb-jellies-hf python=3.11 -y
conda activate comb-jellies-hf
pip install -r requirements.txt
```

The provided launchers use Slurm and an Apptainer image containing vLLM:

```bash
export IMG_VLLM=/path/to/vllm-openai.sif
```

Run the following commands from the repository root. See
[Technical Details](../docs/TECHNICAL_DETAILS.md) for GPU requirements and configuration.

## Quick Start

Download the model pair and assemble the pretrained router:

```bash
huggingface-cli download Qwen/Qwen3-0.6B
huggingface-cli download Qwen/Qwen3-8B
bash model/qwen3-0.6b-to-8b-step-150/assemble.sh
```

Prepare GSM8K and run evaluation:

```bash
BENCHMARKS=gsm8k bash hf_eval/setup_bench.sh
mkdir -p logs
TASKS=gsm8k sbatch hf_eval/evaluate_router.slurm
```

The launcher starts the small and large vLLM model servers, generates routed
responses, and scores them. Predictions and scores are saved under `bench_data/`.

## Run Mixed Inference

With both vLLM servers running, use the prediction entry point:

```bash
export SLM_MODEL=Qwen/Qwen3-0.6B
export LLM_MODEL=Qwen/Qwen3-8B
export SLM_BASE_URL=http://localhost:8002/v1/completions
export LLM_BASE_URL=http://localhost:8001/v1/completions

python hf_eval/generate_predictions.py \
  --router_ckpt model/qwen3-0.6b-to-8b-step-150/router_checkpoint_step_150.pt \
  --task gsm8k
```

Use `--help` for generation options.

## Evaluation

The evaluation pipeline supports GSM8K, HumanEval, and IFEval:

```bash
BENCHMARKS=gsm8k,humaneval,ifeval bash hf_eval/setup_bench.sh
TASKS=all sbatch hf_eval/evaluate_router.slurm
```

Set `FORCE_ACTION=slm` or `FORCE_ACTION=llm` to evaluate a single model.
See [Experiments](../experiments/README.md) for baselines, transfer evaluation,
and routing visualizations.
