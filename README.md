<div align="center">

  <h1>Comb-Jellies</h1>
  <h3>Quality-Aware Span-Level Routing Between Small and Large Language Models</h3>

</div>

Comb-Jellies combines small and large language models by learning **which model
to use and how many tokens it should generate** at each step. The router balances
response quality with large-model token usage.

<p align="center">
  <img src="archive/assets/comb_jellies_overview.svg" width="100%" alt="Comb-Jellies span-level routing overview"/>
</p>

## 🔗 Pretrained Routers

| Small Language Model | Large Language Model | Router Link |
|---|---|---|
| Qwen3-0.6B | Qwen3-8B | [🔗 Link](model/qwen3-0.6b-to-8b/) |

## 🛠️ Environment Setup

Use Linux, an NVIDIA GPU, and a driver compatible with CUDA 12.9. The following
uses the wheel-based environment from vllm-duo's working setup. Both models and
KV caches must fit in GPU memory (32 GB or more for the inference example).

```bash
git clone https://github.com/meihant/comb_jellies_pub.git
cd comb_jellies_pub
conda create -n comb-jellies python=3.12 git -y
conda activate comb-jellies
python -m pip install --upgrade pip
python -m pip install torch==2.9.0 torchvision==0.24.0 torchaudio==2.9.0 \
  --index-url https://download.pytorch.org/whl/cu129
mkdir -p dependencies
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/meihant/vllm-duo.git dependencies/vllm-duo
git -C dependencies/vllm-duo checkout 5807d0b85c187b17706e5b739c202cd7c553192b
python -m pip install vllm==0.11.2 -r dependencies/vllm-duo/requirements/build.txt -r requirements.txt
python -m pip download --no-deps vllm==0.11.2 --dest dependencies/wheels
VLLM_USE_PRECOMPILED=1 \
VLLM_PRECOMPILED_WHEEL_LOCATION="$(find "$PWD/dependencies/wheels" -name 'vllm-0.11.2-*.whl' -print -quit)" \
  python -m pip install --no-build-isolation --no-deps -e dependencies/vllm-duo
```

The fork revision is pinned for the span worker adapter. Use the same Conda
environment for training; no container is required by the training launcher.
Run commands below from the repository root.

## 🚀 Quick Start

### 1. Set up the mixed-inference service

Download the model pair and assemble the pretrained router:

```bash
huggingface-cli download Qwen/Qwen3-0.6B --local-dir outputs/models/Qwen3-0.6B
huggingface-cli download Qwen/Qwen3-8B --local-dir outputs/models/Qwen3-8B
bash model/qwen3-0.6b-to-8b/assemble.sh
mkdir -p outputs/vllm-dual
```

Start one OpenAI-compatible service using [vllm-duo](https://github.com/meihant/vllm-duo).
The small [adapter](vllm_span_router.py) reuses the HF router head and its learned
span lengths with the upstream dual-model worker and scheduler. Both models run
on GPU 0:

```bash
export CUDA_VISIBLE_DEVICES=0
export VLLM_USE_V1=1
export VLLM_ENABLE_V1_MULTIPROCESSING=1
export VLLM_ATTENTION_BACKEND=TRITON_ATTN
export PYTHONPATH="$PWD:$PWD/dependencies/vllm-duo${PYTHONPATH:+:$PYTHONPATH}"

python -m vllm.entrypoints.openai.api_server \
  --model outputs/models/Qwen3-0.6B \
  --served-model-name comb-jellies \
  --host 127.0.0.1 --port 8000 \
  --dtype half --seed 17 --generation-config vllm \
  --max-model-len 2048 --max-num-batched-tokens 2048 --max-num-seqs 4 \
  --block-size 16 --kv-cache-memory-bytes 2684354560 \
  --no-enable-prefix-caching --no-enable-chunked-prefill --no-async-scheduling \
  --worker-cls vllm_span_router.SpanWorker \
  --scheduler-cls vllm_dual.scheduler.DualScheduler \
  --additional-config '{"dual_model": {
    "enabled": true,
    "large_model": "outputs/models/Qwen3-8B",
    "mode": "lazy",
    "sync_forward_enabled": true,
    "router_checkpoint": "model/qwen3-0.6b-to-8b/router_checkpoint_step_150.pt",
    "router_large_threshold": 0.5,
    "trace_path": "outputs/vllm-dual/trace.jsonl"
  }}'
```

Keep the service running. In another terminal, activate `comb-jellies`, enter the
same repository root, and wait for `curl --fail http://127.0.0.1:8000/health` to
succeed before running the demo.

### 2. Run mixed inference and evaluate GSM8K

The demo uses Comb-Jellies generation settings: **512 output tokens, no thinking**
(`enable_thinking=False`), greedy decoding, and seed 42. It warms up the service,
then evaluates the first 32 GSM8K test questions using the copied
[Canary scoring code](inference/gsm8k_scoring.py):

```bash
python demo_gsm8k.py --num-questions 32
# Full test split:
python demo_gsm8k.py --num-questions 1319
```

The runnable inference and evaluation code is in [demo_gsm8k.py](demo_gsm8k.py).
Results include accuracy, unknown-answer rate, output tokens/s, questions/s,
and evaluation wall time. Full responses, finish reasons, and per-question
grades are saved under `outputs/vllm-dual/`.

Canary compares exact numeric values from final-answer markers or the last
numeric line. For length-truncated output it grades the last number. The
no-think adapter supplies an empty thinking boundary to the scorer only;
it preserves the actual generated text. Unknown answers count as wrong.
See [scoring details](inference/README.md). Requests are sequential; throughput
includes HTTP, prefill, and decoding, excluding model loading, warm-up, and data
download. Compare scores and speed only under matching settings.

## 🧪 Train Your Own Router

Download the reward model and launch training:

```bash
huggingface-cli download Skywork/Skywork-Reward-V2-Qwen3-8B
export RM_MODEL=Skywork/Skywork-Reward-V2-Qwen3-8B
export SLM_MODEL="$PWD/outputs/models/Qwen3-0.6B"
export LLM_MODEL="$PWD/outputs/models/Qwen3-8B"
mkdir -p logs
sbatch train/train_qwen3_router.slurm
```

See [Training](train/README.md) for the training workflow,
[Corpus Preparation](train/corpus/README.md) for data processing, and
[Checkpoint Selection](train/checkpoint_selection/README.md) for evaluating
saved checkpoints.

## 🙌 Acknowledgements

Comb-Jellies builds on public model implementations, vLLM, and open-source
benchmark evaluators. Third-party licenses accompany the corresponding code.

## Citation

```bibtex
@inproceedings{tong2027combjellies,
  title     = {{Comb Jellies}: Efficient {LLM} Inference via Adaptive Span-Level Collaborative Decoding},
  author    = {Tong, Meihan and Wang, Shuai and de Aguas, Johan},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027},
  note      = {Accepted for publication}
}
```
