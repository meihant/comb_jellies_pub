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

Use Linux, an NVIDIA GPU with enough memory for both models (32 GB or more for
this FP16 example), and a CUDA toolkit compatible with the fork's PyTorch build.
Install the pinned `v1.4` source in Conda:

```bash
git clone https://github.com/meihant/comb_jellies_pub.git
cd comb_jellies_pub
conda create -n comb-jellies python=3.12 git -y
conda activate comb-jellies
python -m pip install --upgrade pip

mkdir -p dependencies
GIT_LFS_SKIP_SMUDGE=1 git clone --branch v1.4 --single-branch \
  https://github.com/meihant/vllm-duo.git dependencies/vllm-duo
git -C dependencies/vllm-duo checkout 5807d0b85c187b17706e5b739c202cd7c553192b
python -m pip install -e ./dependencies/vllm-duo
python -m pip install 'huggingface-hub[cli]>=0.28,<1' aiohttp requests regex numpy tqdm
```

The installation builds CUDA extensions. Run commands below from the repository
root. For the original HF environment, see [hf_eval](hf_eval/README.md).

## 🚀 Quick Start

### 1. Set up the mixed-inference service

Download the model pair and assemble the pretrained router:

```bash
huggingface-cli download Qwen/Qwen3-0.6B --local-dir outputs/models/Qwen3-0.6B
huggingface-cli download Qwen/Qwen3-8B --local-dir outputs/models/Qwen3-8B
bash model/qwen3-0.6b-to-8b/assemble.sh
mkdir -p outputs/vllm-dual
```

Start one OpenAI-compatible service using [vllm-duo `v1.4`](https://github.com/meihant/vllm-duo/tree/v1.4).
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

This demo generates one answer, then calls the fork's existing
[GSM8K evaluator](https://github.com/meihant/vllm-duo/blob/5807d0b85c187b17706e5b739c202cd7c553192b/tests/evals/gsm8k/gsm8k_eval.py)
on the first 32 test questions, with **up to 512 generated tokens per question**,
matching `hf_eval` (`--max_new_tokens` / `GEN_MAX_NEW_TOKENS`). The code below is also available as
[demo_gsm8k.py](demo_gsm8k.py); run it with
`python demo_gsm8k.py`:

```python
import json
import sys
from pathlib import Path

import requests

# Reuse the evaluation code from the pinned v1.4 checkout.
sys.path.insert(0, str(Path("dependencies/vllm-duo/tests/evals/gsm8k").resolve()))
from gsm8k_eval import evaluate_gsm8k

base_url = "http://127.0.0.1:8000"
requests.get(f"{base_url}/health", timeout=10).raise_for_status()

# A single mixed-model response also warms up the service before measurement.
response = requests.post(
    f"{base_url}/v1/completions",
    json={
        "model": "comb-jellies",
        "prompt": "Question: A shop has 12 apples and sells 5. How many remain?\nAnswer:",
        "temperature": 0.0,
        "max_tokens": 512,
        "seed": 42,
    },
    timeout=600,
)
response.raise_for_status()
print(response.json()["choices"][0]["text"])

metrics = evaluate_gsm8k(
    num_questions=32,
    num_shots=0,
    max_tokens=512,
    host="http://127.0.0.1",
    port=8000,
    temperature=0.0,
    seed=42,
)
print(f"GSM8K accuracy: {metrics['accuracy']:.2%}")
print(f"Invalid answers: {metrics['invalid_rate']:.2%}")
print(f"Output throughput: {metrics['tokens_per_second']:.2f} tokens/s")
print(f"Request throughput: {metrics['questions_per_second']:.2f} questions/s")
print(f"Total evaluation time: {metrics['latency']:.2f} s")
output = Path("outputs/vllm-dual/gsm8k.json")
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(metrics, indent=2) + "\n")
```

Quality is the upstream numeric-answer exact match. Speed is total completion
tokens / evaluation wall time, including HTTP, queueing, prefill, and decoding;
startup and dataset download are excluded. `latency` is total evaluation time.
Check API errors and invalid answers before interpreting scores. Set
`num_questions=1319` for the full test split; use identical settings and hardware
for comparisons (this service allows four active sequences).

## 🧪 Train Your Own Router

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

## 🙌 Acknowledgements

Comb-Jellies builds on public model implementations, vLLM, and open-source
benchmark evaluators. Third-party licenses accompany the corresponding code.

## Citation

**Comb Jellies: Efficient LLM Inference via Adaptive Span-Level Collaborative Decoding**

Accepted at the **AAAI Conference on Artificial Intelligence (AAAI 2027)**.

Meihan Tong<sup>1,2,*</sup>, Shuai Wang<sup>3</sup>, Johan de Aguas<sup>2</sup>

<sup>1</sup> Language Technology Group, Department of Informatics, University of Oslo.<br>
<sup>2</sup> Integreat – Norwegian Centre for Knowledge-driven Machine Learning, Department of Mathematics, University of Oslo.<br>
<sup>3</sup> Independent Researcher.

If you use Comb-Jellies in your research, please cite our paper:

```bibtex
@inproceedings{tong2027combjellies,
  title     = {{Comb Jellies}: Efficient {LLM} Inference via Adaptive Span-Level Collaborative Decoding},
  author    = {Tong, Meihan and Wang, Shuai and de Aguas, Johan},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027},
  note      = {Accepted for publication}
}
```
