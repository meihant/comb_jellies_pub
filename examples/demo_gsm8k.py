"""Run mixed inference and upstream GSM8K evaluation from the repository root."""

import json
import sys
from pathlib import Path

import requests

# Reuse the evaluation code from the pinned v1.1 checkout.
sys.path.insert(0, str(Path("dependencies/vllm-dual-model/tests/evals/gsm8k").resolve()))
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
