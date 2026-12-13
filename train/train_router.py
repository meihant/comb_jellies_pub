#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Comb Jelly training with a multi-GPU local incremental router.

Key design:
  - No torch.nn.DataParallel.
  - Each router GPU owns one state group and one frozen router backbone copy.
  - Router backbone uses local HF past_key_values for incremental updates.
  - PIPELINE_MICRO_N is the real query batch size per micro-step.
  - UPDATE_MICROS controls gradient accumulation before one optimizer update.
  - The trainable router head is kept on the first router device.
  - Frozen backbone features are gathered from router GPUs to the head device.

Recommended first run:
  unset BATCH_SIZE
  export PIPELINE_MICRO_N=128
  export UPDATE_MICROS=4
  export GROUP_SIZE=4
  export MAX_QUERY_LEN=512
  export MAX_NEW_TOKENS=512
  export TRAIN_QUESTIONS_PATH=train/corpus/train_queries.txt
  export ROUTER_DEVICES=0,1,2,3
  export ROUTER_NUM_LAYERS=-1
  export RM_BATCH_SIZE=16
"""

import os
import time
import random
import functools
import builtins
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Tuple

import requests
import torch
import torch.nn as nn
from torch.distributions import Categorical
from transformers import AutoTokenizer, AutoModelForCausalLM

print = functools.partial(builtins.print, flush=True)


def env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    return int(value)


def env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None:
        return default
    return float(value)


def parse_router_devices(value: str) -> List[int]:
    s = (value or "").strip().lower()
    if s in {"", "-1", "none", "no", "false", "off"}:
        return []
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def load_causal_lm_local(model_name: str, dtype):
    kwargs = {"local_files_only": True, "trust_remote_code": True}
    try:
        return AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype, **kwargs)
    except TypeError:
        return AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype, **kwargs)


def find_transformer_layers(model: nn.Module):
    candidates = [
        ("model", "layers"),
        ("transformer", "h"),
        ("gpt_neox", "layers"),
        ("model", "decoder", "layers"),
    ]
    for path in candidates:
        obj = model
        ok = True
        for name in path[:-1]:
            if not hasattr(obj, name):
                ok = False
                break
            obj = getattr(obj, name)
        if not ok:
            continue
        attr = path[-1]
        if hasattr(obj, attr):
            layers = getattr(obj, attr)
            if isinstance(layers, nn.ModuleList) or isinstance(layers, list):
                return obj, attr, layers
    return None, None, None


def truncate_router_layers(model: nn.Module, num_layers: int) -> nn.Module:
    if num_layers is None or num_layers < 0:
        print("[Router] Layer truncation disabled.")
        return model
    parent, attr, layers = find_transformer_layers(model)
    if layers is None:
        print("[Router Warning] Could not find transformer layers; skip truncation.")
        return model
    total_layers = len(layers)
    if num_layers >= total_layers:
        print(f"[Router] Requested {num_layers} layers, model has {total_layers}; no truncation.")
        return model
    setattr(parent, attr, nn.ModuleList(list(layers)[:num_layers]))
    if hasattr(model, "config"):
        for key in ["num_hidden_layers", "n_layer", "num_layers"]:
            if hasattr(model.config, key):
                try:
                    setattr(model.config, key, num_layers)
                except Exception:
                    pass
    print(f"[Router] Truncated router backbone layers: {total_layers} -> {num_layers}")
    return model


def build_prompt_for_generate(enable_thinking, tokenizer, query: str, partial_answer: str) -> str:
    messages = [{"role": "user", "content": query}]
    try:
        base_prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        base_prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    return base_prompt + partial_answer


def get_batch_queries(queries: List[str], micro_step_idx: int, batch_size: int) -> List[str]:
    n = len(queries)
    start = ((micro_step_idx - 1) * batch_size) % n
    end = start + batch_size
    if start == 0:
        random.shuffle(queries)
    if end <= n:
        return queries[start:end]
    return queries[start:] + queries[: end - n]


@dataclass
class Config:
    enable_thinking: bool = env_bool("ENABLE_THINKING", False)

    llm_base_url: str = os.getenv("LLM_BASE_URL", "http://localhost:8001/v1/completions")
    slm_base_url: str = os.getenv("SLM_BASE_URL", "http://localhost:8002/v1/completions")
    rm_base_url: str = os.getenv("RM_BASE_URL", f"http://localhost:{os.getenv('RM_PORT', '8003')}/score")

    # Keep one source of truth with the Slurm script.
    # SLM_MODEL and LLM_MODEL are used by both the vLLM servers and this trainer.
    slm_model_name: str = os.getenv(
        "SLM_MODEL",
        "Qwen/Qwen3-0.6B",
    )
    llm_model_name: str = os.getenv(
        "LLM_MODEL",
        "Qwen/Qwen3-8B",
    )
    tokenizer_name: str = os.getenv(
        "SLM_MODEL",
        "Qwen/Qwen3-0.6B",
    )

    max_query_len: int = env_int("MAX_QUERY_LEN", 512)
    max_new_tokens: int = env_int("MAX_NEW_TOKENS", 512)
    # Max tokens generated by the selected model in one router decision/span.
    max_piece_tokens: int = env_int("MAX_PIECE_TOKENS", 5)

    train_questions_path: Optional[str] = os.getenv("TRAIN_QUESTIONS_PATH", "train/corpus/train_queries.txt")#"train/corpus/train_queries.txt")
    max_train_questions: int = env_int("MAX_TRAIN_QUESTIONS", 100_000)

    # PIPELINE_MICRO_N is the real query batch size per micro-step.
    pipeline_micro_n: int = env_int("PIPELINE_MICRO_N", 64)#128
    # Number of micro-steps accumulated before one optimizer update.
    update_micros: int = env_int("UPDATE_MICROS", 8)#4
    group_size: int = env_int("GROUP_SIZE", 4)
    # TOTAL_STEPS is the number of optimizer updates.
    #TOTAL_STEPS × PIPELINE_MICRO_N × UPDATE_MICROS
    total_steps: int = env_int("TOTAL_STEPS", 150)

    lr: float = env_float("LR", 1e-4)
    max_grad_norm: float = env_float("MAX_GRAD_NORM", 1.0)
    adv_clip: float = env_float("ADV_CLIP", 5.0)
    adv_scale: float = env_float("ADV_SCALE", 1.0)

    w_quality: float = env_float("W_QUALITY", 1.0)
    w_llm_usage: float = env_float("W_LLM_USAGE", 0.8)#0.1,0.1,0.2,0.1,0.1,2.0
    w_switch: float = env_float("W_SWITCH", 0.0)#0.0,0.05,0.01,0.01,0.05,0.3
    entropy_coef: float = env_float("ENTROPY_COEF", 0.01)
    quality_std_floor: float = env_float("QUALITY_STD_FLOOR", 1e-3)

    router_devices: str = os.getenv("ROUTER_DEVICES", "")
    router_num_layers: int = env_int("ROUTER_NUM_LAYERS", -1)
    router_prefill_max_len: int = env_int("ROUTER_PREFILL_MAX_LEN", -1)

    request_timeout: float = env_float("ROUTER_REQUEST_TIMEOUT", 300.0)
    generation_workers: int = env_int("GENERATION_WORKERS", 2)
    rm_batch_size: int = env_int("RM_BATCH_SIZE", 128)
    parallel_router_shards: bool = env_bool("PARALLEL_ROUTER_SHARDS", True)

    start_from_checkpoint: bool = env_bool("START_FROM_CHECKPOINT", False)
    load_pt: str = os.getenv("LOAD_PT", "")
    save_pt: str = os.getenv("SAVE_PT", "outputs/router/router_checkpoint.pt")
    save_every: int = env_int("SAVE_EVERY", 10)

    log_interval: int = env_int("LOG_INTERVAL", 1)
    rollout_log_interval: int = env_int("ROLLOUT_LOG_INTERVAL", 0)
    profile_cuda_memory: bool = env_bool("PROFILE_CUDA_MEMORY", False)


class VLLMOpenAIBatchClient:
    def __init__(self, base_url: str, model_name: str, api_key: Optional[str] = None, timeout: float = 300.0):
        self.base_url = base_url
        self.model_name = model_name
        self.api_key = api_key
        self.timeout = timeout
        self.session = requests.Session()

    def _headers(self):
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def generate_batch(self, prompts: List[str], max_new_tokens: int = 1, temperature: float = 0.6, top_p: float = 0.95, top_k: int = 20) -> List[str]:
        """Call the vLLM OpenAI-compatible completions endpoint robustly.

        Important fix:
          - Do NOT use a shared requests.Session here. This client is called from
            ThreadPoolExecutor, and a long-running shared keep-alive connection can
            become stale and fail with RemoteDisconnected.
          - Use Connection: close and retry transient connection errors.
        """
        safe_prompts = [p if p.strip() else " " for p in prompts]
        payload = {
            "model": self.model_name,
            "prompt": safe_prompts,
            "max_tokens": int(max_new_tokens),
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "stop": ["<|im_end|>", "<|endoftext|>"],
        }

        headers = self._headers()
        headers["Connection"] = "close"

        max_retries = env_int("VLLM_REQUEST_RETRIES", 8)
        last_err = None

        for attempt in range(1, max_retries + 1):
            try:
                # Fresh request instead of self.session.post(...): safer under threads
                # and long-running cross-node jobs.
                resp = requests.post(
                    self.base_url,
                    json=payload,
                    headers=headers,
                    timeout=(10, self.timeout),
                )

                if resp.status_code != 200:
                    print(f"[vLLM Error] model={self.model_name}")
                    print(f"[vLLM Error] url={self.base_url}")
                    print(f"[vLLM Error] status={resp.status_code}")
                    print(f"[vLLM Error] body={resp.text[:2000]}")
                    print(f"[vLLM Error] batch_size={len(safe_prompts)}")
                    print(f"[vLLM Error] max_new_tokens={max_new_tokens}")
                    if safe_prompts:
                        prompt_lens = [len(x) for x in safe_prompts[:8]]
                        print(f"[vLLM Error] first prompt char lens={prompt_lens}")
                        print(f"[vLLM Error] first prompt preview={repr(safe_prompts[0][:500])}")

                resp.raise_for_status()
                data = resp.json()
                choices = data.get("choices", [])
                texts = [""] * len(prompts)
                for j, c in enumerate(choices):
                    idx = c.get("index", j)
                    text = c.get("text", "")
                    if isinstance(idx, int) and 0 <= idx < len(texts):
                        texts[idx] = text
                    elif j < len(texts):
                        texts[j] = text
                return texts

            except requests.exceptions.RequestException as e:
                last_err = e
                sleep_s = min(60, 2 ** attempt)
                print(
                    f"[vLLM Retry] attempt={attempt}/{max_retries} "
                    f"model={self.model_name} url={self.base_url} "
                    f"batch_size={len(safe_prompts)} max_new_tokens={max_new_tokens} "
                    f"sleep={sleep_s}s err={repr(e)}",
                    flush=True,
                )
                if safe_prompts:
                    prompt_lens = [len(x) for x in safe_prompts[:8]]
                    print(f"[vLLM Retry] first prompt char lens={prompt_lens}", flush=True)
                time.sleep(sleep_s)

        raise RuntimeError(
            f"vLLM request failed after {max_retries} retries: "
            f"model={self.model_name}, url={self.base_url}, "
            f"batch_size={len(safe_prompts)}, max_new_tokens={max_new_tokens}, "
            f"last_err={repr(last_err)}"
        )


class RewardClient:
    def __init__(self, base_url: str, timeout: float = 300.0):
        self.base_url = base_url.rstrip("/")
        self.base_batch_url = self.base_url.replace("/score", "/score_batch")
        self.timeout = timeout
        self.session = requests.Session()

    def score_batch(self, prompts: List[str], responses: List[str]) -> List[float]:
        assert len(prompts) == len(responses)
        headers = {"Content-Type": "application/json"}
        payload = {"items": [{"prompt": p, "answer": a} for p, a in zip(prompts, responses)]}
        resp = self.session.post(self.base_batch_url, json=payload, headers=headers, timeout=self.timeout)
        if resp.status_code != 200:
            print(f"[RM Error] status={resp.status_code}")
            print(f"[RM Error] body={resp.text[:2000]}")
            print(f"[RM Error] batch_size={len(prompts)}")
        resp.raise_for_status()
        data = resp.json()
        scores = data.get("scores", [])
        if len(scores) < len(prompts):
            print(f"[RM Warning] got {len(scores)} scores for {len(prompts)} items; padding zeros.")
            scores = list(scores) + [0.0] * (len(prompts) - len(scores))
        return [float(s) for s in scores[: len(prompts)]]

class ResidualMLPBlock(nn.Module):
    """Minimal residual version of one LayerNorm-Linear-GELU-Dropout block."""

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.1):
        super().__init__()

        self.main = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Use projection when dimensions change.
        if in_dim == out_dim:
            self.skip = nn.Identity()
        else:
            self.skip = nn.Linear(in_dim, out_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.main(x) + self.skip(x)

class IncrementalRouterPolicy(nn.Module):
    """Three-layer residual MLP router head.

    Input features are unchanged:
      - feat_lm: frozen SLM hidden state, [B, hidden_size]
      - usage_emb: accumulated LLM usage embedding, [B, hidden_size]

    The router predicts:
      1) model choice: SLM vs LLM
      2) span length: 1..max_piece_tokens
      3) value head: kept for compatibility/debugging
    """

    def __init__(
        self,
        hidden_size: int,
        max_big_usage: int,
        max_piece_tokens: int = 5,
        dropout: float = 0.1,
        mlp_dim: int = 4096,
        bottleneck_dim: int = 2048,
    ):
        super().__init__()

        self.hidden_size = int(hidden_size)
        self.T = int(max_big_usage)
        self.max_piece_tokens = int(max_piece_tokens)

        self.usage_pos_emb = nn.Embedding(self.T, self.hidden_size)

        input_dim = self.hidden_size * 2

        self.trunk = nn.Sequential(
            ResidualMLPBlock(input_dim, mlp_dim, dropout),
            ResidualMLPBlock(mlp_dim, mlp_dim, dropout),
            ResidualMLPBlock(mlp_dim, bottleneck_dim, dropout),
        )

        self.policy_head = nn.Linear(bottleneck_dim, 2)
        self.length_head = nn.Linear(bottleneck_dim, self.max_piece_tokens)
        self.value_head = nn.Linear(bottleneck_dim, 1)

    def forward_from_features(self, feat_lm: torch.Tensor, usage_emb: torch.Tensor):
        if feat_lm.device != usage_emb.device:
            feat_lm = feat_lm.to(usage_emb.device, non_blocking=True)

        x = torch.cat([feat_lm.float(), usage_emb.float()], dim=-1)
        z = self.trunk(x)

        model_logits = self.policy_head(z)
        length_logits = self.length_head(z)
        value = self.value_head(z).squeeze(-1)

        return model_logits, length_logits, value

class RouterShard:
    """One frozen router backbone and one KV-cache state group on one GPU."""

    def __init__(self, shard_id: int, device: torch.device, model_name: str, dtype, tokenizer, router_num_layers: int, pad_token_id: int):
        self.shard_id = shard_id
        self.device = device
        self.tokenizer = tokenizer
        self.pad_token_id = int(pad_token_id)
        print(f"[RouterShard {shard_id}] Loading backbone on {device}: {model_name}")
        model = load_causal_lm_local(model_name, dtype=dtype)
        model = truncate_router_layers(model, router_num_layers)
        model = model.to(device)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        try:
            model.gradient_checkpointing_disable()
        except Exception:
            pass
        self.model = model
        self.global_indices: List[int] = []
        self.local_pos_by_global: Dict[int, int] = {}
        self.attention_mask = None
        self.past_key_values = None
        self.features = None
        self.alive = None
        self.head_indices = None

    def _base_forward(self, input_ids, attention_mask, past_key_values=None, use_cache=True):
        base = self.model.model if hasattr(self.model, "model") else self.model
        return base(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
            return_dict=True,
        )

    @torch.no_grad()
    def init_states(self, global_indices: List[int], base_prompts: List[str], max_length: int):
        self.global_indices = list(global_indices)
        self.local_pos_by_global = {g: i for i, g in enumerate(self.global_indices)}
        if not self.global_indices:
            self.attention_mask = None
            self.past_key_values = None
            self.features = None
            self.alive = None
            return
        enc = self.tokenizer(
            base_prompts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(self.device, non_blocking=True)
        attention_mask = enc["attention_mask"].to(self.device, non_blocking=True)
        out = self._base_forward(input_ids=input_ids, attention_mask=attention_mask, past_key_values=None, use_cache=True)
        self.attention_mask = attention_mask
        self.past_key_values = out.past_key_values
        # With left padding, the last real token is at the final position.
        self.features = out.last_hidden_state[:, -1, :].detach()
        self.alive = torch.ones((len(self.global_indices),), device=self.device, dtype=torch.bool)

    def get_features(self) -> Tuple[List[int], torch.Tensor]:
        if self.features is None:
            return [], torch.empty(0, 0, device=self.device)
        return self.global_indices, self.features.detach()

    def encode_piece_to_ids(self, piece: str) -> List[int]:
        if not piece:
            return []
        ids = self.tokenizer.encode(piece, add_special_tokens=False)
        return [int(x) for x in ids if int(x) >= 0]

    @torch.no_grad()
    def update_from_pieces(
        self,
        pieces_by_global: Dict[int, str],
        alive_by_global: Dict[int, bool],
        piece_ids_by_global: Optional[Dict[int, List[int]]] = None,
    ):
        if not self.global_indices:
            return
        m = len(self.global_indices)
        delta_ids_per_row: List[List[int]] = []
        max_delta_len = 0
        for g in self.global_indices:
            is_alive = bool(alive_by_global.get(g, False))
            local_i = self.local_pos_by_global[g]
            self.alive[local_i] = is_alive
            if is_alive and piece_ids_by_global is not None and g in piece_ids_by_global:
                ids = piece_ids_by_global[g]
            else:
                ids = self.encode_piece_to_ids(pieces_by_global.get(g, "")) if is_alive else []
            delta_ids_per_row.append(ids)
            max_delta_len = max(max_delta_len, len(ids))
        if max_delta_len == 0:
            max_delta_len = 1
        for pos in range(max_delta_len):
            step_ids = torch.full((m, 1), self.pad_token_id, device=self.device, dtype=torch.long)
            step_mask = torch.zeros((m, 1), device=self.device, dtype=self.attention_mask.dtype)
            has_real_token = torch.zeros((m,), device=self.device, dtype=torch.bool)
            for row, ids in enumerate(delta_ids_per_row):
                if pos < len(ids):
                    step_ids[row, 0] = int(ids[pos])
                    step_mask[row, 0] = 1
                    has_real_token[row] = True
            self.attention_mask = torch.cat([self.attention_mask, step_mask], dim=1)
            out = self._base_forward(
                input_ids=step_ids,
                attention_mask=self.attention_mask,
                past_key_values=self.past_key_values,
                use_cache=True,
            )
            new_feat = out.last_hidden_state[:, -1, :].detach()
            self.past_key_values = out.past_key_values
            if has_real_token.any():
                self.features[has_real_token] = new_feat[has_real_token]


class MultiGPUIncrementalRouter:
    """Partitions rollout samples across router shards and gathers features."""

    def __init__(
        self,
        devices: List[torch.device],
        model_name: str,
        dtype,
        tokenizer,
        router_num_layers: int,
        pad_token_id: int,
        parallel_shards: bool = True,
    ):
        if not devices:
            devices = [torch.device("cuda:0" if torch.cuda.is_available() else "cpu")]
        self.devices = devices
        self.head_device = devices[0]
        self.shards: List[RouterShard] = []
        self.parallel_shards = bool(parallel_shards)
        self.executor = ThreadPoolExecutor(max_workers=len(devices)) if len(devices) > 1 and self.parallel_shards else None
        for shard_id, dev in enumerate(devices):
            self.shards.append(
                RouterShard(
                    shard_id=shard_id,
                    device=dev,
                    model_name=model_name,
                    dtype=dtype,
                    tokenizer=tokenizer,
                    router_num_layers=router_num_layers,
                    pad_token_id=pad_token_id,
                )
            )

    def partition_indices(self, n: int) -> List[List[int]]:
        parts = [[] for _ in self.shards]
        for i in range(n):
            parts[i % len(self.shards)].append(i)
        return parts

    def init_states(self, base_prompts: List[str], max_length: int):
        parts = self.partition_indices(len(base_prompts))
        jobs = [
            (shard, indices, [base_prompts[i] for i in indices])
            for shard, indices in zip(self.shards, parts)
        ]
        if self.executor is None:
            for shard, indices, prompts in jobs:
                shard.init_states(indices, prompts, max_length=max_length)
                shard.head_indices = torch.tensor(indices, device=self.head_device, dtype=torch.long) if indices else None
            return
        futures = [
            self.executor.submit(shard.init_states, indices, prompts, max_length)
            for shard, indices, prompts in jobs
        ]
        for fut in futures:
            fut.result()
        for shard, indices, _prompts in jobs:
            shard.head_indices = torch.tensor(indices, device=self.head_device, dtype=torch.long) if indices else None

    def gather_features(self, n: int, hidden_size: int) -> torch.Tensor:
        dtype = next(self.shards[0].model.parameters()).dtype
        out = torch.empty((n, hidden_size), device=self.head_device, dtype=dtype)
        for shard in self.shards:
            indices, feat = shard.get_features()
            if not indices:
                continue
            idx = shard.head_indices
            if idx is None:
                idx = torch.tensor(indices, device=self.head_device, dtype=torch.long)
                shard.head_indices = idx
            out[idx] = feat.to(self.head_device, non_blocking=True)
        return out.detach()

    def update_from_pieces(self, pieces: List[str], alive_flags: List[bool], piece_ids: Optional[List[List[int]]] = None):
        pieces_by_global = {i: pieces[i] for i in range(len(pieces))}
        alive_by_global = {i: bool(alive_flags[i]) for i in range(len(alive_flags))}
        piece_ids_by_global = None
        if piece_ids is not None:
            piece_ids_by_global = {i: piece_ids[i] for i in range(len(piece_ids)) if piece_ids[i]}
        if self.executor is None:
            for shard in self.shards:
                shard.update_from_pieces(pieces_by_global, alive_by_global, piece_ids_by_global)
            return
        futures = [
            self.executor.submit(shard.update_from_pieces, pieces_by_global, alive_by_global, piece_ids_by_global)
            for shard in self.shards
        ]
        for fut in futures:
            fut.result()


def load_queries_from_file(path: str, max_n: int, tokenizer=None, max_query_tokens: Optional[int] = None) -> List[str]:
    queries: List[str] = []
    skipped_empty = skipped_short = skipped_no_alpha = skipped_long = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            q = line.strip()
            if not q:
                skipped_empty += 1
                continue
            if len(q) < 5:
                skipped_short += 1
                continue
            if not any(c.isalpha() for c in q):
                skipped_no_alpha += 1
                continue
            if tokenizer is not None and max_query_tokens is not None:
                n_tok = len(tokenizer.encode(q, add_special_tokens=False))
                if n_tok > max_query_tokens:
                    skipped_long += 1
                    continue
            queries.append(q)
            if len(queries) >= max_n:
                break
    print(f"Loaded {len(queries)} queries from {path}")
    print(f"Skipped: empty={skipped_empty}, short={skipped_short}, no_alpha={skipped_no_alpha}, long>{max_query_tokens}={skipped_long}")
    return queries


def load_policy_checkpoint_if_needed(policy: IncrementalRouterPolicy, cfg: Config, device: torch.device):
    ckpt_path = cfg.load_pt or cfg.save_pt
    if not cfg.start_from_checkpoint:
        print("No existing checkpoint requested, training from scratch.")
        return
    if not ckpt_path or not os.path.exists(ckpt_path):
        print(f"[CKPT] Requested checkpoint not found: {ckpt_path}; training from scratch.")
        return
    print(f"[CKPT] Loading policy checkpoint: {ckpt_path}")
    state = torch.load(ckpt_path, map_location=device)
    if isinstance(state, dict):
        for key in ["state_dict", "model_state_dict", "policy_state_dict"]:
            if key in state and isinstance(state[key], dict):
                state = state[key]
                break

    current = policy.state_dict()
    filtered = {}
    skipped_mismatch = []
    skipped_other = []

    for k, v in state.items():
        nk = k
        if nk.startswith("module."):
            nk = nk[len("module."):]
        nk = nk.replace("feature_extractor.module.", "feature_extractor.")

        # Old checkpoints only contain usage_pos_emb/policy_head/value_head.
        # New checkpoints may also contain length_head.
        if not nk.startswith(("usage_pos_emb.", "trunk.", "policy_head.", "length_head.", "value_head.")):
            continue

        if nk in current and tuple(current[nk].shape) == tuple(v.shape):
            filtered[nk] = v
        elif nk in current:
            skipped_mismatch.append((nk, tuple(v.shape), tuple(current[nk].shape)))
        else:
            skipped_other.append(nk)

    missing, unexpected = policy.load_state_dict(filtered, strict=False)
    print(f"[CKPT] loaded_keys={len(filtered)} missing={len(missing)} unexpected={len(unexpected)}")
    if skipped_mismatch:
        print("[CKPT Warning] skipped shape-mismatched keys:", skipped_mismatch[:10])
    if skipped_other:
        print("[CKPT Warning] skipped unknown keys:", skipped_other[:10])

    trainable_missing = [k for k in missing if k.startswith(("usage_pos_emb.", "trunk.", "policy_head.", "length_head."))]
    if trainable_missing:
        print("[CKPT Warning] Missing trainable keys:", trainable_missing[:20])
        if any(k.startswith("length_head.") for k in trainable_missing):
            print("[CKPT] length_head is randomly initialized; this is expected when loading an old router checkpoint.")

def save_policy_checkpoint(policy: IncrementalRouterPolicy, path: str):
    save_dir = os.path.dirname(path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    torch.save(policy.state_dict(), path)


def grpo_micro_step(
    *,
    router: MultiGPUIncrementalRouter,
    policy: IncrementalRouterPolicy,
    tokenizer,
    cfg: Config,
    slm_client: VLLMOpenAIBatchClient,
    llm_client: VLLMOpenAIBatchClient,
    rm_client: RewardClient,
    queries: List[str],
    micro_step_idx: int,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    head_device = router.head_device
    policy.train()

    B = min(cfg.pipeline_micro_n, len(queries))
    K = cfg.group_size
    T = cfg.max_new_tokens                    # token budget, not decision budget
    Lmax = int(cfg.max_piece_tokens)          # span length choices: 1..Lmax
    N = B * K
    hidden_size = policy.hidden_size

    batch_queries = get_batch_queries(queries, micro_step_idx, B)
    idx_to_query = [batch_queries[i % B] for i in range(N)]
    base_prompts = [build_prompt_for_generate(cfg.enable_thinking, tokenizer, idx_to_query[i], "") for i in range(N)]
    prefill_max_len = cfg.router_prefill_max_len if cfg.router_prefill_max_len > 0 else cfg.max_query_len + 64
    timings: Dict[str, float] = {}

    def add_time(name: str, start: float):
        timings[name] = timings.get(name, 0.0) + (time.perf_counter() - start)

    t0 = time.perf_counter()
    router.init_states(base_prompts, max_length=prefill_max_len)
    add_time("time_router_init", t0)

    partial_answers = [""] * N

    # Token-level arrays for cost/switch statistics.
    # model_actions_all[:, pos] stores which model generated token position pos.
    model_actions_all = torch.zeros((N, T), device=head_device, dtype=torch.long)
    token_alive = torch.zeros((N, T), device=head_device, dtype=torch.float32)

    # Decision-level arrays. A decision is placed at its start token position.
    # This keeps T as a true generated-token budget while supporting variable spans.
    logprobs_all = torch.zeros((N, T), device=head_device, dtype=torch.float32)
    decision_alive = torch.zeros((N, T), device=head_device, dtype=torch.float32)
    span_lens_all = torch.zeros((N, T), device=head_device, dtype=torch.float32)

    alive = torch.ones((N,), device=head_device, dtype=torch.bool)
    gen_counts = torch.zeros((N,), device=head_device, dtype=torch.long)
    entropy_sum = torch.zeros((), device=head_device)
    usage_emb = torch.zeros((N, hidden_size), device=head_device, dtype=torch.float32)

    executor = ThreadPoolExecutor(max_workers=max(2, cfg.generation_workers))
    step_id = 0

    def encode_piece(piece: str) -> List[int]:
        if not piece:
            return []
        try:
            return [int(x) for x in tokenizer.encode(piece, add_special_tokens=False) if int(x) >= 0]
        except Exception:
            return []

    def piece_token_len(piece: str, requested_len: int, ids: List[int]) -> int:
        """Estimate how many tokens were actually appended by vLLM.

        vLLM enforces max_tokens internally. For router accounting we cap the
        tokenizer-based estimate by the requested length. If non-empty text
        encodes to zero tokens due to tokenizer quirks, count it as one token so
        generation always makes progress.
        """
        if not piece:
            return 0
        n = len(ids) if ids else requested_len
        return max(1, min(int(requested_len), int(n)))

    def run_generation(name: str, client: VLLMOpenAIBatchClient, indices: List[int], max_tokens: int):
        prompts = [base_prompts[i] + partial_answers[i] for i in indices]
        try:
            outs = client.generate_batch(prompts, max_new_tokens=int(max_tokens))
            return name, indices, outs, int(max_tokens)
        except Exception as e:
            prompt_lens = [len(p) for p in prompts[:8]]
            print(
                f"[GENERATION ERROR] model={name} "
                f"n_prompts={len(prompts)} max_tokens={max_tokens} "
                f"indices_head={indices[:10]} prompt_lens_head={prompt_lens} "
                f"err={repr(e)}",
                flush=True,
            )
            raise

    try:
        # Keep MAX_NEW_TOKENS as a token budget. Each loop iteration is one
        # router decision/span, so the number of iterations is <= T but can be
        # much smaller when the policy selects longer spans.
        alive_cpu = [True] * N
        alive_count = N
        while alive_count > 0:
            step_id += 1

            t0 = time.perf_counter()
            feat_lm = router.gather_features(N, hidden_size).to(torch.float32)
            model_logits, length_logits, _ = policy.forward_from_features(feat_lm, usage_emb)
            add_time("time_router_policy", t0)

            # Model choice: 0=SLM, 1=LLM.
            model_dist = Categorical(logits=model_logits)
            model_actions_t = model_dist.sample()
            model_logprobs_t = model_dist.log_prob(model_actions_t)
            model_ent_t = model_dist.entropy()

            # Length choice: 1..Lmax. Mask invalid lengths that would exceed
            # the remaining token budget for each sample.
            remaining = (T - gen_counts).clamp_min(0)
            len_ids = torch.arange(Lmax, device=head_device).unsqueeze(0)  # 0..Lmax-1 => length 1..Lmax
            valid_len = len_ids < remaining.unsqueeze(1)

            length_logits_masked = length_logits.masked_fill(~valid_len, -1e9)
            # Inactive rows have no valid length; make their distribution finite.
            length_logits_masked = torch.where(
                alive.unsqueeze(1),
                length_logits_masked,
                torch.zeros_like(length_logits_masked),
            )

            length_dist = Categorical(logits=length_logits_masked)
            length_actions_t = length_dist.sample()          # 0..Lmax-1
            piece_lens_t = length_actions_t + 1              # 1..Lmax
            length_logprobs_t = length_dist.log_prob(length_actions_t)
            length_ent_t = length_dist.entropy()

            alive_f = alive.float()
            joint_logprobs_t = (model_logprobs_t + length_logprobs_t) * alive_f
            joint_ent_t = (model_ent_t + length_ent_t) * alive_f
            entropy_sum = entropy_sum + joint_ent_t.sum()

            t0 = time.perf_counter()
            active_indices = [i for i, is_alive in enumerate(alive_cpu) if is_alive]
            model_actions_cpu = model_actions_t.detach().cpu()
            piece_lens_cpu = piece_lens_t.detach().cpu()
            gen_counts_cpu = gen_counts.detach().cpu()

            # Store decision log-prob at the start token position.
            for i in active_indices:
                pos = int(gen_counts_cpu[i])
                if 0 <= pos < T:
                    decision_alive[i, pos] = 1.0
                    logprobs_all[i, pos] = joint_logprobs_t[i]
                    span_lens_all[i, pos] = float(int(piece_lens_cpu[i]))

            pieces = [""] * N
            piece_ids = [[] for _ in range(N)]
            next_alive = list(alive_cpu)
            requested_len_by_index = [0] * N

            # Group vLLM requests by (model, requested span length), because
            # the OpenAI-style completions endpoint uses one max_tokens value
            # for the whole batch.
            grouped: Dict[Tuple[str, int], List[int]] = {}
            for i in active_indices:
                model_name = "SLM" if int(model_actions_cpu[i]) == 0 else "LLM"
                req_len = int(piece_lens_cpu[i])
                requested_len_by_index[i] = req_len
                grouped.setdefault((model_name, req_len), []).append(i)
            add_time("time_cpu_prepare", t0)

            t0 = time.perf_counter()
            futures = []
            for (model_name, req_len), indices in grouped.items():
                client = slm_client if model_name == "SLM" else llm_client
                futures.append(executor.submit(run_generation, model_name, client, indices, req_len))

            # Accumulate usage-position embeddings according to the actual span
            # length. This approximates the previous token-level update where
            # one LLM token added one position embedding.
            usage_add = torch.zeros_like(usage_emb)

            for fut in futures:
                _name, indices, outs, req_len = fut.result()
                for i, piece in zip(indices, outs):
                    piece = piece or ""
                    pieces[i] = piece
                    partial_answers[i] += piece
                    ids = encode_piece(piece)
                    piece_ids[i] = ids

                    start_pos = int(gen_counts_cpu[i])
                    actual_len = piece_token_len(piece, req_len, ids)
                    end_pos = min(T, start_pos + actual_len)

                    if actual_len > 0 and start_pos < T:
                        token_alive[i, start_pos:end_pos] = 1.0
                        model_actions_all[i, start_pos:end_pos] = int(model_actions_cpu[i])
                        gen_counts[i] = end_pos
                        gen_counts_cpu[i] = end_pos

                        if int(model_actions_cpu[i]) == 1:
                            usage_add[i] = policy.usage_pos_emb.weight[start_pos:end_pos].sum(dim=0)

                    if (
                        piece == ""
                        or "<|im_end|>" in piece
                        or "<|endoftext|>" in piece
                        or end_pos >= T
                    ):
                        next_alive[i] = False
            add_time("time_vllm_generate", t0)

            t0 = time.perf_counter()
            usage_emb = usage_emb + usage_add

            alive = torch.tensor(next_alive, device=head_device, dtype=torch.bool)
            alive = alive & (gen_counts < T)
            alive_cpu = [bool(x) for x in alive.detach().cpu().tolist()]
            alive_count = sum(1 for x in alive_cpu if x)
            add_time("time_postprocess", t0)

            t0 = time.perf_counter()
            router.update_from_pieces(pieces, alive_cpu, piece_ids)
            add_time("time_router_update", t0)

            if cfg.rollout_log_interval and step_id % cfg.rollout_log_interval == 0:
                avg_len_so_far = float(token_alive.sum().detach().cpu().item() / max(decision_alive.sum().detach().cpu().item(), 1.0))
                print(
                    f"[micro={micro_step_idx}] step={step_id} "
                    f"tokens={int(gen_counts.sum().item())}/{N*T} "
                    f"alive={int(alive.sum().item())}/{N} "
                    f"avg_piece_len={avg_len_so_far:.2f}"
                )
    finally:
        executor.shutdown(wait=True)

    actions_group = model_actions_all.view(K, B, T)
    logprobs_group = logprobs_all.view(K, B, T)
    alive_group = token_alive.view(K, B, T)
    decision_group = decision_alive.view(K, B, T)
    span_lens_group = span_lens_all.view(K, B, T)

    all_prompts_rm, all_answers_rm = [], []
    for k in range(K):
        for b in range(B):
            all_prompts_rm.append(batch_queries[b])
            all_answers_rm.append(partial_answers[k * B + b])

    scores: List[float] = []
    rm_bs = int(cfg.rm_batch_size)
    t0 = time.perf_counter()
    for start in range(0, len(all_prompts_rm), rm_bs):
        end = start + rm_bs
        scores.extend(rm_client.score_batch(all_prompts_rm[start:end], all_answers_rm[start:end]))
    add_time("time_rm_score", t0)

    t0 = time.perf_counter()
    base_rm = torch.tensor(scores, device=head_device, dtype=torch.float32).view(K, B)

    with torch.no_grad():
        # base_rm shape: [K, B]
        # K = group_size rollouts per query
        # B = query batch size
        #
        # IMPORTANT:
        # We only normalize RM scores within the K rollouts of the same query.
        # No batch-level normalization.
        # No tanh/log/scale transform.
        rm_mean = base_rm.mean(dim=0, keepdim=True)
        rm_std = base_rm.std(dim=0, keepdim=True, unbiased=False)
        rm_std = rm_std.clamp_min(float(cfg.quality_std_floor))

        quality_z = (base_rm - rm_mean) / rm_std

        # Identity transform after query-wise normalization.
        # This is the cleanest version:
        #   quality_score = normalized RM score
        quality_score = quality_z

        denom_tokens = alive_group.sum(dim=2).clamp_min(1.0)

        llm_token_mask = (actions_group == 1).float() * alive_group
        llm_usage_ratio = llm_token_mask.sum(dim=2) / denom_tokens

        switches = (actions_group[:, :, 1:] != actions_group[:, :, :-1]).float()
        switches = switches * alive_group[:, :, 1:]
        switch_ratio = switches.sum(dim=2) / denom_tokens

        quality_term = cfg.w_quality * quality_score
        llm_cost_term = cfg.w_llm_usage * llm_usage_ratio
        switch_cost_term = cfg.w_switch * switch_ratio

        rewards = quality_term - llm_cost_term - switch_cost_term

        # GRPO advantage: normalize rewards among K rollouts of the same query.
        mean_r = rewards.mean(dim=0, keepdim=True)
        std_r = rewards.std(dim=0, keepdim=True, unbiased=False).clamp_min(1e-8)

        adv = (rewards - mean_r) / std_r

        if cfg.adv_clip is not None:
            adv = adv.clamp(-cfg.adv_clip, cfg.adv_clip)

        adv = adv * float(cfg.adv_scale)

        # Diagnostics for query-wise RM separation.
        rm_group_std = base_rm.std(dim=0, unbiased=False).mean()
        rm_group_gap = (
            base_rm.max(dim=0).values - base_rm.min(dim=0).values
        ).mean()

        decision_count = decision_group.sum().clamp_min(1.0)
        avg_piece_len = alive_group.sum() / decision_count
        avg_selected_piece_len = (span_lens_group * decision_group).sum() / decision_count
        decisions_per_sample = decision_group.sum() / float(N)

    adv_tokens = adv.unsqueeze(-1).expand(K, B, T)
    weighted = adv_tokens * logprobs_group * decision_group
    denom_loss = decision_group.sum().clamp_min(1.0)
    pg_loss = -weighted.sum() / denom_loss
    ent_mean = entropy_sum / denom_loss
    loss = pg_loss - float(cfg.entropy_coef) * ent_mean
    add_time("time_loss_metrics", t0)

    metrics = {
        "loss": float(loss.detach().cpu().item()),

        "llm_ratio": float(llm_usage_ratio.mean().detach().cpu().item()),
        "switch_ratio": float(switch_ratio.mean().detach().cpu().item()),
        "avg_alive_tokens": float(token_alive.sum().detach().cpu().item() / float(N)),
        "avg_piece_len": float(avg_piece_len.detach().cpu().item()),
        "avg_selected_piece_len": float(avg_selected_piece_len.detach().cpu().item()),
        "decisions_per_sample": float(decisions_per_sample.detach().cpu().item()),

        "reward_total": float(rewards.mean().detach().cpu().item()),

        # Mean will be close to 0 because quality is query-wise normalized.
        "quality_scaled": float(quality_score.mean().detach().cpu().item()),

        # These two are more useful than quality_scaled mean.
        "quality_abs": float(quality_score.abs().mean().detach().cpu().item()),
        "quality_std": float(quality_score.std(unbiased=False).detach().cpu().item()),

        "quality_term": float(quality_term.mean().detach().cpu().item()),
        "llm_cost_term": float(llm_cost_term.mean().detach().cpu().item()),
        "switch_cost_term": float(switch_cost_term.mean().detach().cpu().item()),

        "rm_raw_mean": float(base_rm.mean().detach().cpu().item()),
        "rm_raw_std": float(base_rm.std(unbiased=False).detach().cpu().item()),

        # Within-query RM separation.
        "rm_group_std": float(rm_group_std.detach().cpu().item()),
        "rm_group_gap": float(rm_group_gap.detach().cpu().item()),
    }
    for k, v in timings.items():
        metrics[k] = float(v)
    return loss, metrics



def main():
    print("=== Comb Jelly incremental multi-GPU router training start ===")
    cfg = Config()

    router_device_ids = parse_router_devices(cfg.router_devices)
    if torch.cuda.is_available():
        if not router_device_ids:
            router_device_ids = [0]
        n_cuda = torch.cuda.device_count()
        bad = [d for d in router_device_ids if d < 0 or d >= n_cuda]
        if bad:
            raise ValueError(f"Invalid ROUTER_DEVICES={router_device_ids}; torch.cuda.device_count()={n_cuda}. Use visible device ids.")
        devices = [torch.device(f"cuda:{d}") for d in router_device_ids]
    else:
        devices = [torch.device("cpu")]

    head_device = devices[0]
    print(f"Router devices: {[str(d) for d in devices]}")
    print(f"Head device: {head_device}")
    print(f"LLM base: {cfg.llm_base_url} | model: {cfg.llm_model_name}")
    print(f"SLM base: {cfg.slm_base_url} | model: {cfg.slm_model_name}")
    print(f"RM base: {cfg.rm_base_url}")

    rollout_samples_per_micro = cfg.pipeline_micro_n * cfg.group_size
    effective_query_batch = cfg.pipeline_micro_n * cfg.update_micros
    effective_rollout_batch = effective_query_batch * cfg.group_size
    total_query_examples = cfg.total_steps * effective_query_batch
    total_rollout_examples = total_query_examples * cfg.group_size
    max_generated_token_budget = total_rollout_examples * cfg.max_new_tokens

    print("========== Training size config ==========")
    print(f"PIPELINE_MICRO_N / real query batch per micro-step = {cfg.pipeline_micro_n}")
    print(f"GROUP_SIZE / rollouts per query = {cfg.group_size}")
    print(f"rollout samples per micro-step = {rollout_samples_per_micro}")
    print(f"UPDATE_MICROS / gradient accumulation = {cfg.update_micros}")
    print(f"effective query batch per optimizer update = {effective_query_batch}")
    print(f"effective rollout samples per optimizer update = {effective_rollout_batch}")
    print(f"TOTAL_STEPS / optimizer updates = {cfg.total_steps}")
    print(f"total query examples processed = {total_query_examples}")
    print(f"total rollout samples processed = {total_rollout_examples}")
    print(f"max generated-token budget = {max_generated_token_budget}")
    print("==========================================")

    print("========== Router config ==========")
    print(f"router_num_layers={cfg.router_num_layers}")
    print(f"router_prefill_max_len={cfg.router_prefill_max_len}")
    print(f"max_query_len={cfg.max_query_len}")
    print(f"max_new_tokens={cfg.max_new_tokens}")
    print(f"max_piece_tokens={cfg.max_piece_tokens}")
    print(f"parallel_router_shards={cfg.parallel_router_shards}")
    print("===================================")

    print("========== Reward / RL config ==========")
    print(f"W_QUALITY={cfg.w_quality}")
    print(f"W_LLM_USAGE={cfg.w_llm_usage}")
    print(f"W_SWITCH={cfg.w_switch}")
    print(f"ENTROPY_COEF={cfg.entropy_coef}")
    print(f"QUALITY_STD_FLOOR={cfg.quality_std_floor}")
    print(f"LR={cfg.lr}")
    print(f"MAX_GRAD_NORM={cfg.max_grad_norm}")
    print(f"ADV_CLIP={cfg.adv_clip}")
    print(f"ADV_SCALE={cfg.adv_scale}")
    print("========================================")

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(cfg.tokenizer_name, local_files_only=True, trust_remote_code=True, use_fast=True)
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is not None:
            tokenizer.pad_token = tokenizer.eos_token
        elif tokenizer.unk_token_id is not None:
            tokenizer.pad_token = tokenizer.unk_token
        else:
            raise ValueError("Tokenizer has no pad/eos/unk token; cannot set pad token.")
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"

    backbone_dtype = torch.float16 if head_device.type == "cuda" and torch.cuda.is_available() else torch.float32

    print("Reading router hidden size...")
    tmp_model = load_causal_lm_local(cfg.slm_model_name, dtype=backbone_dtype)
    hidden_size = int(getattr(tmp_model.config, "hidden_size", getattr(tmp_model.config, "n_embd", 256)))
    del tmp_model
    print(f"Router hidden_size={hidden_size}")

    print("Initializing multi-GPU incremental router...")
    router = MultiGPUIncrementalRouter(
        devices=devices,
        model_name=cfg.slm_model_name,
        dtype=backbone_dtype,
        tokenizer=tokenizer,
        router_num_layers=cfg.router_num_layers,
        pad_token_id=tokenizer.pad_token_id,
        parallel_shards=cfg.parallel_router_shards,
    )

    print("Initializing trainable router head...")
    policy = IncrementalRouterPolicy(hidden_size=hidden_size, max_big_usage=cfg.max_new_tokens, max_piece_tokens=cfg.max_piece_tokens, dropout=0.1).to(head_device)
    load_policy_checkpoint_if_needed(policy, cfg, head_device)
    optim = torch.optim.AdamW(policy.parameters(), lr=cfg.lr)

    slm_client = VLLMOpenAIBatchClient(cfg.slm_base_url, cfg.slm_model_name, timeout=cfg.request_timeout)
    llm_client = VLLMOpenAIBatchClient(cfg.llm_base_url, cfg.llm_model_name, timeout=cfg.request_timeout)
    rm_client = RewardClient(cfg.rm_base_url, timeout=cfg.request_timeout)

    if cfg.train_questions_path and os.path.exists(cfg.train_questions_path):
        queries = load_queries_from_file(cfg.train_questions_path, cfg.max_train_questions, tokenizer=tokenizer, max_query_tokens=cfg.max_query_len)
    else:
        print("WARNING: train_questions_path not found, using toy queries.")
        queries = [
            "Explain what a large language model is.",
            "Write a short story about a dragon and a programmer.",
            "What is the difference between supervised and unsupervised learning?",
            "Explain blockchain consensus to a middle school student.",
            "Why is the sky blue?",
            "Prove the Pythagorean theorem in simple words.",
            "What are the pros and cons of proof-of-stake?",
            "How to implement a binary search in Python?",
        ]
    if not queries:
        raise RuntimeError("No usable training queries loaded.")

    global_micro_step = 0
    for update_step in range(1, cfg.total_steps + 1):
        step_start = time.perf_counter()
        optim.zero_grad(set_to_none=True)
        sum_metrics: Dict[str, float] = {}
        num_metrics = 0

        for micro_id in range(1, cfg.update_micros + 1):
            global_micro_step += 1
            micro_start = time.perf_counter()
            loss, metrics = grpo_micro_step(
                router=router,
                policy=policy,
                tokenizer=tokenizer,
                cfg=cfg,
                slm_client=slm_client,
                llm_client=llm_client,
                rm_client=rm_client,
                queries=queries,
                micro_step_idx=global_micro_step,
            )
            (loss / float(cfg.update_micros)).backward()
            for k, v in metrics.items():
                sum_metrics[k] = sum_metrics.get(k, 0.0) + float(v)
            num_metrics += 1
            if cfg.rollout_log_interval:
                print(f"[update={update_step} micro={micro_id}/{cfg.update_micros}] micro_time={time.perf_counter() - micro_start:.2f}s loss={metrics['loss']:.4f} llm_ratio={metrics['llm_ratio']:.3f}")

        grad_norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), float(cfg.max_grad_norm))
        optim.step()
        avg_metrics = {k: v / max(num_metrics, 1) for k, v in sum_metrics.items()}
        step_time = time.perf_counter() - step_start

        if update_step % cfg.log_interval == 0:
            print(
                f"step={update_step} | "
                f"loss={avg_metrics.get('loss', 0.0):.4f} "
                f"llm_ratio={avg_metrics.get('llm_ratio', 0.0):.3f} "
                f"reward_total={avg_metrics.get('reward_total', 0.0):.3f} "
                f"quality_scaled={avg_metrics.get('quality_scaled', 0.0):.3f} "
                f"quality_abs={avg_metrics.get('quality_abs', 0.0):.3f} "
                f"quality_std={avg_metrics.get('quality_std', 0.0):.3f} "
                f"q_term={avg_metrics.get('quality_term', 0.0):.3f} "
                f"llm_cost={avg_metrics.get('llm_cost_term', 0.0):.3f} "
                f"sw_cost={avg_metrics.get('switch_cost_term', 0.0):.3f} "
                f"switch_ratio={avg_metrics.get('switch_ratio', 0.0):.3f} "
                f"avg_alive_tokens={avg_metrics.get('avg_alive_tokens', 0.0):.3f} "
                f"avg_piece_len={avg_metrics.get('avg_piece_len', 0.0):.3f} "
                f"selected_len={avg_metrics.get('avg_selected_piece_len', 0.0):.3f} "
                f"decisions={avg_metrics.get('decisions_per_sample', 0.0):.3f} "
                f"rm_raw_mean={avg_metrics.get('rm_raw_mean', 0.0):.3f} "
                f"rm_raw_std={avg_metrics.get('rm_raw_std', 0.0):.3f} "
                f"rm_group_std={avg_metrics.get('rm_group_std', 0.0):.3f} "
                f"rm_group_gap={avg_metrics.get('rm_group_gap', 0.0):.3f} "
                f"t_init={avg_metrics.get('time_router_init', 0.0):.2f}s "
                f"t_policy={avg_metrics.get('time_router_policy', 0.0):.2f}s "
                f"t_gen={avg_metrics.get('time_vllm_generate', 0.0):.2f}s "
                f"t_update={avg_metrics.get('time_router_update', 0.0):.2f}s "
                f"t_rm={avg_metrics.get('time_rm_score', 0.0):.2f}s "
                f"grad_norm={float(grad_norm):.3f} "
                f"step_time={step_time:.2f}s"
            )

        if cfg.profile_cuda_memory and torch.cuda.is_available():
            for d in devices:
                alloc = torch.cuda.memory_allocated(d) / (1024 ** 3)
                reserved = torch.cuda.memory_reserved(d) / (1024 ** 3)
                print(f"[cuda-memory] {d} allocated={alloc:.2f}GiB reserved={reserved:.2f}GiB")

        if cfg.save_every > 0 and update_step % cfg.save_every == 0:
            root, ext = os.path.splitext(cfg.save_pt)
            step_path = f"{root}_{update_step}{ext or '.pt'}"
            save_policy_checkpoint(policy, step_path)
            print(f"[CKPT] saved: {step_path}")

    save_policy_checkpoint(policy, cfg.save_pt)
    print(f"[CKPT] saved final: {cfg.save_pt}")
    print("Training finished.")


if __name__ == "__main__":
    main()
