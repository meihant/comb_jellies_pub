#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Generate benchmark predictions with the Big Router Span-Level V2 policy.

This version keeps the old generate_preds CLI, but loads the V2 conditional
span-length policy from big_router_span_level_v2.py:

  - IncrementalRouterPolicy.forward_from_features returns:
      model_logits [N,2], length_logits [N,2,L], value
  - The router makes two decisions per step:
      1) model: 0 = SLM, 1 = LLM
      2) span length: 1..MAX_PIECE_TOKENS
  - max_new_tokens is treated as a generated-token budget, not a decision budget.
  - token-level LLM usage and switch statistics follow the new training code.

Typical envs:
  export ROUTER_DEVICES=0              # if this script runs under CUDA_VISIBLE_DEVICES=3
  export ROUTER_NUM_LAYERS=-1
  export MAX_QUERY_LEN=512
  export MAX_NEW_TOKENS=512
  export MAX_PIECE_TOKENS=5
  export LLM_BASE_URL=http://127.0.0.1:8001/v1/completions
  export SLM_BASE_URL=http://127.0.0.1:8002/v1/completions
"""

import argparse
import gzip
import json
import os
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from tqdm import tqdm
from transformers import AutoTokenizer

import big_router_span_level_v2 as cj


# ===========================
# I/O helpers
# ===========================

def open_text(path):
    """Execute open text.
    
    Args:
        path: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    path = str(path)
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, "r", encoding="utf-8")


def load_json_or_jsonl(path, is_json=False):
    """Execute load json or jsonl.
    
    Args:
        path: Input value consumed by this function.
        is_json: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    path = str(path)
    if is_json:
        with open_text(path) as f:
            return json.load(f)
    with open_text(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def save_json_or_jsonl(path, data, is_json=False):
    """Execute save json or jsonl.
    
    Args:
        path: Input value consumed by this function.
        data: Input value consumed by this function.
        is_json: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        if is_json:
            json.dump(data, f, indent=2, ensure_ascii=False)
        else:
            for item in data:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")


# ===========================
# Task-specific prompt helpers
# ===========================

def build_humaneval_instruction(query: str) -> str:
    """Execute build humaneval instruction.
    
    Args:
        query: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    return f"""Complete the following Python function:
{query}
"""


def clean_humaneval_completion(text: str) -> str:
    """Execute clean humaneval completion.
    
    Args:
        text: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    if not text:
        return ""

    text = text.strip()
    m = re.search(r"```(?:python)?\s*(.*?)```", text, flags=re.S | re.I)
    if m:
        text = m.group(1).strip("\n")

    lines = text.splitlines()
    for i, line in enumerate(lines):
        if line.lstrip().startswith("def "):
            text = "\n".join(lines[i + 1:])
            break

    lines = text.splitlines()
    start = 0
    for i, line in enumerate(lines):
        stripped = line.strip()
        if (
            line.startswith("    ")
            or line.startswith("\t")
            or stripped.startswith(("return ", "for ", "if ", "while ", "try:", "with ", "assert "))
        ):
            start = i
            break

    text = "\n".join(lines[start:])
    text = text.replace("```", "").rstrip()
    if text and not text.endswith("\n"):
        text += "\n"
    return text


def build_mmlu_pro_instruction(
    query: str,
    think_mode: bool = False,
    likelihood_mode: bool = False,
) -> str:
    """
    MMLU-Pro prompt variants.

    direct_likelihood:
      no-think label likelihood.
    direct_generate:
      no-think short generation.
    think_generate:
      think-mode generation, final line should be "Answer: X".
    """
    if likelihood_mode:
        return f"""Answer the following multiple-choice question.
{query}

Return only the option letter. Do not explain.
For example, if option B is correct, output exactly:
B"""

    if think_mode:
        return f"""Answer the following multiple-choice question.
{query}

You may reason step by step, but keep the reasoning concise.
After reasoning, end your response with exactly one line:
Answer: <option letter>

For example, if option B is correct, the final line must be:
Answer: B"""

    return f"""Answer the following multiple-choice question.
{query}

Return exactly one option letter and nothing else. Do not explain.
For example, if option B is correct, output exactly:
B"""


def extract_mmlu_pro_labels(query: str) -> List[str]:
    """Execute extract mmlu pro labels.
    
    Args:
        query: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    s = str(query)
    labels = set()
    patterns = [
        r"(?:^|\n)\s*\(?([A-J])\)?\s*[\.:\)]\s+",
        r"(?:^|\n)\s*([A-J])\s*[-ââ]\s+",
    ]
    for pat in patterns:
        for m in re.finditer(pat, s):
            labels.add(m.group(1).upper())
    labels = sorted(labels)
    return labels if len(labels) >= 2 else list("ABCDEFGHIJ")


def clean_mmlu_pro_completion(text: str) -> str:
    """Execute clean mmlu pro completion.
    
    Args:
        text: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    if not text:
        return ""
    s = str(text).strip()
    tail = re.split(r"(?i)</think>", s)[-1].strip()

    marker_patterns = [
        r"(?i)\bfinal\s+answer\b\s*(?:is|:|ïŒ)?\s*[\(\[]?\s*([A-J])\b",
        r"(?i)\banswer\b\s*(?:is|:|ïŒ)?\s*[\(\[]?\s*([A-J])\b",
    ]
    for part in (tail, s):
        for pat in marker_patterns:
            matches = list(re.finditer(pat, part))
            if matches:
                return matches[-1].group(1).upper()

    m = re.search(r"^\s*[\(\[]?\s*([A-J])\s*[\)\]\.:ïŒ-]", tail)
    if m:
        return m.group(1).upper()

    lines = [x.strip() for x in tail.splitlines() if x.strip()]
    for line in reversed(lines[-5:]):
        m = re.search(r"^\s*[\(\[]?\s*([A-J])\s*[\)\]\.:ïŒ-]?", line)
        if m:
            return m.group(1).upper()

    matches = re.findall(r"(?<![A-Za-z])([A-J])(?![A-Za-z])", tail)
    if matches:
        return matches[-1].upper()
    return ""


def normalize_label_token(tok: str) -> str:
    """Execute normalize label token.
    
    Args:
        tok: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    s = str(tok).strip()
    s = s.replace("Ä ", "").strip()
    s = s.lstrip("([")
    s = s.rstrip("]).,:ïŒ;")
    if len(s) >= 1 and s[0].upper() in list("ABCDEFGHIJ"):
        if len(s) == 1 or not s[1].isalpha():
            return s[0].upper()
    return ""


# ===========================
# vLLM likelihood helpers for MMLU-Pro
# ===========================

def post_vllm_completion_json(
    base_url: str,
    model_name: str,
    prompts: List[str],
    max_tokens: int = 1,
    temperature: float = 0.0,
    top_p: float = 1.0,
    logprobs: int = 20,
    timeout: float = 300.0,
) -> Dict[str, Any]:
    """Execute post vllm completion json.
    
    Args:
        base_url: Input value consumed by this function.
        model_name: Input value consumed by this function.
        prompts: Input value consumed by this function.
        max_tokens: Input value consumed by this function.
        temperature: Input value consumed by this function.
        top_p: Input value consumed by this function.
        logprobs: Input value consumed by this function.
        timeout: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    payload = {
        "model": model_name,
        "prompt": prompts,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "logprobs": logprobs,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        base_url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def score_mmlu_labels_with_vllm(
    base_url: str,
    model_name: str,
    prompts: List[str],
    label_sets: List[List[str]],
    top_logprobs: int = 20,
    timeout: float = 300.0,
) -> Tuple[List[str], List[Dict[str, float]]]:
    """Execute score mmlu labels with vllm.
    
    Args:
        base_url: Input value consumed by this function.
        model_name: Input value consumed by this function.
        prompts: Input value consumed by this function.
        label_sets: Input value consumed by this function.
        top_logprobs: Input value consumed by this function.
        timeout: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    if not prompts:
        return [], []

    resp = post_vllm_completion_json(
        base_url=base_url,
        model_name=model_name,
        prompts=prompts,
        max_tokens=1,
        temperature=0.0,
        top_p=1.0,
        logprobs=top_logprobs,
        timeout=timeout,
    )

    choices = resp.get("choices", [])
    choices = sorted(choices, key=lambda x: int(x.get("index", 0)))

    preds, score_dicts = [], []
    for choice, labels in zip(choices, label_sets):
        logprobs_obj = choice.get("logprobs") or {}
        top_logprobs_list = logprobs_obj.get("top_logprobs") or []
        top0 = top_logprobs_list[0] if top_logprobs_list and top_logprobs_list[0] is not None else {}

        scores = {lab: -1e9 for lab in labels}
        for tok, lp in top0.items():
            norm = normalize_label_token(tok)
            if norm in scores:
                try:
                    scores[norm] = max(scores[norm], float(lp))
                except Exception:
                    pass

        if all(v <= -1e8 for v in scores.values()):
            text = choice.get("text", "")
            pred = clean_mmlu_pro_completion(text)
            if pred not in scores:
                pred = labels[0]
        else:
            pred = max(scores.items(), key=lambda x: x[1])[0]

        preds.append(pred)
        score_dicts.append(scores)

    return preds, score_dicts


# ===========================
# Checkpoint loading
# ===========================

def load_policy_state_and_infer_shapes(router_ckpt: str):
    """
    Load the trainable policy head state.

    New span-level checkpoints contain:
      usage_pos_emb.*
      trunk.*
      policy_head.*
      length_head.*
      value_head.*

    Old token-level checkpoints do not contain length_head.*. They are still
    loadable, but length_head will be randomly initialized, which is only useful
    for debugging or force_action baselines.
    """
    if not os.path.exists(router_ckpt):
        raise FileNotFoundError(f"Router checkpoint not found: {router_ckpt}")

    print(f"Loading router checkpoint: {router_ckpt}")
    state = torch.load(router_ckpt, map_location="cpu")

    if isinstance(state, dict):
        for key in ["state_dict", "model_state_dict", "policy_state_dict"]:
            if key in state and isinstance(state[key], dict):
                state = state[key]
                break

    filtered: Dict[str, torch.Tensor] = {}
    for k, v in state.items():
        nk = k
        if nk.startswith("module."):
            nk = nk[len("module."):]
        nk = nk.replace("feature_extractor.module.", "feature_extractor.")

        if nk.startswith(("usage_pos_emb.", "trunk.", "policy_head.", "length_head.", "value_head.")):
            filtered[nk] = v

    if not filtered:
        raise RuntimeError(f"No IncrementalRouterPolicy keys found in checkpoint: {router_ckpt}")

    policy_T = None
    ckpt_hidden_size = None
    ckpt_max_piece_tokens = None

    if "usage_pos_emb.weight" in filtered:
        policy_T = int(filtered["usage_pos_emb.weight"].shape[0])
        ckpt_hidden_size = int(filtered["usage_pos_emb.weight"].shape[1])

    if "length_head.weight" in filtered:
        length_rows = int(filtered["length_head.weight"].shape[0])
        if length_rows % 2 != 0:
            raise RuntimeError(
                f"V2 conditional length_head must have 2*L rows, got {length_rows}"
            )
        ckpt_max_piece_tokens = length_rows // 2

    print(f"[CKPT] loaded trainable policy keys={len(filtered)}")
    if policy_T is not None:
        print(f"[CKPT] policy_T={policy_T}, ckpt_hidden_size={ckpt_hidden_size}")
    if ckpt_max_piece_tokens is not None:
        print(f"[CKPT] ckpt_max_piece_tokens={ckpt_max_piece_tokens}")
    else:
        print("[CKPT Warning] no length_head found; this looks like an old token-level checkpoint.")

    return filtered, policy_T, ckpt_hidden_size, ckpt_max_piece_tokens


# ===========================
# Router loading
# ===========================

@torch.no_grad()
def load_router_and_clients(router_ckpt: str, max_big_usage: int, cli_max_piece_tokens: int = -1):
    """Execute load router and clients.
    
    Args:
        router_ckpt: Input value consumed by this function.
        max_big_usage: Input value consumed by this function.
        cli_max_piece_tokens: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    cfg = cj.Config()

    # Keep CLI behavior: --max_new_tokens controls the generated-token budget.
    cfg.max_new_tokens = int(max_big_usage)

    if cli_max_piece_tokens is not None and int(cli_max_piece_tokens) > 0:
        cfg.max_piece_tokens = int(cli_max_piece_tokens)

    router_device_ids = cj.parse_router_devices(cfg.router_devices)

    if torch.cuda.is_available():
        if not router_device_ids:
            router_device_ids = [0]
        n_cuda = torch.cuda.device_count()
        bad = [d for d in router_device_ids if d < 0 or d >= n_cuda]
        if bad:
            raise ValueError(
                f"Invalid ROUTER_DEVICES={router_device_ids}; torch.cuda.device_count()={n_cuda}"
            )
        devices = [torch.device(f"cuda:{d}") for d in router_device_ids]
    else:
        devices = [torch.device("cpu")]

    head_device = devices[0]
    print(f"Router devices: {[str(d) for d in devices]}")
    print(f"Head device: {head_device}")

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        cfg.tokenizer_name,
        local_files_only=True,
        trust_remote_code=True,
        use_fast=True,
    )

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

    print("Reading router hidden size from SLM backbone config...")
    tmp_model = cj.load_causal_lm_local(cfg.slm_model_name, dtype=backbone_dtype)
    hidden_size = int(getattr(tmp_model.config, "hidden_size", getattr(tmp_model.config, "n_embd", 256)))
    del tmp_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"Router backbone hidden_size={hidden_size}")

    policy_state, policy_T, ckpt_hidden_size, ckpt_max_piece_tokens = load_policy_state_and_infer_shapes(router_ckpt)

    if ckpt_hidden_size is not None and int(ckpt_hidden_size) != int(hidden_size):
        raise RuntimeError(
            f"Hidden size mismatch: checkpoint={ckpt_hidden_size}, router_backbone={hidden_size}"
        )

    if policy_T is None:
        policy_T = int(max_big_usage)

    if int(max_big_usage) > int(policy_T):
        print(
            f"[Warning] max_new_tokens={max_big_usage} > policy_T={policy_T}. "
            f"Usage embeddings beyond policy_T will be skipped."
        )

    if ckpt_max_piece_tokens is not None:
        policy_max_piece_tokens = int(ckpt_max_piece_tokens)
        if int(getattr(cfg, "max_piece_tokens", policy_max_piece_tokens)) != policy_max_piece_tokens:
            print(
                f"[Info] Override cfg.max_piece_tokens={getattr(cfg, 'max_piece_tokens', None)} "
                f"with checkpoint length_head size={policy_max_piece_tokens}."
            )
        cfg.max_piece_tokens = policy_max_piece_tokens
    else:
        policy_max_piece_tokens = int(getattr(cfg, "max_piece_tokens", 1))

    print("Initializing multi-GPU incremental router...")
    router = cj.MultiGPUIncrementalRouter(
        devices=devices,
        model_name=cfg.slm_model_name,
        dtype=backbone_dtype,
        tokenizer=tokenizer,
        router_num_layers=cfg.router_num_layers,
        pad_token_id=tokenizer.pad_token_id,
    )

    print("Initializing span-level IncrementalRouterPolicy...")
    policy = cj.IncrementalRouterPolicy(
        hidden_size=hidden_size,
        max_big_usage=policy_T,
        max_piece_tokens=policy_max_piece_tokens,
        dropout=0.0,
    ).to(head_device)

    current = policy.state_dict()
    compatible_state = {}
    skipped_mismatch = []
    for k, v in policy_state.items():
        if k in current and tuple(current[k].shape) == tuple(v.shape):
            compatible_state[k] = v
        elif k in current:
            skipped_mismatch.append((k, tuple(v.shape), tuple(current[k].shape)))

    missing, unexpected = policy.load_state_dict(compatible_state, strict=False)

    print(f"[CKPT] loaded_keys={len(compatible_state)} missing={len(missing)} unexpected={len(unexpected)}")
    if skipped_mismatch:
        print("[CKPT Warning] skipped shape-mismatched keys:", skipped_mismatch[:20])
    if missing:
        print("[CKPT] first missing keys:", missing[:20])
    if unexpected:
        print("[CKPT] first unexpected keys:", unexpected[:20])

    trainable_prefixes = ("usage_pos_emb.", "trunk.", "policy_head.", "length_head.")
    trainable_missing = [k for k in missing if k.startswith(trainable_prefixes)]
    if trainable_missing:
        print("[CKPT Warning] Missing trainable router keys:", trainable_missing[:20])
        if any(k.startswith("length_head.") for k in trainable_missing):
            print("[CKPT Warning] length_head is not loaded; span length decisions are random/untrained.")
    else:
        print("[CKPT] Trainable span-level router keys loaded cleanly.")

    policy.eval()

    print("Initializing vLLM clients...")
    slm_client = cj.VLLMOpenAIBatchClient(
        cfg.slm_base_url,
        cfg.slm_model_name,
        timeout=getattr(cfg, "request_timeout", 300.0),
    )
    llm_client = cj.VLLMOpenAIBatchClient(
        cfg.llm_base_url,
        cfg.llm_model_name,
        timeout=getattr(cfg, "request_timeout", 300.0),
    )

    return cfg, head_device, tokenizer, router, policy, slm_client, llm_client


# ===========================
# Span-level generation helpers
# ===========================

def resolve_router_prefill_max_len(cfg: cj.Config, max_input_length: int) -> int:
    """Execute resolve router prefill max len.
    
    Args:
        cfg: Input value consumed by this function.
        max_input_length: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    if max_input_length is not None and int(max_input_length) > 0:
        return int(max_input_length)
    if getattr(cfg, "router_prefill_max_len", -1) > 0:
        return int(cfg.router_prefill_max_len)
    return int(cfg.max_query_len + 64)


def collect_stop_strings(tokenizer) -> List[str]:
    """Execute collect stop strings.
    
    Args:
        tokenizer: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    stops = ["<|im_end|>", "<|endoftext|>"]
    if getattr(tokenizer, "eos_token", None):
        stops.append(str(tokenizer.eos_token))
    if getattr(tokenizer, "eos_token_id", None) is not None:
        try:
            eos_decoded = tokenizer.decode([int(tokenizer.eos_token_id)], skip_special_tokens=False)
            if eos_decoded:
                stops.append(str(eos_decoded))
        except Exception:
            pass
    return sorted(set(x for x in stops if x), key=len, reverse=True)


def strip_at_first_stop(piece: str, stop_strings: List[str]) -> Tuple[str, bool]:
    """Execute strip at first stop.
    
    Args:
        piece: Input value consumed by this function.
        stop_strings: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    if not piece:
        return "", False
    first = None
    for s in stop_strings:
        j = piece.find(s)
        if j >= 0 and (first is None or j < first):
            first = j
    if first is None:
        return piece, False
    return piece[:first], True


def piece_token_len(tokenizer, piece: str, requested_len: int) -> int:
    """Execute piece token len.
    
    Args:
        tokenizer: Input value consumed by this function.
        piece: Input value consumed by this function.
        requested_len: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    if not piece:
        return 0
    try:
        n = len(tokenizer.encode(piece, add_special_tokens=False))
    except Exception:
        n = requested_len
    return max(1, min(int(requested_len), int(n)))


def policy_forward(policy, feat_lm: torch.Tensor, usage_emb: torch.Tensor):
    """Execute policy forward.
    
    Args:
        policy: Input value consumed by this function.
        feat_lm: Input value consumed by this function.
        usage_emb: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    out = policy.forward_from_features(feat_lm, usage_emb)
    if isinstance(out, tuple) and len(out) == 3:
        model_logits, length_logits, value = out
    elif isinstance(out, tuple) and len(out) == 2:
        # Backward-compatible fallback for old token-level policy.
        model_logits, value = out
        length_logits = None
    else:
        raise RuntimeError("Unexpected output from policy.forward_from_features")
    return model_logits, length_logits, value


def select_piece_lens(
    *,
    length_logits: Optional[torch.Tensor],
    model_actions: torch.Tensor,
    alive: torch.Tensor,
    remaining: torch.Tensor,
    cfg,
    use_argmax: bool,
    force_piece_len: int = -1,
) -> torch.Tensor:
    """Execute select piece lens.
    
    Args:
        length_logits: Input value consumed by this function.
        model_actions: Input value consumed by this function.
        alive: Input value consumed by this function.
        remaining: Input value consumed by this function.
        cfg: Input value consumed by this function.
        use_argmax: Input value consumed by this function.
        force_piece_len: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    head_device = alive.device
    max_piece_tokens = int(getattr(cfg, "max_piece_tokens", 1))

    if force_piece_len is not None and int(force_piece_len) > 0:
        lens = torch.full((alive.shape[0],), int(force_piece_len), device=head_device, dtype=torch.long)
        lens = torch.minimum(lens, remaining.clamp_min(1))
        return lens

    if length_logits is None:
        lens = torch.ones((alive.shape[0],), device=head_device, dtype=torch.long)
        return lens

    if length_logits.ndim != 3 or int(length_logits.shape[1]) != 2:
        raise RuntimeError(
            f"Expected V2 length_logits [batch,2,L], got {tuple(length_logits.shape)}"
        )

    batch_ids = torch.arange(length_logits.shape[0], device=head_device)
    conditional_logits = length_logits[batch_ids, model_actions]
    Lmax = int(conditional_logits.shape[-1])
    max_piece_tokens = min(max_piece_tokens, Lmax)
    logits = conditional_logits[:, :max_piece_tokens]

    len_ids = torch.arange(max_piece_tokens, device=head_device).unsqueeze(0)  # 0..Lmax-1
    valid_len = len_ids < remaining.clamp_min(0).unsqueeze(1)
    logits_masked = logits.masked_fill(~valid_len, -1e9)
    logits_masked = torch.where(alive.unsqueeze(1), logits_masked, torch.zeros_like(logits_masked))

    if use_argmax:
        length_actions = torch.argmax(logits_masked, dim=-1)
    else:
        length_dist = torch.distributions.Categorical(logits=logits_masked)
        length_actions = length_dist.sample()

    return length_actions + 1


@torch.inference_mode()
def generate_batch_with_router(
    queries,
    cfg,
    device,
    tokenizer,
    router,
    policy,
    slm_client,
    llm_client,
    max_input_length=-1,
    max_new_tokens=512,
    use_argmax=True,
    inner_log_interval: int = 20,
    force_action: str = "router",
    force_piece_len: int = -1,
    enable_thinking_override: Optional[bool] = None,
    stop_on_mmlu_answer: bool = False,
):
    """Execute generate batch with router.
    
    Args:
        queries: Input value consumed by this function.
        cfg: Input value consumed by this function.
        device: Input value consumed by this function.
        tokenizer: Input value consumed by this function.
        router: Input value consumed by this function.
        policy: Input value consumed by this function.
        slm_client: Input value consumed by this function.
        llm_client: Input value consumed by this function.
        max_input_length: Input value consumed by this function.
        max_new_tokens: Input value consumed by this function.
        use_argmax: Input value consumed by this function.
        inner_log_interval: Input value consumed by this function.
        force_action: Input value consumed by this function.
        force_piece_len: Input value consumed by this function.
        enable_thinking_override: Input value consumed by this function.
        stop_on_mmlu_answer: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    batch_size = len(queries)
    head_device = router.head_device
    T = int(max_new_tokens)
    hidden_size = int(getattr(policy, "hidden_size", policy.usage_pos_emb.weight.shape[1]))

    partial_answers = [""] * batch_size

    slm_counts = [0] * batch_size
    llm_counts = [0] * batch_size
    token_action_traces = [[] for _ in range(batch_size)]
    decision_traces = [[] for _ in range(batch_size)]
    requested_span_traces = [[] for _ in range(batch_size)]
    actual_span_traces = [[] for _ in range(batch_size)]

    alive = torch.ones((batch_size,), device=head_device, dtype=torch.bool)
    gen_counts = torch.zeros((batch_size,), device=head_device, dtype=torch.long)

    prompt_enable_thinking = bool(cfg.enable_thinking) if enable_thinking_override is None else bool(enable_thinking_override)
    base_prompts = [
        cj.build_prompt_for_generate(prompt_enable_thinking, tokenizer, queries[i], "")
        for i in range(batch_size)
    ]

    prefill_max_len = resolve_router_prefill_max_len(cfg, max_input_length)
    router.init_states(base_prompts, max_length=prefill_max_len)

    stop_strings = collect_stop_strings(tokenizer)

    usage_emb = torch.zeros((batch_size, hidden_size), device=head_device, dtype=torch.float32)
    executor = ThreadPoolExecutor(max_workers=max(2, int(getattr(cfg, "generation_workers", 2))))

    def run_generation(name: str, client: cj.VLLMOpenAIBatchClient, indices: List[int], max_tokens: int):
        """Execute run generation.
        
        Args:
            name: Input value consumed by this function.
            client: Input value consumed by this function.
            indices: Input value consumed by this function.
            max_tokens: Input value consumed by this function.
        
        Returns:
            The value produced by this function, or ``None`` for side-effect-only operations.
        """
        generation_prompts = [base_prompts[i] + partial_answers[i] for i in indices]
        tokens = client.generate_batch(
            generation_prompts,
            max_new_tokens=int(max_tokens),
            temperature=0,
            top_p=1,
            top_k=-1,
        )
        return name, indices, tokens, int(max_tokens)

    try:
        step_id = 0
        while int(alive.sum().item()) > 0:
            if int(gen_counts.max().item()) >= T:
                break

            if inner_log_interval and inner_log_interval > 0 and step_id % inner_log_interval == 0:
                alive_n = int(alive.sum().item())
                avg_tokens = float(gen_counts.float().mean().detach().cpu().item())
                print(
                    f"[inner-gen] step={step_id} token_budget={T} "
                    f"alive={alive_n}/{batch_size} avg_tokens={avg_tokens:.2f}",
                    flush=True,
                )

            feat_lm = router.gather_features(batch_size, hidden_size).to(torch.float32)
            model_logits, length_logits, _ = policy_forward(policy, feat_lm, usage_emb)

            if force_action == "llm":
                model_actions_t = torch.ones((batch_size,), device=head_device, dtype=torch.long)
            elif force_action == "slm":
                model_actions_t = torch.zeros((batch_size,), device=head_device, dtype=torch.long)
            else:
                if use_argmax:
                    model_actions_t = torch.argmax(model_logits, dim=-1)
                else:
                    model_dist = torch.distributions.Categorical(logits=model_logits)
                    model_actions_t = model_dist.sample()

            model_actions_t = model_actions_t * alive.long()
            remaining = (T - gen_counts).clamp_min(0)
            piece_lens_t = select_piece_lens(
                length_logits=length_logits,
                model_actions=model_actions_t,
                alive=alive,
                remaining=remaining,
                cfg=cfg,
                use_argmax=use_argmax,
                force_piece_len=force_piece_len,
            )
            piece_lens_t = torch.minimum(piece_lens_t, remaining.clamp_min(1))

            active_indices = torch.nonzero(alive & (remaining > 0), as_tuple=False).squeeze(1).tolist()
            if not active_indices:
                break

            actions_cpu = model_actions_t.detach().cpu()
            lens_cpu = piece_lens_t.detach().cpu()

            grouped: Dict[Tuple[str, int], List[int]] = {}
            for i in active_indices:
                action = int(actions_cpu[i])
                req_len = int(lens_cpu[i])
                model_name = "SLM" if action == 0 else "LLM"
                grouped.setdefault((model_name, req_len), []).append(i)

                decision_traces[i].append(action)
                requested_span_traces[i].append(req_len)

            if inner_log_interval and inner_log_interval > 0 and step_id % inner_log_interval == 0:
                n_slm = sum(len(v) for (m, _), v in grouped.items() if m == "SLM")
                n_llm = sum(len(v) for (m, _), v in grouped.items() if m == "LLM")
                avg_req = sum(int(lens_cpu[i]) for i in active_indices) / max(1, len(active_indices))
                print(
                    f"[inner-gen] step={step_id} decisions={len(active_indices)} "
                    f"slm={n_slm} llm={n_llm} avg_req_span={avg_req:.2f}",
                    flush=True,
                )

            pieces = [""] * batch_size
            next_alive = [bool(x) for x in alive.detach().cpu().tolist()]
            futures = []

            for (model_name, req_len), indices in grouped.items():
                client = slm_client if model_name == "SLM" else llm_client
                futures.append(executor.submit(run_generation, model_name, client, indices, req_len))

            usage_add = torch.zeros_like(usage_emb)

            for fut in futures:
                _name, indices, tokens, req_len = fut.result()
                for i, raw_piece in zip(indices, tokens):
                    raw_piece = raw_piece or ""
                    clean_piece, eos_hit = strip_at_first_stop(raw_piece, stop_strings)

                    current_text = partial_answers[i] + clean_piece
                    mmlu_answer_hit = False
                    if stop_on_mmlu_answer:
                        text_now = current_text.strip()
                        mmlu_answer_hit = bool(
                            re.search(
                                r"(?is)\b(?:final\s+answer|answer)\b\s*(?:is|:|ïŒ)?\s*[\(\[]?\s*([A-J])\b\s*$",
                                text_now,
                            )
                            or re.search(
                                r"(?is)</think>\s*[\r\n\s]*[\(\[]?\s*([A-J])\s*[\)\]\.:ïŒ-]",
                                text_now,
                            )
                            or re.search(
                                r"(?is)^\s*[\(\[]?\s*([A-J])\s*[\)\]\.:ïŒ-]?\s*$",
                                text_now,
                            )
                        )

                    start_pos = int(gen_counts[i].item())
                    actual_len = piece_token_len(tokenizer, clean_piece, req_len)
                    end_pos = min(T, start_pos + actual_len)

                    pieces[i] = clean_piece
                    partial_answers[i] += clean_piece
                    actual_span_traces[i].append(actual_len)

                    action = int(actions_cpu[i])
                    if actual_len > 0 and start_pos < T:
                        if action == 1:
                            llm_counts[i] += actual_len
                        else:
                            slm_counts[i] += actual_len

                        token_action_traces[i].extend([action] * actual_len)
                        gen_counts[i] = end_pos

                        if action == 1:
                            emb_T = int(policy.usage_pos_emb.weight.size(0))
                            emb_start = min(start_pos, emb_T)
                            emb_end = min(end_pos, emb_T)
                            if emb_start < emb_end:
                                usage_add[i] = policy.usage_pos_emb.weight[emb_start:emb_end].sum(dim=0)

                    if (
                        raw_piece == ""
                        or eos_hit
                        or mmlu_answer_hit
                        or int(gen_counts[i].item()) >= T
                    ):
                        next_alive[i] = False

            usage_emb = usage_emb + usage_add
            alive = torch.tensor(next_alive, device=head_device, dtype=torch.bool)
            alive = alive & (gen_counts < T)

            # Update the frozen router backbone with the actual generated piece.
            router.update_from_pieces(pieces, [bool(x) for x in alive.detach().cpu().tolist()])
            step_id += 1

    finally:
        executor.shutdown(wait=True)

    outputs = []
    stats_list = []

    for i in range(batch_size):
        total = slm_counts[i] + llm_counts[i]
        token_trace = token_action_traces[i]

        switch_count = 0
        for j in range(1, len(token_trace)):
            if int(token_trace[j]) != int(token_trace[j - 1]):
                switch_count += 1
        switch_ratio = switch_count / max(1, total)

        decision_count = len(decision_traces[i])
        avg_requested_span = sum(requested_span_traces[i]) / max(1, len(requested_span_traces[i]))
        avg_actual_span = sum(actual_span_traces[i]) / max(1, len(actual_span_traces[i]))

        outputs.append(partial_answers[i].strip())
        stats_list.append(
            {
                "slm_tokens": slm_counts[i],
                "llm_tokens": llm_counts[i],
                "total_tokens": total,
                "llm_usage_ratio": llm_counts[i] / max(1, total),
                "switch_count": switch_count,
                "switch_ratio": switch_ratio,
                "decision_count": decision_count,
                "decisions_per_token": decision_count / max(1, total),
                "avg_requested_span_len": avg_requested_span,
                "avg_actual_span_len": avg_actual_span,
                "action_trace": token_trace,
                "decision_trace": decision_traces[i],
                "requested_span_trace": requested_span_traces[i],
                "actual_span_trace": actual_span_traces[i],
            }
        )

    return outputs, stats_list


@torch.inference_mode()
def generate_mmlu_pro_direct_likelihood_batch(
    queries,
    cfg,
    device,
    tokenizer,
    router,
    policy,
    slm_client,
    llm_client,
    max_input_length=-1,
    use_argmax=True,
    force_action: str = "router",
    label_top_logprobs: int = 20,
):
    """
    Standard no-think MMLU-Pro label-likelihood evaluation.

    The router still selects which model scores the answer position. Span length
    is irrelevant here because label likelihood is a one-token scoring call.
    """
    batch_size = len(queries)
    head_device = router.head_device

    instructions = [build_mmlu_pro_instruction(q, think_mode=False, likelihood_mode=True) for q in queries]
    label_sets = [extract_mmlu_pro_labels(q) for q in queries]

    base_prompts = [
        cj.build_prompt_for_generate(False, tokenizer, instructions[i], "")
        for i in range(batch_size)
    ]

    prefill_max_len = resolve_router_prefill_max_len(cfg, max_input_length)
    router.init_states(base_prompts, max_length=prefill_max_len)

    hidden_size = int(getattr(policy, "hidden_size", policy.usage_pos_emb.weight.shape[1]))
    usage_emb = torch.zeros((batch_size, hidden_size), device=head_device, dtype=torch.float32)

    feat_lm = router.gather_features(batch_size, hidden_size).to(torch.float32)
    model_logits, _length_logits, _ = policy_forward(policy, feat_lm, usage_emb)

    if force_action == "llm":
        actions_t = torch.ones((batch_size,), device=head_device, dtype=torch.long)
    elif force_action == "slm":
        actions_t = torch.zeros((batch_size,), device=head_device, dtype=torch.long)
    else:
        if use_argmax:
            actions_t = torch.argmax(model_logits, dim=-1)
        else:
            dist = torch.distributions.Categorical(logits=model_logits)
            actions_t = dist.sample()

    actions_cpu = actions_t.detach().cpu().tolist()
    slm_indices = [i for i, a in enumerate(actions_cpu) if int(a) == 0]
    llm_indices = [i for i, a in enumerate(actions_cpu) if int(a) == 1]

    print(f"[mmlu-pro likelihood] slm={len(slm_indices)} llm={len(llm_indices)}", flush=True)

    responses = [""] * batch_size
    label_scores = [{} for _ in range(batch_size)]

    if slm_indices:
        prompts = [base_prompts[i] for i in slm_indices]
        labs = [label_sets[i] for i in slm_indices]
        preds, scores = score_mmlu_labels_with_vllm(
            base_url=cfg.slm_base_url,
            model_name=cfg.slm_model_name,
            prompts=prompts,
            label_sets=labs,
            top_logprobs=label_top_logprobs,
            timeout=getattr(cfg, "request_timeout", 300.0),
        )
        for i, pred, score in zip(slm_indices, preds, scores):
            responses[i] = pred
            label_scores[i] = score

    if llm_indices:
        prompts = [base_prompts[i] for i in llm_indices]
        labs = [label_sets[i] for i in llm_indices]
        preds, scores = score_mmlu_labels_with_vllm(
            base_url=cfg.llm_base_url,
            model_name=cfg.llm_model_name,
            prompts=prompts,
            label_sets=labs,
            top_logprobs=label_top_logprobs,
            timeout=getattr(cfg, "request_timeout", 300.0),
        )
        for i, pred, score in zip(llm_indices, preds, scores):
            responses[i] = pred
            label_scores[i] = score

    stats_list = []
    for i, a in enumerate(actions_cpu):
        action = int(a)
        stats_list.append(
            {
                "slm_tokens": 1 if action == 0 else 0,
                "llm_tokens": 1 if action == 1 else 0,
                "total_tokens": 1,
                "llm_usage_ratio": 1.0 if action == 1 else 0.0,
                "switch_count": 0,
                "switch_ratio": 0.0,
                "decision_count": 1,
                "decisions_per_token": 1.0,
                "avg_requested_span_len": 1.0,
                "avg_actual_span_len": 1.0,
                "action_trace": [action],
                "decision_trace": [action],
                "requested_span_trace": [1],
                "actual_span_trace": [1],
                "mmlu_pro_eval_mode": "direct_likelihood",
                "mmlu_pro_label_scores": label_scores[i],
            }
        )

    return responses, stats_list


# ===========================
# Task runner
# ===========================

def run_router_gen(
    cfg,
    device,
    tokenizer,
    router,
    policy,
    slm_client,
    llm_client,
    input_path,
    output_path,
    query_key,
    resp_key,
    is_json=False,
    batch_size=8,
    max_input_length=-1,
    max_new_tokens=512,
    task_type="general",
    limit: Optional[int] = None,
    use_argmax: bool = True,
    inner_log_interval: int = 20,
    force_action: str = "router",
    force_piece_len: int = -1,
    mmlu_pro_eval_mode: str = "think_generate",
    mmlu_pro_label_top_logprobs: int = 20,
):
    """Execute run router gen.
    
    Args:
        cfg: Input value consumed by this function.
        device: Input value consumed by this function.
        tokenizer: Input value consumed by this function.
        router: Input value consumed by this function.
        policy: Input value consumed by this function.
        slm_client: Input value consumed by this function.
        llm_client: Input value consumed by this function.
        input_path: Input value consumed by this function.
        output_path: Input value consumed by this function.
        query_key: Input value consumed by this function.
        resp_key: Input value consumed by this function.
        is_json: Input value consumed by this function.
        batch_size: Input value consumed by this function.
        max_input_length: Input value consumed by this function.
        max_new_tokens: Input value consumed by this function.
        task_type: Input value consumed by this function.
        limit: Input value consumed by this function.
        use_argmax: Input value consumed by this function.
        inner_log_interval: Input value consumed by this function.
        force_action: Input value consumed by this function.
        force_piece_len: Input value consumed by this function.
        mmlu_pro_eval_mode: Input value consumed by this function.
        mmlu_pro_label_top_logprobs: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    print(f"Generating for {input_path} with Comb Jelly span-level router...")
    print(f"Batch size: {batch_size}")
    print(f"Max input length / router prefill length: {max_input_length}")
    print(f"Max new token budget: {max_new_tokens}")
    print(f"Max piece tokens: {getattr(cfg, 'max_piece_tokens', 'NA')}")
    print(f"Force action: {force_action}")
    print(f"Force piece len: {force_piece_len}")
    print(f"Task type: {task_type}")
    if task_type == "mmlu_pro":
        print(f"MMLU-Pro eval mode: {mmlu_pro_eval_mode}")

    data = load_json_or_jsonl(input_path, is_json=is_json)
    if limit is not None and limit > 0:
        data = data[:limit]

    all_stats = []
    total_batches = (len(data) + batch_size - 1) // batch_size

    for batch_id, start in enumerate(tqdm(range(0, len(data), batch_size)), start=1):
        batch_items = data[start:start + batch_size]
        end = min(start + batch_size, len(data))
        print(
            f"[batch] {batch_id}/{total_batches} examples={start}:{end} batch_size={len(batch_items)}",
            flush=True,
        )

        raw_queries = [item[query_key] for item in batch_items]

        if task_type == "mmlu_pro" and mmlu_pro_eval_mode == "direct_likelihood":
            responses, stats_list = generate_mmlu_pro_direct_likelihood_batch(
                queries=raw_queries,
                cfg=cfg,
                device=device,
                tokenizer=tokenizer,
                router=router,
                policy=policy,
                slm_client=slm_client,
                llm_client=llm_client,
                max_input_length=max_input_length,
                use_argmax=use_argmax,
                force_action=force_action,
                label_top_logprobs=mmlu_pro_label_top_logprobs,
            )
        else:
            queries = []
            for query in raw_queries:
                if task_type == "humaneval":
                    query = build_humaneval_instruction(query)
                elif task_type == "mmlu_pro":
                    query = build_mmlu_pro_instruction(
                        query,
                        think_mode=(mmlu_pro_eval_mode == "think_generate"),
                        likelihood_mode=False,
                    )
                queries.append(query)

            responses, stats_list = generate_batch_with_router(
                queries=queries,
                cfg=cfg,
                device=device,
                tokenizer=tokenizer,
                router=router,
                policy=policy,
                slm_client=slm_client,
                llm_client=llm_client,
                max_input_length=max_input_length,
                max_new_tokens=max_new_tokens,
                use_argmax=use_argmax,
                inner_log_interval=inner_log_interval,
                force_action=force_action,
                force_piece_len=force_piece_len,
                enable_thinking_override=(
                    (mmlu_pro_eval_mode == "think_generate")
                    if task_type == "mmlu_pro" and mmlu_pro_eval_mode in ("direct_generate", "think_generate")
                    else None
                ),
                stop_on_mmlu_answer=(
                    task_type == "mmlu_pro" and mmlu_pro_eval_mode in ("direct_generate", "think_generate")
                ),
            )

        for item, response, stats in zip(batch_items, responses, stats_list):
            if task_type == "humaneval":
                response = clean_humaneval_completion(response)
            elif task_type == "mmlu_pro" and mmlu_pro_eval_mode in ("direct_generate", "think_generate"):
                item["_raw_response"] = response
                response = clean_mmlu_pro_completion(response)

            item[resp_key] = response
            item["_router_stats"] = stats
            all_stats.append(stats)

    save_json_or_jsonl(output_path, data, is_json=is_json)

    if all_stats:
        avg_llm_ratio = sum(x["llm_usage_ratio"] for x in all_stats) / len(all_stats)
        avg_switch_ratio = sum(x["switch_ratio"] for x in all_stats) / len(all_stats)
        avg_switch_count = sum(x["switch_count"] for x in all_stats) / len(all_stats)
        avg_len = sum(x["total_tokens"] for x in all_stats) / len(all_stats)
        avg_decisions = sum(x.get("decision_count", 0) for x in all_stats) / len(all_stats)
        avg_actual_span = sum(x.get("avg_actual_span_len", 0.0) for x in all_stats) / len(all_stats)

        print(
            f"Saved to {output_path}\n"
            f"Average generated tokens: {avg_len:.2f}\n"
            f"Average router decisions: {avg_decisions:.2f}\n"
            f"Average actual span length: {avg_actual_span:.2f}\n"
            f"Average LLM usage ratio: {avg_llm_ratio:.4f}\n"
            f"Average switch count: {avg_switch_count:.2f}\n"
            f"Average switch ratio: {avg_switch_ratio:.4f}\n",
            flush=True,
        )


# ===========================
# Main: old interface + span-level options
# ===========================

def main():
    """Execute main.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--router_ckpt",
        type=str,
        required=True,
        help="Path to router checkpoint, e.g. tulu_checkpoint_incremental/grpo_switch_policy_200.pt",
    )
    parser.add_argument(
        "--task",
        type=str,
        default="gsm8k",
        choices=["gsm8k", "humaneval", "ifeval", "alpacaeval", "mmlu_pro", "all"],
    )
    parser.add_argument("--bench_root", type=str, default="bench_data")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument(
        "--max_input_length",
        type=int,
        default=-1,
        help=(
            "Router initial prefill max length. "
            "-1 means use cfg.router_prefill_max_len or cfg.max_query_len + 64."
        ),
    )
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument(
        "--max_piece_tokens",
        type=int,
        default=-1,
        help="Override MAX_PIECE_TOKENS. -1 means use env/config/checkpoint length_head size.",
    )
    parser.add_argument(
        "--force_piece_len",
        type=int,
        default=-1,
        help=(
            "Force each router decision to request this many tokens. "
            "-1 means use length_head. Useful for force_action baselines."
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=-1,
        help="Limit number of examples for quick debugging. -1 means no limit.",
    )
    parser.add_argument(
        "--sample_router",
        action="store_true",
        help="Sample router model/span actions instead of greedy argmax.",
    )
    parser.add_argument(
        "--inner_log_interval",
        type=int,
        default=20,
        help="Print inner span-generation progress every N router decisions. Use 0 to disable.",
    )
    parser.add_argument(
        "--force_action",
        type=str,
        default="router",
        choices=["router", "slm", "llm"],
        help="Force all model choices to SLM or LLM for sanity checks/baselines.",
    )
    parser.add_argument(
        "--mmlu_pro_eval_mode",
        type=str,
        default="direct_generate",
        choices=["direct_likelihood", "direct_generate", "think_generate"],
        help=(
            "MMLU-Pro evaluation protocol. "
            "direct_likelihood disables think mode and scores option-label likelihood; "
            "direct_generate disables think mode, generates a short answer, and parses the label; "
            "think_generate enables think mode, generates reasoning, and parses final answer."
        ),
    )
    parser.add_argument(
        "--mmlu_pro_label_top_logprobs",
        type=int,
        default=20,
        help="Top logprobs requested from vLLM for MMLU-Pro direct_likelihood mode.",
    )

    args = parser.parse_args()

    bench_root = Path(args.bench_root)
    limit = args.limit if args.limit and args.limit > 0 else None

    cfg, device, tokenizer, router, policy, slm_client, llm_client = load_router_and_clients(
        router_ckpt=args.router_ckpt,
        max_big_usage=args.max_new_tokens,
        cli_max_piece_tokens=args.max_piece_tokens,
    )

    use_argmax = not args.sample_router
    auto_prefill_len = resolve_router_prefill_max_len(cfg, args.max_input_length)

    print("========== Prediction config ==========")
    print(f"device={device}")
    print(f"ROUTER_DEVICES={cfg.router_devices}")
    print(f"ROUTER_NUM_LAYERS={getattr(cfg, 'router_num_layers', -1)}")
    print(f"router_prefill_max_len={getattr(cfg, 'router_prefill_max_len', -1)}")
    print(f"resolved_prefill_max_len={auto_prefill_len}")
    print(f"max_query_len={cfg.max_query_len}")
    print(f"max_new_tokens={args.max_new_tokens}")
    print(f"max_piece_tokens={getattr(cfg, 'max_piece_tokens', 'NA')}")
    print(f"force_piece_len={args.force_piece_len}")
    print(f"argmax_router={use_argmax}")
    print(f"mmlu_pro_eval_mode={args.mmlu_pro_eval_mode}")
    print(f"mmlu_pro_label_top_logprobs={args.mmlu_pro_label_top_logprobs}")
    print("=======================================")

    common_kwargs = dict(
        cfg=cfg,
        device=device,
        tokenizer=tokenizer,
        router=router,
        policy=policy,
        slm_client=slm_client,
        llm_client=llm_client,
        batch_size=args.batch_size,
        max_input_length=args.max_input_length,
        max_new_tokens=args.max_new_tokens,
        limit=limit,
        use_argmax=use_argmax,
        inner_log_interval=args.inner_log_interval,
        force_action=args.force_action,
        force_piece_len=args.force_piece_len,
    )

    if args.task in ["gsm8k", "all"]:
        run_router_gen(
            **common_kwargs,
            input_path=bench_root / "gsm8k/prompts.jsonl",
            output_path=bench_root / "gsm8k/preds.jsonl",
            query_key="query",
            resp_key="response",
            is_json=False,
        )

    if args.task in ["humaneval", "all"]:
        run_router_gen(
            **common_kwargs,
            input_path=bench_root / "humaneval/prompts.jsonl",
            output_path=bench_root / "humaneval/samples.jsonl",
            query_key="query",
            resp_key="completion",
            is_json=False,
            task_type="humaneval",
        )

    if args.task in ["ifeval", "all"]:
        run_router_gen(
            **common_kwargs,
            input_path=bench_root / "ifeval/prompts.jsonl",
            output_path=bench_root / "ifeval/responses.jsonl",
            query_key="prompt",
            resp_key="response",
            is_json=False,
        )

    if args.task in ["alpacaeval", "all"]:
        run_router_gen(
            **common_kwargs,
            input_path=bench_root / "alpacaeval/model_outputs.json",
            output_path=bench_root / "alpacaeval/model_outputs_ours.json",
            query_key="instruction",
            resp_key="output",
            is_json=True,
        )

    if args.task in ["mmlu_pro", "all"]:
        run_router_gen(
            **common_kwargs,
            input_path=bench_root / "mmlu_pro/prompts.jsonl",
            output_path=bench_root / "mmlu_pro/preds.jsonl",
            query_key="query",
            resp_key="response",
            is_json=False,
            task_type="mmlu_pro",
            mmlu_pro_eval_mode=args.mmlu_pro_eval_mode,
            mmlu_pro_label_top_logprobs=args.mmlu_pro_label_top_logprobs,
        )


if __name__ == "__main__":
    main()
