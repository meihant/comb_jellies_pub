#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import random
import re
import statistics
from pathlib import Path
from collections import Counter, defaultdict


LABELS = set("ABCDEFGHIJ")


def load_jsonl(path):
    """Execute load jsonl.
    
    Args:
        path: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def get_gold(x):
    """Execute get gold.
    
    Args:
        x: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    for k in ["answer", "gold", "label", "target", "correct_answer"]:
        if k in x and x[k] is not None:
            s = str(x[k]).strip()
            m = re.search(r"\b([A-J])\b", s)
            if m:
                return m.group(1).upper()
            if len(s) == 1 and s.upper() in LABELS:
                return s.upper()
    return ""


def get_pred(x):
    """Execute get pred.
    
    Args:
        x: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    for k in ["response", "prediction", "pred", "output"]:
        if k in x and x[k] is not None:
            s = str(x[k]).strip()
            m = re.search(r"\b([A-J])\b", s)
            if m:
                return m.group(1).upper()
            if len(s) == 1 and s.upper() in LABELS:
                return s.upper()
    return ""


def get_raw(x):
    """Execute get raw.
    
    Args:
        x: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    for k in ["_raw_response", "raw_response", "output", "response", "prediction"]:
        if k in x and x[k] is not None:
            return str(x[k])
    return ""


def extract_answer_from_raw(text):
    """
    Extract final MMLU-Pro option label from raw generation.

    Supported final-answer formats:
      Answer: I
      Final answer: I
      </think>
      I. $16,337.50
    """
    if not text:
        return ""

    s = str(text).strip()

    # Prefer text after Qwen thinking block.
    tail = re.split(r"(?i)</think>", s)[-1].strip()

    # 1) Explicit answer marker: Answer: I / Final answer is I
    marker_patterns = [
        r"(?i)\bfinal\s+answer\b\s*(?:is|:|：)?\s*[\(\[]?\s*([A-J])\b",
        r"(?i)\banswer\b\s*(?:is|:|：)?\s*[\(\[]?\s*([A-J])\b",
    ]

    for part in (tail, s):
        for pat in marker_patterns:
            matches = list(re.finditer(pat, part))
            if matches:
                return matches[-1].group(1).upper()

    # 2) After </think>, Qwen often outputs: "I. option text", "(I)", "I)"
    m = re.search(r"^\s*[\(\[]?\s*([A-J])\s*[\)\].:：-]", tail)
    if m:
        return m.group(1).upper()

    # 3) Last few non-empty lines may contain final label.
    lines = [x.strip() for x in tail.splitlines() if x.strip()]
    for line in reversed(lines[-5:]):
        m = re.search(r"^\s*[\(\[]?\s*([A-J])\s*[\)\].:：-]?", line)
        if m:
            return m.group(1).upper()

    # 4) Weak fallback: only search tail, not the whole reasoning.
    matches = re.findall(r"(?<![A-Za-z])([A-J])(?![A-Za-z])", tail)
    if matches:
        return matches[-1].upper()

    return ""


def has_answer_marker(text):
    """
    True if raw text contains a recognizable final-answer form.

    Recognized:
      Answer: I
      Final answer: I
      </think>
      I. option text
    """
    if not text:
        return False

    s = str(text).strip()
    tail = re.split(r"(?i)</think>", s)[-1].strip()

    # Explicit answer marker.
    if re.search(
        r"(?i)\b(?:final\s+answer|answer|correct\s+answer)\b\s*(?:is|:|：)?\s*[\(\[]?\s*[A-J]\b",
        s,
    ):
        return True

    # Qwen-style final answer after thinking block: </think>\nI. xxx
    if re.search(
        r"(?is)</think>\s*[\r\n\s]*[\(\[]?\s*[A-J]\s*[\)\].:：-]",
        s,
    ):
        return True

    # If text after </think> begins with a label, count it as final marker.
    if re.search(r"^\s*[\(\[]?\s*[A-J]\s*[\)\].:：-]", tail):
        return True

    return False


def get_total_tokens(x):
    """Execute get total tokens.
    
    Args:
        x: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    stats = x.get("_router_stats") or {}
    v = stats.get("total_tokens", None)
    try:
        return int(v)
    except Exception:
        return None


def preview(text, max_chars=800):
    """Execute preview.
    
    Args:
        text: Input value consumed by this function.
        max_chars: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    text = str(text).replace("\r", "")
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n...[TRUNCATED]..."


def print_item(i, x, max_chars=1200):
    """Execute print item.
    
    Args:
        i: Input value consumed by this function.
        x: Input value consumed by this function.
        max_chars: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    raw = get_raw(x)
    pred = get_pred(x)
    gold = get_gold(x)
    raw_ans = extract_answer_from_raw(raw)
    total_tokens = get_total_tokens(x)

    print("=" * 100)
    print(f"idx            : {i}")
    print(f"id             : {x.get('id', x.get('question_id', ''))}")
    print(f"subject        : {x.get('subject', '')}")
    print(f"gold           : {gold}")
    print(f"response/pred  : {pred}")
    print(f"raw extracted  : {raw_ans}")
    print(f"correct        : {bool(gold and pred and gold == pred)}")
    print(f"answer marker  : {has_answer_marker(raw)}")
    print(f"raw chars      : {len(raw)}")
    print(f"raw words      : {len(raw.split())}")
    print(f"total_tokens   : {total_tokens}")
    print("-" * 100)
    print(preview(raw, max_chars=max_chars))


def main():
    """Execute main.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default="bench_data/mmlu_pro/preds.jsonl")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_new_tokens", type=int, default=512)
    ap.add_argument("--max_chars", type=int, default=1200)
    ap.add_argument(
        "--mode",
        default="mixed",
        choices=[
            "mixed",
            "random",
            "wrong",
            "no_answer_marker",
            "hit_max_len",
            "mismatch_raw_response",
            "correct",
        ],
    )
    args = ap.parse_args()

    path = Path(args.preds)
    rows = load_jsonl(path)

    print("=" * 100)
    print(f"file: {path}")
    print(f"n   : {len(rows)}")

    preds = [get_pred(x) for x in rows]
    golds = [get_gold(x) for x in rows]
    raws = [get_raw(x) for x in rows]
    raw_answers = [extract_answer_from_raw(r) for r in raws]
    token_lens = [get_total_tokens(x) for x in rows]
    token_lens_valid = [x for x in token_lens if x is not None]

    correct_flags = [
        bool(g and p and g == p)
        for g, p in zip(golds, preds)
    ]

    no_pred = [i for i, p in enumerate(preds) if not p]
    no_gold = [i for i, g in enumerate(golds) if not g]
    no_marker = [i for i, r in enumerate(raws) if not has_answer_marker(r)]
    mismatch = [
        i for i, (p, ra) in enumerate(zip(preds, raw_answers))
        if p and ra and p != ra
    ]
    hit_max = [
        i for i, t in enumerate(token_lens)
        if t is not None and t >= args.max_new_tokens
    ]
    wrong = [
        i for i, ok in enumerate(correct_flags)
        if golds[i] and preds[i] and not ok
    ]
    correct = [
        i for i, ok in enumerate(correct_flags)
        if ok
    ]

    print("-" * 100)
    print("Prediction distribution:", dict(Counter(preds)))
    print("Gold distribution      :", dict(Counter(golds)))
    print("Raw extracted dist     :", dict(Counter(raw_answers)))
    print("-" * 100)
    print(f"missing pred           : {len(no_pred)}")
    print(f"missing gold           : {len(no_gold)}")
    print(f"no Answer marker       : {len(no_marker)} / {len(rows)} = {len(no_marker)/max(1,len(rows)):.2%}")
    print(f"response != raw extract: {len(mismatch)} / {len(rows)} = {len(mismatch)/max(1,len(rows)):.2%}")
    print(f"hit max_new_tokens     : {len(hit_max)} / {len(rows)} = {len(hit_max)/max(1,len(rows)):.2%}")
    if golds and any(golds):
        acc = sum(correct_flags) / max(1, sum(1 for g, p in zip(golds, preds) if g and p))
        print(f"accuracy on filled     : {acc:.4f}")

    if token_lens_valid:
        print("-" * 100)
        print(f"total_tokens mean      : {statistics.mean(token_lens_valid):.2f}")
        print(f"total_tokens median    : {statistics.median(token_lens_valid):.2f}")
        print(f"total_tokens max       : {max(token_lens_valid)}")

    print("=" * 100)

    random.seed(args.seed)

    buckets = {
        "random": list(range(len(rows))),
        "wrong": wrong,
        "no_answer_marker": no_marker,
        "hit_max_len": hit_max,
        "mismatch_raw_response": mismatch,
        "correct": correct,
    }

    if args.mode == "mixed":
        plan = [
            ("no_answer_marker", min(5, args.n)),
            ("hit_max_len", min(5, args.n)),
            ("mismatch_raw_response", min(5, args.n)),
            ("wrong", min(5, args.n)),
            ("random", args.n),
        ]

        seen = set()
        for name, k in plan:
            cand = [i for i in buckets[name] if i not in seen]
            if not cand:
                continue
            sample = random.sample(cand, min(k, len(cand)))
            print("\n\n" + "#" * 100)
            print(f"SAMPLE BUCKET: {name} | showing {len(sample)}")
            print("#" * 100)
            for i in sample:
                seen.add(i)
                print_item(i, rows[i], max_chars=args.max_chars)
    else:
        cand = buckets[args.mode]
        sample = random.sample(cand, min(args.n, len(cand)))
        print("\n\n" + "#" * 100)
        print(f"SAMPLE BUCKET: {args.mode} | showing {len(sample)} / {len(cand)}")
        print("#" * 100)
        for i in sample:
            print_item(i, rows[i], max_chars=args.max_chars)


if __name__ == "__main__":
    main()
