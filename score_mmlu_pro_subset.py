#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import gzip
import json
import re
from pathlib import Path
from collections import Counter, defaultdict

LABELS = "ABCDEFGHIJ"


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


def iter_records(path):
    """Execute iter records.
    
    Args:
        path: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    path = Path(path)
    if not path.exists():
        return []

    out = []
    try:
        if path.suffix == ".json":
            with open_text(path) as f:
                obj = json.load(f)
            if isinstance(obj, list):
                out.extend(obj)
            elif isinstance(obj, dict):
                for key in ["data", "examples", "questions", "test", "validation"]:
                    if isinstance(obj.get(key), list):
                        out.extend(obj[key])
                        break
                else:
                    out.extend(obj.values() if all(isinstance(v, dict) for v in obj.values()) else [])
        else:
            with open_text(path) as f:
                for line in f:
                    if line.strip():
                        out.append(json.loads(line))
    except Exception:
        return []

    return [x for x in out if isinstance(x, dict)]


def get_id(x, idx=None):
    """Execute get id.
    
    Args:
        x: Input value consumed by this function.
        idx: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    for k in ["id", "question_id", "qid", "uid"]:
        if x.get(k) is not None:
            return str(x[k])
    if idx is not None:
        return f"mmlu-pro-{idx:05d}"
    return ""


def normalize_label(s):
    """Execute normalize label.
    
    Args:
        s: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    if s is None:
        return ""

    if isinstance(s, int):
        if 0 <= s < len(LABELS):
            return LABELS[s]
        if 1 <= s <= len(LABELS):
            return LABELS[s - 1]
        return ""

    s = str(s).strip()

    m = re.search(r"(?<![A-Za-z])([A-J])(?![A-Za-z])", s)
    if m:
        return m.group(1).upper()

    return ""


def get_gold(x):
    """Execute get gold.
    
    Args:
        x: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    for k in [
        "answer",
        "gold",
        "label",
        "target",
        "correct_answer",
        "correct",
        "answer_label",
        "correct_option",
    ]:
        if k in x:
            lab = normalize_label(x.get(k))
            if lab:
                return lab

    for k in [
        "answer_idx",
        "answer_index",
        "correct_idx",
        "correct_index",
        "label_idx",
        "target_idx",
    ]:
        if k in x:
            lab = normalize_label(x.get(k))
            if lab:
                return lab

    return ""


def clean_pred(text):
    """Execute clean pred.
    
    Args:
        text: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    if not text:
        return ""

    s = str(text).strip()
    tail = re.split(r"(?i)</think>", s)[-1].strip()

    patterns = [
        r"(?i)\b(?:final\s+answer|answer|correct\s+answer)\b\s*(?:is|:|：)?\s*[\(\[]?\s*([A-J])\b",
        r"^\s*[\(\[]?\s*([A-J])\s*[\)\].:：-]?",
    ]

    for part in [tail, s]:
        for pat in patterns:
            m = re.search(pat, part)
            if m:
                return m.group(1).upper()

    m = re.search(r"(?<![A-Za-z])([A-J])(?![A-Za-z])", tail)
    if m:
        return m.group(1).upper()

    return ""


def get_pred(x):
    """Execute get pred.
    
    Args:
        x: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    for k in ["response", "prediction", "pred", "output"]:
        if k in x:
            lab = clean_pred(x.get(k))
            if lab:
                return lab
    return ""


def get_raw(x):
    """Execute get raw.
    
    Args:
        x: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    for k in ["_raw_response", "raw_response", "output", "response", "prediction", "pred"]:
        if k in x and x.get(k) is not None:
            return str(x.get(k))
    return ""


def get_total_tokens(x):
    """Execute get total tokens.
    
    Args:
        x: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    st = x.get("_router_stats") or {}
    try:
        return int(st.get("total_tokens"))
    except Exception:
        return None


def missing_reason(x, max_new_tokens=None):
    """Execute missing reason.
    
    Args:
        x: Input value consumed by this function.
        max_new_tokens: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    raw = get_raw(x)
    total_tokens = get_total_tokens(x)

    if raw.strip() == "":
        return "empty_raw_response"

    if max_new_tokens is not None and total_tokens is not None and total_tokens >= max_new_tokens:
        if not clean_pred(raw):
            return "hit_max_len_without_label"
        return "hit_max_len_but_parseable"

    if not clean_pred(raw):
        return "no_parseable_label_in_raw"

    return "unknown"


def load_gold_map(bench_root, preds_path):
    """Execute load gold map.
    
    Args:
        bench_root: Input value consumed by this function.
        preds_path: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    bench_root = Path(bench_root)
    preds_path = Path(preds_path).resolve()

    candidates = []

    preferred = [
        "test.jsonl",
        "test.json",
        "dev.jsonl",
        "dev.json",
        "validation.jsonl",
        "validation.json",
        "prompts.jsonl",
        "prompts.json",
        "questions.jsonl",
        "questions.json",
    ]

    for name in preferred:
        p = bench_root / name
        if p.exists():
            candidates.append(p)

    for pat in ["*.jsonl", "*.json", "*.jsonl.gz"]:
        for p in bench_root.rglob(pat):
            if p.resolve() != preds_path and p not in candidates:
                candidates.append(p)

    gold_by_id = {}
    meta_by_id = {}

    tried = []

    for path in candidates:
        rows = iter_records(path)
        if not rows:
            continue

        found = 0
        for idx, row in enumerate(rows):
            qid = get_id(row, idx)
            gold = get_gold(row)
            if qid and gold:
                gold_by_id[qid] = gold
                meta_by_id[qid] = {
                    "subject": row.get("subject", row.get("category", "")),
                    "source_file": str(path),
                }
                found += 1

        tried.append((str(path), len(rows), found))

    if not gold_by_id:
        print("[ERROR] Could not find gold labels under:", bench_root)
        print("[debug] tried files:")
        for x in tried[:30]:
            print("  ", x)
        raise SystemExit(1)

    print(f"[gold] loaded {len(gold_by_id)} gold labels from {bench_root}")
    return gold_by_id, meta_by_id


def main():
    """Execute main.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default="bench_data/mmlu_pro/preds.jsonl")
    ap.add_argument("--bench_root", default="bench_data/mmlu_pro")
    ap.add_argument("--max_new_tokens", type=int, default=None)
    ap.add_argument("--save", default="bench_data/results/mmlu_pro_sample_eval.json")
    ap.add_argument("--show_missing", type=int, default=20)
    args = ap.parse_args()

    preds_path = Path(args.preds)
    preds = iter_records(preds_path)

    gold_by_id, meta_by_id = load_gold_map(args.bench_root, preds_path)

    total = len(preds)
    filled = 0
    correct = 0
    missing = 0

    by_subject_total = Counter()
    by_subject_correct = Counter()
    missing_reasons = Counter()

    first_wrong = []
    first_missing = []

    for idx, row in enumerate(preds):
        qid = get_id(row, idx)
        pred = get_pred(row)
        gold = gold_by_id.get(qid, "")
        subject = row.get("subject") or meta_by_id.get(qid, {}).get("subject", "")

        if not subject:
            subject = "unknown"

        by_subject_total[subject] += 1

        if not pred:
            missing += 1
            reason = missing_reason(row, args.max_new_tokens)
            missing_reasons[reason] += 1
            if len(first_missing) < args.show_missing:
                first_missing.append({
                    "idx": idx,
                    "id": qid,
                    "subject": subject,
                    "gold": gold,
                    "raw_response": get_raw(row),
                    "total_tokens": get_total_tokens(row),
                    "reason": reason,
                })
            continue

        filled += 1

        if gold and pred == gold:
            correct += 1
            by_subject_correct[subject] += 1
        else:
            if len(first_wrong) < 20:
                first_wrong.append({
                    "idx": idx,
                    "id": qid,
                    "subject": subject,
                    "gold": gold,
                    "pred": pred,
                    "raw_response": get_raw(row),
                })

    result = {
        "eval_scope": "prediction_file_only",
        "prediction_file": str(preds_path),
        "total": total,
        "filled": filled,
        "correct": correct,
        "missing": missing,
        "accuracy": correct / max(1, total),
        "accuracy_filled": correct / max(1, filled),
        "missing_reasons": dict(missing_reasons),
        "subject_accuracy": {
            s: by_subject_correct[s] / max(1, by_subject_total[s])
            for s in sorted(by_subject_total)
        },
        "subject_total": dict(by_subject_total),
        "first_missing_examples": first_missing,
        "first_wrong_examples": first_wrong,
    }

    print("\n================================================================")
    print("MMLU-Pro sample/subset evaluation")
    print("================================================================")
    print(json.dumps(result, indent=2, ensure_ascii=False))

    save_path = Path(args.save)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"\nSaved to: {save_path}")


if __name__ == "__main__":
    main()
