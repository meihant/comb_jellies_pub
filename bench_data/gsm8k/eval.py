#!/usr/bin/env python3
from __future__ import annotations

import json
import re
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path


def read_jsonl(path: Path):
    """Execute read jsonl.
    
    Args:
        path: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def clean(s: str) -> str:
    """Execute clean.
    
    Args:
        s: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    return s.replace(",", "").strip().rstrip(".")


def try_decimal(s: str):
    """Execute try decimal.
    
    Args:
        s: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    s = clean(s)
    if not s:
        return None
    try:
        return Decimal(s)
    except InvalidOperation:
        return None


def extract_answer(text: str) -> str:
    """Execute extract answer.
    
    Args:
        text: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    text = (text or "").strip()
    if "####" in text:
        text = text.rsplit("####", 1)[-1].strip()
    text = text.replace("\\boxed{", "").replace("}", " ")
    matches = re.findall(r"-?\d[\d,]*\.?\d*", text)
    if matches:
        return clean(matches[-1])
    return clean(text)


def main(pred_path: str = "preds.jsonl", gold_path: str = "gold.jsonl"):
    """Execute main.
    
    Args:
        pred_path: Input value consumed by this function.
        gold_path: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    pred_rows = list(read_jsonl(Path(pred_path)))
    gold_rows = list(read_jsonl(Path(gold_path)))
    pred_by_id = {row["id"]: row.get("response", "") for row in pred_rows}

    total = len(gold_rows)
    correct = 0
    missing = 0
    wrong_examples = []

    for row in gold_rows:
        qid = row["id"]
        gold = extract_answer(row.get("gold", ""))
        pred = extract_answer(pred_by_id.get(qid, ""))
        if qid not in pred_by_id or not str(pred_by_id.get(qid, "")).strip():
            missing += 1
        gold_num = try_decimal(gold)
        pred_num = try_decimal(pred)
        ok = (gold_num is not None and pred_num is not None and gold_num == pred_num) or (
            gold_num is None and pred_num is None and gold.lower() == pred.lower()
        )
        if ok:
            correct += 1
        elif len(wrong_examples) < 20:
            wrong_examples.append({"id": qid, "gold": gold, "pred": pred})

    summary = {
        "total": total,
        "correct": correct,
        "accuracy": (correct / total if total else 0.0),
        "missing": missing,
        "first_wrong_examples": wrong_examples,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:])
