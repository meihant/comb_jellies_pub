#!/usr/bin/env python3
import json
import re
import sys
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


def extract_answer(text: str) -> str:
    """Execute extract answer.
    
    Args:
        text: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    text = (text or "").strip()

    patterns = [
        r"(?:answer is|ANSWER:|Answer:|answer:)\s*\(?([A-P])\)?",
        r"\(([A-P])\)",
        r"^\s*([A-P])\s*$",
        r"^\s*([A-P])[\.:\)]",
    ]

    for pat in patterns:
        m = re.search(pat, text)
        if m:
            return m.group(1)

    matches = re.findall(r"\b([A-P])\b", text)
    if matches:
        return matches[-1]

    return ""


def main(pred_path="preds.jsonl", gold_path="gold.jsonl"):
    """Execute main.
    
    Args:
        pred_path: Input value consumed by this function.
        gold_path: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    preds = {
        row["id"]: row.get("response", "")
        for row in read_jsonl(Path(pred_path))
    }
    golds = list(read_jsonl(Path(gold_path)))

    correct = 0
    missing = 0
    subject_stats = {}
    wrong_examples = []

    for row in golds:
        qid = row["id"]
        subj = row.get("subject", "unknown")
        gold_letter = str(row["gold"]).strip()
        pred_raw = preds.get(qid, "")
        pred_letter = extract_answer(pred_raw)

        if not pred_raw.strip():
            missing += 1

        if subj not in subject_stats:
            subject_stats[subj] = {"correct": 0, "total": 0}

        subject_stats[subj]["total"] += 1

        if pred_letter == gold_letter:
            correct += 1
            subject_stats[subj]["correct"] += 1
        elif len(wrong_examples) < 20:
            wrong_examples.append({
                "id": qid,
                "subject": subj,
                "gold": gold_letter,
                "pred": pred_letter,
                "raw_response": pred_raw[:300],
            })

    total = len(golds)

    summary = {
        "total": total,
        "correct": correct,
        "accuracy": correct / total if total else 0.0,
        "missing": missing,
        "subject_accuracy": {
            subject: stat["correct"] / stat["total"]
            for subject, stat in subject_stats.items()
        },
        "first_wrong_examples": wrong_examples,
    }

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:])
