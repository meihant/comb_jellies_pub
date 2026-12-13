#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Split an existing Tulu3 stratified sample into supervised and RL sets.

The input is expected to be the JSONL produced by
prepare_tulu3_stratified_sample.py, with at least:
  query, source, group, n_tokens

Default behavior:
  - supervised/API-labeling set: 10,000 examples
  - RL set: remaining examples
  - preserve the original math/code/other ratio
  - preserve source proportions within each group
"""

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple


def largest_remainder_allocation(total: int, ratios: Dict[str, float]) -> Dict[str, int]:
    """Execute largest remainder allocation.
    
    Args:
        total: Input value consumed by this function.
        ratios: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    raw = {k: total * v for k, v in ratios.items()}
    counts = {k: int(v) for k, v in raw.items()}
    remaining = total - sum(counts.values())
    order = sorted(ratios, key=lambda k: (raw[k] - counts[k], k), reverse=True)
    for i in range(remaining):
        counts[order[i % len(order)]] += 1
    return counts


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    """Execute load jsonl.
    
    Args:
        path: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    """Execute write jsonl.
    
    Args:
        path: Input value consumed by this function.
        rows: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_txt(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    """Execute write txt.
    
    Args:
        path: Input value consumed by this function.
        rows: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(str(row["query"]).replace("\n", " ").strip() + "\n")


def percentile(sorted_values: List[int], pct: float) -> int:
    """Execute percentile.
    
    Args:
        sorted_values: Input value consumed by this function.
        pct: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    if not sorted_values:
        return 0
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = (len(sorted_values) - 1) * pct / 100.0
    lo = int(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = pos - lo
    return int(round(sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac))


def stats_for(rows: List[Dict[str, Any]], title: str) -> Dict[str, Any]:
    """Execute stats for.
    
    Args:
        rows: Input value consumed by this function.
        title: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    group_counts = Counter(str(r.get("group", "unknown")) for r in rows)
    source_counts = Counter(str(r.get("source", "unknown")) for r in rows)
    source_group_counts = Counter(
        (str(r.get("group", "unknown")), str(r.get("source", "unknown")))
        for r in rows
    )
    lengths = sorted(int(r.get("n_tokens", 0)) for r in rows)
    mean_len = sum(lengths) / len(lengths) if lengths else 0.0
    return {
        "title": title,
        "total": len(rows),
        "group_counts": dict(group_counts),
        "source_counts": dict(source_counts),
        "source_group_counts": {
            f"{group} || {source}": count
            for (group, source), count in sorted(source_group_counts.items())
        },
        "token_length": {
            "min": lengths[0] if lengths else None,
            "p50": percentile(lengths, 50) if lengths else None,
            "p75": percentile(lengths, 75) if lengths else None,
            "p90": percentile(lengths, 90) if lengths else None,
            "p95": percentile(lengths, 95) if lengths else None,
            "p99": percentile(lengths, 99) if lengths else None,
            "max": lengths[-1] if lengths else None,
            "mean": mean_len if lengths else None,
        },
    }


def save_stats(path: Path, rows: List[Dict[str, Any]], title: str) -> None:
    """Execute save stats.
    
    Args:
        path: Input value consumed by this function.
        rows: Input value consumed by this function.
        title: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(stats_for(rows, title), f, ensure_ascii=False, indent=2)


def allocate_supervised_targets(
    rows: List[Dict[str, Any]],
    supervised_total: int,
) -> Dict[Tuple[str, str], int]:
    """Execute allocate supervised targets.
    
    Args:
        rows: Input value consumed by this function.
        supervised_total: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    group_counts = Counter(str(r.get("group", "unknown")) for r in rows)
    group_ratios = {g: c / len(rows) for g, c in group_counts.items()}
    group_targets = largest_remainder_allocation(supervised_total, group_ratios)

    targets: Dict[Tuple[str, str], int] = {}
    rows_by_group: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        rows_by_group[str(row.get("group", "unknown"))].append(row)

    for group, group_rows in rows_by_group.items():
        source_counts = Counter(str(r.get("source", "unknown")) for r in group_rows)
        source_ratios = {s: c / len(group_rows) for s, c in source_counts.items()}
        source_targets = largest_remainder_allocation(group_targets[group], source_ratios)
        for source, n in source_targets.items():
            targets[(group, source)] = n

    return targets


def split_rows(
    rows: List[Dict[str, Any]],
    supervised_total: int,
    seed: int,
    shuffle_outputs: bool,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[Tuple[str, str], int]]:
    """Execute split rows.
    
    Args:
        rows: Input value consumed by this function.
        supervised_total: Input value consumed by this function.
        seed: Input value consumed by this function.
        shuffle_outputs: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    rng = random.Random(seed)
    targets = allocate_supervised_targets(rows, supervised_total)

    indices_by_stratum: Dict[Tuple[str, str], List[int]] = defaultdict(list)
    for idx, row in enumerate(rows):
        key = (str(row.get("group", "unknown")), str(row.get("source", "unknown")))
        indices_by_stratum[key].append(idx)

    supervised_indices = set()
    for key, target in targets.items():
        pool = indices_by_stratum[key]
        if target > len(pool):
            raise ValueError(f"Not enough rows for {key}: target={target}, available={len(pool)}")
        supervised_indices.update(rng.sample(pool, target))

    supervised = []
    rl = []
    for idx, row in enumerate(rows):
        out = dict(row)
        if idx in supervised_indices:
            out["split"] = "supervised_api_labeling"
            supervised.append(out)
        else:
            out["split"] = "rl_train"
            rl.append(out)

    if shuffle_outputs:
        rng.shuffle(supervised)
        rng.shuffle(rl)

    for i, row in enumerate(supervised):
        row["split_idx"] = i
    for i, row in enumerate(rl):
        row["split_idx"] = i

    return supervised, rl, targets


def parse_args() -> argparse.Namespace:
    """Execute parse args.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_jsonl",
        default="data/tulu3_source_stratified/tulu3_sample_n100000_math25_code25_other50_seed42.jsonl",
    )
    parser.add_argument(
        "--output_dir",
        default="data/tulu3_source_stratified",
    )
    parser.add_argument("--supervised_total", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260704)
    parser.add_argument("--shuffle_outputs", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Execute main.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    args = parse_args()
    input_jsonl = Path(args.input_jsonl)
    output_dir = Path(args.output_dir)

    rows = load_jsonl(input_jsonl)
    if args.supervised_total <= 0 or args.supervised_total >= len(rows):
        raise ValueError(
            f"supervised_total must be in (0, {len(rows)}), got {args.supervised_total}"
        )

    supervised, rl, targets = split_rows(
        rows=rows,
        supervised_total=args.supervised_total,
        seed=args.seed,
        shuffle_outputs=args.shuffle_outputs,
    )

    rl_total = len(rl)
    prefix = (
        f"tulu3_split_sup{len(supervised)}_rl{rl_total}"
        f"_from_n{len(rows)}_seed{args.seed}"
    )

    sup_jsonl = output_dir / f"{prefix}_supervised_api_labeling.jsonl"
    sup_txt = output_dir / f"{prefix}_supervised_api_labeling.txt"
    sup_stats = output_dir / f"{prefix}_supervised_api_labeling_stats.json"

    rl_jsonl = output_dir / f"{prefix}_rl_train.jsonl"
    rl_txt = output_dir / f"{prefix}_rl_train.txt"
    rl_stats = output_dir / f"{prefix}_rl_train_stats.json"
    split_stats = output_dir / f"{prefix}_split_stats.json"

    write_jsonl(sup_jsonl, supervised)
    write_txt(sup_txt, supervised)
    save_stats(sup_stats, supervised, "supervised_api_labeling_stratified_split")

    write_jsonl(rl_jsonl, rl)
    write_txt(rl_txt, rl)
    save_stats(rl_stats, rl, "rl_train_remainder_after_supervised_split")

    summary = {
        "input_jsonl": str(input_jsonl),
        "seed": args.seed,
        "shuffle_outputs": bool(args.shuffle_outputs),
        "supervised_total": len(supervised),
        "rl_total": len(rl),
        "supervised_targets_by_group_source": {
            f"{group} || {source}": n
            for (group, source), n in sorted(targets.items())
        },
        "supervised_stats": stats_for(supervised, "supervised_api_labeling"),
        "rl_stats": stats_for(rl, "rl_train"),
        "outputs": {
            "supervised_jsonl": str(sup_jsonl),
            "supervised_txt": str(sup_txt),
            "supervised_stats": str(sup_stats),
            "rl_jsonl": str(rl_jsonl),
            "rl_txt": str(rl_txt),
            "rl_stats": str(rl_stats),
        },
    }
    with split_stats.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary["supervised_stats"]["group_counts"], ensure_ascii=False, indent=2))
    print(json.dumps(summary["rl_stats"]["group_counts"], ensure_ascii=False, indent=2))
    print(f"Saved supervised JSONL: {sup_jsonl}")
    print(f"Saved supervised TXT:   {sup_txt}")
    print(f"Saved RL JSONL:         {rl_jsonl}")
    print(f"Saved RL TXT:           {rl_txt}")
    print(f"Saved split stats:      {split_stats}")


if __name__ == "__main__":
    main()
