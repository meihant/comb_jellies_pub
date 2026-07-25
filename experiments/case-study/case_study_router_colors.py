#!/usr/bin/env python3
"""Render router action traces as a self-contained colored HTML case study."""

import argparse
import html
import json
from pathlib import Path

from transformers import AutoTokenizer


def load_records(path: Path):
    """Execute load records.
    
    Args:
        path: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    if path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]
    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    return data if isinstance(data, list) else [data]


def record_text(record):
    """Execute record text.
    
    Args:
        record: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    return str(record.get("output") or record.get("response") or record.get("prediction") or "")


def record_prompt(record):
    """Execute record prompt.
    
    Args:
        record: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    return str(
        record.get("instruction")
        or record.get("prompt")
        or record.get("question")
        or record.get("problem")
        or ""
    )


def choose_mixed_records(records, count):
    """Execute choose mixed records.
    
    Args:
        records: Input value consumed by this function.
        count: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    candidates = []
    for index, record in enumerate(records):
        stats = record.get("_router_stats") or {}
        ratio = stats.get("llm_usage_ratio")
        switches = int(stats.get("switch_count", 0))
        total = int(stats.get("total_tokens", 0))
        if ratio is None or not (0.0 < float(ratio) < 1.0) or total <= 0:
            continue
        # Favor visible switching and a non-degenerate model split.
        balance = min(float(ratio), 1.0 - float(ratio))
        candidates.append((switches * balance, balance, switches, index, record))
    candidates.sort(reverse=True, key=lambda item: item[:4])
    return [(item[3], item[4]) for item in candidates[:count]]


def colored_answer(tokenizer, text, actions):
    """Execute colored answer.
    
    Args:
        tokenizer: Input value consumed by this function.
        text: Input value consumed by this function.
        actions: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    encoded = tokenizer(
        text,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    offsets = encoded["offset_mapping"]
    if len(offsets) != len(actions):
        raise ValueError(
            f"Tokenizer/action mismatch: {len(offsets)} text tokens versus "
            f"{len(actions)} saved actions"
        )

    runs = []
    run_action = None
    run_start = None
    run_end = None
    for action, (start, end) in zip(actions, offsets):
        action = int(action)
        if run_action is None:
            run_action, run_start, run_end = action, start, end
        elif action == run_action:
            run_end = end
        else:
            runs.append((run_action, run_start, run_end))
            run_action, run_start, run_end = action, start, end
    if run_action is not None:
        runs.append((run_action, run_start, run_end))

    parts = []
    cursor = 0
    for action, start, end in runs:
        if start > cursor:
            parts.append(html.escape(text[cursor:start]))
        label = "LLM" if action == 1 else "SLM"
        parts.append(
            f'<span class="{label.lower()}" title="{label}">'
            f"{html.escape(text[start:end])}</span>"
        )
        cursor = end
    if cursor < len(text):
        parts.append(html.escape(text[cursor:]))
    return "".join(parts)


def route_bar(actions):
    """Execute route bar.
    
    Args:
        actions: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    if not actions:
        return ""
    return "".join(
        f'<i class="{"llm" if int(action) else "slm"}"></i>' for action in actions
    )


def render(records, tokenizer, source, checkpoint):
    """Execute render.
    
    Args:
        records: Input value consumed by this function.
        tokenizer: Input value consumed by this function.
        source: Input value consumed by this function.
        checkpoint: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    cards = []
    for source_index, record in records:
        stats = record["_router_stats"]
        actions = stats["action_trace"]
        text = record_text(record)
        answer = colored_answer(tokenizer, text, actions)
        llm_tokens = int(stats.get("llm_tokens", sum(int(x) for x in actions)))
        slm_tokens = int(stats.get("slm_tokens", len(actions) - llm_tokens))
        total = max(1, llm_tokens + slm_tokens)
        cards.append(
            f"""
            <article class="card">
              <div class="card-head">
                <h2>Case {source_index + 1}</h2>
                <div class="metrics">
                  <b>LLM {llm_tokens / total:.1%}</b>
                  <span>{llm_tokens} LLM tokens</span>
                  <span>{slm_tokens} SLM tokens</span>
                  <span>{int(stats.get("switch_count", 0))} switches</span>
                </div>
              </div>
              <div class="route-bar">{route_bar(actions)}</div>
              <details><summary>Prompt</summary><pre>{html.escape(record_prompt(record))}</pre></details>
              <div class="answer">{answer}</div>
            </article>
            """
        )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Qwen3 0.6B–14B Router Case Study — Step 30</title>
<style>
:root {{ --slm:#dbeafe; --slm-strong:#2563eb; --llm:#ffedd5; --llm-strong:#ea580c; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:#f8fafc; color:#172033; font:15px/1.7 system-ui,sans-serif; }}
main {{ max-width:1100px; margin:36px auto; padding:0 20px 60px; }}
h1 {{ margin-bottom:4px; }} .subtitle {{ color:#526071; margin-top:0; }}
.legend {{ display:flex; gap:18px; margin:20px 0; }}
.legend span {{ padding:5px 12px; border-radius:6px; font-weight:650; }}
.legend .slm {{ border-left:5px solid var(--slm-strong); }}
.legend .llm {{ border-left:5px solid var(--llm-strong); }}
.card {{ background:white; border:1px solid #dce3eb; border-radius:12px; padding:20px; margin:20px 0; box-shadow:0 3px 12px #1522380a; }}
.card-head {{ display:flex; align-items:center; justify-content:space-between; gap:20px; }}
.card h2 {{ margin:0; }} .metrics {{ display:flex; gap:12px; flex-wrap:wrap; color:#526071; }}
.metrics b {{ color:var(--llm-strong); }}
.route-bar {{ height:18px; display:flex; overflow:hidden; border-radius:5px; margin:14px 0; background:#eee; }}
.route-bar i {{ flex:1 1 0; min-width:1px; }}
.route-bar .slm {{ background:var(--slm-strong); }} .route-bar .llm {{ background:var(--llm-strong); }}
details {{ margin:10px 0 14px; }} summary {{ cursor:pointer; font-weight:650; }}
pre {{ white-space:pre-wrap; background:#f1f5f9; padding:12px; border-radius:7px; }}
.answer {{ white-space:pre-wrap; font-family:ui-monospace,SFMono-Regular,Consolas,monospace; line-height:1.9; overflow-wrap:anywhere; }}
.answer .slm {{ background:var(--slm); border-bottom:2px solid var(--slm-strong); }}
.answer .llm {{ background:var(--llm); border-bottom:2px solid var(--llm-strong); }}
footer {{ color:#64748b; margin-top:24px; }}
</style>
</head>
<body><main>
<h1>Qwen3 0.6B–14B Router Case Study</h1>
<p class="subtitle">Checkpoint: {html.escape(checkpoint)} · saved token-level actions</p>
<div class="legend"><span class="slm">SLM · Qwen3-0.6B</span><span class="llm">LLM · Qwen3-14B</span></div>
{''.join(cards)}
<footer>Source: {html.escape(str(source))}. Coloring is reconstructed from the saved
<code>action_trace</code> using the Qwen3-0.6B tokenizer; no new generation was run.</footer>
</main></body></html>"""


def main():
    """Execute main.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=6)
    parser.add_argument("--checkpoint", default="big_router_span_level_v2_30.pt")
    args = parser.parse_args()

    records = load_records(args.input)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    ranked = choose_mixed_records(records, len(records))
    selected = []
    skipped_misaligned = 0
    for source_index, record in ranked:
        text_tokens = tokenizer(
            record_text(record),
            add_special_tokens=False,
        )["input_ids"]
        actions = (record.get("_router_stats") or {}).get("action_trace", [])
        if len(text_tokens) != len(actions):
            skipped_misaligned += 1
            continue
        selected.append((source_index, record))
        if len(selected) >= args.count:
            break
    if not selected:
        raise RuntimeError("No exactly aligned records containing both SLM and LLM actions were found")
    document = render(selected, tokenizer, args.input, args.checkpoint)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(document, encoding="utf-8")
    print(f"Wrote {len(selected)} cases to {args.output}")
    print(f"Skipped {skipped_misaligned} higher-ranked records changed by output post-processing")


if __name__ == "__main__":
    main()
