# Tulu3 Source-Stratified Supervised Router Data

This directory contains the supervised/API-labeling subset for router warm start.

Canonical supervised dataset:

```text
tulu3_split_sup10000_rl90000_from_n100000_seed20260704_supervised_api_labeling.jsonl
```

This file has 10,000 examples sampled from the 100,000 source-stratified Tulu3
training pool. It preserves the original high-level distribution:

```text
code:  2,500
math:  2,500
other: 5,000
```

Within each high-level group, examples are also sampled proportionally by
`source`, so the supervised subset keeps the source mix of the original
100,000-example pool.

The matching RL remainder is 90,000 examples:

```text
code:  22,500
math:  22,500
other: 45,000
```

The supervised and RL splits are disjoint and their union is the original
100,000-example pool.

## JSONL Schema

Each line is one JSON object:

```json
{
  "query": "...",
  "source": "ai2-adapt-dev/...",
  "group": "code|math|other",
  "source_idx": 123,
  "n_tokens": 80,
  "sample_idx": 456,
  "split": "supervised_api_labeling",
  "split_idx": 789
}
```

Fields:

- `query`: user prompt to label.
- `source`: original Tulu3 source mixture name.
- `group`: coarse source group used for stratified sampling.
- `source_idx`: original row index in the filtered source file.
- `n_tokens`: query length measured with the Qwen3-0.6B tokenizer.
- `sample_idx`: row index in the original 100,000-example stratified sample.
- `split`: fixed value for this file, `supervised_api_labeling`.
- `split_idx`: row index inside this supervised split.

## Intended Labeling

This supervised subset is intended for an external commercial/API labeling pass
that marks which generated spans should use the LLM and which should use the SLM.
The labeled output can then be used for supervised warm start before RL.

## Reproducibility

The split was generated with:

```bash
python3 data/split_tulu3_supervised_rl.py --shuffle_outputs
```

Default split seed:

```text
20260704
```

Audit files:

```text
tulu3_split_sup10000_rl90000_from_n100000_seed20260704_split_stats.json
```
