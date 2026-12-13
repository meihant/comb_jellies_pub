# Inference scoring

`gsm8k_scoring.py` copies Canary's numeric grading functions from
`scripts/screen_gsm8k.py` without changing their behavior. Source file SHA256:
`fd3540f1b8f653a996c988dc1e84487a1ac9cc53584e538d394a61ade114ef7c`.

Completed responses must contain exactly one `</think>` separator. Scoring
accepts final-answer markers or the final numeric line and rejects conflicting
answers. Length-truncated responses use the last number, including unfinished
thinking. Other finish reasons are unknown. Values are compared exactly as
fractions. Unknown answers count as wrong in overall accuracy.

Run `python demo_gsm8k.py --num-questions 32` against the mixed-inference server.
Per-question responses, finish reasons and grades are saved alongside aggregate
metrics. Generation uses 512 output tokens and no thinking. `scoring.py` supplies an
empty thinking boundary for no-think responses before calling the unchanged
Canary grader. Both the demo and HF GSM8K evaluator use this adapter.
