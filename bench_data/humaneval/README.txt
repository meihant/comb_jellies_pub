Official scorer repo: code/human-eval

Expected prediction format (one or more lines per task):
{"task_id": "HumanEval/0", "completion": "<completion only, no prompt>"}

Example evaluation:
  cd code/human-eval && pip install -e .
  evaluate_functional_correctness ../../humaneval/samples.jsonl
