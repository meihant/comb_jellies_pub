Dataset: TIGER-Lab/MMLU-Pro

Expected files:
  prompts.jsonl: {id, query, subject}
  preds.jsonl: {id, response}
  gold.jsonl: {id, gold, subject}

Example evaluation:
  cd mmlu_pro
  python eval.py preds.jsonl gold.jsonl
