"""Score saved GSM8K predictions using the shared Canary adapter."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from inference.scoring import score_response
from inference.gsm8k_scoring import POLICY


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def main(pred_path='preds.jsonl', gold_path='gold.jsonl'):
    predictions = {row['id']: row for row in read_jsonl(pred_path)}
    rows = read_jsonl(gold_path)
    correct = missing = unknown = 0
    wrong = []
    for row in rows:
        pred = predictions.get(row['id'], {})
        reference = row.get('answer', row.get('gold', ''))
        if '####' not in reference:
            reference = '#### ' + reference
        text = pred.get('response', '')
        if not text:
            missing += 1
        # Older records lacking termination metadata are not assumed complete.
        finish = pred.get('finish_reason', 'unknown')
        result = score_response(text, reference, finish)
        correct += result['status'] == 'correct'
        unknown += result['status'] == 'unknown'
        if result['status'] != 'correct' and len(wrong) < 20:
            wrong.append(dict(id=row['id'], **result))
    print(json.dumps(dict(policy=POLICY, total=len(rows), correct=correct,
                         accuracy=correct/len(rows) if rows else 0., missing=missing,
                         unknown=unknown, first_wrong_examples=wrong), indent=2))


if __name__ == '__main__':
    main(*sys.argv[1:])
