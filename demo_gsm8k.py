"""Mixed inference with Comb-Jellies generation settings and Canary scoring."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

import requests
from datasets import load_dataset

from inference.gsm8k_scoring import POLICY
from inference.scoring import score_response


def evaluate_gsm8k(num_questions=32, base_url='http://127.0.0.1:8000',
                   model='comb-jellies', output=Path('outputs/vllm-dual/gsm8k.json')):
    if num_questions < 1:
        raise ValueError('num_questions must be positive')
    dataset = load_dataset('openai/gsm8k', 'main', split='test')
    if num_questions > len(dataset):
        raise ValueError(f'At most {len(dataset)} test questions are available')
    session = requests.Session()
    session.get(f'{base_url}/health', timeout=10).raise_for_status()

    def generate(question):
        response = session.post(f'{base_url}/v1/chat/completions', json={
            'model': model, 'messages': [{'role': 'user', 'content': question}],
            'temperature': 0.0, 'top_p': 1.0, 'max_tokens': 512, 'seed': 42,
            'chat_template_kwargs': {'enable_thinking': False},
        }, timeout=600)
        response.raise_for_status()
        data = response.json()
        choice = data['choices'][0]
        return choice['message']['content'], choice['finish_reason'], data['usage']['completion_tokens']

    text, _, _ = generate('A shop has 12 apples and sells 5. How many remain?')
    print(text)
    records = []
    tokens = 0
    started = time.perf_counter()
    for index, row in enumerate(dataset.select(range(num_questions))):
        text, finish, count = generate(row['question'])
        result = score_response(text, row['answer'], finish)
        records.append(dict(index=index, question=row['question'], reference=row['answer'],
                            response=text, finish_reason=finish, completion_tokens=count, grade=result))
        tokens += count
    elapsed = time.perf_counter() - started
    counts = Counter(r['grade']['status'] for r in records)
    metrics = dict(policy=POLICY, num_questions=num_questions,
                   generation=dict(max_new_tokens=512, enable_thinking=False, temperature=0.0, seed=42),
                   correct=counts['correct'], incorrect=counts['incorrect'], unknown=counts['unknown'],
                   accuracy=counts['correct']/num_questions, invalid_rate=counts['unknown']/num_questions,
                   completion_tokens=tokens, latency=elapsed, tokens_per_second=tokens/elapsed,
                   questions_per_second=num_questions/elapsed)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(metrics, indent=2) + '\n')
    output.with_suffix('.predictions.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in records))
    return metrics


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--num-questions', type=int, default=32)
    parser.add_argument('--base-url', default='http://127.0.0.1:8000')
    parser.add_argument('--model', default='comb-jellies')
    parser.add_argument('--output', type=Path, default=Path('outputs/vllm-dual/gsm8k.json'))
    args = parser.parse_args()
    print(json.dumps(evaluate_gsm8k(**vars(args)), indent=2))
