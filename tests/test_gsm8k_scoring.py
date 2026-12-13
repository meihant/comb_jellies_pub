"""CPU checks for Canary scoring and no-think inference integration."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from inference.scoring import score_response


class ScoringTests(unittest.TestCase):
    def test_no_think_numeric_equivalence(self):
        for text in ('#### 0.5', r'\boxed{\frac{1}{2}}', 'Final answer: 0.5 dollars', '0.5'):
            with self.subTest(text=text):
                self.assertEqual(score_response(text, '#### 1/2', 'stop')['status'], 'correct')

    def test_conflict_is_unknown(self):
        self.assertEqual(score_response('#### 2\nFinal answer: 3', '#### 2', 'stop')['status'], 'unknown')

    def test_truncation_uses_last_number(self):
        result = score_response('There are 20 items and then 7', '#### 7', 'length')
        self.assertEqual(result['status'], 'correct')
        self.assertEqual(result['extraction'], 'truncated_last_number')

    def test_unsupported_termination_and_missing_answer(self):
        for text, finish in [('#### 7', 'unknown'), ('No answer', 'stop')]:
            self.assertEqual(score_response(text, '#### 7', finish)['status'], 'unknown')

    def test_saved_predictions_accept_current_and_historical_gold(self):
        import subprocess
        with tempfile.TemporaryDirectory() as tmp:
            pred = Path(tmp)/'pred.jsonl'
            gold = Path(tmp)/'gold.jsonl'
            pred.write_text(json.dumps(dict(id='a', response='#### 7', finish_reason='stop')) + '\n'
                            + json.dumps(dict(id='b', response='#### 7')) + '\n')
            gold.write_text(json.dumps(dict(id='a', answer='#### 7')) + '\n'
                            + json.dumps(dict(id='b', gold='7')) + '\n')
            script = Path(__file__).parents[1]/'bench_data/gsm8k/eval.py'
            result = json.loads(subprocess.check_output([sys.executable, str(script), str(pred), str(gold)]))
            self.assertEqual(result['accuracy'], 0.5)
            self.assertEqual(result['unknown'], 1)

    def test_demo_payload_metrics_and_saved_output(self):
        calls = []
        class Response:
            def raise_for_status(self):
                pass
            def json(self):
                return {'choices': [{'message': {'content': '#### 7'}, 'finish_reason': 'stop'}],
                        'usage': {'completion_tokens': 4}}
        class Session:
            def get(self, *args, **kwargs):
                return Response()
            def post(self, url, **kwargs):
                calls.append((url, kwargs['json']))
                return Response()
        class Dataset(list):
            def select(self, indices):
                return [self[i] for i in indices]
        requests = types.ModuleType('requests')
        requests.Session = Session
        datasets = types.ModuleType('datasets')
        datasets.load_dataset = lambda *a, **k: Dataset([{'question': '12-5?', 'answer': '#### 7'}])
        with patch.dict(sys.modules, requests=requests, datasets=datasets):
            spec = importlib.util.spec_from_file_location('demo_under_test', Path(__file__).parents[1] / 'demo_gsm8k.py')
            demo = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(demo)
            with tempfile.TemporaryDirectory() as tmp:
                output = Path(tmp)/'metrics.json'
                metrics = demo.evaluate_gsm8k(1, output=output)
                self.assertEqual(metrics['accuracy'], 1)
                self.assertEqual(metrics['completion_tokens'], 4)
                record = json.loads(output.with_suffix('.predictions.jsonl').read_text())
                self.assertEqual(record['response'], '#### 7')
                self.assertEqual(record['finish_reason'], 'stop')
        self.assertEqual(len(calls), 2)  # warmup plus one scored request
        for url, payload in calls:
            self.assertTrue(url.endswith('/v1/chat/completions'))
            self.assertEqual(payload['max_tokens'], 512)
            self.assertFalse(payload['chat_template_kwargs']['enable_thinking'])


if __name__ == '__main__':
    unittest.main()
