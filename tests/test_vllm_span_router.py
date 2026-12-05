"""CPU checks for span-policy semantics; the GPU worker import is stubbed."""

import importlib
import sys
import tempfile
import types
import unittest
from dataclasses import make_dataclass
from pathlib import Path
from unittest.mock import patch

import torch

from hf_eval.router_policy import IncrementalRouterPolicy


class SpanRouterTests(unittest.TestCase):
    """Check committed spans, usage history, budget masking, and strict loading."""

    @classmethod
    def setUpClass(cls):
        """Import only the adapter with a stub GPU base class; return nothing."""
        stub = types.ModuleType("vllm_dual.worker")
        stub.DualWorker = type("DualWorker", (), {"load_model": lambda self: None})
        with patch.dict(sys.modules, {"vllm_dual.worker": stub}):
            cls.adapter = importlib.import_module("vllm_span_router")

    def setUp(self):
        """Save a small deterministic HF policy and create two request budgets."""
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.checkpoint = Path(self.tmp.name) / "router.pt"
        policy = IncrementalRouterPolicy(2, 8, 5, mlp_dim=4, bottleneck_dim=3)
        with torch.no_grad():
            for parameter in policy.parameters():
                parameter.zero_()
            policy.policy_head.bias[1] = 1
            policy.length_head.bias.copy_(torch.arange(10))
            policy.usage_pos_emb.weight.copy_(torch.arange(16).view(8, 2))
        torch.save(policy.state_dict(), self.checkpoint)
        self.requests = {
            rid: types.SimpleNamespace(
                sampling_params=types.SimpleNamespace(max_tokens=budget),
                output_token_ids=[],
            )
            for rid, budget in (("a", 7), ("b", 2))
        }
        self.router = self.adapter.SpanRouter(self.checkpoint, 2, "cpu", self.requests)

    def commit_token(self, rid, route):
        """Commit one token to the adapter and fake worker request; return nothing."""
        tokens = self.requests[rid].output_token_ids
        self.router.commit(rid, len(tokens), route)
        tokens.append(1)

    def test_spans_survive_reordering_and_stop_at_budget(self):
        """Require independent span lengths and correct masked final spans."""
        router = self.router
        self.assertEqual(router.decide(["a", "b"], torch.zeros(2, 2)), [1, 1])
        self.assertEqual(router.spans, {"a": (1, 5), "b": (1, 2)})
        self.commit_token("a", 1)
        self.commit_token("b", 1)
        with patch.object(router.policy, "forward_from_features", side_effect=AssertionError):
            self.assertEqual(router.decide(["b", "a"], torch.ones(2, 2)), [1, 1])
        self.commit_token("b", 1)
        router.discard("b")
        for _ in range(4):
            self.commit_token("a", 1)
        torch.testing.assert_close(
            router.usage["a"], router.policy.usage_pos_emb.weight[:5].sum(0)
        )
        router.decide(["a"], torch.zeros(1, 2))
        self.assertEqual(router.spans["a"], (1, 2))
        self.commit_token("a", 1)
        self.commit_token("a", 1)
        with self.assertRaisesRegex(ValueError, "exhausted"):
            router.decide(["a"], torch.zeros(1, 2))
        router.discard("a")
        self.assertEqual(router.usage, {})
        self.assertEqual(router.spans, {})

    def test_small_route_and_argmax_tie(self):
        """A tied model head must choose small and accumulate no large usage."""
        with torch.no_grad():
            self.router.policy.policy_head.bias.zero_()
        self.assertEqual(self.router.decide(["a"], torch.zeros(1, 2)), [0])
        self.commit_token("a", 0)
        self.assertEqual(self.router.usage, {})
        with self.assertRaisesRegex(ValueError, "Committed route"):
            self.router.commit("a", 1, 1)

    def test_incomplete_checkpoint_is_rejected(self):
        """Fail instead of using random weights when a trained parameter is absent."""
        state = torch.load(self.checkpoint, weights_only=True)
        del state["trunk.1.main.1.weight"]
        torch.save(state, self.checkpoint)
        with self.assertRaises(RuntimeError):
            self.adapter.SpanRouter(self.checkpoint, 2, "cpu", self.requests)

    def test_shared_length_head_preserves_logits(self):
        """The published shared length head must remain identical for both models."""
        state = torch.load(self.checkpoint, weights_only=True)
        state["length_head.weight"] = state["length_head.weight"][:5]
        state["length_head.bias"] = state["length_head.bias"][:5]
        torch.save(state, self.checkpoint)
        router = self.adapter.SpanRouter(self.checkpoint, 2, "cpu", self.requests)
        _, lengths, _ = router.policy.forward_from_features(torch.ones(1, 2), router.zero[None])
        torch.testing.assert_close(lengths[0, 0], state["length_head.bias"])
        torch.testing.assert_close(lengths[0, 1], state["length_head.bias"])

    def test_worker_loads_upstream_models_before_installing_head(self):
        """Keep upstream loading and request state while bypassing its token head."""
        worker = self.adapter.SpanWorker()
        config_type = make_dataclass("Config", ["router_checkpoint", "router_large_threshold"])
        config = config_type(str(self.checkpoint), 0.5)
        worker.dual_model_config = config
        worker.model_config = types.SimpleNamespace(hf_config=types.SimpleNamespace(hidden_size=2))
        worker.model_runner = types.SimpleNamespace(requests=self.requests)
        worker.device = "cpu"
        base = self.adapter.SpanWorker.__bases__[0]
        with patch.object(base, "load_model") as load:
            load.side_effect = lambda: self.assertIsNone(worker.dual_model_config.router_checkpoint)
            worker.load_model()
            load.assert_called_once()
        self.assertIs(worker.dual_model_config, config)
        self.assertIs(worker.grpo_router.requests, self.requests)


if __name__ == "__main__":
    unittest.main()
