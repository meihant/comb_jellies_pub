"""Run the existing HF span policy with vllm-dual-model's v1.1 worker."""

from dataclasses import replace

import torch

from hf_eval.router_policy import IncrementalRouterPolicy
from vllm_dual.worker import DualWorker


class SpanRouter:
    """Keep each model choice until its learned span has been committed."""

    def __init__(self, checkpoint, hidden_size, device, requests, max_piece_tokens=5):
        """Load the HF head strictly and retain the worker's per-request budgets."""
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        for key in ("state_dict", "model_state_dict", "policy_state_dict"):
            if key in state and isinstance(state[key], dict):
                state = state[key]
                break
        state = {key.removeprefix("module."): value for key, value in state.items()}
        positions, checkpoint_hidden = state["usage_pos_emb.weight"].shape
        length_rows = state["length_head.weight"].shape[0]
        if checkpoint_hidden != hidden_size or length_rows not in (
            max_piece_tokens, 2 * max_piece_tokens
        ):
            raise ValueError("Span checkpoint dimensions do not match the small model")
        # The published head shares length logits across models. Repeating its
        # rows preserves those logits in the current HF conditional-head layout.
        if length_rows == max_piece_tokens:
            state["length_head.weight"] = state["length_head.weight"].repeat(2, 1)
            state["length_head.bias"] = state["length_head.bias"].repeat(2)
        self.policy = IncrementalRouterPolicy(
            hidden_size=hidden_size,
            max_big_usage=positions,
            max_piece_tokens=max_piece_tokens,
            mlp_dim=state["trunk.0.main.1.weight"].shape[0],
            bottleneck_dim=state["policy_head.weight"].shape[1],
        )
        self.policy.load_state_dict(state, strict=True)
        self.policy.to(device=device, dtype=torch.float32).eval()
        self.requests = requests
        self.zero = self.policy.usage_pos_emb.weight.new_zeros(hidden_size)
        self.usage = {}
        self.spans = {}

    @torch.inference_mode()
    def decide(self, req_ids, hidden):
        """Return routes in batch order, evaluating the head only at span starts."""
        if len(req_ids) != hidden.shape[0]:
            raise ValueError("Expected one hidden state per request")
        starts = [i for i, rid in enumerate(req_ids) if rid not in self.spans]
        if starts:
            new_ids = [req_ids[i] for i in starts]
            usage = torch.stack([self.usage.get(rid, self.zero) for rid in new_ids])
            # HF evaluation uses the sum of prior large-token position embeddings.
            model_logits, length_logits, _ = self.policy.forward_from_features(
                hidden[starts], usage
            )
            actions = model_logits.argmax(dim=-1)
            remaining = [
                self.requests[rid].sampling_params.max_tokens
                - len(self.requests[rid].output_token_ids)
                for rid in new_ids
            ]
            if min(remaining) <= 0:
                raise ValueError("Cannot route a request with an exhausted token budget")
            rows = torch.arange(len(starts), device=actions.device)
            logits = length_logits[rows, actions]
            valid = torch.arange(logits.shape[1], device=logits.device)[None, :] < (
                torch.tensor(remaining, device=logits.device)[:, None]
            )
            lengths = logits.masked_fill(~valid, -1e9).argmax(dim=-1) + 1
            for rid, action, length in zip(new_ids, actions.tolist(), lengths.tolist()):
                self.spans[rid] = (action, length)
        return [self.spans[rid][0] for rid in req_ids]

    @torch.inference_mode()
    def commit(self, req_id, output_index, route):
        """Record one accepted token and advance its request's active span."""
        action, remaining = self.spans[req_id]
        if route != action:
            raise ValueError("Committed route differs from the chosen span")
        positions = self.policy.usage_pos_emb.weight
        if route == 1 and output_index < len(positions):
            self.usage[req_id] = self.usage.get(req_id, self.zero) + positions[output_index]
        if remaining == 1:
            del self.spans[req_id]
        else:
            self.spans[req_id] = (action, remaining - 1)

    def discard(self, req_id):
        """Remove all routing state when the worker finishes a request."""
        self.usage.pop(req_id, None)
        self.spans.pop(req_id, None)


class SpanWorker(DualWorker):
    """Reuse upstream generation, KV caching, scheduling, and token commits."""

    def load_model(self):
        """Load both models through upstream, then install the HF span head."""
        config = self.dual_model_config
        if not config.router_checkpoint or config.router_large_threshold != 0.5:
            raise ValueError("Span routing requires a checkpoint and greedy threshold 0.5")
        # The upstream loader expects a different token-policy checkpoint format.
        self.dual_model_config = replace(config, router_checkpoint=None)
        try:
            super().load_model()
        finally:
            self.dual_model_config = config
        self.grpo_router = SpanRouter(
            config.router_checkpoint,
            self.model_config.hf_config.hidden_size,
            self.device,
            self.model_runner.requests,
        )
