# Router training

`router_train_v2.py` is the latest V2 training implementation. It optimizes
query-normalized reward advantage and a separate differentiable LLM-token
usage loss. The policy predicts both the selected model and a conditional
span length.

Inputs are newline-delimited user queries, model endpoints, a reward endpoint,
and optional warm-start checkpoint. Outputs are numbered PyTorch router
checkpoints plus training logs. Use `train_qwen3_0.6b_8b.slurm` for the
published configuration and `side-eval/evaluate_checkpoints_v2.slurm` to rank
the saved checkpoints.

