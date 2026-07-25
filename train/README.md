# Router training

`train_router.py` contains the router training implementation. It optimizes
query-normalized reward advantage and a separate differentiable LLM-token
usage loss. The policy predicts both the selected model and a conditional
span length.

Inputs are newline-delimited user queries, model endpoints, a reward endpoint,
and optional warm-start checkpoint. Outputs are numbered PyTorch router
checkpoints plus training logs. Use `train_qwen3_router.slurm` for the
published configuration and
`checkpoint_selection/evaluate_checkpoints.slurm` to rank the saved
checkpoints.
