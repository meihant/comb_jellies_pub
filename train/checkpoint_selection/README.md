# Checkpoint selection

`evaluate_checkpoints.slurm` starts the SLM and LLM services, runs
`generate_predictions.py` for every selected checkpoint, scores requested
benchmarks, and writes combined TSV summaries. Set `CKPT_MODE` to `all`,
`latest`, or `path`. For `path`, also set `CKPT_PATH`.
