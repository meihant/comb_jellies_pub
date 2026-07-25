# V2 checkpoint selection

`evaluate_checkpoints_v2.slurm` starts the SLM and LLM services, runs
`generate_predictions_v2.py` for every selected checkpoint, scores requested
benchmarks, and writes combined TSV summaries. Set `CKPT_MODE` to `all`,
`latest`, or `path`. For `path`, also set `CKPT_PATH`.

