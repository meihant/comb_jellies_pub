# Checkpoint selection

`evaluate_checkpoints.slurm` starts the SLM and LLM services, runs
the shared [`two-engine-eval/generate_predictions.py`](../../two-engine-eval/generate_predictions.py)
for every selected checkpoint, scores requested
benchmarks, and writes combined TSV summaries. Set `CKPT_MODE` to `all`,
`latest`, or `path`. For `path`, also set `CKPT_PATH`.

Run the launcher from the repository root, or set `WORKDIR` to that directory.
The prediction implementation is shared with the main evaluation pipeline;
this directory contains only checkpoint selection and result aggregation.
