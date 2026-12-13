# Router training

`train_router.py` is the span-policy implementation used for the published
Qwen3-0.6B / Qwen3-8B step-150 checkpoint. It trains model-choice and shared
span-length heads with group-normalized quality minus LLM token usage and
switch costs, followed by group-normalized policy advantages and entropy loss.
The backbone is frozen; each router GPU maintains its own incremental KV cache.

Use the Conda environment from the root README on both Slurm nodes. Download
both language models and the reward model before starting (the router loads
local cached weights). From the repository root:

```bash
huggingface-cli download Qwen/Qwen3-0.6B
huggingface-cli download Qwen/Qwen3-8B
huggingface-cli download Skywork/Skywork-Reward-V2-Qwen3-8B
mkdir -p logs
sbatch train/train_qwen3_router.slurm
```

The launcher requests two nodes with four GPUs each: two GPUs for the LLM,
one for the SLM, one for the reward server, and four on the second node for
the router. It uses the active Conda Python, without an Apptainer image.

Defaults: 150 optimizer updates, 64 queries per micro-step, 8 accumulation
micro-steps, 4 rollouts per query, learning rate 1e-4, quality weight 1,
LLM usage weight 0.8, switch weight 0, entropy coefficient 0.01, maximum
query/output lengths 512, and span lengths 1–5. Checkpoints are saved every
10 updates as `outputs/router/router_checkpoint_<step>.pt`.

The historical run was configured for 200 updates; the released model is its
150th-update checkpoint. This launcher stops at 150. The original training
code did not fix all random seeds, so a rerun is not a bitwise reproduction.
The query corpus matches the historical 100,000-query stratified sample;
training filters it to 99,834 usable queries in the recorded run.

See [corpus](corpus/README.md) and [checkpoint selection](checkpoint_selection/README.md).
The previous training implementation is preserved under [archive/train](../archive/train/).
