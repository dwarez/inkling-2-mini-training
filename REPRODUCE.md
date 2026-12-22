# Reproducing the Inkling 2 Mini runs

Run commands from the repository root with Bash, `uv` and the `hf` CLI (`huggingface_hub` 2.6.0). The first section runs locally. Every command invoking a `run*.sh` launcher submits a separate, billable HF Job on eight H200s. Choose one workload at a time.

## Inspect the reference without GPUs

Download the [public bundle](https://huggingface.co/buckets/hf-dwarez/inkling-2-mini-trl-review) into a new directory. Its root manifest covers 90 files, including the four original adapters. The smaller TRL GRPO run is a later experiment. Its [metrics](trl/results/3648/) are in this repository, and its weights are not in the bundle. Use the launchers in this checkout, not the historical copies in the bundle.

```bash
hf buckets sync hf://buckets/hf-dwarez/inkling-2-mini-trl-review ../inkling-reference
(cd ../inkling-reference && shasum -a 256 -c SHA256SUMS)
uv run plot_convergence.py ../inkling-reference --output ../inkling-curves
```

The plotter combines the bundle's TRL step, memory and serving CSVs, verl's `results/train_steps.csv` and `results/summary.json`, and both verl SFT logs with the local `trl/results/3648/` files. It checks the optimizer steps and all four serving loads for each task and model. The output contains `convergence.png`, `grpo.png`, `memory.png`, `serving.png` and the corresponding data in `sft.csv`, `grpo.csv`, `memory.csv` and `serving.csv`. See [training curves](README.md#training-curves) for the time origin and reward populations.

To regenerate the source metrics from the raw logs:

```bash
uv run --no-project python trl/collect_metrics.py \
  --sft-train ../inkling-reference/trl/logs/sft-train.log \
  --grpo-train ../inkling-reference/trl/logs/grpo-train.log \
  --base-eval ../inkling-reference/trl/logs/base-eval.log \
  --sft-eval ../inkling-reference/trl/logs/sft-eval.log \
  --grpo-eval ../inkling-reference/trl/logs/grpo-eval.log \
  --output-dir ../inkling-metrics/trl/metrics
uv run --no-project python verl/collect_metrics.py \
  ../inkling-reference/verl/logs/train-*.log ../inkling-metrics/verl/results \
  --eval-log ../inkling-reference/verl/logs/eval-*.log
mkdir -p ../inkling-metrics/verl/logs
cp ../inkling-reference/verl/logs/sft-*.log ../inkling-metrics/verl/logs/
uv run plot_convergence.py ../inkling-metrics --output ../inkling-curves-from-logs
```

For verl SFT, the final `train/total_tokens(B)` times one billion divided by `Total time for train steps` gives training tokens/s. The SFT evaluation log contains the four score records, four `bench` records and `peak_gpu_memory_mib`. Per-example predictions are in `trl/predictions/` and `verl/results/` inside the bundle.

## Evaluate without retraining

Set `HF_TOKEN` in your environment using your secret manager. The token must allow HF Jobs and, for training, writes to your own model repositories. The launchers pass it as a job secret. Check your account and GPU quota before submitting.

```bash
hf auth whoami
bash trl/run_eval.sh
```

With no adapter variables, the evaluation job runs both tasks on the base. For a saved reference adapter, choose one command below. The shared evaluator downloads only the selected adapter from the public bucket and validates both files against [the pinned checksums](adapters.sha256). No access to the original private model repositories is required.

```bash
env REFERENCE=trl  TASKS=tatqa bash trl/run_eval.sh
env REFERENCE=verl TASKS=tatqa bash trl/run_eval.sh
env REFERENCE=trl  TASKS=gsm8k bash trl/run_eval.sh
env REFERENCE=verl TASKS=gsm8k bash trl/run_eval.sh
```

TAT-QA runs validation and test at 256 and 4,096 tokens with reasoning disabled. GSM8K runs all 1,319 test questions at 2,048 tokens with low reasoning effort. Both use greedy decoding. The strict GSM8K metric requires a final `#### <number>` line. The training parser falls back to the last number when no numeric marker is found.

Each evaluation also measures TTFT and ITL at concurrency 1, 8, 32 and 128 using `vllm bench serve`, 256 output tokens and EOS ignored. Set `BENCH=0` for accuracy alone. The summary collectors expect the full sweep.

## Train a new adapter

Replace `your-namespace` with your Hub username and use a fresh destination for each job. The launchers request private repositories. Start each recipe from the base checkpoint. SFT and GRPO are independent.

```bash
env ADAPTER_REPO=your-namespace/inkling-trl-sft bash trl/run_sft.sh
env ADAPTER_REPO=your-namespace/inkling-verl-sft bash verl/run_sft.sh
env MAX_STEPS=100 ADAPTER_REPO=your-namespace/inkling-trl-grpo bash trl/run_async_grpo.sh
env MAX_STEPS=100 ADAPTER_REPO=your-namespace/inkling-verl-grpo bash verl/run.sh
```

The TRL GRPO command defaults to the original 8,192-token row budget inherited from the rollout server. To reproduce the smaller run in a separate checkout, add `token_budget=3648,` to `AsyncGRPOConfig` immediately after `gradient_accumulation_steps=2,` in [the trainer](trl/grpo_gsm8k_async.py). Keep `max_completion_length=2048` and the server context unchanged. Use a fresh `ADAPTER_REPO` for training and the same destination for evaluation. This reproduces the training settings; the standard memory sampler retains peaks only, while the follow-up also retained a [one-second trace](trl/results/3648/memory.csv).

Training ends after upload. The original TRL jobs saved their adapters but failed during inline vLLM startup. The published scores came from separate evaluation jobs. Use the same two-stage procedure for both frameworks. See the [Ray startup limitation](README.md#attempt-to-match-grpo-batch-sizes) before rerunning verl GRPO.

## Follow a job and evaluate your own checkpoint

Replace `JOB_ID` with the ID returned by a launcher. Wait for a successful training job, then copy the 40-character commit from the adapter upload URL in the log. Substitute that hash for `ADAPTER_SHA` and use the exact destination from training.

```bash
hf jobs wait JOB_ID
hf jobs logs JOB_ID > ../inkling-train.log
```

```bash
env TASKS=tatqa ADAPTER_REPO=your-namespace/inkling-trl-sft ADAPTER_REVISION=ADAPTER_SHA bash trl/run_eval.sh
env TASKS=tatqa ADAPTER_REPO=your-namespace/inkling-verl-sft ADAPTER_REVISION=ADAPTER_SHA bash trl/run_eval.sh
env TASKS=gsm8k ADAPTER_REPO=your-namespace/inkling-trl-grpo ADAPTER_REVISION=ADAPTER_SHA bash trl/run_eval.sh
env TASKS=gsm8k ADAPTER_REPO=your-namespace/inkling-verl-grpo ADAPTER_REVISION=ADAPTER_SHA bash trl/run_eval.sh
```

Save each evaluation in a separate directory to avoid overwriting predictions. Substitute the evaluation job ID for `EVAL_ID` here:

```bash
hf jobs wait EVAL_ID
hf jobs logs EVAL_ID > ../EVAL_ID.log
uv run --no-project python trl/recover_eval.py ../EVAL_ID.log ../EVAL_ID
```

## Environment and settings

All launchers default to the same image built from [the Dockerfile](trl/Dockerfile):

```text
cr.hf.co/hf-dwarez/inkling-2-mini-trl@sha256:af06fbb250af30ac1674316192d32ffc1584fcc6aac648f4a7435630e9ea2f18
```

The proposed vLLM 0.32 lacked Inkling 2 support. The runs used PyTorch 2.14.0+cu130, vLLM 0.35.0rc1.dev499+gf07ca0633, Transformers 5.25.1, PEFT 0.22.0 and Accelerate 1.16.0. Training loads BF16 weights with FP32 routers and convolutions. Rollouts and evaluation serve the published NVFP4/MXFP8 base with LoRA through vLLM.

| Input | Revision or configuration |
|---|---|
| `thinkingmachines/Inkling-2-Mini` | `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9` |
| `NExTplusplus/TAT-QA` data and scorer | `870accc41953dcde885aabeb963d94aabdc0fbc3` |
| `openai/gsm8k`, main | `740312add88f781978c0658806c59bc2815b9866` |
| TRL | `824212f7deade042aab585f5be12088ee2007c74`, [FSDP2](trl/fsdp2.yaml), [SFT](trl/sft_tatqa.py), [GRPO](trl/grpo_gsm8k_async.py) |
| verl | `ed5c92658fe1b815b7146edbcebf6eb09319cba9`, [package overrides](verl/stack.txt), [SFT](verl/sft.sh) and [patch](verl/inkling-sft.patch), [GRPO](verl/train.sh) and [patch](verl/inkling-verl.patch) |

SFT uses one epoch over 13,215 examples, global batch 128, peak learning rate `1e-4`, 10 warmup steps and cosine decay. TRL uses four examples per GPU microbatch and four accumulation steps. verl uses one example per GPU microbatch and activation checkpointing. Its sampler repeats one example in the last batch. Both train on the answer and scale JSON.

GRPO uses four FSDP2 trainer GPUs and four tensor-parallel rollout GPUs, eight generations per prompt, 2,048 completion tokens, learning rate `1e-5`, and adapter synchronization every update. Groups with equal rewards are discarded. Keep each framework's batch policy when comparing a new run to its own reference. Sampling and asynchronous scheduling can change results across runs.
