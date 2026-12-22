# Inkling 2 Mini PoC: HF reference results

TAT-QA supervised fine-tuning (SFT) and GSM8K AsyncGRPO ran on HF Jobs, on one 8× H200 node per job. The reference bundle is in the [private HF Bucket](https://huggingface.co/buckets/hf-dwarez/inkling-2-mini-poc). Training and serving measurements apply to H200. HyperPod H100 and verl were not tested here.

## Setup

- **Model:** `thinkingmachines/Inkling-2-Mini` at `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9` (NVFP4/MXFP8). Training loads BF16 weights with FP32 routers and convolutions, without autocast. vLLM serves the published quantized checkpoint. Both recipes use rank-16, alpha-32 LoRA on attention projections and FSDP2 for training.
- **Stack:** PyTorch 2.14.0+cu130, Transformers 5.25.1, PEFT 0.22.0, Accelerate 1.16.0, TRL `824212f`, vLLM `0.35.0rc1.dev499+gf07ca0633`. Container: `cr.hf.co/hf-dwarez/inkling-2-mini-trl@sha256:af06fbb250af30ac1674316192d32ffc1584fcc6aac648f4a7435630e9ea2f18`.
- **TAT-QA SFT:** One epoch over 13,215 training questions, global batch 128 (4 per GPU, 4 accumulation steps), cosine schedule starting at `1e-4` with 10 warmup steps, no truncation. Targets are JSON objects with `answer` and `scale`. Training and eval use `reasoning_effort: none`. Data and official EM/F1 scorer are pinned to `870accc41953dcde885aabeb963d94aabdc0fbc3`. Scalar answers are normalized to answer lists before scoring.
- **GSM8K AsyncGRPO:** 100 steps on the training split at `740312add88f781978c0658806c59bc2815b9866`, eight generations per prompt, 2,048 completion tokens, learning rate `1e-5`, `reasoning_effort: low`. Four GPUs serve rollouts with tensor parallelism and an 8,192-token context limit; four train with a per-device batch setting of 4 and two accumulation steps. The trainer syncs LoRA after each step. The training reward compares the marked number, falling back to the last number if no marked number is found.
- **Evaluation:** Greedy decoding with the Inkling reasoning parser, eight vLLM data-parallel replicas, and a configured context limit of 131,072 tokens. GSM8K uses the same `low` reasoning effort and a 2,048-token output cap.

## Accuracy

### TAT-QA

| Model | Output cap | Validation EM / F1 (1,668) | Test EM / F1 (1,663) | Test outputs at cap |
|---|---:|---:|---:|---:|
| Base | 256 | 40.53 / 45.51 | 36.02 / 41.04 | 893 |
| Base | 4,096 | 67.45 / 75.19 | 64.40 / 72.95 | 6 |
| SFT LoRA | 256 | 69.72 / 76.82 | 66.39 / 74.37 | 0 |
| SFT LoRA | 4,096 | 69.30 / 76.47 | 66.33 / 74.48 | 0 |

The SFT adapter scores about the same at either cap. Most of the gap to the base disappears at 4,096 tokens, where the base rarely hits the cap.

### GSM8K

| Model | Final-answer accuracy | Training-reward parser accuracy | Missing valid final-answer line |
|---|---:|---:|---:|
| Base | 94.47% | 96.66% | 33 / 1,319 |
| GRPO LoRA | 94.62% | 96.97% | 34 / 1,319 |

Final-answer accuracy requires a numeric `####` line at the end. Across the same 1,319 test questions, GRPO corrected 13 and regressed 11 under this rule, a net gain of two answers. The training-reward parser gave a net gain of four.

## Training performance

| Recipe | Optimizer steps | Trainer wall time | Steps/s | Token throughput | Sampled peak GPU memory |
|---|---:|---:|---:|---|---|
| TAT-QA SFT | 104 | 1,727 s | 0.060 | 5,043 non-padding tok/s (8.709M tokens) | 95,659 MiB |
| GSM8K AsyncGRPO | 100 | 7,039 s | 0.014 | 848 packed forward tok/s (5.969M tokens); 830 loss-bearing tok/s (~5.846M tokens) | 70,717 MiB trainer / 141,105 MiB rollout server |

Trainer wall time excludes server startup, model loading, adapter upload, and evaluation. Memory is the maximum observed across the relevant GPUs at one-second intervals. For GRPO, packed forward tokens count positions processed after prefix sharing; loss-bearing tokens count completion positions used in the training objective. The run-wide loss-bearing rate sums the logged per-step counts and divides by trainer wall time. vLLM's KV cache reservation is included in the rollout server peak. No GPU utilization or kernel traces were retained.

### SFT

The trainer reports 7.65 examples/s and a mean training loss of 0.2023 for the epoch. Logged loss fell from 1.332 at step 5 to 0.07297 at step 100. The bucket includes the loss curve and all 20 logging records (one per five steps), with cumulative non-padding tokens, gradient norm, learning rate, entropy, and token accuracy. This run did not log per-step timing.

### AsyncGRPO

| Metric | p05 | p50 | p95 |
|---|---:|---:|---:|
| Optimizer step wall time (s) | 34.94 | 66.28 | 111.08 |
| Trainer blocked waiting for usable rollouts (s) | 26.50 | 58.08 | 104.59 |
| Forward + backward (s) | 6.91 | 7.31 | 8.45 |
| Forward only (s) | 1.98 | 2.07 | 3.10 |
| Optimizer update (ms) | 6.95 | 7.49 | 8.97 |
| LoRA weight sync (s) | 0.88 | 1.05 | 2.44 |
| Packed forward tok/s during forward + backward | 6,850 | 8,101 | 8,670 |
| Packed forward tok/s over the whole step | 540 | 886 | 1,757 |
| Loss-bearing tok/s over the whole step | 527 | 871 | 1,716 |
| Rollout generation tok/s (server) | 7,288 | 8,538 | 9,683 |

Quantiles use the available log records for each metric. The first step has no measured step-to-step wall time, so those rows have 99 samples; the other rows have 100. The timing rows are separate distributions: forward time is part of forward + backward, and the percentiles do not add up.

Waiting for usable rollouts dominates trainer step time. TRL drops groups whose samples all get the same reward. The median logged drop fraction was 96.6%, and median rollout reward was 0.968. The server generation rate includes those discarded rollouts, which is why it is much higher than trainer throughput. Median tree packing ratio (unpacked tokens divided by packed tokens) was 1.127×, and median logged mean rollout staleness was 0.66 optimizer steps. The full per-step export includes reward and loss, rollout and queue statistics, batch composition, and sampling and clipping diagnostics.

## Serving performance

`vllm bench serve` runs on held-out prompts with a fixed 256-token generation and ignores EOS. TTFT and ITL are time to first token and inter-token latency. These are fixed-length serving measurements, not time to a correct answer. Observed peak GPU memory was 128,781 MiB for base, 128,759 MiB for SFT and 127,759 MiB for GRPO, including vLLM's KV cache reservation.

| Task | Model | Concurrency | TTFT p50 / p95 (ms) | ITL p50 / p95 (ms) | Output tok/s |
|---|---|---:|---:|---:|---:|
| TAT-QA | Base | 1 | 43.36 / 93.92 | 6.33 / 12.62 | 155 |
| TAT-QA | Base | 8 | 94.25 / 228.39 | 7.53 / 14.90 | 1,007 |
| TAT-QA | Base | 32 | 218.64 / 348.01 | 9.12 / 17.62 | 3,246 |
| TAT-QA | Base | 128 | 361.99 / 661.68 | 12.32 / 23.55 | 9,226 |
| TAT-QA | SFT LoRA | 1 | 55.25 / 142.69 | 8.50 / 8.75 | 115 |
| TAT-QA | SFT LoRA | 8 | 233.41 / 508.63 | 9.54 / 11.12 | 760 |
| TAT-QA | SFT LoRA | 32 | 276.99 / 395.34 | 10.76 / 13.81 | 2,732 |
| TAT-QA | SFT LoRA | 128 | 461.39 / 658.00 | 12.90 / 20.93 | 8,565 |
| GSM8K | Base | 1 | 41.78 / 44.26 | 6.31 / 12.64 | 156 |
| GSM8K | Base | 8 | 80.08 / 433.33 | 7.38 / 14.63 | 1,020 |
| GSM8K | Base | 32 | 194.92 / 217.18 | 8.51 / 16.61 | 3,537 |
| GSM8K | Base | 128 | 260.33 / 317.30 | 11.53 / 21.98 | 10,385 |
| GSM8K | GRPO LoRA | 1 | 53.61 / 60.13 | 8.49 / 16.96 | 115 |
| GSM8K | GRPO LoRA | 8 | 93.49 / 217.47 | 9.36 / 18.62 | 812 |
| GSM8K | GRPO LoRA | 32 | 312.03 / 366.68 | 10.54 / 20.63 | 2,770 |
| GSM8K | GRPO LoRA | 128 | 512.96 / 1,396.86 | 12.42 / 24.22 | 7,885 |

## Bundle and reproduction

```bash
hf auth login
hf buckets sync hf://buckets/hf-dwarez/inkling-2-mini-poc ./inkling-reference
cd inkling-reference
shasum -a 256 -c SHA256SUMS
```

| Path | Contents |
|---|---|
| `recipes/` | HF Jobs launchers, Dockerfile, FSDP2 config, data preparation, trainer and evaluator code, benchmark, and metrics extraction |
| `metrics/` | `accuracy.csv` (including TAT-QA scale scores and truncation), `serving.csv` (including requests/s), `memory.csv` (per GPU and phase), `training_summary.json`, full step CSVs, and loss/reward curves in CSV and PNG |
| `predictions/` | Per-example predictions for base, SFT, and GRPO, with finish reasons and token usage. TAT-QA keys are question IDs; GSM8K keys are indices in the pinned test split. |
| `adapters/` | The vLLM-ready adapter weights and configs, pinned to [SFT `a4d928f`](https://huggingface.co/hf-dwarez/inkling-2-mini-tatqa-sft-lora/tree/a4d928f6dc58940d45250f25df42a2366ad8a2aa) and [GRPO `1c585f4`](https://huggingface.co/hf-dwarez/inkling-2-mini-gsm8k-grpo-lora/tree/1c585f4f6fdc4033f988e217da72bc71cda9ed5d) |
| `logs/` | Trainer and evaluator stdout for the jobs below |
| `SHA256SUMS` | Checksums for every file in the bundle other than the checksum file itself |

### Run provenance

| Stage | HF Job | Log in `logs/` |
|---|---|---|
| Base evaluation | [6b1a5de0521aa6716e06ccd8](https://huggingface.co/jobs/hf-dwarez/6b1a5de0521aa6716e06ccd8) | `base-eval.log` |
| SFT training | [6b1a0b9e27757469b9713256](https://huggingface.co/jobs/hf-dwarez/6b1a0b9e27757469b9713256) | `sft-train.log` |
| SFT evaluation | [6b1a5de0521aa6716e06ccd9](https://huggingface.co/jobs/hf-dwarez/6b1a5de0521aa6716e06ccd9) | `sft-eval.log` |
| GRPO training | [6b1a0b9e27757469b9713255](https://huggingface.co/jobs/hf-dwarez/6b1a0b9e27757469b9713255) | `grpo-train.log` |
| GRPO evaluation | [6b1a660a521aa6716e06e2c9](https://huggingface.co/jobs/hf-dwarez/6b1a660a521aa6716e06e2c9) | `grpo-eval.log` |

The training jobs completed training and saved both adapters. Their inline evaluations failed during vLLM startup, so the accuracy and serving figures come from separate jobs with the saved adapter commits.

### Regenerate the metrics locally

From the downloaded bucket root:

```bash
uv run --no-project python recipes/collect_metrics.py \
  --sft-train logs/sft-train.log --grpo-train logs/grpo-train.log \
  --base-eval logs/base-eval.log --sft-eval logs/sft-eval.log \
  --grpo-eval logs/grpo-eval.log --output-dir ./recomputed
uv run --no-project recipes/plot_curves.py \
  --sft logs/sft-train.log --grpo logs/grpo-train.log --output_dir ./recomputed
```

### Rerun on HF Jobs

Run the launchers from `recipes/` with an authenticated HF CLI and `HF_TOKEN` set in the environment. The launchers default to `h200x8` and the pinned image above. The public base weights and datasets are fetched by revision; the bucket does not duplicate them.

- Base accuracy and serving: `bash run_eval.sh`.
- SFT training and evaluation: `ADAPTER_REPO=your-namespace/inkling-sft bash run_sft.sh`.
- 100-step GRPO training and evaluation: `MAX_STEPS=100 ADAPTER_REPO=your-namespace/inkling-grpo bash run_async_grpo.sh`.
- Evaluate a saved adapter without retraining: set `TASKS=tatqa` for SFT or `TASKS=gsm8k` for GRPO, set `ADAPTER_REPO` and `ADAPTER_REVISION` to the private repo and exact commit from the table, then run `bash run_eval.sh`. Use `recover_eval.py <job-log> <output-directory>` to extract per-example files from a new evaluation log.
