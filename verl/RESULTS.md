# Inkling 2 Mini: verl GSM8K GRPO

This is the standalone verl run. Training and evaluation each ran on one HF Jobs node with eight H200 GPUs. HyperPod and H100 were not tested. The TRL reference and its bucket are separate.

## Setup

- Model: `thinkingmachines/Inkling-2-Mini` at `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`. Four trainer GPUs use FSDP2, BF16 weights with FP32 router and convolution weights, eager attention, and one sequence per microbatch. Four rollout GPUs use TP4 vLLM with the published ModelOpt NVFP4/MXFP8 weights. Rank-16, alpha-32 attention LoRA is the only weight set synchronized. One optimizer update and one NCCL adapter sync per step.
- Image: `cr.hf.co/hf-dwarez/inkling-2-mini-trl@sha256:af06fbb250af30ac1674316192d32ffc1584fcc6aac648f4a7435630e9ea2f18`, with a job-local verl overlay. verl `ed5c92658fe1b815b7146edbcebf6eb09319cba9`, PyTorch `2.14.0+cu130`, Transformers `5.25.1`, PEFT `0.22.0`, vLLM `0.35.0rc1.dev499+gf07ca0633`, Ray `2.61.0`, TransferQueue `0.2.0`. The patch is in `inkling-verl.patch`; the job logs the resolved environment and configuration.
- GSM8K `main` at `740312add88f781978c0658806c59bc2815b9866`. Binary numeric reward with the last-number fallback. Eight sampled responses per prompt, `reasoning_effort: low`, temperature 1, 2,048 response tokens. Drop groups with identical rewards. Four selected prompt groups (32 responses) per step, with token-mean GRPO, score centering and a constant `1e-5` learning rate. This is a fixed group count, not a matched token budget across implementations.

## Training performance

100 optimizer steps in **4,993 s** (1 h 23 min 13 s), measured by the trainer progress timer. The trainer consumed 2,803,866 selected prompt and completion tokens, or **562 tok/s** across the run. This count excludes discarded rollouts and is neither generation throughput nor a count of tokens with nonzero loss weight. Sampled peak GPU memory was **66,371 MiB** on the trainer (GPUs 0-3) and **132,953 MiB** on the rollout server (GPUs 4-7). The latter includes vLLM's KV cache reservation.

| Metric | p05 | p50 | p95 |
|---|---:|---:|---:|
| Optimizer step wall time (s) | 22.56 | 46.26 | 84.67 |
| Collecting usable rollouts (s) | 4.09 | 29.48 | 67.33 |
| Actor update (s) | 14.42 | 15.48 | 17.13 |
| Weight sync (s) | 0.99 | 1.15 | 1.28 |
| Selected tokens/s/GPU over the step (8-GPU denominator) | 35.37 | 76.21 | 161.03 |
| Tied prompt groups evicted per step | 38.85 | 97.00 | 192.05 |
| Reward mean on selected rollouts | 0.344 | 0.656 | 0.814 |

Quantiles summarize the 100 logged steps. The rollout collection timer includes waiting for usable groups, not just generation. The actor update timer includes the optimizer update. The percentile rows are separate distributions and do not add up. The reward curve is for selected groups after filtering; it does not measure all generated rollouts.

[Training loss and reward curves](results/training_curves.png) | [All 100 step records](results/train_steps.csv) | [Machine-readable summary](results/summary.json)

## Held-out evaluation

The pinned adapter was served with vLLM on eight data-parallel GPUs for all 1,319 GSM8K test questions. Greedy decoding, `reasoning_effort: low`, 2,048 response tokens. An explicit numeric `####` final line correctly answered **1,251/1,319 (94.84%)**. The training-reward parser correctly answered **1,279/1,319 (96.97%)**. Thirty responses lacked a valid final line; one hit the output cap. [Per-example outputs](results/gsm8k-test.json) include both correctness flags, finish reasons and token usage.

### Fixed-length serving

Held-out prompts, 256 generated tokens with EOS ignored. TTFT is time to first token; ITL is inter-token latency. These are serving load tests, not time to a correct answer. Peak sampled memory was 127,677 MiB per GPU (maximum across ranks), including the KV cache reservation.

| Concurrency | TTFT p50 / p95 (ms) | ITL p50 / p95 (ms) | Output tok/s | Requests/s |
|---:|---:|---:|---:|---:|
| 1 | 54.63 / 60.02 | 8.50 / 17.00 | 113.21 | 0.44 |
| 8 | 90.94 / 205.48 | 9.37 / 18.58 | 801.51 | 3.13 |
| 32 | 372.33 / 927.52 | 10.53 / 20.60 | 2,653.39 | 10.36 |
| 128 | 553.02 / 744.50 | 13.07 / 25.47 | 7,959.29 | 31.09 |

## Reproduction

- Training: [HF Job](https://huggingface.co/jobs/hf-dwarez/6b1b60d71d2c2e31c0b40ccd), [log](logs/train-6b1b60d71d2c2e31c0b40ccd.log). With `HF_TOKEN` set, run `MAX_STEPS=100 ADAPTER_REPO=your-namespace/inkling-verl-grpo bash run.sh` to train and save to a private adapter repo.
- Evaluation: [HF Job](https://huggingface.co/jobs/hf-dwarez/6b1b77ae1d2c2e31c0b474d5), [log](logs/eval-6b1b77ae1d2c2e31c0b474d5.log), [private adapter `8dac606`](https://huggingface.co/hf-dwarez/inkling-2-mini-verl-gsm8k-grpo-lora/tree/8dac6060f2255bb5ac566a17b9d83c4eb89e807d). Run `TASKS=gsm8k ADAPTER_REPO=hf-dwarez/inkling-2-mini-verl-gsm8k-grpo-lora ADAPTER_REVISION=8dac6060f2255bb5ac566a17b9d83c4eb89e807d bash eval/run_eval.sh` to evaluate the saved adapter without retraining.

Regenerate the metrics and curves from this directory:

```bash
uv run --no-project python collect_metrics.py logs/train-6b1b60d71d2c2e31c0b40ccd.log results \
  --eval-log logs/eval-6b1b77ae1d2c2e31c0b474d5.log
uv run --no-project python eval/recover_eval.py logs/eval-6b1b77ae1d2c2e31c0b474d5.log results
uv run --no-project plot_curves.py results/train_steps.csv results/training_curves.png
```
