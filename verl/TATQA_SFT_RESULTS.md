# Inkling 2 Mini: verl TAT-QA SFT

One epoch (104 updates) on 8× H200 with verl `ed5c926` and Inkling 2 Mini `fcd43a4`. Used the same pinned TAT-QA data/scorer (`870accc`), completion-only answer/scale JSON, `reasoning_effort=none`, rank-16 / alpha-32 attention LoRA, and global batch 128 as the TRL recipe. The native verl FSDP2 path uses one example per GPU microbatch and activation checkpointing. The distributed sampler repeats one example to keep all ranks aligned on the final partial batch; no training rows were dropped.

## Training

- 8,709,651 non-padding tokens in 2,722.71 s of timed training calls (**3,199 tok/s**). This excludes time outside those calls; it is not the full HF Job wall time.
- Sampled peak: **59,253 MiB** across the eight GPUs. Without activation checkpointing, the full run ran out of memory after two updates. The measured time and memory reflect the checkpointed recipe.
- Final logged step loss: **0.0541**. Per-step loss, gradient norm, learning rate, tokens and memory counters are in the training log.

## Held-out accuracy

Greedy vLLM evaluation using the same prompt, scoring, and output budgets as the reference.

| Output cap | Validation EM / F1 | Test EM / F1 | Test scale accuracy | Test outputs at cap |
|---:|---:|---:|---:|---:|
| 256 | 69.48 / 76.92 | 66.21 / 74.30 | 93.93% | 0 / 1,663 |
| 4,096 | 70.32 / 77.51 | 66.09 / 74.31 | 93.75% | 0 / 1,663 |

## Serving

Eight data-parallel vLLM replicas, held-out TAT-QA prompts, fixed 256 generated tokens with EOS ignored. Peak sampled GPU memory was 128,805 MiB, including the KV cache reservation.

| Concurrency | TTFT p50 / p95 (ms) | ITL p50 / p95 (ms) | Output tok/s |
|---:|---:|---:|---:|
| 1 | 56.00 / 143.79 | 8.51 / 8.78 | 115.39 |
| 8 | 194.89 / 552.55 | 9.66 / 11.04 | 756.57 |
| 32 | 310.33 / 429.32 | 10.63 / 13.29 | 2,712.71 |
| 128 | 431.85 / 587.70 | 13.24 / 20.55 | 8,550.01 |

## Reproduction

See [reproduction instructions](../REPRODUCE.md) for the shared evaluator, training commands and log extraction. The [public reference bundle](https://huggingface.co/buckets/hf-dwarez/inkling-2-mini-trl-review) contains the adapter in `verl/adapters/tatqa-sft/` (commit `2fa2c43`) and per-example outputs in `verl/results/tatqa-sft/`. The [loss series](../curves/sft.csv) includes all 104 updates.

- [Training job](https://huggingface.co/jobs/hf-dwarez/6b1b80667e960a4a6336b402): `verl/logs/sft-train-6b1b80667e960a4a6336b402.log` in the bundle.
- [Evaluation job](https://huggingface.co/jobs/hf-dwarez/6b1b8b8c1d2c2e31c0b4e478): `verl/logs/sft-eval-6b1b8b8c1d2c2e31c0b4e478.log` in the bundle.
