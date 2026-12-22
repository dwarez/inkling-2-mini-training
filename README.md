# Inkling 2 Mini training with TRL and verl

These recipes train rank-16 LoRA adapters for [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) with supervised fine-tuning (SFT) on TAT-QA and single-turn asynchronous GRPO on GSM8K. Each run used one 8× H200 node on HF Jobs. The [public reference bundle](https://huggingface.co/buckets/hf-dwarez/inkling-2-mini-trl-review) includes all four adapters, logs, predictions and pinned upstream sources.

[Reproduce the results](REPRODUCE.md) from the logs without GPUs, evaluate the saved adapters, or train new ones. The detailed reports include training throughput, peak memory, and p50/p95 serving latency: [TRL](trl/RESULTS.md), [verl SFT](verl/TATQA_SFT_RESULTS.md), [verl GRPO](verl/RESULTS.md).

## Reference results

| Measurement | Base | TRL | verl |
|---|---:|---:|---:|
| TAT-QA SFT, 104 updates | | 28.8 min | 45.4 min |
| TAT-QA test exact match / F1, 4,096-token cap | 64.40 / 72.95 | 66.33 / 74.48 | 66.09 / 74.31 |
| GSM8K GRPO, 100 updates | | 117.3 min | 83.2 min |
| GSM8K test accuracy, strict final answer | 94.47% | 94.62% | 94.84% |
| GSM8K test accuracy, training reward parser | 96.66% | 96.97% | 96.97% |

SFT covered about 8.71M tokens per framework. TRL measured trainer runtime and verl summed time inside training calls. The verl recipe needed activation checkpointing to fit in memory. At 256 output tokens, the base hit the cap on 893 of 1,663 test questions. At 4,096 it hit the cap on six, so we use the longer budget for the comparison.

GRPO training took less time for verl to reach 100 updates. Its fixed batch contained 32 selected responses per update (3,200 total). TRL packed 45–119 samples per update into a token budget (7,884 total). These times describe different workloads. The strict accuracy difference between adapters was three answers out of 1,319.

We tried a follow-up with 10 prompt groups of eight responses in verl, close to TRL's average of 78.84. Three smoke tests stalled during Ray startup before the first update, including one with the original Python package versions. The cause is unresolved. We have no matched-batch result and cannot attribute the startup issue to batch size.

## Training curves

![TAT-QA training loss, GSM8K selected reward by step and time, and cumulative training samples by time](curves/convergence.png)

- [SFT CSV](curves/sft.csv): TRL logged loss every five updates through step 100. verl logged every update through step 104. The early drop is visible in both runs. The logging intervals differ, so individual points cover different amounts of training.
- [GRPO CSV](curves/grpo.csv): both series describe responses selected for training after filtering groups with identical rewards. TRL `reward_trained` and verl `critic/rewards/mean` fluctuate throughout training. The original TRL `reward` series in the bundle includes discarded groups and should be compared separately. Training reward is distinct from held-out accuracy.
- Time starts at the end of update 1, which is already included in the sample count. We sum TRL `perf/step_s` and verl `timing_s/step` from update 2 onward because TRL has no first-step duration. The axes exclude startup and use the frameworks' own step boundaries. These totals differ from the run timers above.

## HyperPod scope

H100 was unavailable on HF Jobs for these experiments. The 8× H200 results are reference measurements for the HyperPod comparison. TRL SFT peaked at 93.4 GiB on one GPU. Both GRPO rollout servers and the evaluation servers exceeded 80 GiB including reserved KV cache. The recipes have not been validated on 80 GB H100s. AWS onboarding time and the effort to adapt the recipes are separate measurements that these runs do not cover.
