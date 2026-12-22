# Inkling 2 Mini training with TRL and verl

These recipes fine-tune [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) with rank-16 LoRA on one 8× H200 node per HF Jobs run. The measurements below cover training on H200 only. We haven't tested HyperPod H100.

| Task | TRL | verl |
|---|---:|---:|
| TAT-QA SFT, one epoch | 28.8 min | 45.4 min |
| Test exact match / F1 at 4,096 tokens | 66.33 / 74.48 | 66.09 / 74.31 |
| GSM8K async GRPO, 100 updates | 117.3 min | 83.2 min |
| Test accuracy, strict final answer | 94.62% | 94.84% |
| Test accuracy, training reward parser | 96.97% | 96.97% |

SFT covered about 8.71M tokens in each run. The verl recipe needed activation checkpointing to fit in memory. Times use the TRL trainer timer and verl's timed training calls, excluding job setup.

For GRPO, verl used 32 responses per update while TRL packed a variable number into a token budget. The times measure how long each recipe took to reach 100 updates. They cannot establish which framework processes the same workload faster.

## Recipes and measurements

- [TRL results](trl/RESULTS.md): [SFT](trl/run_sft.sh), [AsyncGRPO](trl/run_async_grpo.sh)
- verl: [SFT results](verl/TATQA_SFT_RESULTS.md) and [launcher](verl/run_sft.sh), [GRPO results](verl/RESULTS.md) and [launcher](verl/run.sh)

The launchers submit GPU jobs. Review the image, credentials and adapter destinations before running them from the corresponding framework directory. Use your own output repositories.
