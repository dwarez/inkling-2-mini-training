# Inkling 2 Mini training with TRL and verl

We trained four independent LoRA adapters for [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) on HF Jobs to give the SageMaker HyperPod team reference runs for two workloads. TAT-QA tests supervised fine-tuning (SFT) on financial tables and text. GSM8K tests single-turn reinforcement learning with asynchronous GRPO on math word problems.

**Both frameworks reached similar held-out scores.** TRL finished the SFT epoch sooner. For GRPO, verl finished 100 updates sooner, while TRL trained on 7,884 samples compared with 3,200 for verl. Our [attempt to match the batch sizes](#attempt-to-match-grpo-batch-sizes) stalled before training, so the timings cannot establish which framework is faster at equal work.

[Reproduction guide](REPRODUCE.md) | [Training curves](#training-curves) | [GRPO timing](#grpo-batch-size-and-timing) | [Serving curves](#serving-under-load) | [HyperPod scope](#hyperpod-scope)

## Reference results

| Measurement | Base | TRL | verl |
|---|---:|---:|---:|
| TAT-QA SFT, 104 updates | | 28.8 min | 45.4 min |
| TAT-QA test exact match / F1, 4,096-token cap | 64.40 / 72.95 | 66.33 / 74.48 | 66.09 / 74.31 |
| GSM8K GRPO, 100 updates | | 117.3 min | 83.2 min |
| GSM8K test accuracy, strict final answer | 94.47% | 94.62% | 94.84% |
| GSM8K test accuracy, training reward parser | 96.66% | 96.97% | 96.97% |

**TAT-QA.** Both adapters learned to return the answer and scale as short JSON. With a 256-token limit, the base hit the cap on 893 of 1,663 test questions and scored 36.02% exact match. At 4,096 tokens, it hit the cap only six times. Neither adapter hit either cap. The longer budget gives a clearer picture of the accuracy gain once truncation is rare.

**GSM8K.** The strict scorer requires a numeric `####` line at the end. The training reward falls back to the last number if no marked number is found. The two adapters differed by three strict answers out of 1,319 and tied under the training parser.

**Evaluation replay.** We repeated the full GSM8K evaluation with the same TRL adapter, model revision, test prompts and greedy decoding. The adapter weights and configuration matched the original checksums. The replay scored 1,246 correct (94.47%) versus the original 1,248 (94.62%): ten previously incorrect answers became correct and twelve changed in the other direction. The training parser scored 96.66% on the replay. The table retains the original runs. Given the variation between evaluations, we would not rank the frameworks by these small accuracy differences.

## Recipes and setup

Each job ran on one node with eight NVIDIA H200 GPUs. Both frameworks used FSDP2, rank-16 attention LoRA with alpha 32, and the same base checkpoint. Training loaded BF16 weights with FP32 routers and convolutions. vLLM served the published NVFP4/MXFP8 checkpoint with the adapters. Each workload started from the base model.

| Workload | TRL | verl | Shared settings |
|---|---|---|---|
| TAT-QA | [SFT launcher](trl/run_sft.sh), [report](trl/RESULTS.md#tat-qa) | [SFT launcher](verl/run_sft.sh), [report](verl/TATQA_SFT_RESULTS.md) | 13,215 examples, one epoch, global batch 128, peak learning rate `1e-4` |
| GSM8K | [AsyncGRPO launcher](trl/run_async_grpo.sh), [report](trl/RESULTS.md#gsm8k) | [Separate async launcher](verl/run.sh), [report](verl/RESULTS.md) | 7,473 training questions, eight responses per prompt, 2,048 completion tokens, learning rate `1e-5` |

For SFT, both recipes processed about 8.71M non-padding tokens. TRL reported **5,043 tokens/s** over trainer runtime with a microbatch of four examples per GPU. verl reported **3,199 tokens/s** over timed training calls with a microbatch of one. The verl run needed activation checkpointing to fit and peaked at 57.9 GiB per GPU versus 93.4 GiB for TRL. The different timers and memory settings matter when interpreting throughput.

## Training curves

![TAT-QA loss, GSM8K selected reward by step and elapsed time, and cumulative training samples](curves/convergence.png)

- [SFT loss](curves/sft.csv) falls rapidly in both runs. TRL logged every five updates through step 100. verl logged every update through step 104. Each point therefore covers a different interval.
- [GRPO reward](curves/grpo.csv) fluctuates throughout training. We plot TRL `reward_trained` and verl `critic/rewards/mean` because both cover responses selected for training. TRL's separate `reward` metric includes discarded groups. Its median was 0.968, compared with 0.632 on selected responses. Neither series measures held-out accuracy.
- Elapsed time starts at the end of update 1, whose samples already count toward the total. TRL has no first-step duration, so both axes sum the respective step timers from update 2. They exclude startup and differ from the run timers in the results table.

## GRPO batch size and timing

Four GPUs trained the adapter while four generated responses with vLLM. Both recipes discarded prompt groups where all eight responses received the same reward and synchronized the adapter after each update.

![GRPO samples per update, optimizer step duration, rollout wait or collection time, and adapter synchronization time](curves/grpo.png)

| Measurement | TRL AsyncGRPO | verl V1 separate_async |
|---|---:|---:|
| Training samples per update | 45–119, mean 78.84 | 32 fixed |
| Total selected samples | 7,884 | 3,200 |
| Median step time | 66.28 s | 46.26 s |
| Median rollout wait / collection | 58.08 s | 29.48 s |
| Median adapter sync | 1.05 s | 1.15 s |

TRL packs responses into a token budget, so shorter sequences can allow more samples in an update. verl used four selected groups of eight. In TRL, the median fraction of groups discarded for tied rewards was 96.6%. Waiting for usable rollouts accounted for most of its step time. The verl collection timer has different boundaries. The [per-step CSV](curves/grpo.csv) leaves TRL's first step duration blank.

The reports also use different token counters. TRL measured 830 completion tokens contributing to the loss per second. verl measured 562 selected prompt and completion tokens per second. Comparing those rates directly would mix different units.

### Attempt to match GRPO batch sizes

We kept the TRL reference unchanged and targeted 80 responses per verl update, the nearest multiple of eight to TRL's observed mean. That would have yielded 8,000 responses over 100 updates, 1.47% above TRL's total. It would still leave differences in sequence lengths and packing.

| verl setting | Completed run | Follow-up target |
|---|---:|---:|
| `data.train_batch_size` | 4 | 10 |
| `actor_rollout_ref.actor.ppo_mini_batch_size` | 4 | 10 |
| `actor_rollout_ref.rollout.n` | 8 | 8 |
| `trainer.v1.separate_async.watermark_batches` | 4 | 1.6 |
| `trainer.v1.separate_async.max_outstanding_batches` | 4 | 1.6 |

We adjusted the queue settings to keep the target at 128 in-flight responses and the cap at 16 outstanding prompt groups. All three two-step smoke tests passed configuration validation but stopped making progress after Ray reported starting a local instance. No optimizer update ran. The final attempt matched all 237 Python package versions recorded in the successful environment. We could not isolate the cause or establish that batch size triggered the stall. **All verl GRPO measurements here come from the completed 32-response run.**

## Serving under load

![TAT-QA and GSM8K p95 time to first token, p95 inter-token latency and output throughput at four request concurrency levels](curves/serving.png)

We served the base and each adapter on eight data-parallel vLLM replicas. Each request generated 256 tokens with EOS ignored. The [serving CSV](curves/serving.csv) includes p50 and p95 latency in milliseconds and aggregate output tokens/s. The four measured concurrency levels are spaced on a logarithmic axis.

At 128 concurrent requests, the two TAT-QA adapters delivered 8,565 and 8,550 tokens/s. The GSM8K adapters delivered 7,885 and 7,959 tokens/s. Time to first token varied more: the TRL GSM8K adapter's p95 at concurrency 128 was 1,397 ms originally and 1,045 ms on replay. The plots use the original runs. These are fixed-length serving tests; they do not measure how long it takes to reach a correct answer.

## HyperPod scope

H100 was unavailable on HF Jobs for these experiments. TRL SFT exceeded the memory of an 80 GB H100, and both GRPO rollout and evaluation servers used more than 80 GiB per GPU including reserved KV cache. The recipes have not been validated on H100. Record changes to microbatching, checkpointing or cache settings when comparing a HyperPod run with its H200 reference.

The proposed vLLM 0.32 lacked Inkling 2 support. We used PyTorch 2.14.0+cu130, a vLLM 0.35 development build, TRL `824212f` and patched verl `ed5c926`. The [environment and settings](REPRODUCE.md#environment-and-settings) include the container digest and patches. The [reproduction guide](REPRODUCE.md) covers regenerating the figures locally, evaluating saved adapters and training new ones.

The HyperPod onboarding comparison is between an independent AWS implementation and one adapted from these recipes. The training times above exclude engineering and onboarding effort. Measuring that effort requires the same start and finish criteria for both AWS teams.
