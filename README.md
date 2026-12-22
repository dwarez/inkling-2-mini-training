# Inkling 2 Mini training with TRL and verl

We trained five independent LoRA adapters for [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) on HF Jobs to give the SageMaker HyperPod team reference runs for two workloads. TAT-QA tests supervised fine-tuning (SFT) on financial tables and text. GSM8K tests single-turn reinforcement learning with asynchronous GRPO on math word problems.

**At roughly 30 training samples per GRPO update, TRL completed 100 updates in 46.2 minutes versus 83.2 minutes for verl.** TRL used 7.1% fewer samples and answered seven fewer GSM8K questions correctly. At the higher budget, TRL averaged 78.84 samples per update. The corresponding verl run stalled before training, so only TRL has a result at that size.

[Reproduction guide](REPRODUCE.md) | [Training curves](#training-curves) | [GRPO timing](#grpo-batch-size-and-timing) | [GPU memory](#gpu-memory) | [Serving](#serving-under-load) | [HyperPod scope](#hyperpod-scope)

## Reference results

### GRPO on GSM8K: about 30 samples per update

We kept the completed verl run at four groups of eight responses. To get closer to its sample count, we reduced TRL's packing budget from 8,192 to 3,648 tokens per row. The 2,048-token response limit, eight responses per prompt, optimizer settings, hardware and 100-update schedule stayed the same. No responses exceeded the new packing budget. The trainer separately logged two stale samples dropped. See the [run metrics](trl/results/3648/) and [reproduction instructions](REPRODUCE.md#train-a-new-adapter).

| Measurement | TRL, 3,648 tokens per row | verl, 32 responses per update |
|---|---:|---:|
| Mean training samples per update | 29.73 | 32 |
| Total training samples | 2,973 | 3,200 |
| Training time | **46.2 min** | 83.2 min |
| Selected samples per training second | 1.07 | 0.64 |
| Strict final-answer accuracy | 94.31% (1,244/1,319) | **94.84% (1,251/1,319)** |
| Training reward parser accuracy | 96.74% | 96.97% |

TRL took **44.5% less training time** on the two runs' respective timers. The workloads are closer in sample count, but they still differ in sequence length, packing and token accounting. The timers measure training only, excluding job scheduling, environment setup and evaluation.

### GRPO on GSM8K: about 80 samples per update

| Run | Samples/update | Total samples | Training time | Strict accuracy | Reward parser |
|---|---:|---:|---:|---:|---:|
| TRL, 8,192 tokens per row | 78.84 | 7,884 | 117.3 min | 94.62% (1,248/1,319) | 96.97% |
| verl, 80 responses targeted | No completed update | | | | |

The larger TRL run consumed 2.65 times as many samples as the smaller one (1.12 selected samples/s versus 1.07) and answered four more test questions correctly. The [verl follow-up](#attempt-to-match-grpo-batch-sizes) stalled at Ray startup in all three attempts. There is no higher-budget verl curve.

**Scoring.** The base scored 94.47% with the strict scorer and 96.66% with the training reward parser. The strict scorer requires a numeric `####` line at the end. The training reward falls back to the last number if no marked number is found.

**Evaluation replay.** We evaluated the **larger** TRL adapter twice with the same weights, prompt set and greedy decoding. The repeat scored 1,246 strict answers (94.47%) versus the original 1,248 (94.62%). Ten previously incorrect answers became correct and twelve changed in the other direction. The tables and plots retain the original run. With a single training run per setting and some variation on replay, the accuracy gaps are descriptive.

### SFT on TAT-QA

| Measurement | Base | TRL | verl |
|---|---:|---:|---:|
| Training time, 104 updates | | 28.8 min | 45.4 min |
| Test exact match / F1, 4,096-token cap | 64.40 / 72.95 | 66.33 / 74.48 | 66.09 / 74.31 |

Both adapters learned to return the answer and scale as short JSON. With a 256-token limit, the base hit the cap on 893 of 1,663 test questions and scored 36.02% exact match. At 4,096 tokens, it hit the cap only six times. Neither adapter hit either cap. The longer budget gives a clearer picture of the accuracy gain once truncation is rare.

## Recipes and setup

Each job ran on one node with eight NVIDIA H200 GPUs. Both frameworks used FSDP2, rank-16 attention LoRA with alpha 32, and the same base checkpoint. Training loaded BF16 weights with FP32 routers and convolutions. vLLM served the published NVFP4/MXFP8 checkpoint with the adapters. Each workload started from the base model.

| Workload | TRL | verl | Shared settings |
|---|---|---|---|
| TAT-QA | [SFT launcher](trl/run_sft.sh), [report](trl/RESULTS.md#tat-qa) | [SFT launcher](verl/run_sft.sh), [report](verl/TATQA_SFT_RESULTS.md) | 13,215 examples, one epoch, global batch 128, peak learning rate `1e-4` |
| GSM8K | [AsyncGRPO launcher](trl/run_async_grpo.sh), [report](trl/RESULTS.md#gsm8k) | [Separate async launcher](verl/run.sh), [report](verl/RESULTS.md) | 7,473 training questions, eight responses per prompt, 2,048 completion tokens, learning rate `1e-5` |

For SFT, both recipes processed about 8.71M non-padding tokens. TRL reported **5,043 tokens/s** over trainer runtime with a microbatch of four examples per GPU. verl reported **3,199 tokens/s** over timed training calls with a microbatch of one. The verl run needed activation checkpointing to fit and peaked at 57.9 GiB per GPU versus 93.4 GiB for TRL. The different timers and memory settings matter when interpreting throughput.

## Training curves

In the plots, **TRL ~30** and **TRL ~79** refer to the observed mean training samples per GRPO update, rounded for readability. **verl** always refers to the completed 32-response GRPO run or the corresponding SFT run.

![TAT-QA loss, GSM8K selected reward by step and elapsed time, and cumulative training samples](curves/convergence.png)

- [SFT loss](curves/sft.csv) falls rapidly in both runs. TRL logged every five updates through step 100. verl logged every update through step 104. Each point therefore covers a different interval.
- [GRPO reward](curves/grpo.csv) fluctuates throughout training. We plot TRL `reward_trained` and verl `critic/rewards/mean` because both cover responses selected for training. TRL's separate `reward` metric includes discarded groups. For TRL ~30, the median reward was 0.966 across scored responses and 0.602 on selected responses. For TRL ~79, the corresponding values were 0.968 and 0.632. Neither series measures held-out accuracy.
- Elapsed time starts at the end of update 1, whose samples already count toward the total. TRL has no first-step duration, so both axes sum the respective step timers from update 2. They exclude startup and differ from the run timers in the results table.

## GRPO batch size and timing

Four GPUs trained the adapter while four generated responses with vLLM. Both recipes discarded prompt groups where all eight responses received the same reward and synchronized the adapter after each update.

![GRPO samples per update, optimizer step duration, rollout wait or collection time, and adapter synchronization time](curves/grpo.png)

| Measurement | TRL ~30 | verl 32 | TRL ~79 |
|---|---:|---:|---:|
| Samples per update | 10–56 | 32 fixed | 45–119 |
| Median step time | 24.79 s | 46.26 s | 66.28 s |
| Median rollout wait / collection | 20.00 s | 29.48 s | 58.08 s |
| Median adapter sync | 0.70 s | 1.15 s | 1.05 s |

TRL fills a token budget, so more short responses can fit in one update. Reducing the budget cut median time waiting for usable rollouts from 58.08 to 20.00 seconds. The median fraction of groups discarded for tied rewards stayed high at both budgets (96.2% and 96.6% for the smaller and larger runs). The verl collection timer has different boundaries. The [per-step CSV](curves/grpo.csv) leaves both TRL first-step durations blank.

TRL counted 2.26M loss-bearing completion tokens at the smaller budget (814 tokens/s) and 5.85M at the larger budget (830 tokens/s). verl counted 2.80M selected prompt **and** completion tokens (562 tokens/s). Those token rates use different units. The sample rates above divide selected responses by each run's training time.

### Attempt to match GRPO batch sizes

Before reducing TRL's budget, we kept the original TRL run as the reference and targeted 80 responses per verl update, the nearest multiple of eight to TRL's observed mean. That would have yielded 8,000 responses over 100 updates, 1.47% above TRL's total. It would still leave differences in sequence lengths and packing.

| verl setting | Completed run | Follow-up target |
|---|---:|---:|
| `data.train_batch_size` | 4 | 10 |
| `actor_rollout_ref.actor.ppo_mini_batch_size` | 4 | 10 |
| `actor_rollout_ref.rollout.n` | 8 | 8 |
| `trainer.v1.separate_async.watermark_batches` | 4 | 1.6 |
| `trainer.v1.separate_async.max_outstanding_batches` | 4 | 1.6 |

We adjusted the queue settings to keep the target at 128 in-flight responses and the cap at 16 outstanding prompt groups. All three two-step smoke tests passed configuration validation but stopped making progress after Ray reported starting a local instance. No optimizer update ran. The final attempt matched all 237 Python package versions recorded in the successful environment. We could not isolate the cause or establish that batch size triggered the stall. **All verl GRPO measurements here come from the completed 32-response run.**

## GPU memory

![Peak GPU memory for SFT and GRPO by role, plus the smaller TRL run over time](curves/memory.png)

[Peak memory](curves/memory.csv) is the highest sampled usage on any GPU in each role. Percentages use 143,771 MiB, the capacity reported by all eight H200s in the smaller TRL run. Earlier runs recorded peak MiB only, so their percentages assume the same capacity. The [one-second trace](trl/results/3648/memory.csv) is available only for TRL ~30.

Both TRL budgets peaked at about 49% on the trainer GPUs. The rollout GPUs peaked at 95.4% for TRL ~30, 92.5% for verl and 98.1% for TRL ~79. These figures include vLLM's reserved KV cache, so they do not establish the minimum memory needed to run each recipe.

## Serving under load

![TAT-QA and GSM8K p95 time to first token, p95 inter-token latency and output throughput at four request concurrency levels](curves/serving.png)

We served the base and each adapter on eight data-parallel vLLM replicas. Each request generated 256 tokens with EOS ignored. The [serving CSV](curves/serving.csv) includes p50 and p95 latency in milliseconds and aggregate output tokens/s. The four measured concurrency levels are spaced on a logarithmic axis.

At 128 concurrent requests, the two TAT-QA adapters delivered 8,565 and 8,550 tokens/s. On GSM8K the smaller TRL adapter delivered 8,262 tokens/s, with a higher p95 time to first token (2,425 ms) than verl (7,959 tokens/s, 745 ms) or the larger TRL adapter (7,885 tokens/s, 1,397 ms). The larger TRL adapter's p95 fell to 1,045 ms on replay. These single sweeps measure fixed-length serving, not time to a correct answer.

## HyperPod scope

H100 was unavailable on HF Jobs for these experiments. TRL SFT exceeded the memory of an 80 GB H100, and both GRPO rollout and evaluation servers used more than 80 GiB per GPU including reserved KV cache. The recipes have not been validated on H100. Record changes to microbatching, checkpointing or cache settings when comparing a HyperPod run with its H200 reference.

The proposed vLLM 0.32 lacked Inkling 2 support. We used PyTorch 2.14.0+cu130, a vLLM 0.35 development build, TRL `824212f` and patched verl `ed5c926`. The [environment and settings](REPRODUCE.md#environment-and-settings) include the container digest and patches. The [reproduction guide](REPRODUCE.md) covers regenerating the figures locally, evaluating saved adapters and training new ones.

The HyperPod onboarding comparison is between an independent AWS implementation and one adapted from these recipes. The training times above exclude engineering and onboarding effort. Measuring that effort requires the same start and finish criteria for both AWS teams.
