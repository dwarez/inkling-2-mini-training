#!/usr/bin/env bash
set -euo pipefail

MODEL=thinkingmachines/Inkling-2-Mini
REVISION=fcd43a4241eb71e9f56f5f4d4bb125438cc613d9
VERL_REVISION=ed5c92658fe1b815b7146edbcebf6eb09319cba9
STEPS=${MAX_STEPS:-100}

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=8
dnf -qy install patch

mkdir verl-src
curl -fsSL "https://codeload.github.com/verl-project/verl/tar.gz/$VERL_REVISION" | tar -xz -C verl-src --strip-components=1
patch -d verl-src -p1 < inkling-verl.patch
cp inkling_poc.py verl-src/verl/
uv pip install --python /opt/venv/bin/python --override stack.txt \
    --extra-index-url https://download.pytorch.org/whl/cu130 \
    --extra-index-url https://wheels.vllm.ai/f07ca06331e194be6b7ef56504f38a0f258535ee \
    --index-strategy unsafe-best-match ./verl-src 'TransferQueue==0.2.0' 'qwen-vl-utils==0.0.14' 'cupy-cuda13x==14.0.1'
uv pip freeze --python /opt/venv/bin/python

python gsm8k.py
MODEL_PATH=$MODEL
TARGETS='.*language_model.*\.self_attn\.(q_proj\.linear|k_proj\.linear|v_proj\.linear|o_proj\.linear|o_proj\.gate_proj|sink_proj|relative_position_bias\.linear)'
LAYERS='[Inkling2LoopSlidingDecoderLayer,Inkling2LoopFullDecoderLayer,Inkling2LoopSlidingLoopDecoderLayer,Inkling2LoopFullLoopDecoderLayer,Inkling2VisionEncoderLayer]'
args=(
    trainer.v1.trainer_mode=separate_async
    trainer.v1.separate_async.watermark_batches=4
    trainer.v1.separate_async.parameter_sync_step=1
    trainer.v1.sampler.max_off_policy_threshold=4
    trainer.v1.sampler.max_off_policy_strategy=drop
    transfer_queue.enable=True
    data.train_files="$PWD/gsm8k/train.parquet"
    data.val_files="$PWD/gsm8k/test.parquet"
    data.return_raw_chat=True
    data.truncation=error
    data.max_prompt_length=1024
    data.max_response_length=2048
    data.train_batch_size=4
    data.gen_batch_size=1
    data.seed=42
    +data.apply_chat_template_kwargs.reasoning_effort=low
    algorithm.adv_estimator=grpo
    algorithm.use_kl_in_reward=False
    algorithm.filter_groups.enable=True
    algorithm.filter_groups.metric=acc
    algorithm.rollout_correction.bypass_mode=True
    algorithm.rollout_correction.loss_type=reinforce
    algorithm.rollout_correction.rollout_is=token
    'algorithm.rollout_correction.rollout_is_threshold="0.5_5.0"'
    algorithm.rollout_correction.score_centering=True
    actor_rollout_ref.model.path="$MODEL_PATH"
    +actor_rollout_ref.model.override_config.attn_implementation=eager
    actor_rollout_ref.model.use_remove_padding=True
    actor_rollout_ref.model.use_fused_kernels=False
    actor_rollout_ref.model.enable_gradient_checkpointing=True
    actor_rollout_ref.model.lora_rank=16
    actor_rollout_ref.model.lora_alpha=32
    "actor_rollout_ref.model.target_modules='$TARGETS'"
    actor_rollout_ref.actor.strategy=fsdp2
    actor_rollout_ref.actor.fsdp_config.model_dtype=bf16
    actor_rollout_ref.actor.fsdp_config.fsdp_size=4
    "+actor_rollout_ref.actor.fsdp_config.wrap_policy.transformer_layer_cls_to_wrap=$LAYERS"
    actor_rollout_ref.actor.ppo_mini_batch_size=4
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1
    actor_rollout_ref.actor.ppo_epochs=1
    actor_rollout_ref.actor.use_dynamic_bsz=False
    actor_rollout_ref.actor.use_kl_loss=False
    actor_rollout_ref.actor.entropy_coeff=0
    actor_rollout_ref.actor.loss_agg_mode=token-mean
    actor_rollout_ref.actor.optim.lr=1e-5
    actor_rollout_ref.actor.optim.lr_scheduler_type=constant
    actor_rollout_ref.actor.policy_loss.loss_mode=bypass_mode
    +actor_rollout_ref.actor.policy_loss.rollout_correction.bypass_mode=True
    +actor_rollout_ref.actor.policy_loss.rollout_correction.loss_type=reinforce
    +actor_rollout_ref.actor.policy_loss.rollout_correction.rollout_is=token
    '+actor_rollout_ref.actor.policy_loss.rollout_correction.rollout_is_threshold="0.5_5.0"'
    +actor_rollout_ref.actor.policy_loss.rollout_correction.score_centering=True
    actor_rollout_ref.rollout.name=vllm
    actor_rollout_ref.rollout.mode=async
    actor_rollout_ref.rollout.nnodes=1
    actor_rollout_ref.rollout.n_gpus_per_node=4
    actor_rollout_ref.rollout.tensor_model_parallel_size=4
    actor_rollout_ref.rollout.load_format=auto
    actor_rollout_ref.rollout.free_cache_engine=False
    actor_rollout_ref.rollout.gpu_memory_utilization=0.9
    actor_rollout_ref.rollout.max_model_len=8192
    '+actor_rollout_ref.rollout.engine_kwargs.vllm.limit_mm_per_prompt={image:0}'
    actor_rollout_ref.rollout.n=8
    actor_rollout_ref.rollout.temperature=1.0
    actor_rollout_ref.rollout.top_p=1.0
    actor_rollout_ref.rollout.top_k=-1
    actor_rollout_ref.rollout.calculate_log_probs=True
    actor_rollout_ref.rollout.topk_log_probs=8
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=False
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1
    actor_rollout_ref.rollout.checkpoint_engine.backend=nccl
    actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=128
    reward.custom_reward_function.path="$PWD/gsm8k.py"
    'trainer.logger=[console]'
    trainer.project_name=inkling-2-mini-verl-poc
    trainer.experiment_name=gsm8k-grpo
    trainer.nnodes=1
    trainer.n_gpus_per_node=4
    trainer.val_before_train=False
    trainer.test_freq=-1
    trainer.resume_mode=disable
    trainer.total_epochs=1
    trainer.total_training_steps="$STEPS"
    trainer.save_freq="$STEPS"
    trainer.default_local_dir="$PWD/checkpoints"
)

python -m verl.trainer.main_ppo --cfg job "${args[@]}"
MODEL_PATH=$(hf download "$MODEL" --quiet --revision "$REVISION")
args+=(actor_rollout_ref.model.path="$MODEL_PATH")
./gpu_memory.sh start train
python -m verl.trainer.main_ppo "${args[@]}"
./gpu_memory.sh stop train
adapter="checkpoints/global_step_${STEPS}/actor/lora_adapter"
test -s "$adapter/adapter_model.safetensors"
if [[ -n ${ADAPTER_REPO:-} ]]; then
    hf upload "$ADAPTER_REPO" "$adapter" . --private
fi
